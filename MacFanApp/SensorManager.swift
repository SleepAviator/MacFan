import Foundation
import Metal
import os
import MacFanCore

/// Read-only app facade; fan writes are confined to the privileged helper.
public final class SMCManager: @unchecked Sendable {
    private let hardware = MacHardware()
    public init() {}
    public func open() throws { try hardware.open() }
    public func close() { hardware.close() }
    public func readAllSensors() throws -> SensorSnapshot { try hardware.snapshot() }
    public func readFans() throws -> FanReading { try hardware.fans() }
    public func getFanLimits() throws -> (min: [Int], max: [Int]) { try hardware.limits() }
}

// MARK: - Sensor Manager (High-level)

/// The M1 Max SMC can publish only the 9.2°C offset for an entire idle GPU
/// interval. A small private blit lets the *next* SMC sample see the GPU.
/// Confined to the serial telemetry queue. Never supplies a temperature.
final class GPUSensorRefresh {
    private var pending: MTLCommandBuffer?
    private static let logger = Logger(subsystem: "com.macfan", category: "GPUSensorRefresh")

    // Continue measuring through an 85°C fan hold, including the first
    // recovery sample. High system pressure always leaves the probe passive.
    static func canSample(pressure: ProcessInfo.ThermalState) -> Bool {
        pressure == .nominal || pressure == .fair
    }

    private lazy var resources: (MTLCommandQueue, MTLBuffer)? = {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue(maxCommandBufferCount: 2),
              let buffer = device.makeBuffer(length: 256, options: .storageModePrivate) else {
            Self.logger.error("GPU refresh unavailable. Continuing with passive sensors.")
            return nil
        }
        return (queue, buffer)
    }()

    func request() {
        guard Self.canSample(pressure: ProcessInfo.processInfo.thermalState),
              let (queue, buffer) = resources else { return }
        if let pending {
            switch pending.status {
            case .completed: break
            case .error:
                Self.logger.error("GPU refresh failed: \(pending.error?.localizedDescription ?? "Unknown Metal error")")
            default: return // Never queue a backlog or wait for the GPU.
            }
        }
        pending = nil
        guard let command = queue.makeCommandBuffer(), let blit = command.makeBlitCommandEncoder() else {
            Self.logger.error("Could not encode GPU refresh.")
            return
        }
        blit.fill(buffer: buffer, range: 0..<buffer.length, value: 0)
        blit.endEncoding()
        pending = command
        command.commit()
    }
}

@MainActor
protocol MonitoringAudio: AnyObject {
    func start(onFeatures: @escaping @MainActor ([[Float]]) -> Void) async throws
    func stop() async throws
    func checkHealth() throws
    func validateForInference() throws -> [[Float]]
}

extension AudioSessionManager: MonitoringAudio {}

@MainActor
public final class SensorManager {
    private let smcManager = SMCManager()
    private let audioSessionManager: MonitoringAudio
    private let sensorBuffer = SensorBuffer()
    private let tensorPreparator: TensorPreparator
    private var lastSample: Double?

    private let telemetryQueue = DispatchQueue(label: "com.macfan.telemetry", qos: .userInitiated)
    private let monitorGPU = OSAllocatedUnfairLock(initialState: true)
    private var tempTimer: DispatchSourceTimer?
    private(set) var suspended = false
    private var acceptSamplesAfter = 0.0
    private var lastReadFailure: Error?
    private let logger = Logger(subsystem: "com.macfan", category: "SensorManager")

    // Callbacks
    public var onSnapshot: (@MainActor (SensorSnapshot) -> Void)?
    public var onMicFeatures: (@MainActor ([[Float]]) -> Void)?
    public var onError: (@MainActor (Error) -> Void)?

    init(
        audioSessionManager: MonitoringAudio,
        tensorPreparator: TensorPreparator
    ) {
        self.audioSessionManager = audioSessionManager
        self.tensorPreparator = tensorPreparator
    }

    var gpuMonitoringEnabled: Bool {
        get { monitorGPU.withLock { $0 } }
        set { monitorGPU.withLock { $0 = newValue } }
    }

    /// Telemetry can warm up while macOS is asking for mic access.
    public func startTelemetry() throws {
        guard !suspended, tempTimer == nil else { return }
        try smcManager.open()
        // AppKit can stall while displays change. Timestamp the actual read
        // on a serial worker, never the later delivery to the main actor.
        acceptSamplesAfter = HelperConfiguration.now
        let timer = DispatchSource.makeTimerSource(queue: telemetryQueue)
        timer.schedule(deadline: .now(), repeating: .seconds(1), leeway: .milliseconds(25))
        let gpuRefresh = GPUSensorRefresh()
        timer.setEventHandler { [weak self, smcManager, monitorGPU] in
            let start = HelperConfiguration.now
            let result = Result { try smcManager.readAllSensors() }
            DispatchQueue.main.async { [weak self] in
                guard let self, self.isActive, start >= self.acceptSamplesAfter else { return }
                self.receiveTelemetry(result, at: start)
            }
            if case .success = result, monitorGPU.withLock({ $0 }) {
                gpuRefresh.request()
            }
        }
        tempTimer = timer
        timer.resume()
        logger.info("Sensor manager started")
    }

    public func startMicrophone() async throws {
        guard !suspended else { throw CancellationError() }
        try await audioSessionManager.start { [weak self] features in
            guard let self, !self.suspended else { return }
            self.onMicFeatures?(features)
        }
    }

    /// Inhibit new work immediately, including a calibration cleanup that
    /// would normally reopen the microphone. A new session gets fresh sensors.
    func suspend() {
        suspended = true
        gpuMonitoringEnabled = false
        tempTimer?.cancel()
        tempTimer = nil
    }

    public func stop() async throws {
        suspend()
        defer {
            telemetryQueue.sync { [smcManager] in smcManager.close() }
            sensorBuffer.reset()
            lastReadFailure = nil
            lastSample = nil
        }
        try await audioSessionManager.stop()
        logger.info("Sensor manager stopped")
    }

    func receiveTelemetry(_ result: Result<SensorSnapshot, Error>, at time: Double) {
        switch result {
        case .success(let snapshot):
            if let lastSample, !(0..<2).contains(time - lastSample) {
                sensorBuffer.reset()
            }
            lastReadFailure = nil
            lastSample = time
            sensorBuffer.appendTemperature(snapshot.temperatures)
            sensorBuffer.appendFanReading(snapshot.fans)
            onSnapshot?(snapshot)
            // Audio health is independent. A mic dropout must not erase valid
            // temperature history, including during the permission prompt.
            do { try audioSessionManager.checkHealth() }
            catch { onError?(error) }
        case .failure(let error):
            sensorBuffer.reset()
            lastSample = nil
            lastReadFailure = error
            onError?(error)
        }
    }

    // MARK: - Public Access for Inference

    private func currentFeatures() throws -> [[Float]] {
        guard let lastSample, sensorBuffer.isReady, (0..<2).contains(HelperConfiguration.now - lastSample) else {
            throw MacFanError.sensorInterrupted("Temperature and fan history is incomplete or stale.")
        }
        return try audioSessionManager.validateForInference()
    }

    public func validateFreshness() throws {
        _ = try currentFeatures()
    }

    public func getCurrentModelInput(calibration: [[Float]]) throws -> ModelInput? {
        if let lastReadFailure { throw MacFanError.sensorInterrupted(lastReadFailure.localizedDescription) }
        guard sensorBuffer.isReady else { return nil }
        return try tensorPreparator.makeModelInput(
            micFeatures: currentFeatures(),
            tempHistory: sensorBuffer.getTemperatureHistory(),
            rpmHistory: sensorBuffer.getRPMHistory(),
            prevCommands: sensorBuffer.getCommandHistory(),
            calibration: calibration
        )
    }

    public func recordCommand(left: Float, right: Float) {
        sensorBuffer.appendCommand(left, right)
    }

    public func readFans() throws -> FanReading { try smcManager.readFans() }

    public func readAllSensors() throws -> SensorSnapshot {
        do { return try smcManager.readAllSensors() }
        catch let error as MacFanError {
            // Only a failure of this read is retryable. Never reinterpret
            // model validation, helper or control errors as a missing sample.
            throw MacFanError.sensorInterrupted(error.localizedDescription)
        }
    }

    public func clearCommands() { sensorBuffer.clearCommands() }

    public func pauseMicrophone() async throws { try await audioSessionManager.stop() }
    public func resumeMicrophone() async throws {
        acceptSamplesAfter = HelperConfiguration.now
        sensorBuffer.reset()
        lastReadFailure = nil
        lastSample = nil
        try await startMicrophone()
    }

    public func fanLimits() throws -> (min: [Int], max: [Int]) { try smcManager.getFanLimits() }

    public var isActive: Bool { tempTimer != nil }
    var hasTelemetry: Bool { lastSample != nil }
    public var isBufferReady: Bool { sensorBuffer.isReady }
}

