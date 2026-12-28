import Foundation
import os.log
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

@MainActor
public final class SensorManager {
    private let smcManager = SMCManager()
    private let audioSessionManager: AudioSessionManager
    private let sensorBuffer = SensorBuffer()
    private let tensorPreparator: TensorPreparator
    private var lastSample: Double?

    private let telemetryQueue = DispatchQueue(label: "com.macfan.telemetry", qos: .userInitiated)
    private var tempTimer: DispatchSourceTimer?
    private var acceptSamplesAfter = 0.0
    private var lastReadFailure: Error?
    private let logger = Logger(subsystem: "com.macfan", category: "SensorManager")

    // Callbacks
    public var onSnapshot: (@MainActor (SensorSnapshot) -> Void)?
    public var onMicFeatures: (@MainActor ([[Float]]) -> Void)?
    public var onError: (@MainActor (Error) -> Void)?

    public init(
        audioSessionManager: AudioSessionManager,
        tensorPreparator: TensorPreparator
    ) {
        self.audioSessionManager = audioSessionManager
        self.tensorPreparator = tensorPreparator
    }

    /// Read-only telemetry can warm up while macOS is asking for mic access.
    public func startTelemetry() throws {
        guard tempTimer == nil else { return }
        try smcManager.open()
        // AppKit can stall while displays change. Timestamp the actual read
        // on a serial worker, never the later delivery to the main actor.
        acceptSamplesAfter = HelperConfiguration.now
        let timer = DispatchSource.makeTimerSource(queue: telemetryQueue)
        timer.schedule(deadline: .now(), repeating: .seconds(1), leeway: .milliseconds(25))
        timer.setEventHandler { [weak self, smcManager] in
            let start = HelperConfiguration.now
            let result = Result { try smcManager.readAllSensors() }
            DispatchQueue.main.async { [weak self] in
                guard let self, self.isActive, start >= self.acceptSamplesAfter else { return }
                self.receiveTelemetry(result, at: start)
            }
        }
        tempTimer = timer
        timer.resume()
        logger.info("Sensor manager started")
    }

    public func startMicrophone() async throws {
        try await audioSessionManager.start { [weak self] features in self?.onMicFeatures?(features) }
    }

    public func stop() async throws {
        tempTimer?.cancel()
        tempTimer = nil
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
    public var isBufferReady: Bool { sensorBuffer.isReady }
}

