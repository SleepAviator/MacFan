import Foundation
import CoreML
import os.log
import MacFanCore

// MARK: - Model Manager

public final class ModelManager: @unchecked Sendable {
    private var model: MLModel?
    private let modelQueue = DispatchQueue(label: "com.macfan.model", qos: .userInitiated)
    private let logger = Logger(subsystem: "com.macfan", category: "ModelManager")

    // Inference timing
    private var lastInferenceTime: Date?
    private var inferenceCount: Int = 0
    private var totalInferenceTime: TimeInterval = 0

    public init() {}

    // MARK: - Model Loading

    private static func configuration(_ units: MLComputeUnits) -> MLModelConfiguration {
        let config = MLModelConfiguration()
        config.computeUnits = units
        config.allowLowPrecisionAccumulationOnGPU = true
        return config
    }

    @discardableResult
    public func loadModel(from url: URL, computeUnits: MLComputeUnits = .cpuAndNeuralEngine) async throws -> URL {
        try await withCheckedThrowingContinuation { continuation in
            modelQueue.async {
                do {
                    let config = Self.configuration(computeUnits)
                    let compiled = url.pathExtension == "mlmodelc" ? url : try MLModel.compileModel(at: url)
                    let model = try MLModel(contentsOf: compiled, configuration: config)
                    let description = model.modelDescription
                    let metadata = description.metadata[.creatorDefinedKey] as? [String: String]
                    let shapes = ["fan_spectra": [4, 40], "band_weights": [1, 40], "listener": [1, 3]]
                    guard metadata?["MacFanControl"] == "masked-increment-v2",
                          metadata?["MacFanProfileSchema"] == "5", metadata?["MacFanPolicyID"] == nil,
                          metadata?["MacFanHardware"] == MacHardware.supportedModel,
                          shapes.allSatisfy({ name, shape in
                              let c = description.inputDescriptionsByName[name]?.multiArrayConstraint
                              return c?.dataType == .float32 && c?.shape.map(\.intValue) == shape
                          }) else {
                        throw MacFanError.invalidSensorData("Expected the shared M1 Max model with listener inputs.")
                    }
                    self.model = model
                    self.logger.info("Model loaded successfully from \(url.lastPathComponent)")
                    self.logger.info("Compute units: \(computeUnits.rawValue)")

                    continuation.resume(returning: compiled)
                } catch {
                    self.logger.error("Failed to load model: \(error.localizedDescription)")
                    continuation.resume(throwing: MacFanError.modelLoadFailed(error))
                }
            }
        }
    }

    @discardableResult
    public func loadModelFromBundle(name: String = "FanPolicy", computeUnits: MLComputeUnits = .cpuAndNeuralEngine) async throws -> URL {
        // Resolve packaged resources explicitly. SwiftPM's generated accessor can
        // trap when its original build directory no longer exists.
        let packaged = Bundle.main.resourceURL?
            .appendingPathComponent("MacFan_MacFanApp.bundle", isDirectory: true)
            .appendingPathComponent(name + ".mlpackage", isDirectory: true)
        guard let url = packaged.flatMap({ FileManager.default.fileExists(atPath: $0.path) ? $0 : nil })
                ?? Bundle.main.url(forResource: name, withExtension: "mlpackage") else {
            throw MacFanError.modelLoadFailed(NSError(domain: "MacFan", code: -1, userInfo: [NSLocalizedDescriptionKey: "Model not found in bundle"]))
        }
        return try await loadModel(from: url, computeUnits: computeUnits)
    }

    // MARK: - Inference

    public func predict(policy: PersonalPolicy, input: ModelInput, context: CoolingContext = CoolingContext()) async throws -> ModelOutput {
        let startTime = CFAbsoluteTimeGetCurrent()

        return try await withCheckedThrowingContinuation { continuation in
            modelQueue.async {
                do {
                    guard let model = self.model else {
                        throw MacFanError.modelLoadFailed(NSError(domain: "MacFan", code: -1, userInfo: [NSLocalizedDescriptionKey: "Model not loaded"]))
                    }
                    try policy.validate()
                    guard input.calibration == policy.contrast else {
                        throw MacFanError.invalidSensorData("Fan signatures belong to a different profile.")
                    }
                    func profileArray(_ values: [Float], rows: Int = 1) throws -> MLFeatureValue {
                        let shape = [NSNumber(value: rows), NSNumber(value: values.count / rows)]
                        let array = try MLMultiArray(shape: shape, dataType: .float32)
                        array.dataPointer.copyMemory(from: values, byteCount: values.count * MemoryLayout<Float>.stride)
                        return MLFeatureValue(multiArray: array)
                    }
                    let listener = [policy.referenceGainDB[1], policy.referenceGainDB[2],
                                    policy.listenerScale]
                    let (micArray, tempArray, rpmArray, cmdArray, calArray) = try ModelArrayConversion.toMLMultiArrays(input)
                    let cooling = try MLMultiArray(shape: [1, 2], dataType: .float16)
                    cooling[0] = NSNumber(value: context.reference)
                    cooling[1] = NSNumber(value: context.heat)

                    let inputFeatures = try MLDictionaryFeatureProvider(dictionary: [
                        "mic_features": MLFeatureValue(multiArray: micArray),
                        "temp_history": MLFeatureValue(multiArray: tempArray),
                        "rpm_history": MLFeatureValue(multiArray: rpmArray),
                        "prev_commands": MLFeatureValue(multiArray: cmdArray),
                        "calibration": MLFeatureValue(multiArray: calArray),
                        "fan_spectra": try profileArray(policy.spectra.flatMap { $0 }, rows: 4),
                        "band_weights": try profileArray(policy.weights),
                        "listener": try profileArray(listener),
                        "cooling_context": MLFeatureValue(multiArray: cooling)
                    ])

                    let outputFeatures = try model.prediction(from: inputFeatures)

                    guard let fanTargets = outputFeatures.featureValue(for: "fan_targets")?.multiArrayValue,
                          let ambientEstimate = outputFeatures.featureValue(for: "ambient_estimate")?.multiArrayValue,
                          let fanContribution = outputFeatures.featureValue(for: "fan_contribution")?.multiArrayValue,
                          let thermalForecast = outputFeatures.featureValue(for: "thermal_forecast")?.multiArrayValue,
                          let uncertainty = outputFeatures.featureValue(for: "uncertainty")?.multiArrayValue else {
                        throw MacFanError.inferenceFailed(NSError(domain: "MacFan", code: -1, userInfo: [NSLocalizedDescriptionKey: "Missing output features"]))
                    }

                    // Check output shape, type and range before making a decision.
                    var output = try ModelArrayConversion.fromMLMultiArrays(
                        fanTargets: fanTargets,
                        ambientEstimate: ambientEstimate,
                        fanContribution: fanContribution,
                        uncertainty: uncertainty,
                        thermalForecast: thermalForecast,
                        historySamples: input.historySamples
                    )
                    try policy.checkRecentMasking(&output, input: input)

                    // Track timing
                    let elapsed = CFAbsoluteTimeGetCurrent() - startTime
                    self.lastInferenceTime = Date()
                    self.inferenceCount += 1
                    self.totalInferenceTime += elapsed

                    if self.inferenceCount % 100 == 0 {
                        let avgMs = (self.totalInferenceTime / Double(self.inferenceCount)) * 1000
                        self.logger.debug("Average inference time: \(String(format: "%.2f", avgMs))ms over \(self.inferenceCount) runs")
                    }

                    continuation.resume(returning: output)
                } catch {
                    self.logger.error("Inference failed: \(error.localizedDescription)")
                    continuation.resume(throwing: MacFanError.inferenceFailed(error))
                }
            }
        }
    }

    /// Device preferences for the shared ML Program. A plan cannot establish
    /// which device ran a particular prediction.
    @available(macOS 14.4, *)
    static func plannedDevices(for compiled: URL, computeUnits: MLComputeUnits = .cpuAndNeuralEngine) async throws -> String {
        let plan = try await MLComputePlan.load(contentsOf: compiled, configuration: configuration(computeUnits))
        guard case .program(let program) = plan.modelStructure, let main = program.functions["main"] else {
            throw MacFanError.invalidSensorData("Core ML plan has no main program.")
        }
        var devices = Set<String>()
        for op in main.block.operations where op.operatorName != "const" {
            guard let usage = plan.deviceUsage(for: op) else {
                devices.insert("Unassigned")
                continue
            }
            switch usage.preferred {
            case .cpu: devices.insert("CPU")
            case .gpu: devices.insert("GPU")
            case .neuralEngine: devices.insert("Neural Engine")
            @unknown default: devices.insert("Other")
            }
        }
        return devices.isEmpty ? "Unavailable" : devices.sorted().joined(separator: " + ")
    }

    // MARK: - Performance Stats

    public struct PerformanceStats: Sendable {
        public let inferenceCount: Int
        public let averageInferenceTimeMs: Double
        public let lastInferenceTime: Date?
    }

    public func getPerformanceStats() -> PerformanceStats {
        modelQueue.sync {
            PerformanceStats(inferenceCount: inferenceCount,
                             averageInferenceTimeMs: inferenceCount > 0 ? 1000 * totalInferenceTime / Double(inferenceCount) : 0,
                             lastInferenceTime: lastInferenceTime)
        }
    }

    public func resetStats() {
        modelQueue.sync {
            inferenceCount = 0
            totalInferenceTime = 0
            lastInferenceTime = nil
        }
    }
}

// MARK: - Inference loop

@MainActor
protocol PolicySensors: AnyObject {
    func getCurrentModelInput(calibration: [[Float]]) throws -> ModelInput?
    func validateFreshness() throws
    func readAllSensors() throws -> SensorSnapshot
    func recordCommand(left: Float, right: Float)
    func clearCommands()
}

extension SensorManager: PolicySensors {}

@MainActor
final class InferenceLoopManager {
    private let modelManager: ModelManager
    private let sensors: PolicySensors
    private let helper: HelperClientProtocol
    private var controller: AdaptiveController
    private var activeBoost = false
    private var timer: Timer?
    private var stepTask: Task<Void, Never>?
    private var mode: OperationMode = .observe
    private let thermalPressure: () -> Bool
    private let now: () -> Double
    private var recovering = false
    private var validSince: Double?
    private var lastStep: Double?
    private var hasPrediction = false
    var onWaiting: ((String) -> Void)?
    var onInference: ((ModelOutput, String) -> Void)?
    var onDecision: ((InferenceLogEntry) -> Void)?
    var onError: ((Error) -> Void)?

    init(modelManager: ModelManager, sensorManager: PolicySensors,
         policy: PersonalPolicy, helperClient: HelperClientProtocol,
         now: @escaping () -> Double = { HelperConfiguration.now },
         thermalPressure: @escaping () -> Bool = {
             let level = ProcessInfo.processInfo.thermalState
             return level == .serious || level == .critical
         }) {
        self.now = now
        self.thermalPressure = thermalPressure
        self.modelManager = modelManager
        sensors = sensorManager
        controller = AdaptiveController(policy: policy)
        helper = helperClient
    }

    func start(mode: OperationMode) {
        guard timer == nil, mode == .observe || mode == .adaptive else { return }
        self.mode = mode
        controller = AdaptiveController(policy: controller.policy)
        sensors.clearCommands()
        recovering = false
        validSince = nil
        lastStep = nil
        hasPrediction = false
        let interval = MacFanConstants.inferenceInterval
        let timer = Timer(fire: Date().addingTimeInterval(interval), interval: interval, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated { _ = self?.runInferenceStep() }
        }
        self.timer = timer
        RunLoop.main.add(timer, forMode: .common)
    }

    func cancel() {
        timer?.invalidate()
        timer = nil
        stepTask?.cancel()
    }

    func stopAndWait() async throws {
        cancel()
        await stepTask?.value
        try await releaseBoost()
    }

    private func releaseBoost() async throws {
        guard activeBoost else { return }
        do {
            guard try await helper.restoreSystemControl() else {
                throw MacFanError.helperCommandFailed("Automatic control was not confirmed.")
            }
            activeBoost = false
            sensors.clearCommands()
            controller.didRestoreAutomatic(at: now())
            onDecision?(.init(mode: mode, event: .restored, reason: "Automatic control confirmed.", controller: controller))
        } catch {
            onDecision?(.init(mode: mode, event: .failed, reason: error.localizedDescription, controller: controller))
            throw error
        }
    }

    @discardableResult
    func runInferenceStep() -> Task<Void, Never>? {
        guard timer != nil, stepTask == nil else { return nil }
        stepTask = Task {
            defer { stepTask = nil }
            var reading: SensorSnapshot?
            var prediction: ModelOutput?
            do {
                try Task.checkCancellation()
                let start = now()
                let previous = lastStep
                lastStep = start
                if let previous, !(0...1.5).contains(start - previous) {
                    throw MacFanError.sensorInterrupted("Predictions were interrupted.")
                }
                guard let input = try sensors.getCurrentModelInput(calibration: controller.policy.contrast) else {
                    if mode == .adaptive || hasPrediction || recovering {
                        throw MacFanError.sensorInterrupted("Waiting for fresh temperature and RPM readings.")
                    }
                    return
                }
                if recovering && mode == .adaptive && input.historySamples < MacFanConstants.historyLength {
                    throw MacFanError.sensorInterrupted("Rebuilding sensor history (\(input.historySamples)/\(MacFanConstants.historyLength)).")
                }
                let output = try await modelManager.predict(policy: controller.policy, input: input, context: controller.context)
                try Task.checkCancellation()
                let snapshot = try sensors.readAllSensors()
                reading = snapshot
                prediction = output
                try validateDecision(start: start)
                if recovering {
                    guard try await resumeIfReady(snapshot, output, start: start) else { return }
                }
                let action = controller.evaluate(output, snapshot: snapshot, now: now(),
                                                 thermalPressure: thermalPressure())
                let status: String
                let event: InferenceLogEntry.Event
                var applied: [Float]?
                switch action {
                case .automatic(let reason):
                    try await releaseBoost()
                    status = reason
                    event = .automatic
                case .boost(let targets):
                    let increase = zip(controller.commandRPM, controller.baselineRPM)
                        .map { "+\($0 - $1)" }.joined(separator: " / ")
                    if mode == .observe {
                        event = .wouldBoost
                        status = "Preview · \(increase) RPM vs baseline"
                    } else if !activeBoost {
                        // Establish the system baseline. Use a new inference after
                        // preparation, never issue a request based on stale sound.
                        activeBoost = true
                        try await helper.beginControl(adaptive: true)
                        controller.didPrepareBaseline()
                        event = .preparing
                        status = "Checking the automatic baseline"
                    } else {
                        let response = try await helper.setFanSpeeds(left: targets[0], right: targets[1])
                        guard response.success else {
                            throw MacFanError.helperCommandFailed(response.error ?? "Boost rejected.")
                        }
                        try Task.checkCancellation()
                        try validateDecision(start: start)
                        guard let left = response.leftActualRPM, let right = response.rightActualRPM else {
                            throw MacFanError.sensorInterrupted("Missing fan speed readback.")
                        }
                        try controller.didAcknowledgeCommand(actualRPM: [left, right], output: output)
                        sensors.recordCommand(left: targets[0], right: targets[1])
                        applied = targets
                        event = .acknowledged
                        status = "Boost requested · \(increase) RPM vs baseline"
                    }
                }
                onDecision?(.init(mode: mode, event: event, reason: status, controller: controller,
                                  snapshot: snapshot, output: output, applied: applied))
                try Task.checkCancellation()
                hasPrediction = true
                onInference?(output, status)
            } catch MacFanError.sensorInterrupted(let reason), MacFanError.adaptiveThermalHold(let reason) {
                guard !Task.isCancelled else { return }
                do {
                    try await pauseForSensors(reason)
                } catch {
                    await fail(error, reading, prediction)
                }
            } catch is CancellationError {
                // stopAndWait releases the session after cancellation.
                if !Task.isCancelled { await fail(MacFanError.leaseExpired, reading, prediction) }
            } catch {
                await fail(error, reading, prediction)
            }
        }
        return stepTask
    }

    private func validateDecision(start: Double) throws {
        try sensors.validateFreshness()
        guard (0..<1).contains(now() - start) else {
            throw MacFanError.sensorInterrupted("The prediction is too old.")
        }
    }

    private func pauseForSensors(_ reason: String) async throws {
        validSince = nil
        if !recovering {
            try await releaseBoost()
            guard !Task.isCancelled else { return }
            controller = AdaptiveController(policy: controller.policy)
            sensors.clearCommands()
            recovering = true
            onDecision?(.init(mode: mode, event: .paused, reason: reason, controller: controller))
        }
        onWaiting?(reason)
    }

    private func resumeIfReady(_ snapshot: SensorSnapshot, _ output: ModelOutput, start: Double) async throws -> Bool {
        if mode == .adaptive {
            if let reason = controller.safetyHold(snapshot, thermalPressure: thermalPressure()) {
                throw MacFanError.sensorInterrupted(reason)
            }
            // Keep the five-second automatic cooldown even if the audio
            // recovers instantly. A second gap restarts this interval.
            let firstValid = validSince ?? now()
            validSince = firstValid
            guard now() - firstValid >= 5 else {
                onWaiting?("Checking for five seconds of stable readings.")
                return false
            }
            let status = try await helper.getStatus()
            try Task.checkCancellation()
            try status.validateAutomatic(for: controller.policy)
            try validateDecision(start: start)
            if let reason = controller.safetyHold(status.snapshot, thermalPressure: thermalPressure()) {
                throw MacFanError.sensorInterrupted(reason)
            }
        }
        recovering = false
        onDecision?(.init(mode: mode, event: .resumed, reason: "Fresh readings confirmed. Rechecking cooling headroom.",
                          controller: controller, snapshot: snapshot, output: output))
        return true
    }

    private func fail(_ cause: Error, _ snapshot: SensorSnapshot?, _ output: ModelOutput?) async {
        onDecision?(.init(mode: mode, event: .failed, reason: cause.localizedDescription,
                          controller: controller, snapshot: snapshot, output: output))
        timer?.invalidate()
        timer = nil
        do { try await releaseBoost() }
        catch {
            onError?(MacFanError.helperCommandFailed("\(cause.localizedDescription) Restoration pending. \(error.localizedDescription)"))
            return
        }
        onError?(cause)
    }
}
