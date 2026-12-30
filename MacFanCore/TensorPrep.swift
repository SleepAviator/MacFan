import Foundation
import CoreML
import Accelerate

// MARK: - Tensor Preparation

public final class TensorPreparator: Sendable {
    // Normalization constants (computed from calibration data)
    public struct NormalizationStats: Codable, Sendable {
        public let tempMean: [Float]      // 12 sensors
        public let tempStd: [Float]
        public let rpmMean: [Float]       // 2 fans
        public let rpmStd: [Float]
        public let micMean: [Float]       // 40 mel bands
        public let micStd: [Float]

        public init(
            tempMean: [Float], tempStd: [Float],
            rpmMean: [Float], rpmStd: [Float],
            micMean: [Float], micStd: [Float]
        ) {
            self.tempMean = tempMean
            self.tempStd = tempStd
            self.rpmMean = rpmMean
            self.rpmStd = rpmStd
            self.micMean = micMean
            self.micStd = micStd
        }

        public static let `default` = NormalizationStats(
            tempMean: Array(repeating: 50.0, count: MacFanConstants.temperatureSensorCount),
            tempStd: Array(repeating: 15.0, count: MacFanConstants.temperatureSensorCount),
            rpmMean: Array(repeating: 3000.0, count: MacFanConstants.fanCount),
            rpmStd: Array(repeating: 1500.0, count: MacFanConstants.fanCount),
            micMean: Array(repeating: -20.0, count: MacFanConstants.melBandCount),
            micStd: Array(repeating: 10.0, count: MacFanConstants.melBandCount)
        )
    }

    private let stats: NormalizationStats
    private let maxRPM: [Int]  // Per-fan max RPM from calibration

    public init(stats: NormalizationStats = .default, maxRPM: [Int] = [6000, 6000]) {
        self.stats = stats
        self.maxRPM = maxRPM
    }

    // MARK: - Public API

    /// Build ModelInput (with arrays) from sensor history and calibration
    public func makeModelInput(
        micFeatures: [[Float]],                    // (40, 100)
        tempHistory: [TemperatureReading],         // 5–60 samples
        rpmHistory: [FanReading],                  // 5–60 samples
        prevCommands: [[Float]],                   // (2, 10) - last 10 commands per fan
        calibration: [[Float]]
    ) throws -> ModelInput {

        // Validate input lengths
        guard (MacFanConstants.minimumHistory...MacFanConstants.historyLength).contains(tempHistory.count),
              tempHistory.count == rpmHistory.count else {
            throw MacFanError.invalidSensorData("Need 5–60 paired temperature and fan samples.")
        }
        guard prevCommands.count == MacFanConstants.fanCount,
              prevCommands.allSatisfy({ $0.count == MacFanConstants.commandHistoryLength }) else {
            throw MacFanError.invalidSensorData("Prev commands shape mismatch")
        }

        // Build mic features: [40][100] with normalization
        let micArray = try makeMicFeatures(micFeatures)

        // Build temp history: [12][60] with normalization
        let tempArray = try makeTempHistory(tempHistory)

        // Build RPM history: [2][60] with normalization
        let rpmArray = try makeRPMHistory(rpmHistory)

        // Build prev commands: [2][10] (already normalized 0-1)
        let cmdArray = prevCommands

        // Build calibration: [2][40]
        let calArray = calibration

        return ModelInput(
            micFeatures: micArray,
            tempHistory: tempArray,
            rpmHistory: rpmArray,
            prevCommands: cmdArray,
            calibration: calArray,
            historySamples: tempHistory.count
        )
    }

    /// Convert ModelInput to MLMultiArrays for Core ML inference
    public func modelInputToMLArrays(_ input: ModelInput) throws -> (micFeatures: MLMultiArray, tempHistory: MLMultiArray, rpmHistory: MLMultiArray, prevCommands: MLMultiArray, calibration: MLMultiArray) {
        return try ModelArrayConversion.toMLMultiArrays(input)
    }

    // MARK: - Individual Array Builders (normalized)

    private func makeMicFeatures(_ features: [[Float]]) throws -> [[Float]] {
        guard features.count == MacFanConstants.melBandCount,
              features.allSatisfy({ $0.count == MacFanConstants.frameCount }) else {
            throw MacFanError.invalidSensorData("Mic features shape mismatch")
        }

        var result = [[Float]](repeating: Array(repeating: 0, count: MacFanConstants.frameCount), count: MacFanConstants.melBandCount)

        for m in 0..<MacFanConstants.melBandCount {
            for t in 0..<MacFanConstants.frameCount {
                let normalized = (features[m][t] - stats.micMean[m]) / stats.micStd[m]
                result[m][t] = normalized
            }
        }
        return result
    }

    private func makeTempHistory(_ history: [TemperatureReading]) throws -> [[Float]] {
        guard history.allSatisfy({ $0.allTemps.count == MacFanConstants.temperatureSensorCount }) else {
            throw MacFanError.invalidSensorData("Configured temperature channels do not match the model shape.")
        }
        var result = [[Float]](repeating: Array(repeating: 0, count: history.count), count: MacFanConstants.temperatureSensorCount)

        for (t, sample) in history.enumerated() {
            var values = sample.allTemps
            if !sample.hasGPUReading {
                guard TemperatureReading.isGPUPlaceholder(sample.gpuTemp) else {
                    throw MacFanError.invalidSensorData("Invalid GPU temperature.")
                }
                // The personal graph reduces temperatures to a mean. Giving the
                // missing slot the other 11 channels' mean excludes it exactly.
                // Never use that historical reduction to authorize a live boost.
                let valid = [sample.cpuTemp] + values.dropFirst(2)
                values[1] = valid.reduce(0, +) / Double(valid.count)
            }
            for (s, temp) in values.enumerated() {
                result[s][t] = (Float(temp) - stats.tempMean[s]) / stats.tempStd[s]
            }
        }
        return completeHistory(result)
    }

    // During startup the graph only needs means over the 20 s and 60 s
    // windows. Filling their missing prefix with the observed channel mean
    // yields the exact available mean and leaves all recent samples intact.
    private func completeHistory(_ rows: [[Float]]) -> [[Float]] {
        guard rows[0].count < MacFanConstants.historyLength else { return rows }
        return rows.map { row in
            let mean = row.reduce(0, +) / Float(row.count)
            return Array(repeating: mean, count: MacFanConstants.historyLength - row.count) + row
        }
    }

    private func makeRPMHistory(_ history: [FanReading]) throws -> [[Float]] {
        var result = [[Float]](repeating: Array(repeating: 0, count: history.count), count: MacFanConstants.fanCount)

        for f in 0..<MacFanConstants.fanCount {
            for t in history.indices {
                let rpm = Float(history[t].actualRPMs[f])
                let normalized = (rpm - stats.rpmMean[f]) / stats.rpmStd[f]
                result[f][t] = normalized
            }
        }
        return completeHistory(result)
    }

    // MARK: - RPM Conversion

    /// Convert normalized fan targets (0-1) to actual RPM commands
    public func normalizedToRPM(_ targets: [Float]) -> [Int] {
        return zip(targets, maxRPM).map { target, maxRPM in
            Int(round(clamp(target, 0, 1) * Float(maxRPM)))
        }
    }

    /// Convert actual RPM to normalized (0-1)
    public func rpmToNormalized(_ rpms: [Int]) -> [Float] {
        return zip(rpms, maxRPM).map { rpm, maxRPM in
            clamp(Float(rpm) / Float(maxRPM), 0, 1)
        }
    }
}

// MARK: - Sensor Buffer Management

public final class SensorBuffer: @unchecked Sendable {
    private var tempBuffer: [TemperatureReading] = []
    private var rpmBuffer: [FanReading] = []
    private var commandBuffer: [[Float]] = Array(repeating: Array(repeating: 0, count: MacFanConstants.commandHistoryLength), count: MacFanConstants.fanCount)
    private let lock = NSLock()

    public init() {}

    public func appendTemperature(_ reading: TemperatureReading) {
        lock.lock()
        defer { lock.unlock() }
        tempBuffer.append(reading)
        if tempBuffer.count > MacFanConstants.historyLength {
            tempBuffer.removeFirst(tempBuffer.count - MacFanConstants.historyLength)
        }
    }

    public func appendFanReading(_ reading: FanReading) {
        lock.lock()
        defer { lock.unlock() }
        rpmBuffer.append(reading)
        if rpmBuffer.count > MacFanConstants.historyLength {
            rpmBuffer.removeFirst(rpmBuffer.count - MacFanConstants.historyLength)
        }
    }

    public func appendCommand(_ left: Float, _ right: Float) {
        lock.lock()
        defer { lock.unlock() }
        for f in 0..<MacFanConstants.fanCount {
            commandBuffer[f].append(f == 0 ? left : right)
            if commandBuffer[f].count > MacFanConstants.commandHistoryLength {
                commandBuffer[f].removeFirst(commandBuffer[f].count - MacFanConstants.commandHistoryLength)
            }
        }
    }

    public func getTemperatureHistory() -> [TemperatureReading] {
        lock.lock()
        defer { lock.unlock() }
        return Array(tempBuffer)
    }

    public func getRPMHistory() -> [FanReading] {
        lock.lock()
        defer { lock.unlock() }
        return Array(rpmBuffer)
    }

    public func getCommandHistory() -> [[Float]] {
        lock.lock()
        defer { lock.unlock() }
        return commandBuffer
    }

    public func clearCommands() {
        lock.lock()
        defer { lock.unlock() }
        commandBuffer = Array(repeating: Array(repeating: 0, count: MacFanConstants.commandHistoryLength),
                              count: MacFanConstants.fanCount)
    }

    public var isReady: Bool {
        lock.lock()
        defer { lock.unlock() }
        return tempBuffer.count >= MacFanConstants.minimumHistory && rpmBuffer.count == tempBuffer.count
    }

    public func reset() {
        lock.lock()
        defer { lock.unlock() }
        tempBuffer.removeAll()
        rpmBuffer.removeAll()
        commandBuffer = Array(repeating: Array(repeating: 0, count: MacFanConstants.commandHistoryLength), count: MacFanConstants.fanCount)
    }
}

// MARK: - Helpers

private func clamp<T: Comparable>(_ value: T, _ min: T, _ max: T) -> T {
    Swift.max(min, Swift.min(max, value))
}
