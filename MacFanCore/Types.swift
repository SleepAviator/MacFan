import Foundation
import CoreML
import Accelerate
import IOKit

// MARK: - Constants

public enum MacFanConstants {
    // Sensor configuration
    public static let temperatureSensorCount = 12
    public static let fanCount = 2
    public static let historyLength = 60  // 60 seconds at 1Hz
    public static let minimumHistory = 5  // Complete recent mean before the first proposal
    public static let commandHistoryLength = 10
    public static let inferenceInterval: TimeInterval = 0.5  // 2Hz

    // Audio configuration
    public static let sampleRate: Double = 16000
    public static let melBandCount = 40
    public static let frameCount = 100  // 1 second at 10ms hop
    public static let hopSize = 160  // 10ms at 16kHz
    public static let fftSize = 512

    // Thermal limits (Celsius)
    public static let thermalGuardThreshold: Double = 90.0
    public static let validatedTempRange: ClosedRange<Double> = 0.0...95.0

    // Safety
    public static let commandLeaseDuration: TimeInterval = 2.0
    public static let minFanSpeed: Float = 0.0
    public static let maxFanSpeed: Float = 1.0

    // Calibration
    public static let calibrationSweepSteps: [Float] = [0.25, 0.5, 0.75, 1.0]
    public static let calibrationStepTimeout: TimeInterval = 15.0
    public static let calibrationStableSamples = 10
    public static let calibrationRPMTolerance = 150
    public static let calibrationCooldownLimit = thermalGuardThreshold - 10
    public static let calibrationBackgroundDuration: TimeInterval = 30.0
}

// MARK: - Sensor Data

public struct TemperatureReading: Codable, Sendable {
    public let timestamp: Date
    public let cpuTemp: Double      // Hottest CPU sensor
    public let gpuTemp: Double      // Hottest GPU sensor
    public let coreTemps: [Double]  // Eight performance cores, in MacHardware.performanceKeys order
    public let proximityTemp: Double? // Optional Tm0P mainboard; not a measured case-surface temperature
    public let efficiencyTemps: [Double]?

    public init(timestamp: Date = Date(), cpuTemp: Double, gpuTemp: Double, coreTemps: [Double], proximityTemp: Double? = nil, efficiencyTemps: [Double]? = nil) {
        self.timestamp = timestamp
        self.cpuTemp = cpuTemp
        self.gpuTemp = gpuTemp
        self.coreTemps = coreTemps
        self.proximityTemp = proximityTemp
        self.efficiencyTemps = efficiencyTemps
    }

    // On the M1 Max, a raw zero plus the sensor offset reads as 9.2°C.
    static func isGPUPlaceholder(_ value: Double) -> Bool {
        abs(value - 9.2) <= 0.001
    }

    public var hasGPUReading: Bool {
        gpuTemp.isFinite && gpuTemp > 0 && gpuTemp < 125 && !Self.isGPUPlaceholder(gpuTemp)
    }

    public var allTemps: [Double] {
        [cpuTemp, gpuTemp] + coreTemps + (efficiencyTemps ?? [])
    }
}

public struct FanReading: Codable, Sendable {
    public let timestamp: Date
    public let leftActualRPM: Int
    public let rightActualRPM: Int
    public let leftTargetRPM: Int
    public let rightTargetRPM: Int

    public init(timestamp: Date = Date(), leftActualRPM: Int, rightActualRPM: Int, leftTargetRPM: Int, rightTargetRPM: Int) {
        self.timestamp = timestamp
        self.leftActualRPM = leftActualRPM
        self.rightActualRPM = rightActualRPM
        self.leftTargetRPM = leftTargetRPM
        self.rightTargetRPM = rightTargetRPM
    }

    public var actualRPMs: [Int] { [leftActualRPM, rightActualRPM] }
    public var targetRPMs: [Int] { [leftTargetRPM, rightTargetRPM] }

    /// Includes a coasting fan but never interprets tachometer overshoot as
    /// a request beyond the hardware maximum.
    public func automaticFloor(minimum: [Int], maximum: [Int]) throws -> [Int] {
        guard minimum == [1200, 1200], maximum == [5779, 6241],
              (0..<2).allSatisfy({ (0...maximum[$0]).contains(targetRPMs[$0]) &&
                                  (0...maximum[$0] + 150).contains(actualRPMs[$0]) }) else {
            throw MacFanError.invalidSensorData("Invalid automatic fan speeds or hardware limits.")
        }
        return (0..<2).map { i in
            min(maximum[i], max(minimum[i], actualRPMs[i], targetRPMs[i]))
        }
    }

    /// Once a command settles, both targets must continue to match the
    /// controller's acknowledgement. Actual rotor speeds can lag the targets.
    public func matchesTargets(_ expected: [Int]) -> Bool {
        expected.count == 2 && zip(expected, targetRPMs).allSatisfy { requested, reported in
            (0...20000).contains(requested) && (requested - 5...requested + 5).contains(reported)
        }
    }
}

public struct SensorSnapshot: Codable, Sendable {
    public let timestamp: Date
    public let temperatures: TemperatureReading
    public let fans: FanReading

    public init(timestamp: Date = Date(), temperatures: TemperatureReading, fans: FanReading) {
        self.timestamp = timestamp
        self.temperatures = temperatures
        self.fans = fans
    }
}

// MARK: - Model I/O (using arrays instead of MLMultiArray for Sendable)

public struct ModelInput: Sendable {
    public let micFeatures: [[Float]]       // [40][100]
    public let tempHistory: [[Float]]       // [12][60]
    public let rpmHistory: [[Float]]        // [2][60]
    public let prevCommands: [[Float]]      // [2][10]
    public let calibration: [[Float]]       // [2][40]

    public let historySamples: Int

    public init(micFeatures: [[Float]], tempHistory: [[Float]], rpmHistory: [[Float]], prevCommands: [[Float]],
                calibration: [[Float]], historySamples: Int = MacFanConstants.historyLength) {
        self.historySamples = historySamples
        self.micFeatures = micFeatures
        self.tempHistory = tempHistory
        self.rpmHistory = rpmHistory
        self.prevCommands = prevCommands
        self.calibration = calibration
    }
}

public struct ModelOutput: Codable, Sendable {
    public let fanTargets: [Float]           // [left, right] normalized 0-1
    public let ambientEstimate: [Float]      // 40 mel bands
    public internal(set) var recentMaskingDB: Float? // Short-window veto, never extra credit
    public let fanContribution: [[Float]]    // [2][40] per-fan contribution
    public let uncertainty: [Float]          // [left, right]

    public let thermalForecast: [Float]       // Mean internal °C over the next 5 and 120 seconds
    public let historySamples: Int

    public init(fanTargets: [Float], ambientEstimate: [Float], fanContribution: [[Float]], uncertainty: [Float],
                thermalForecast: [Float], historySamples: Int = MacFanConstants.historyLength) {
        self.thermalForecast = thermalForecast
        self.historySamples = historySamples
        self.fanTargets = fanTargets
        self.ambientEstimate = ambientEstimate
        self.fanContribution = fanContribution
        self.uncertainty = uncertainty
    }

    public var leftTarget: Float { fanTargets[0] }
    public var rightTarget: Float { fanTargets[1] }
    public var leftUncertainty: Float { uncertainty[0] }
    public var rightUncertainty: Float { uncertainty[1] }
}

// MARK: - MLMultiArray Conversion Helpers

public enum ModelArrayConversion {
    public static func toMLMultiArrays(_ input: ModelInput) throws -> (micFeatures: MLMultiArray, tempHistory: MLMultiArray, rpmHistory: MLMultiArray, prevCommands: MLMultiArray, calibration: MLMultiArray) {
        let micArray = try arrayToMLMultiArray(input.micFeatures, shape: [1, MacFanConstants.melBandCount, MacFanConstants.frameCount])
        let tempArray = try arrayToMLMultiArray(input.tempHistory, shape: [1, MacFanConstants.temperatureSensorCount, MacFanConstants.historyLength])
        let rpmArray = try arrayToMLMultiArray(input.rpmHistory, shape: [1, MacFanConstants.fanCount, MacFanConstants.historyLength])
        let cmdArray = try arrayToMLMultiArray(input.prevCommands, shape: [1, MacFanConstants.fanCount, MacFanConstants.commandHistoryLength])
        let calArray = try arrayToMLMultiArray(input.calibration, shape: [1, MacFanConstants.fanCount, MacFanConstants.melBandCount])
        return (micArray, tempArray, rpmArray, cmdArray, calArray)
    }

    public static func fromMLMultiArrays(
        fanTargets: MLMultiArray,
        ambientEstimate: MLMultiArray,
        fanContribution: MLMultiArray,
        uncertainty: MLMultiArray,
        thermalForecast: MLMultiArray,
        historySamples: Int
    ) throws -> ModelOutput {
        // Core ML outputs can have padded strides. Never assume a dense buffer.
        func read(_ array: MLMultiArray, _ shape: [Int]) throws -> [Float] {
            guard array.dataType == .float16, array.shape.map({ $0.intValue }) == shape else {
                throw MacFanError.invalidSensorData("Incompatible policy output.")
            }
            // Every output has a singleton batch and either one vector or
            // two fan rows. Read the half-precision storage without boxing
            // every scalar as NSNumber. Respect row and channel padding.
            let columns = shape.last!
            let rows = array.count / columns
            let values = try array.withUnsafeMutableBytes { bytes, strides in
                let buffer = bytes.bindMemory(to: Float16.self)
                let rowStride = strides[strides.count - 2]
                let columnStride = strides[strides.count - 1]
                guard rowStride >= 0, rowStride <= buffer.count || rows == 1,
                      columnStride > 0, columnStride <= buffer.count / (columns - 1),
                      rows == 1 || rowStride > (columns - 1) * columnStride,
                      (rows - 1) * rowStride + (columns - 1) * columnStride < buffer.count else {
                    throw MacFanError.invalidSensorData("Incompatible policy output strides.")
                }
                var result = [Float]()
                result.reserveCapacity(rows * columns)
                for row in 0..<rows {
                    for column in 0..<columns {
                        result.append(Float(buffer[row * rowStride + column * columnStride]))
                    }
                }
                return result
            }
            guard values.allSatisfy({ $0.isFinite }) else {
                throw MacFanError.invalidSensorData("Non-finite policy output.")
            }
            return values
        }
        let targets = try read(fanTargets, [1, 2])
        let risk = try read(uncertainty, [1, 2])
        guard (targets + risk).allSatisfy({ (0...1).contains($0) }) else {
            throw MacFanError.invalidSensorData("Policy output outside the unit interval.")
        }
        let forecasts = try read(thermalForecast, [1, 2])
        guard forecasts.allSatisfy({ (0...125).contains($0) }),
              (MacFanConstants.minimumHistory...MacFanConstants.historyLength).contains(historySamples) else {
            throw MacFanError.invalidSensorData("Invalid internal temperature prediction or history.")
        }
        let contributions = try read(fanContribution, [1, 2, 40])
        return ModelOutput(fanTargets: targets, ambientEstimate: try read(ambientEstimate, [1, 40]),
            fanContribution: [Array(contributions.prefix(40)), Array(contributions.suffix(40))], uncertainty: risk,
            thermalForecast: forecasts, historySamples: historySamples)
    }

    private static func arrayToMLMultiArray(_ array: [[Float]], shape: [Int]) throws -> MLMultiArray {
        guard array.count == shape[1], array.allSatisfy({ $0.count == shape[2] }) else {
            throw MacFanError.invalidSensorData("Incorrectly shaped model input.")
        }
        let nsShape = shape.map { NSNumber(value: $0) }
        let mlArray = try MLMultiArray(shape: nsShape, dataType: .float16)
        let ptr = mlArray.dataPointer.bindMemory(to: Float16.self, capacity: shape.reduce(1, *))

        var index = 0
        for row in array {
            for value in row {
                let converted = Float16(value)
                guard converted.isFinite else { throw MacFanError.invalidSensorData("Non-finite model input.") }
                ptr[index] = converted
                index += 1
            }
        }
        return mlArray
    }
}

// MARK: - Calibration

public struct FanSpectralSignature: Codable, Sendable {
    public let fanIndex: Int  // 0 = left, 1 = right
    public let melSpectra: [[Float]]  // [speedSteps][40] - spectrum at each calibration speed
    public let speedSteps: [Float]    // Measured fractions of each fan's maximum, ascending
    public let timestamp: Date

    public init(fanIndex: Int, melSpectra: [[Float]], speedSteps: [Float], timestamp: Date = Date()) {
        self.fanIndex = fanIndex
        self.melSpectra = melSpectra
        self.speedSteps = speedSteps
        self.timestamp = timestamp
    }
}

public struct CalibrationProfile: Codable, Sendable {
    public let version: Int
    public let timestamp: Date
    public let leftSignature: FanSpectralSignature
    public let rightSignature: FanSpectralSignature
    public let combinedSpectra: [[Float]]  // [speedSteps][40] both fans together
    public let ambientBaseline: [Float]    // 40 mel bands of the room and Mac under system control
    public let jndThreshold: Float?         // Just-noticeable difference (0-1 normalized)
    public let tooLoudThreshold: Float?     // "Too loud" threshold (0-1 normalized)
    public let maxSafeRPM: [Int]           // Per-fan hardware maximum
    public let pairedSessionID: String?    // Optional for backward-compatible legacy profiles

    public init(version: Int = 1, timestamp: Date = Date(), leftSignature: FanSpectralSignature, rightSignature: FanSpectralSignature, combinedSpectra: [[Float]], ambientBaseline: [Float], jndThreshold: Float?, tooLoudThreshold: Float?, maxSafeRPM: [Int], pairedSessionID: String? = nil) {
        self.version = version
        self.timestamp = timestamp
        self.leftSignature = leftSignature
        self.rightSignature = rightSignature
        self.combinedSpectra = combinedSpectra
        self.ambientBaseline = ambientBaseline
        self.jndThreshold = jndThreshold
        self.tooLoudThreshold = tooLoudThreshold
        self.maxSafeRPM = maxSafeRPM
        self.pairedSessionID = pairedSessionID
    }

    public var calibrationMatrix: [[Float]] {
        // Returns (2, 40) matrix for model input
        // Use the 100% speed spectrum for each fan as the signature
        let leftMax = leftSignature.melSpectra.last ?? Array(repeating: 0, count: MacFanConstants.melBandCount)
        let rightMax = rightSignature.melSpectra.last ?? Array(repeating: 0, count: MacFanConstants.melBandCount)
        return [leftMax, rightMax]
    }
}

// MARK: - App State

public enum OperationMode: String, CaseIterable, Codable, Sendable, Identifiable {
    case observe = "Observe"
    case adaptive = "Adaptive"
    case calibrate = "Calibrate"
    case system = "Return to System"

    public var id: String { rawValue }
    public var displayName: String { rawValue }
    public var systemImage: String {
        switch self {
        case .observe: return "eye"
        case .adaptive: return "brain.head.profile"
        case .calibrate: return "slider.horizontal.3"
        case .system: return "gear"
        }
    }
}

/// Bounded local diagnostics omit audio, spectra and individual core traces.
/// A successful request confirms the target readback, not the rotor speed.
public struct InferenceLogEntry: Codable, Sendable {
    public enum Event: String, Codable, Sendable {
        case automatic, wouldBoost, preparing, acknowledged, restored, paused, resumed, failed
    }
    public let timestamp: Date
    public let mode: OperationMode
    public let event: Event
    public let reason: String
    public let cpuC: Double?
    public let gpuC: Double?
    public let actualRPM: [Int]?
    public let targetRPM: [Int]?
    public let baselineRPM: [Int]?
    public let historySamples: Int?
    public let forecastC: [Float]?
    public let proposal: Float?
    public let maskingBudgetDB: Float?
    public let effectiveLimit: Float?
    public let heatLoad: Float?
    public let automaticReference: Float?
    public let incrementalLimit: Float?
    public let estimatedChangeDB: Float?
    public let measuredSpeedChangeDB: Float?
    public let guardedChangeDB: Float?
    public let guardedMaskingDB: Float?
    public let rpmReserve: [Int]?
    /// Guarded Observe target after rounding. Never a hardware acknowledgement.
    public let previewRPM: [Int]?
    public let acknowledgedRPM: [Int]?

    public init(mode: OperationMode, event: Event, reason: String, controller: AdaptiveController,
                snapshot: SensorSnapshot? = nil, output: ModelOutput? = nil, applied: [Float]? = nil) {
        timestamp = Date()
        self.mode = mode
        self.event = event
        self.reason = reason
        cpuC = snapshot?.temperatures.cpuTemp
        gpuC = snapshot?.temperatures.hasGPUReading == true ? snapshot?.temperatures.gpuTemp : nil
        actualRPM = snapshot?.fans.actualRPMs
        targetRPM = snapshot?.fans.targetRPMs
        baselineRPM = controller.baselineRPM.isEmpty ? nil : controller.baselineRPM
        historySamples = output?.historySamples
        forecastC = output?.thermalForecast
        proposal = output?.fanTargets.min()
        maskingBudgetDB = output.map { controller.policy.roomBudget(for: $0) }
        effectiveLimit = controller.effectiveLimit
        heatLoad = output == nil ? nil : controller.context.heat
        automaticReference = snapshot == nil ? nil : controller.decisionReference
        incrementalLimit = controller.incrementalLimit
        estimatedChangeDB = event == .acknowledged || event == .wouldBoost ? controller.estimatedChangeDB : nil
        measuredSpeedChangeDB = snapshot == nil ? nil : controller.measuredSpeedChangeDB
        guardedChangeDB = estimatedChangeDB == nil ? nil : controller.guardedChangeDB
        guardedMaskingDB = guardedChangeDB == nil ? nil : controller.guardedMaskingDB
        rpmReserve = estimatedChangeDB == nil ? nil : controller.rpmReserve
        previewRPM = mode == .observe && event == .wouldBoost ? controller.commandRPM : nil
        if event == .acknowledged, let applied {
            acknowledgedRPM = zip(applied, controller.policy.maxRPM).map {
                Int((Double($0) * Double($1)).rounded())
            }
        } else {
            acknowledgedRPM = nil
        }
    }
}

public struct HelperResponse: Codable, Sendable {
    public let success: Bool
    public let leftActualRPM: Int?
    public let rightActualRPM: Int?
    public let error: String?
    public let leaseExpiresAt: Date?

    public init(success: Bool, leftActualRPM: Int? = nil, rightActualRPM: Int? = nil, error: String? = nil, leaseExpiresAt: Date? = nil) {
        self.success = success
        self.leftActualRPM = leftActualRPM
        self.rightActualRPM = rightActualRPM
        self.error = error
        self.leaseExpiresAt = leaseExpiresAt
    }
}

// MARK: - Errors

public enum MacFanError: Error, LocalizedError, Sendable {
    case smcUnavailable
    case smcReadFailed(key: String, code: Int32)
    case smcWriteFailed(key: String, code: Int32)
    case audioEngineFailed(Error)
    case microphonePermissionDenied
    case modelLoadFailed(Error)
    case inferenceFailed(Error)
    case helperConnectionFailed
    case helperCommandFailed(String)
    case calibrationFailed(String)
    case invalidSensorData(String)
    /// A missing live input. Configuration, model and helper errors must never use this path.
    case sensorInterrupted(String)
    case adaptiveThermalHold(String)
    case thermalGuardTriggered(Double)
    case leaseExpired
    case invalidTemperatureRange

    public var errorDescription: String? {
        switch self {
        case .smcUnavailable: return "SMC interface unavailable"
        case .smcReadFailed(let key, let code): return "SMC read failed for \(key): \(code)"
        case .smcWriteFailed(let key, let code): return "SMC write failed for \(key): \(code)"
        case .audioEngineFailed(let err): return "Audio engine error: \(err.localizedDescription)"
        case .microphonePermissionDenied: return "Microphone permission denied"
        case .modelLoadFailed(let err): return "Model load failed: \(err.localizedDescription)"
        case .inferenceFailed(let err): return "Inference failed: \(err.localizedDescription)"
        case .helperConnectionFailed: return "Helper connection failed"
        case .helperCommandFailed(let msg): return msg.hasPrefix("Helper command failed:") ? msg : "Helper command failed: \(msg)"
        case .calibrationFailed(let msg): return msg.hasPrefix("Calibration failed:") ? msg : "Calibration failed: \(msg)"
        case .sensorInterrupted(let msg), .adaptiveThermalHold(let msg): return msg
        case .invalidSensorData(let msg): return "Invalid sensor data: \(msg)"
        case .thermalGuardTriggered(let temp):
            return String(format: "Fan control stopped at %.1f°C. Let the Mac cool before retrying.", temp)
        case .leaseExpired: return "Command lease expired"
        case .invalidTemperatureRange: return "Temperature outside validated range"
        }
    }
}
