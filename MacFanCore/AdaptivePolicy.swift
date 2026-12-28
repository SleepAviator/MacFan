import Foundation

/// Both values are fractions. The reference comes only from automatic fan
/// readings, never from our own commands. Heat tracks internal load over time.
public struct CoolingContext: Sendable {
    public fileprivate(set) var reference: Float = 0.25
    public fileprivate(set) var heat: Float = 0
    public init() {}
}

public enum ListeningRating: String, Codable, CaseIterable, Sendable {
    case unnoticed = "Unnoticed"
    case noticeable = "Noticeable"
    case tooLoud = "Too loud"
}

/// Only acoustic measurements vary by Mac. Controller
/// constants and hardware limits cannot be overridden by a profile file.
public struct PersonalPolicy: Codable, Sendable {
    public let id: String
    public let version: Int
    public let model: String
    public let maxRPM: [Int]
    public let speeds: [Float]
    public let ratings: [ListeningRating] // Archived with earlier profiles, never used to grant a boost.
    public let spectra: [[Float]]
    public let contrast: [[Float]]
    public let weights: [Float]
    public let referenceGainDB: [Float]
    public let listenerScale: Float
    public var maskingMarginDB: Float { 3 }
    public var startC: Float { 50 }
    public var changeBudgetDB: Float { 0.6 }
    public var maxAdditionalFraction: Float { 0.08 }
    public init(id: String, maxRPM: [Int], ratings: [ListeningRating], spectra: [[Float]],
                contrast: [[Float]], weights: [Float], referenceGainDB: [Float], listenerScale: Float) throws {
        self.id = id
        version = 5
        model = MacHardware.supportedModel
        self.maxRPM = maxRPM
        speeds = MacFanConstants.calibrationSweepSteps
        self.ratings = ratings
        self.spectra = spectra
        self.contrast = contrast
        self.weights = weights
        self.referenceGainDB = referenceGainDB
        self.listenerScale = listenerScale
        try validate()
    }

    public static func load(from url: URL) throws -> Self {
        let policy = try JSONDecoder().decode(Self.self, from: Data(contentsOf: url))
        try policy.validate()
        return policy
    }

    public func validate() throws {
        func isSpectrum(_ row: [Float]) -> Bool {
            row.count == 40 && row.allSatisfy { $0.isFinite && (-100...30).contains($0) }
        }
        guard version == 5, !id.isEmpty, model == MacHardware.supportedModel,
              maxRPM == [5779, 6241], speeds == MacFanConstants.calibrationSweepSteps,
              (ratings.isEmpty || ratings.count == speeds.count), (0...1).contains(listenerScale),
              spectra.count == 4, spectra.allSatisfy(isSpectrum),
              zip(spectra, spectra.dropFirst()).allSatisfy({ zip($0, $1).allSatisfy(<=) }),
              contrast.count == 2, contrast.allSatisfy(isSpectrum),
              referenceGainDB.count == 4, referenceGainDB.first == 0,
              referenceGainDB[1] >= 0.01, referenceGainDB[2] - referenceGainDB[1] >= 0.01,
              referenceGainDB == referenceGainDB.sorted(), (3...100).contains(referenceGainDB[3]),
              weights.count == 40, weights.allSatisfy({ (0...0.25).contains($0) }),
              abs(weights.reduce(0,+) - 1) < 0.001 else {
            throw MacFanError.invalidSensorData("Personal policy is incomplete or incompatible with this Mac.")
        }
    }

    /// Core ML already subtracted the fan envelope at the measured RPM.
    /// Count only broad excess over the low-speed calibration in fan-sensitive bands.
    public func roomBudget(for output: ModelOutput) -> Float {
        guard output.ambientEstimate.count == 40,
              output.ambientEstimate.allSatisfy({ $0.isFinite }) else { return 0 }
        let db = 10 / log(Float(10))
        var extra: Float = 0
        var broad: Float = 0
        for i in weights.indices {
            let excess = listenerScale * max(0, output.ambientEstimate[i] - db * spectra[0][i])
            extra += weights[i] * min(15, excess)
            broad += weights[i] * min(6, excess)
        }
        return max(0, min(extra, 2 * broad) - maskingMarginDB)
    }

    // The measured reference curve is for a pair of fans and includes the quiet
    // room. Add only its excess power to the estimated room power.
    private func excessPower(_ fraction: Float) -> Float {
        // Actual RPM can exceed the 75% command cap. Use the final measured
        // segment too when evaluating rotor speed and overshoot.
        let i = fraction <= speeds[1] ? 0 : (fraction <= speeds[2] ? 1 : 2)
        let part = max(0, min(1, (fraction - speeds[i]) / (speeds[i+1] - speeds[i])))
        let gain = referenceGainDB[i] + part * (referenceGainDB[i+1] - referenceGainDB[i])
        return expm1(gain * log(10) / 10)
    }

    func soundChangeDB(from reference: Float, to fraction: Float, budget: Float) -> Float {
        let ambient = pow(10, budget / 10)
        return 10 * log10((ambient + excessPower(fraction)) / (ambient + excessPower(reference)))
    }

    private func acousticLimit(budget: Float, context: CoolingContext) -> Float {
        let fan = excessPower(context.reference)
        let extra = (pow(10, budget / 10) + fan) * expm1(changeBudgetDB * log(10) / 10)
        let gain = 10 * log10(1 + fan + extra)
        var acoustic = speeds[3]
        if gain < referenceGainDB[3] {
            let i = gain <= referenceGainDB[1] ? 0 : (gain <= referenceGainDB[2] ? 1 : 2)
            let part = (gain - referenceGainDB[i]) / (referenceGainDB[i+1] - referenceGainDB[i])
            acoustic = speeds[i] + part * (speeds[i+1] - speeds[i])
        }
        return acoustic
    }

    func speedLimits(budget: Float, context: CoolingContext) -> (coast: Float, command: Float) {
        guard budget > 0 else { return (0, 0) }
        // The mic can go quiet before the next reading. The rotors cannot
        // slow down instantly, so limit their coast speed at quiet-room power.
        let coast = acousticLimit(budget: 0, context: context)
        // Ease in over the first dB past the reserve. A rounding error near
        // zero masking must never authorize a large jump on a flat fan curve.
        let command = min(speeds[2], context.reference + min(1, budget) * maxAdditionalFraction,
                          acousticLimit(budget: budget, context: context))
        return (coast, command)
    }
}

/// A proposal is never an absolute replacement for system cooling. Only acquire
/// control for brief increases, then return to automatic to sample fresh demand.
public struct AdaptiveController {
    public enum Action: Equatable {
        case automatic(String)
        case boost([Float])
    }
    public let policy: PersonalPolicy
    private static let confirmationSeconds = 4.0
    private static let minimumIncreaseRPM = 25
    private var recentCaps: [(time: Double, cap: Float, acoustic: Float)] = []
    private var started: Double?
    private var nextCheck = 0.0
    private var confirmAfter = 0.0
    private var lastTime: Double?
    private var awaitingBaseline = false
    private var command: [Float] = []
    // Independent M1 Max tachometer samples reached 72 RPM above target.
    private static let minimumReserve: Float = 75
    private var reserve = [minimumReserve, minimumReserve]
    private var lastAcknowledged: [Int]?
    public private(set) var rpmReserve: [Int]?
    public private(set) var measuredSpeedChangeDB: Float?
    public private(set) var guardedChangeDB: Float?
    public private(set) var decisionReference: Float?
    public private(set) var baselineRPM: [Int] = []
    public private(set) var effectiveLimit: Float?
    public private(set) var context = CoolingContext()
    public private(set) var incrementalLimit: Float?
    public private(set) var estimatedChangeDB: Float?

    /// Rechecked in the privileged process against its own automatic readback.
    public static func permits(_ targets: [Int], baseline: [Int], maxRPM: [Int]) -> Bool {
        guard targets.count == 2, baseline.count == 2, maxRPM == [5779, 6241] else { return false }
        return targets.indices.allSatisfy { i in
            baseline[i] >= 1200 && targets[i] >= baseline[i] &&
            targets[i] <= Int((Float(maxRPM[i]) * 0.75).rounded())
        }
    }

    public init(policy: PersonalPolicy) { self.policy = policy }

    /// The first proposal starts the helper at the automatic baseline. Count
    /// only actual commands towards the ramp when the next prediction arrives.
    public mutating func didPrepareBaseline() {
        awaitingBaseline = started != nil
    }

    /// Only the live loop receives an acknowledgment after helper readback.
    /// Observe proposals and baseline preparation are never feedback samples.
    public mutating func didAcknowledgeCommand() {
        lastAcknowledged = commandRPM
    }

    private var commandRPM: [Int] {
        zip(command, policy.maxRPM).map { Int((Double($0) * Double($1)).rounded()) }
    }

    private func changeDB(_ rpm: [Int], budget: Float) -> Float {
        let speed = zip(rpm, policy.maxRPM).map { Float($0) / Float($1) }.max()!
        return max(0, policy.soundChangeDB(from: context.reference, to: speed, budget: budget))
    }

    /// Count the automatic interval from verified handback, including any
    /// delay waiting for the SMC. Never extend a manual session.
    public mutating func didRestoreAutomatic(at now: Double) {
        let confirmationWindow = max(0, min(Self.confirmationSeconds, nextCheck - confirmAfter))
        nextCheck = now + 5
        confirmAfter = nextCheck - confirmationWindow
    }

    /// Use identical hardware checks for recovery and for each proposal.
    public func safetyHold(_ snapshot: SensorSnapshot, thermalPressure: Bool) -> String? {
        guard !thermalPressure else { return "macOS reports high thermal pressure." }
        let t = snapshot.temperatures
        guard t.hasGPUReading else { return "GPU temperature unavailable. macOS has priority." }
        let all = t.allTemps + [t.proximityTemp].compactMap { $0 }
        guard t.allTemps.count == 12, all.allSatisfy({ $0.isFinite && $0 > 0 }) else {
            return "Invalid temperature readings. macOS has priority."
        }
        if let peak = all.max(), peak >= 85 {
            return String(format: "Peak %.1f°C reached the 85°C limit. macOS has priority.", peak)
        }
        let fans = snapshot.fans
        guard (0..<2).allSatisfy({ i in
            (0...policy.maxRPM[i]+150).contains(fans.actualRPMs[i]) &&
            (0...policy.maxRPM[i]).contains(fans.targetRPMs[i])
        }) else { return "Invalid fan telemetry" }
        return nil
    }

    public mutating func evaluate(_ output: ModelOutput, snapshot: SensorSnapshot,
                                  now: Double, thermalPressure: Bool) -> Action {
        let elapsed = now - (lastTime ?? now)
        lastTime = now
        effectiveLimit = nil
        incrementalLimit = nil
        estimatedChangeDB = nil
        measuredSpeedChangeDB = nil
        guardedChangeDB = nil
        rpmReserve = nil
        decisionReference = nil
        if started == nil { baselineRPM = [] }
        guard (0...1.5).contains(elapsed) else {
            context = CoolingContext()
            return release(now, "Interrupted predictions. Yielding to macOS.")
        }
        guard (MacFanConstants.minimumHistory...MacFanConstants.historyLength).contains(output.historySamples),
              output.thermalForecast.count == 2,
              output.thermalForecast.allSatisfy({ (0...125).contains($0) }) else {
            return release(now, "Temperature history is incomplete or invalid.")
        }
        // Heat may accumulate while macOS has priority. Only valid internal
        // forecasts feed the average, and it never overrides a safety hold.
        let load = min(1, max(0, (output.thermalForecast[1] - policy.startC) / 20))
        context.heat += (load - context.heat) * (1 - exp(-Float(elapsed) / 120))
        if let reason = safetyHold(snapshot, thermalPressure: thermalPressure) {
            return release(now, reason)
        }
        guard output.fanTargets.count == 2, output.uncertainty.count == 2,
              output.fanTargets.allSatisfy({ (0...1).contains($0) }),
              output.uncertainty.allSatisfy({ (0..<0.20).contains($0) }),
              output.ambientEstimate.count == 40, output.ambientEstimate.allSatisfy({ $0.isFinite }) else {
            return release(now, "Acoustic estimate uncertain")
        }
        if let started, now - started >= 15 {
            return release(now, "Refreshing automatic fan demand", refresh: true)
        }
        guard now >= confirmAfter else { return .automatic("Checking automatic fan demand") }
        let fans = snapshot.fans
        // A rising target can race the decision to take control. Yield instead
        // of chasing it or overwriting a higher request from the firmware.
        if started != nil, (0..<2).contains(where: { i in
            fans.targetRPMs[i] > Int((command[i] * Float(policy.maxRPM[i])).rounded()) + 5
        }) {
            return release(now, "Higher fan demand detected. Returning to macOS.")
        }
        if started == nil {
            baselineRPM = (0..<2).map { max(fans.actualRPMs[$0], fans.targetRPMs[$0], 1200) }
            // Credit only fan noise already present and still requested by
            // macOS. A coast-down or a higher target alone earns no credit.
            let floor = (0..<2).map { i in
                Float(min(fans.actualRPMs[i], fans.targetRPMs[i])) / Float(policy.maxRPM[i])
            }.min()!
            context.reference = min(policy.speeds[2], floor)
        } else if awaitingBaseline {
            // The helper may have sampled slightly higher automatic RPM while
            // preparing. Respect the higher floor. A target above the planned
            // first step was already rejected by the higher-demand check.
            baselineRPM = (0..<2).map { max(baselineRPM[$0], fans.targetRPMs[$0]) }
        }
        if started == nil || awaitingBaseline {
            command = (0..<2).map { Float(baselineRPM[$0]) / Float(policy.maxRPM[$0]) }
            awaitingBaseline = false
        }
        let budget = policy.roomBudget(for: output)
        if let previous = lastAcknowledged {
            decisionReference = context.reference
            guard previous.indices.allSatisfy({ abs(previous[$0] - fans.targetRPMs[$0]) <= 5 }) else {
                return release(now, "Fan target changed. Returning to macOS.")
            }
            // Include the last readback even if masking or the proposal vanished.
            let measured = changeDB(fans.actualRPMs, budget: budget)
            measuredSpeedChangeDB = measured
            guard measured.isFinite, measured <= policy.changeBudgetDB else {
                return release(now, "Fan speed exceeded the sound limit. Returning to macOS.")
            }
            for i in previous.indices {
                let overshoot = fans.actualRPMs[i] - previous[i]
                // Respond in one sample, then reclaim only 2 RPM per second.
                reserve[i] = max(Self.minimumReserve, Float(overshoot + 10),
                                 reserve[i] - 2 * Float(elapsed))
            }
        }
        guard budget > 0 else {
            return release(now, "The built-in mic hears too little background sound to mask an increase.")
        }
        guard let proposal = output.fanTargets.min(), proposal > 0 else {
            return release(now, "No extra cooling requested by the model.")
        }
        guard output.historySamples == MacFanConstants.historyLength else {
            return release(now, "Collecting a full minute of fan and temperature readings.")
        }
        decisionReference = context.reference
        let speedLimits = policy.speedLimits(budget: budget, context: context)
        incrementalLimit = speedLimits.command
        let cap = min(speedLimits.command, proposal)
        // A dip applies immediately. Keep the sample spanning the left edge
        // until a full four seconds of stronger readings have replaced it.
        // During control all limits use the same frozen automatic reference.
        recentCaps.append((now, cap, speedLimits.coast))
        while recentCaps.count > 1 && now - recentCaps[1].time >= Self.confirmationSeconds {
            recentCaps.removeFirst()
        }
        let permitted = recentCaps.map(\.cap).min()!
        effectiveLimit = permitted
        let acousticCap = recentCaps.map(\.acoustic).min()!
        let allowance = reserve.map { Int(ceil($0)) }
        rpmReserve = allowance
        // Preserve full airflow when the acoustic limit is above the speed
        // caps. Apply the per-rotor reserve only to the acoustic constraint.
        let limits = policy.maxRPM.indices.map { i in
            let maximum = Double(policy.maxRPM[i])
            return min(Int(Double(permitted) * maximum),
                       Int(Double(acousticCap) * maximum) - allowance[i])
        }
        guard limits.indices.allSatisfy({ limits[$0] >= baselineRPM[$0] + Self.minimumIncreaseRPM }) else {
            if started != nil { return release(now, "Cooling headroom fell. Returning to macOS.") }
            guard baselineRPM.indices.allSatisfy({ i in
                baselineRPM[i] + Self.minimumIncreaseRPM <= Int(Float(policy.maxRPM[i]) * policy.speeds[2])
            }) else {
                return release(now, "Automatic cooling is already near or above the 75% limit.")
            }
            // The mic and model are still valid. Keep even the tightest cap
            // in the window while macOS owns the fans. Recheck both current
            // baselines before starting and again after helper preparation.
            return .automatic("Waiting for room to add at least \(Self.minimumIncreaseRPM) RPM to each fan.")
        }
        if started == nil {
            guard now - recentCaps[0].time >= Self.confirmationSeconds, now >= nextCheck else {
                return .automatic("Checking for sustained room sound")
            }
            started = now
        }
        let step = 0.04 * min(0.5, Float(elapsed))
        command = command.indices.map { i in
            min(Float(limits[i]) / Float(policy.maxRPM[i]), command[i] + step)
        }
        // Check the RPM that will actually be written, including integer rounding.
        let rpm = commandRPM
        let change = changeDB(rpm, budget: budget)
        let guarded = changeDB(zip(rpm, allowance).map(+), budget: 0)
        guard change.isFinite, change <= policy.changeBudgetDB,
              guarded.isFinite, guarded <= policy.changeBudgetDB,
              zip(rpm, baselineRPM).allSatisfy({ $0 > $1 }) else {
            return release(now, "No masked increase fits above the automatic fan speeds.")
        }
        estimatedChangeDB = change
        guardedChangeDB = guarded
        return .boost(command)
    }

    private mutating func release(_ now: Double, _ reason: String, refresh: Bool = false) -> Action {
        if started != nil {
            nextCheck = now + 5
            // Only a completed window under sustained heat may collect NEW
            // masking evidence during the last four seconds in automatic.
            confirmAfter = refresh && context.heat >= 0.25 ? now + 1 : nextCheck
            context.reference = policy.speeds[0]
        }
        started = nil
        awaitingBaseline = false
        lastAcknowledged = nil
        reserve = [Self.minimumReserve, Self.minimumReserve]
        recentCaps.removeAll(keepingCapacity: true)
        return .automatic(reason)
    }
}
