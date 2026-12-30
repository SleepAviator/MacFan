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
        let full = roomBudget(ambient: output.ambientEstimate)
        guard let recent = output.recentMaskingDB else { return full }
        return recent.isFinite ? max(0, min(full, recent)) : 0
    }

    /// Reuse the model's two fan-power estimates over the newest 250 ms.
    /// This catches the end of a sound still present in the one-second mean.
    /// Input and model output shapes are checked by ModelArrayConversion.
    public func checkRecentMasking(_ output: inout ModelOutput, input: ModelInput) throws {
        let frames = MacFanConstants.frameCount / 4
        let db = 10 / log(Float(10))
        let stats = TensorPreparator.NormalizationStats.default
        guard input.micFeatures.count == weights.count, output.fanContribution.count == 2,
              output.fanContribution.allSatisfy({ $0.count == weights.count }) else {
            throw MacFanError.invalidSensorData("Incomplete spectrum for recent masking.")
        }
        let ambient = try weights.indices.map { i -> Float in
            let recent = input.micFeatures[i].suffix(frames)
            guard recent.count == frames else {
                throw MacFanError.invalidSensorData("Missing recent microphone frames.")
            }
            let observed = recent.reduce(0, +) / Float(frames) * stats.micStd[i] + stats.micMean[i]
            // Same 1 dB fan margin as the shared model. Both contributions
            // are in power dB, while microphone features use natural logs.
            let fan = exp((output.fanContribution[0][i] + 1) / db)
                    + exp((output.fanContribution[1][i] + 1) / db)
            let room = exp(observed) - fan
            guard room.isFinite else { throw MacFanError.invalidSensorData("Invalid recent microphone power.") }
            return db * log(max(exp(spectra[0][i]), room))
        }
        output.recentMaskingDB = roomBudget(ambient: ambient)
    }

    private func roomBudget(ambient: [Float]) -> Float {
        guard ambient.count == 40, ambient.allSatisfy({ $0.isFinite }) else { return 0 }
        let db = 10 / log(Float(10))
        var extra: Float = 0
        var broad: Float = 0
        for i in weights.indices {
            let excess = listenerScale * max(0, ambient[i] - db * spectra[0][i])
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

    func speedLimits(budget: Float, guardedBudget: Float, context: CoolingContext)
        -> (acoustic: Float, command: Float) {
        guard budget > 0 else { return (0, 0) }
        let acoustic = acousticLimit(budget: min(budget, guardedBudget), context: context)
        // Ease in over the first dB past the reserve. A rounding error near
        // zero masking must never authorize a large jump on a flat fan curve.
        let command = min(speeds[2], context.reference + min(1, budget) * maxAdditionalFraction, acoustic)
        return (acoustic, command)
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
    // M1 Max handbacks took about a second to shed half the excess RPM.
    private static let responseSteps = Int(ceil(1.0 / MacFanConstants.inferenceInterval))
    private static let minimumIncreaseRPM = 25
    private var recentMasking: [(time: Double, budget: Float)] = []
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
    private var readbackOvershoot = [0, 0]
    public private(set) var rpmReserve: [Int]?
    public private(set) var measuredSpeedChangeDB: Float?
    public private(set) var guardedChangeDB: Float?
    public private(set) var guardedMaskingDB: Float?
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

    /// Allow for a repeat of recent drops while the rotors slow down.
    /// Even a steady reading can fade before the next sample. Holding back
    /// one fifth of the confirmed dB covered the first drops in handback replay.
    private func maskingForControl() -> (confirmed: Float, guarded: Float) {
        var confirmed = Float.infinity, fall: Float = 0
        for (i, sample) in recentMasking.enumerated() {
            confirmed = min(confirmed, sample.budget)
            for older in recentMasking[..<i].suffix(Self.responseSteps) {
                fall = max(fall, older.budget - sample.budget)
            }
        }
        let margin = max(confirmed / 5, Float(Self.responseSteps) * fall)
        return (confirmed, max(0, confirmed - margin))
    }

    /// The first proposal starts the helper at the automatic baseline. Count
    /// only actual commands towards the ramp when the next prediction arrives.
    public mutating func didPrepareBaseline() {
        awaitingBaseline = started != nil
    }

    /// The helper samples both rotors between policy ticks. Check that sample
    /// immediately and retain any peak that might disappear before the next poll.
    public mutating func didAcknowledgeCommand(actualRPM: [Int], output: ModelOutput) throws {
        let target = commandRPM
        guard target.count == 2, actualRPM.count == 2,
              actualRPM.indices.allSatisfy({ (0...policy.maxRPM[$0]+150).contains(actualRPM[$0]) }) else {
            throw MacFanError.sensorInterrupted("Invalid fan speed readback.")
        }
        let change = changeDB(actualRPM, budget: policy.roomBudget(for: output))
        guard change.isFinite, change <= policy.changeBudgetDB else {
            throw MacFanError.sensorInterrupted("Helper measured a fan speed above the sound limit.")
        }
        // A rotor may still be coasting at the previous target on a downstep.
        let prior = lastAcknowledged ?? target
        for i in target.indices {
            readbackOvershoot[i] = actualRPM[i] - max(prior[i], target[i])
        }
        lastAcknowledged = target
    }

    /// Guarded integer targets, meaningful only for a current boost decision.
    public var commandRPM: [Int] {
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
        let firstPrediction = lastTime == nil
        let elapsed = now - (lastTime ?? now)
        lastTime = now
        effectiveLimit = nil
        incrementalLimit = nil
        estimatedChangeDB = nil
        measuredSpeedChangeDB = nil
        guardedChangeDB = nil
        guardedMaskingDB = nil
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
        // The first two-minute forecast already incorporates the past minute
        // at 1 Hz if the buffer is full. Approximate that window once, without
        // carrying over a fan baseline or any microphone evidence.
        let hold = safetyHold(snapshot, thermalPressure: thermalPressure)
        let warmStart = firstPrediction && hold == nil && output.historySamples == MacFanConstants.historyLength
        let heatSeconds = warmStart ? Float(output.historySamples) : Float(elapsed)
        let load = min(1, max(0, (output.thermalForecast[1] - policy.startC) / 20))
        context.heat += (load - context.heat) * (1 - exp(-heatSeconds / 120))
        if let hold { return release(now, hold) }
        guard output.fanTargets.count == 2, output.uncertainty.count == 2,
              output.fanTargets.allSatisfy({ (0...1).contains($0) }),
              output.uncertainty.allSatisfy({ (0..<0.20).contains($0) }),
              output.ambientEstimate.count == 40, output.ambientEstimate.allSatisfy({ $0.isFinite }) else {
            return release(now, "Acoustic estimate uncertain")
        }
        if let started, now - started >= 15 {
            return release(now, "Refreshing automatic fan demand", refresh: true)
        }
        let fans = snapshot.fans
        // A rising target can race the decision to take control. Yield instead
        // of chasing it or overwriting a higher request from the firmware.
        // The readback tolerance applies only to a target we actually sent.
        let tolerance = lastAcknowledged == nil ? 0 : 5
        if started != nil, (0..<2).contains(where: { i in
            fans.targetRPMs[i] > Int((command[i] * Float(policy.maxRPM[i])).rounded()) + tolerance
        }) {
            return release(now, "Higher fan demand detected. Returning to macOS.")
        }
        if started == nil {
            // Credit only fan noise already present and still requested by
            // macOS. A coast-down or a higher target alone earns no credit.
            let floor = (0..<2).map { i in
                Float(min(fans.actualRPMs[i], fans.targetRPMs[i])) / Float(policy.maxRPM[i])
            }.min()!
            context.reference = min(policy.speeds[2], floor)
            // Core ML sees this reference on its next pass. Refresh it while
            // macOS is in charge, without accumulating any masking evidence
            // until confirmation is allowed to start.
            guard now >= confirmAfter else { return .automatic("Checking automatic fan demand") }
            baselineRPM = (0..<2).map { max(fans.actualRPMs[$0], fans.targetRPMs[$0], 1200) }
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
            guard fans.matchesTargets(previous) else {
                return release(now, "Fan target changed. Returning to macOS.")
            }
            // Include the last readback even if masking or the proposal vanished.
            let measured = changeDB(fans.actualRPMs, budget: budget)
            measuredSpeedChangeDB = measured
            guard measured.isFinite, measured <= policy.changeBudgetDB else {
                return release(now, "Fan speed exceeded the sound limit. Returning to macOS.")
            }
            for i in previous.indices {
                let overshoot = max(readbackOvershoot[i], fans.actualRPMs[i] - previous[i])
                readbackOvershoot[i] = 0
                // Respond in one sample, then reclaim only 2 RPM per second.
                reserve[i] = max(Self.minimumReserve, Float(overshoot + 10),
                                 reserve[i] - 2 * Float(elapsed))
            }
        }
        guard budget > 0 else {
            return release(now, "The built-in mic hears too little background sound to mask an increase.")
        }
        guard output.historySamples == MacFanConstants.historyLength else {
            return release(now, "Collecting a full minute of fan and temperature readings.")
        }
        if started == nil && baselineRPM.indices.contains(where: { i in
            baselineRPM[i] + Self.minimumIncreaseRPM > Int(Float(policy.maxRPM[i]) * policy.speeds[2])
        }) {
            return release(now, "Automatic cooling is already near or above the 75% limit.")
        }
        // Confirm the room independently of heat. A cold, otherwise valid
        // prediction can establish masking, but can never start or renew a boost.
        let proposal = output.fanTargets.min()!
        let warmingUp = started == nil && output.fanTargets.allSatisfy { $0 == 0 }
            && output.thermalForecast.allSatisfy { $0 < policy.startC }
        guard proposal > 0 || warmingUp else {
            return release(now, "No extra cooling requested by the model.")
        }
        recentMasking.append((now, budget))
        while recentMasking.count > 1 && now - recentMasking[1].time >= Self.confirmationSeconds {
            recentMasking.removeFirst()
        }
        guard proposal > 0 else { return .automatic("Waiting for heat to justify extra cooling.") }

        // Keep the weakest room reading across the full confirmation window.
        // Absolute RPM limits from an earlier automatic speed go stale as macOS
        // ramps up. Recompute both bounds against the current conservative
        // reference, which stays frozen from preparation through handback.
        decisionReference = context.reference
        let (confirmed, guardedBudget) = maskingForControl()
        guardedMaskingDB = guardedBudget
        let speedLimits = policy.speedLimits(budget: confirmed, guardedBudget: guardedBudget, context: context)
        incrementalLimit = speedLimits.command
        let permitted = min(speedLimits.command, proposal)
        effectiveLimit = permitted
        let allowance = reserve.map { Int(ceil($0)) }
        rpmReserve = allowance
        // Preserve full airflow when the acoustic limit is above the speed
        // caps. Apply the per-rotor reserve only to the acoustic constraint.
        let limits = policy.maxRPM.indices.map { i in
            let maximum = Double(policy.maxRPM[i])
            return min(Int(Double(permitted) * maximum),
                       Int(Double(speedLimits.acoustic) * maximum) - allowance[i])
        }
        guard limits.indices.allSatisfy({ limits[$0] >= baselineRPM[$0] + Self.minimumIncreaseRPM }) else {
            if started != nil { return release(now, "Cooling headroom fell. Returning to macOS.") }
            // Keep valid masking through small automatic RPM fluctuations.
            return .automatic("Waiting for room to add at least \(Self.minimumIncreaseRPM) RPM to each fan.")
        }
        if started == nil {
            guard now - recentMasking[0].time >= Self.confirmationSeconds, now >= nextCheck else {
                return .automatic("Checking for sustained room sound")
            }
            started = now
        }
        // Limit acceleration only. Lower either target on the same decision
        // when the room fades, without waiting for the upward ramp.
        let step = 0.04 * min(0.5, Float(elapsed))
        command = command.indices.map { i in
            min(Float(limits[i]) / Float(policy.maxRPM[i]), command[i] + step)
        }
        // Check the RPM that will actually be written, including integer rounding.
        let rpm = commandRPM
        // Until the first acknowledgement the system can still raise its
        // demand. In Observe every target continues to come from macOS.
        if lastAcknowledged == nil && zip(rpm, fans.targetRPMs).contains(where: { $0 <= $1 }) {
            return release(now, "Automatic demand reached the proposed speed.")
        }
        let change = changeDB(rpm, budget: budget)
        let guarded = changeDB(zip(rpm, allowance).map(+), budget: guardedBudget)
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
        recentMasking.removeAll(keepingCapacity: true)
        return .automatic(reason)
    }
}
