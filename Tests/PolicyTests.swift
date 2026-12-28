import XCTest
import AVFAudio
import CoreML
@testable import MacFanCore
@testable import MacFanApp

private let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
private let resources = root.appendingPathComponent("MacFanApp/Resources")

private func policy() throws -> PersonalPolicy {
    // Unit tests also run on a clean account. Only replay tests need saved data.
    if let path = ProcessInfo.processInfo.environment["MACFAN_TEST_PROFILE"] {
        return try PersonalPolicy.load(from: URL(fileURLWithPath: path))
    }
    let rows: [[Float]] = [Float(-17), -16.1, -13.9, -12].map { Array(repeating: $0, count: 40) }
    return try PersonalPolicy(id: "fixture", maxRPM: [5779, 6241],
        ratings: [],
        spectra: rows, contrast: [rows[2], rows[2]], weights: Array(repeating: 0.025, count: 40),
        referenceGainDB: [0, 0.9, 7, 15], listenerScale: 0.38)
}

private func recordedPolicy() throws -> PersonalPolicy {
    guard let profile = try ListenerProfileStore.current.load() else { throw XCTSkip("No local profile") }
    return profile
}

private func snapshot(_ rpm: [Int] = [1445, 1560], peak: Double = 76) -> SensorSnapshot {
    let t = TemperatureReading(cpuTemp: peak, gpuTemp: 75, coreTemps: Array(repeating: 76, count: 8),
                               efficiencyTemps: [75, 74])
    return SensorSnapshot(temperatures: t, fans: FanReading(leftActualRPM: rpm[0], rightActualRPM: rpm[1],
        leftTargetRPM: rpm[0], rightTargetRPM: rpm[1]))
}

private func fixture(_ policy: PersonalPolicy, noise: Float = 14, risk: Float = 0) -> ModelOutput {
    let spectrum = policy.spectra[0].map { $0 * 10 / log(10) + noise / policy.listenerScale }
    return ModelOutput(fanTargets: [0.75, 0.75], ambientEstimate: spectrum,
                       fanContribution: [], uncertainty: [risk, risk], thermalForecast: [76, 76])
}

private func prepared(_ s: SensorSnapshot, _ m: [[Float]], _ calibration: [[Float]]) throws -> ModelInput {
    try TensorPreparator().makeModelInput(micFeatures: m, tempHistory: Array(repeating: s.temperatures, count: 60),
        rpmHistory: Array(repeating: s.fans, count: 60), prevCommands: [[Float]](repeating: Array(repeating: 0, count: 10), count: 2),
        calibration: calibration)
}

final class PolicyTests: XCTestCase {
    func testPersonalLimits() throws {
        let p = try policy()
        XCTAssertTrue(p.ratings.isEmpty || p.ratings.count == p.speeds.count)
        XCTAssertEqual(p.roomBudget(for: fixture(p, noise: 0)), 0)
        XCTAssertEqual(p.roomBudget(for: fixture(p, noise: 6)), 3, accuracy: 0.001)
        XCTAssertEqual(p.roomBudget(for: fixture(p, noise: 30)), 9, accuracy: 0.001)
        let baseline = [2889, 3121], maxRPM = p.maxRPM
        XCTAssertTrue(AdaptiveController.permits([3000, 3200], baseline: baseline, maxRPM: maxRPM))
        XCTAssertFalse(AdaptiveController.permits([2888, 3200], baseline: baseline, maxRPM: maxRPM))
        XCTAssertFalse(AdaptiveController.permits([3000, 3120], baseline: baseline, maxRPM: maxRPM))
        XCTAssertFalse(AdaptiveController.permits([4500, 3500], baseline: baseline, maxRPM: maxRPM))
        XCTAssertFalse(AdaptiveController.permits([3000, 3300], baseline: baseline, maxRPM: [6000, 6000]))
    }

    func testHysteresisAndRelease() throws {
        let p = try policy()
        let loud = fixture(p)
        var c = AdaptiveController(policy: p)
        func drive(_ time: Double, _ o: ModelOutput, _ sample: SensorSnapshot = snapshot(),
                   pressure: Bool = false) -> [Float]? {
            if case .boost(let v) = c.evaluate(o, snapshot: sample, now: time, thermalPressure: pressure) { return v }
            return nil
        }
        for t in 0..<8 { XCTAssertNil(drive(Double(t)/2, loud)) }
        let first = try XCTUnwrap(drive(4, loud))
        XCTAssertGreaterThan(first[0], 0.25)
        XCTAssertEqual(first[0], 1445 / Float(p.maxRPM[0]) + 0.02, accuracy: 0.00001)
        XCTAssertNil(drive(4.5, fixture(p, noise: 0)))
        for t in 5...12 { XCTAssertNil(drive(Double(t), loud)) }
        for t in 13...16 { XCTAssertNil(drive(Double(t), loud, snapshot([4500, 4900]))) }
        for t in 17...20 { XCTAssertNil(drive(Double(t), loud)) }
        XCTAssertNotNil(drive(21, loud))
        XCTAssertNil(drive(21.5, loud, snapshot(peak: 85)))
        for t in 22...30 { XCTAssertNil(drive(Double(t), loud, pressure: true)) }
        for t in 31...38 { XCTAssertNil(drive(Double(t), fixture(p, risk: 0.3))) }
        for t in 39...42 { XCTAssertNil(drive(Double(t), loud)) }
        XCTAssertNotNil(drive(43, loud))
        XCTAssertNil(drive(46, loud))
    }

    func testHelperPreparationResamplesBaselineBeforeFirstCommand() throws {
        let p = try policy()
        var controller = AdaptiveController(policy: p)
        for i in 0...8 {
            _ = controller.evaluate(fixture(p), snapshot: snapshot(), now: Double(i)/2, thermalPressure: false)
        }
        controller.didPrepareBaseline()
        let higher = [1460, 1575]
        let result = controller.evaluate(fixture(p), snapshot: snapshot(higher), now: 4.5, thermalPressure: false)
        guard case .boost(let command) = result else { return XCTFail("Expected a first command") }
        XCTAssertEqual(controller.baselineRPM, higher)
        for i in 0..<2 {
            XCTAssertEqual(command[i], Float(higher[i]) / Float(p.maxRPM[i]) + 0.02, accuracy: 0.00001)
        }
    }

    func testHigherAutomaticTargetEndsBoostEvenBeforeFansSpinUp() throws {
        let p = try policy()
        var c = AdaptiveController(policy: p)
        let s = snapshot()
        for i in 0...8 {
            _ = c.evaluate(fixture(p), snapshot: s, now: Double(i) / 2, thermalPressure: false)
        }
        let change = SensorSnapshot(temperatures: s.temperatures, fans: FanReading(
            leftActualRPM: 1445, rightActualRPM: 1560, leftTargetRPM: 3350, rightTargetRPM: 1560))
        guard case .automatic = c.evaluate(fixture(p), snapshot: change, now: 4.5, thermalPressure: false)
        else { return XCTFail("A higher firmware target must take priority") }
    }

    func testBoostExpiryAndFrozenReference() throws {
        let p = try policy()
        var c = AdaptiveController(policy: p)
        for i in 0...39 {
            let v = c.evaluate(fixture(p, noise: i <= 8 ? 6 : 20), snapshot: snapshot(), now: Double(i)/2,
                               thermalPressure: false)
            if case .boost(let targets) = v {
                XCTAssertTrue((8..<38).contains(i))
                XCTAssertLessThanOrEqual(targets.max()!, 0.33)
            } else {
                XCTAssertFalse((8..<38).contains(i))
            }
        }
    }

    func testStrongerMaskMustPersistAndDipImmediatelyLowersBothTargets() throws {
        let p = try policy(), base = snapshot([2317, 2502])
        var c = AdaptiveController(policy: p)
        var sample = base
        var low = [Int]()
        let prep = TensorPreparator(maxRPM: p.maxRPM)
        for tick in 0...35 {
            // One spike, then sustained sound, a dip and a second sustained rise.
            let stronger = tick == 10 || (12...21).contains(tick) || tick >= 23
            let output = fixture(p, noise: stronger ? 14 : 3.35)
            let action = c.evaluate(output, snapshot: sample, now: Double(tick)/2, thermalPressure: false)
            if tick < 8 {
                guard case .automatic = action else { return XCTFail("Early boost") }
                continue
            }
            guard case .boost(let targets) = action else { return XCTFail("Unexpected release at \(tick)") }
            if tick == 8 { c.didPrepareBaseline(); continue }
            let rpm = prep.normalizedToRPM(targets)
            XCTAssertEqual(c.context.reference, prep.rpmToNormalized(base.fans.actualRPMs).min()!)
            XCTAssertLessThanOrEqual(try XCTUnwrap(c.estimatedChangeDB), 0.6)
            if tick == 11 {
                low = rpm
                XCTAssertLessThanOrEqual(try XCTUnwrap(c.guardedChangeDB), 0.6)
            }
            if (12...19).contains(tick) || (22...30).contains(tick) {
                XCTAssertEqual(rpm, low)
            } else if tick >= 20 {
                XCTAssertTrue(zip(rpm, low).allSatisfy { $0 > $1 })
            }
            sample = snapshot(rpm)
        }
        guard case .automatic = c.evaluate(fixture(p, noise: 0), snapshot: sample,
                                           now: 18, thermalPressure: false)
        else { return XCTFail("No delay on loss of masking") }
    }

    func testMarginalMaskCannotAuthorizeLargeStep() throws {
        let p = try policy()
        var c = AdaptiveController(policy: p)
        for tick in 0...20 {
            let result = c.evaluate(fixture(p, noise: 3.05), snapshot: snapshot(),
                                    now: Double(tick)/2, thermalPressure: false)
            guard case .automatic = result else { return XCTFail("Near-zero masking triggered a boost") }
        }
    }

    func testSustainedCoolingRequiresFreshConfirmationAcrossHandback() throws {
        let p = try policy(), base = snapshot([2745, 2937])
        var c = AdaptiveController(policy: p)
        let quiet = fixture(p, noise: 0)
        for tick in 0..<500 {
            guard case .automatic = c.evaluate(quiet, snapshot: snapshot([2890, 3121]),
                                               now: Double(tick)/2, thermalPressure: false)
            else { return XCTFail("No increase without background sound") }
        }
        XCTAssertGreaterThan(c.context.heat, 0.85)
        let start = 254.0
        let reference = Float(base.fans.rightTargetRPM) / Float(p.maxRPM[1])
        var sample = base
        var last = [Float]()
        for tick in -8...30 {
            // A sustained dip tightens the confirmed limit immediately.
            let output = fixture(p, noise: tick < 16 ? 5.84 : 5.72)
            let action = c.evaluate(output, snapshot: sample, now: start + Double(tick)/2, thermalPressure: false)
            if tick < 0 || tick == 30 {
                guard case .automatic = action else { return XCTFail("Must respect confirmation and expiry") }
                continue
            }
            guard case .boost(let targets) = action else { return XCTFail("Stopped at \(tick)") }
            XCTAssertEqual(c.context.reference, reference)
            XCTAssertLessThanOrEqual(try XCTUnwrap(c.estimatedChangeDB), 0.6001)
            if tick == 0 {
                c.didPrepareBaseline()
                continue
            }
            if tick >= 3 {
                XCTAssertGreaterThan(targets.min()!, 0.50)
                XCTAssertLessThanOrEqual(targets.max()!, try XCTUnwrap(c.incrementalLimit))
            }
            if !last.isEmpty { XCTAssertLessThanOrEqual(targets.max()!, last.max()! + 0.02001) }
            last = targets
            sample = snapshot(TensorPreparator(maxRPM: p.maxRPM).normalizedToRPM(targets))
        }
        let restored = start + 15.3
        c.didRestoreAutomatic(at: restored)
        let room = fixture(p, noise: 5.84)
        for tick in 1...10 {
            let action = c.evaluate(room, snapshot: base, now: restored + Double(tick)/2, thermalPressure: false)
            if tick < 10 {
                guard case .automatic = action else { return XCTFail("Started before five seconds in automatic") }
            } else {
                guard case .boost = action else { return XCTFail("Should renew after fresh confirmation") }
            }
        }
        guard case .automatic = c.evaluate(fixture(p, noise: 0, risk: 0.2), snapshot: base,
                                           now: restored + 5.5, thermalPressure: false)
        else { return XCTFail("An unreliable estimate must end the boost") }
        for tick in 1..<18 {
            let action = c.evaluate(room, snapshot: base, now: restored + 5.5 + Double(tick)/2, thermalPressure: false)
            guard case .automatic = action else { return XCTFail("Non-routine releases require a fresh check") }
        }
    }

    func testIncrementalCoreMLRequiresHeatAndExternalSound() async throws {
        let p = try policy(), model = ModelManager()
        try await model.loadModel(from: resources.appendingPathComponent("FanPolicy.mlpackage"))
        var c = AdaptiveController(policy: p)
        let s = snapshot([2890, 3121])
        let db = 10 / log(Float(10))
        let mix = (0..<40).map { i -> [Float] in
            let fan = (exp(p.spectra[1][i]) - exp(p.spectra[0][i])) * exp(1 / db)
            let room = exp(p.spectra[0][i] + 5.8 / (db * p.listenerScale))
            return Array(repeating: log(fan + room), count: 100)
        }
        let input = try prepared(s, mix, p.contrast)
        let coldStart = try await model.predict(policy: p, input: input, context: c.context)
        XCTAssertLessThan(coldStart.leftTarget, 0.5)
        for t in 0...240 {
            _ = c.evaluate(fixture(p, noise: 0), snapshot: s, now: Double(t), thermalPressure: false)
        }
        let warm = try await model.predict(policy: p, input: input, context: c.context)
        let cap = p.speedLimits(budget: p.roomBudget(for: warm), context: c.context).command
        XCTAssertGreaterThan(cap, 0.52)
        XCTAssertEqual(warm.leftTarget, cap, accuracy: 0.001)
        let ownSound = try prepared(s, p.spectra[1].map { Array(repeating: $0, count: 100) }, p.contrast)
        let alone = try await model.predict(policy: p, input: ownSound, context: c.context)
        XCTAssertEqual(alone.leftTarget, 0)
        for rpm in [[1445, 3121, 2890, 3121], [2890, 3121, 2890, 1560]] {
            let lag = SensorSnapshot(temperatures: s.temperatures, fans: FanReading(
                leftActualRPM: rpm[0], rightActualRPM: rpm[1], leftTargetRPM: rpm[2], rightTargetRPM: rpm[3]))
            _ = c.evaluate(warm, snapshot: lag, now: 241, thermalPressure: false)
            XCTAssertLessThanOrEqual(c.context.reference, 0.2501)
            XCTAssertLessThan(try XCTUnwrap(c.effectiveLimit), 0.5)
        }
    }

    func testEvenSustainedHeatRequiresMaskingAndCompleteHistory() throws {
        let p = try policy(), base = snapshot([2312, 2496])
        var c = AdaptiveController(policy: p)
        // A high proposal without sufficient measured room sound must fail in Swift.
        let quiet = fixture(p, noise: 0), loud = fixture(p)
        for second in 0...360 {
            guard case .automatic = c.evaluate(quiet, snapshot: base, now: Double(second), thermalPressure: false)
            else { return XCTFail("Heat alone cannot authorize a boost") }
        }
        XCTAssertGreaterThan(c.context.heat, 0.95)
        let partial = ModelOutput(fanTargets: loud.fanTargets, ambientEstimate: loud.ambientEstimate,
            fanContribution: [], uncertainty: loud.uncertainty, thermalForecast: loud.thermalForecast, historySamples: 59)
        for tick in 1...10 {
            guard case .automatic = c.evaluate(partial, snapshot: base, now: 360 + Double(tick)/2, thermalPressure: false)
            else { return XCTFail("Incomplete history must keep macOS in control") }
        }
        for tick in 0...20 {
            let result = c.evaluate(loud, snapshot: base, now: 365.5 + Double(tick)/2, thermalPressure: false)
            if tick < 8 {
                guard case .automatic = result else { return XCTFail("Need four seconds of confirmation") }
            } else {
                guard case .boost(let values) = result else { return XCTFail("Expected a masked increase") }
                if tick == 8 { c.didPrepareBaseline() }
                XCTAssertLessThanOrEqual(values.max()!, c.context.reference + p.maxAdditionalFraction)
                XCTAssertLessThanOrEqual(try XCTUnwrap(c.estimatedChangeDB), p.changeBudgetDB)
            }
        }
        for (sample, pressure) in [(snapshot([2312, 2496], peak: 85), false), (base, true)] {
            var copy = c
            guard case .automatic = copy.evaluate(loud, snapshot: sample, now: 376, thermalPressure: pressure)
            else { return XCTFail("Thermal guards take priority") }
        }
        guard case .automatic = c.evaluate(quiet, snapshot: base, now: 376, thermalPressure: false)
        else { return XCTFail("Loss of masking must release control even under sustained heat") }
    }

    func testLoudRoomCannotBypassChangeBudgetOrUseAnAbsoluteRPMThreshold() throws {
        let p = try policy()
        for pair in [[1445, 1560], [2890, 3121], [3696, 3991], [4037, 4354]] {
            var c = AdaptiveController(policy: p)
            let base = snapshot(pair)
            var observed = false
            for tick in 0...36 {
                let output = fixture(p, noise: 14)
                if case .boost(let values) = c.evaluate(output, snapshot: base, now: Double(tick)/2, thermalPressure: false) {
                    observed = true
                    let written = TensorPreparator(maxRPM: p.maxRPM).normalizedToRPM(values)
                    XCTAssertTrue(zip(written, pair).allSatisfy { $0 > $1 })
                    let top = zip(written, p.maxRPM).map { Float($0) / Float($1) }.max()!
                    XCTAssertLessThanOrEqual(top, c.context.reference + p.maxAdditionalFraction + 0.0001)
                    let change = p.soundChangeDB(from: c.context.reference, to: top, budget: p.roomBudget(for: output))
                    XCTAssertLessThanOrEqual(change, p.changeBudgetDB)
                }
            }
            XCTAssertTrue(observed, "The automatic RPM alone must not block masked cooling")
        }
    }

    func testWholeRPMAtSoundLimitKeepsCooling() throws {
        let p = try policy(), base = snapshot([3467, 3745])
        var c = AdaptiveController(policy: p)
        let quiet = fixture(p, noise: 0), masked = fixture(p, noise: 6)
        for second in 0...1200 {
            _ = c.evaluate(quiet, snapshot: base, now: Double(second), thermalPressure: false)
        }
        for tick in 1...33 {
            let action = c.evaluate(masked, snapshot: base, now: 1200 + Double(tick)/2, thermalPressure: false)
            if tick < 9 { continue }
            guard case .boost(let values) = action else { return XCTFail("RPM rounding ended a masked window") }
            if tick == 9 { c.didPrepareBaseline() }
            let limit = try XCTUnwrap(c.effectiveLimit)
            for (target, maximum) in zip(values, p.maxRPM) {
                let rpm = (Double(target) * Double(maximum)).rounded()
                XCTAssertLessThanOrEqual(rpm, Double(limit) * Double(maximum))
            }
            XCTAssertLessThanOrEqual(try XCTUnwrap(c.estimatedChangeDB), p.changeBudgetDB)
        }
        XCTAssertGreaterThan(try XCTUnwrap(c.guardedChangeDB), 0.59)
    }

    func testAcknowledgedOvershootTrimsOneFanAndRecoversSlowly() throws {
        let p = try policy(), output = fixture(p, noise: 6)
        let base = [3467, 3745]
        var c = AdaptiveController(policy: p)
        let prep = TensorPreparator(maxRPM: p.maxRPM)
        var target = base
        func step(_ tick: Int, error: [Int] = [0, 0]) throws -> [Int] {
            let before = target
            let fans = FanReading(leftActualRPM: before[0] + error[0], rightActualRPM: before[1] + error[1],
                                  leftTargetRPM: before[0], rightTargetRPM: before[1])
            let sample = SensorSnapshot(temperatures: snapshot().temperatures, fans: fans)
            let action = c.evaluate(output, snapshot: sample, now: Double(tick)/2, thermalPressure: false)
            guard case .boost(let values) = action else {
                XCTFail("Unexpected handback at \(tick)")
                return before
            }
            XCTAssertLessThanOrEqual(try XCTUnwrap(c.guardedChangeDB), p.changeBudgetDB)
            target = prep.normalizedToRPM(values)
            XCTAssertTrue(zip(target, base).allSatisfy { $0 > $1 })
            c.didAcknowledgeCommand()
            return target
        }
        for tick in 0...8 {
            _ = c.evaluate(output, snapshot: snapshot(base), now: Double(tick)/2, thermalPressure: false)
        }
        c.didPrepareBaseline()
        _ = try step(9)
        XCTAssertNil(c.measuredSpeedChangeDB)
        let full = try step(10)
        let corrected = try step(11, error: [80, -20])
        XCTAssertLessThanOrEqual(try XCTUnwrap(c.measuredSpeedChangeDB), 0.6)
        XCTAssertEqual(c.rpmReserve, [90, 75])
        XCTAssertEqual(corrected, [full[0] - 15, full[1]])
        let entry = InferenceLogEntry(mode: .adaptive, event: .acknowledged, reason: "test", controller: c,
                                      snapshot: snapshot(full), output: output, applied: prep.rpmToNormalized(corrected))
        XCTAssertEqual(entry.rpmReserve, [90, 75])
        XCTAssertEqual(entry.measuredSpeedChangeDB, c.measuredSpeedChangeDB)
        var stuck = c
        let high = FanReading(leftActualRPM: full[0] + 200, rightActualRPM: full[1],
                              leftTargetRPM: corrected[0], rightTargetRPM: corrected[1])
        let reading = SensorSnapshot(temperatures: snapshot().temperatures, fans: high)
        let reference = c.context.reference
        guard case .automatic(let reason) = stuck.evaluate(output, snapshot: reading, now: 6, thermalPressure: false)
        else { return XCTFail("The first excessive reading must restore automatic mode") }
        XCTAssertTrue(reason.contains("sound limit"))
        XCTAssertEqual(stuck.decisionReference, reference)
        XCTAssertNil(stuck.guardedChangeDB)
        stuck.didRestoreAutomatic(at: 6)
        for tick in 13...30 {
            _ = stuck.evaluate(output, snapshot: snapshot(base), now: Double(tick)/2, thermalPressure: false)
        }
        XCTAssertEqual(stuck.rpmReserve, [75, 75])
        XCTAssertNil(stuck.measuredSpeedChangeDB)
        let recovering = try step(12, error: [0, 0])
        XCTAssertEqual(recovering, [corrected[0] + 1, full[1]])
        XCTAssertLessThan(try XCTUnwrap(c.measuredSpeedChangeDB), p.changeBudgetDB)
        let right = try step(13, error: [0, 80])
        XCTAssertEqual(right[1], full[1] - 15)
        XCTAssertEqual(c.rpmReserve, [88, 90])
        var mismatch = c
        guard case .automatic(let why) = mismatch.evaluate(output, snapshot: snapshot(base),
                                                           now: 7, thermalPressure: false)
        else { return XCTFail("Unexpected change in hardware target must release") }
        XCTAssertTrue(why.contains("target changed"))
        guard case .automatic = c.evaluate(output, snapshot: snapshot(right, peak: 85), now: 7,
                                            thermalPressure: false)
        else { return XCTFail("Thermal holds take precedence over feedback") }
    }

    func testMaskCanDisappearBeforeNextFanReading() throws {
        let p = try policy(), prep = TensorPreparator(maxRPM: p.maxRPM)
        // Exercise both sides of the steep 50% gain-curve transition.
        for base in [[2593, 2800], [2781, 3004], [2890, 3121], [3276, 3538], [3467, 3745]] {
            var c = AdaptiveController(policy: p)
            var sample = snapshot(base), target = base
            for tick in 0...16 {
                let action = c.evaluate(fixture(p, noise: 9), snapshot: sample, now: Double(tick)/2,
                                        thermalPressure: false)
                if tick < 8 { continue }
                guard case .boost(let values) = action else { return XCTFail("Unexpected handback at \(base)") }
                if tick == 8 { c.didPrepareBaseline(); continue }
                target = prep.normalizedToRPM(values)
                let worst = prep.rpmToNormalized(target.map { $0 + 75 }).max()!
                let quiet = p.soundChangeDB(from: c.context.reference, to: worst, budget: 0)
                XCTAssertEqual(quiet, try XCTUnwrap(c.guardedChangeDB), accuracy: 0.00001)
                XCTAssertLessThanOrEqual(quiet, 0.6)
                c.didAcknowledgeCommand()
                sample = snapshot(target)
            }
            let fans = FanReading(leftActualRPM: target[0] + 72, rightActualRPM: target[1] + 52,
                                  leftTargetRPM: target[0], rightTargetRPM: target[1])
            let coast = SensorSnapshot(temperatures: sample.temperatures, fans: fans)
            guard case .automatic = c.evaluate(fixture(p, noise: 0), snapshot: coast, now: 8.5, thermalPressure: false)
            else { return XCTFail("Stop as soon as masking disappears") }
            XCTAssertLessThanOrEqual(try XCTUnwrap(c.measuredSpeedChangeDB), 0.6)
        }
    }

    func testSmallMaskedIncreaseSurvivesAutomaticRPMJitter() throws {
        let p = try policy(), room = fixture(p, noise: 9)
        var c = AdaptiveController(policy: p)
        // The right fan sets the quiet reference. The left has about 15 RPM
        // available at first, then about 39 RPM at the recorded baseline.
        let tight = snapshot([3300, 3508]), base = snapshot([3276, 3508])
        for tick in 0...8 {
            guard case .automatic = c.evaluate(room, snapshot: tight, now: Double(tick)/2, thermalPressure: false)
            else { return XCTFail("One fan lacks the minimum increase") }
        }
        guard case .boost = c.evaluate(room, snapshot: base, now: 4.5, thermalPressure: false)
        else { return XCTFail("Valid sound history should survive an RPM fluctuation") }
        c.didPrepareBaseline()
        var changed = c
        guard case .automatic = changed.evaluate(room, snapshot: tight, now: 5, thermalPressure: false)
        else { return XCTFail("Recheck both baselines after helper preparation") }
        guard case .boost(let values) = c.evaluate(room, snapshot: base, now: 5, thermalPressure: false)
        else { return XCTFail("Expected a small, guarded increase") }
        let rpm = TensorPreparator(maxRPM: p.maxRPM).normalizedToRPM(values)
        XCTAssertTrue((25..<60).contains(rpm[0] - 3276))
        XCTAssertGreaterThanOrEqual(rpm[1] - 3508, 25)
        XCTAssertEqual(c.rpmReserve, [75, 75])
        XCTAssertLessThanOrEqual(try XCTUnwrap(c.guardedChangeDB), 0.6)
        c.didAcknowledgeCommand()
        guard case .automatic = c.evaluate(fixture(p, noise: 0), snapshot: snapshot(rpm), now: 5.5, thermalPressure: false)
        else { return XCTFail("A small increase still requires continuous masking") }
    }

    func testWaitingForHeadroomRetainsLowCapButNeverBypassesFreshEvidence() throws {
        let p = try policy(), room = fixture(p, noise: 9), base = snapshot([3276, 3508])
        var c = AdaptiveController(policy: p)
        for tick in 0...16 {
            let output = tick == 8 ? fixture(p, noise: 3.05) : room
            let action = c.evaluate(output, snapshot: base, now: Double(tick)/2, thermalPressure: false)
            guard case .automatic = action else { return XCTFail("An earlier tight cap must remain binding") }
        }
        var interrupted = c
        guard case .boost = c.evaluate(room, snapshot: base, now: 8.5, thermalPressure: false)
        else { return XCTFail("The low cap has aged out") }
        for tick in 17...25 {
            let sample = tick == 17 ? snapshot([3276, 3508], peak: 85) : base
            guard case .automatic = interrupted.evaluate(room, snapshot: sample, now: Double(tick)/2, thermalPressure: false)
            else { return XCTFail("Thermal holds must discard earlier evidence") }
        }
    }

    func testReserveDoesNotReduceCoolingAwayFromSoundLimit() throws {
        let p = try policy()
        var c = AdaptiveController(policy: p)
        let base = snapshot([2317, 2502])
        for tick in 0...19 {
            let action = c.evaluate(fixture(p), snapshot: base, now: Double(tick)/2, thermalPressure: false)
            if tick < 14 { continue }
            guard case .boost(let targets) = action else { return XCTFail("Expected sustained cooling") }
            XCTAssertNil(c.measuredSpeedChangeDB, "Observe has no acknowledged speeds")
            for (speed, maximum) in zip(targets, p.maxRPM) {
                XCTAssertEqual(speed, c.context.reference + p.maxAdditionalFraction,
                               accuracy: 1 / Float(maximum))
            }
            XCTAssertLessThanOrEqual(try XCTUnwrap(c.guardedChangeDB), p.changeBudgetDB)
        }
        XCTAssertGreaterThan(p.soundChangeDB(from: 0.75, to: 0.77, budget: 3), 0)
    }

    func testGPUPlaceholderIsExcludedAndPreventsBoost() throws {
        let p = try policy()
        let t = TemperatureReading(cpuTemp: 72, gpuTemp: 9.199999809,
                                   coreTemps: Array(repeating: 72, count: 8), efficiencyTemps: [72, 72])
        let s = SensorSnapshot(temperatures: t, fans: snapshot().fans)
        XCTAssertFalse(t.hasGPUReading)
        let input = try prepared(s, p.spectra[0].map { Array(repeating: $0, count: 100) }, p.contrast)
        XCTAssertEqual(input.tempHistory[1][0], (72 - 50) / Float(15), accuracy: 0.001)
        var controller = AdaptiveController(policy: p)
        for i in 0...20 {
            let sample = i < 9 ? snapshot() : s
            let action = controller.evaluate(fixture(p), snapshot: sample, now: Double(i)/2, thermalPressure: false)
            if i == 8 {
                guard case .boost = action else { return XCTFail("Fixture must reach a boost") }
            } else if i > 8 {
                guard case .automatic = action else { return XCTFail("GPU loss must release fan control") }
            }
        }
    }

    func testMalformedTensorsFailClosed() throws {
        let bad = try MLMultiArray(shape: [1, 1], dataType: .float16)
        XCTAssertThrowsError(try ModelArrayConversion.fromMLMultiArrays(fanTargets: bad,
            ambientEstimate: bad, fanContribution: bad, uncertainty: bad, thermalForecast: bad, historySamples: 60))
        var ragged = [[Float]](repeating: Array(repeating: 0, count: 100), count: 40)
        ragged[39] = []
        XCTAssertThrowsError(try prepared(snapshot(), ragged, policy().contrast))
    }

    func testRealCoreML() async throws {
        let p = try policy()
        let model = ModelManager()
        try await model.loadModel(from: resources.appendingPathComponent("FanPolicy.mlpackage"))
        for i in p.speeds.indices {
            let input = try prepared(snapshot(p.maxRPM.map { Int(Float($0) * p.speeds[i]) }),
                                     p.spectra[i].map { Array(repeating: $0, count: 100) }, p.contrast)
            let output = try await model.predict(policy: p, input: input)
            XCTAssertEqual(output.leftTarget, 0)
            XCTAssertEqual(output.rightTarget, output.leftTarget)
            XCTAssertEqual(output.ambientEstimate.count, 40)
        }
    }

    /// Local integration test. Neither microphone is opened and no helper is contacted.
    func testRecordedAudio() async throws {
        let directory = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support/MacFan/Calibration")
        guard FileManager.default.fileExists(atPath: directory.path) else { throw XCTSkip("No local recordings") }
        let folders = try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
        guard let folder = folders.first(where: { FileManager.default.fileExists(atPath:
            $0.appendingPathComponent("listening-ratings.json").path) }) else { throw XCTSkip("No rated session") }
        struct Ratings: Decodable {
            struct Interval: Decodable {
                let speedPercent: Int
                let sampleRangeHostTime: [Double]
            }
            let ratings: [Interval]
        }
        let ratings = try JSONDecoder().decode(Ratings.self, from: Data(contentsOf: folder.appendingPathComponent("listening-ratings.json")))
        let rows = try String(contentsOf: folder.appendingPathComponent("measurements.jsonl"), encoding: .utf8)
            .split(separator: "\n").map { try JSONDecoder().decode(PairedCalibrationSample.self, from: Data($0.utf8)) }
        let p = try recordedPolicy()
        let model = ModelManager()
        try await model.loadModel(from: resources.appendingPathComponent("FanPolicy.mlpackage"))
        var worst: Float = 0
        var micProposals = 0
        var windows = [Int: [[Float]]]()
        for name in ["mac", "reference"] {
            let file = try AVAudioFile(forReading: folder.appendingPathComponent(name + ".caf"))
            let extractor = AudioFeatureExtractor()
            // AVAudioFile can return short reads at packet boundaries.
            let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: 8192))
            var pcm: [Float] = []
            while pcm.count < file.length {
                try file.read(into: buffer)
                guard buffer.frameLength > 0 else { return XCTFail("Unexpected end of recorded audio") }
                let channel = try XCTUnwrap(buffer.floatChannelData?[0])
                pcm.append(contentsOf: UnsafeBufferPointer(start: channel, count: Int(buffer.frameLength)))
            }
            var count = 0
            for row in rows {
                guard let interval = ratings.ratings.first(where: {
                    ($0.sampleRangeHostTime[0]...$0.sampleRangeHostTime[1]).contains(row.hostTime)
                }) else { continue }
                let logged = try XCTUnwrap(name == "mac" ? row.mac : row.reference)
                // Align to the original 160-frame hop grid and include all 100 complete frames.
                let start = ((logged.endFrame - 512) / 160 - 99) * 160
                let range = Int(start)..<Int(start + 16352)
                guard range.lowerBound >= 0, range.upperBound <= pcm.count else { return XCTFail("Missing audio") }
                extractor.reset()
                let split = range.lowerBound + 16000
                XCTAssertNil(extractor.processSamples(Array(pcm[range.lowerBound..<split]), publish: false))
                let frames = try XCTUnwrap(extractor.processSamples(Array(pcm[split..<range.upperBound])))
                for j in 0..<40 { worst = max(worst, abs(frames[j].reduce(0,+)/100 - logged.mel[j])) }
                count += 1
                if name == "mac" {
                    let sample = try XCTUnwrap(row.telemetry)
                    let actual = try await model.predict(policy: p, input: prepared(sample, frames, p.contrast))
                    let summarized = try await model.predict(policy: p, input: prepared(sample, logged.mel.map { Array(repeating: $0, count: 100) }, p.contrast))
                    XCTAssertEqual(actual.leftTarget, summarized.leftTarget, accuracy: 0.002)
                    if actual.leftTarget > 0 { micProposals += 1 }
                    windows[interval.speedPercent, default: []].append(Array(pcm[range]))
                }
            }
            XCTAssertEqual(count, 40)
        }
        print("80 recorded audio windows, max log-mel error \(worst), \(micProposals) proposals on the 40 built-in mic windows")
        XCTAssertLessThan(worst, 0.001)
        XCTAssertEqual(micProposals, 0)

        // Same recorded waveform at two RPMs. At its native speed it is our
        // own fan. Overlay it on the low-speed recording to mimic a second
        // laptop starting, then remove it. Only the microphone signal changes.
        let low = try XCTUnwrap(windows[25]), other = try XCTUnwrap(windows[75])
        XCTAssertEqual(low.count, 10)
        XCTAssertEqual(other.count, 10)
        let base = snapshot()
        let extractor = AudioFeatureExtractor()
        var controller = AdaptiveController(policy: p)
        var masked = 0
        for tick in 0..<30 {
            let i = tick % 10, sourceOn = (10..<20).contains(tick)
            let pcm = sourceOn ? zip(low[i], other[i]).map(+) : low[i]
            XCTAssertTrue(pcm.allSatisfy { abs($0) < 0.999 })
            extractor.reset()
            let frames = try XCTUnwrap(extractor.processSamples(pcm))
            let out = try await model.predict(policy: p, input: prepared(base, frames, p.contrast),
                                              context: controller.context)
            let action = controller.evaluate(out, snapshot: base, now: Double(tick)/2, thermalPressure: false)
            if case .boost = action {
                XCTAssertTrue(sourceOn && tick >= 18)
                masked += 1
            }
        }
        XCTAssertEqual(masked, 2)
        print("Recorded PCM overlay simulation: \(masked) masked decisions, no control before or after the overlay")
    }
}

/// Exercise the actual timer, Core ML model and mode transitions without SMC or a microphone.
@MainActor
private final class Simulation: PolicySensors, HelperClientProtocol {
    let input: ModelInput
    let prep: TensorPreparator
    var time = 0.0
    var history = 60
    var sensorError: MacFanError?
    var commandError: MacFanError?
    var restoreConfirmed = true
    var manual = false
    var pressure = false
    var reading = snapshot()
    var helperReading = snapshot()
    var statusDelay = 0.0
    var begins = 0, restores = 0, commands = 0, recorded = 0, checks = 0
    init(_ p: PersonalPolicy) throws {
        prep = TensorPreparator(maxRPM: p.maxRPM)
        input = try prepared(snapshot(), p.spectra[0].map { Array(repeating: $0 + 3.3, count: 100) }, p.contrast)
    }
    func getCurrentModelInput(calibration: [[Float]]) throws -> ModelInput? {
        guard history >= 5 else { return nil }
        return ModelInput(micFeatures: input.micFeatures, tempHistory: input.tempHistory,
                          rpmHistory: input.rpmHistory, prevCommands: input.prevCommands,
                          calibration: calibration, historySamples: history)
    }
    func validateFreshness() throws {
        if let sensorError { throw sensorError }
    }
    func readAllSensors() throws -> SensorSnapshot { reading }
    func recordCommand(left: Float, right: Float) {
        recorded += 1
        XCTAssertEqual(recorded, commands)
    }
    func clearCommands() {}
    func beginControl(adaptive: Bool) async throws {
        XCTAssertTrue(adaptive)
        begins += 1
    }
    func setFanSpeeds(left: Float, right: Float) async throws -> HelperResponse {
        if let commandError { throw commandError }
        XCTAssertTrue(left > 0.25 && left <= 0.75 && right > 0.25 && right <= 0.75)
        commands += 1
        // Simulate the target readback required for a successful helper reply.
        reading = snapshot(prep.normalizedToRPM([left, right]))
        return HelperResponse(success: true)
    }
    func restoreSystemControl() async throws -> Bool {
        restores += 1
        if restoreConfirmed { reading = snapshot() }
        return restoreConfirmed
    }
    func getStatus() async throws -> HelperStatus {
        checks += 1
        time += statusDelay
        return HelperStatus(model: MacHardware.supportedModel, snapshot: helperReading, minimumRPM: [1200, 1200],
                            maximumRPM: [5779, 6241], manualControlActive: manual, lastSafetyEvent: nil)
    }
    func advance(_ loop: InferenceLoopManager, ticks: Int) async {
        for _ in 0..<ticks {
            time += 0.5
            await loop.runInferenceStep()?.value
        }
    }
    func getFanStatus() async throws -> FanReading { snapshot().fans }
}

extension PolicyTests {
    @MainActor
    func testHelperThermalStopRequiresVerifiedRecovery() async throws {
        let p = try policy(), model = ModelManager(), sim = try Simulation(p)
        try await model.loadModel(from: resources.appendingPathComponent("FanPolicy.mlpackage"))
        let loop = InferenceLoopManager(modelManager: model, sensorManager: sim, policy: p, helperClient: sim,
                                        now: { sim.time }, thermalPressure: { false })
        var events = [InferenceLogEntry.Event](), errors = [String]()
        loop.onDecision = { events.append($0.event) }
        loop.onError = { errors.append($0.localizedDescription) }
        loop.start(mode: .adaptive)
        await sim.advance(loop, ticks: 10)
        sim.commandError = AdaptiveThermalHold.commandError(AdaptiveThermalHold.temperature.rawValue)
        await sim.advance(loop, ticks: 1)
        XCTAssertEqual(events.suffix(3), [.acknowledged, .restored, .paused])
        sim.reading = snapshot(peak: 85)
        sim.commandError = nil
        await sim.advance(loop, ticks: 15)
        XCTAssertEqual([sim.commands, sim.restores, sim.checks], [1, 1, 0])
        sim.reading = snapshot()
        await sim.advance(loop, ticks: 11)
        XCTAssertEqual(events.suffix(2), [.resumed, .automatic])
        XCTAssertEqual(sim.checks, 1)
        await sim.advance(loop, ticks: 9)
        XCTAssertEqual(events.last, .acknowledged)
        XCTAssertTrue(errors.isEmpty)
        sim.commandError = AdaptiveThermalHold.commandError("Unrecognized helper fault")
        await sim.advance(loop, ticks: 1)
        XCTAssertEqual(events.suffix(2), [.failed, .restored])
        XCTAssertEqual(errors.count, 1)
        XCTAssertNil(loop.runInferenceStep())
        try await loop.stopAndWait()
    }

    @MainActor
    func testLiveLoopWithSimulatedHardware() async throws {
        let p = try policy()
        let model = ModelManager()
        try await model.loadModel(from: resources.appendingPathComponent("FanPolicy.mlpackage"))
        let sim = try Simulation(p)
        let loop = InferenceLoopManager(modelManager: model, sensorManager: sim, policy: p,
                                        helperClient: sim, thermalPressure: { false })
        var entries = [InferenceLogEntry]()
        loop.onDecision = { entries.append($0) }
        let proposed = expectation(description: "Observe reaches a boost recommendation")
        let stopped = expectation(description: "Adaptive hands back on stale sensor")
        loop.onInference = { _, status in
            if status.hasPrefix("Would boost") { proposed.fulfill() }
            if status.hasPrefix("Boosting") { sim.sensorError = .sensorInterrupted("Stale sensor") }
        }
        loop.onWaiting = { reason in
            XCTAssertEqual(reason, "Stale sensor")
            stopped.fulfill()
        }
        loop.onError = { XCTFail($0.localizedDescription) }
        loop.start(mode: .observe)
        await fulfillment(of: [proposed], timeout: 10)
        try await loop.stopAndWait()
        XCTAssertEqual([sim.begins, sim.commands, sim.restores], [0, 0, 0])
        XCTAssertTrue(entries.contains { $0.event == .wouldBoost })
        XCTAssertTrue(entries.allSatisfy { $0.acknowledgedRPM == nil })
        loop.start(mode: .adaptive)
        await fulfillment(of: [stopped], timeout: 10)
        try await loop.stopAndWait()
        XCTAssertEqual([sim.begins, sim.commands, sim.recorded, sim.restores], [1, 1, 1, 1])
        let applied = entries.compactMap(\.acknowledgedRPM)
        XCTAssertEqual(applied.count, 1)
        let firstRPM = try XCTUnwrap(applied.first?.first)
        XCTAssertGreaterThan(firstRPM, 1445)
        XCTAssertLessThanOrEqual(firstRPM, 1445 + Int((0.02 * Double(p.maxRPM[0])).rounded()))
        XCTAssertEqual(entries.suffix(4).map(\.event), [.preparing, .acknowledged, .restored, .paused])
    }
}

extension PolicyTests {
    func testHeldOutControllerReplay() async throws {
        try await replay(legacy: false)
    }

    func testTrainingLowSpeedReplay() async throws {
        try await replay(legacy: true)
    }

    /// Keep diagnostic replays of the older low-speed training sessions
    /// separate from holdout results. Neither replay changes recorded RPM.
    private func replay(legacy: Bool) async throws {
        struct Report: Decodable {
            struct Session: Decodable {
                let partition: String?
                let version: Int
                let thermalWindows: Int?
            }
            let modelID: String
            let sessions: [String: Session]
        }
        let source = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support/MacFan/Calibration")
        let url = root.appendingPathComponent("TrainingPipeline/models/validation-beta4.json")
        guard FileManager.default.fileExists(atPath: url.path), FileManager.default.fileExists(atPath: source.path)
        else { throw XCTSkip("The private report and recordings are required") }
        let report = try JSONDecoder().decode(Report.self, from: Data(contentsOf: url))
        let p = try recordedPolicy()
        guard report.modelID == p.id else { throw XCTSkip("Local profile differs from the original replay data") }
        let model = ModelManager()
        try await model.loadModel(from: resources.appendingPathComponent("FanPolicy.mlpackage"))
        let prep = TensorPreparator(maxRPM: p.maxRPM)
        var replayed = 0, boosts = 0, highTemperature = 0
        var unmasked = 0
        for (key, session) in report.sessions where (session.thermalWindows ?? 0) > 0 {
            guard legacy ? (session.partition == "fit" && session.version == 1) : session.partition == "holdout"
            else { continue }
            let journal = source.appendingPathComponent(key + "/measurements.jsonl")
            let rows = try String(contentsOf: journal, encoding: .utf8).split(separator: "\n")
                .map { try JSONDecoder().decode(PairedCalibrationSample.self, from: Data($0.utf8)) }
            var frames: (Int64, Int64) = (0, 0)
            let samples = rows.filter { row in
                guard let reference = row.reference, row.mac.endFrame > frames.0, reference.endFrame > frames.1 else { return false }
                frames = (row.mac.endFrame, reference.endFrame)
                return true
            }
            var controller = AdaptiveController(policy: p)
            let first = try XCTUnwrap(samples.first).hostTime
            let last = try XCTUnwrap(samples.last).hostTime
            var history = [SensorSnapshot]()
            var index = 0, count = 0
            for now in stride(from: first, to: last - 5, by: 1) {
                while index + 1 < samples.count, samples[index + 1].hostTime <= now { index += 1 }
                let row = samples[index]
                XCTAssertLessThanOrEqual(now - row.hostTime, 1.5)
                let temps = try XCTUnwrap(row.telemetry).temperatures
                let snapshot = SensorSnapshot(temperatures: temps, fans: try XCTUnwrap(row.fans))
                history.append(snapshot)
                guard history.count >= 60 else { continue }
                let input = try prep.makeModelInput(
                    micFeatures: row.mac.mel.map { Array(repeating: $0, count: 100) },
                    tempHistory: history.suffix(60).map(\.temperatures),
                    rpmHistory: history.suffix(60).map(\.fans),
                    prevCommands: Array(repeating: Array(repeating: 0, count: 10), count: 2),
                    calibration: p.contrast)
                let result = try await model.predict(policy: p, input: input, context: controller.context)
                let hot = temps.allTemps.contains(where: { $0 >= 85 })
                if hot { highTemperature += 1 }
                if case .boost(let values) = controller.evaluate(result, snapshot: snapshot, now: now,
                                                                 thermalPressure: false) {
                    XCTAssertFalse(hot)
                    XCTAssertLessThanOrEqual(values.max()!, result.fanTargets.min()!)
                    XCTAssertGreaterThan(p.roomBudget(for: result), 0)
                    XCTAssertLessThanOrEqual(values.max()!, try XCTUnwrap(controller.incrementalLimit))
                    XCTAssertLessThanOrEqual(try XCTUnwrap(controller.estimatedChangeDB), p.changeBudgetDB)
                    for i in 0..<2 {
                        XCTAssertGreaterThanOrEqual(Int((values[i] * Float(p.maxRPM[i])).rounded()) + 5,
                                                    snapshot.fans.targetRPMs[i])
                    }
                    if p.roomBudget(for: result) == 0 { unmasked += 1 }
                    boosts += 1
                }
                count += 1
            }
            XCTAssertEqual(count, session.thermalWindows)
            replayed += count
        }
        XCTAssertGreaterThan(replayed, 0)
        XCTAssertEqual(unmasked, 0)
        if !legacy { XCTAssertGreaterThan(highTemperature, 0) }
        print("Swift \(legacy ? "training" : "holdout") replay: \(replayed) decisions, \(highTemperature) at or above 85 C, \(boosts) boost proposals (\(unmasked) without masking)")
    }
}

extension PolicyTests {
    func testQuietStartAndThermalHistory() async throws {
        let p = try policy()
        let model = ModelManager()
        try await model.loadModel(from: resources.appendingPathComponent("FanPolicy.mlpackage"))
        let prep = TensorPreparator(maxRPM: p.maxRPM)
        let low = snapshot([1200, 1200])
        let buffer = SensorBuffer()
        func input(_ degrees: [Double], extraDB: Float = 0) throws -> ModelInput {
            let t = degrees.map { c in
                TemperatureReading(cpuTemp: c, gpuTemp: c, coreTemps: Array(repeating: c, count: 8),
                                   efficiencyTemps: [c, c])
            }
            return try prep.makeModelInput(
                micFeatures: p.spectra[0].map { Array(repeating: $0 + extraDB * log(10) / 10, count: 100) },
                tempHistory: t, rpmHistory: Array(repeating: low.fans, count: t.count),
                prevCommands: buffer.getCommandHistory(), calibration: p.contrast)
        }
        for i in 1...5 {
            buffer.appendTemperature(low.temperatures)
            buffer.appendFanReading(low.fans)
            XCTAssertEqual(buffer.isReady, i == 5)
        }
        buffer.reset()
        XCTAssertFalse(buffer.isReady)
        XCTAssertThrowsError(try input([51, 52, 53, 54]))
        let cool = try await model.predict(policy: p, input: input(Array(repeating: 45, count: 60), extraDB: 30))
        XCTAssertEqual(cool.leftTarget, 0)
        let early = try await model.predict(policy: p, input: input(Array(repeating: 50, count: 5)))
        XCTAssertEqual(early.historySamples, 5)
        XCTAssertEqual(early.thermalForecast, [50, 50])
        XCTAssertEqual(early.leftTarget, 0)
        let rising = try await model.predict(policy: p, input: input(Array(repeating: 48, count: 59) + [57]))
        XCTAssertGreaterThan(rising.thermalForecast[0], 50)
        XCTAssertEqual(rising.leftTarget, 0)
        let cooling = try await model.predict(policy: p, input: input(Array(repeating: 62, count: 55) + Array(repeating: 45, count: 5)))
        XCTAssertLessThan(cooling.thermalForecast[0], 50)
        XCTAssertGreaterThan(cooling.thermalForecast[1], 50)
        XCTAssertEqual(cooling.leftTarget, 0)
        let startup = try await model.predict(policy: p, input: input(Array(repeating: 52, count: 5), extraDB: 30))
        XCTAssertGreaterThan(startup.leftTarget, 0.25)
        for output in [early, startup] {
            var controller = AdaptiveController(policy: p)
            for tick in 0...10 {
                let action = controller.evaluate(output, snapshot: low, now: Double(tick)/2, thermalPressure: false)
                guard case .automatic = action else { return XCTFail("No boost during warm-up") }
            }
        }
    }

    func testSpikeAtConfirmationAndMissingMask() throws {
        let p = try policy(), low = snapshot([1360, 1450])
        var controller = AdaptiveController(policy: p)
        let quiet = fixture(p, noise: 0), loud = fixture(p)
        for i in 0...32 {
            let masked = i == 4 || (8..<22).contains(i)
            let result = controller.evaluate(masked ? loud : quiet, snapshot: low, now: Double(i)/2, thermalPressure: false)
            if (16..<22).contains(i) {
                guard case .boost(let targets) = result else { return XCTFail("Expected a masked increase") }
                XCTAssertGreaterThan(targets.min()!, 0.23)
            } else {
                guard case .automatic = result else { return XCTFail("Transient or lost masking") }
            }
        }
    }

    func testDecisionLogRotationAndPrivacy() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let log = DecisionLog(directory: dir, byteLimit: 512) { XCTFail($0) }
        let p = try policy()
        let controller = AdaptiveController(policy: p)
        for i in 0..<6 {
            log.append(.init(mode: .observe, event: .automatic, reason: String(i), controller: controller,
                             snapshot: snapshot(), output: fixture(p)))
        }
        await log.flush()
        for file in ["current.jsonl", "previous.jsonl"] {
            let data = try Data(contentsOf: dir.appendingPathComponent(file))
            XCTAssertLessThanOrEqual(data.count, 512)
            let string = String(decoding: data, as: UTF8.self)
            for key in ["ambientEstimate", "fanContribution", "acknowledgedRPM", "micFeatures"] {
                XCTAssertFalse(string.contains(key))
            }
            if file == "current.jsonl" { XCTAssertTrue(string.contains(#""reason":"5""#)) }
        }
        try FileManager.default.removeItem(at: dir)
    }
}

extension PolicyTests {
    /// Feed the room and the fan's own predicted power back through the real
    /// graph. Assume one tick of actuator lag and a steady 25% automatic floor.
    func testFeedbackWithSimulatedRampAndRoomStopping() async throws {
        let p = try policy()
        let model = ModelManager()
        try await model.loadModel(from: resources.appendingPathComponent("FanPolicy.mlpackage"))
        let prep = TensorPreparator(maxRPM: p.maxRPM)
        let buffer = SensorBuffer()
        let t = TemperatureReading(cpuTemp: 55, gpuTemp: 55, coreTemps: Array(repeating: 55, count: 8),
                                   efficiencyTemps: [55, 55])
        for _ in 0..<60 {
            buffer.appendTemperature(t)
            buffer.appendFanReading(snapshot().fans)
        }
        var controller = AdaptiveController(policy: p)
        var last = prep.rpmToNormalized(snapshot().fans.targetRPMs), actual = last
        var maximum: Float = 0
        for tick in 0...37 {
            let rpm = prep.normalizedToRPM(actual), target = prep.normalizedToRPM(last)
            let fans = FanReading(leftActualRPM: rpm[0], rightActualRPM: rpm[1],
                                  leftTargetRPM: target[0], rightTargetRPM: target[1])
            if tick.isMultiple(of: 2) { buffer.appendFanReading(fans) }
            let speed = actual.max()!
            let step = min(2, Int(speed * 4) - 1)
            let fraction = speed * 4 - Float(step + 1)
            let frames: [[Float]] = (0..<40).map { j in
                let fan = p.spectra[step][j] * (1 - fraction) + p.spectra[step + 1][j] * fraction
                let room: Float = tick < 35 ? 999 * exp(p.spectra[0][j]) : 0
                return Array(repeating: log(exp(fan) + room), count: 100)
            }
            let input = try prep.makeModelInput(micFeatures: frames, tempHistory: buffer.getTemperatureHistory(),
                rpmHistory: buffer.getRPMHistory(), prevCommands: buffer.getCommandHistory(), calibration: p.contrast)
            let output = try await model.predict(policy: p, input: input, context: controller.context)
            let decision = controller.evaluate(output, snapshot: SensorSnapshot(temperatures: t, fans: fans),
                                               now: Double(tick)/2, thermalPressure: false)
            actual = last
            if tick < 8 || tick >= 35 {
                guard case .automatic = decision else { return XCTFail("Unexpected increase without a stable mask") }
                if tick >= 35 { XCTAssertEqual(output.leftTarget, 0) }
            } else {
                guard case .boost(let targets) = decision else { return XCTFail("Stopped at tick \(tick)") }
                XCTAssertLessThanOrEqual(targets.max()!, 0.75)
                XCTAssertLessThanOrEqual(targets[0] - last[0], 0.02001)
                last = targets
                maximum = max(maximum, targets[0])
                buffer.appendCommand(last[0], last[1])
            }
        }
        XCTAssertGreaterThan(maximum, 0.27)
        XCTAssertLessThanOrEqual(maximum, 0.33)
    }

    func testSecondFanWithClosedLoopFeedback() async throws {
        // Use the calibrated 75% fan spectrum as a stand-in for another
        // laptop. Its level and the simulated rotor response are assumptions.
        let p = try policy(), model = ModelManager()
        try await model.loadModel(from: resources.appendingPathComponent("FanPolicy.mlpackage"))
        // Check a weak source as well as the two sustained masking levels.
        for power: Float in [0.01, 0.3, 0.6] {
            try await simulateSecondFan(p, model: model, power: power)
        }
    }

    private func simulateSecondFan(_ p: PersonalPolicy, model: ModelManager, power: Float) async throws {
        let prep = TensorPreparator(maxRPM: p.maxRPM), buffer = SensorBuffer()
        let base = snapshot([2317, 2502])
        let belowThreshold = power == 0.01
        var c = AdaptiveController(policy: p)
        for i in 0..<240 {
            buffer.appendFanReading(base.fans)
            buffer.appendTemperature(base.temperatures)
            _ = c.evaluate(fixture(p, noise: 0), snapshot: base, now: Double(i), thermalPressure: true)
        }
        var actual = base.fans.actualRPMs, target = actual
        var active = false, windows = 0, commands = 0, quietCommands = 0
        let stop = 110 // During the third window, well before scheduled handback.
        var peakDelta = [0, 0]
        var peakDB: Float = 0
        var starts = [Int](), handbacks = [Int]()
        // Allow for the extra inference that establishes a fresh automatic
        // reference whenever the graph starts with no masking credit.
        for tick in 0..<167 {
            let fans = FanReading(leftActualRPM: actual[0], rightActualRPM: actual[1],
                                  leftTargetRPM: target[0], rightTargetRPM: target[1])
            if tick.isMultiple(of: 2) { buffer.appendFanReading(fans) }
            let fraction = try XCTUnwrap(prep.rpmToNormalized(actual).max()) * 4 - 1
            XCTAssertTrue((0...1).contains(fraction))
            let frames: [[Float]] = (0..<40).map { j in
                let own = exp(p.spectra[0][j] * (1 - fraction) + p.spectra[1][j] * fraction)
                let other: Float = tick < stop ? power * (exp(p.spectra[2][j]) - exp(p.spectra[0][j])) : 0
                return Array(repeating: log(own + other), count: 100)
            }
            let input = try prep.makeModelInput(micFeatures: frames, tempHistory: buffer.getTemperatureHistory(),
                rpmHistory: buffer.getRPMHistory(), prevCommands: buffer.getCommandHistory(), calibration: p.contrast)
            let out = try await model.predict(policy: p, input: input, context: c.context)
            let now = 240 + Double(tick)/2
            let action = c.evaluate(out, snapshot: .init(temperatures: base.temperatures, fans: fans),
                                    now: now, thermalPressure: false)
            actual = target
            if tick == stop { XCTAssertEqual(active, !belowThreshold) }
            switch action {
            case .automatic:
                if active {
                    handbacks.append(tick)
                    if tick != stop { XCTAssertEqual(tick - starts.last!, 30) }
                    buffer.clearCommands()
                    c.didRestoreAutomatic(at: now)
                }
                target = base.fans.targetRPMs
                active = false
            case .boost(let values):
                XCTAssertGreaterThanOrEqual(tick, 8)
                XCTAssertGreaterThan(p.roomBudget(for: out), 0)
                XCTAssertEqual(c.context.reference, prep.rpmToNormalized(base.fans.actualRPMs).min()!, accuracy: 0.0001)
                if !active {
                    if let restored = handbacks.last { XCTAssertGreaterThanOrEqual(tick - restored, 10) }
                    starts.append(tick)
                    c.didPrepareBaseline()
                    active = true
                    windows += 1
                    continue
                }
                buffer.appendCommand(values[0], values[1])
                c.didAcknowledgeCommand()
                target = prep.normalizedToRPM(values)
                for i in 0..<2 { peakDelta[i] = max(peakDelta[i], target[i] - base.fans.targetRPMs[i]) }
                peakDB = max(peakDB, try XCTUnwrap(c.estimatedChangeDB))
                if tick >= stop { quietCommands += 1 }
                commands += 1
            }
        }
        XCTAssertEqual(windows, belowThreshold ? 0 : 3)
        XCTAssertEqual(handbacks.count, windows)
        if belowThreshold {
            XCTAssertEqual(commands, 0)
        } else {
            XCTAssertGreaterThan(commands, 2 * 29)
            XCTAssertGreaterThan(peakDelta.min()!, 100)
        }
        XCTAssertEqual(quietCommands, 0)
        XCTAssertLessThanOrEqual(peakDB, p.changeBudgetDB)
        XCTAssertEqual(target, base.fans.targetRPMs)
        print("Second fan simulation: power \(power), \(windows) windows, \(commands) commands (\(quietCommands) after source stopped), peak +\(peakDelta) RPM, +\(peakDB) dB")
    }
}

extension PolicyTests {
    @MainActor
    func testRecoveryAfterSensorLossDuringBoost() async throws {
        let p = try policy(), model = ModelManager(), sim = try Simulation(p)
        try await model.loadModel(from: resources.appendingPathComponent("FanPolicy.mlpackage"))
        let loop = InferenceLoopManager(modelManager: model, sensorManager: sim, policy: p, helperClient: sim,
                                        now: { sim.time }, thermalPressure: { sim.pressure })
        var events = [InferenceLogEntry.Event]()
        loop.onDecision = { events.append($0.event) }
        loop.onError = { XCTFail($0.localizedDescription) }
        loop.start(mode: .adaptive)
        await sim.advance(loop, ticks: 10)
        XCTAssertEqual(sim.commands, 1)
        sim.history = 0
        await sim.advance(loop, ticks: 3)
        XCTAssertEqual(events.suffix(2), [.restored, .paused])
        XCTAssertEqual(sim.restores, 1)
        sim.history = 59
        await sim.advance(loop, ticks: 14)
        sim.history = 60
        sim.reading = snapshot(peak: 85)
        await sim.advance(loop, ticks: 12)
        sim.reading = snapshot()
        sim.pressure = true
        await sim.advance(loop, ticks: 12)
        sim.pressure = false
        await sim.advance(loop, ticks: 9)
        sim.sensorError = .sensorInterrupted("Microphone audio clipped.")
        await sim.advance(loop, ticks: 1)
        sim.sensorError = nil
        await sim.advance(loop, ticks: 10)
        XCTAssertEqual([sim.commands, sim.checks, sim.begins], [1, 0, 1])
        sim.helperReading = snapshot(peak: 86)
        await sim.advance(loop, ticks: 1)
        XCTAssertEqual(sim.checks, 1)
        XCTAssertFalse(events.contains(.resumed))
        sim.helperReading = snapshot()
        await sim.advance(loop, ticks: 11)
        XCTAssertEqual(events.suffix(2), [.resumed, .automatic])
        XCTAssertEqual(events.filter { $0 == .paused }.count, 1)
        await sim.advance(loop, ticks: 7)
        XCTAssertEqual(sim.begins, 1, "Reconfirm masking from scratch")
        await sim.advance(loop, ticks: 2)
        XCTAssertEqual([sim.begins, sim.commands, sim.checks], [2, 2, 2])
        XCTAssertEqual(events.suffix(2), [.preparing, .acknowledged])
        sim.time += 5
        await sim.advance(loop, ticks: 1)
        XCTAssertEqual(events.suffix(2), [.restored, .paused])
        try await loop.stopAndWait()
        XCTAssertNil(loop.runInferenceStep())
        XCTAssertEqual(sim.restores, 2)
    }

    @MainActor
    func testRecoveryRejectsStaleStatusAndManualControl() async throws {
        let p = try policy(), model = ModelManager(), sim = try Simulation(p)
        try await model.loadModel(from: resources.appendingPathComponent("FanPolicy.mlpackage"))
        let loop = InferenceLoopManager(modelManager: model, sensorManager: sim, policy: p, helperClient: sim,
                                        now: { sim.time }, thermalPressure: { false })
        var events = [InferenceLogEntry.Event]()
        loop.onDecision = { events.append($0.event) }
        sim.sensorError = .sensorInterrupted("Microphone is silent.")
        loop.start(mode: .adaptive)
        await sim.advance(loop, ticks: 2)
        sim.sensorError = nil
        sim.statusDelay = 1
        await sim.advance(loop, ticks: 11)
        XCTAssertEqual(events, [.paused])
        sim.statusDelay = 0
        sim.manual = true
        await sim.advance(loop, ticks: 11)
        XCTAssertEqual(events, [.paused, .failed])
        XCTAssertNil(loop.runInferenceStep())
        XCTAssertEqual([sim.checks, sim.begins, sim.commands], [2, 0, 0])
        try await loop.stopAndWait()
    }

    @MainActor
    func testFailedHandbackAndInvalidModelInputStayStopped() async throws {
        let p = try policy(), model = ModelManager(), sim = try Simulation(p)
        try await model.loadModel(from: resources.appendingPathComponent("FanPolicy.mlpackage"))
        let loop = InferenceLoopManager(modelManager: model, sensorManager: sim, policy: p, helperClient: sim,
                                        now: { sim.time }, thermalPressure: { false })
        var errors = [String]()
        loop.onError = { errors.append($0.localizedDescription) }
        loop.onWaiting = { _ in XCTFail("Unsafe to auto-resume") }
        loop.start(mode: .adaptive)
        await sim.advance(loop, ticks: 10)
        sim.restoreConfirmed = false
        sim.history = 0
        await sim.advance(loop, ticks: 1)
        XCTAssertNil(loop.runInferenceStep())
        XCTAssertTrue(errors.first?.contains("Restoration pending") == true)
        sim.restoreConfirmed = true
        try await loop.stopAndWait()
        sim.history = 60
        sim.sensorError = .invalidSensorData("Malformed input")
        loop.start(mode: .adaptive)
        await sim.advance(loop, ticks: 1)
        XCTAssertNil(loop.runInferenceStep())
        XCTAssertEqual(errors.count, 2)
        XCTAssertEqual(sim.commands, 1)
        try await loop.stopAndWait()
    }
}

extension PolicyTests {
    func testMicrophoneContinuityAndValidation() throws {
        let extractor = AudioFeatureExtractor()
        let mic = MicrophoneCapture(extractor: extractor)
        let samples = Array(repeating: Float(0.2), count: 16_352)
        try mic.checkContinuity(hostStart: 0, hostEnd: 1, recording: false)
        XCTAssertNotNil(extractor.processSamples(samples))
        try mic.checkContinuity(hostStart: 2, hostEnd: 2.1, recording: false)
        XCTAssertNil(extractor.processSamples(Array(samples.dropLast(1))))
        XCTAssertNotNil(extractor.processSamples([0.2]))
        mic.setInterrupted(true, recording: false)
        mic.setInterrupted(false, recording: false)
        XCTAssertNil(extractor.processSamples(Array(samples.dropLast(1))))
        XCTAssertNotNil(extractor.processSamples([0.2]))
        try mic.checkContinuity(hostStart: 2, hostEnd: 2.1, recording: true)
        XCTAssertThrowsError(try mic.checkContinuity(hostStart: 3, hostEnd: 4, recording: true)) { error in
            guard case MacFanError.calibrationFailed = error else { return XCTFail(error.localizedDescription) }
        }
        mic.setInterrupted(true, recording: true)
        XCTAssertThrowsError(try mic.measurement())
        func validate(age: Double = 0.25, peak: Float = 0.2, rms: Float = -24) throws {
            let m = AudioMeasurement(hostEndTime: 1, receivedHostTime: 1, sourceEndTime: 1, endFrame: 16352,
                                     rmsDBFS: rms, peak: peak, mel: Array(repeating: -21, count: 40))
            try AudioSessionManager.validate(m, now: 1 + age)
        }
        XCTAssertThrowsError(try validate(age: 1))
        XCTAssertThrowsError(try validate(peak: 0.999))
        XCTAssertThrowsError(try validate(rms: -110))
        XCTAssertNoThrow(try validate())
    }

    @MainActor
    func testTelemetryGapsUseAcquisitionTime() throws {
        let sensors = SensorManager(audioSessionManager: AudioSessionManager(featureExtractor: AudioFeatureExtractor()),
                                    tensorPreparator: TensorPreparator())
        let start = HelperConfiguration.now - 20
        for i in 0..<5 { sensors.receiveTelemetry(.success(snapshot()), at: start + Double(i)) }
        XCTAssertTrue(sensors.isBufferReady)
        XCTAssertThrowsError(try sensors.validateFreshness()) { error in
            XCTAssertTrue(error.localizedDescription.contains("history"))
        }
        sensors.receiveTelemetry(.success(snapshot()), at: start + 9)
        XCTAssertFalse(sensors.isBufferReady)
        for i in 10...13 { sensors.receiveTelemetry(.success(snapshot()), at: start + Double(i)) }
        XCTAssertTrue(sensors.isBufferReady)
        sensors.receiveTelemetry(.failure(MacFanError.smcReadFailed(key: "Tp01", code: 1)), at: start + 14)
        XCTAssertFalse(sensors.isBufferReady)
        XCTAssertThrowsError(try sensors.getCurrentModelInput(calibration: [])) { error in
            guard case MacFanError.sensorInterrupted = error else { return XCTFail(error.localizedDescription) }
        }
    }
}

extension PolicyTests {
    @MainActor
    func testObserveRestartsWithoutHelperAndStopCancelsPendingRecovery() async throws {
        let p = try policy(), model = ModelManager(), sim = try Simulation(p)
        try await model.loadModel(from: resources.appendingPathComponent("FanPolicy.mlpackage"))
        let loop = InferenceLoopManager(modelManager: model, sensorManager: sim, policy: p, helperClient: sim,
                                        now: { sim.time }, thermalPressure: { false })
        var events = [InferenceLogEntry.Event]()
        loop.onDecision = { events.append($0.event) }
        loop.start(mode: .observe)
        sim.history = 0
        await sim.advance(loop, ticks: 1)
        XCTAssertTrue(events.isEmpty)
        sim.history = 5
        await sim.advance(loop, ticks: 1)
        sim.history = 0
        await sim.advance(loop, ticks: 1)
        sim.history = 5
        await sim.advance(loop, ticks: 1)
        XCTAssertEqual(events, [.automatic, .paused, .resumed, .automatic])
        try await loop.stopAndWait()
        loop.start(mode: .adaptive)
        sim.history = 0
        await sim.advance(loop, ticks: 1)
        sim.history = 60
        await sim.advance(loop, ticks: 9)
        try await loop.stopAndWait()
        loop.start(mode: .observe)
        await sim.advance(loop, ticks: 14)
        XCTAssertEqual(events.last, .wouldBoost)
        XCTAssertEqual([sim.checks, sim.begins, sim.commands, sim.restores], [0, 0, 0, 0])
        try await loop.stopAndWait()
    }
}
