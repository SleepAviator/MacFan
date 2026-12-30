import XCTest
import AVFAudio
import CoreML
import IOKit.ps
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

    func testSettledTargetCheckRejectsDemandChangeOnEitherFan() {
        let expected = [3200, 3450]
        let lag = FanReading(leftActualRPM: 3000, rightActualRPM: 3560,
                             leftTargetRPM: 3205, rightTargetRPM: 3445)
        XCTAssertTrue(lag.matchesTargets(expected))
        XCTAssertFalse(lag.matchesTargets([]))
        XCTAssertFalse(lag.matchesTargets([Int.max, 3450]))
        for changed in [[3206, 3450], [3200, 3456], [3194, 3450], [3200, 3444]] {
            XCTAssertFalse(snapshot(changed).fans.matchesTargets(expected))
        }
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

    func testPreviewCannotFallBelowRisingAutomaticTarget() throws {
        let p = try policy(), base = snapshot([3467, 3745])
        let room = fixture(p, noise: 9)
        var controller = AdaptiveController(policy: p)
        for tick in 0...8 {
            _ = controller.evaluate(room, snapshot: base, now: Double(tick)/2, thermalPressure: false)
        }
        let first = try XCTUnwrap(controller.commandRPM.first)
        // The automatic target has moved within the 5 RPM readback tolerance.
        // That tolerance applies to our commands, never to the system floor.
        let higher = FanReading(leftActualRPM: 3467, rightActualRPM: 3745,
                                leftTargetRPM: first + 2, rightTargetRPM: 3745)
        let next = SensorSnapshot(temperatures: base.temperatures, fans: higher)
        guard case .automatic = controller.evaluate(room, snapshot: next, now: 4.5, thermalPressure: false)
        else { return XCTFail("A preview cannot offer less cooling than the new automatic demand.") }
        XCTAssertNil(controller.estimatedChangeDB)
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
            try c.didAcknowledgeCommand(actualRPM: sample.fans.actualRPMs, output: output)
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

    func testFadingRoomLowersTargetsBeforeTheRotorsCatchUp() throws {
        let p = try policy(), base = [3467, 3745]
        var c = AdaptiveController(policy: p)
        var actual = base, target = base, high = [Int](), low = [Int](), guardedLow = [Int]()
        for tick in 0...28 {
            let noise: Float = tick == 14 ? 8.5 : (tick == 15 ? 8 : 9)
            let room = fixture(p, noise: noise)
            let reading = SensorSnapshot(temperatures: snapshot().temperatures,
                fans: FanReading(leftActualRPM: actual[0], rightActualRPM: actual[1],
                                 leftTargetRPM: target[0], rightTargetRPM: target[1]))
            let action = c.evaluate(room, snapshot: reading, now: Double(tick)/2, thermalPressure: false)
            if tick < 8 { continue }
            guard case .boost = action else { return XCTFail("Unexpected handback at \(tick)") }
            if tick == 8 { c.didPrepareBaseline(); continue }
            let used = try XCTUnwrap(c.guardedMaskingDB)
            let guardedRPM = zip(c.commandRPM, try XCTUnwrap(c.rpmReserve)).map(+)
            XCTAssertLessThanOrEqual(used, p.roomBudget(for: room))
            XCTAssertLessThanOrEqual(try XCTUnwrap(c.guardedChangeDB), p.changeBudgetDB)
            XCTAssertTrue(zip(c.commandRPM, base).allSatisfy { $0 > $1 })
            if tick == 13 {
                high = c.commandRPM
                XCTAssertEqual(used, 4.8, accuracy: 0.001)
            } else if tick == 14 || tick == 15 {
                XCTAssertTrue(zip(c.commandRPM, target).allSatisfy { $0 < $1 })
                XCTAssertEqual(used, tick == 14 ? 4.4 : 3, accuracy: 0.001)
                low = c.commandRPM
                guardedLow = guardedRPM
            } else if (16...21).contains(tick) {
                // A rotor can coast above a falling target. The learned
                // reserve may change but the acoustic bound must stay put.
                XCTAssertEqual(guardedRPM, guardedLow, "A rebound needs fresh evidence")
                XCTAssertEqual(used, 3, accuracy: 0.001)
            }
            try c.didAcknowledgeCommand(actualRPM: actual, output: room)
            actual = target
            target = c.commandRPM
        }
        XCTAssertTrue(zip(target, low).allSatisfy { $0 > $1 })
        XCTAssertTrue(zip(target, high).allSatisfy { $0 <= $1 })
    }

    func testVariableMaskingKeepsLessCreditThanSteadySoundAtTheSameMinimum() throws {
        let p = try policy(), base = snapshot([3467, 3745])
        var steady = AdaptiveController(policy: p), varying = AdaptiveController(policy: p)
        for tick in 0...15 {
            let now = Double(tick)/2
            _ = steady.evaluate(fixture(p, noise: 8), snapshot: base, now: now, thermalPressure: false)
            _ = varying.evaluate(fixture(p, noise: tick.isMultiple(of: 2) ? 11 : 8),
                                 snapshot: base, now: now, thermalPressure: false)
        }
        XCTAssertEqual(try XCTUnwrap(steady.guardedMaskingDB), 4, accuracy: 0.001)
        XCTAssertEqual(varying.guardedMaskingDB, 0)
        XCTAssertTrue(zip(steady.commandRPM, varying.commandRPM).allSatisfy { $0 > $1 })
        XCTAssertLessThanOrEqual(try XCTUnwrap(varying.guardedChangeDB), p.changeBudgetDB)
    }

    func testFirstDropAfterSteadySoundFitsEvenAtReservedRPM() throws {
        let p = try policy(), prep = TensorPreparator(maxRPM: p.maxRPM)
        for (base, initial, faded) in [([2556, 2748], Float(3), Float(2.4)),
                                       ([3250, 3493], Float(9), Float(7.2))] {
            var c = AdaptiveController(policy: p)
            var sample = snapshot(base)
            let room = fixture(p, noise: initial + p.maskingMarginDB)
            for tick in 0...18 {
                let action = c.evaluate(room, snapshot: sample, now: Double(tick)/2, thermalPressure: false)
                if tick < 8 { continue }
                guard case .boost = action else { return XCTFail("Expected steady masked cooling") }
                if tick == 8 { c.didPrepareBaseline(); continue }
                try c.didAcknowledgeCommand(actualRPM: sample.fans.actualRPMs, output: room)
                sample = snapshot(c.commandRPM)
            }
            let target = c.commandRPM
            let coast = zip(target, try XCTUnwrap(c.rpmReserve)).map(+)
            let change = p.soundChangeDB(from: c.context.reference,
                to: prep.rpmToNormalized(coast).max()!, budget: faded)
            XCTAssertLessThanOrEqual(change, p.changeBudgetDB)
            let reading = SensorSnapshot(temperatures: sample.temperatures, fans: FanReading(
                leftActualRPM: coast[0], rightActualRPM: coast[1],
                leftTargetRPM: target[0], rightTargetRPM: target[1]))
            let result = c.evaluate(fixture(p, noise: faded + p.maskingMarginDB),
                                    snapshot: reading, now: 9.5, thermalPressure: false)
            XCTAssertEqual(try XCTUnwrap(c.measuredSpeedChangeDB), change, accuracy: 0.00001)
            if case .boost = result {
                XCTAssertTrue(zip(c.commandRPM, target).allSatisfy { $0 < $1 })
            }
        }
    }

    func testHeatEstimateUsesOnlyOneCompleteInitialWindow() throws {
        let p = try policy(), base = snapshot(), room = fixture(p)
        func prediction(_ temp: Float, count: Int = 60) -> ModelOutput {
            ModelOutput(fanTargets: room.fanTargets, ambientEstimate: room.ambientEstimate,
                        fanContribution: [], uncertainty: room.uncertainty,
                        thermalForecast: [temp, temp], historySamples: count)
        }
        var warm = AdaptiveController(policy: p)
        _ = warm.evaluate(room, snapshot: base, now: 100, thermalPressure: false)
        XCTAssertEqual(warm.context.heat, 1 - exp(-Float(60) / 120), accuracy: 0.0001)
        _ = warm.evaluate(room, snapshot: base, now: 101, thermalPressure: false)
        XCTAssertEqual(warm.context.heat, 1 - exp(-Float(61) / 120), accuracy: 0.0001)
        _ = warm.evaluate(room, snapshot: base, now: 103, thermalPressure: false)
        XCTAssertEqual(warm.context.heat, 0, "A prediction gap clears the estimate")
        for (output, pressure) in [(prediction(76, count: 59), false), (prediction(45), false), (room, true)] {
            var c = AdaptiveController(policy: p)
            _ = c.evaluate(output, snapshot: base, now: 0, thermalPressure: pressure)
            XCTAssertEqual(c.context.heat, 0)
            _ = c.evaluate(room, snapshot: base, now: 0.5, thermalPressure: false)
            XCTAssertLessThan(c.context.heat, 0.005)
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
            try c.didAcknowledgeCommand(actualRPM: sample.fans.actualRPMs, output: output)
            sample = snapshot(TensorPreparator(maxRPM: p.maxRPM).normalizedToRPM(targets))
        }
        let restored = start + 15.3
        c.didRestoreAutomatic(at: restored)
        let room = fixture(p, noise: 5.84)
        // A single quiet or unsafe sample during handback restarts the
        // four-second confirmation from the next valid sample at 3.5 s.
        for (output, reading) in [(quiet, base), (room, snapshot(peak: 85))] {
            var interrupted = c
            for tick in 1...15 {
                let action = interrupted.evaluate(tick == 6 ? output : room, snapshot: tick == 6 ? reading : base,
                                                  now: restored + Double(tick)/2, thermalPressure: false)
                if tick < 15 {
                    guard case .automatic = action else { return XCTFail("Reused masking across an interruption") }
                } else {
                    guard case .boost = action else { return XCTFail("Fresh confirmation should permit renewal") }
                }
            }
        }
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

    func testHandbackPrimesCoreMLWithoutBankingSoundOrCreditingCoast() async throws {
        let p = try policy(), model = ModelManager(), base = snapshot([3467, 3745])
        try await model.loadModel(from: resources.appendingPathComponent("FanPolicy.mlpackage"))
        let room = fixture(p), quiet = fixture(p, noise: 0)
        let input = try prepared(base, p.spectra[2].map { Array(repeating: $0 + 6, count: 100) }, p.contrast)
        for early in [false, true] {
            var c = AdaptiveController(policy: p)
            for second in 0..<240 {
                _ = c.evaluate(quiet, snapshot: base, now: Double(second), thermalPressure: false)
            }
            for tick in 0...8 {
                _ = c.evaluate(room, snapshot: base, now: 240 + Double(tick)/2, thermalPressure: false)
            }
            c.didPrepareBaseline()
            let end = early ? 4 : 30
            var reading = base
            for tick in 1...end {
                let action = c.evaluate(early && tick == end ? quiet : room,
                    snapshot: reading, now: 244 + Double(tick)/2, thermalPressure: false)
                if tick == end {
                    guard case .automatic = action else { return XCTFail("Expected handback") }
                } else {
                    guard case .boost = action else { return XCTFail("Expected an active boost") }
                    try c.didAcknowledgeCommand(actualRPM: reading.fans.actualRPMs, output: room)
                    reading = snapshot(c.commandRPM)
                }
            }
            let restored = 244 + Double(end)/2 + 0.2
            c.didRestoreAutomatic(at: restored)
            let coast = FanReading(leftActualRPM: 3570, rightActualRPM: 3899,
                                   leftTargetRPM: 3467, rightTargetRPM: 3745)
            let latest = SensorSnapshot(temperatures: base.temperatures, fans: coast)
            let earliest = early ? 18 : 10
            for tick in 1...earliest {
                let output = try await model.predict(policy: p, input: input, context: c.context)
                let action = c.evaluate(output, snapshot: tick == 1 ? latest : base,
                                        now: restored + Double(tick)/2, thermalPressure: false)
                XCTAssertEqual(c.context.reference, Float(3467) / 5779, accuracy: 0.0002)
                if tick < earliest - 8 {
                    XCTAssertNil(c.effectiveLimit)
                    XCTAssertTrue(c.baselineRPM.isEmpty)
                }
                if tick < earliest {
                    guard case .automatic = action else { return XCTFail("Cooldown or confirmation shortened") }
                } else {
                    guard case .boost = action else { return XCTFail("Stale reference blocked a fresh window") }
                    XCTAssertLessThanOrEqual(try XCTUnwrap(c.guardedChangeDB), p.changeBudgetDB)
                }
            }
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
        let budget = p.roomBudget(for: warm)
        let cap = p.speedLimits(budget: budget, guardedBudget: budget, context: c.context).command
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

    func testReadbackCatchesTransientOvershootWithoutChargingCoastDown() throws {
        let p = try policy(), output = fixture(p, noise: 4)
        let base = snapshot([3467, 3745])
        var c = AdaptiveController(policy: p)
        for tick in 0...9 {
            _ = c.evaluate(output, snapshot: base, now: Double(tick)/2, thermalPressure: false)
            if tick == 8 { c.didPrepareBaseline() }
        }
        let target = c.commandRPM
        var bad = c
        for invalid in [[], [1550], [0, -1], [Int.max, 1700], p.maxRPM, [target[0] + 80, target[1]]] {
            XCTAssertThrowsError(try bad.didAcknowledgeCommand(actualRPM: invalid, output: output))
        }
        // The peak exists only in the helper's reply. At the next tick both
        // rotor readings are already back on target.
        try c.didAcknowledgeCommand(actualRPM: [target[0] + 72, target[1]], output: output)
        guard case .boost = c.evaluate(output, snapshot: snapshot(target), now: 5, thermalPressure: false)
        else { return XCTFail("A small transient should trim only the affected rotor") }
        XCTAssertEqual(c.rpmReserve, [82, 75])
        XCTAssertEqual(c.commandRPM, [target[0] - 7, target[1]])
        let trimmed = c.commandRPM
        try c.didAcknowledgeCommand(actualRPM: target, output: output)
        _ = c.evaluate(output, snapshot: snapshot(trimmed), now: 5.5, thermalPressure: false)
        XCTAssertEqual(c.rpmReserve, [81, 75])
        XCTAssertEqual(c.commandRPM, [trimmed[0] + 1, trimmed[1]])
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
            try c.didAcknowledgeCommand(actualRPM: before, output: output)
            return target
        }
        for tick in 0...8 {
            _ = c.evaluate(output, snapshot: snapshot(base), now: Double(tick)/2, thermalPressure: false)
        }
        c.didPrepareBaseline()
        _ = try step(9)
        XCTAssertNil(c.measuredSpeedChangeDB)
        let full = try step(10)
        let corrected = try step(11, error: [72, -20])
        XCTAssertLessThanOrEqual(try XCTUnwrap(c.measuredSpeedChangeDB), 0.6)
        XCTAssertEqual(c.rpmReserve, [82, 75])
        XCTAssertEqual(corrected, [full[0] - 7, full[1]])
        let entry = InferenceLogEntry(mode: .adaptive, event: .acknowledged, reason: "test", controller: c,
                                      snapshot: snapshot(full), output: output, applied: prep.rpmToNormalized(corrected))
        XCTAssertEqual(entry.rpmReserve, [82, 75])
        XCTAssertEqual(entry.measuredSpeedChangeDB, c.measuredSpeedChangeDB)
        XCTAssertEqual(entry.increaseRPM, zip(corrected, base).map(-))
        XCTAssertEqual(entry.measuredIncreaseRPM, zip(full, base).map(-))
        XCTAssertNotEqual(entry.increaseRPM, entry.measuredIncreaseRPM)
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
        let right = try step(13, error: [0, 72])
        XCTAssertEqual(right[1], full[1] - 7)
        XCTAssertEqual(c.rpmReserve, [80, 82])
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
        let room = fixture(p, noise: 9), budget = p.roomBudget(for: room)
        // Exercise both sides of the steep 50% gain-curve transition.
        for base in [[2593, 2800], [2781, 3004], [2890, 3121], [3276, 3538], [3467, 3745]] {
            var c = AdaptiveController(policy: p)
            var sample = snapshot(base), target = base
            for tick in 0...16 {
                let action = c.evaluate(room, snapshot: sample, now: Double(tick)/2,
                                        thermalPressure: false)
                if tick < 8 { continue }
                guard case .boost(let values) = action else { return XCTFail("Unexpected handback at \(base)") }
                if tick == 8 { c.didPrepareBaseline(); continue }
                target = prep.normalizedToRPM(values)
                let worst = prep.rpmToNormalized(target.map { $0 + 75 }).max()!
                let guarded = p.soundChangeDB(from: c.context.reference, to: worst, budget: 0.8 * budget)
                XCTAssertEqual(guarded, try XCTUnwrap(c.guardedChangeDB), accuracy: 0.00001)
                XCTAssertLessThanOrEqual(guarded, 0.6)
                try c.didAcknowledgeCommand(actualRPM: sample.fans.actualRPMs, output: room)
                sample = snapshot(target)
            }
            let reference = c.context.reference
            XCTAssertGreaterThan(p.soundChangeDB(from: reference, to: prep.rpmToNormalized(target).max()!,
                                                  budget: 0), 0.6, "Exercise a speed the quiet-room cap excluded")
            let fans = FanReading(leftActualRPM: target[0] + 72, rightActualRPM: target[1] + 52,
                                  leftTargetRPM: target[0], rightTargetRPM: target[1])
            let coast = SensorSnapshot(temperatures: sample.temperatures, fans: fans)
            guard case .automatic = c.evaluate(fixture(p, noise: 0), snapshot: coast, now: 8.5, thermalPressure: false)
            else { return XCTFail("Stop as soon as masking disappears") }
            // An abrupt loss can expose a coasting rotor. Preserve that
            // measurement for diagnostics and issue no further fan target.
            let exposed = p.soundChangeDB(from: reference, to: prep.rpmToNormalized(fans.actualRPMs).max()!,
                                          budget: 0)
            XCTAssertGreaterThan(exposed, 0.6)
            XCTAssertEqual(try XCTUnwrap(c.measuredSpeedChangeDB), exposed, accuracy: 0.00001)
            XCTAssertNil(c.guardedChangeDB)
            XCTAssertNil(c.estimatedChangeDB)
            XCTAssertNil(c.guardedMaskingDB)
        }
    }

    func testSmallMaskedIncreaseSurvivesAutomaticRPMJitter() throws {
        let p = try policy(), room = fixture(p, noise: 3.25)
        var c = AdaptiveController(policy: p)
        // With 0.25 dB available the left fan has about 19 RPM of headroom
        // at first, then about 43 RPM at the recorded baseline.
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
        try c.didAcknowledgeCommand(actualRPM: base.fans.actualRPMs, output: room)
        guard case .automatic = c.evaluate(fixture(p, noise: 0), snapshot: snapshot(rpm), now: 5.5, thermalPressure: false)
        else { return XCTFail("A small increase still requires continuous masking") }
    }

    func testRisingAutomaticSpeedUsesConfirmedRoomAtTheNewBaseline() throws {
        let p = try policy(), room = fixture(p, noise: 8)
        var c = AdaptiveController(policy: p)
        // Increase both actual and requested automatic speeds by about 80 RPM.
        // An absolute cap from the first tick would now be below system demand.
        for tick in 0...8 {
            let rpm = [3260 + 10 * tick, 3521 + 11 * tick]
            let action = c.evaluate(room, snapshot: snapshot(rpm), now: Double(tick)/2, thermalPressure: false)
            if tick < 8 {
                guard case .automatic = action else { return XCTFail("Shortened confirmation") }
            } else {
                guard case .boost = action else { return XCTFail("Stale RPM blocked a confirmed mask") }
                XCTAssertEqual(c.baselineRPM, rpm)
                XCTAssertTrue(zip(c.commandRPM, rpm).allSatisfy { $0 >= $1 + 25 })
                XCTAssertLessThanOrEqual(try XCTUnwrap(c.guardedChangeDB), p.changeBudgetDB)
            }
        }
        let frozen = c.context.reference
        c.didPrepareBaseline()
        let demand = snapshot([3340, 3609])
        guard case .boost = c.evaluate(room, snapshot: demand, now: 4.5, thermalPressure: false)
        else { return XCTFail("Expected a first command after preparation") }
        try c.didAcknowledgeCommand(actualRPM: demand.fans.actualRPMs, output: room)
        let boosted = snapshot(c.commandRPM)
        _ = c.evaluate(room, snapshot: boosted, now: 5, thermalPressure: false)
        XCTAssertEqual(c.context.reference, frozen)
        XCTAssertLessThanOrEqual(try XCTUnwrap(c.guardedChangeDB), p.changeBudgetDB)
    }

    func testConfirmedRoomCanPrecedeCoreMLHeatRequest() async throws {
        let p = try policy(), model = ModelManager()
        try await model.loadModel(from: resources.appendingPathComponent("FanPolicy.mlpackage"))
        func sample(_ degrees: Double) -> SensorSnapshot {
            let t = TemperatureReading(cpuTemp: degrees, gpuTemp: degrees,
                coreTemps: Array(repeating: degrees, count: 8), efficiencyTemps: [degrees, degrees])
            return SensorSnapshot(temperatures: t, fans: snapshot().fans)
        }
        let cool = sample(46), warm = sample(52)
        let sound = p.spectra[0].map { Array(repeating: $0 + 6, count: 100) }
        let coldInput = try prepared(cool, sound, p.contrast)
        let hotInput = try prepared(warm, sound, p.contrast)
        var c = AdaptiveController(policy: p)
        let cold = try await model.predict(policy: p, input: coldInput, context: c.context)
        XCTAssertEqual(cold.leftTarget, 0)
        XCTAssertGreaterThan(p.roomBudget(for: cold), 0)
        for tick in 0...12 {
            guard case .automatic = c.evaluate(cold, snapshot: cool, now: Double(tick)/2, thermalPressure: false)
            else { return XCTFail("A cool computer must remain automatic") }
        }
        var lost = c
        let hot = try await model.predict(policy: p, input: hotInput, context: c.context)
        guard case .boost = c.evaluate(hot, snapshot: warm, now: 6.5, thermalPressure: false)
        else { return XCTFail("A second confirmation window delayed cooling") }
        c.didPrepareBaseline()
        guard case .automatic = c.evaluate(cold, snapshot: cool, now: 7, thermalPressure: false)
        else { return XCTFail("A withdrawn proposal must release preparation") }
        for tick in 13...21 {
            let output = tick == 13 ? fixture(p, noise: 0) : hot
            guard case .automatic = lost.evaluate(output, snapshot: warm, now: Double(tick)/2, thermalPressure: false)
            else { return XCTFail("A gap must invalidate all earlier masking") }
        }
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

    func testGPUReadRequiresOneCompleteBankAndPreservesPeakAcrossSplitUpdate() throws {
        let idle = 9.199999809
        func sample(_ values: [Double]) throws -> Double {
            var index = 0
            let result = try MacHardware.readGPU { key in
                XCTAssertEqual(key, MacHardware.gpuKeys[index % 4])
                guard index < values.count else { throw MacFanError.smcUnavailable }
                defer { index += 1 }
                return values[index]
            }
            XCTAssertEqual(index, values.count)
            return result
        }
        XCTAssertEqual(try sample([71, 73, 70, 69]), 73)
        XCTAssertEqual(try sample([idle, idle, idle, idle]), idle)
        XCTAssertEqual(try sample([idle, 72, 70, 69, 77, 73, 71, 69]), 77)
        XCTAssertEqual(try sample([90, 72, idle, idle, 74, 72, 71, 69]), 90)
        XCTAssertEqual(try sample([idle, 73, 70, 69, 75, idle, 71, 69]), idle)
        XCTAssertThrowsError(try sample([idle, 73, 70, 69, 74]))
        XCTAssertThrowsError(try sample([71, 70]))
    }

    @MainActor
    func testGPURefreshNeverGrantsControlDuringThermalHold() throws {
        let normal = snapshot().temperatures
        let controller = AdaptiveController(policy: try policy())
        XCTAssertTrue(GPUSensorRefresh.canSample(pressure: .nominal))
        XCTAssertTrue(GPUSensorRefresh.canSample(pressure: .fair))
        XCTAssertFalse(GPUSensorRefresh.canSample(pressure: .serious))
        XCTAssertFalse(GPUSensorRefresh.canSample(pressure: .critical))
        XCTAssertNotNil(controller.safetyHold(snapshot(peak: 85), thermalPressure: false))
        XCTAssertNotNil(controller.safetyHold(snapshot(), thermalPressure: true))
        for gpu in [9.199999809, Double.nan, 0, 85, 91] {
            let sensors = TemperatureReading(cpuTemp: 75, gpuTemp: gpu,
                coreTemps: normal.coreTemps, efficiencyTemps: normal.efficiencyTemps)
            XCTAssertNotNil(controller.safetyHold(SensorSnapshot(temperatures: sensors, fans: snapshot().fans),
                                                  thermalPressure: false))
        }
        let sensors = SensorManager(audioSessionManager: AudioSessionManager(featureExtractor: AudioFeatureExtractor()),
                                    tensorPreparator: TensorPreparator())
        let state = AppState()
        state.sensorManager = sensors
        XCTAssertTrue(sensors.gpuMonitoringEnabled)
        state.currentMode = .system
        XCTAssertFalse(sensors.gpuMonitoringEnabled)
        state.currentMode = .adaptive
        XCTAssertTrue(sensors.gpuMonitoringEnabled)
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

    func testCoreMLPlanReportsPreferencesSeparatelyFromPredictions() async throws {
        guard #available(macOS 14.4, *) else { throw XCTSkip("Compute plans require macOS 14.4") }
        let model = ModelManager()
        let compiled = try await model.loadModel(from: resources.appendingPathComponent("FanPolicy.mlpackage"))
        let devices = try await ModelManager.plannedDevices(for: compiled)
        XCTAssertFalse(devices.isEmpty)
        let cpu = try await ModelManager.plannedDevices(for: compiled, computeUnits: .cpuOnly)
        XCTAssertTrue(cpu.contains("CPU"))
        XCTAssertFalse(cpu.contains("Neural Engine"))
        XCTAssertEqual(model.getPerformanceStats().inferenceCount, 0)
        print("MacFan offline Core ML plan · \(devices)")
    }

    func testPaddedCoreMLOutputsReadBothFansAndRejectNonfiniteValues() throws {
        guard #available(macOS 15, *) else { throw XCTSkip("Explicit stride constructor requires macOS 15") }
        let pair = MLMultiArray(shape: [1, 2], dataType: .float16, strides: [4, 2])
        pair[[0, 0]] = 0.125
        pair[[0, 1]] = 0.5
        let ambient = MLMultiArray(shape: [1, 40], dataType: .float16, strides: [80, 2])
        let fans = MLMultiArray(shape: [1, 2, 40], dataType: .float16, strides: [192, 96, 2])
        for index in 0..<40 {
            let i = NSNumber(value: index)
            ambient[[0, i]] = i
            fans[[0, 0, i]] = i
            fans[[0, 1, i]] = NSNumber(value: -index)
        }
        func read() throws -> ModelOutput {
            try ModelArrayConversion.fromMLMultiArrays(fanTargets: pair, ambientEstimate: ambient,
                fanContribution: fans, uncertainty: pair, thermalForecast: pair, historySamples: 60)
        }
        let result = try read()
        XCTAssertEqual(result.fanTargets, [0.125, 0.5])
        XCTAssertEqual(result.ambientEstimate, (0..<40).map(Float.init))
        XCTAssertEqual(result.fanContribution[0], result.ambientEstimate)
        XCTAssertEqual(result.fanContribution[1], result.ambientEstimate.map(-))
        fans[[0, 1, 39]] = NSNumber(value: Float.nan)
        XCTAssertThrowsError(try read())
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

    func testLatestQuarterSecondCanOnlyReduceCoreMLMasking() async throws {
        let p = try policy(), model = ModelManager(), base = snapshot([2890, 3121])
        try await model.loadModel(from: resources.appendingPathComponent("FanPolicy.mlpackage"))
        func predict(_ start: Float, _ end: Float) async throws -> ModelOutput {
            let frames = p.spectra[1].map { band in
                Array(repeating: band + start, count: 75) + Array(repeating: band + end, count: 25)
            }
            return try await model.predict(policy: p, input: prepared(base, frames, p.contrast))
        }
        let steady = try await predict(5, 5)
        let ended = try await predict(5, 0)
        let spike = try await predict(0, 5)
        XCTAssertGreaterThan(p.roomBudget(for: steady), 0)
        XCTAssertGreaterThan(ended.leftTarget, 0, "Full-second features still contain the earlier sound")
        XCTAssertEqual(try XCTUnwrap(ended.recentMaskingDB), 0)
        XCTAssertEqual(p.roomBudget(for: ended), 0, "Own fan sound alone must not sustain a boost")
        var fullOnly = spike
        fullOnly.recentMaskingDB = nil
        XCTAssertLessThanOrEqual(p.roomBudget(for: spike), p.roomBudget(for: fullOnly))
        var c = AdaptiveController(policy: p)
        for tick in 0...8 {
            _ = c.evaluate(steady, snapshot: base, now: Double(tick)/2, thermalPressure: false)
        }
        c.didPrepareBaseline()
        guard case .automatic = c.evaluate(ended, snapshot: base, now: 4.5, thermalPressure: false)
        else { return XCTFail("The short window must also veto a prepared command") }
        XCTAssertNil(c.estimatedChangeDB)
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
    var commandResponse: HelperResponse?
    var commandDelay = 0.0
    var restoreConfirmed = true
    var manual = false
    var pressure = false
    var reading = snapshot()
    var helperReading = snapshot()
    var statusDelay = 0.0
    var begins = 0, restores = 0, commands = 0, rejected = 0, recorded = 0, checks = 0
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
        XCTAssertEqual(recorded, commands - rejected)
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
        time += commandDelay
        return commandResponse ?? HelperResponse(success: true, leftActualRPM: reading.fans.leftActualRPM,
                                                  rightActualRPM: reading.fans.rightActualRPM)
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
    func testPowerRequiresExplicitAC() {
        XCTAssertTrue(PowerSource.permitsControl(kIOPMACPowerKey))
        for source in [kIOPMBatteryPowerKey, kIOPMUPSPowerKey, "unknown", "", nil] {
            XCTAssertFalse(PowerSource.permitsControl(source))
        }
    }

    @MainActor
    func testBatteryLaunchSkipsSetupServicesAndAllControlActions() async {
        let state = AppState(hardwareModel: MacHardware.supportedModel)
        state.showSetupGuide = false
        state.powerChanged(onAC: false)
        state.startIfReady()
        state.reconnectHelper()
        state.installHelper()
        state.startCalibration(probeOnly: true)
        for mode in OperationMode.allCases { state.setMode(mode) }
        await Task.yield()
        XCTAssertTrue(state.isPowerIdle)
        XCTAssertNil(state.powerTask)
        XCTAssertFalse(state.isInitializing)
        XCTAssertFalse(state.helperBusy)
        XCTAssertNil(state.sensorManager)
        XCTAssertNil(state.modelManager)
        XCTAssertNil(state.helperClient)
        XCTAssertNil(state.calibrationTask)
        XCTAssertNil(state.modeTask)
        XCTAssertEqual(state.currentMode, .system)
        XCTAssertNotNil(state.adaptiveBlocker)
        XCTAssertFalse(state.canCalibrate)
        state.showSetupGuide = true
        state.powerChanged(onAC: true)
        XCTAssertFalse(state.isPowerIdle)
        XCTAssertEqual(state.currentMode, .observe)
        XCTAssertNil(state.sensorManager, "First launch still waits for the guide")
    }

    @MainActor
    func testUnplugDuringBoostStopsLoopAndRequiresHandback() async throws {
        let p = try policy(), model = ModelManager()
        try await model.loadModel(from: resources.appendingPathComponent("FanPolicy.mlpackage"))
        for confirmed in [true, false] {
            let sim = try Simulation(p)
            let loop = InferenceLoopManager(modelManager: model, sensorManager: sim, policy: p,
                helperClient: sim, now: { sim.time }, thermalPressure: { false })
            let state = AppState(hardwareModel: MacHardware.supportedModel)
            state.showSetupGuide = true // Don't launch real services in a unit test.
            state.currentMode = .adaptive
            state.inferenceLoop = loop
            state.currentSnapshot = snapshot()
            state.currentOutput = fixture(p)
            state.microphoneReady = true
            state.isBufferReady = true
            loop.start(mode: .adaptive)
            await sim.advance(loop, ticks: 10)
            XCTAssertEqual(sim.commands, 1)
            sim.restoreConfirmed = confirmed
            state.powerChanged(onAC: false)
            state.powerChanged(onAC: false)
            XCTAssertNil(loop.runInferenceStep())
            await state.powerTask?.value
            XCTAssertEqual(sim.restores, 1)
            XCTAssertEqual(state.powerIdleError == nil, confirmed)
            XCTAssertEqual(state.currentMode, .system)
            XCTAssertNil(state.inferenceLoop)
            XCTAssertNil(state.currentSnapshot)
            XCTAssertNil(state.currentOutput)
            XCTAssertFalse(state.microphoneReady)
            XCTAssertFalse(state.isBufferReady)
            await sim.advance(loop, ticks: 60)
            XCTAssertEqual(sim.commands, 1)
            state.powerChanged(onAC: true)
            XCTAssertEqual(state.currentMode, confirmed ? .observe : .system)
            XCTAssertNotNil(state.adaptiveBlocker)
            XCTAssertNil(state.currentOutput)
        }
    }

    @MainActor
    func testPowerBounceClosesAudioOnceAndDropsLateSamples() async throws {
        @MainActor
        final class Audio: MonitoringAudio {
            var stops = 0
            var publish: (@MainActor ([[Float]]) -> Void)?
            func start(onFeatures: @escaping @MainActor ([[Float]]) -> Void) async throws { publish = onFeatures }
            func stop() async throws { stops += 1 }
            func checkHealth() throws {}
            func validateForInference() throws -> [[Float]] { [] }
        }
        for mode in [OperationMode.system, .calibrate, .observe] {
            let state = AppState(hardwareModel: MacHardware.supportedModel)
            state.showSetupGuide = true
            let audio = Audio()
            let sensors = SensorManager(audioSessionManager: audio, tensorPreparator: TensorPreparator())
            state.sensorManager = sensors
            state.currentMode = mode
            state.setupCallbacks()
            try await sensors.startMicrophone()
            state.powerChanged(onAC: false)
            XCTAssertTrue(sensors.suspended)
            XCTAssertFalse(sensors.gpuMonitoringEnabled)
            state.powerChanged(onAC: true)
            XCTAssertTrue(state.isPowerIdle, "Replug must wait for teardown")
            state.powerChanged(onAC: false)
            await state.powerTask?.value
            audio.publish?([])
            XCTAssertFalse(state.microphoneReady)
            XCTAssertTrue(state.isPowerIdle)
            XCTAssertEqual(audio.stops, 1)
            XCTAssertNil(state.sensorManager)
            do {
                try await sensors.resumeMicrophone()
                XCTFail("A cancelled calibration reopened audio")
            } catch is CancellationError {}
            state.powerChanged(onAC: true)
            XCTAssertEqual(state.currentMode, mode == .system ? .system : .observe)
            XCTAssertNil(state.calibrationTask)
        }
    }

    @MainActor
    func testUnplugBeforeStartupTaskRunsAndQuitDuringReplug() async {
        let state = AppState(hardwareModel: MacHardware.supportedModel)
        state.showSetupGuide = false
        state.powerChanged(onAC: true)
        XCTAssertTrue(state.isInitializing)
        state.powerChanged(onAC: false)
        state.powerChanged(onAC: true)
        await state.shutdown()
        XCTAssertNil(state.powerTask)
        XCTAssertNil(state.sensorManager)
        XCTAssertNil(state.modelManager)
        XCTAssertNil(state.inferenceLoop)
        XCTAssertFalse(state.isInitializing)
    }

    @MainActor
    func testReplugDuringTeardownPreservesSystemAndCancelsPendingWork() async {
        let state = AppState(hardwareModel: MacHardware.supportedModel)
        state.showSetupGuide = true
        state.isInitializing = false
        state.sensorManager = SensorManager(audioSessionManager: AudioSessionManager(featureExtractor: AudioFeatureExtractor()),
                                            tensorPreparator: TensorPreparator())
        state.setMode(.system)
        XCTAssertTrue(state.isChangingMode)
        state.powerChanged(onAC: false)
        state.powerChanged(onAC: true)
        await state.powerTask?.value
        XCTAssertFalse(state.isPowerIdle)
        XCTAssertFalse(state.isChangingMode)
        XCTAssertEqual(state.currentMode, .system)
        XCTAssertNil(state.sensorManager)
        XCTAssertFalse(state.microphoneReady)
    }

    @MainActor
    func testUnplugCancelsPendingHelperCheckAndCalibration() async {
        let state = AppState(hardwareModel: MacHardware.supportedModel)
        state.showSetupGuide = true
        state.isInitializing = false
        state.sensorManager = SensorManager(audioSessionManager: AudioSessionManager(featureExtractor: AudioFeatureExtractor()),
                                            tensorPreparator: TensorPreparator())
        state.reconnectHelper()
        XCTAssertTrue(state.helperBusy)
        state.currentMode = .calibrate
        let sweep = Task<Void, Never> { XCTAssertTrue(Task.isCancelled) }
        state.calibrationTask = sweep
        state.powerChanged(onAC: false)
        await state.powerTask?.value
        XCTAssertTrue(sweep.isCancelled)
        XCTAssertFalse(state.helperBusy)
        state.powerChanged(onAC: true)
        XCTAssertEqual(state.currentMode, .observe)
        XCTAssertNil(state.helperClient)
        XCTAssertFalse(state.microphoneReady)
    }

    @MainActor
    func testWarmStartRenewsOnlyAfterFiveSecondsOfAutomaticControl() async throws {
        let p = try policy(), model = ModelManager(), sim = try Simulation(p)
        try await model.loadModel(from: resources.appendingPathComponent("FanPolicy.mlpackage"))
        let loop = InferenceLoopManager(modelManager: model, sensorManager: sim, policy: p, helperClient: sim,
                                        now: { sim.time }, thermalPressure: { false })
        loop.onError = { XCTFail($0.localizedDescription) }
        loop.start(mode: .adaptive)
        await sim.advance(loop, ticks: 8)
        XCTAssertEqual(sim.begins, 0, "Warm history cannot supply fresh sound")
        await sim.advance(loop, ticks: 31)
        XCTAssertEqual([sim.begins, sim.commands, sim.restores], [1, 29, 1])
        await sim.advance(loop, ticks: 9)
        XCTAssertEqual(sim.begins, 1)
        await sim.advance(loop, ticks: 1)
        XCTAssertEqual([sim.begins, sim.commands], [2, 29], "Preparation must recheck the baseline first")
        await sim.advance(loop, ticks: 1)
        XCTAssertEqual(sim.commands, 30)
        try await loop.stopAndWait()
        XCTAssertEqual(sim.restores, 2)
    }

    @MainActor
    func testUnusableOrExcessiveReadbackReleasesOnSameTickAndRecovers() async throws {
        let p = try policy(), model = ModelManager()
        try await model.loadModel(from: resources.appendingPathComponent("FanPolicy.mlpackage"))
        let faults: [(HelperResponse?, Double, String)] = [
            (.init(success: true, leftActualRPM: 1600), 0, "Missing"),
            (.init(success: true, leftActualRPM: -1, rightActualRPM: 1600), 0, "Invalid"),
            (.init(success: true, leftActualRPM: 5779, rightActualRPM: 6241), 0, "sound limit"),
            (nil, 1, "too old")
        ]
        for (reply, delay, reason) in faults {
            let sim = try Simulation(p)
            let loop = InferenceLoopManager(modelManager: model, sensorManager: sim, policy: p, helperClient: sim,
                                            now: { sim.time }, thermalPressure: { false })
            var events = [InferenceLogEntry]()
            loop.onDecision = { events.append($0) }
            loop.onError = { XCTFail($0.localizedDescription) }
            sim.commandResponse = reply
            sim.commandDelay = delay
            loop.start(mode: .adaptive)
            await sim.advance(loop, ticks: 10)
            XCTAssertEqual(events.suffix(3).map(\.event), [.preparing, .restored, .paused])
            XCTAssertTrue(try XCTUnwrap(events.last).reason.contains(reason))
            XCTAssertEqual([sim.restores, sim.commands, sim.recorded], [1, 1, 0])
            sim.commandResponse = nil
            sim.commandDelay = 0
            await sim.advance(loop, ticks: 19)
            XCTAssertEqual(events.last?.event, .preparing)
            XCTAssertEqual(sim.checks, 1)
            XCTAssertEqual(sim.commands, 1)
            sim.rejected = 1
            await sim.advance(loop, ticks: 1)
            XCTAssertEqual(events.last?.event, .acknowledged)
            XCTAssertEqual([sim.commands, sim.recorded], [2, 1])
            try await loop.stopAndWait()
        }
    }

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
        let proposed = expectation(description: "Observe reaches a boost recommendation")
        let stopped = expectation(description: "Adaptive hands back on stale sensor")
        loop.onDecision = { entry in
            entries.append(entry)
            if entry.event == .wouldBoost { proposed.fulfill() }
            if entry.event == .acknowledged { sim.sensorError = .sensorInterrupted("Stale sensor") }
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
        let preview = try XCTUnwrap(entries.first { $0.event == .wouldBoost })
        XCTAssertEqual(preview.fanHeading, "Fan speeds · Preview only")
        let proposedRPM = try XCTUnwrap(preview.previewRPM)
        XCTAssertNil(preview.measuredIncreaseRPM)
        XCTAssertEqual(preview.increaseRPM, [proposedRPM[0] - 1445, proposedRPM[1] - 1560])
        XCTAssertEqual(preview.reason, "Preview · +\(proposedRPM[0] - 1445) / +\(proposedRPM[1] - 1560) RPM vs baseline")
        let saved = try JSONEncoder().encode(preview)
        var fields = try XCTUnwrap(JSONSerialization.jsonObject(with: saved) as? [String: Any])
        XCTAssertNil(fields["acknowledgedRPM"])
        fields.removeValue(forKey: "previewRPM")
        let old = try JSONDecoder().decode(InferenceLogEntry.self, from: JSONSerialization.data(withJSONObject: fields))
        XCTAssertNil(old.increaseRPM, "Do not derive a guarded target from the unguarded model proposal.")
        XCTAssertLessThanOrEqual(proposedRPM[0], 1445 + 116)
        XCTAssertTrue(entries.filter { $0.event == .automatic }.allSatisfy { $0.increaseRPM == nil })
        loop.start(mode: .adaptive)
        await fulfillment(of: [stopped], timeout: 10)
        try await loop.stopAndWait()
        XCTAssertEqual([sim.begins, sim.commands, sim.recorded, sim.restores], [1, 1, 1, 1])
        let applied = entries.compactMap(\.acknowledgedRPM)
        XCTAssertEqual(applied.count, 1)
        let firstRPM = try XCTUnwrap(applied.first?.first)
        let request = try XCTUnwrap(entries.first { $0.event == .acknowledged })
        XCTAssertEqual(request.increaseRPM?.first, firstRPM - 1445)
        XCTAssertNil(request.measuredIncreaseRPM, "The first reading precedes the first acknowledged command.")
        XCTAssertEqual(request.fanHeading, "Fan speeds · Boost requested")
        let increase = try XCTUnwrap(request.increaseRPM)
        XCTAssertEqual(request.reason, "Boost requested · +\(increase[0]) / +\(increase[1]) RPM vs baseline")
        XCTAssertEqual(request.actualRPM, [1445, 1560])
        XCTAssertTrue(entries.filter { $0.mode == .adaptive }.allSatisfy { $0.previewRPM == nil })
        XCTAssertTrue(entries.filter { $0.mode == .adaptive && $0.event != .acknowledged }.allSatisfy { $0.increaseRPM == nil })
        XCTAssertGreaterThan(firstRPM, 1445)
        XCTAssertLessThanOrEqual(firstRPM, 1445 + Int((0.02 * Double(p.maxRPM[0])).rounded()))
        XCTAssertEqual(entries.suffix(4).map(\.event), [.preparing, .acknowledged, .restored, .paused])
    }
}

extension PolicyTests {
    @MainActor
    func testUnsupportedMacDoesNotStartSetupOrServices() async {
        for model in ["MacBookPro18,3", "unknown"] {
            let state = AppState(hardwareModel: model)
            state.startIfReady()
            state.openSetupGuide()
            state.reconnectHelper()
            state.installHelper()
            state.setMode(.calibrate)
            await Task.yield()
            XCTAssertFalse(state.showSetupGuide)
            XCTAssertFalse(state.isInitializing)
            XCTAssertFalse(state.helperBusy)
            XCTAssertEqual(state.currentMode, .observe)
            XCTAssertNil(state.sensorManager)
            XCTAssertNil(state.helperClient)
            XCTAssertNil(state.calibrationManager)
            XCTAssertNotNil(state.adaptiveBlocker)
        }
    }

    @MainActor
    func testAdaptiveRequiresUsableSetupAndFreshPreview() throws {
        let state = AppState(hardwareModel: MacHardware.supportedModel)
        state.isInitializing = false
        state.sharedModelReady = true
        state.microphoneReady = true
        state.isBufferReady = true
        state.personalPolicy = try policy()
        XCTAssertNotNil(state.adaptiveBlocker)
        XCTAssertFalse(state.canCalibrate)
        state.helperConnected = true
        XCTAssertTrue(state.canCalibrate)
        state.sensorStatus = "Temperature unavailable"
        XCTAssertFalse(state.canCalibrate)
        state.sensorStatus = nil
        state.microphoneReady = false
        XCTAssertFalse(state.canCalibrate)
        state.microphoneReady = true
        XCTAssertNotNil(state.adaptiveBlocker)
        state.currentOutput = fixture(try policy())
        XCTAssertNil(state.adaptiveBlocker)
        state.helperReportsManualControl = true
        XCTAssertFalse(state.helperReady)
        XCTAssertFalse(state.canCalibrate)
        state.setMode(.adaptive)
        XCTAssertEqual(state.currentMode, .observe)
        XCTAssertTrue(state.showError)
        state.helperReportsManualControl = false
        state.microphoneError = "No permission"
        XCTAssertFalse(state.canCalibrate)
        XCTAssertEqual(state.adaptiveBlocker, state.microphoneError)
        state.microphoneError = nil
        state.waitingForSensors = true
        XCTAssertNotNil(state.adaptiveBlocker)
        state.waitingForSensors = false
        state.helperBusy = true
        XCTAssertNotNil(state.adaptiveBlocker)
        XCTAssertFalse(state.canCalibrate)
        state.helperBusy = false
        XCTAssertNil(state.adaptiveBlocker)
    }

    @MainActor
    func testSystemStopsMicrophoneAndObserveRequiresFreshAudioAfterRetry() async throws {
        @MainActor
        final class Audio: MonitoringAudio {
            var starts = 0, stops = 0
            var denied = false
            var publish: (@MainActor ([[Float]]) -> Void)?
            func start(onFeatures: @escaping @MainActor ([[Float]]) -> Void) async throws {
                starts += 1
                if denied { throw MacFanError.microphonePermissionDenied }
                publish = onFeatures
            }
            func stop() async throws { stops += 1; publish = nil }
            func checkHealth() throws {}
            func validateForInference() throws -> [[Float]] { throw MacFanError.sensorInterrupted("No window") }
        }
        let audio = Audio()
        let sensors = SensorManager(audioSessionManager: audio, tensorPreparator: TensorPreparator())
        let state = AppState(hardwareModel: MacHardware.supportedModel)
        state.sensorManager = sensors
        state.personalPolicy = try policy()
        state.sharedModelReady = true
        state.setupCallbacks()
        state.setMode(.system)
        XCTAssertNil(state.modeTask, "Permission setup is still in progress")
        state.isInitializing = false
        try await sensors.startMicrophone()
        let stale = try XCTUnwrap(audio.publish)
        stale([])
        state.currentOutput = fixture(try policy())
        state.lastInferenceTime = Date()
        state.setMode(.system)
        state.setMode(.observe)
        await state.modeTask?.value
        XCTAssertEqual(state.currentMode, .system)
        XCTAssertEqual([audio.starts, audio.stops], [1, 1])
        XCTAssertNil(audio.publish)
        stale([])
        XCTAssertFalse(state.microphoneReady)
        XCTAssertNil(state.currentOutput)
        XCTAssertNil(state.lastInferenceTime)
        XCTAssertFalse(state.systemControlRestored, "No helper has confirmed handback")
        sensors.receiveTelemetry(.success(snapshot()), at: 1)
        XCTAssertNotNil(state.currentSnapshot)
        audio.denied = true
        state.setMode(.observe)
        await state.modeTask?.value
        XCTAssertTrue(state.inferenceStopped)
        XCTAssertNotNil(state.microphoneError)
        XCTAssertFalse(state.microphoneReady)
        XCTAssertNotNil(state.adaptiveBlocker)
        state.dismissError()
        audio.denied = false
        state.setMode(.observe)
        await state.modeTask?.value
        XCTAssertEqual([audio.starts, audio.stops], [3, 2])
        XCTAssertEqual(state.currentMode, .observe)
        XCTAssertNil(state.microphoneError)
        XCTAssertFalse(state.microphoneReady)
        XCTAssertFalse(state.inferenceStopped)
        let fresh = try XCTUnwrap(audio.publish)
        fresh([])
        XCTAssertTrue(state.microphoneReady)
        XCTAssertNil(state.currentOutput)
        XCTAssertNotNil(state.adaptiveBlocker)

        // A terminal capture error also needs a retry before the first prediction.
        // A queued callback from that microphone cannot revive the failed session.
        sensors.onError?(MacFanError.audioEngineFailed(MacFanError.calibrationFailed("Device disconnected")))
        fresh([])
        XCTAssertFalse(state.microphoneReady)
        XCTAssertTrue(state.inferenceStopped)
        XCTAssertTrue(state.microphoneError?.contains("Device disconnected") == true)
        state.setMode(.observe)
        await state.modeTask?.value
        XCTAssertEqual([audio.starts, audio.stops], [4, 3])
        XCTAssertFalse(state.microphoneReady)
        XCTAssertNil(state.microphoneError)
        try XCTUnwrap(audio.publish)([])
        XCTAssertTrue(state.microphoneReady)
        XCTAssertFalse(state.inferenceStopped)
    }

    @MainActor
    func testFailedTelemetryHidesStaleReadingsButAudioLossKeepsTemperatures() throws {
        let state = AppState(hardwareModel: MacHardware.supportedModel)
        let sensors = SensorManager(audioSessionManager: AudioSessionManager(featureExtractor: AudioFeatureExtractor()),
                                    tensorPreparator: TensorPreparator())
        state.sensorManager = sensors
        state.setupCallbacks()
        sensors.receiveTelemetry(.success(snapshot()), at: 0)
        state.currentOutput = fixture(try policy())
        sensors.onError?(MacFanError.sensorInterrupted("Microphone interrupted"))
        XCTAssertNil(state.currentOutput)
        XCTAssertNotNil(state.sensorStatus)
        XCTAssertEqual(state.currentSnapshot?.temperatures.cpuTemp, 76)
        sensors.receiveTelemetry(.failure(MacFanError.smcReadFailed(key: "Tp01", code: 1)), at: 1)
        XCTAssertNil(state.currentSnapshot)
        XCTAssertFalse(state.isBufferReady)
        sensors.receiveTelemetry(.success(snapshot(peak: 70)), at: 2)
        XCTAssertEqual(state.currentSnapshot?.temperatures.cpuTemp, 70)
        XCTAssertNil(state.sensorStatus)
        XCTAssertFalse(state.isBufferReady)
    }

    func testCalibrationUsesActualAndRequestedAutomaticSpeedsForEveryStep() throws {
        let low: [Float] = [0.25, 0.25]
        let base = snapshot([1445, 1560])
        XCTAssertTrue(try CalibrationManager.canStartStep(low, snapshot: base))
        XCTAssertFalse(try CalibrationManager.canStartStep(low, snapshot: snapshot([1445, 1560], peak: 80)))
        XCTAssertFalse(try CalibrationManager.canStartStep([0.75, 0.75], snapshot: snapshot([4335, 4600])))
        XCTAssertFalse(try CalibrationManager.canStartStep([1, 0.25], snapshot: snapshot([4800, 1561])))
        XCTAssertTrue(try CalibrationManager.canStartStep([0.25, 1], snapshot: snapshot([1200, 6100])))
        let overshoot = FanReading(leftActualRPM: 5782, rightActualRPM: 6250, leftTargetRPM: 5779, rightTargetRPM: 6241)
        let full = SensorSnapshot(temperatures: snapshot(peak: 86).temperatures, fans: overshoot)
        XCTAssertTrue(try CalibrationManager.canStartStep([1, 1], snapshot: full))
        XCTAssertThrowsError(try CalibrationManager.canStartStep([1, 1], snapshot: snapshot(peak: 90)))
        XCTAssertThrowsError(try CalibrationManager.canStartStep([0, 0], snapshot: base))
        let changing = FanReading(leftActualRPM: 1250, rightActualRPM: 1600,
                                  leftTargetRPM: 1450, rightTargetRPM: 1200)
        XCTAssertEqual(try changing.automaticFloor(minimum: [1200, 1200], maximum: [5779, 6241]), [1450, 1600])
        let reading = SensorSnapshot(temperatures: base.temperatures, fans: changing)
        XCTAssertFalse(try CalibrationManager.canStartStep([0.25, 1], snapshot: reading))
        XCTAssertFalse(try CalibrationManager.canStartStep([1, 0.25], snapshot: reading))
        XCTAssertThrowsError(try CalibrationManager.canStartStep([1, 1], snapshot: snapshot([5800, 6200])))
    }

    func testHelperRejectsWrongMachineAndLimitsBeforeCalibration() throws {
        func status(model: String = MacHardware.supportedModel, max: [Int] = [5779, 6241],
                    manual: Bool = false) -> HelperStatus {
            HelperStatus(model: model, snapshot: snapshot(), minimumRPM: [1200, 1200],
                         maximumRPM: max, manualControlActive: manual, lastSafetyEvent: nil)
        }
        XCTAssertNoThrow(try status().validateHardware())
        XCTAssertThrowsError(try status(model: "unknown").validateHardware())
        XCTAssertThrowsError(try status(max: [6000, 6000]).validateHardware())
        XCTAssertNoThrow(try status(manual: true).validateHardware())
        XCTAssertThrowsError(try status(manual: true).validateAutomatic(for: policy()))
    }

    @MainActor
    func testManualControlPreventsCalibrationBeforeSavingAudio() async throws {
        let sim = try Simulation(policy())
        sim.manual = true
        let sensors = SensorManager(audioSessionManager: AudioSessionManager(featureExtractor: AudioFeatureExtractor()),
                                    tensorPreparator: TensorPreparator())
        let calibration = CalibrationManager(sensorManager: sensors, helper: sim)
        for _ in 0..<2 {
            do {
                _ = try await calibration.startCalibration(referenceID: "", probeOnly: false)
                XCTFail("A conflicting controller must block the sweep.")
            } catch {
                XCTAssertTrue(error.localizedDescription.contains("automatic"))
            }
            XCTAssertNil(calibration.sessionURL)
        }
        XCTAssertEqual(sim.checks, 2)
        XCTAssertEqual(sim.begins, 0)
        XCTAssertEqual(sim.commands, 0)
        XCTAssertEqual(sim.restores, 0)
        sim.manual = false
        sim.helperReading = snapshot(peak: 91)
        do {
            _ = try await calibration.startCalibration(referenceID: "", probeOnly: false)
            XCTFail("A hot Mac must not start a recording")
        } catch MacFanError.thermalGuardTriggered(let temperature) {
            XCTAssertEqual(temperature, 91)
        }
        XCTAssertNil(calibration.sessionURL)
        XCTAssertEqual(sim.begins, 0)
    }

    @MainActor
    func testHelperUpdateHintIsSpecificToThisAccountAndBuild() throws {
        let hash = Data(repeating: 0x0f, count: 20)
        func updateNeeded(_ hex: String, owner: Int = 501) throws -> Bool {
            let policy = try PropertyListSerialization.data(fromPropertyList: ["AppCDHash": hex, "UserID": owner],
                                                             format: .xml, options: 0)
            return try HelperInstaller.needsUpdate(policy: policy, userID: 501, appHash: hash)
        }
        let previous = String(repeating: "a1", count: 20)
        XCTAssertTrue(try updateNeeded(previous))
        XCTAssertFalse(try updateNeeded(previous, owner: 502))
        XCTAssertFalse(try updateNeeded(String(repeating: "0f", count: 20)))
        XCTAssertFalse(try updateNeeded("invalid"))
        XCTAssertThrowsError(try HelperInstaller.needsUpdate(policy: Data(), userID: 501, appHash: hash))

        let state = AppState(hardwareModel: MacHardware.supportedModel)
        state.sharedModelReady = true
        state.personalPolicy = try policy()
        state.isInitializing = false
        state.microphoneReady = true
        XCTAssertEqual(state.helperInstallTitle, "Install Helper…")
        state.helperNeedsUpdate = true
        XCTAssertEqual(state.helperInstallTitle, "Update Helper…")
        XCTAssertTrue(state.adaptiveBlocker?.contains("Update Helper") == true)
        XCTAssertFalse(state.canCalibrate)
        XCTAssertFalse(state.helperReady)
        state.helperConnected = true
        XCTAssertEqual(state.helperInstallTitle, "Reinstall Helper…")
    }

    @MainActor
    func testHelperReconnectWaitsForReplacementAndAuthenticatedStatus() async throws {
        var time = 0.0
        var attempts = 0
        try await HelperInstaller.waitForConnection(status: {
            time < 8 ? .authorizing : .starting
        }, verify: {
            XCTAssertGreaterThanOrEqual(time, 8)
            attempts += 1
            return attempts == 3
        }, now: { time }, pause: { time += 0.5 })
        XCTAssertEqual(attempts, 3)
        XCTAssertEqual(time, 9)
    }

    @MainActor
    func testInstallerProcessFailureAndSuccessWithoutPrivileges() async throws {
        let rejected = Process()
        rejected.executableURL = URL(fileURLWithPath: "/bin/sh")
        rejected.arguments = ["-c", "echo 'Simulated rejection' >&2; exit 1"]
        do {
            try await HelperInstaller.run(rejected) {
                XCTFail("A failed installation cannot confirm the previous helper.")
                return true
            }
            XCTFail("A failed installer must report the reason.")
        } catch {
            XCTAssertTrue(error.localizedDescription.contains("Simulated rejection"))
        }
        let completed = Process()
        completed.executableURL = URL(fileURLWithPath: "/usr/bin/true")
        var checked = false
        try await HelperInstaller.run(completed) {
            checked = true
            return true
        }
        XCTAssertTrue(checked)
    }

    @MainActor
    func testHelperSetupTimeoutAndInstallerFailure() async {
        for stage in [HelperInstaller.Stage.authorizing, .starting] {
            var time = 0.0
            do {
                try await HelperInstaller.waitForConnection(status: { stage }, verify: {
                    XCTAssertEqual(stage, .starting)
                    return false
                }, now: { time }, pause: { time += 1 })
                XCTFail("A helper that never responds must not become ready")
            } catch {
                XCTAssertTrue(error.localizedDescription.contains("Reconnect"))
                XCTAssertEqual(time, stage == .authorizing ? 120 : 10)
            }
        }
        do {
            try await HelperInstaller.waitForConnection(status: { throw CancellationError() }, verify: {
                XCTFail("A cancelled installation cannot report success")
                return true
            })
            XCTFail("Expected cancellation")
        } catch { XCTAssertTrue(error is CancellationError) }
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
        struct ForecastScore {
            var count = 0
            var modelError = 0.0
            var recentError = 0.0
            var minuteError = 0.0
            mutating func add(_ forecast: Float, history: ArraySlice<Double>, future: ArraySlice<Double>) {
                func mean(_ values: ArraySlice<Double>) -> Double {
                    values.reduce(0, +) / Double(values.count)
                }
                let actual = mean(future)
                count += 1
                modelError += abs(Double(forecast) - actual)
                recentError += abs(mean(history.suffix(5)) - actual)
                minuteError += abs(mean(history) - actual)
            }
        }
        struct Report: Decodable {
            struct Session: Decodable {
                let partition: String?
                let version: Int
                let thermalWindows: Int?
                let thermalWindows120s: Int?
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
        let horizons = [5, 120]
        var scores = [ForecastScore(), ForecastScore()]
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
            var means = [Double](), forecasts = [[Float]]()
            var index = 0, count = 0
            for now in stride(from: first, to: last, by: 1) {
                while index + 1 < samples.count, samples[index + 1].hostTime <= now { index += 1 }
                let row = samples[index]
                XCTAssertLessThanOrEqual(now - row.hostTime, 1.5)
                let temps = try XCTUnwrap(row.telemetry).temperatures
                let snapshot = SensorSnapshot(temperatures: temps, fans: try XCTUnwrap(row.fans))
                history.append(snapshot)
                XCTAssertTrue(temps.hasGPUReading)
                XCTAssertEqual(temps.allTemps.count, 12)
                means.append(temps.allTemps.reduce(0, +) / 12)
                guard history.count >= 60, now < last - 5 else { continue }
                let input = try prep.makeModelInput(
                    micFeatures: row.mac.mel.map { Array(repeating: $0, count: 100) },
                    tempHistory: history.suffix(60).map(\.temperatures),
                    rpmHistory: history.suffix(60).map(\.fans),
                    prevCommands: Array(repeating: Array(repeating: 0, count: 10), count: 2),
                    calibration: p.contrast)
                let result = try await model.predict(policy: p, input: input, context: controller.context)
                forecasts.append(result.thermalForecast)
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
                        XCTAssertGreaterThan(controller.commandRPM[i], snapshot.fans.targetRPMs[i])
                    }
                    if p.roomBudget(for: result) == 0 { unmasked += 1 }
                    boosts += 1
                }
                count += 1
            }
            XCTAssertEqual(count, session.thermalWindows)
            // Score only after completing a session. No future reading enters
            // a prediction, and no window can extend into the next recording.
            if !legacy {
                for (i, horizon) in horizons.enumerated() {
                    let start = scores[i].count
                    for (offset, forecast) in forecasts.enumerated() {
                        let end = offset + MacFanConstants.historyLength
                        guard end + horizon <= means.count else { break }
                        scores[i].add(forecast[i], history: means[offset..<end], future: means[end..<end+horizon])
                    }
                    XCTAssertEqual(scores[i].count - start, i == 0 ? session.thermalWindows : session.thermalWindows120s)
                }
            }
            replayed += count
        }
        XCTAssertGreaterThan(replayed, 0)
        XCTAssertEqual(unmasked, 0)
        if !legacy {
            XCTAssertGreaterThan(highTemperature, 0)
            for (horizon, score) in zip(horizons, scores) {
                let n = Double(score.count)
                XCTAssertGreaterThan(n, 0)
                XCTAssertLessThanOrEqual(score.modelError, score.recentError)
                print(String(format: "MacFan offline %d s holdout · %d windows · MAE °C · Core ML %.4f · past 5 s %.4f · past 60 s %.4f",
                             horizon, score.count, score.modelError / n, score.recentError / n, score.minuteError / n))
            }
        }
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
                try controller.didAcknowledgeCommand(actualRPM: rpm, output: output)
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
                try c.didAcknowledgeCommand(actualRPM: fans.actualRPMs, output: out)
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
        XCTAssertThrowsError(try mic.liveWindow()) { error in
            guard case MacFanError.audioEngineFailed = error else { return XCTFail(error.localizedDescription) }
        }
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
