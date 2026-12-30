import XCTest
@testable import MacFanApp
@testable import MacFanCore

/// Constructed sweeps use no private files, microphones, SMC or fan helper.
final class ListenerProfileTests: XCTestCase {
    private let maxRPM = [5779, 6241]
    private let speeds = MacFanConstants.calibrationSweepSteps
    private let labels: [ListeningRating] = [.unnoticed, .noticeable, .tooLoud, .tooLoud]

    private func sweep(_ ratings: [ListeningRating], offset: Float = 0) -> CalibrationSessionReport {
        let builtIn = MicrophoneDevice(id: "internal", name: "Mac", isBuiltIn: true)
        let reference = MicrophoneDevice(id: "reference", name: "USB", isBuiltIn: false)
        var steps = [CalibrationStepResult]()
        let baseline = [Float](repeating: -17, count: 40)
        for phase in ["baseline", "baseline-repeat", "room"] {
            steps.append(.init(phase: phase, targets: nil, macSpectrum: baseline, referenceSpectrum: baseline,
                macDBFS: -50, referenceDBFS: -52, referenceSpreadDB: 1, meanActualRPM: nil, sampleCount: 12))
        }
        for group in ["both", "left", "right"] {
            for index in group == "both" ? [3, 0, 2, 1] : [3, 1, 2] {
                let f = speeds[index]
                let targets: [Float] = [group == "right" ? 0.25 : f, group == "left" ? 0.25 : f]
                let rpm = zip(targets, maxRPM).map { Double($0) * Double($1) }
                let band: Float = -17 + offset + Float(index)
                let gain: Float = [0, 1, 6, 13][index]
                steps.append(.init(phase: group, targets: targets,
                    macSpectrum: Array(repeating: band, count: 40),
                    referenceSpectrum: Array(repeating: -18 + gain / ListenerFit.db, count: 40),
                    macDBFS: -40, referenceDBFS: -50, referenceSpreadDB: 1, meanActualRPM: rpm,
                    sampleCount: 10, rating: group == "both" ? ratings[index] : nil))
            }
        }
        return .init(version: 3, startedAt: Date(), builtIn: builtIn, reference: reference,
                     kind: "paired-fan-sweep", timing: "", levelUnits: "", status: "complete",
                     steps: steps, warnings: [], referenceMedianBandRiseDB: 13)
    }

    private func room(_ rpmChange: Int = 0) -> [PairedCalibrationSample] {
        (0..<20).map { i in
            let delta = i < 10 ? 0 : rpmChange
            let rpm = FanReading(leftActualRPM: 1550 + delta, rightActualRPM: 1600,
                                 leftTargetRPM: 1550, rightTargetRPM: 1600)
            func measurement(_ db: Float) -> AudioMeasurement {
                let band = Float(-17) + (i < 10 ? 0 : db / ListenerFit.db)
                return AudioMeasurement(hostEndTime: Double(i), receivedHostTime: Double(i), sourceEndTime: Double(i),
                    endFrame: Int64(i * 16000), rmsDBFS: -42, peak: 0.2, mel: Array(repeating: band, count: 40))
            }
            return PairedCalibrationSample(hostTime: Double(i), phase: i < 10 ? "baseline-repeat" : "room",
                requestedTargets: nil, mac: measurement(10), reference: measurement(4), fans: rpm,
                telemetry: nil, telemetryError: nil)
        }
    }

    private func fit(_ report: CalibrationSessionReport, change: Int = 0) throws -> PersonalPolicy {
        try ListenerFit.fit(report: report, sessionID: UUID().uuidString, maxRPM: maxRPM, roomSamples: room(change))
    }

    func testNewAccountPersistenceAndFailedRecalibration() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let store = ListenerProfileStore(directory: directory)
        XCTAssertNil(try store.load())
        let profile = try fit(sweep(labels))
        XCTAssertEqual(profile.listenerScale, 0.4, accuracy: 0.001)
        XCTAssertEqual(profile.ratings, labels)
        XCTAssertEqual(profile.referenceGainDB[2], 6, accuracy: 0.001)
        try store.save(profile)
        addTeardownBlock { try FileManager.default.removeItem(at: directory) }
        let first = try Data(contentsOf: store.url)
        let attributes = try FileManager.default.attributesOfItem(atPath: store.url.path)
        XCTAssertEqual(attributes[.posixPermissions] as? Int, 0o600)
        let restored = try XCTUnwrap(store.load())
        XCTAssertEqual(restored.spectra, profile.spectra)
        XCTAssertEqual(restored.ratings, labels)
        for status in ["cancelled", "failed", "recording", "complete-with-warnings"] {
            var report = sweep(labels)
            report.status = status
            XCTAssertThrowsError(try store.save(fit(report)))
        }
        var report = sweep(labels)
        report.warnings = ["Room changed"]
        XCTAssertThrowsError(try store.save(fit(report)))
        report.warnings = []
        report.steps[3].rating = nil
        XCTAssertThrowsError(try store.save(fit(report)))
        report = sweep(labels)
        report.steps.removeLast()
        XCTAssertThrowsError(try store.save(fit(report)))
        XCTAssertEqual(try Data(contentsOf: store.url), first)
        var invalid = try XCTUnwrap(JSONSerialization.jsonObject(with: first) as? [String: Any])
        for (key, replacement) in [("model", "Unsupported" as Any), ("maxRPM", [1000, 1000]),
                                   ("referenceGainDB", [0, 0, 0, 0]), ("ratings", ["bad"]),
                                   ("version", 4), ("weights", [1]), ("spectra", [[1]])] {
            let original = invalid[key]
            invalid[key] = replacement
            try JSONSerialization.data(withJSONObject: invalid).write(to: store.url)
            XCTAssertThrowsError(try store.load(), key)
            invalid[key] = original
        }
        let next = try fit(sweep([.unnoticed, .unnoticed, .noticeable, .tooLoud]))
        try store.save(next)
        XCTAssertEqual(try store.load()?.ratings, next.ratings)
    }

    @MainActor
    func testMissingProfileCannotEnableAdaptive() {
        let state = AppState(hardwareModel: MacHardware.supportedModel)
        state.isInitializing = false
        state.sharedModelReady = true
        state.helperConnected = true
        state.isBufferReady = true
        state.setMode(.adaptive)
        XCTAssertFalse(state.canUseAdaptive)
        XCTAssertEqual(state.currentMode, .observe)
        XCTAssertNil(state.inferenceLoop)
        XCTAssertTrue(state.showError)
        XCTAssertTrue(state.lastError?.contains("Calibrate") == true)
    }

    func testBuiltInOnlySweepRequiresNoVotesOrExternalMeasurements() throws {
        let prior = sweep(labels)
        let steps = prior.steps.filter { $0.phase != "room" }.map {
            CalibrationStepResult(phase: $0.phase, targets: $0.targets, macSpectrum: $0.macSpectrum,
                referenceSpectrum: nil, macDBFS: $0.macDBFS, referenceDBFS: nil,
                referenceSpreadDB: nil, meanActualRPM: $0.meanActualRPM, sampleCount: $0.sampleCount,
                macSpreadDB: 1)
        }
        var local = CalibrationSessionReport(version: 4, startedAt: Date(), builtIn: prior.builtIn,
            reference: nil, kind: "built-in-fan-sweep", timing: "", levelUnits: "", status: "complete",
            steps: steps, warnings: [], referenceMedianBandRiseDB: 13)
        let profile = try ListenerFit.fit(report: local, sessionID: "local", maxRPM: maxRPM, roomSamples: [])
        XCTAssertTrue(profile.ratings.isEmpty)
        XCTAssertEqual(profile.listenerScale, 1)
        XCTAssertEqual(profile.referenceGainDB[1], ListenerFit.db, accuracy: 0.001)
        XCTAssertEqual(profile.contrast.count, 2)
        try JSONDecoder().decode(PersonalPolicy.self, from: JSONEncoder().encode(profile)).validate()
        local.steps[0].macSpreadDB = 4
        XCTAssertThrowsError(try fit(local))
        local.steps.removeLast()
        XCTAssertThrowsError(try fit(local))
        var noVotes = prior
        for i in noVotes.steps.indices { noVotes.steps[i].rating = nil }
        XCTAssertTrue(try fit(noVotes).ratings.isEmpty)
    }

    func testSharedGraphUsesMeasurementsAndIgnoresLegacyRatings() async throws {
        let url = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("MacFanApp/Resources/FanPolicy.mlpackage")
        let model = ModelManager()
        try await model.loadModel(from: url)
        let normal = try fit(sweep(labels))
        let tolerant = try fit(sweep([.unnoticed, .unnoticed, .noticeable, .tooLoud]))
        let sensitive = try fit(sweep([.noticeable, .noticeable, .tooLoud, .tooLoud]))
        XCTAssertThrowsError(try fit(sweep(labels), change: 200))
        let shifted = try fit(sweep(labels, offset: 3))
        let low = FanReading(leftActualRPM: 1445, rightActualRPM: 1560, leftTargetRPM: 1445, rightTargetRPM: 1560)
        let t = TemperatureReading(cpuTemp: 72, gpuTemp: 72, coreTemps: Array(repeating: 72, count: 8), efficiencyTemps: [72, 72])
        func input(_ p: PersonalPolicy, _ noiseDB: Float) throws -> ModelInput {
            let mic = normal.spectra[0].map { Array(repeating: $0 + noiseDB / ListenerFit.db, count: 100) }
            return try TensorPreparator().makeModelInput(micFeatures: mic, tempHistory: Array(repeating: t, count: 60),
                rpmHistory: Array(repeating: low, count: 60), prevCommands: SensorBuffer().getCommandHistory(),
                calibration: p.contrast)
        }
        for p in [normal, tolerant, sensitive] {
            let first = try await model.predict(policy: p, input: input(p, 0))
            let second = try await model.predict(policy: p, input: input(p, 35))
            XCTAssertEqual(first.leftTarget, 0)
            XCTAssertEqual(second.leftTarget, 0.33, accuracy: 0.001)
            XCTAssertGreaterThan(p.roomBudget(for: second), 0)
            XCTAssertEqual(second.thermalForecast, [72, 72])
            var controller = AdaptiveController(policy: p)
            for tick in 0...50 {
                let s = SensorSnapshot(temperatures: t, fans: low)
                if case .boost(let values) = controller.evaluate(second, snapshot: s, now: Double(tick)/2, thermalPressure: false) {
                    XCTAssertLessThanOrEqual(values.max()!, second.leftTarget)
                    XCTAssertLessThanOrEqual(try XCTUnwrap(controller.estimatedChangeDB), p.changeBudgetDB)
                }
            }
        }
        let a = try await model.predict(policy: normal, input: input(normal, 12))
        let b = try await model.predict(policy: shifted, input: input(shifted, 12))
        XCTAssertGreaterThan(a.leftTarget, b.leftTarget)
        do {
            _ = try await model.predict(policy: shifted, input: input(normal, 12))
            XCTFail("Cross-profile signatures must fail")
        } catch MacFanError.inferenceFailed(let error) {
            guard case MacFanError.invalidSensorData(let reason) = error else { throw error }
            XCTAssertTrue(reason.contains("different profile"))
        }
    }
}
