import Foundation
import MacFanCore

/// The app and privileged service never share writable calibration data.
/// Persist only after a complete fit. A failed write leaves the old file intact.
struct ListenerProfileStore {
    static let current = ListenerProfileStore(directory: URL.applicationSupportDirectory.appending(path: "MacFan"))
    let directory: URL
    var url: URL { directory.appendingPathComponent("AdaptiveProfile.json") }

    func load() throws -> PersonalPolicy? {
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        return try PersonalPolicy.load(from: url)
    }

    func save(_ policy: PersonalPolicy) throws {
        try policy.validate()
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true,
                                                attributes: [.posixPermissions: 0o700])
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(policy)
        let temporary = directory.appendingPathComponent(".profile-" + UUID().uuidString)
        guard FileManager.default.createFile(atPath: temporary.path, contents: data,
                                             attributes: [.posixPermissions: 0o600]) else {
            throw MacFanError.calibrationFailed("Could not save a private listener profile.")
        }
        if rename(temporary.path, url.path) != 0 {
            let cause = NSError(domain: NSPOSIXErrorDomain, code: Int(errno))
            try FileManager.default.removeItem(at: temporary)
            throw cause
        }
    }
}

/// Fit the acoustic inputs locally using the same 40 bands as the shared graph.
/// No training journals, Python environment or external microphone at runtime.
enum ListenerFit {
    static let db = 10 / log(Float(10))

    static func fit(report: CalibrationSessionReport, sessionID: String, maxRPM: [Int],
                    roomSamples: [PairedCalibrationSample]) throws -> PersonalPolicy {
        let speeds = MacFanConstants.calibrationSweepSteps
        let local = report.kind == "built-in-fan-sweep" && report.version == 4 && report.reference == nil
        let paired = report.kind == "paired-fan-sweep" && report.version == 3 &&
            report.reference?.isBuiltIn == false && report.reference?.id != report.builtIn.id
        guard local || paired, report.status == "complete", report.warnings.isEmpty,
              report.builtIn.isBuiltIn, maxRPM == [5779, 6241], (report.referenceMedianBandRiseDB ?? 0) >= 3 else {
            throw MacFanError.calibrationFailed("A complete, stable fan measurement on this M1 Max is required.")
        }
        for phase in local ? ["baseline", "baseline-repeat"] : ["baseline", "baseline-repeat", "room"] {
            guard let step = report.steps.first(where: { $0.phase == phase }), step.targets == nil,
                  step.sampleCount >= MacFanConstants.calibrationStableSamples,
                  (local ? step.macSpreadDB : step.referenceSpreadDB) != nil, phase == "room" || step.spreadDB <= 3 else {
                throw MacFanError.calibrationFailed("Incomplete or unstable room measurement.")
            }
        }
        func measured(_ phase: String, _ targets: [Float]) throws -> CalibrationStepResult {
            let matches = report.steps.filter { $0.phase == phase && $0.targets == targets }
            guard matches.count == 1, let step = matches.first,
                  step.sampleCount >= MacFanConstants.calibrationStableSamples,
                  let rpm = step.meanActualRPM, rpm.count == 2,
                  targets.indices.allSatisfy({ abs(rpm[$0] - Double(targets[$0]) * Double(maxRPM[$0])) <= 151 }),
                  local == (step.referenceSpectrum == nil),
                  [step.macSpectrum, step.referenceSpectrum].compactMap({ $0 }).allSatisfy({ row in
                      row.count == 40 && row.allSatisfy { (-100...30).contains($0) }
                  }) else {
                throw MacFanError.calibrationFailed("Missing or unstable \(phase) fan measurement. No profile was changed.")
            }
            return step
        }
        let samples = try speeds.map { try measured("both", [$0, $0]) }
        let labels = samples.compactMap(\.rating)
        guard labels.isEmpty || labels.count == speeds.count else {
            throw MacFanError.calibrationFailed("Incomplete legacy rating data.")
        }
        var contrast = [[Float]]()
        for side in ["left", "right"] {
            let measurements = try speeds.dropFirst().map { speed in
                try measured(side, side == "left" ? [speed, speeds[0]] : [speeds[0], speed])
            }
            contrast.append(measurements[measurements.count - 1].macSpectrum)
        }
        // A higher speed must never get credit for producing less fan noise.
        func monotone(_ rows: [[Float]]) -> [[Float]] {
            var result = rows
            for i in 1..<rows.count {
                result[i] = zip(result[i - 1], rows[i]).map(max)
            }
            return result
        }
        let spectra = monotone(samples.map(\.macSpectrum))
        // With one mic both sound changes are measured at the same position.
        let reference = local ? spectra : monotone(samples.compactMap(\.referenceSpectrum))
        var weights = [Float](repeating: 0, count: 40)
        for i in 3..<30 {
            weights[i] = min(15, db * (reference[3][i] - reference[0][i]))
        }
        let sum = weights.reduce(0, +)
        guard sum > 0 else { throw MacFanError.calibrationFailed("No fan-sensitive reference bands.") }
        weights = weights.map { $0 / sum }
        let macRise = weights.indices.reduce(Float(0)) {
            $0 + weights[$1] * (samples[3].macSpectrum[$1] - samples[0].macSpectrum[$1]) * db
        }
        guard macRise >= 3 else {
            throw MacFanError.calibrationFailed("The built-in microphone did not detect the change in fan sound.")
        }
        let gains = reference.map { row in
            weights.indices.reduce(Float(0)) { $0 + weights[$1] * (row[$1] - reference[0][$1]) * db }
        }
        guard gains[1] >= 0.01, gains[2] - gains[1] >= 0.01, gains[3] >= 3 else {
            throw MacFanError.calibrationFailed("The microphone could not separate the fan speeds. Check the room and input gain.")
        }
        let scale: Float = local ? 1 : roomScale(roomSamples, weights: weights)
        guard scale > 0 else {
            throw MacFanError.calibrationFailed("Room comparison failed. Keep the previous profile or use built-in calibration.")
        }
        return try PersonalPolicy(id: sessionID, maxRPM: maxRPM, ratings: labels, spectra: spectra,
                                  contrast: contrast, weights: weights, referenceGainDB: gains, listenerScale: scale)
    }

    /// Use the last passive baseline and a short sample of room sound with
    /// unchanged automatic RPM. No reliable variation means no masking credit.
    static func roomScale(_ samples: [PairedCalibrationSample], weights: [Float]) -> Float {
        let baseline = samples.filter { $0.phase == "baseline-repeat" }
        guard weights.count == 40, baseline.count >= 10, let fans = baseline.last?.fans else { return 0 }
        func comparable(_ row: PairedCalibrationSample) -> Bool {
            guard let f = row.fans, row.requestedTargets == nil, row.telemetryError == nil,
                  row.mac.mel.count == 40, row.reference?.mel.count == 40 else { return false }
            return (0..<2).allSatisfy { i in
                abs(f.actualRPMs[i] - fans.actualRPMs[i]) <= 75 &&
                abs(f.targetRPMs[i] - fans.targetRPMs[i]) <= 75
            }
        }
        let stable = baseline.suffix(10).filter(comparable)
        guard stable.count >= 8 else { return 0 }
        func mean(_ samples: [AudioMeasurement]) -> [Float] {
            weights.indices.map { i in samples.reduce(Float(0)) { $0 + $1.mel[i] } / Float(samples.count) }
        }
        let mac = mean(stable.map(\.mac)), ref = mean(stable.compactMap(\.reference))
        var xx: Float = 0, xy: Float = 0, count = 0
        for row in samples where row.phase == "room" && comparable(row) {
            guard let external = row.reference else { return 0 }
            var x: Float = 0, y: Float = 0
            for i in weights.indices {
                x += weights[i] * min(30, max(0, db * (row.mac.mel[i] - mac[i])))
                y += weights[i] * db * (external.mel[i] - ref[i])
            }
            guard x >= 3 else { continue }
            xx += x * x
            xy += x * y
            count += 1
        }
        guard count >= 4, xx > 0, xy > 0 else { return 0 }
        return xy <= xx ? xy / xx : 0
    }
}
