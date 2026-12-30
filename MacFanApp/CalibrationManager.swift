import Foundation
import AVFoundation
import MacFanCore

struct PairedCalibrationSample: Codable {
    let hostTime: Double
    let phase: String
    let requestedTargets: [Float]?
    let mac: AudioMeasurement
    let reference: AudioMeasurement?
    let fans: FanReading?
    let telemetry: SensorSnapshot?
    let telemetryError: String?
}

struct CalibrationStepResult: Codable {
    let phase: String
    let targets: [Float]?
    let macSpectrum: [Float]
    let referenceSpectrum: [Float]?
    let macDBFS: Float
    let referenceDBFS: Float?
    let referenceSpreadDB: Float?
    let meanActualRPM: [Double]?
    let sampleCount: Int
    var rating: ListeningRating?
    var macSpreadDB: Float?
    var spreadDB: Float { referenceSpreadDB ?? macSpreadDB ?? .infinity }
}

struct CalibrationSessionReport: Codable {
    let version: Int
    let startedAt: Date
    let builtIn: MicrophoneDevice
    let reference: MicrophoneDevice?
    let kind: String
    let timing: String
    let levelUnits: String
    var status: String
    var steps: [CalibrationStepResult]
    var warnings: [String]
    var referenceMedianBandRiseDB: Float?
    var error: String?
}

/// Small JSON records are serialized on an IO worker, independently of either audio queue.
private final class CalibrationJournal: @unchecked Sendable {
    private let queue = DispatchQueue(label: "com.macfan.calibration.journal")
    private let handle: FileHandle
    init(url: URL) throws {
        guard FileManager.default.createFile(atPath: url.path, contents: nil) else {
            throw MacFanError.calibrationFailed("Cannot create the microphone measurement log.")
        }
        handle = try FileHandle(forWritingTo: url)
    }
    func append(_ value: PairedCalibrationSample) async throws {
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            queue.async {
                do {
                    var data = try JSONEncoder().encode(value)
                    data.append(0x0A)
                    try self.handle.write(contentsOf: data)
                    continuation.resume()
                } catch { continuation.resume(throwing: error) }
            }
        }
    }
    func close() throws { try handle.close() }
}

@MainActor
public final class CalibrationManager {
    public enum CalibrationState: Sendable, Equatable {
        case idle, measuringAmbient, measuringRoom, cooling, sweepingLeft, sweepingRight, sweepingBoth, referenceChecked, review, complete, failed
    }
    private let sensorManager: SensorManager
    private let helper: HelperClientProtocol
    private var active = false
    var onStateChange: ((CalibrationState, Double) -> Void)?
    var onProgress: ((String, Double) -> Void)?
    var onLevels: ((Float, Float?) -> Void)?
    var sessionURL: URL?

    init(sensorManager: SensorManager, helper: HelperClientProtocol) {
        self.sensorManager = sensorManager
        self.helper = helper
    }

    /// Probe is audio-only and never issues fan commands. Full calibration requires the helper.
    func startCalibration(referenceID: String, probeOnly: Bool) async throws -> PersonalPolicy? {
        guard !active else { throw MacFanError.calibrationFailed("Calibration is already running.") }
        active = true
        defer { active = false }
        sessionURL = nil
        // Recheck the helper before creating any session files or recording room audio.
        // Its status may have changed since the user opened the calibration panel.
        if !probeOnly {
            let status = try await helper.getStatus()
            try status.validateHardware()
            guard !status.manualControlActive else {
                throw MacFanError.calibrationFailed("Return both fans to automatic, then click Reconnect.")
            }
            _ = try Self.canStartStep([1, 1], snapshot: status.snapshot)
        }
        try Task.checkCancellation()
        let devices = MicrophoneDevice.available()
        guard let builtIn = devices.first(where: \.isBuiltIn) else {
            throw MacFanError.calibrationFailed("Built-in Mac microphone is unavailable.")
        }
        let reference = devices.first { $0.id == referenceID && !$0.isBuiltIn && $0.id != builtIn.id }
        guard referenceID.isEmpty || reference != nil else {
            throw MacFanError.calibrationFailed("The selected reference microphone is unavailable.")
        }
        let root = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("MacFan/Calibration", isDirectory: true)
        let folder = root.appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true,
                                                attributes: [.posixPermissions: 0o700])
        sessionURL = folder
        var report = CalibrationSessionReport(version: reference == nil ? 4 : 3, startedAt: Date(), builtIn: builtIn, reference: reference,
            kind: probeOnly ? "microphone-check" : (reference == nil ? "built-in-fan-sweep" : "paired-fan-sweep"),
            timing: "Core Media presentation timestamps use the host clock. Transport and processing delays are uncalibrated. Per-buffer timing logs index each CAF file.",
            levelUnits: "Uncalibrated dBFS and natural-log Slaney mel power, 16 kHz mono",
            status: "recording", steps: [], warnings: [], error: nil)
        try saveReport(report, folder: folder)
        let mac = MicrophoneCapture(), phone = reference.map { _ in MicrophoneCapture() }
        let journal = try CalibrationJournal(url: folder.appendingPathComponent("measurements.jsonl"))
        var fanCommandsStarted = false
        do {
            try Task.checkCancellation()
            try await sensorManager.pauseMicrophone()
            try Task.checkCancellation()
            // Bind each session separately; never set the system default input device.
            try await mac.start(deviceID: builtIn.id, recordingURL: folder.appendingPathComponent("mac.caf"))
            try Task.checkCancellation()
            if let reference, let phone {
                try await phone.start(deviceID: reference.id, recordingURL: folder.appendingPathComponent("reference.caf"))
            }
            try await waitForAudio(mac, phone)
            let sweepSteps = MacFanConstants.calibrationSweepSteps
            // The lowest paired setting is shared by the left, right and combined curves.
            let span = probeOnly ? 1.0 : 1.0 / Double((reference == nil ? 2 : 3) + sweepSteps.count + 2 * (sweepSteps.count - 1))
            if !probeOnly {
                guard try await helper.restoreSystemControl() else { throw MacFanError.calibrationFailed("Helper could not restore system fan control.") }
            }
            onStateChange?(.measuringAmbient, 0)
            onProgress?(probeOnly ? "Keep the room quiet and the Mac still for 30 seconds." : "Recording the room and Mac for 30 seconds while macOS controls the fans.", 0)
            let baseline = try await collect(phase: "baseline", targets: nil, duration: MacFanConstants.calibrationBackgroundDuration,
                progressBase: 0, progressSpan: span, requireTelemetry: !probeOnly,
                mac: mac, phone: phone, journal: journal)
            report.steps.append(baseline)
            if baseline.spreadDB > 3 {
                report.warnings.append("The background level varied by more than 3 dB. Check the room noise, fan RPM and microphone gain.")
            }
            try saveReport(report, folder: folder)
            var profile: PersonalPolicy?
            var roomSamples = [PairedCalibrationSample]()
            if !probeOnly && report.warnings.isEmpty {
                let limits = try sensorManager.fanLimits()
                guard limits.min == [1200, 1200], limits.max == [5779, 6241] else {
                    throw MacFanError.calibrationFailed("This build requires the 14-inch M1 Max fan limits.")
                }
                let low = sweepSteps[0]
                // Start with cooling, then alternate high and low settings.
                for (group, state) in [("both", CalibrationState.sweepingBoth), ("left", .sweepingLeft), ("right", .sweepingRight)] {
                    let order = group == "both" ? [3, 0, 2, 1] : [3, 1, 2]
                    for index in order {
                        let speed = sweepSteps[index]
                        let base = Double(report.steps.count) * span
                        let targets = [group == "right" ? low : speed, group == "left" ? low : speed]
                        try await waitForCooling(targets: targets, progress: base, mac: mac, phone: phone, journal: journal)
                        try Task.checkCancellation()
                        onStateChange?(state, base)
                        onProgress?("Measuring left \(Int(targets[0] * 100))% · right \(Int(targets[1] * 100))%. Keep the Mac still.", base)
                        fanCommandsStarted = true
                        try await helper.beginControl(adaptive: false)
                        let step = try await collect(phase: group, targets: targets, duration: MacFanConstants.calibrationStepTimeout,
                            progressBase: base, progressSpan: span,
                            mac: mac, phone: phone, journal: journal)
                        guard try await helper.restoreSystemControl() else { throw MacFanError.calibrationFailed("Helper failed to restore fan control.") }
                        fanCommandsStarted = false
                        report.steps.append(step)
                        try saveReport(report, folder: folder)
                    }
                }
                let repeatStart = Double(report.steps.count) * span
                onStateChange?(.measuringAmbient, repeatStart)
                onProgress?("macOS controls the fans again. Keep the room quiet for the final baseline.", repeatStart)
                let repeatBaseline = try await collect(phase: "baseline-repeat", targets: nil, duration: MacFanConstants.calibrationBackgroundDuration,
                    progressBase: repeatStart, progressSpan: span, mac: mac, phone: phone, journal: journal,
                    onStable: { roomSamples = $0 })
                report.steps.append(repeatBaseline)
                if repeatBaseline.spreadDB > 3 {
                    report.warnings.append("The final background level varied by more than 3 dB.")
                }
                let drift = abs((repeatBaseline.referenceDBFS ?? repeatBaseline.macDBFS) - (baseline.referenceDBFS ?? baseline.macDBFS))
                if drift > 3 { report.warnings.append("The background level changed by \(String(format: "%.1f", drift)) dB under system control. Check the fan RPM, room noise and microphone gain.") }
                func orderedSteps(_ phase: String) throws -> [CalibrationStepResult] {
                    return try sweepSteps.map { speed in
                        let source = speed == low ? "both" : phase
                        guard let step = report.steps.first(where: { $0.phase == source && $0.targets?.max() == speed }) else {
                            throw MacFanError.calibrationFailed("Missing \(phase) fan measurement at \(Int(speed * 100))%.")
                        }
                        return step
                    }
                }
                let left = try orderedSteps("left"), right = try orderedSteps("right")
                let both = try orderedSteps("both")
                // Compare like-for-like controlled steps. A single strong low-frequency
                // component can mask the fan rise in broadband RMS on the reference input.
                if let slow = both.first, let fast = both.last {
                    let gains = zip(fast.referenceSpectrum ?? fast.macSpectrum, slow.referenceSpectrum ?? slow.macSpectrum)
                        .map { ($0 - $1) * 10 / log(Float(10)) }.sorted()
                    let rise = (gains[(gains.count - 1) / 2] + gains[gains.count / 2]) / 2
                    report.referenceMedianBandRiseDB = rise
                    if rise < 3 {
                        report.warnings.append("The microphone detected less than a 3 dB median rise across frequency bands from the lowest to highest paired speed.")
                    }
                }
                // Reject an apparently successful sweep when the helper did not move the fans.
                for (fan, steps) in [(0, left), (1, right)] {
                    guard let low = steps.first?.meanActualRPM?[fan], let high = steps.last?.meanActualRPM?[fan], high - low >= 500 else {
                        throw MacFanError.calibrationFailed("Fan \(fan + 1) did not respond sufficiently to the sweep. No profile was activated.")
                    }
                }
                if report.warnings.isEmpty, reference != nil {
                    onStateChange?(.measuringRoom, 1 - span)
                    onProgress?("Make a steady rustling sound with paper away from both microphones for 12 seconds. macOS controls the fans.", 1 - span)
                    let room = try await collect(phase: "room", targets: nil, duration: 12, progressBase: 1 - span,
                        progressSpan: span, mac: mac, phone: phone, journal: journal,
                        onStable: { roomSamples += $0 })
                    report.steps.append(room)
                }
                if report.warnings.isEmpty {
                    report.status = "complete"
                    profile = try ListenerFit.fit(report: report, sessionID: folder.lastPathComponent,
                                                  maxRPM: limits.max, roomSamples: roomSamples)
                }
            }
            try await mac.stop()
            try await phone?.stop()
            try journal.close()
            try Task.checkCancellation()
            report.status = report.warnings.isEmpty ? "complete" : "complete-with-warnings"
            try saveReport(report, folder: folder)
            try await sensorManager.resumeMicrophone()
            onStateChange?(!report.warnings.isEmpty ? .review : probeOnly ? .referenceChecked : .complete, 1)
            if !report.warnings.isEmpty {
                onProgress?("Recordings saved for review; no new profile activated.\n" + report.warnings.joined(separator: "\n"), 1)
                return nil
            }
            onProgress?(probeOnly ? "Microphone check saved. No clipping, silence or large baseline variation detected." : "Checking your profile…", 1)
            return profile
        } catch {
            var failures = [error is CancellationError ? "Calibration cancelled." : error.localizedDescription]
            // Try every cleanup action, preserving errors rather than hiding them.
            if fanCommandsStarted {
                do {
                    guard try await helper.restoreSystemControl() else { throw MacFanError.calibrationFailed("Fan restoration was not acknowledged.") }
                } catch { failures.append("Fan restoration: \(error.localizedDescription)") }
            }
            do { try await mac.stop() } catch { failures.append("Mac audio: \(error.localizedDescription)") }
            do { try await phone?.stop() } catch { failures.append("Reference audio: \(error.localizedDescription)") }
            do { try journal.close() } catch { failures.append("Measurement log: \(error.localizedDescription)") }
            report.status = error is CancellationError ? "cancelled" : "failed"
            report.error = failures.joined(separator: "\n")
            do { try saveReport(report, folder: folder) } catch { failures.append("Session report: \(error.localizedDescription)") }
            if !sensorManager.suspended {
                // A normal user cancellation still returns to monitoring.
                // The cancelled sweep task cannot start a fresh capture itself.
                do { try await Task { try await sensorManager.resumeMicrophone() }.value }
                catch { failures.append("Resume microphone: \(error.localizedDescription)") }
            }
            onStateChange?(.failed, 0)
            throw MacFanError.calibrationFailed(failures.joined(separator: "\n"))
        }
    }

    private func waitForAudio(_ mac: MicrophoneCapture, _ phone: MicrophoneCapture?) async throws {
        let deadline = hostTime() + 15
        while hostTime() < deadline {
            try Task.checkCancellation()
            let localReady = try mac.measurement() != nil
            let referenceReady = try phone.map { try $0.measurement() != nil } ?? true
            if localReady && referenceReady { return }
            try await Task.sleep(for: .milliseconds(250))
        }
        throw MacFanError.calibrationFailed("No audio within 15 seconds. Check microphone access and connections.")
    }

    private func command(_ targets: [Float]) async throws {
        try Task.checkCancellation()
        let response = try await helper.setFanSpeeds(left: targets[0], right: targets[1])
        guard response.success else { throw MacFanError.helperCommandFailed(response.error ?? "Fan command rejected.") }
    }

    /// A cool CPU alone does not mean the firmware has lowered its demand.
    nonisolated static func canStartStep(_ targets: [Float], snapshot: SensorSnapshot) throws -> Bool {
        let t = snapshot.temperatures
        let values = t.allTemps + [t.proximityTemp].compactMap { $0 }
        guard targets.count == 2, targets.allSatisfy(MacFanConstants.calibrationSweepSteps.contains),
              t.hasGPUReading, t.allTemps.count == MacFanConstants.temperatureSensorCount,
              values.allSatisfy({ $0.isFinite && $0 > 0 && $0 < 125 }), let peak = values.max() else {
            throw MacFanError.invalidSensorData("Invalid calibration step or temperature readings.")
        }
        guard peak < MacFanConstants.thermalGuardThreshold else { throw MacFanError.thermalGuardTriggered(peak) }
        let maximum = [5779, 6241]
        let floor = try snapshot.fans.automaticFloor(minimum: [1200, 1200], maximum: maximum)
        let rpm = TensorPreparator(maxRPM: maximum).normalizedToRPM(targets)
        let cool = !targets.contains(where: { $0 < 0.75 }) || peak < MacFanConstants.calibrationCooldownLimit
        return cool && zip(rpm, floor).allSatisfy(>=)
    }

    /// Called only after the helper has confirmed a return to automatic mode.
    private func waitForCooling(targets: [Float], progress: Double, mac: MicrophoneCapture, phone: MicrophoneCapture?, journal: CalibrationJournal) async throws {
        let deadline = hostTime() + 180
        let rpm = TensorPreparator(maxRPM: [5779, 6241]).normalizedToRPM(targets)
        let temperature = targets.contains(where: { $0 < 0.75 }) ? " and a peak below \(Int(MacFanConstants.calibrationCooldownLimit))°C" : ""
        while hostTime() < deadline {
            try Task.checkCancellation()
            let sample = try pairedSample(phase: "cooling", targets: nil, mac: mac, phone: phone, requireTelemetry: true)
            guard let snapshot = sample.telemetry else {
                throw MacFanError.invalidSensorData("Missing telemetry during cooldown.")
            }
            if try Self.canStartStep(targets, snapshot: snapshot) { return }
            try await journal.append(sample)
            onLevels?(sample.mac.rmsDBFS, sample.reference?.rmsDBFS)
            onStateChange?(.cooling, progress)
            onProgress?("macOS controls the fans. Waiting for at most \(rpm[0]) / \(rpm[1]) RPM\(temperature). Recording continues.", progress)
            try await Task.sleep(for: .seconds(1))
        }
        throw MacFanError.calibrationFailed("The Mac still needs more cooling after three minutes. macOS has fan control. Try again when idle.")
    }

    private func pairedSample(phase: String, targets: [Float]?, mac: MicrophoneCapture, phone: MicrophoneCapture?, requireTelemetry: Bool) throws -> PairedCalibrationSample {
        let now = hostTime()
        func read(_ capture: MicrophoneCapture) throws -> AudioMeasurement {
            guard let value = try capture.measurement(), (0..<2).contains(now - value.receivedHostTime),
                  (-0.1..<2).contains(now - value.hostEndTime) else {
                throw MacFanError.calibrationFailed("Microphone stream is stale.")
            }
            guard value.peak < 0.999, value.rmsDBFS > -110 else {
                throw MacFanError.calibrationFailed("The microphone clipped or was silent. Check its input level.")
            }
            guard value.mel.count == MacFanConstants.melBandCount, value.mel.allSatisfy(\.isFinite) else {
                throw MacFanError.calibrationFailed("Incomplete microphone spectrum.")
            }
            return value
        }
        let a = try read(mac), b = try phone.map(read)
        if let b, abs(a.hostEndTime - b.hostEndTime) >= 0.5 {
            throw MacFanError.calibrationFailed("Microphone clocks differ by at least 500 ms.")
        }
        var telemetry: SensorSnapshot?, telemetryError: String?, fans: FanReading?
        do { fans = try sensorManager.readFans() }
        catch {
            if requireTelemetry { throw error }
            telemetryError = error.localizedDescription
        }
        do { telemetry = try sensorManager.readAllSensors() }
        catch {
            if requireTelemetry { throw error }
            telemetryError = error.localizedDescription
        }
        return PairedCalibrationSample(hostTime: now, phase: phase, requestedTargets: targets,
            mac: a, reference: b, fans: fans, telemetry: telemetry, telemetryError: telemetryError)
    }

    private func collect(phase: String, targets: [Float]?, duration: Double, progressBase: Double, progressSpan: Double,
                         requireTelemetry: Bool = true,
                         mac: MicrophoneCapture, phone: MicrophoneCapture?, journal: CalibrationJournal,
                         onStable: (([PairedCalibrationSample]) -> Void)? = nil) async throws -> CalibrationStepResult {
        let start = hostTime()
        var stable: [PairedCalibrationSample] = []
        var lastFrames: (Int64, Int64)?
        var atSpeedSince: Double?
        let sampleCount = MacFanConstants.calibrationStableSamples
        while hostTime() - start < duration {
            try Task.checkCancellation()
            if let targets { try await command(targets) }
            let sample = try pairedSample(phase: phase, targets: targets, mac: mac, phone: phone, requireTelemetry: requireTelemetry)
            try await journal.append(sample)
            onLevels?(sample.mac.rmsDBFS, sample.reference?.rmsDBFS)
            let elapsed = sample.hostTime - start
            var ready = elapsed >= duration / 2
            if let targets, let fans = sample.fans {
                // The microphone features cover the preceding second. Wait for
                // that entire window to fall inside the interval at target RPM.
                let maxRPM = [5779, 6241]
                let atSpeed = targets.indices.allSatisfy { i in
                    let expected = Int((targets[i] * Float(maxRPM[i])).rounded())
                    return abs(fans.targetRPMs[i] - expected) <= 5 &&
                        abs(fans.actualRPMs[i] - expected) <= MacFanConstants.calibrationRPMTolerance
                }
                if atSpeed {
                    if atSpeedSince == nil { atSpeedSince = sample.hostTime }
                } else {
                    atSpeedSince = nil
                    stable.removeAll(keepingCapacity: true)
                }
                let end = min(sample.mac.hostEndTime, sample.reference?.hostEndTime ?? sample.mac.hostEndTime)
                ready = atSpeedSince.map { end >= $0 + 1 } ?? false
            }
            let frames = (sample.mac.endFrame, sample.reference?.endFrame ?? sample.mac.endFrame)
            if ready, lastFrames == nil || (frames.0 > lastFrames!.0 && frames.1 > lastFrames!.1) {
                stable.append(sample)
                lastFrames = frames
            }
            if targets != nil, stable.count >= sampleCount { break }
            let fraction = targets == nil ? elapsed / duration : Double(stable.count) / Double(sampleCount)
            onStateProgress(progressBase + progressSpan * min(1, fraction))
            try await Task.sleep(for: .milliseconds(500))
        }
        guard stable.count >= sampleCount else { throw MacFanError.calibrationFailed("Too few stable samples for this calibration step.") }
        onStable?(stable)
        let count = Float(stable.count)
        let local = stable.map(\.mac), external = stable.compactMap(\.reference)
        guard external.count == (phone == nil ? 0 : stable.count) else {
            throw MacFanError.calibrationFailed("Incomplete reference measurements.")
        }
        func meanSpectrum(_ samples: [AudioMeasurement]) -> [Float] {
            (0..<MacFanConstants.melBandCount).map { band in samples.reduce(Float(0)) { $0 + $1.mel[band] } / count }
        }
        func meanLevel(_ samples: [AudioMeasurement]) -> Float {
            10 * log10(samples.reduce(Float(0)) { $0 + pow(10, $1.rmsDBFS / 10) } / count)
        }
        func spread(_ samples: [AudioMeasurement]) -> Float {
            let levels = samples.map(\.rmsDBFS).sorted()
            return levels[Int(Double(levels.count - 1) * 0.9)] - levels[Int(Double(levels.count - 1) * 0.1)]
        }
        let rpm = stable.compactMap { $0.fans?.actualRPMs }
        let means = rpm.isEmpty ? nil : (0..<2).map { fan in rpm.reduce(0.0) { $0 + Double($1[fan]) } / Double(rpm.count) }
        if targets != nil {
            // A transient or changing tone during the settled interval cannot
            // become part of the user's fan signature.
            for samples in [local, external] where !samples.isEmpty {
                let changes = (3..<30).map { i -> Float in
                    let band = samples.map { $0.mel[i] }
                    return ((band.max() ?? 0) - (band.min() ?? 0)) * ListenerFit.db
                }.sorted()
                guard changes[changes.count / 2] <= 3 else {
                    throw MacFanError.calibrationFailed("Sound changed during a fan measurement. Try again in a quieter room.")
                }
            }
            for fan in 0..<2 {
                let values = rpm.map { $0[fan] }
                guard (values.max() ?? 0) - (values.min() ?? 0) <= 400 else {
                    throw MacFanError.calibrationFailed("Fan RPM did not stabilize within the step. Session retained for inspection.")
                }
            }
        }
        return CalibrationStepResult(phase: phase, targets: targets, macSpectrum: meanSpectrum(local),
            referenceSpectrum: external.isEmpty ? nil : meanSpectrum(external), macDBFS: meanLevel(local),
            referenceDBFS: external.isEmpty ? nil : meanLevel(external),
            referenceSpreadDB: external.isEmpty ? nil : spread(external),
            meanActualRPM: means, sampleCount: stable.count, macSpreadDB: spread(local))
    }

    var onProgressValue: ((Double) -> Void)?
    private func onStateProgress(_ value: Double) { onProgressValue?(value) }
    private func hostTime() -> Double { CMTimeGetSeconds(CMClockGetTime(CMClockGetHostTimeClock())) }
    private func saveReport(_ report: CalibrationSessionReport, folder: URL) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(report).write(to: folder.appendingPathComponent("session.json"), options: .atomic)
    }
}
