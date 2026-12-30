import Foundation
import AVFoundation
import CoreAudio

public struct MicrophoneDevice: Codable, Sendable, Identifiable, Equatable {
    public let id: String
    public let name: String
    public let isBuiltIn: Bool

    public static func available() -> [MicrophoneDevice] {
        AVCaptureDevice.DiscoverySession(deviceTypes: [.microphone, .external], mediaType: .audio, position: .unspecified)
            .devices.filter { $0.isConnected && !$0.isSuspended }.map {
                MicrophoneDevice(id: $0.uniqueID, name: $0.localizedName,
                                 isBuiltIn: $0.transportType == Int32(kAudioDeviceTransportTypeBuiltIn))
            }.sorted { $0.name < $1.name }
    }

    public static func requestPermission() async -> Bool {
        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .authorized: return true
        case .notDetermined: return await AVCaptureDevice.requestAccess(for: .audio)
        default: return false
        }
    }
}

/// End times share Core Media's host clock. This aligns delivered streams, not acoustic
/// propagation or unreported processing delays inside a Continuity microphone.
public struct AudioMeasurement: Codable, Sendable {
    public let hostEndTime: Double
    public let receivedHostTime: Double
    public let sourceEndTime: Double
    public let endFrame: Int64
    public let rmsDBFS: Float
    public let peak: Float
    public let mel: [Float] // Mean of the latest 100 log-mel frames, NOT dB SPL.
}

/// One independently selected device per session. Configuration and processing have
/// dedicated serial queues; AVFoundation owns its bounded capture-buffer delivery.
public final class MicrophoneCapture: NSObject, AVCaptureAudioDataOutputSampleBufferDelegate, @unchecked Sendable {
    private let session = AVCaptureSession()
    private let controlQueue = DispatchQueue(label: "com.macfan.audio.control")
    private let sampleQueue = DispatchQueue(label: "com.macfan.audio.samples", qos: .userInitiated)
    private let extractor: AudioFeatureExtractor
    private let lock = NSLock()
    private var latest: AudioMeasurement?
    private var latestFeatures: [[Float]]?
    private var failure: Error?
    private var observers: [NSObjectProtocol] = []
    private var file: AVAudioFile?
    private var timingFile: FileHandle?
    private var totalFrames: Int64 = 0
    private var recentSamples: [Float] = []
    private var lastHostEnd: Double?
    private var interrupted = false
    private var lastPublish: Double = 0
    public var onFeatures: (@Sendable ([[Float]]) -> Void)?

    public init(extractor: AudioFeatureExtractor = AudioFeatureExtractor()) {
        self.extractor = extractor
        super.init()
    }

    public func start(deviceID: String, recordingURL: URL? = nil) async throws {
        try Task.checkCancellation()
        guard await MicrophoneDevice.requestPermission() else { throw MacFanError.microphonePermissionDenied }
        try Task.checkCancellation()
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            controlQueue.async { [self] in
                do {
                    guard let device = AVCaptureDevice(uniqueID: deviceID), device.hasMediaType(.audio), device.isConnected else {
                        throw MacFanError.calibrationFailed("Selected microphone is unavailable. Reconnect it and refresh the device list.")
                    }
                    self.session.beginConfiguration()
                    self.session.inputs.forEach { self.session.removeInput($0) }
                    self.session.outputs.forEach { self.session.removeOutput($0) }
                    do {
                        let input = try AVCaptureDeviceInput(device: device)
                        let output = AVCaptureAudioDataOutput()
                        output.audioSettings = [AVFormatIDKey: kAudioFormatLinearPCM,
                            AVSampleRateKey: MacFanConstants.sampleRate, AVNumberOfChannelsKey: 1,
                            AVLinearPCMBitDepthKey: 32, AVLinearPCMIsFloatKey: true,
                            AVLinearPCMIsNonInterleaved: false, AVLinearPCMIsBigEndianKey: false]
                        guard self.session.canAddInput(input), self.session.canAddOutput(output) else {
                            throw MacFanError.calibrationFailed("Cannot capture the selected microphone.")
                        }
                        self.session.addInput(input)
                        self.session.addOutput(output)
                        output.setSampleBufferDelegate(self, queue: self.sampleQueue)
                        if let url = recordingURL {
                            let format = AVAudioFormat(standardFormatWithSampleRate: MacFanConstants.sampleRate, channels: 1)!
                            self.file = try AVAudioFile(forWriting: url, settings: format.settings)
                            let timingURL = url.deletingPathExtension().appendingPathExtension("timing.jsonl")
                            guard FileManager.default.createFile(atPath: timingURL.path, contents: nil) else {
                                throw MacFanError.calibrationFailed("Cannot create audio timing log.")
                            }
                            self.timingFile = try FileHandle(forWritingTo: timingURL)
                        }
                    } catch {
                        self.session.commitConfiguration()
                        throw error
                    }
                    self.session.commitConfiguration()
                    let notifications = NotificationCenter.default
                    for name in [AVCaptureSession.wasInterruptedNotification, AVCaptureSession.interruptionEndedNotification] {
                        self.observers.append(notifications.addObserver(forName: name, object: self.session, queue: nil) { [weak self] note in
                            let paused = note.name == AVCaptureSession.wasInterruptedNotification
                            self?.sampleQueue.async { [weak self] in
                                self?.setInterrupted(paused, recording: recordingURL != nil)
                            }
                        })
                    }
                    self.observers.append(notifications.addObserver(forName: AVCaptureSession.runtimeErrorNotification, object: self.session, queue: nil) { [weak self] note in
                        self?.setFailure((note.userInfo?[AVCaptureSessionErrorKey] as? Error) ?? MacFanError.calibrationFailed("Audio capture stopped."))
                    })
                    self.observers.append(NotificationCenter.default.addObserver(forName: .AVCaptureDeviceWasDisconnected, object: device, queue: nil) { [weak self] _ in
                        self?.setFailure(MacFanError.calibrationFailed("Selected microphone disconnected."))
                    })
                    self.session.startRunning()
                    guard self.session.isRunning else { throw MacFanError.calibrationFailed("Microphone capture did not start.") }
                    continuation.resume()
                } catch { continuation.resume(throwing: error) }
            }
        }
    }

    public func stop() async throws {
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            controlQueue.async { [self] in
                self.session.stopRunning()
                for output in self.session.outputs {
                    (output as? AVCaptureAudioDataOutput)?.setSampleBufferDelegate(nil, queue: nil)
                }
                self.observers.forEach(NotificationCenter.default.removeObserver)
                self.observers.removeAll()
                self.sampleQueue.async {
                    do {
                        let recording = self.file != nil
                        self.file = nil
                        try self.timingFile?.close()
                        self.timingFile = nil
                        // A late error invalidates a recording. Monitoring reports
                        // failures via liveWindow and must be free to start over.
                        if recording { _ = try self.measurement() }
                        continuation.resume()
                    } catch { continuation.resume(throwing: error) }
                }
            }
        }
    }

    public func measurement() throws -> AudioMeasurement? {
        lock.lock()
        defer { lock.unlock() }
        if let failure { throw failure }
        return latest
    }

    // The validation metadata and the features must come from the same
    // publication, even when the capture queue resets between callbacks.
    func liveWindow() throws -> (AudioMeasurement, [[Float]])? {
        lock.lock()
        defer { lock.unlock() }
        if let failure { throw MacFanError.audioEngineFailed(failure) }
        guard let latest, let latestFeatures else { return nil }
        return (latest, latestFeatures)
    }

    private func setFailure(_ error: Error) {
        lock.lock()
        if failure == nil { failure = error }
        lock.unlock()
    }

    public func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard !interrupted else { return }
        do {
            guard let description = CMSampleBufferGetFormatDescription(sampleBuffer),
                  let asbd = CMAudioFormatDescriptionGetStreamBasicDescription(description)?.pointee,
                  asbd.mSampleRate == MacFanConstants.sampleRate, asbd.mChannelsPerFrame == 1,
                  asbd.mBitsPerChannel == 32, asbd.mFormatFlags & kAudioFormatFlagIsFloat != 0,
                  let block = CMSampleBufferGetDataBuffer(sampleBuffer),
                  let clock = session.synchronizationClock else {
                throw MacFanError.calibrationFailed("Capture did not supply timestamped 16 kHz mono float PCM.")
            }
            let count = CMSampleBufferGetNumSamples(sampleBuffer)
            guard count > 0, count <= 16000 else { throw MacFanError.calibrationFailed("Invalid audio buffer size.") }
            var samples = [Float](repeating: 0, count: count)
            let status = samples.withUnsafeMutableBytes {
                CMBlockBufferCopyDataBytes(block, atOffset: 0, dataLength: count * MemoryLayout<Float>.size, destination: $0.baseAddress!)
            }
            guard status == kCMBlockBufferNoErr, samples.allSatisfy(\.isFinite) else {
                throw MacFanError.calibrationFailed("Invalid audio samples.")
            }
            let sourceStart = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)
            let hostStart = CMTimeGetSeconds(CMSyncConvertTime(sourceStart, from: clock, to: CMClockGetHostTimeClock()))
            let duration = Double(count) / MacFanConstants.sampleRate
            let hostEnd = hostStart + duration
            let received = CMTimeGetSeconds(CMClockGetTime(CMClockGetHostTimeClock()))
            guard hostStart.isFinite, hostEnd.isFinite else { throw MacFanError.calibrationFailed("Invalid audio clock.") }
            try checkContinuity(hostStart: hostStart, hostEnd: hostEnd, recording: file != nil)
            if let file {
                let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(count))!
                buffer.frameLength = AVAudioFrameCount(count)
                samples.withUnsafeBufferPointer { buffer.floatChannelData![0].update(from: $0.baseAddress!, count: count) }
                try file.write(from: buffer)
            }
            if let timingFile {
                let row = AudioChunkTiming(startFrame: totalFrames, frameCount: count, hostStartTime: hostStart,
                                           sourceStartTime: CMTimeGetSeconds(sourceStart), receivedHostTime: received)
                var data = try JSONEncoder().encode(row)
                data.append(0x0A)
                try timingFile.write(contentsOf: data)
            }
            totalFrames += Int64(count)
            recentSamples.append(contentsOf: samples)
            if recentSamples.count > 16000 { recentSamples.removeFirst(recentSamples.count - 16000) }
            // Process every hop, but only assemble a 40 x 100 matrix for
            // publication. Repeated copies on tiny callbacks add needless heat.
            guard let matrix = extractor.processSamples(samples, publish: received - lastPublish >= 0.25) else { return }
            lastPublish = received
            var sumSquares: Float = 0, peak: Float = 0
            for value in recentSamples {
                sumSquares += value * value
                peak = max(peak, abs(value))
            }
            let power = sumSquares / Float(recentSamples.count)
            let value = AudioMeasurement(hostEndTime: hostEnd, receivedHostTime: received,
                sourceEndTime: CMTimeGetSeconds(sourceStart) + duration, endFrame: totalFrames,
                rmsDBFS: 10 * log10(max(power, 1e-12)), peak: peak,
                mel: matrix.map { $0.reduce(0, +) / Float($0.count) })
            lock.lock()
            latest = value
            latestFeatures = matrix
            lock.unlock()
            onFeatures?(matrix)
        } catch { setFailure(error) }
    }

    // Called on sampleQueue. A recording needs an unbroken timeline. For
    // monitoring, discard the whole window and wait for 100 fresh frames.
    func checkContinuity(hostStart: Double, hostEnd: Double, recording: Bool) throws {
        if let previous = lastHostEnd, abs(hostStart - previous) > 0.1 {
            guard !recording else {
                throw MacFanError.calibrationFailed("Audio stream has a timing gap. Reconnect the microphone and retry.")
            }
            discardWindow()
        }
        lastHostEnd = hostEnd
    }

    func setInterrupted(_ paused: Bool, recording: Bool) {
        guard !recording else {
            setFailure(MacFanError.calibrationFailed("Audio capture was interrupted. Repeat the recording."))
            return
        }
        interrupted = paused
        discardWindow()
    }

    private func discardWindow() {
        lock.lock()
        latest = nil
        latestFeatures = nil
        lock.unlock()
        extractor.reset()
        recentSamples.removeAll(keepingCapacity: true)
        lastHostEnd = nil
        lastPublish = 0
    }
}

private struct AudioChunkTiming: Codable {
    let startFrame: Int64
    let frameCount: Int
    let hostStartTime: Double
    let sourceStartTime: Double
    let receivedHostTime: Double
}

@MainActor
public final class AudioSessionManager {
    private let featureExtractor: AudioFeatureExtractor
    private var capture: MicrophoneCapture?
    private var startedAt: Double?

    public init(featureExtractor: AudioFeatureExtractor) { self.featureExtractor = featureExtractor }

    public func start(onFeatures: @escaping @MainActor ([[Float]]) -> Void) async throws {
        guard capture == nil else {
            throw MacFanError.sensorInterrupted("Microphone capture is already active.")
        }
        guard let builtIn = MicrophoneDevice.available().first(where: \.isBuiltIn) else {
            throw MacFanError.calibrationFailed("Built-in Mac microphone is unavailable.")
        }
        featureExtractor.reset()
        let capture = MicrophoneCapture(extractor: featureExtractor)
        self.capture = capture
        startedAt = nil
        capture.onFeatures = { [weak self, weak capture] matrix in
            Task { @MainActor in
                guard let capture, self?.capture === capture else { return }
                onFeatures(matrix)
            }
        }
        do {
            try await capture.start(deviceID: builtIn.id)
            // Time spent in the system permission prompt is not a capture outage.
            startedAt = CMTimeGetSeconds(CMClockGetTime(CMClockGetHostTimeClock()))
        } catch {
            let startError = error
            self.capture = nil
            do { try await capture.stop() }
            catch { throw MacFanError.calibrationFailed("Audio start: \(startError.localizedDescription). Cleanup: \(error.localizedDescription)") }
            throw startError
        }
    }

    public func stop() async throws {
        let stopping = capture
        capture = nil
        startedAt = nil
        defer { featureExtractor.reset() }
        try await stopping?.stop()
    }

    @discardableResult
    public func validateForInference() throws -> [[Float]] {
        guard let capture, let (value, features) = try capture.liveWindow() else {
            throw MacFanError.sensorInterrupted("Waiting for a full microphone window.")
        }
        try Self.validate(value, now: CMTimeGetSeconds(CMClockGetTime(CMClockGetHostTimeClock())))
        return features
    }

    nonisolated static func validate(_ value: AudioMeasurement, now: Double) throws {
        guard (0..<1).contains(now - value.receivedHostTime), (-0.1..<1).contains(now - value.hostEndTime) else {
            throw MacFanError.sensorInterrupted("Microphone readings are stale.")
        }
        guard value.peak < 0.999 else { throw MacFanError.sensorInterrupted("Microphone audio clipped.") }
        guard value.rmsDBFS > -110 else { throw MacFanError.sensorInterrupted("Microphone audio is silent.") }
        guard value.mel.allSatisfy({ $0.isFinite }) else {
            throw MacFanError.sensorInterrupted("Microphone spectrum is invalid.")
        }
    }

    public func checkHealth() throws {
        guard let capture else { return }
        let now = CMTimeGetSeconds(CMClockGetTime(CMClockGetHostTimeClock()))
        if let (value, _) = try capture.liveWindow() {
            guard now - value.receivedHostTime < 2 else { throw MacFanError.sensorInterrupted("Waiting for the built-in microphone to deliver audio.") }
        } else if let startedAt, now - startedAt > 15 {
            throw MacFanError.sensorInterrupted("Waiting for a full microphone window.")
        }
    }
}
