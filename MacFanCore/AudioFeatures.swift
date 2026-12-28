import Foundation
import Accelerate
import AVFAudio
import CoreML

// MARK: - Streaming audio features (synchronized across capture and inference)

public final class AudioFeatureExtractor: @unchecked Sendable {
    private let lock = NSLock()
    private var pending: [Float] = []
    // Configuration
    private let sampleRate: Double
    private let fftSize: Int
    private let hopSize: Int
    private let melBandCount: Int
    private let frameCount: Int

    // FFT setup
    private let fftSetup: vDSP_DFT_Setup
    private var realIn: [Float]
    private var imagIn: [Float]
    private var realOut: [Float]
    private var imagOut: [Float]

    // Window function (Hann)
    private let window: [Float]

    // Mel filterbank
    private let melFilterbank: [[Float]]
    private let melFilterbankFlat: [Float]
    private let melFilterbankStride: Int

    // Log-energy stabilization
    private let logFloor: Float = -100.0

    // Ring buffer for 1 second of frames
    private var frameBuffer: [[Float]]
    private var bufferIndex: Int = 0
    private var bufferFull: Bool = false

    public init(
        sampleRate: Double = MacFanConstants.sampleRate,
        fftSize: Int = MacFanConstants.fftSize,
        hopSize: Int = MacFanConstants.hopSize,
        melBandCount: Int = MacFanConstants.melBandCount,
        frameCount: Int = MacFanConstants.frameCount
    ) {
        self.sampleRate = sampleRate
        self.fftSize = fftSize
        self.hopSize = hopSize
        self.melBandCount = melBandCount
        self.frameCount = frameCount

        // FFT setup
        guard let setup = vDSP_DFT_zop_CreateSetup(nil, vDSP_Length(fftSize), vDSP_DFT_Direction.FORWARD) else {
            fatalError("Failed to create FFT setup")
        }
        self.fftSetup = setup

        self.realIn = [Float](repeating: 0, count: fftSize)
        self.imagIn = [Float](repeating: 0, count: fftSize)
        self.realOut = [Float](repeating: 0, count: fftSize)
        self.imagOut = [Float](repeating: 0, count: fftSize)

        // Hann window
        self.window = (0..<fftSize).map { i in
            0.5 * (1.0 - cos(2.0 * Float.pi * Float(i) / Float(fftSize)))
        }

        // Mel filterbank
        let (filterbank, flat, stride) = Self.createMelFilterbank(
            sampleRate: sampleRate,
            fftSize: fftSize,
            melBandCount: melBandCount
        )
        self.melFilterbank = filterbank
        self.melFilterbankFlat = flat
        self.melFilterbankStride = stride

        // Frame buffer
        self.frameBuffer = Array(repeating: Array(repeating: 0, count: melBandCount), count: frameCount)
    }

    deinit {
        vDSP_DFT_DestroySetup(fftSetup)
    }

    // MARK: - Public API

    /// Process a new audio buffer and return the current 1-second feature matrix (40 x 100)
    public func processBuffer(_ buffer: AVAudioPCMBuffer) -> [[Float]]? {
        guard let channelData = buffer.floatChannelData?[0] else { return nil }
        return processSamples(Array(UnsafeBufferPointer(start: channelData, count: Int(buffer.frameLength))))
    }

    /// Retain overlap across callbacks; never read beyond a complete FFT window.
    public func processSamples(_ samples: [Float], publish: Bool = true) -> [[Float]]? {
        lock.lock()
        defer { lock.unlock() }
        pending.append(contentsOf: samples)
        var offset = 0
        let bins = fftSize / 2 + 1
        while offset + fftSize <= pending.count {
            for i in 0..<fftSize { realIn[i] = pending[offset + i] * window[i] }
            vDSP_DFT_Execute(fftSetup, &realIn, &imagIn, &realOut, &imagOut)
            let power = (0..<bins).map { realOut[$0] * realOut[$0] + imagOut[$0] * imagOut[$0] }
            var energies = [Float](repeating: 0, count: melBandCount)
            vDSP_mmul(melFilterbankFlat, 1, power, 1, &energies, 1,
                      vDSP_Length(melBandCount), 1, vDSP_Length(bins))
            frameBuffer[bufferIndex] = energies.map { max(logFloor, log(max($0, exp(logFloor)))) }
            bufferIndex = (bufferIndex + 1) % frameCount
            if bufferIndex == 0 { bufferFull = true }
            offset += hopSize
        }
        if offset > 0 { pending.removeFirst(offset) }
        return publish && bufferFull ? featureMatrixUnlocked() : nil
    }

    /// Get current feature matrix as (40, 100) - mel bands x time frames
    public func getFeatureMatrix() -> [[Float]] {
        lock.lock()
        defer { lock.unlock() }
        return featureMatrixUnlocked()
    }

    private func featureMatrixUnlocked() -> [[Float]] {
        var matrix = [[Float]](repeating: Array(repeating: 0, count: frameCount), count: melBandCount)

        if bufferFull {
            // Buffer is full, read from current index (oldest first)
            for t in 0..<frameCount {
                let idx = (bufferIndex + t) % frameCount
                for m in 0..<melBandCount {
                    matrix[m][t] = frameBuffer[idx][m]
                }
            }
        } else {
            // Buffer not full, pad with zeros at the beginning
            let validFrames = bufferIndex
            for t in 0..<validFrames {
                for m in 0..<melBandCount {
                    matrix[m][frameCount - validFrames + t] = frameBuffer[t][m]
                }
            }
        }

        return matrix
    }

    /// Reset the feature extractor state
    public func reset() {
        lock.lock()
        defer { lock.unlock() }
        pending.removeAll(keepingCapacity: true)
        bufferIndex = 0
        bufferFull = false
        frameBuffer = Array(repeating: Array(repeating: 0, count: melBandCount), count: frameCount)
    }

    // MARK: - Mel Filterbank Creation

    private static func createMelFilterbank(sampleRate: Double, fftSize: Int, melBandCount: Int) -> ([[Float]], [Float], Int) {
        let nyquist = sampleRate / 2.0
        let melMin = Self.hzToMel(0)
        let melMax = Self.hzToMel(nyquist)

        // Mel center frequencies
        let melPoints = (0..<melBandCount + 2).map { i in
            melMin + (melMax - melMin) * Double(i) / Double(melBandCount + 1)
        }
        let hzPoints = melPoints.map(Self.melToHz)
        var filterbank = [[Float]](repeating: Array(repeating: 0, count: fftSize / 2 + 1), count: melBandCount)
        // Slaney mel scale and area normalization, matching the Python training extractor.
        for m in 0..<melBandCount {
            let left = hzPoints[m], center = hzPoints[m + 1], right = hzPoints[m + 2]
            for k in 0...fftSize / 2 {
                let hz = Double(k) * sampleRate / Double(fftSize)
                let weight = max(0, min((hz - left) / (center - left), (right - hz) / (right - center)))
                filterbank[m][k] = Float(weight * 2 / (right - left))
            }
        }

        // Flatten for vDSP_mmul (column-major: melBandCount x (fftSize/2+1))
        let flat = filterbank.flatMap { $0 }
        return (filterbank, flat, fftSize / 2 + 1)
    }

    private static func hzToMel(_ hz: Double) -> Double {
        hz < 1000 ? hz / (200.0 / 3) : 15 + log(hz / 1000) / (log(6.4) / 27)
    }

    private static func melToHz(_ mel: Double) -> Double {
        mel < 15 ? mel * (200.0 / 3) : 1000 * exp((mel - 15) * (log(6.4) / 27))
    }
}

// MARK: - MLMultiArray Conversion (standalone function)

public func makeMLMultiArray(
    from matrix: [[Float]],
    melBandCount: Int = MacFanConstants.melBandCount,
    frameCount: Int = MacFanConstants.frameCount
) throws -> MLMultiArray {
    let shape = [1, melBandCount, frameCount] as [NSNumber]
    let array = try MLMultiArray(shape: shape, dataType: .float16)

    let ptr = array.dataPointer.bindMemory(to: Float16.self, capacity: melBandCount * frameCount)
    for m in 0..<melBandCount {
        for t in 0..<frameCount {
            ptr[m * frameCount + t] = Float16(matrix[m][t])
        }
    }
    return array
}

