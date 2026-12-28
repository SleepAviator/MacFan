"""
Audio Feature Extraction for MacFan - Matches Swift AudioFeatureExtractor
"""

import numpy as np
import librosa
import scipy.signal
from typing import Optional, Tuple
from dataclasses import dataclass


@dataclass
class AudioConfig:
    """Audio processing configuration - must match Swift"""
    sample_rate: int = 16000
    fft_size: int = 512
    hop_size: int = 160          # 10ms at 16kHz
    mel_bands: int = 40
    frame_count: int = 100       # 1 second of frames
    fmin: float = 0.0
    fmax: float = 8000.0
    log_floor: float = -100.0


class AudioFeatureExtractor:
    """
    Real-time mel spectrogram extractor matching Swift implementation.
    Uses librosa for offline processing, but designed to match the
    Accelerate/vDSP-based Swift version.
    """

    def __init__(self, config: Optional[AudioConfig] = None):
        self.config = config or AudioConfig()
        self._mel_filterbank = None
        self._window = None
        self._frame_buffer = None
        self._buffer_index = 0
        self._buffer_full = False
        self._initialize()

    def _initialize(self):
        """Pre-compute filterbank and window"""
        # Hann window
        self._window = scipy.signal.windows.hann(self.config.fft_size, sym=False)

        # Mel filterbank (Slaney-style normalization)
        self._mel_filterbank = librosa.filters.mel(
            sr=self.config.sample_rate,
            n_fft=self.config.fft_size,
            n_mels=self.config.mel_bands,
            fmin=self.config.fmin,
            fmax=self.config.fmax,
            htk=False,
            norm="slaney"
        )  # Shape: (mel_bands, fft_size//2 + 1)

        # Frame buffer for 1 second
        self._frame_buffer = np.zeros(
            (self.config.frame_count, self.config.mel_bands),
            dtype=np.float32
        )

    def process_frame(self, audio_frame: np.ndarray) -> np.ndarray:
        """
        Process a single audio frame (hop_size samples).
        Returns mel energies for this frame (mel_bands,).
        """
        # Ensure correct length
        if len(audio_frame) < self.config.fft_size:
            audio_frame = np.pad(audio_frame, (0, self.config.fft_size - len(audio_frame)))
        elif len(audio_frame) > self.config.fft_size:
            audio_frame = audio_frame[:self.config.fft_size]

        # Apply window
        windowed = audio_frame * self._window

        # FFT
        fft_result = np.fft.rfft(windowed, n=self.config.fft_size)
        magnitude = np.abs(fft_result) ** 2  # Power spectrum

        # Mel filterbank
        mel_energies = np.dot(self._mel_filterbank, magnitude)

        # Log with floor
        log_energies = np.log(np.maximum(mel_energies, np.exp(self.config.log_floor)))

        return log_energies.astype(np.float32)

    def process_buffer(self, audio: np.ndarray) -> Optional[np.ndarray]:
        """
        Process a buffer of audio, updating internal ring buffer.
        Returns feature matrix (mel_bands, frame_count) when buffer is full.
        """
        # Process in hop-sized chunks
        num_frames = (len(audio) - self.config.fft_size) // self.config.hop_size + 1

        for i in range(num_frames):
            start = i * self.config.hop_size
            end = start + self.config.fft_size
            frame = audio[start:end]

            if len(frame) < self.config.fft_size:
                break

            mel_frame = self.process_frame(frame)

            # Store in ring buffer
            self._frame_buffer[self._buffer_index] = mel_frame
            self._buffer_index = (self._buffer_index + 1) % self.config.frame_count
            if self._buffer_index == 0:
                self._buffer_full = True

        if self._buffer_full:
            return self.get_feature_matrix()
        return None

    def get_feature_matrix(self) -> np.ndarray:
        """
        Get current feature matrix as (mel_bands, frame_count).
        Oldest frames first (chronological order).
        """
        if self._buffer_full:
            # Rotate so oldest is at index 0
            matrix = np.roll(self._frame_buffer, -self._buffer_index, axis=0)
        else:
            # Not full - pad with zeros at the beginning (left side)
            matrix = np.zeros((self.config.frame_count, self.config.mel_bands), dtype=np.float32)
            valid_frames = self._buffer_index
            if valid_frames > 0:
                matrix[-valid_frames:] = self._frame_buffer[:valid_frames]

        return matrix.T  # (mel_bands, frame_count)

    def reset(self):
        """Reset internal state"""
        self._frame_buffer.fill(0)
        self._buffer_index = 0
        self._buffer_full = False

    @property
    def is_ready(self) -> bool:
        return self._buffer_full


def extract_mel_spectrogram(
    audio: np.ndarray,
    config: Optional[AudioConfig] = None
) -> np.ndarray:
    """
    Offline extraction of mel spectrogram from full audio array.
    Returns (mel_bands, frames) matrix.
    """
    config = config or AudioConfig()

    # STFT
    stft = librosa.stft(
        audio,
        n_fft=config.fft_size,
        hop_length=config.hop_size,
        win_length=config.fft_size,
        window="hann",
        center=True,
        pad_mode="reflect"
    )

    # Power spectrogram
    power = np.abs(stft) ** 2

    # Mel filterbank
    mel_filterbank = librosa.filters.mel(
        sr=config.sample_rate,
        n_fft=config.fft_size,
        n_mels=config.mel_bands,
        fmin=config.fmin,
        fmax=config.fmax,
        htk=False,
        norm="slaney"
    )

    mel_spectrogram = np.dot(mel_filterbank, power)

    # Log with floor
    log_mel = np.log(np.maximum(mel_spectrogram, np.exp(config.log_floor)))

    return log_mel.astype(np.float32)


def extract_mel_spectrogram_fixed_frames(
    audio: np.ndarray,
    config: Optional[AudioConfig] = None,
    target_frames: int = 100
) -> np.ndarray:
    """
    Extract mel spectrogram and ensure exactly target_frames.
    Pads or truncates as needed.
    """
    mel = extract_mel_spectrogram(audio, config)

    if mel.shape[1] < target_frames:
        # Pad on the right (future)
        pad_width = target_frames - mel.shape[1]
        mel = np.pad(mel, ((0, 0), (0, pad_width)), mode="constant", constant_values=config.log_floor)
    elif mel.shape[1] > target_frames:
        # Truncate from the right (keep most recent)
        mel = mel[:, -target_frames:]

    return mel


# Test function
def test_audio_features():
    """Test feature extraction with synthetic audio"""
    config = AudioConfig()
    extractor = AudioFeatureExtractor(config)

    # Generate 1 second of white noise
    np.random.seed(42)
    audio = np.random.randn(config.sample_rate).astype(np.float32)

    # Process in chunks
    chunk_size = config.hop_size * 10  # 10 frames at a time
    for i in range(0, len(audio), chunk_size):
        chunk = audio[i:i+chunk_size]
        result = extractor.process_buffer(chunk)

    # Should be ready after ~1 second
    assert extractor.is_ready

    matrix = extractor.get_feature_matrix()
    assert matrix.shape == (config.mel_bands, config.frame_count)
    print(f"Feature matrix shape: {matrix.shape}")
    print(f"Value range: [{matrix.min():.2f}, {matrix.max():.2f}]")

    # Test offline extraction
    mel_offline = extract_mel_spectrogram_fixed_frames(audio, config)
    assert mel_offline.shape == (config.mel_bands, config.frame_count)
    print(f"Offline matrix shape: {mel_offline.shape}")

    print("Audio feature tests passed!")


if __name__ == "__main__":
    test_audio_features()