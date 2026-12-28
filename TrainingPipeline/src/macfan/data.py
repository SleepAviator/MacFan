"""
Data Loading and Preprocessing for MacFan Training Pipeline
"""

import numpy as np
import pandas as pd
import json
import soundfile as sf
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from torch.utils.data import Dataset, DataLoader
import torch


@dataclass
class CalibrationSession:
    """Parsed calibration session data"""
    session_id: str
    metadata: Dict
    audio_files: Dict[str, Path]  # step_name -> path
    sensors: pd.DataFrame         # Timestamp, temps, RPM
    fan_commands: Dict            # Commands per step
    listening_test: Dict          # User feedback


@dataclass
class DevelopmentSession:
    """Parsed development session data"""
    session_id: str
    metadata: Dict
    audio_path: Path              # Continuous audio
    sensors: pd.DataFrame         # 1Hz sensor data
    workload: Dict                # CPU/GPU load info
    comfort_ratings: pd.DataFrame # Periodic comfort scores
    environment: Dict             # Room conditions


def load_calibration_session(session_dir: Path) -> CalibrationSession:
    """Load a calibration session from disk"""
    session_dir = Path(session_dir)

    # Metadata
    with open(session_dir / "metadata.json") as f:
        metadata = json.load(f)

    # Audio files
    audio_dir = session_dir / "audio"
    audio_files = {}
    for wav_file in audio_dir.glob("*.wav"):
        step_name = wav_file.stem
        audio_files[step_name] = wav_file

    # Sensors
    sensors = pd.read_csv(session_dir / "sensors" / "sensors.csv")

    # Fan commands
    with open(session_dir / "fan_commands" / "commands.json") as f:
        fan_commands = json.load(f)

    # Listening test
    listening_path = session_dir / "user_feedback" / "listening_test.json"
    listening_test = {}
    if listening_path.exists():
        with open(listening_path) as f:
            listening_test = json.load(f)

    return CalibrationSession(
        session_id=session_dir.name,
        metadata=metadata,
        audio_files=audio_files,
        sensors=sensors,
        fan_commands=fan_commands,
        listening_test=listening_test
    )


def load_development_session(session_dir: Path) -> DevelopmentSession:
    """Load a development session from disk"""
    session_dir = Path(session_dir)

    with open(session_dir / "metadata.json") as f:
        metadata = json.load(f)

    audio_dir = session_dir / "audio"
    audio_files = list(audio_dir.glob("*.wav"))
    audio_path = audio_files[0] if audio_files else None

    sensors = pd.read_csv(session_dir / "sensors" / "sensors.csv")

    workload_path = session_dir / "workload" / "workload.json"
    workload = {}
    if workload_path.exists():
        with open(workload_path) as f:
            workload = json.load(f)

    comfort_path = session_dir / "comfort_ratings" / "ratings.json"
    comfort_ratings = pd.DataFrame()
    if comfort_path.exists():
        comfort_ratings = pd.read_json(comfort_path)

    env_path = session_dir / "environment" / "env.json"
    environment = {}
    if env_path.exists():
        with open(env_path) as f:
            environment = json.load(f)

    return DevelopmentSession(
        session_id=session_dir.name,
        metadata=metadata,
        audio_path=audio_path,
        sensors=sensors,
        workload=workload,
        comfort_ratings=comfort_ratings,
        environment=environment
    )


def load_development_sessions(data_dir: Path) -> List[DevelopmentSession]:
    """Load all development sessions from a directory"""
    sessions = []
    for session_dir in sorted(Path(data_dir).glob("session_*")):
        if session_dir.is_dir():
            try:
                sessions.append(load_development_session(session_dir))
            except Exception as e:
                print(f"Failed to load {session_dir}: {e}")
    return sessions


def extract_calibration_features(
    session: CalibrationSession,
    feature_extractor,  # AudioFeatureExtractor
    config
) -> Dict:
    """
    Extract acoustic features from calibration session audio.
    Returns per-step average spectra for each fan.
    """
    from .features import extract_mel_spectrogram_fixed_frames

    results = {
        "left_fan": {"spectra": [], "speeds": []},
        "right_fan": {"spectra": [], "speeds": []},
        "both_fans": {"spectra": [], "speeds": []},
        "ambient": []
    }

    speed_map = {
        "ambient": 0.0,
        "left_fan_000": 0.0, "left_fan_025": 0.25, "left_fan_050": 0.5,
        "left_fan_075": 0.75, "left_fan_100": 1.0,
        "right_fan_000": 0.0, "right_fan_025": 0.25, "right_fan_050": 0.5,
        "right_fan_075": 0.75, "right_fan_100": 1.0,
        "both_fans_025": 0.25, "both_fans_050": 0.5,
        "both_fans_075": 0.75, "both_fans_100": 1.0
    }

    for step_name, audio_path in session.audio_files.items():
        audio, sr = sf.read(audio_path)
        if sr != config.sample_rate:
            # Resample if needed
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=config.sample_rate)

        # Extract mel spectrogram
        mel = extract_mel_spectrogram_fixed_frames(audio, config)
        # Average over time
        avg_spectrum = mel.mean(axis=1)

        # Categorize
        if step_name.startswith("ambient"):
            results["ambient"].append(avg_spectrum)
        elif step_name.startswith("left_fan"):
            speed = speed_map.get(step_name, 0)
            results["left_fan"]["spectra"].append(avg_spectrum)
            results["left_fan"]["speeds"].append(speed)
        elif step_name.startswith("right_fan"):
            speed = speed_map.get(step_name, 0)
            results["right_fan"]["spectra"].append(avg_spectrum)
            results["right_fan"]["speeds"].append(speed)
        elif step_name.startswith("both_fans"):
            speed = speed_map.get(step_name, 0)
            results["both_fans"]["spectra"].append(avg_spectrum)
            results["both_fans"]["speeds"].append(speed)

    # Convert to arrays
    for key in results:
        if key != "ambient":
            if results[key]["spectra"]:
                results[key]["spectra"] = np.array(results[key]["spectra"])
                results[key]["speeds"] = np.array(results[key]["speeds"])
            else:
                results[key]["spectra"] = np.array([])
                results[key]["speeds"] = np.array([])
        else:
            if results[key]:
                results[key] = np.array(results[key])
            else:
                results[key] = np.array([])

    return results


def prepare_development_session_for_training(
    session: DevelopmentSession,
    feature_extractor,
    config,
    calibration_profile: Dict
) -> Dict:
    """
    Prepare a development session for training.
    Returns dict with aligned sensor data, audio features, and calibration.
    """
    from .features import extract_mel_spectrogram

    # Load continuous audio
    audio, sr = sf.read(session.audio_path)
    if sr != config.sample_rate:
        import librosa
        audio = librosa.resample(audio, orig_sr=sr, target_sr=config.sample_rate)

    # Extract full mel spectrogram
    mel_full = extract_mel_spectrogram(audio, config)  # (40, frames)

    # Align with 1Hz sensor data
    # Sensor data has timestamps, audio is at fixed rate
    sensor_times = session.sensors['timestamp'].values
    audio_duration = len(audio) / config.sample_rate
    audio_times = np.linspace(0, audio_duration, mel_full.shape[1])

    # For each sensor timestamp, extract 1-second audio window (100 frames)
    N = len(sensor_times)
    mic_features = np.zeros((N, config.mel_bands, config.frame_count), dtype=np.float32)

    hop_samples = config.hop_size
    frames_per_second = config.sample_rate // hop_samples  # ~100

    for i, t in enumerate(sensor_times):
        # Find corresponding audio frame index
        frame_idx = int(t * frames_per_second)
        start_frame = frame_idx - config.frame_count
        end_frame = frame_idx

        if start_frame >= 0 and end_frame <= mel_full.shape[1]:
            mic_features[i] = mel_full[:, start_frame:end_frame]
        else:
            # Pad or truncate
            if end_frame <= mel_full.shape[1]:
                # Beginning of recording - pad left
                valid = mel_full[:, :end_frame]
                pad_width = config.frame_count - valid.shape[1]
                mic_features[i] = np.pad(valid, ((0, 0), (pad_width, 0)), mode='constant', constant_values=config.log_floor)
            else:
                # End of recording or overflow - use what we have
                valid_start = max(0, mel_full.shape[1] - config.frame_count)
                valid = mel_full[:, valid_start:]
                if valid.shape[1] < config.frame_count:
                    pad_width = config.frame_count - valid.shape[1]
                    valid = np.pad(valid, ((0, 0), (0, pad_width)), mode='constant', constant_values=config.log_floor)
                mic_features[i] = valid[:, -config.frame_count:]

    # Prepare sensor arrays
    temp_cols = [c for c in session.sensors.columns if c.startswith('temp_')]
    rpm_cols = [c for c in session.sensors.columns if c.startswith('rpm_')]
    target_cols = [c for c in session.sensors.columns if c.startswith('target_')]

    temperatures = session.sensors[temp_cols].values.astype(np.float32)  # (N, 12)
    fan_rpms = session.sensors[rpm_cols].values.astype(np.float32)       # (N, 2)
    fan_targets = session.sensors[target_cols].values.astype(np.float32) # (N, 2)

    # Calibration matrix
    cal_matrix = np.array(calibration_profile['calibration_matrix'], dtype=np.float32)  # (2, 40)

    return {
        "id": session.session_id,
        "timestamps": sensor_times,
        "temperatures": temperatures,
        "fan_rpms": fan_rpms,
        "fan_targets": fan_targets,
        "mic_features": mic_features,
        "calibration": cal_matrix,
        "comfort_ratings": session.comfort_ratings,
        "workload": session.workload,
        "environment": session.environment
    }


class MacFanDataset(Dataset):
    """PyTorch Dataset for MacFan policy training"""

    def __init__(
        self,
        examples: List[Dict],
        normalize_stats: Optional[Dict] = None,
        augment: bool = False
    ):
        self.examples = examples
        self.normalize_stats = normalize_stats
        self.augment = augment

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]

        # Inputs
        mic_features = torch.from_numpy(ex["mic_features"]).float()  # (40, 100)
        temp_history = torch.from_numpy(ex["temp_history"]).float()  # (12, 60)
        rpm_history = torch.from_numpy(ex["rpm_history"]).float()    # (2, 60)
        prev_commands = torch.from_numpy(ex["prev_commands"]).float() # (2, 10)
        calibration = torch.from_numpy(ex["calibration"]).float()     # (2, 40)

        # Targets
        target_fan = torch.from_numpy(ex["target_fan_speeds"]).float()      # (2,)
        target_ambient = torch.from_numpy(ex["target_ambient"]).float()     # (40,)
        target_contrib = torch.from_numpy(ex["target_fan_contrib"]).float() # (2, 40)
        target_uncert = torch.from_numpy(ex["target_uncertainty"]).float()  # (2,)

        # Apply normalization if stats provided
        if self.normalize_stats:
            mic_features = (mic_features - self.normalize_stats['mic_mean'][:, None]) / self.normalize_stats['mic_std'][:, None]
            temp_history = (temp_history - self.normalize_stats['temp_mean'][:, None]) / self.normalize_stats['temp_std'][:, None]
            rpm_history = (rpm_history - self.normalize_stats['rpm_mean'][:, None]) / self.normalize_stats['rpm_std'][:, None]

        # Data augmentation
        if self.augment:
            # Add small noise to mic features
            mic_features += torch.randn_like(mic_features) * 0.01
            # Time shift (roll)
            shift = np.random.randint(-5, 5)
            if shift != 0:
                mic_features = torch.roll(mic_features, shift, dims=1)
                temp_history = torch.roll(temp_history, shift, dims=1)
                rpm_history = torch.roll(rpm_history, shift, dims=1)

        return {
            "mic_features": mic_features.unsqueeze(0),      # (1, 40, 100)
            "temp_history": temp_history.unsqueeze(0),      # (1, 12, 60)
            "rpm_history": rpm_history.unsqueeze(0),        # (1, 2, 60)
            "prev_commands": prev_commands.unsqueeze(0),    # (1, 2, 10)
            "calibration": calibration.unsqueeze(0),        # (1, 2, 40)
            "target_fan_speeds": target_fan,
            "target_ambient": target_ambient,
            "target_fan_contrib": target_contrib,
            "target_uncertainty": target_uncert
        }


def create_dataloaders(
    train_examples: List[Dict],
    val_examples: List[Dict],
    batch_size: int = 32,
    num_workers: int = 4,
    normalize_stats: Optional[Dict] = None
) -> Tuple[DataLoader, DataLoader]:
    """Create train and validation dataloaders"""

    train_dataset = MacFanDataset(train_examples, normalize_stats, augment=True)
    val_dataset = MacFanDataset(val_examples, normalize_stats, augment=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader


def compute_normalization_stats(examples: List[Dict]) -> Dict:
    """Compute mean/std for input normalization across training examples"""
    all_mic = np.concatenate([ex["mic_features"].reshape(-1) for ex in examples])
    all_temp = np.concatenate([ex["temp_history"].reshape(-1) for ex in examples])
    all_rpm = np.concatenate([ex["rpm_history"].reshape(-1) for ex in examples])

    # Reshape to per-channel stats
    # mic_features: (N, 40, 100) -> compute per mel band
    mic_stack = np.stack([ex["mic_features"] for ex in examples])  # (N, 40, 100)
    temp_stack = np.stack([ex["temp_history"] for ex in examples])  # (N, 12, 60)
    rpm_stack = np.stack([ex["rpm_history"] for ex in examples])    # (N, 2, 60)

    return {
        "mic_mean": mic_stack.mean(axis=(0, 2)),     # (40,)
        "mic_std": mic_stack.std(axis=(0, 2)) + 1e-8,
        "temp_mean": temp_stack.mean(axis=(0, 2)),   # (12,)
        "temp_std": temp_stack.std(axis=(0, 2)) + 1e-8,
        "rpm_mean": rpm_stack.mean(axis=(0, 2)),     # (2,)
        "rpm_std": rpm_stack.std(axis=(0, 2)) + 1e-8
    }


def split_sessions_by_session(
    sessions: List[Dict],
    val_ratio: float = 0.2,
    test_ratio: float = 0.1,
    seed: int = 42
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """
    Split examples by session to prevent data leakage.
    All examples from the same session go to the same split.
    """
    np.random.seed(seed)

    # Group by session
    session_groups = {}
    for ex in sessions:
        sid = ex.get("session_id", "unknown")
        if sid not in session_groups:
            session_groups[sid] = []
        session_groups[sid].append(ex)

    session_ids = list(session_groups.keys())
    np.random.shuffle(session_ids)

    n_total = len(session_ids)
    n_test = int(n_total * test_ratio)
    n_val = int(n_total * val_ratio)
    n_train = n_total - n_val - n_test

    train_ids = session_ids[:n_train]
    val_ids = session_ids[n_train:n_train + n_val]
    test_ids = session_ids[n_train + n_val:]

    train_examples = []
    val_examples = []
    test_examples = []

    for sid in train_ids:
        train_examples.extend(session_groups[sid])
    for sid in val_ids:
        val_examples.extend(session_groups[sid])
    for sid in test_ids:
        test_examples.extend(session_groups[sid])

    print(f"Split: train={len(train_examples)} ({n_train} sessions), "
          f"val={len(val_examples)} ({n_val} sessions), "
          f"test={len(test_examples)} ({n_test} sessions)")

    return train_examples, val_examples, test_examples