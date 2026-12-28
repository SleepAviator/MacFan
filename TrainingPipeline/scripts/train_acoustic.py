#!/usr/bin/env python3
"""
Train Acoustic Model for MacFan
Fits fan spectral signatures from calibration data
"""

import argparse
import json
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from macfan.acoustic import fit_fan_signatures, CalibrationData, save_signatures


def load_calibration_session(session_dir: Path):
    """Load calibration session data."""
    session_dir = Path(session_dir)

    with open(session_dir / "metadata.json") as f:
        metadata = json.load(f)

    # Load sensor data
    import pandas as pd
    sensors = pd.read_csv(session_dir / "sensors" / "sensors.csv")

    # Load fan commands
    with open(session_dir / "fan_commands" / "commands.json") as f:
        fan_commands = json.load(f)

    # Load listening test
    listening_test_path = session_dir / "user_feedback" / "listening_test.json"
    listening_test = {}
    if listening_test_path.exists():
        with open(listening_test_path) as f:
            listening_test = json.load(f)

    # Extract audio spectra (placeholder - would load actual audio)
    # For now, return synthetic data structure
    return {
        "metadata": metadata,
        "sensors": sensors,
        "fan_commands": fan_commands,
        "listening_test": listening_test
    }


def train_acoustic_model(data_dir: Path, output_dir: Path):
    """Train acoustic model from calibration sessions."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find all calibration sessions
    sessions = list(Path(data_dir).glob("session_*"))
    if not sessions:
        print(f"No sessions found in {data_dir}")
        return

    print(f"Found {len(sessions)} calibration sessions")

    # For each session, extract spectra and fit signatures
    # This is a simplified version - real implementation would:
    # 1. Load audio files and extract mel spectrograms
    # 2. Align with sensor timestamps
    # 3. Average spectra per speed step per fan
    # 3. Fit spectral signatures using fit_fan_signatures()

    print("NOTE: This is a template. Full implementation requires:")
    print("  - Loading actual audio WAV files")
    print("  - Extracting mel spectrograms using features.py")
    print("  - Aligning audio frames with sensor timestamps")
    print("  - Averaging per speed step")
    print("  - Calling fit_fan_signatures() from acoustic.py")

    # Create placeholder output
    placeholder = {
        "version": 1,
        "fan_signatures": {
            "left": {
                "base_spectrum": np.zeros(40).tolist(),
                "ambient_baseline": np.zeros(40).tolist(),
                "speed_steps": [0.0, 0.25, 0.5, 0.75, 1.0],
                "spectral_templates": np.zeros((5, 40)).tolist(),
                "max_rpm": 6000
            },
            "right": {
                "base_spectrum": np.zeros(40).tolist(),
                "ambient_baseline": np.zeros(40).tolist(),
                "speed_steps": [0.0, 0.25, 0.5, 0.75, 1.0],
                "spectral_templates": np.zeros((5, 40)).tolist(),
                "max_rpm": 6000
            }
        }

    with open(output_dir / "acoustic_signatures.json", "w") as f:
        json.dump(placeholder, f, indent=2)

    print(f"Acoustic model saved to: {output_dir / 'acoustic_signatures.json'}")


def main():
    parser = argparse.ArgumentParser(description="Train MacFan acoustic model")
    parser.add_argument("--data", type=Path, required=True, help="Directory with calibration sessions")
    parser.add_argument("--output", type=Path, required=True, help="Output directory for acoustic model")
    args = parser.parse_args()

    train_acoustic_model(args.data, args.output)


if __name__ == "__main__":
    main()