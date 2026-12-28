#!/usr/bin/env python3
"""
Calibration Data Collection for MacFan
Runs guided fan sweep and records audio + sensor data
"""

import argparse
import json
import time
import soundfile as sf
import numpy as np
from pathlib import Path
from datetime import datetime
import sys
import os

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from macfan.features import AudioConfig, AudioFeatureExtractor


def collect_calibration_session(output_dir: Path, config: AudioConfig = None):
    """Collect a full calibration session with guided fan sweep."""
    config = config or AudioConfig()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create subdirectories
    audio_dir = output_dir / "audio"
    audio_dir.mkdir(exist_ok=True)
    sensors_dir = output_dir / "sensors"
    sensors_dir.mkdir(exist_ok=True)
    fan_commands_dir = output_dir / "fan_commands"
    fan_commands_dir.mkdir(exist_ok=True)
    user_feedback_dir = output_dir / "user_feedback"
    user_feedback_dir.mkdir(exist_ok=True)

    # Session metadata
    session_id = output_dir.name
    metadata = {
        "session_id": session_id,
        "timestamp": datetime.now().isoformat(),
        "mac_model": "MacBookPro14,1 (M1 Max 2021)",
        "config": {
            "sample_rate": config.sample_rate,
            "fft_size": config.fft_size,
            "hop_size": config.hop_size,
            "mel_bands": config.mel_bands,
            "frame_count": config.frame_count,
        },
        "sweep_steps": [0.0, 0.25, 0.5, 0.75, 1.0],
        "step_duration": 30.0,
        "silence_duration": 30.0,
    }

    with open(output_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Starting calibration session: {session_id}")
    print(f"Output directory: {output_dir}")

    # This is a template - actual implementation would:
    # 1. Record 30s ambient silence
    # 2. Sweep left fan: 0%, 25%, 50%, 75%, 100% (30s each)
    # 3. Sweep right fan: same
    # 4. Sweep both fans: 25%, 50%, 75%, 100% (30s each)
    # 5. Run listening test

    # For now, create placeholder structure
    print("NOTE: This is a template. Actual implementation requires:")
    print("  - Audio recording via AVAudioEngine (macOS only)")
    print("  - SMC fan control via IOKit (requires root/helper)")
    print("  - Sensor reading via SMC")
    print("  - User interaction for listening test")

    # Create placeholder files to show structure
    sweep_steps = [0.0, 0.25, 0.5, 0.75, 1.0]
    for fan in ["left_fan", "right_fan", "both_fans"]:
        for step in sweep_steps:
            if fan == "both_fans" and step == 0.0:
                continue
            step_name = f"{fan}_{int(step*100):03d}"
            wav_path = audio_dir / f"{step_name}.wav"
            # Create empty placeholder WAV
            sf.write(wav_path, np.zeros(config.sample_rate, dtype=np.float32), config.sample_rate)

    # Ambient
    sf.write(audio_dir / "ambient_001.wav", np.zeros(config.sample_rate, dtype=np.float32), config.sample_rate)

    # Sensor CSV placeholder
    import pandas as pd
    sensor_data = pd.DataFrame(columns=[
        "timestamp",
        "temp_cpu", "temp_gpu", "temp_proximity",
        "temp_core0", "temp_core1", "temp_core2", "temp_core3",
        "temp_core4", "temp_core5", "temp_core6", "temp_core7",
        "rpm_left", "rpm_right", "target_left", "target_right"
    ])
    sensor_data.to_csv(sensors_dir / "sensors.csv", index=False)

    # Fan commands placeholder
    fan_commands = {}
    for i, step in enumerate(sweep_steps):
        fan_commands[f"step_{i}"] = {
            "left_fan": step if i > 0 else 0.0,
            "right_fan": step if i > 0 else 0.0,
            "duration": 30.0
        }
    with open(fan_commands_dir / "commands.json", "w") as f:
        json.dump(fan_commands, f, indent=2)

    # Listening test placeholder
    listening_test = {
        "jnd_threshold": None,
        "too_loud_threshold": None,
        "notes": "User marks 'first noticeable' and 'too loud' during playback"
    }
    with open(user_feedback_dir / "listening_test.json", "w") as f:
        json.dump(listening_test, f, indent=2)

    print(f"\nCalibration session structure created at: {output_dir}")
    print("Run this on your M1 Max MacBook Pro with actual hardware access.")


def main():
    parser = argparse.ArgumentParser(description="Collect MacFan calibration data")
    parser.add_argument("--output", type=Path, required=True, help="Output directory for session data")
    parser.add_argument("--sample-rate", type=int, default=16000, help="Audio sample rate")
    args = parser.parse_args()

    config = AudioConfig(sample_rate=args.sample_rate)
    collect_calibration_session(args.output, config)


if __name__ == "__main__":
    main()