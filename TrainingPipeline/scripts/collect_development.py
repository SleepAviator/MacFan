#!/usr/bin/env python3
"""
Development Session Data Collection for MacFan
Records continuous sensor data, audio, and comfort ratings during workloads
"""

import argparse
import json
import time
import soundfile as sf
import numpy as np
from pathlib import Path
from datetime import datetime
import sys
import threading
import queue

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from macfan.features import AudioConfig


def collect_development_session(output_dir: Path, duration: float = 3600, config: AudioConfig = None):
    """Collect a development session with continuous recording."""
    config = config or AudioConfig()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create subdirectories
    audio_dir = output_dir / "audio"
    audio_dir.mkdir(exist_ok=True)
    sensors_dir = output_dir / "sensors"
    sensors_dir.mkdir(exist_ok=True)
    workload_dir = output_dir / "workload"
    workload_dir.mkdir(exist_ok=True)
    comfort_dir = output_dir / "comfort_ratings"
    comfort_dir.mkdir(exist_ok=True)
    env_dir = output_dir / "environment"
    env_dir.mkdir(exist_ok=True)

    # Session metadata
    session_id = output_dir.name
    metadata = {
        "session_id": session_id,
        "timestamp": datetime.now().isoformat(),
        "mac_model": "MacBookPro14,1 (M1 Max 2021)",
        "duration_seconds": duration,
        "config": {
            "sample_rate": config.sample_rate,
            "fft_size": config.fft_size,
            "hop_size": config.hop_size,
            "mel_bands": config.mel_bands,
            "frame_count": config.frame_count,
        }
    }

    with open(output_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Starting development session: {session_id}")
    print(f"Duration: {duration}s ({duration/60:.1f} minutes)")
    print(f"Output directory: {output_dir}")

    # This is a template - actual implementation would:
    # 1. Continuous audio recording to WAV
    # 2. 1Hz sensor polling (temps, RPM, targets)
    # 3. Periodic workload logging (CPU/GPU %, power)
    # 4. Periodic comfort ratings (user input or scheduled)
    # 5. Environment logging (room temp, humidity, notes)

    print("\nNOTE: This is a template. Actual implementation requires:")
    print("  - Continuous audio recording via AVAudioEngine")
    print("  - 1Hz SMC sensor polling")
    print("  - Workload monitoring (powermetrics, Intel Power Gadget)")
    print("  - Comfort rating UI or scheduled prompts")
    print("  - Environment logging")

    # Create placeholder files
    # Audio placeholder (1 hour = 3600s * 16000 samples = 57.6M samples - too large for placeholder)
    # Just create a short placeholder
    sf.write(audio_dir / "continuous.wav", np.zeros(config.sample_rate * 10, dtype=np.float32), config.sample_rate)

    # Sensor CSV placeholder
    import pandas as pd
    sensor_columns = [
        "timestamp",
        "temp_cpu", "temp_gpu", "temp_proximity",
        "temp_core0", "temp_core1", "temp_core2", "temp_core3",
        "temp_core4", "temp_core5", "temp_core6", "temp_core7",
        "rpm_left", "rpm_right", "target_left", "target_right"
    ]
    # Generate some synthetic data for structure
    n_samples = int(duration)
    timestamps = np.arange(n_samples)
    sensor_data = pd.DataFrame({
        "timestamp": timestamps,
        **{col: np.zeros(n_samples) for col in sensor_columns[1:]}
    })
    sensor_data.to_csv(sensors_dir / "sensors.csv", index=False)

    # Workload placeholder
    workload = {
        "cpu_percent": [],
        "gpu_percent": [],
        "package_power_w": [],
        "notes": "Collected at 1Hz via powermetrics or similar"
    }
    with open(workload_dir / "workload.json", "w") as f:
        json.dump(workload, f, indent=2)

    # Comfort ratings placeholder
    comfort_ratings = {
        "ratings": [],
        "scale": "1-10 (1=too cold, 5=comfortable, 10=too hot)",
        "interval_seconds": 300,  # Every 5 minutes
        "notes": "User rates lap comfort periodically"
    }
    with open(comfort_dir / "ratings.json", "w") as f:
        json.dump(comfort_ratings, f, indent=2)

    # Environment placeholder
    env = {
        "room_temperature_c": None,
        "humidity_percent": None,
        "external_noise_notes": "Quiet office / AC on / external fan nearby",
        "lap_position": "Standard lap position",
        "clothing": "Light clothing",
        "notes": "Record environmental conditions at session start"
    }
    with open(env_dir / "env.json", "w") as f:
        json.dump(env, f, indent=2)

    print(f"\nDevelopment session structure created at: {output_dir}")
    print("Run this on your M1 Max MacBook Pro with actual hardware access.")


def main():
    parser = argparse.ArgumentParser(description="Collect MacFan development session data")
    parser.add_argument("--output", type=Path, required=True, help="Output directory for session data")
    parser.add_argument("--duration", type=float, default=3600, help="Session duration in seconds")
    parser.add_argument("--sample-rate", type=int, default=16000, help="Audio sample rate")
    args = parser.parse_args()

    config = AudioConfig(sample_rate=args.sample_rate)
    collect_development_session(args.output, args.duration, config)


if __name__ == "__main__":
    main()