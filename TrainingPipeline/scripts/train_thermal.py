#!/usr/bin/env python3
"""
Train Thermal Model for MacFan
System identification of thermal response from development sessions
"""

import argparse
import json
import numpy as np
from pathlib import Path
import sys
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from macfan.thermal import ThermalData, identify_thermal_response, save_thermal_model


def load_development_sessions(data_dir: Path):
    """Load all development sessions from directory."""
    sessions = []
    for session_dir in sorted(Path(data_dir).glob("session_*")):
        if session_dir.is_dir():
            try:
                sensors = pd.read_csv(session_dir / "sensors" / "sensors.csv")
                with open(session_dir / "workload" / "workload.json") as f:
                    workload = json.load(f)

                # Extract data arrays
                n = len(sensors)
                timestamps = sensors["timestamp"].values if "timestamp" in sensors.columns else np.arange(len(sensors))

                # Temperature columns
                temp_cols = [c for c in sensors.columns if c.startswith("temp_")]
                if not temp_cols:
                    temp_cols = [c for c in sensors.columns if "temp" in c.lower()]

                # RPM columns
                rpm_cols = [c for c in sensors.columns if c.startswith("rpm_")]
                target_cols = [c for c in sensors.columns if c.startswith("target_")]

                if len(temp_cols) >= 12 and len(rpm_cols) >= 2 and len(target_cols) >= 2:
                    thermal_data = ThermalData(
                        timestamps=timestamps[:min(n, 1000)],  # Limit for demo
                        temperatures=sensors[temp_cols[:12]].values[:min(n, 1000)],
                        fan_rpms=sensors[rpm_cols[:2]].values[:min(n, 1000)],
                        fan_targets=sensors[target_cols[:2]].values[:min(n, 1000)],
                    )
                    sessions.append({
                        "id": session_dir.name,
                        "data": thermal_data
                    })
            except Exception as e:
                print(f"Failed to load {session_dir}: {e}")

    return sessions


def train_thermal_model(data_dir: Path, output_dir: Path):
    """Train thermal model from development sessions."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sessions = load_development_sessions(data_dir)
    if not sessions:
        print(f"No valid sessions found in {data_dir}")
        return

    print(f"Loaded {len(sessions)} development sessions")

    # Combine all sessions for training
    all_timestamps = np.concatenate([s["data"].timestamps for s in sessions])
    all_temps = np.vstack([s["data"].temperatures for s in sessions])
    all_fan_rpms = np.vstack([s["data"].fan_rpms for s in sessions])
    all_fan_targets = np.vstack([s["data"].fan_targets for s in sessions])

    combined_data = ThermalData(
        timestamps=all_timestamps,
        temperatures=all_temps,
        fan_rpms=all_fan_rpms,
        fan_targets=all_fan_targets,
    )

    print("Identifying thermal response model...")
    model = identify_thermal_response(combined_data)

    print(f"Model fit score: {model.fit_score:.4f}")
    print(f"State dimension: {model.state_dim}")

    # Save model
    save_thermal_model(model, output_dir / "thermal_model.json")
    print(f"Thermal model saved to: {output_dir / 'thermal_model.json'}")

    # Print key insights
    print(f"\nTime constants (s): {model.time_constants[:5]}...")
    print(f"Steady-state gain shape: {model.steady_state_gain.shape}")


def main():
    parser = argparse.ArgumentParser(description="Train MacFan thermal model")
    parser.add_argument("--data", type=Path, required=True, help="Directory with development sessions")
    parser.add_argument("--output", type=Path, required=True, help="Output directory for thermal model")
    args = parser.parse_args()

    train_thermal_model(args.data, args.output)


if __name__ == "__main__":
    main()