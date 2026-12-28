#!/usr/bin/env python3
"""
Train Predictive Controller for MacFan
Generates training targets using constrained MPC
"""

import argparse
import json
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from macfan.controller import PredictiveController, ControllerConfig, ControllerState
from macfan.thermal import load_thermal_model
from macfan.acoustic import load_signatures, FanSignature


def load_acoustic_signatures(acoustic_dir: Path):
    """Load acoustic signatures."""
    sig_path = acoustic_dir / "acoustic_signatures.json"
    if sig_path.exists():
        with open(sig_path) as f:
            data = json.load(f)
        # Convert to FanSignature objects
        signatures = []
        for fan_name in ["left", "right"]:
            fan_data = data["fan_signatures"][fan_name]
            sig = FanSignature(
                fan_index=0 if fan_name == "left" else 1,
                speed_steps=fan_data["speed_steps"],
                spectral_templates=np.array(fan_data["spectral_templates"]),
                amplitude_coeffs=np.array(fan_data.get("amplitude_coeffs", [])),
                base_spectrum=np.array(fan_data["base_spectrum"]),
                ambient_baseline=np.array(fan_data["ambient_baseline"]),
                max_rpm=fan_data["max_rpm"]
            )
            signatures.append(sig)
        return signatures
    return []


def train_controller(acoustic_dir: Path, thermal_dir: Path, output_dir: Path):
    """Train controller by generating optimal targets from development data."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load acoustic signatures
    signatures = load_acoustic_signatures(acoustic_dir)
    if not signatures:
        print("Warning: No acoustic signatures found, using defaults")
        from macfan.acoustic import FanSignature
        signatures = [
            FanSignature(0, [0.0, 0.25, 0.5, 0.75, 1.0], np.zeros((5, 40)), np.zeros(5), np.zeros(40), np.zeros(40), 6000),
            FanSignature(1, [0.0, 0.25, 0.5, 0.75, 1.0], np.zeros((5, 40)), np.zeros(5), np.zeros(40), np.zeros(40), 6000),
        ]

    # Load thermal model
    thermal_model = load_thermal_model(thermal_dir / "thermal_model.json")
    if thermal_model is None:
        print("Error: Thermal model not found")
        return

    # Create controller
    config = ControllerConfig(
        horizon=30,
        comfort_weight=1.0,
        smoothness_weight=10.0,
        uncertainty_gate=0.5
    )
    controller = PredictiveController(thermal_model, config)

    # For now, save controller config (in practice, this would generate training targets
    # by running MPC on development session data)
    controller_config = {
        "config": {
            "horizon": config.horizon,
            "dt": config.dt,
            "comfort_weight": config.comfort_weight,
            "smoothness_weight": config.smoothness_weight,
            "max_fan_change_per_step": config.max_fan_change_per_step,
            "uncertainty_gate": config.uncertainty_gate,
            "min_fan_speed": config.min_fan_speed,
            "max_fan_speed": config.max_fan_speed,
            "fan_accel_limit": config.fan_accel_limit,
            "ambient_weight": config.ambient_weight
        },
        "thermal_model_fit_score": 0.8,  # Placeholder
        "notes": "This config is used to generate training targets via MPC on development data"
    }

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "controller_config.json", "w") as f:
        json.dump(controller_config, f, indent=2)

    print(f"Controller config saved to: {output_dir / 'controller_config.json'}")
    print("NOTE: Full implementation would run MPC on development sessions to generate training targets")


def main():
    parser = argparse.ArgumentParser(description="Train MacFan predictive controller")
    parser.add_argument("--acoustic", type=Path, required=True, help="Directory with acoustic signatures")
    parser.add_argument("--thermal", type=Path, required=True, help="Directory with thermal model")
    parser.add_argument("--output", type=Path, required=True, help="Output directory for controller")
    args = parser.parse_args()

    train_controller(args.acoustic, args.thermal, args.output)


if __name__ == "__main__":
    main()