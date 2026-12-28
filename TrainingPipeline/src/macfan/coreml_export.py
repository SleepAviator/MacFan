"""
Core ML Export Utilities for MacFan
"""

import torch
import coremltools as ct
import numpy as np
from pathlib import Path
from typing import Dict, Optional, Tuple
import yaml

from .policy import FanPolicyTCN, ModelConfig, create_model


def load_pytorch_model(
    checkpoint_path: Path,
    config: Optional[ModelConfig] = None,
    device: str = "cpu"
) -> FanPolicyTCN:
    """Load trained PyTorch model from checkpoint"""
    model = create_model(config)
    checkpoint = torch.load(checkpoint_path, map_location=device)

    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)

    model.eval()
    return model


def convert_to_coreml(
    model: FanPolicyTCN,
    config: ModelConfig,
    output_path: Path,
    compute_units: str = "cpuAndNeuralEngine",
    precision: str = "FP16",
    minimum_deployment_target: str = "macOS14"
) -> ct.models.MLModel:
    """
    Convert PyTorch model to Core ML format.

    Args:
        model: Trained FanPolicyTCN model
        config: Model configuration
        output_path: Path to save .mlpackage
        compute_units: "cpuAndNeuralEngine", "cpuOnly", or "neuralEngine"
        precision: "FP16" or "FP32"
        minimum_deployment_target: e.g., "macOS14", "iOS17"

    Returns:
        Core ML model
    """
    # Set model to eval mode
    model.eval()

    # Create example inputs for tracing
    example_inputs = {
        "mic_features": torch.randn(1, config.mel_bands, config.audio_frames),
        "temp_history": torch.randn(1, config.temp_sensors, config.temp_history),
        "rpm_history": torch.randn(1, config.fan_count, config.rpm_history),
        "prev_commands": torch.randn(1, config.fan_count, config.command_history),
        "calibration": torch.randn(1, config.fan_count, config.mel_bands)
    }

    # Trace the model
    with torch.no_grad():
        traced_model = torch.jit.trace(
            model,
            example_kwarg_inputs=example_inputs,
            strict=False
        )

    # Convert to Core ML
    # Define input/output specifications
    inputs = [
        ct.TensorType(
            name="mic_features",
            shape=(1, config.mel_bands, config.audio_frames),
            dtype=np.float16 if precision == "FP16" else np.float32
        ),
        ct.TensorType(
            name="temp_history",
            shape=(1, config.temp_sensors, config.temp_history),
            dtype=np.float16 if precision == "FP16" else np.float32
        ),
        ct.TensorType(
            name="rpm_history",
            shape=(1, config.fan_count, config.rpm_history),
            dtype=np.float16 if precision == "FP16" else np.float32
        ),
        ct.TensorType(
            name="prev_commands",
            shape=(1, config.fan_count, config.command_history),
            dtype=np.float16 if precision == "FP16" else np.float32
        ),
        ct.TensorType(
            name="calibration",
            shape=(1, config.fan_count, config.mel_bands),
            dtype=np.float16 if precision == "FP16" else np.float32
        )
    ]

    outputs = [
        ct.TensorType(name="fan_targets", dtype=np.float16 if precision == "FP16" else np.float32),
        ct.TensorType(name="ambient_estimate", dtype=np.float16 if precision == "FP16" else np.float32),
        ct.TensorType(name="fan_contribution", dtype=np.float16 if precision == "FP16" else np.float32),
        ct.TensorType(name="uncertainty", dtype=np.float16 if precision == "FP16" else np.float32)
    ]

    # Compute units mapping
    compute_units_map = {
        "cpuAndNeuralEngine": ct.ComputeUnit.CPU_AND_NE,
        "cpuOnly": ct.ComputeUnit.CPU_ONLY,
        "neuralEngine": ct.ComputeUnit.NEURAL_ENGINE
    }

    mlmodel = ct.convert(
        traced_model,
        inputs=inputs,
        outputs=outputs,
        compute_units=compute_units_map.get(compute_units, ct.ComputeUnit.CPU_AND_NE),
        minimum_deployment_target=getattr(ct.target, minimum_deployment_target.replace(".", "")),
        convert_to="mlprogram"  # Use MLProgram format
    )

    # Set metadata
    mlmodel.short_description = "MacFan: Core ML policy for quiet lap cooling"
    mlmodel.version = "1.0"
    mlmodel.author = "MacFan"
    mlmodel.license = "MIT"
    mlmodel.user_defined_metadata = {
        "model_type": "FanPolicyTCN",
        "input_mic_features": "1,40,100",
        "input_temp_history": "1,12,60",
        "input_rpm_history": "1,2,60",
        "input_prev_commands": "1,2,10",
        "input_calibration": "1,2,40",
        "output_fan_targets": "1,2",
        "output_ambient_estimate": "1,40",
        "output_fan_contribution": "1,2,40",
        "output_uncertainty": "1,2",
        "precision": precision,
        "compute_units": compute_units
    }

    # Save
    mlmodel.save(str(output_path))
    print(f"Model saved to {output_path}")

    return mlmodel


def verify_coreml_model(
    mlmodel_path: Path,
    pytorch_model: FanPolicyTCN,
    config: ModelConfig,
    num_tests: int = 10,
    tolerance: float = 1e-3
) -> Dict:
    """
    Verify Core ML model matches PyTorch model numerically.

    Returns:
        Dict with verification results
    """
    # Load Core ML model
    mlmodel = ct.models.MLModel(str(mlmodel_path))

    # PyTorch model
    pytorch_model.eval()

    results = {
        "max_diff": 0.0,
        "mean_diff": 0.0,
        "passed": True,
        "output_diffs": {}
    }

    for i in range(num_tests):
        # Generate random inputs
        inputs = {
            "mic_features": np.random.randn(1, config.mel_bands, config.audio_frames).astype(np.float32),
            "temp_history": np.random.randn(1, config.temp_sensors, config.temp_history).astype(np.float32),
            "rpm_history": np.random.randn(1, config.fan_count, config.rpm_history).astype(np.float32),
            "prev_commands": np.random.randn(1, config.fan_count, config.command_history).astype(np.float32),
            "calibration": np.random.randn(1, config.fan_count, config.mel_bands).astype(np.float32)
        }

        # PyTorch inference
        with torch.no_grad():
            torch_inputs = {k: torch.from_numpy(v) for k, v in inputs.items()}
            torch_outputs = pytorch_model(**torch_inputs)
            torch_dict = {k: v.numpy() for k, v in torch_outputs.items()}

        # Core ML inference
        coreml_outputs = mlmodel.predict(inputs)

        # Compare
        for key in torch_dict:
            torch_out = torch_dict[key]
            coreml_out = coreml_outputs[key]

            # Handle shape differences (Core ML might add batch dim)
            if coreml_out.shape != torch_out.shape:
                coreml_out = coreml_out.reshape(torch_out.shape)

            diff = np.abs(torch_out - coreml_out)
            max_diff = diff.max()
            mean_diff = diff.mean()

            results["max_diff"] = max(results["max_diff"], max_diff)
            results["mean_diff"] = max(results["mean_diff"], mean_diff)

            if key not in results["output_diffs"]:
                results["output_diffs"][key] = {"max": 0, "mean": 0}
            results["output_diffs"][key]["max"] = max(results["output_diffs"][key]["max"], max_diff)
            results["output_diffs"][key]["mean"] = max(results["output_diffs"][key]["mean"], mean_diff)

            if max_diff > tolerance:
                results["passed"] = False
                print(f"  FAIL {key}: max_diff={max_diff:.6f} > {tolerance}")

    print(f"Verification: {'PASSED' if results['passed'] else 'FAILED'}")
    print(f"  Max difference: {results['max_diff']:.6f}")
    print(f"  Mean difference: {results['mean_diff']:.6f}")
    for key, diffs in results["output_diffs"].items():
        print(f"  {key}: max={diffs['max']:.6f}, mean={diffs['mean']:.6f}")

    return results


def benchmark_coreml_model(
    mlmodel_path: Path,
    config: ModelConfig,
    num_runs: int = 100,
    warmup_runs: int = 10
) -> Dict:
    """
    Benchmark Core ML model inference latency.

    Returns:
        Dict with timing statistics
    """
    import time

    mlmodel = ct.models.MLModel(str(mlmodel_path))

    # Generate test input
    inputs = {
        "mic_features": np.random.randn(1, config.mel_bands, config.audio_frames).astype(np.float16),
        "temp_history": np.random.randn(1, config.temp_sensors, config.temp_history).astype(np.float16),
        "rpm_history": np.random.randn(1, config.fan_count, config.rpm_history).astype(np.float16),
        "prev_commands": np.random.randn(1, config.fan_count, config.command_history).astype(np.float16),
        "calibration": np.random.randn(1, config.fan_count, config.mel_bands).astype(np.float16)
    }

    # Warmup
    for _ in range(warmup_runs):
        _ = mlmodel.predict(inputs)

    # Benchmark
    times = []
    for _ in range(num_runs):
        start = time.perf_counter()
        _ = mlmodel.predict(inputs)
        end = time.perf_counter()
        times.append((end - start) * 1000)  # ms

    times = np.array(times)

    results = {
        "mean_ms": float(times.mean()),
        "std_ms": float(times.std()),
        "min_ms": float(times.min()),
        "max_ms": float(times.max()),
        "p50_ms": float(np.percentile(times, 50)),
        "p95_ms": float(np.percentile(times, 95)),
        "p99_ms": float(np.percentile(times, 99))
    }

    print(f"Benchmark ({num_runs} runs):")
    print(f"  Mean: {results['mean_ms']:.2f} ms")
    print(f"  Std:  {results['std_ms']:.2f} ms")
    print(f"  Min:  {results['min_ms']:.2f} ms")
    print(f"  Max:  {results['max_ms']:.2f} ms")
    print(f"  P50:  {results['p50_ms']:.2f} ms")
    print(f"  P95:  {results['p95_ms']:.2f} ms")
    print(f"  P99:  {results['p99_ms']:.2f} ms")

    return results


def export_model_from_config(
    config_path: Path,
    checkpoint_path: Path,
    output_path: Path,
    **kwargs
) -> ct.models.MLModel:
    """
    Export model using configuration file.

    Args:
        config_path: Path to config.yaml
        checkpoint_path: Path to PyTorch checkpoint
        output_path: Output .mlpackage path
        **kwargs: Override config options (compute_units, precision, etc.)
    """
    # Load config
    with open(config_path) as f:
        config_dict = yaml.safe_load(f)

    # Override with kwargs
    export_config = config_dict.get("export", {})
    export_config.update(kwargs)

    # Model config
    model_config_dict = config_dict.get("model", {})
    model_config = ModelConfig(
        audio_channels=model_config_dict.get("audio_branch", {}).get("channels", 64),
        audio_num_blocks=model_config_dict.get("audio_branch", {}).get("num_blocks", 3),
        audio_dilations=model_config_dict.get("audio_branch", {}).get("dilations", [1, 2, 4]),
        telemetry_channels=model_config_dict.get("telemetry_branch", {}).get("channels", 32),
        telemetry_num_blocks=model_config_dict.get("telemetry_branch", {}).get("num_blocks", 3),
        telemetry_dilations=model_config_dict.get("telemetry_branch", {}).get("dilations", [1, 2, 4]),
        fusion_hidden_dims=model_config_dict.get("fusion", {}).get("hidden_dims", [128, 64]),
        mel_bands=config_dict.get("input_spec", {}).get("mic_features", [1, 40, 100])[1],
        audio_frames=config_dict.get("input_spec", {}).get("mic_features", [1, 40, 100])[2],
        temp_sensors=config_dict.get("input_spec", {}).get("temp_history", [1, 12, 60])[1],
        temp_history=config_dict.get("input_spec", {}).get("temp_history", [1, 12, 60])[2],
        fan_count=config_dict.get("input_spec", {}).get("rpm_history", [1, 2, 60])[1],
        rpm_history=config_dict.get("input_spec", {}).get("rpm_history", [1, 2, 60])[2],
        command_history=config_dict.get("input_spec", {}).get("prev_commands", [1, 2, 10])[2]
    )

    # Load model
    model = load_pytorch_model(checkpoint_path, model_config)

    # Convert
    mlmodel = convert_to_coreml(
        model,
        model_config,
        output_path,
        compute_units=export_config.get("compute_units", "cpuAndNeuralEngine"),
        precision=export_config.get("precision", "FP16"),
        minimum_deployment_target=export_config.get("minimum_deployment_target", "macOS14")
    )

    # Verify
    print("\nVerifying numerical accuracy...")
    verify_coreml_model(output_path, model, model_config)

    # Benchmark
    print("\nBenchmarking...")
    benchmark_coreml_model(output_path, model_config)

    return mlmodel


# Test export
def test_export():
    """Test export with random model"""
    config = ModelConfig()
    model = create_model(config)

    # Test tracing
    example_inputs = {
        "mic_features": torch.randn(1, config.mel_bands, config.audio_frames),
        "temp_history": torch.randn(1, config.temp_sensors, config.temp_history),
        "rpm_history": torch.randn(1, config.fan_count, config.rpm_history),
        "prev_commands": torch.randn(1, config.fan_count, config.command_history),
        "calibration": torch.randn(1, config.fan_count, config.mel_bands)
    }

    with torch.no_grad():
        traced = torch.jit.trace(model, example_kwarg_inputs=example_inputs, strict=False)
        out = traced(**example_inputs)

    print("Traced model outputs:")
    for k, v in out.items():
        print(f"  {k}: {v.shape}")

    print("Export test passed (conversion not run without coremltools)!")


if __name__ == "__main__":
    test_export()