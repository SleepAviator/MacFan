"""
Core ML Export Script for MacFan
Usage: python scripts/export_coreml.py --model models/policy/best.pt --output FanPolicy.mlpackage
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from macfan.coreml_export import export_model_from_config
from macfan.policy import ModelConfig


def main():
    parser = argparse.ArgumentParser(description="Export MacFan policy to Core ML")
    parser.add_argument("--config", type=Path, default=Path(__file__).parent.parent / "config.yaml",
                        help="Path to config.yaml")
    parser.add_argument("--model", type=Path, required=True,
                        help="Path to PyTorch checkpoint (.pt)")
    parser.add_argument("--output", type=Path, required=True,
                        help="Output path for .mlpackage")
    parser.add_argument("--compute-units", type=str, default="cpuAndNeuralEngine",
                        choices=["cpuAndNeuralEngine", "cpuOnly", "neuralEngine"],
                        help="Compute units for Core ML")
    parser.add_argument("--precision", type=str, default="FP16",
                        choices=["FP16", "FP32"],
                        help="Precision for Core ML model")
    parser.add_argument("--target", type=str, default="macOS14",
                        help="Minimum deployment target")
    parser.add_argument("--verify", action="store_true",
                        help="Verify numerical accuracy after export")
    parser.add_argument("--benchmark", action="store_true",
                        help="Benchmark inference latency")

    args = parser.parse_args()

    # Export
    print(f"Exporting model from {args.model} to {args.output}")
    print(f"Config: {args.config}")
    print(f"Compute units: {args.compute_units}")
    print(f"Precision: {args.precision}")
    print(f"Target: {args.target}")

    try:
        mlmodel = export_model_from_config(
            args.config,
            args.model,
            args.output,
            compute_units=args.compute_units,
            precision=args.precision,
            minimum_deployment_target=args.target
        )

        print(f"\n✅ Export successful!")
        print(f"Model saved to: {args.output}")

        # Additional verification
        if args.verify:
            print("\nRunning extended verification...")
            from macfan.coreml_export import verify_coreml_model, load_pytorch_model
            model = load_pytorch_model(args.model)
            verify_coreml_model(args.output, model, ModelConfig())

        # Benchmark
        if args.benchmark:
            print("\nRunning benchmark...")
            from macfan.coreml_export import benchmark_coreml_model
            benchmark_coreml_model(args.output, ModelConfig())

    except Exception as e:
        print(f"❌ Export failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()