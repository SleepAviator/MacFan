#!/usr/bin/env python3
"""Recreate the personal fit and replay the packaged model without touching the fans."""
import argparse
import json
import os
from pathlib import Path

from train_policy import fit_recordings, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resources", type=Path,
                        default=Path(__file__).resolve().parents[2] / "MacFanApp/Resources")
    parser.add_argument("--migrate-beta4", type=Path, metavar="FanPolicy.json",
                        help="Verify a private Beta 4 fit against its recordings and seed this account once")
    args, cfg, report, held_out = fit_recordings(parser)
    if (args.resources / "FanPolicy.json").exists():
        raise ValueError("Unexpected personal policy in shared resources")
    report["coreML"] = verify(args.resources / "FanPolicy.mlpackage", cfg, held_out)
    if args.migrate_beta4:
        if json.loads(args.migrate_beta4.read_text()) != cfg or cfg["version"] != 4:
            raise ValueError("Beta 4 profile differs from the verified recordings and ratings")
        fields = ("id", "model", "maxRPM", "speeds", "ratings", "spectra", "contrast",
                  "weights", "referenceGainDB", "listenerScale")
        profile = {key: cfg[key] for key in fields}
        profile["version"] = 5
        destination = Path.home() / "Library/Application Support/MacFan/AdaptiveProfile.json"
        # Exclusive creation protects any calibration already saved by the app.
        data = json.dumps(profile, allow_nan=False, indent=2) + "\n"
        with os.fdopen(os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
            f.write(data)
        print(f"Verified profile saved to {destination}")
    print(json.dumps({k: v for k, v in report.items() if k != "sessions"}, indent=2))


if __name__ == "__main__":
    main()
