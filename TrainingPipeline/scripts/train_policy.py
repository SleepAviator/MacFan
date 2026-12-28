#!/usr/bin/env python3
"""Export the shared graph or replay the original development recordings."""
import argparse
from pathlib import Path
import sys
import tempfile
import time
import warnings

import coremltools as ct
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from macfan.personal import fit, inputs
from macfan.recordings import DB, MAX_RPM, STEPS, histories, read_sessions
from macfan.personal_coreml import export, reference


def verify(path, cfg, sessions):
    model = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_AND_NE)
    if (model.user_defined_metadata.get("MacFanControl") != "masked-increment-v2"
            or model.user_defined_metadata.get("MacFanProfileSchema") != "5"
            or model.user_defined_metadata.get("MacFanHardware") != cfg["model"]
            or "MacFanPolicyID" in model.user_defined_metadata):
        raise ValueError("Expected the shared M1 Max model")
    limit = dict(thermal_forecast=.05, fan_targets=.002, uncertainty=.002, fan_contribution=.25, ambient_estimate=.15)
    worst = dict.fromkeys(limit, 0.)
    durations = []
    for rows in sessions.values():
        for t, p, m, _ in histories(rows):
            x = inputs(t, p, m, cfg)
            expected = reference(cfg, x)
            start = time.perf_counter()
            y = model.predict(x)
            durations.append((time.perf_counter()-start)*1000)
            for k in limit:
                if y[k].shape != expected[k].shape or not np.isfinite(y[k]).all():
                    raise ValueError(f"Invalid {k} from Core ML")
                error = float(np.abs(expected[k] - y[k]).max())
                worst[k] = max(worst[k], error)
                if error > limit[k]:
                    raise ValueError(f"Core ML {k} mismatch: {error}")
    if not durations:
        raise ValueError("No held-out examples")
    # Counterfactual fixtures are separate from training and held-out metrics.
    def predict(speed, audio, temp=76, context=None):
        x = inputs(np.full((12, 60), temp), np.tile(MAX_RPM[:, None]*speed, (1, 60)), audio, cfg, context)
        target = float(model.predict(x)["fan_targets"][0, 0])
        if not 0 <= target <= .75 or abs(target - reference(cfg, x)["fan_targets"][0, 0]) > limit["fan_targets"]:
            raise ValueError("Core ML does not match the constructed reference")
        return target
    spectra = np.asarray(cfg["spectra"])
    # The self-only and cold cases must never request a boost.
    self_only = [predict(s, m, context=[min(.75, s), 1]) for s, m in zip(STEPS, spectra)]
    own = .4 * spectra[0] + .6 * spectra[1]
    quiet = predict(.4, own, context=[.4, 1])
    near_limit = predict(.48, .08 * spectra[0] + .92 * spectra[1], context=[.48, 1])
    loud = predict(.25, spectra[0] + 30 / DB)
    early = predict(.25, spectra[0], 50)
    middle = predict(.25, spectra[0] + 4.5 / (DB * cfg["listenerScale"]), 55)
    weak = predict(.25, spectra[0] + 6 / DB, 55)
    cold = predict(.25, spectra[0] + 30 / DB, 45)
    tone = spectra[0].copy()
    tone[20] += 30 / DB
    # Hold the Mac's own sound steady and add a synthetic broadband source.
    # Account for the model's extra self-noise debit when constructing the mix.
    fan = (np.exp(spectra[1]) - np.exp(spectra[0])) * np.exp(cfg["fanMarginDB"] / DB)
    mix = np.log(fan + np.exp(spectra[0] + 5.8 / (DB * cfg["listenerScale"])))
    initial = predict(.5, mix, context=[.5, 0])
    sustained = predict(.5, mix, context=[.5, 1])
    if (any(self_only) or quiet or near_limit or early or cold or weak or predict(.25, tone)
            or not .25 < middle <= loud <= .331 or not .5 < initial == sustained <= .581):
        raise ValueError("Invalid response to masking, own fan noise or heat")
    # Compare each speed with changing room levels, including a fan baseline
    # below the first measured knot. Votes are not an input to this graph.
    count = 0
    for speed in (.20, .25, .40, .49, .50, .60, .70, .75):
        power = np.exp(spectra[0] + np.clip(4 * speed - np.arange(1, 4), 0, 1) @ np.diff(spectra, axis=0))
        fan = (power - np.exp(spectra[0])) * np.exp(cfg["fanMarginDB"] / DB)
        for heat in (0., .5, 1.):
            previous = 0.
            for room in (0., 2., 4.5, 6., 9., 14.):
                x = np.log(fan + np.exp(spectra[0] + room / (DB * cfg["listenerScale"])))
                target = predict(speed, x, context=[speed, heat])
                def gain(fraction):
                    return np.interp(fraction, STEPS[:3], cfg["referenceGainDB"][:3])
                ambient = 10**(max(0., min(12., room) - 3.)/10)
                change = 10*np.log10((ambient + 10**(gain(target)/10) - 1) /
                                     (ambient + 10**(gain(speed)/10) - 1))
                if (target < previous - .001 or (room <= 3. and target)
                        or target > speed + cfg["maxAdditionalFraction"] + .001
                        or change > cfg["changeBudgetDB"] + .01):
                    raise ValueError(f"Invalid speed or estimated gain at {speed}, {heat}, {room}")
                previous = target
                count += 1
    return dict(heldOutPredictions=len(durations), maximumAbsoluteError=worst,
                maskingFixtures=count,
                medianMS=float(np.median(durations)), p95MS=float(np.percentile(durations, 95)),
                constructedChecks=dict(selfOnly=self_only, earlyQuiet=early, moderate=middle, weak=weak,
                                       loud=loud, cold=cold, tone=predict(.25, tone),
                                       initial=initial, sustained=sustained,
                                       quietFrom40=quiet, quietFrom48=near_limit))


def fit_recordings(parser):
    """Shared source selection for fitting and independent package replay."""
    parser.add_argument("--data", type=Path,
                        default=Path.home() / "Library/Application Support/MacFan/Calibration")
    parser.add_argument("--ratings", type=Path)
    args = parser.parse_args()
    files = [args.ratings] if args.ratings else list(args.data.glob("*/listening-ratings.json"))
    if len(files) != 1:
        raise ValueError("Specify one confirmed listening-ratings.json with --ratings")
    sessions, audit, ratings = read_sessions(args.data, files[0])
    return args, *fit(sessions, audit, ratings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Select a new directory to preserve previous model and report")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        out = Path(tmp) / "candidate"
        out.mkdir()
        package = out / "FanPolicy.mlpackage"
        export(package)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            ct.models.MLModel(str(package), compute_units=ct.ComputeUnit.CPU_AND_NE)
        out.rename(args.output)
    print(f"Exported shared policy to {args.output}")


if __name__ == "__main__":
    main()
