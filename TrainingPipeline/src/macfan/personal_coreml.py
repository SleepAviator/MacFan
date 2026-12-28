"""Core ML implementation and independent NumPy reference for the M1 Max policy."""
import numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types

from .recordings import DB, MAX_RPM, MODEL
from .personal import changes, thermal_features

SHAPES = [(1, 40, 100), (1, 12, 60), (1, 2, 60), (1, 2, 10), (1, 2, 40), (1, 2)]
PROFILE_SHAPES = [(4, 40), (1, 40), (1, 3)]

# Frozen M1 Max thermal fit (four trend coefficients and persistence), plus
# shared controller constants. Export requires no recordings or user profile.
SHARED = dict(coefficients=[.14070703669451903, .09188744274974887, .10479180397903705, -.12376295548690103],
              recentWeight120s=.4119446504853407, startC=50., fanMarginDB=1., maskingMarginDB=3.,
              changeBudgetDB=.6, maxAdditionalFraction=.08)


def incremental_limit(cfg, room_db, baseline):
    """Only sustained excess over the calibrated fan spectrum can fund an increase."""
    if room_db <= 0:
        return 0.
    gains = cfg["referenceGainDB"][:3]
    speeds = cfg["speeds"][:3]
    fan = np.exp(np.interp(baseline, speeds, gains) / DB) - 1
    room = np.exp(room_db / DB)
    change = np.expm1(cfg["changeBudgetDB"] / DB)
    allowed = DB * np.log1p(fan + (room + fan) * change)
    masked = min(baseline + min(1., room_db) * cfg["maxAdditionalFraction"],
                 np.interp(allowed, gains, speeds))
    return masked


def reference(cfg, inputs):
    mic, temp, rpm, previous, cal = [inputs[k][0].astype(float) for k in
        ("mic_features", "temp_history", "rpm_history", "prev_commands", "calibration")]
    rpm = rpm * 1500 + 3000
    t = thermal_features(temp, rpm)
    near = t[1] + changes(t[None])[0] @ cfg["coefficients"]
    sustained = t[3] + cfg["recentWeight120s"] * (t[1] - t[3])
    forecasts = np.array([[near, sustained]]) * 15 + 50
    speed = max((rpm[:, -2:] / MAX_RPM[:, None]).max(), previous[:, -2:].max())
    knots = np.array(cfg["spectra"])
    fraction = np.clip(4 * speed - np.arange(1, 4), 0, 1)
    expected = knots[0] + fraction @ np.diff(knots, axis=0)
    observed = mic.mean(1) * 10 - 20
    residual = (observed - expected) * DB
    # Debit a little more than the fitted fan power. Small errors in a loud
    # self spectrum otherwise look like substantial external noise.
    fan = np.exp(cfg["fanMarginDB"] / DB) * (np.exp(expected) - np.exp(knots[0]))
    ambient = DB * np.log(np.maximum(np.exp(knots[0]), np.exp(observed) - fan))
    # Share of modeled fan power by side, above the quietest measured pair.
    share = np.exp(cal) / np.exp(cal).sum(axis=0)
    contrib = (expected + np.log(np.maximum(.0001, 1 - np.exp(knots[0] - expected))) + np.log(share))*DB
    w = cfg["weights"]
    excess = cfg["listenerScale"] * np.maximum(0, ambient - knots[0] * DB)
    broad = min(np.minimum(15, excess) @ w, 2 * (np.minimum(6, excess) @ w))
    budget = broad - cfg["maskingMarginDB"]
    baseline = float(inputs["cooling_context"][0, 0])
    ceiling = incremental_limit(cfg, budget, baseline)
    mismatch = np.clip((-residual - 4) / 8, 0, 1) @ w
    target = ceiling if max(forecasts.max(), t[1] * 15 + 50) >= cfg["startC"] else 0.
    return dict(fan_targets=np.full((1, 2), target), thermal_forecast=forecasts,
                ambient_estimate=ambient[None],
                fan_contribution=contrib[None], uncertainty=np.full((1, 2), mismatch))


def export(destination):
    cfg = SHARED
    def constant(value):
        return np.asarray(value, dtype=np.float32)

    def clip(value):
        return mb.clip(x=value, alpha=0., beta=1.)

    def last(x, n):
        return mb.slice_by_index(x=x, begin=[0, 0, -n], end=[0, 0, 0],
                                 end_mask=[True, True, True])

    def pair(x):
        return mb.concat(values=[x, x], axis=1)

    def safe_log(x):
        return mb.log(x=mb.maximum(x=x, y=.0001))

    @mb.program(input_specs=[mb.TensorSpec(shape=s, dtype=types.fp16) for s in SHAPES] +
                [mb.TensorSpec(shape=s, dtype=types.fp32) for s in PROFILE_SHAPES],
                opset_version=ct.target.macOS14)
    def policy(mic_features, temp_history, rpm_history, prev_commands, calibration, cooling_context,
               fan_spectra, band_weights, listener):
        def weighted(x):
            return mb.reduce_sum(x=mb.mul(x=x, y=band_weights), axes=[1], keep_dims=True)

        g1, g2, scale = mb.split(x=listener, num_splits=3, axis=1)
        mic, temp, raw_rpm, prev, cal = [mb.cast(x=x, dtype="fp32") for x in
            (mic_features, temp_history, rpm_history, prev_commands, calibration)]
        rpm = mb.real_div(x=mb.add(x=mb.mul(x=raw_rpm, y=1500.), y=3000.),
                          y=constant(MAX_RPM[None, :, None]))
        means = [mb.reduce_mean(x=last(temp, n), axes=[1, 2]) for n in (1, 5, 20, 60)]
        trend = [mb.sub(x=means[i], y=means[1]) for i in (0, 2, 3)]
        trend.append(mb.sub(x=mb.reduce_mean(x=last(rpm, 5), axes=[1, 2]),
                            y=mb.reduce_mean(x=rpm, axes=[1, 2])))
        near = means[1]
        for value, weight in zip(trend, cfg["coefficients"]):
            near = mb.add(x=near, y=mb.mul(x=value, y=float(weight)))
        sustained = mb.add(x=means[3], y=mb.mul(x=mb.sub(x=means[1], y=means[3]),
                                                y=cfg["recentWeight120s"]))
        forecasts = mb.add(x=mb.mul(x=mb.stack(values=[near, sustained], axis=1), y=15.), y=50.)
        warm = mb.maximum(x=means[1], y=mb.maximum(x=near, y=sustained))
        eligible = mb.greater_equal(x=warm, y=float((cfg["startC"] - 50) / 15))

        # Use the higher of the two recent normalized RPMs/commands for the
        # paired envelope. A delayed microphone window must not reward a ramp.
        speed = mb.maximum(x=mb.reduce_max(x=last(rpm, 2), axes=[1, 2]),
                           y=mb.reduce_max(x=last(prev, 2), axes=[1, 2]))
        floor = mb.slice_by_index(x=fan_spectra, begin=[0, 0], end=[1, 40])
        fractions = clip(mb.sub(x=mb.mul(x=speed, y=4.), y=constant([[1, 2, 3]])))
        slopes = mb.sub(x=mb.slice_by_index(x=fan_spectra, begin=[1, 0], end=[4, 40]),
                        y=mb.slice_by_index(x=fan_spectra, begin=[0, 0], end=[3, 40]))
        expected = mb.add(x=mb.matmul(x=fractions, y=slopes), y=floor)
        observed = mb.sub(x=mb.mul(x=mb.reduce_mean(x=mic, axes=[2]), y=10.), y=20.)
        residual = mb.mul(x=mb.sub(x=observed, y=expected), y=float(DB))
        # Do the subtraction relative to observed power for numerical stability.
        power = mb.sub(x=1., y=mb.exp(x=mb.sub(x=floor, y=expected)))
        ratio = mb.exp(x=mb.minimum(x=0., y=mb.sub(x=expected, y=observed)))
        fan = mb.mul(x=mb.mul(x=ratio, y=power), y=float(np.exp(cfg["fanMarginDB"] / DB)))
        room = mb.add(x=observed, y=safe_log(mb.sub(x=1., y=fan)))
        ambient = mb.mul(x=mb.maximum(x=floor, y=room), y=float(DB))
        total = mb.add(x=expected, y=safe_log(power))
        log_share = mb.sub(x=cal, y=mb.reduce_log_sum_exp(x=cal, axes=[1], keep_dims=True))
        contrib = mb.mul(x=mb.add(x=total, y=log_share), y=float(DB))
        # A few loud bands cannot buy the same allowance as broadband sound.
        excess = mb.mul(x=mb.sub(x=ambient, y=mb.mul(x=floor, y=float(DB))), y=scale)
        broad = mb.minimum(x=weighted(mb.clip(x=excess, alpha=0., beta=15.)),
                           y=mb.mul(x=weighted(mb.clip(x=excess, alpha=0., beta=6.)), y=2.))
        budget = mb.sub(x=broad, y=cfg["maskingMarginDB"])
        # Use a separate automatic reference so the RPM and command inputs
        # used for self-noise subtraction can never raise their own allowance.
        baseline, _ = mb.split(x=mb.cast(x=cooling_context, dtype="fp32"), num_splits=2, axis=1)
        delta = mb.sub(x=g2, y=g1)
        phase = mb.sub(x=mb.mul(x=baseline, y=4.), y=1.)
        gain = mb.add(x=mb.mul(x=clip(phase), y=g1),
                      y=mb.mul(x=clip(mb.sub(x=phase, y=1.)), y=delta))
        room_db = mb.maximum(x=budget, y=0.)
        # Temperature gates eligibility. The calibrated acoustic curve sets
        # the full allowance, with a speed taper in the first dB of masking.
        room = mb.exp(x=mb.mul(x=room_db, y=float(1 / DB)))
        pair_power = mb.exp(x=mb.mul(x=gain, y=float(1 / DB)))
        change = float(np.expm1(cfg["changeBudgetDB"] / DB))
        total = mb.add(x=room, y=mb.sub(x=pair_power, y=1.))
        allowed = mb.mul(x=safe_log(mb.add(x=pair_power, y=mb.mul(x=total, y=change))), y=float(DB))
        low = clip(mb.real_div(x=allowed, y=g1))
        high = clip(mb.real_div(x=mb.sub(x=allowed, y=g1), y=delta))
        incremental = mb.minimum(
            x=mb.mul(x=mb.add(x=1., y=mb.add(x=low, y=high)), y=.25),
            y=mb.add(x=baseline, y=mb.mul(x=clip(room_db), y=cfg["maxAdditionalFraction"])))
        ceiling = mb.select(cond=mb.greater(x=room_db, y=0.), a=incremental, b=0.)
        mismatch = weighted(clip(mb.mul(x=mb.sub(x=-4., y=residual), y=.125)))
        target = mb.mul(x=ceiling, y=mb.cast(x=eligible, dtype="fp32"))
        return tuple(mb.cast(x=x, dtype="fp16", name=name) for name, x in (
            ("fan_targets", pair(target)), ("thermal_forecast", forecasts), ("ambient_estimate", ambient),
            ("fan_contribution", contrib), ("uncertainty", pair(mismatch))))

    model = ct.convert(policy, source="milinternal", convert_to="mlprogram", skip_model_load=True,
                       minimum_deployment_target=ct.target.macOS14, compute_precision=ct.precision.FLOAT32)
    model.short_description = "MacFan Beta 6 Build 17. Sustained microphone-masked cooling on M1 Max."
    model.user_defined_metadata["MacFanControl"] = "masked-increment-v2"
    model.user_defined_metadata["MacFanProfileSchema"] = "5"
    model.user_defined_metadata["MacFanHardware"] = MODEL
    model.save(str(destination))
