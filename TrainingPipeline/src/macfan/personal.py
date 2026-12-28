"""Fit a small, transparent policy to one Mac's recorded sensor and microphone data."""
import hashlib
import json
import numpy as np

from .recordings import DB, MAX_RPM, MODEL, STEPS, histories, rated_windows, stable_intervals

QUIET_REFERENCE_FLOOR = .27  # Top of the low-speed band used for the room fit.


def fit(sessions, audit, ratings):
    source = ratings["measuredSession"]
    groups, labels = rated_windows(sessions[source], ratings)
    if len(labels) != 4 or not set(labels) <= {"Unnoticed", "Noticeable", "Too loud"}:
        raise ValueError("Expected four labels in the legacy recording manifest")
    split = audit[source]["started"]
    training = {k: v for k, v in sessions.items() if audit[k]["started"] <= split}
    test = {k: v for k, v in sessions.items() if k not in training}
    for k in sessions:
        audit[k]["partition"] = "fit" if k in training else "holdout"

    # Learn the paired speed curve from *paired* recordings only. A failed
    # session may contain intact intervals. It never becomes a completed sweep.
    mac, reference_bands = [[] for _ in STEPS], [[] for _ in STEPS]
    individual = [[], []]
    for key, rows in sessions.items():
        intervals = list(stable_intervals(rows))
        both = {t[0]: g for p, t, g in intervals if p == "both" and t[0] == t[1]}
        if key in training and audit[key]["version"] == 1:
            # Legacy sweeps held the other fan at hardware minimum. Only use
            # the full-speed contrast to apportion the two fans, never as v2 pairs.
            for p, t, g in intervals:
                if p in ("left", "right") and max(t) == 1 and min(t) == 0:
                    individual[t.index(1)].append(np.median([x.mac for x in g], axis=0))
                    audit[key].setdefault("fullSpeedContrast", []).append(p)
        if .25 not in both or 1 not in both or audit[key]["version"] != 2:
            continue
        rise = DB * np.median(np.mean([x.reference for x in both[1]], 0)
                              - np.mean([x.reference for x in both[.25]], 0))
        audit[key]["referenceRiseDB"] = float(rise)
        if rise < 3 or key not in training:
            continue
        if key == source:
            both = dict(zip(STEPS, groups))
        for i, speed in enumerate(STEPS):
            if speed not in both:
                continue
            spectra = [np.array([getattr(x, mic) for x in both[speed]]) for mic in ("mac", "reference")]
            # Reject changing *bands*, including speech over a steady RPM.
            if max(np.median(np.ptp(z[:, 3:30], axis=0))*DB for z in spectra) > 3:
                continue
            mac[i].append(np.median(spectra[0], axis=0))
            reference_bands[i].append(np.median(spectra[1], axis=0))
            audit[key].setdefault("pairedFit", []).append(float(speed))
    if (audit[source].get("pairedFit") != STEPS.tolist() or not all(individual)
            or min(len(mac[0]), len(mac[-1])) < 2):
        raise ValueError("Insufficient settled paired recordings, independent reference or side contrast")
    # A monotone fit prevents predicting less self-noise as either fan speeds up.
    knots = np.maximum.accumulate([np.median(z, axis=0) for z in mac], axis=0)
    ref = np.maximum.accumulate([np.median(z, axis=0) for z in reference_bands], axis=0)
    contrast = np.array([np.median(z, axis=0) for z in individual])
    # Favor bands where the listener's reference hears a fan. Ignore low
    # frequency rumble. Require masking across bands, not a single loud tone.
    weights = np.clip((ref[-1] - ref[0])*DB, 0, 15)
    weights[:3] = 0
    weights[30:] = 0
    if weights.sum() <= 0:
        raise ValueError("No reference-sensitive bands")
    weights /= weights.sum()

    # Transfer *changes* in level to the listening position, using only
    # complete audio windows with both fans near or below the quiet pair.
    reference_floor = np.median([row.reference for row in groups[0]], axis=0)
    def room_levels(data):
        pairs = []
        for key, rows in data.items():
            start = len(pairs)
            since = previous = None
            for row in rows:
                if np.any(np.maximum(row.targets, row.rpm) > QUIET_REFERENCE_FLOOR * MAX_RPM):
                    since = None
                    continue
                if since is None or row.time - previous > 1.1:
                    since = row.time
                previous = row.time
                if min(row.ends) - since >= 1.:
                    mac_db = np.clip((row.mac - knots[0]) * DB, 0, 30) @ weights
                    listener_db = (row.reference - reference_floor) @ weights * DB
                    pairs.append([mac_db, listener_db])
            audit[key]["roomWindows"] = len(pairs) - start
        if not pairs:
            raise ValueError("Need simultaneous low-speed Mac and reference audio")
        return np.array(pairs).T

    mac_db, listener_db = room_levels(training)
    if mac_db @ mac_db < 1e-8:
        raise ValueError("Insufficient room sound variation to fit the listener reference")
    scale = float(mac_db @ listener_db / (mac_db @ mac_db))
    if not 0 < scale <= 1:
        raise ValueError("Unexpected sensitivity at the listening position")
    held_mac, held_reference = room_levels(test)
    transfer = dict(train=len(mac_db), heldOut=len(held_mac), listenerScale=scale,
                    largestFitRiseDB=float(mac_db.max()),
                    forecastMAEDB=float(np.abs(held_reference - scale * held_mac).mean()),
                    unscaledMAEDB=float(np.abs(held_reference - held_mac).mean()))

    train_x, train_y = thermal_samples(training, audit)
    test_x, test_y = thermal_samples(test, audit)
    # Anchor the short forecast at the last five seconds. Differences avoid
    # carrying a high-temperature intercept into a cool, steady startup.
    trend = changes(train_x)
    coef = np.linalg.solve(trend.T @ trend + 5. * np.eye(4),
                           trend.T @ (train_y - train_x[:, 1]))
    predicted = test_x[:, 1] + changes(test_x) @ coef
    short = score(train_x, test_x, test_y, predicted)

    # Fit a bounded two-minute persistence forecast. Only two training runs
    # contain a minute of history followed by two uninterrupted minutes.
    train_long, future = thermal_samples(training, audit, horizon=120)
    test_long, actual = thermal_samples(test, audit, horizon=120)
    delta = train_long[:, 1] - train_long[:, 3]
    if delta @ delta < 1e-8:
        raise ValueError("Insufficient change to estimate thermal persistence")
    recent = float(np.clip(delta @ (future - train_long[:, 3]) / (delta @ delta), 0, 1))
    predicted = test_long[:, 3] + recent * (test_long[:, 1] - test_long[:, 3])
    long = score(train_long, test_long, actual, predicted)
    long["minuteMeanMAEC"] = float(np.abs(test_long[:, 3] - actual).mean() * 15)
    long["heldOutSessions"] = sum(audit[k]["thermalWindows120s"] > 0 for k in test)

    # Reproduce the old profile ID for migration. Archived labels and quiet
    # settings are excluded from the shared graph and runtime control.
    gains = (ref - ref[0]) @ weights * DB
    if not 0 < gains[1] < gains[2]:
        raise ValueError("The listener curve must rise from 25% through 75% to estimate speed from sound")
    config = dict(model=MODEL, version=4, maxRPM=MAX_RPM.tolist(), speeds=STEPS.tolist(),
                  recentWeight120s=recent, listenerScale=scale, startC=50., fanMarginDB=1., maskingMarginDB=3.,
                  changeBudgetDB=.6, maxAdditionalFraction=.08,
                  quietReferenceFloor=QUIET_REFERENCE_FLOOR, quietHeatThreshold=.5, quietLimit=.49,
                  ratings=labels, spectra=knots.tolist(), contrast=contrast.tolist(),
                  weights=weights.tolist(), coefficients=coef.tolist(),
                  referenceGainDB=gains.tolist())
    config["id"] = hashlib.sha256(json.dumps(config, sort_keys=True, allow_nan=False).encode()).hexdigest()
    report = dict(modelID=config["id"], ratedSession=source, verifiedSamples=sum(map(len, groups)),
                  ratings=labels, sessions=audit, pairedIntervalsPerSpeed=list(map(len, mac)),
                  thermal=short, thermal120s=long, roomTransfer=transfer)
    return config, report, test


def score(train, test, actual, predicted):
    mae = float(np.abs(predicted - actual).mean() * 15)
    baseline = float(np.abs(test[:, 1] - actual).mean() * 15)
    if not np.isfinite(mae) or mae > baseline:
        raise ValueError(f"Forecast failed held-out comparison ({mae:.3f} vs {baseline:.3f} C)")
    return dict(train=len(train), heldOut=len(test), forecastMAEC=mae, recentMeanMAEC=baseline)


def thermal_features(t, rpm):
    speed = rpm / MAX_RPM[:, None]
    return np.array([t[:, -n:].mean() for n in (1, 5, 20, 60)] +
                    [speed[:, -5:].mean() - speed.mean()])


def changes(x):
    return np.column_stack((x[:, [0, 2, 3]] - x[:, 1:2], x[:, 4]))


def thermal_samples(sessions, audit, horizon=5):
    x, y = [], []
    for key, rows in sessions.items():
        start = len(x)
        for t, rpm, _, future in histories(rows, horizon):
            x.append(thermal_features((t - 50) / 15, rpm))
            y.append((future - 50) / 15)
        audit[key]["thermalWindows" if horizon == 5 else f"thermalWindows{horizon}s"] = len(x) - start
    if not x:
        raise ValueError("Need distinct training and held-out sessions with 60 s histories")
    return np.asarray(x), np.asarray(y)


def inputs(t, rpm, mac, config, context=None):
    # The app stores the mean of 100 log-mel frames. Reduction is linear
    # and commutes with normalization. Real frame parity is tested separately.
    if context is None:
        # Passive recordings have no controller state. Use the slower observed
        # fraction and one minute of internal temperatures for standalone replay.
        context = [np.clip((rpm[:, -1] / MAX_RPM).min(), 0., .75),
                   np.clip((t.mean() - config["startC"]) / 20, 0, 1)]
    result = {name: np.asarray(value[None, ...], dtype=np.float16) for name, value in dict(
        mic_features=np.repeat(((mac + 20) / 10)[:, None], 100, axis=1),
        temp_history=(t - 50) / 15, rpm_history=(rpm - 3000) / 1500,
        prev_commands=np.zeros((2, 10)), calibration=np.array(config["contrast"]),
        cooling_context=np.asarray(context)).items()}
    result.update(fan_spectra=np.asarray(config["spectra"], dtype=np.float32),
                  band_weights=np.asarray([config["weights"]], dtype=np.float32),
                  listener=np.asarray([[*config["referenceGainDB"][1:3], config["listenerScale"]]], dtype=np.float32))
    return result
