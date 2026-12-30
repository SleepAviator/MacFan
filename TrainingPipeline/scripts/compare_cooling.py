"""Compare preselected Observe/Adaptive windows or inspect fan response in local logs."""

import argparse
import csv
from collections import defaultdict
from datetime import datetime
import json
from math import isfinite
from pathlib import Path
from statistics import mean


def second(stamp):
    if not isinstance(stamp, str):
        raise ValueError("Missing or invalid timestamp")
    value = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    if value.tzinfo is None or value.microsecond:
        raise ValueError("Expected whole seconds with a time zone")
    return int(value.timestamp())


def number(value):
    if isinstance(value, bool) or value is None:
        raise ValueError("Missing or invalid measurement")
    result = float(value)
    if not isfinite(result):
        raise ValueError("Nonfinite measurement")
    return result


def check_rpm(values, limits):
    # Swift writes two integer RPMs in left/right order. A string or object
    # with two elements must never masquerade as a pair of sensor values.
    if not isinstance(values, list) or len(values) != 2 or any(
            type(r) is not int or not 0 <= r <= cap for r, cap in zip(values, limits)):
        raise ValueError("Invalid fan RPM readings")


def check_reading(event):
    check_rpm(event["actualRPM"], (5929, 6391))
    cpu, gpu = number(event["cpuC"]), number(event["gpuC"])
    if not 0 < cpu < 125 or not 0 < gpu < 125 or abs(gpu - 9.2) <= 0.001:
        raise ValueError("Invalid temperature reading")
    if event["event"] == "acknowledged" and max(cpu, gpu) >= 85:
        raise ValueError("Boost at or above the Adaptive thermal limit")
    if "measuredSpeedChangeDB" in event and not 0 <= number(event["measuredSpeedChangeDB"]) <= 0.6:
        raise ValueError("Measured RPM outside the estimated ceiling")


def check_command(event):
    check_reading(event)
    if event.get("historySamples") != 60:
        raise ValueError("Incomplete sensor history on an acknowledged command")
    check_rpm(event["baselineRPM"], (5779, 6241))
    check_rpm(event["acknowledgedRPM"], (4334, 4681))
    if event.get("targetRPM") is not None:
        check_rpm(event["targetRPM"], (5779, 6241))
    if any(not 1200 <= base < rpm for base, rpm in zip(event["baselineRPM"], event["acknowledgedRPM"])):
        raise ValueError("Invalid boost relative to automatic baseline")
    if number(event["maskingBudgetDB"]) <= 0 or any(
            not 0 <= number(event[k]) <= 0.6 for k in ("estimatedChangeDB", "guardedChangeDB")):
        raise ValueError("Unmasked command or estimated increase outside the ceiling")
    if "guardedMaskingDB" in event and not 0 <= number(event["guardedMaskingDB"]) <= number(event["maskingBudgetDB"]):
        raise ValueError("Guarded masking exceeds the measured room allowance or is negative")


def fan_response(events):
    """Count sampled rotor response while the preceding target is still in effect."""
    previous, previous_time = None, None
    runs = commands = matched = both = streak = longest = 0
    peak_guarded = peak_measured = None
    measured_count = 0
    totals, over_last, over_high = [0, 0], [0, 0], [0, 0]
    for event in events:
        if event["event"] != "acknowledged":
            previous = None
            streak = 0
            continue
        if event["mode"] != "Adaptive":
            raise ValueError("Acknowledged command outside Adaptive")
        check_command(event)
        commands += 1
        peak_guarded = max(peak_guarded or 0, number(event["guardedChangeDB"]))
        now = second(event["timestamp"])
        if previous is not None and now < previous_time:
            raise ValueError("Out-of-order fan readings")
        if previous is None or now - previous_time > 1:
            runs += 1
            streak = 0
            high = [0, 0]
        else:
            # A snapshot precedes its command. At a downstep, comparing the
            # rotor with the new target would count normal coast as overshoot.
            target = previous["acknowledgedRPM"]
            report = event.get("targetRPM")
            baseline = previous["baselineRPM"]
            if event["baselineRPM"] != baseline:
                raise ValueError("Automatic baseline changed during a boost")
            if report is not None and any(abs(r - t) > 5 for r, t in zip(report, target)):
                raise ValueError("Reported target differs from the previous acknowledgement")
            if report is not None:
                matched += 1
                if "measuredSpeedChangeDB" in event:
                    peak_measured = max(peak_measured or 0, number(event["measuredSpeedChangeDB"]))
                    measured_count += 1
                delta = [r - b for r, b in zip(event["actualRPM"], baseline)]
                for side, rpm in enumerate(event["actualRPM"]):
                    totals[side] += delta[side]
                    over_last[side] = max(over_last[side], rpm - target[side])
                    over_high[side] = max(over_high[side], rpm - high[side])
                if min(delta) >= 25:
                    both += 1
                    streak += 1
                    longest = max(longest, streak)
                else:
                    streak = 0
            else:
                streak = 0
        # Include the new command only after scoring the preceding snapshot.
        high = [max(a, b) for a, b in zip(high, event["acknowledgedRPM"])]
        previous, previous_time = event, now
    return dict(boostRuns=runs, matchedReadings=matched, commandsWithoutFollowup=commands - matched,
                bothAtLeast25RPM=both, longestConsecutiveReadings=longest,
                meanIncreaseRPM=[round(total / matched, 3) for total in totals] if matched else None,
                maxAboveLastTargetRPM=over_last if matched else None,
                maxAboveRunHighRPM=over_high if matched else None,
                peakGuardedChangeDB=peak_guarded, peakMeasuredSpeedChangeDB=peak_measured,
                measuredSpeedEstimates=measured_count)


def summarize(seconds, logs, mode, surface):
    times = sorted(seconds)
    if len(times) < 130 or times[-1] - times[0] + 1 != len(times):
        raise ValueError("Need 10 baseline seconds and at least 120 test seconds without gaps")
    samples = defaultdict(list)
    commands = manual = 0
    in_control = False
    for index, t in enumerate(times):
        row = seconds[t]
        if row["automatic"] not in ("0", "1"):
            raise ValueError("Missing independent control-mode readback")
        active = row["automatic"] == "0"
        if active and (mode == "Observe" or index < 10 or t == times[-1]):
            raise ValueError("Automatic mode unconfirmed at baseline, in Observe or at the end")
        manual += active
        for key in ("cpuW", "gpuW"):
            power = number(row[key])
            if power < 0:
                raise ValueError("Negative processor power")
            samples[key].append(power)
        if surface:
            value = number(row["surfaceC"])
            if not 0 < value < 125:
                raise ValueError("Invalid surface temperature")
            samples["surfaceC"].append(value)
        events = logs[t]
        # The first 10 seconds in both arms are collected in Observe. The
        # Adaptive arm can begin boosting immediately after that boundary.
        expected = "Observe" if index < 10 else mode
        allowed = {"automatic", "wouldBoost"} if expected == "Observe" else {
            "automatic", "preparing", "acknowledged", "restored"}
        if any(e["mode"] != expected or e["event"] not in allowed for e in events):
            raise ValueError("Mixed modes, interruption or control failure in window")
        if active and not in_control and not any(e["event"] == "preparing" for e in events):
            raise ValueError("Manual fan control outside a MacFan session")
        for e in events:
            if e["event"] == "preparing":
                if in_control:
                    raise ValueError("Missing confirmed handback before new session")
                in_control = True
            elif e["event"] == "acknowledged":
                if not in_control:
                    raise ValueError("Boost without confirmed preparation")
                if not active:
                    raise ValueError("Boost without a matching control window")
            elif e["event"] == "restored":
                if not in_control:
                    raise ValueError("Handback without a matching control window")
                in_control = False
            elif in_control:
                raise ValueError("Missing confirmed handback before automatic control")
        decisions = [e for e in events if e["event"] != "restored"]
        if not 1 <= len(decisions) <= 3 or any(e["historySamples"] != 60 for e in decisions):
            raise ValueError("Missing telemetry or incomplete history")
        for e in decisions:
            # Automatic holds omit unavailable sensor values from the JSON log.
            for key in ("cpuC", "gpuC", "actualRPM"):
                if e.get(key) is None:
                    raise ValueError(f"Missing {key} in {expected} at {e['timestamp']}")
            check_reading(e)
            commands += e["event"] == "acknowledged"
        for key in ("cpuC", "gpuC"):
            samples[key].append(mean(number(e[key]) for e in decisions))
        for side, key in enumerate(("leftRPM", "rightRPM")):
            samples[key].append(mean(number(e["actualRPM"][side]) for e in decisions))
    if mean(samples["cpuW"]) <= 0:
        raise ValueError("Missing CPU power or placeholder data")
    if in_control:
        raise ValueError("Missing confirmed handback")
    return samples, commands, manual


def throughput(seconds):
    """Average completed units per second, excluding the automatic baseline."""
    total = 0
    for index, t in enumerate(sorted(seconds)):
        count = str(seconds[t].get("completedUnits", ""))
        if not count.isascii() or not count.isdecimal():
            raise ValueError("Expected a nonnegative integer completedUnits for every second")
        if index >= 10:
            total += int(count)
    return total / (len(seconds) - 10)


def decisions(log_files):
    last = None
    for lines in log_files:
        for line in lines:
            event = json.loads(line)
            if not isinstance(event, dict) or not event.get("mode") or not event.get("event"):
                raise ValueError("Expected a MacFan decision record")
            t = second(event["timestamp"])
            if last is not None and t < last:
                raise ValueError("Decision logs must be in time order, oldest first")
            last = t
            yield event
    if last is None:
        raise ValueError("No MacFan decisions")


def compare(rows, log_files):
    windows = defaultdict(lambda: defaultdict(dict))
    logs = {}
    for row in rows:
        t = second(row["timestamp"])
        if t in logs or not row["pair"].strip():
            raise ValueError("Overlapping seconds or missing pair ID")
        logs[t] = []
        windows[row["pair"]][row["mode"]][t] = row
    if not windows:
        raise ValueError("No workload samples")
    for event in decisions(log_files):
        t = second(event["timestamp"])
        if t in logs:
            logs[t].append(event)
    pairs = []
    for pair, modes in windows.items():
        if set(modes) != {"Observe", "Adaptive"} or len(modes["Observe"]) != len(modes["Adaptive"]):
            raise ValueError("Each pair requires equal Observe and Adaptive durations")
        surface = any("surfaceC" in row for arm in modes.values() for row in arm.values())
        if surface and any("surfaceC" not in row for arm in modes.values() for row in arm.values()):
            raise ValueError("Expected surfaceC in both arms for every second")
        auto, _, _ = summarize(modes["Observe"], logs, "Observe", surface)
        adaptive, commands, manual = summarize(modes["Adaptive"], logs, "Adaptive", surface)
        n = len(auto["cpuW"])
        for key in ("cpuW", "gpuW"):
            for start in [0, *range(10, n, 30)]:
                end = 10 if start == 0 else start + 30
                a, b = (mean(s[key][start:end]) for s in (auto, adaptive))
                if abs(a - b) > max(0.5, 0.1 * a):
                    raise ValueError(f"Unmatched {key} in pair {pair} at second {start}")
        delta = {}
        for key, tolerance in (("cpuC", 2), ("gpuC", 2), ("leftRPM", 150), ("rightRPM", 150), ("surfaceC", 1)):
            if key == "surfaceC" and not surface:
                continue
            a, b = auto[key], adaptive[key]
            baseline = mean(b[:10]) - mean(a[:10])
            if abs(baseline) > tolerance:
                raise ValueError(f"Unmatched {key} baseline in pair {pair}")
            period = slice(10, None) if key.endswith("RPM") else slice(-30, None)
            delta[key] = round(mean(b[period]) - mean(a[period]) - baseline, 3)
        events = (event for t in sorted(modes["Adaptive"]) for event in logs[t])
        result = dict(pair=pair, testSeconds=n - 10, commands=commands, manualSamples=manual,
                      fanResponse=fan_response(events),
                      changeVersusAutomatic=delta)
        if any("completedUnits" in row for arm in modes.values() for row in arm.values()):
            observe_rate = throughput(modes["Observe"])
            adaptive_rate = throughput(modes["Adaptive"])
            result["throughput"] = dict(
                observeUnitsPerSecond=observe_rate, adaptiveUnitsPerSecond=adaptive_rate,
                differenceUnitsPerSecond=adaptive_rate - observe_rate)
        pairs.append(result)
    return pairs


def log_lines(path):
    with path.open(encoding="utf-8") as source:
        yield from source


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fan-response-only", action="store_true",
                        help="Read only decision logs. No workload comparison or temperature deltas.")
    parser.add_argument("files", type=Path, nargs="+", help="Workload CSV (unless logs only), then oldest log first")
    args = parser.parse_args()
    if not args.fan_response_only and len(args.files) < 2:
        parser.error("Expected a workload CSV and at least one decision log")
    try:
        if args.fan_response_only:
            results = dict(fanResponse=fan_response(decisions(log_lines(p) for p in args.files)))
        else:
            with args.files[0].open(newline="", encoding="utf-8") as source:
                results = compare(csv.DictReader(source), (log_lines(p) for p in args.files[1:]))
    except (KeyError, ValueError, TypeError, OverflowError, OSError, csv.Error) as exc:
        parser.error(f"Cannot compare runs. {exc}")
    print(json.dumps(results, indent=2, allow_nan=False))
