"""Import MacFan's own time-aligned measurements. Source sessions are immutable."""
from collections import Counter
from dataclasses import dataclass
from itertools import groupby
import json
from pathlib import Path

import numpy as np

MODEL = "MacBookPro18,4"
MAX_RPM = np.array([5779, 6241])
STEPS = np.array([.25, .5, .75, 1.])
DB = 10 / np.log(10)


@dataclass
class Sample:
    time: float
    phase: str
    request: tuple
    ends: tuple
    rpm: np.ndarray
    targets: np.ndarray
    temps: np.ndarray
    mac: np.ndarray
    reference: np.ndarray


def parse(row, last_frames):
    if row.get("telemetryError") or not row.get("telemetry") or not row.get("fans"):
        return None, "missing telemetry"
    now = row["hostTime"]
    mics = [row["mac"], row["reference"]]
    ends = tuple(m["hostEndTime"] for m in mics)
    if abs(ends[0] - ends[1]) >= .5:
        return None, "clock skew"
    for mic, last in zip(mics, last_frames):
        if mic["endFrame"] <= last or not all(-.1 <= now - mic[k] < 2
                for k in ("receivedHostTime", "hostEndTime")):
            return None, "stale or duplicate"
        if not (0 < mic["peak"] < .999 and -110 < mic["rmsDBFS"] < 0):
            return None, "silence or clipping"
        if len(mic["mel"]) != 40 or not np.isfinite(mic["mel"]).all():
            return None, "invalid spectrum"
    t = row["telemetry"]["temperatures"]
    temps = np.array([t["cpuTemp"], t["gpuTemp"], *t["coreTemps"], *t["efficiencyTemps"]])
    if (len(t["coreTemps"]) != 8 or temps.shape != (12,) or abs(t["gpuTemp"] - 9.2) <= .001
            or not ((temps > 0) & (temps < 125)).all()):
        return None, "invalid temperature"
    rpm, targets = (np.array([row["fans"][side + key] for side in ("left", "right")])
                    for key in ("ActualRPM", "TargetRPM"))
    if not ((rpm > 0) & (rpm <= MAX_RPM + 150) & (targets >= 1200) & (targets <= MAX_RPM)).all():
        return None, "out-of-range RPM"
    return Sample(now, row["phase"], tuple(row.get("requestedTargets") or ()), ends, rpm, targets,
                  temps, *(np.asarray(m["mel"]) for m in mics)), None


def read_sessions(root, ratings_path):
    ratings = json.loads(ratings_path.read_text())
    source = ratings["measuredSession"]
    if ratings["model"] != MODEL or ratings_path.parent.name != source or ratings["kind"] != "listening-ratings":
        raise ValueError("Ratings do not match the target Mac or recording directory")
    sessions, audit = {}, {}
    for file in sorted(root.glob("*/session.json")):
        key = file.parent.name
        report = json.loads(file.read_text())
        entry = audit[key] = dict(version=report["version"], status=report["status"],
                                  warnings=report["warnings"], started=report["startedAt"])
        if (report["status"] in ("recording", "cancelled") or report["version"] not in (1, 2)
                or report["builtIn"]["name"] != ratings["builtIn"] or not report["builtIn"]["isBuiltIn"]
                or report["reference"]["name"] != ratings["reference"] or report["reference"]["isBuiltIn"]):
            entry["excluded"] = "different devices, unfinished or cancelled"
            continue
        rows, rejected = [], Counter()
        frames = (0, 0)
        with file.with_name("measurements.jsonl").open() as lines:
            for line in lines:
                raw = json.loads(line)
                row, reason = parse(raw, frames)
                if reason:
                    rejected[reason] += 1
                    continue
                if rows and row.time <= rows[-1].time:
                    raise ValueError(f"Nonmonotonic journal {key}")
                rows.append(row)
                frames = raw["mac"]["endFrame"], raw["reference"]["endFrame"]
        entry.update(accepted=len(rows), rejected=dict(rejected))
        if not rows or np.median([x.reference[3:30] for x in rows])*DB < -84:
            entry["excluded"] = "empty or weak reference"
            continue
        sessions[key] = rows
    if source not in sessions or audit[source]["version"] != 2:
        raise ValueError("No matching paired session for the saved ratings")
    return sessions, audit, ratings


def stable_intervals(rows):
    """Use only complete, settled 1 s audio windows, with a contiguous RPM history."""
    for (phase, requested), group in groupby(rows, key=lambda x: (x.phase, x.request)):
        if phase not in ("left", "right", "both") or len(requested) != 2:
            continue
        expected = np.maximum(1200, np.rint(MAX_RPM * requested))
        stable = []
        for row in group:
            if stable and row.time - stable[-1].time > 1.1:
                stable = []
            if (np.max(abs(row.targets - expected)) > 5 or np.max(abs(row.rpm - expected)) > 150
                    or row.temps.max() >= 90):
                stable = []
                continue
            stable.append(row)
        settled = [r for r in stable if min(r.ends) - stable[0].time >= 1]
        if len(settled) >= 10:
            yield phase, requested, settled


def rated_windows(rows, ratings):
    result = []
    intervals = {t[0]: g for p, t, g in stable_intervals(rows) if p == "both" and t[0] == t[1]}
    records = sorted(ratings["ratings"], key=lambda r: r["speedPercent"])
    if [r["speedPercent"] for r in records] != [25, 50, 75, 100]:
        raise ValueError("Four unique ratings are required")
    for s, r in zip(STEPS, records):
        a, b = r["sampleRangeHostTime"]
        samples = [x for x in intervals.get(s, []) if a <= x.time <= b]
        if (len(samples) != 10 or samples[0].time != a or samples[-1].time != b
                or not np.array_equal(np.rint(np.mean([x.rpm for x in samples], axis=0)), r["meanActualRPM"])):
            raise ValueError(f"Missing verified RPM or paired audio for {s:.0%}")
        result.append(samples)
    return result, [r["rating"] for r in records]


def histories(rows, horizon=5):
    """One prediction per second. Never interpolate across sessions or sensor gaps."""
    time = np.array([r.time for r in rows])
    values = np.array([np.r_[r.temps, r.rpm] for r in rows])
    for end in np.arange(time[0] + 59, time[-1] - horizon, 1):
        # Trailing sample at each second, as in the live 1 Hz telemetry buffer.
        grid = end + np.arange(-59, horizon + 1)
        ids = time.searchsorted(grid, side="right") - 1
        if ids.min() < 0 or np.max(grid - time[ids]) > 1.5 or np.max(np.diff(time[ids[0]:ids[-1]+1])) > 2:
            continue
        seq = values[ids]
        yield seq[:60, :12].T, seq[:60, 12:].T, rows[ids[59]].mac, seq[60:, :12].mean()
