"""Read-only integration tests for the M1 Max journals and personal profile."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from macfan.personal import fit
from macfan.recordings import histories, parse, rated_windows, read_sessions


class RecordingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = Path.home() / "Library/Application Support/MacFan/Calibration"
        files = list(directory.glob("*/listening-ratings.json"))
        if not files:
            raise unittest.SkipTest("Local personal data unavailable")
        if len(files) != 1:
            raise ValueError("Expected one confirmed ratings file for this personal beta")
        cls.sessions, cls.audit, cls.ratings = read_sessions(directory, files[0])
        cls.rated = cls.sessions[cls.ratings["measuredSession"]]
        with files[0].with_name("measurements.jsonl").open() as journal:
            cls.row = next(r for r in map(json.loads, journal) if r["hostTime"] == cls.rated[0].time)

    def test_sensor_rejections(self):
        row = deepcopy(self.row)
        self.assertIsNotNone(parse(row, (0, 0))[0])
        self.assertEqual(parse(row, (0, row["reference"]["endFrame"]))[1], "stale or duplicate")
        for key, value, reason in (
            ("mel", [0.] * 39, "invalid spectrum"), ("mel", [np.nan] * 40, "invalid spectrum"),
            ("peak", 1., "silence or clipping"), ("rmsDBFS", -120., "silence or clipping"),
            ("hostEndTime", row["mac"]["hostEndTime"] - 1, "clock skew"),
        ):
            changed = deepcopy(row)
            changed["reference"][key] = value
            self.assertEqual(parse(changed, (0, 0))[1], reason)
        changed = deepcopy(row)
        changed["telemetry"]["temperatures"]["gpuTemp"] = 9.199999809
        self.assertEqual(parse(changed, (0, 0))[1], "invalid temperature")
        row["fans"]["leftActualRPM"] = 0
        self.assertEqual(parse(row, (0, 0))[1], "out-of-range RPM")

    def test_rating_alignment(self):
        groups, labels = rated_windows(self.rated, self.ratings)
        self.assertEqual(list(map(len, groups)), [10] * 4)
        ordered = sorted(self.ratings["ratings"], key=lambda item: item["speedPercent"])
        self.assertEqual(labels, [item["rating"] for item in ordered])
        for field in ["meanActualRPM", "sampleRangeHostTime"]:
            bad = deepcopy(self.ratings)
            bad["ratings"][1][field][0] += 1
            with self.assertRaises(ValueError):
                rated_windows(self.rated, bad)

    def test_gaps_do_not_become_histories(self):
        start = self.rated[0].time
        short = [r for r in self.rated if r.time - start < 80]
        self.assertGreater(len(list(histories(short))), 0)
        interrupted = [r for r in short if not 30 <= r.time - start < 35]
        self.assertEqual(len(list(histories(interrupted))), 0)

    def test_two_minute_forecast_needs_uninterrupted_future(self):
        longest = max(self.sessions.values(), key=len)
        start = longest[0].time
        rows = [r for r in longest if r.time - start < 185]
        self.assertGreater(len(list(histories(rows, horizon=120))), 0)
        interrupted = [r for r in rows if not 150 <= r.time - start < 155]
        self.assertEqual(len(list(histories(interrupted, horizon=120))), 0)
        self.assertGreater(len(list(histories(interrupted))), 0)

    def test_holdout_isolated_from_fit(self):
        cfg, report, test = fit(self.sessions, deepcopy(self.audit), self.ratings)
        self.assertGreater(report["thermal"]["heldOut"], 0)
        self.assertGreater(report["thermal120s"]["heldOutSessions"], 0)
        self.assertGreater(report["roomTransfer"]["heldOut"], 0)
        self.assertLess(report["roomTransfer"]["forecastMAEDB"], report["roomTransfer"]["unscaledMAEDB"])
        self.assertTrue(0 < cfg["listenerScale"] <= 1)
        self.assertTrue(0 <= cfg["recentWeight120s"] <= 1)
        self.assertNotIn(self.ratings["measuredSession"], test)
        self.assertTrue(all("pairedFit" not in report["sessions"][key] for key in test))
        altered = deepcopy(self.sessions)
        for key in test:
            for row in altered[key]:
                row.mac += 1.
                row.reference += .2
        second, _, _ = fit(altered, deepcopy(self.audit), self.ratings)
        self.assertEqual(cfg, second)
        self.assertTrue((np.diff(cfg["spectra"], axis=0) >= 0).all())


if __name__ == "__main__":
    unittest.main()
