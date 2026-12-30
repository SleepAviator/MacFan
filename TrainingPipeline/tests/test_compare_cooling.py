"""Synthetic control and workload samples. No sensor, microphone or app access."""

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compare_cooling import compare, decisions, fan_response


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.rows, self.logs = [], []
        for index in range(260):
            time = datetime.fromtimestamp(index, timezone.utc).isoformat()
            adaptive = index >= 130
            mode = "Adaptive" if adaptive else "Observe"
            boost = 141 <= index < 151
            self.rows.append(dict(timestamp=time, pair="A", mode=mode, cpuW="18.5", gpuW="8.2",
                                  automatic="0" if boost else "1"))
            event = dict(timestamp=time, mode="Observe" if index < 140 else mode, historySamples=60, event="automatic",
                         cpuC=70 + int(adaptive) - 2 * int(index >= 230), gpuC=67.5,
                         actualRPM=[3200, 3500])
            if index == 140:
                event.update(event="preparing")
            elif boost:
                event.update(event="acknowledged", actualRPM=[3320, 3740],
                             baselineRPM=[3200, 3500], acknowledgedRPM=[3330, 3750],
                             maskingBudgetDB=2, estimatedChangeDB=0.2, guardedChangeDB=0.6)
            self.logs.append(event)

    def handback(self):
        self.logs.insert(151, dict(mode="Adaptive", timestamp=self.rows[151]["timestamp"], event="restored"))

    def result(self):
        return compare(self.rows, [map(json.dumps, self.logs)])[0]

    def test_measured_rpm_and_changes_relative_to_baseline(self):
        self.handback()
        pair = self.result()
        self.assertEqual(pair["commands"], 10)
        self.assertEqual(pair["changeVersusAutomatic"], dict(cpuC=-2, gpuC=0, leftRPM=10, rightRPM=20))
        for i, row in enumerate(self.rows):
            row["surfaceC"] = 36.5 - 0.5 * (i >= 230)
        self.assertEqual(self.result()["changeVersusAutomatic"]["surfaceC"], -0.5)

    def test_preview_and_zero_boost_remain_in_comparison(self):
        self.logs[14]["event"] = "wouldBoost"
        for i in range(140, 151):
            self.rows[i]["automatic"] = "1"
            self.logs[i].update(event="automatic", actualRPM=[3200, 3500])
        pair = self.result()
        self.assertEqual(pair["commands"], 0)
        self.assertEqual(pair["fanResponse"]["boostRuns"], 0)
        self.assertIsNone(pair["fanResponse"]["meanIncreaseRPM"])
        self.assertIsNone(pair["fanResponse"]["maxAboveRunHighRPM"])
        self.assertIsNone(pair["fanResponse"]["peakGuardedChangeDB"])

    def test_rotor_feedback_uses_the_previous_target_across_a_downstep(self):
        self.handback()
        self.logs[141].update(actualRPM=[3200, 3500], targetRPM=[3200, 3500])
        for i in range(142, 151):
            self.logs[i]["targetRPM"] = self.logs[i - 1]["acknowledgedRPM"]
            self.logs[i]["acknowledgedRPM"] = [3250, 3550]
        self.logs[145]["actualRPM"] = [3224, 3740]
        self.logs[143]["measuredSpeedChangeDB"] = 0.24
        self.logs[144]["measuredSpeedChangeDB"] = 0.11
        report = self.result()["fanResponse"]
        self.assertEqual(report, dict(boostRuns=1, matchedReadings=9, commandsWithoutFollowup=1,
                                      bothAtLeast25RPM=8, longestConsecutiveReadings=5,
                                      meanIncreaseRPM=[109.333, 240], maxAboveLastTargetRPM=[70, 190],
                                      maxAboveRunHighRPM=[0, 0], peakGuardedChangeDB=0.6,
                                      peakMeasuredSpeedChangeDB=0.24, measuredSpeedEstimates=2))
        self.logs[142]["targetRPM"] = [3335, 3745]
        self.assertEqual(self.result()["fanResponse"], report)
        self.logs[142]["targetRPM"] = [3336, 3750]
        with self.assertRaisesRegex(ValueError, "previous acknowledgement"):
            self.result()

    def test_feedback_ends_at_handback_and_missing_samples_do_not_extend_runs(self):
        self.handback()
        self.assertIsNone(self.result()["fanResponse"]["meanIncreaseRPM"])
        for e in self.logs[141:151]:
            e["targetRPM"] = [3330, 3750]
        self.logs[145].pop("targetRPM")
        self.assertEqual(self.result()["fanResponse"]["matchedReadings"], 8)
        run = self.logs[141:146]
        self.assertEqual(fan_response([*run, self.logs[151], self.logs[146]])["boostRuns"], 2)
        self.assertEqual(fan_response([run[0], run[2]])["matchedReadings"], 0)
        self.assertEqual(fan_response([run[0], self.logs[151], run[1]])["matchedReadings"], 0)
        # Two decisions can share a whole-second timestamp.
        run[1]["timestamp"] = run[0]["timestamp"]
        self.assertEqual(fan_response(run[:2])["matchedReadings"], 1)
        self.logs[146]["baselineRPM"] = [3201, 3500]
        with self.assertRaisesRegex(ValueError, "baseline changed"):
            fan_response(self.logs[145:147])

    def test_rotated_logs_use_only_prior_targets_in_the_same_boost(self):
        first, second, third, fourth, fifth = self.logs[141:146]
        second.update(targetRPM=[3330, 3750], actualRPM=[3363, 3795], acknowledgedRPM=[3600, 3900])
        third.update(targetRPM=[3600, 3900], actualRPM=[3578, 3868])
        fourth.update(targetRPM=[3330, 3750], actualRPM=[3500, 3810])
        fifth.update(targetRPM=[3330, 3750], actualRPM=[3400, 3815])
        files = [[json.dumps(first)], list(map(json.dumps, [second, third, fourth]))]
        report = fan_response(decisions(files))
        self.assertEqual(report["maxAboveLastTargetRPM"], [170, 60])
        self.assertEqual(report["maxAboveRunHighRPM"], [33, 45])
        self.assertEqual(report["matchedReadings"], 3)
        with self.assertRaisesRegex(ValueError, "oldest first"):
            fan_response(decisions(reversed(files)))
        for events in ([first, second, {"event": "restored"}, fourth, fifth], [first, second, fourth, fifth]):
            report = fan_response(events)
            self.assertIsNone(report["peakMeasuredSpeedChangeDB"])
            self.assertEqual(report["boostRuns"], 2)
            self.assertEqual(report["maxAboveRunHighRPM"], [70, 65])
            self.assertEqual(report["matchedReadings"], 2)
            self.assertEqual(report["longestConsecutiveReadings"], 1)

    def test_log_only_report_rejects_malformed_readings_and_unsafe_commands(self):
        first, second = self.logs[141:143]
        second["targetRPM"] = first["acknowledgedRPM"]
        for key, value in (("actualRPM", "12"), ("actualRPM", [3200]), ("actualRPM", [True, 3210]),
                           ("targetRPM", [3330, 3750, 0]), ("baselineRPM", [0, 0]),
                           ("acknowledgedRPM", [4335, 4681]), ("gpuC", 9.2), ("cpuC", 85),
                           ("guardedChangeDB", 0.60001), ("maskingBudgetDB", 0),
                           ("guardedMaskingDB", -0.1), ("guardedMaskingDB", 2.01),
                           ("measuredSpeedChangeDB", 0.61), ("mode", "Observe"), ("historySamples", 59)):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                fan_response([first, {**second, key: value}])
        for budget in (0, 1.5, 2):
            result = fan_response([first, {**second, "guardedMaskingDB": budget}])
            self.assertEqual(result["matchedReadings"], 1)
        for lines in ([], ["{}"], ["[]"], ['{"mode": "Adaptive"}']):
            with self.subTest(lines=lines), self.assertRaises(ValueError):
                fan_response(decisions([lines]))

    def test_partial_surface_data_cannot_disappear_or_count_as_a_measurement(self):
        self.handback()
        for row in self.rows[130:]:
            row["surfaceC"] = "36"
        with self.assertRaisesRegex(ValueError, "surfaceC"):
            self.result()
        for row in self.rows[:130]:
            row["surfaceC"] = "36"
        for invalid in (True, None, "", "nan", "0"):
            self.rows[12]["surfaceC"] = invalid
            with self.assertRaises(ValueError):
                self.result()

    def test_throughput_uses_completed_work_during_the_test_only(self):
        self.handback()
        self.assertNotIn("throughput", self.result())
        for i, row in enumerate(self.rows):
            row["completedUnits"] = 500 if i % 130 < 10 else (22 if i >= 140 else 20)
        self.assertEqual(self.result()["throughput"], dict(
            observeUnitsPerSecond=20, adaptiveUnitsPerSecond=22, differenceUnitsPerSecond=2))
        # A workload that completes no units in Observe still has a defined rate.
        for row in self.rows[:130]:
            row["completedUnits"] = 0
        self.assertEqual(self.result()["throughput"]["differenceUnitsPerSecond"], 22)
        for row in self.rows[140:]:
            row["cpuW"] = 30
        with self.assertRaisesRegex(ValueError, "Unmatched cpuW"):
            self.result()

    def test_partial_or_invalid_work_counters_are_rejected(self):
        self.handback()
        for row in self.rows:
            row["completedUnits"] = "3"
        del self.rows[45]["completedUnits"]
        with self.assertRaisesRegex(ValueError, "completedUnits"):
            self.result()
        for value in ("-1", "NaN", "inf", "", "1.5", "2e3", "1_000", None):
            with self.subTest(value=value):
                self.rows[45]["completedUnits"] = value
                with self.assertRaisesRegex(ValueError, "completedUnits"):
                    self.result()

    def test_invalid_or_unmatched_data_cannot_support_a_cooling_claim(self):
        self.handback()
        for index, field, value in [(0, "automatic", "0"), (259, "automatic", "0"),
                                    (10, "timestamp", self.rows[0]["timestamp"]),
                                    (35, "cpuW", "NaN"), (36, "gpuW", "-1"), (15, "pair", "B")]:
            with self.subTest(field=field, index=index):
                original = self.rows[index][field]
                self.rows[index][field] = value
                with self.assertRaises(ValueError):
                    self.result()
                self.rows[index][field] = original
        for i in range(200, 230):
            self.rows[i]["cpuW"] = 25
        with self.assertRaisesRegex(ValueError, "Unmatched cpuW"):
            self.result()

    def test_failed_control_or_missing_sensors_rejected(self):
        with self.assertRaisesRegex(ValueError, "Missing confirmed handback"):
            self.result()
        self.handback()
        for index, field, value in [(0, "event", "acknowledged"), (145, "guardedChangeDB", 0.60001),
                                    (146, "maskingBudgetDB", 0), (147, "gpuC", 9.2),
                                    (145, "cpuC", 85), (145, "gpuC", 86),
                                    (149, "event", "paused"), (151, "event", "failed"),
                                    (140, "event", "automatic"), (146, "acknowledgedRPM", [3200, 3750]),
                                    (146, "event", "automatic"), (146, "measuredSpeedChangeDB", 0.7),
                                    (20, "historySamples", 59), (191, "actualRPM", [-1, 3200])]:
            with self.subTest(field=field):
                original = self.logs[index].copy()
                self.logs[index][field] = value
                with self.assertRaises(ValueError):
                    self.result()
                self.logs[index] = original
        self.logs.pop()
        with self.assertRaisesRegex(ValueError, "Missing telemetry"):
            self.result()

    def test_independent_control_readback_must_match_each_window(self):
        self.handback()
        self.rows[180]["automatic"] = "0"
        with self.assertRaisesRegex(ValueError, "outside a MacFan session"):
            self.result()
        self.rows[180]["automatic"] = "1"
        for row in self.rows:
            row["automatic"] = "1"
        with self.assertRaisesRegex(ValueError, "matching control window"):
            self.result()

    def test_one_manual_read_cannot_cover_a_full_boost(self):
        self.handback()
        self.rows[145]["automatic"] = "1"
        with self.assertRaisesRegex(ValueError, "matching control window"):
            self.result()

    def test_missing_temperature_in_a_real_automatic_hold_rejects_the_pair(self):
        self.handback()
        sample = self.logs[200]
        sample.pop("gpuC")
        sample["reason"] = "GPU temperature unavailable. macOS has priority."
        with self.assertRaisesRegex(ValueError, "Missing gpuC in Adaptive"):
            self.result()

    def test_no_boost_after_preparation_stays_in_the_sample(self):
        self.handback()
        for i in range(141, 151):
            self.rows[i]["automatic"] = "1"
            self.logs[i].update(event="automatic", actualRPM=[3200, 3500])
        self.logs.insert(141, self.logs.pop(151))
        self.logs[141]["timestamp"] = self.rows[141]["timestamp"]
        self.rows[140]["automatic"] = "0"
        self.assertEqual(self.result()["commands"], 0)
