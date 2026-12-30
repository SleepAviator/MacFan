# MacFan Build 28 verification

This report covers the [source tree](../README.md#build-the-local-app) for the 14-inch M1 Max. The v1.0.0 disk image contains Build 21.

## What passed

| Check | Result | Scope |
| --- | --- | --- |
| Release configuration | 75 Swift tests passed in each of two runs | Default fixtures, then a local profile override. Recording replays used private inputs locally. |
| Analysis tools | 20 Python tests passed | Synthetic comparisons and read-only recording checks |
| Clean checkout without private data | 72 Swift and 15 Python tests passed | Three Swift replay tests and the Python recording suite skipped as expected |
| Battery transitions | Seven Swift tests passed, included above | Simulated startup, active boost, failed handback, power changes during setup and reconnect, late audio and cancellation |
| Helper watchdog | Eight checks passed in an isolated simulation | Simulated SMC and power state, including a failed reset, lease expiry, thermal cutoff and crash recovery |
| Packaging | About 4.4 MB | Temporary ad hoc bundle, signature and helper hash verification, microphone entitlement, ten icon sizes and shared model |

The app and helper built in release mode. Power notification registration and the AC power reading were checked on macOS. No Build 28 helper was installed for these tests. Physical unplug, wake on battery, reconnect and battery energy use still need hardware verification. The bundle check does not establish Apple notarization.

## Battery idle

When unplugged, the app stops capture, telemetry, the GPU temperature refresh, predictions and calibration. The [helper](../MacFanHelper/FanController.swift) rejects fan requests unless it independently sees AC power. The watchdog continues until automatic mode is confirmed, including when a reset has to be retried. Once idle, neither component runs a recurring measurement or control timer.

On reconnect the app discards old predictions, reloads the local calibration and checks the helper. A previous Adaptive session must first obtain a new Observe prediction and rebuild a full minute of history before boosting. An interrupted calibration stays stopped.

## Adaptive ramp-down in Build 27

Build 28 keeps the same AC controller. After subtracting the estimated fan contribution, it uses the quieter of the latest quarter-second and full-second room estimates. The weakest confirmed masking over four seconds constrains increases. A falling limit takes effect immediately. Loss of masking ends the boost.

The **0.6 dB** limit compares the predicted combined sound with the room plus the fans already running at the automatic baseline. The baseline stays fixed during a boost. The controller checks both the intended target and a higher speed that allows for RPM overshoot. This does not guarantee a 0.6 dB limit relative to room sound alone, at the listener’s position or during coast-down after an abrupt drop in sound. See the [calculation](../TrainingPipeline/README.md#incremental-sound-and-repeated-cooling).

Replay produced no boost proposals on the built-in microphone windows containing the Mac’s fans alone. Live Build 27 checks showed sustained increases, lower targets as masking faded and confirmed handbacks. Independent hardware sampling covered only part of the run. These checks establish fan response. They do not establish a reduction in internal or case temperature, a performance gain or inaudibility.

## Earlier renewal after a warm start

The first complete minute of valid sensor samples can initialize the heat estimate. Sound still needs fresh confirmation. After a full boost under sustained heat, the last four seconds of the mandatory five seconds of automatic operation can supply that confirmation. An early release requires the full cooldown before a new room check.

## Repeat the tests

Run from the repository root on macOS with Xcode, Python and NumPy available. Keep compiler output outside synced folders.

```sh
scratch=$(mktemp -d /private/tmp/macfan-check.XXXXXX)
swift test --configuration release --scratch-path "$scratch" -j 2
python3 -B -m unittest discover -s TrainingPipeline/tests
```

Tests requiring private recordings, calibration or replay reports skip when those inputs are absent. The unit tests use simulated control and do not install the helper. Remove the temporary scratch directory after reviewing results.

## Inspect recorded fan response

Run [compare_cooling.py](../TrainingPipeline/scripts/compare_cooling.py) against local decision logs in chronological order. Omit the older file if only the current log exists.

```sh
logs="$HOME/Library/Application Support/MacFan/Decisions"
python3 -B TrainingPipeline/scripts/compare_cooling.py --fan-response-only \
  "$logs/previous.jsonl" "$logs/current.jsonl"
```

The report pairs an acknowledged command with the following eligible reading. It counts gaps and reports changes in measured RPM relative to each boost’s automatic baseline. Consecutive readings are sample counts. Acknowledged targets alone cannot establish rotor speed.

## Compare cooling with macOS automatic control

Choose matching workload windows in advance and alternate the order of Observe and Adaptive. Keep workload, ambient conditions, power and placement comparable. Use a CSV with one row per second, a distinct pair identifier and equal durations for both modes. Start each arm with ten seconds of Observe under automatic control, then collect at least 120 seconds in the designated mode. End under confirmed automatic control.

| CSV field | Meaning |
| --- | --- |
| `timestamp` | Whole-second ISO 8601 time with a time zone |
| `pair`, `mode` | Pair identifier and assigned arm, either `Observe` or `Adaptive`, including its baseline |
| `cpuW`, `gpuW` | Independently sampled processor power in watts |
| `automatic` | Independent fan mode readback, 1 for automatic and 0 for manual |
| `surfaceC` | Optional external case temperature in °C, at the same location throughout |
| `completedUnits` | Optional count of completed work units during each second |

```sh
python3 -B TrainingPipeline/scripts/compare_cooling.py workload.csv \
  "$logs/previous.jsonl" "$logs/current.jsonl"
```

The tool checks starting temperatures and RPM, processor power by interval, telemetry continuity, control mode and handback. Temperature changes compare the last 30 seconds against the baseline. RPM changes use the full test interval. Report surface temperature only with a separate surface probe and performance only with completed work measurements. Keep logs, CSV files, audio and personal profiles local.
