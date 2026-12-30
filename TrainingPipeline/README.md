# MacFan Build 28 shared M1 Max controller

Build 28 reuses the Build 17 shared model and profile schema. The Swift controller handles measured-RPM feedback after inference. The app suspends predictions and microphone capture when AC power is unavailable. The helper independently enforces the power check. Python model validation alone does not exercise the feedback loop.

The app needs only the packaged `FanPolicy.mlpackage` and a local listener profile. Swift computes the profile from microphone and RPM measurements during automatic calibration. A separate Python installation is needed only for development export or historical validation. Neither script contacts the helper or opens a microphone.

## Export and replay from the project root

Use Python 3.11 on Apple Silicon with the macOS Core ML runtime. Use a new output directory and preserve the last working package.

```bash
python3.11 -m venv /private/tmp/macfan-env
source /private/tmp/macfan-env/bin/activate
python -m pip install -r TrainingPipeline/requirements-beta.txt
python -B TrainingPipeline/scripts/train_policy.py --output /private/tmp/macfan-fit
swift test --build-system native --scratch-path "$TMPDIR/MacFanTests"
```

Export uses the frozen M1 Max thermal coefficients in `src/macfan/personal_coreml.py` and no user files. A fresh export contains only the shared package. Keep the package at `MacFanApp/Resources/FanPolicy.mlpackage`. Swift tests use synthetic inputs for listener switching and skip private replay cases if recordings are unavailable.

The following additional checks use the original development recordings, ratings and historical fit. They are independent of the new in-app calibration process.

```bash
python -B -m unittest discover -s TrainingPipeline/tests -v
python -B TrainingPipeline/scripts/validate.py --resources /private/tmp/macfan-fit
python -B TrainingPipeline/scripts/validate.py --resources "$HOME/Applications/MacFan.app"/Contents/Resources/MacFan_MacFanApp.bundle
```

The replay accepts `--data` and `--ratings` to select the original recording directory and confirmed ratings file. The defaults use `~/Library/Application Support/MacFan/Calibration/` and a single `*/listening-ratings.json`. The one-time `--migrate-beta4 PATH_TO_PRIVATE_FanPolicy.json` option checks the complete original fit against the recordings and replays the shared graph before creating the current account’s `AdaptiveProfile.json`. It refuses to overwrite an existing file. Do not package these private inputs or any local validation reports.

## Runtime calibration

The shared model keeps six Float16 inputs for live audio, temperature, RPM, commands, left and right signatures and cooling context. Three Float32 inputs carry the per-user measurements.

| Input | Shape | Contents |
|---|---|---|
| `fan_spectra` | 4 × 40 | Paired fan spectra at 25%, 50%, 75% and 100% |
| `band_weights` | 1 × 40 | Normalized reference sensitivity in bands 3–29 |
| `listener` | 1 × 3 | Relative gains at 50% and 75% and the measured room response |

`MacFanApp/ListenerProfile.swift` fits a monotone sound curve, per-side signatures and band weights. The default version 4 sweep uses the built-in microphone alone. Its gain curve and room level share the same measurement location, so the scale is one. New profiles store no listening responses. For compatible migrated profiles the original values are retained as history. No response is an input to the graph or the Swift speed calculation.

An optional version 3 paired sweep estimates the change at an external microphone using a final passive room comparison. At least eight of the last ten baseline samples and four sound samples must be within 75 RPM of the reference at both actual and requested speeds. The weighted rise at the Mac must reach 3 dB. A least-squares slope through zero in (0, 1] estimates the relative change at the reference. An invalid fit leaves the previous profile in place. Only the Mac microphone is used in Observe and Adaptive.

The app verifies the shared model metadata and listener input shape before enabling predictions. Recordings, validation reports and historical profiles are excluded from the repository.

## Original development fit and replay

- `recordings.py` imports the app’s paired measurements, temperature and RPM history. Each audio row already contains the mean of 100 overlapping log-mel frames. Swift replay checks those means against the original CAF files on both devices. Missing telemetry, clock skew, duplicate frames, weak or clipped inputs, invalid temperatures and RPMs are rejected. The intermittent 9.2°C GPU value seen at runtime was absent from these training sessions and is rejected on import. The report records session warnings, rejected counts and use by stage.
- Legacy replay reads the ten paired samples for each speed from the intervals in a local ratings file. The importer verifies their timestamps and mean RPM. These personal inputs are optional for app builds.
- `personal.py` fits monotone speed-dependent spectra from stable intervals of paired sweeps. The reference microphone measurements weight bands that respond at the listening position. Legacy one-fan runs supply only the relative left/right split of modeled fan power. Both fans use the same normalized proposal and different hardware maxima. This is an estimate based on the available input stream. It does not require access to individual microphone elements.
- A second acoustic fit uses low-speed windows with both measured and requested speeds at or below 27%. At least one second of low-speed history must precede the end of both recordings. A least-squares slope through zero maps weighted level changes on the Mac to changes relative to the quiet reference at the listening position. This is a device and placement dependent estimate in relative dB. It is not calibrated sound pressure or a listening test in a noisy room.
- A ridge fit predicts average internal temperature over the next five seconds from changes in temperature and RPM. A constrained blend of the five-second and one-minute means predicts the next two-minute average. These describe internal heat, with no power or bottom-case temperature channel available. A chronological split reserves sessions recorded after the rated session. The windows overlap and the selection of a simple forecast took account of the baseline comparisons, so the reported errors are development estimates.
- `personal_coreml.py` exports an ML Program with the nine inputs above and five Float16 outputs. The `thermal_forecast` tensor contains two values in degrees Celsius. The graph debits additional fan power above the quiet reference with a 1 dB margin using the higher of recent normalized RPM and acknowledged commands. The Swift controller independently checks the listener ceiling from the estimated spectrum.
- The model needs both positive masking and a recent five-second mean or forecast of at least 50°C. During startup the app fills missing history with observed channel means for display. Only a complete 60-sample history can authorize fan control. A zero proposal leaves both fans in automatic.
- The available level is the lesser of the weighted positive band rises clipped to 15 dB and twice the weighted positive rises clipped to 6 dB. Reserve 3 dB before granting any masking credit. This favors a sustained sound across several relevant frequencies.
- Normalization uses natural log-mel power, temperatures in °C and RPM. The six original array shapes are `[1,40,100]`, `[1,12,60]`, `[1,2,60]`, `[1,2,10]`, `[1,2,40]` and `[1,2]`. Journal replay repeats each recorded band mean along the time axis because the graph reduces it immediately. Previous adaptive commands are empty during passive replay. The Swift tests also submit original audio frames and exercise an acknowledged boost using a simulated helper.

## Incremental sound and repeated cooling

The two values in `cooling_context` are the automatic reference `b` and sustained heat `h`. The reference is the lowest normalized value across the two actual RPMs and two automatic targets, capped at 75%. The controller freezes this value during a boost. It maps the two-minute forecast from 50–70°C to a load between zero and one, then smooths that load with a 120-second exponential time constant. Core ML gets the previous context and Swift rechecks the current readings. Standalone Python replay uses the slower recorded speed and mean temperature of the input minute as proxies.

When the controller's first prediction uses all 60 samples and passes the hardware and thermal checks, Swift approximates the preceding minute with that forecast's load. The initial estimate is `h = load × (1 − exp(−60/120))`, at most 39.35%. A partial first window starts at zero. Subsequent updates use elapsed time only. The initialization applies solely to heat. Each new controller starts with no confirmed masking or automatic RPM baseline.

The paired gain curve includes the quiet room. At speed fraction `v` its excess power is `F(v) = 10^(gain(v)/10) − 1`. Interpolate gains in dB between measured speeds and use the lowest measured value below 25%. For positive available masking `m` in relative dB after the reserve, room power is `R = 10^(m/10)`. The estimated increase is `10 log10((R + F(v)) / (R + F(b)))`. When `m` is zero, macOS keeps control.

For a warm Mac with positive masking, both implementations invert the paired gain curve for a 0.6 dB increase. The maximum excess fan power is `F(b) + (R + F(b)) (10^(0.6/10) − 1)`. The speed fraction is also capped at `min(0.75, b + 0.08 min(1, m))`. The first 1 dB of masking beyond the reserve gradually opens the speed allowance to prevent a tiny positive estimate from buying a large jump. The thermal forecast and recent mean still gate cooling. Sustained heat affects renewal timing in Swift and no longer discounts the model’s acoustic allowance.

Swift checks the newest 25 of the 100 microphone frames at each decision. For each band it converts the mean log power back to linear power, subtracts both Core ML fan contributions with the same 1 dB margin and applies the same low-speed floor, weights and 3 dB reserve as the full window. The smaller of the full-second and quarter-second estimates becomes the current masking `m`. This check reuses the existing model outputs. Repeating a historical band mean across frames cannot reproduce a change within that second.

The controller keeps the weakest positive masking `w` over four seconds, including the observation spanning the boundary. With full history and both forecasts below 50°C, a valid cold prediction can contribute room evidence during automatic operation. Every boost still needs a positive current Core ML proposal. Missing masking, thermal holds and invalid telemetry clear the evidence.

Build 27 computes `d` as the largest decrease from either of the preceding two readings within that window, or zero if none fell. The two steps span about one second at 2 Hz. The overshoot check uses `g = max(0, w − max(w / 5, 2d))` in relative dB. The first term in the margin accounts for a first drop after steady sound. The second allows for a repeat of recent declines. See the [handback replay](../docs/verification.md#adaptive-ramp-down-in-build-27). The resulting acoustic limit uses room power `10^(g/10)`. A zero guard allows only targets that fit at the quiet calibration level and still requires positive current masking.

The controller evaluates this limit at the current automatic fan reference. Once preparation starts, the reference stays fixed. The command limit is the minimum of the acoustic limit, the model proposal, 75% and `b + 0.08 min(1, w)`. The measured-speed and target checks both use `m`. Only the check with the RPM reserve added uses `g`.

For each fan with maximum speed `N`, the integer target fits both `floor(N × commandLimit)` and `floor(N × acousticLimit) − ceil(reserve)`. At the next decision, use the larger of the helper readback error and the following sensor error. For the helper sample, compare actual RPM with the higher of the previous and new targets to allow for coast-down. For the sensor sample, use the last acknowledged target. The reserve in RPM becomes `max(75, largerError + 10, previousReserve − 2 × elapsedSeconds)`. The 75 RPM reserve covers the observed 72 RPM peak in the Build 18 hardware sample. It resets on release. Swift checks the estimated increase at the requested speeds and again with the reserves added. Either measured sample above 0.6 dB ends control immediately. Observe never learns from an unissued command.

The controller requires 25 RPM of initial headroom per fan, limits increases to two percentage points per decision and four per second, and applies a lower acoustic limit immediately. It releases below 25 RPM of headroom or on loss of masking. Small fluctuations in available RPM before acquisition preserve the rolling minimum. A thermal hold, unavailable masking, invalid readings, insufficient room below the 75% command cap or a release clears it. A zero proposal also clears it unless macOS is in control, both targets are zero and both forecasts are below 50°C. After a full 15-second boost with at least 25% sustained heat, four seconds of fresh confirmation can overlap the five seconds of mandatory automatic operation after verified restoration. Sensor, thermal and helper safeguards remain in effect throughout.

Use [the fan response report](../docs/verification.md#inspect-recorded-fan-response) to check sustained RPM changes and overshoot directly from local decision logs. For cooling and performance, follow the [matched-workload protocol](../docs/verification.md#compare-cooling-with-macos-automatic-control). The optional `completedUnits` column measures throughput using work completed per second on the same job.
