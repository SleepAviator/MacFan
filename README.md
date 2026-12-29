# MacFan

MacFan is a menu bar app that uses the built-in microphone to decide when your MacBook Pro can move more air without a noticeable increase in fan noise. If the Mac is warm and music, conversation or another computer’s fan can cover the extra sound, **Adaptive** briefly speeds up both fans above the macOS baseline. When the room quiets down, macOS takes over again.

**1.0.0 · Build 21** · 14-inch MacBook Pro (2021, M1 Max, `MacBookPro18,4`) only · macOS 14 or later

[**Download MacFan 1.0.0 (.dmg, 984 KB)**](https://github.com/SleepAviator/MacFan/releases/download/v1.0.0/MacFan-1.0.0-arm64.dmg) · [Release notes and SHA-256](https://github.com/SleepAviator/MacFan/releases/tag/v1.0.0) · [Build from source](#build-the-local-app) · [License](LICENSE)

The download is ad hoc signed and has no Apple notarization. It failed the default Gatekeeper assessment. Read the [first-launch guidance](#start-here) before opening.

<p align="center">
  <img src="docs/macfan-menu-bar.png" width="401" alt="MacFan’s menu bar panel in Observe mode showing fan speeds, temperatures and a room spectrum. The room is too quiet for a boost.">
  <br>
  <em>Observe previews the decision while macOS controls both fans.</em>
</p>

| Mode | What to expect |
| --- | --- |
| **Observe** | See live temperatures, fan speeds and the reason for each recommendation. MacFan sends no fan commands. |
| **Calibrate** | Measure your fans once in a quiet room. The built-in mic is enough. No listening ratings are needed. |
| **Adaptive** | Allow boosts of up to 15 seconds with an estimated limit of 0.6 dB above the current sound. |
| **System** | Return fan control to macOS and stop automatic boosts. |

MacFan estimates the sound change at the microphone. You may still hear a change in pitch. Tests so far [haven’t established a cooler case](#verification-and-limits).

## Start here

**Install from the DMG.** No Xcode is required. Verify the [release checksum](https://github.com/SleepAviator/MacFan/releases/tag/v1.0.0) and review [Apple’s guidance for downloaded apps](https://support.apple.com/en-us/102445) if macOS blocks first launch. Stop if macOS reports damage or malware.

If updating, select **System**, confirm automatic control and quit your previous copy. Open the DMG, drag MacFan into **Applications** and eject the disk image.

1. Open MacFan from Applications and allow microphone access. Each launch starts in **Observe**.
2. Click **Install Helper…** and approve the administrator prompt. The helper checks the exact app signature and installing account.
3. Choose **Calibrate → Built-in mic only → Start Automatic Fan Calibration**. Leave the Mac idle with the vents clear. **The first test briefly runs both fans at full speed.** Allow about three minutes plus cooldowns. Skip this step if you see **Fan measurements loaded** with a valid room measurement.
4. Select **Open Observe**, then choose **Adaptive** after the first prediction. MacFan needs a minute of fresh readings before it can boost. Select **System** to return control to macOS. Quit to stop microphone access.

**Privacy.** Observe and Adaptive process microphone input locally and save no audio. Calibration [saves recordings](#saved-data) on your Mac, including room audio. Cancelled, incomplete or rejected runs leave your previous profile intact. The shared Core ML model uses your local profile. Earlier listening ratings have no effect on cooling.

## How Adaptive chooses an increase

Twice a second, Core ML compares the microphone spectrum with the calibrated sound of the Mac’s fans at recent measured and commanded RPM. It subtracts a conservative estimate of fan power, looks for remaining sound across fan-sensitive bands and reserves 3 dB of margin. A short spike or a single loud tone cannot authorize a boost. Heat alone gives no extra speed.

The recent five-second mean internal temperature or a five-second or two-minute forecast must reach 50°C. Each fan needs at least 25 RPM of room above the higher of its measured and requested automatic speeds. Small RPM fluctuations can temporarily prevent a boost while valid microphone evidence remains available. After four seconds of consistent microphone evidence, MacFan takes the smallest supported increase from that interval and checks again after the helper establishes its baseline.

Core ML and Swift independently limit the estimated rise in combined room and fan sound to **0.6 relative dB**. The additional speed is capped at eight percentage points of maximum RPM, with a gradual increase in that cap over the first 1 dB of masking beyond the reserve. The automatic sound reference stays fixed throughout the boost.

MacFan checks each fan’s measured speed against its last acknowledged target. Before sending a command, it also checks that the fan speed plus a 75 RPM reserve fits the 0.6 dB limit even if the room returns to the quiet calibration level before the next reading. Larger errors raise that fan’s reserve to the overshoot plus 10 RPM. The reserve shrinks by at most 2 RPM per second during a boost and resets at handback. This can reduce the available boost near a steep section of the measured fan curve.

The first estimate at measured RPM above 0.6 dB returns control to macOS. An unexpected target change of more than 5 RPM also ends control.

Adaptive takes the lowest supported speed from the most recent four seconds. A quieter reading lowers the limit immediately. Four seconds of stronger sound can raise it again during the same boost. Losing the mask or dropping below 25 RPM of headroom on either fan ends the boost.

MacFan ramps by up to four percentage points per second and two per decision, with a 75% ceiling on added cooling requests. System cooling can run faster. A zero proposal leaves macOS in charge. MacFan never commands a stop. The display shows the available masking, estimated sound change and acknowledged extra RPM. These are acoustic estimates. Microphone placement and a change in pitch can affect what reaches the listener.

The app returns control to macOS after at most 15 seconds of boosting and waits at least five seconds after confirmed restoration to resample automatic demand. After a complete window with sustained heat of at least 25%, it can measure the room again during the last four seconds of this automatic interval. It must confirm the new limit from fresh readings. An early release requires the entire cooldown before a new room check. Firmware does not expose a separate automatic demand throughout manual operation. A rising reported target, invalid sensors, stale data, high thermal pressure or a peak at 85°C ends or prevents a boost. The helper independently checks its initial baseline, speed limits, temperature and a 17-second bound in addition to the command lease. Calibration has separate limits.

The GPU channels can intermittently report a 9.2°C placeholder. MacFan displays that reading as unavailable and withholds control until valid readings return. During historical averaging it excludes the missing GPU channel from the mean. The raw diagnostic retains the original reading.

## Verification and limits

Version 1.0 retains the Build 20 fan policy. In four workload-matched comparisons on the 14-inch M1 Max, the change in mean CPU temperature differed by +0.05°C and GPU temperature by −0.15°C versus automatic control. The small sample and variation across windows leave the cooling benefit unconfirmed. Additional airflow does not guarantee a cooler case.

Run `swift test --build-system native --scratch-path "$TMPDIR/MacFanTests"` with Xcode on macOS. Tests use simulated hardware and skip local replay cases when private data is absent. See the [model export and replay instructions](TrainingPipeline/README.md).

Adaptive checks the 0.6 dB ceiling at the requested RPM and again with the overshoot reserve added. Physical speeds can still overshoot between checks. Sound at the listener can differ from the estimate. The app does not measure bottom-case temperature. Calibration audio, listener profiles, development journals and live test reports stay local.

## Automatic recovery

Adaptive stays selected during a temporary loss of microphone, RPM, temperature or prediction data. MacFan ends any boost, asks the helper to verify automatic control and clears the old command and masking history. **Waiting for sensors** shows the reason. Choose **System** at any point to cancel automatic recovery. Observe recovers without contacting the helper.

Temperature and RPM samples are taken once a second on a separate queue. An actual break of two seconds or more or a failed telemetry poll discards the paired history. A microphone dropout preserves that history. An audio timing gap or capture interruption discards the microphone window and requires 100 new frames. Clipped, silent or stale windows cannot authorize cooling. Guided recordings still fail on interruptions.

Adaptive waits for 60 paired samples and five seconds of fresh predictions with valid temperature and fan readings below the thermal limits. The helper must confirm the expected Mac, RPM limits and automatic mode. Then MacFan measures cooling headroom and room sound again before considering a new boost. A fresh interruption restarts the stability check. The same checks now apply if the helper catches an 85°C peak, high thermal pressure or a missing GPU reading before the app does. An unconfirmed handback, other helper error, lost microphone permission or invalid model still requires attention.

## Inspect a decision

Use **Show Decision Log** in Observe or Adaptive. Local files are `~/Library/Application Support/MacFan/Decisions/current.jsonl` and `previous.jsonl`, each limited to 8 MiB. These rotating logs include time, mode, summary temperatures, RPM, two forecasts, limits, and the reason for the action. They contain no audio or microphone spectra. A log write failure is shown in the app and leaves the control loop independent of disk access.

- `wouldBoost` is a simulated recommendation in Observe. `preparing` indicates helper setup at the existing cooling baseline.
- Only `acknowledged` records `acknowledgedRPM` after a successful target readback. Check subsequent `actualRPM` values to see how fast the fans actually ran.
- `measuredSpeedChangeDB` estimates the change at the current measured speeds following the previous acknowledged command. `estimatedChangeDB` predicts the new target and `guardedChangeDB` uses quiet-room power and includes both margins in `rpmReserve`. All three use the same automatic reference for the boost.
- `paused` gives the cause of the interruption. `resumed` marks the return to normal evaluation. Neither event issues a fan command.
- `automatic` records why the controller declined or ended an increase. `restored` confirms the helper handed control back. `failed` reports an error. No decision record proves what the listener heard.

## Build the local app

For a local build, use Xcode and an Apple Development signing identity. Run these commands from the repository root. If you’re updating, select **System** in the previous copy, confirm automatic control and quit it first.

```bash
./scripts/build-app.sh
open "$HOME/Applications/MacFan.app"
```

The script stages a verified replacement and updates the same `~/Applications/MacFan.app`. It removes the temporary compiler cache and staged previous copy on success. It leaves existing beta folders alone. `MACFAN_BUILD_DIR` overrides the destination.

Set `MACFAN_RUN_TESTS=1` to test the release before installing it. The update verifies a local copy of the previous bundle without Finder metadata. The installer applies the same check to the staged app before installing the helper.

Local updates use the single Apple Development identity in your keychain. Set `MACFAN_SIGN_IDENTITY` to a certificate fingerprint to select a specific identity. Explicit `-` signing is for isolated ad hoc tests. The script checks that a replacement satisfies the previous certificate-signed app’s designated requirement. Moving from an ad hoc beta may prompt for microphone access again. The helper still checks the exact app signature, so changed builds require administrator approval to update its policy. These local builds are not notarized. Only the shared Core ML model is packaged.

## Helper installation and control

When switching accounts, have the previous user select **System** and confirm automatic control before installing the helper for the new account.

The local installer copies a signed helper into `/Library/PrivilegedHelperTools/com.macfan.helper/` and registers `/Library/LaunchDaemons/com.macfan.helper.plist`. It pins the exact app signature and installing user ID in a root-owned policy. The app independently pins the helper signature. XPC sender checks use [NSXPCConnection code-signing requirements](https://developer.apple.com/documentation/foundation/nsxpcconnection/setcodesigningrequirement(_:)).

For terminal installation from the repository directory, use the following command.

```bash
sudo ./scripts/install-helper.sh "$HOME/Applications/MacFan.app" "$(id -u)"
```

The helper enforces the following limits.

- Accepts only status, begin-session, bounded speed and restoration requests from the approved app/user. It exposes no shell, file or arbitrary SMC operations.
- Grants one connection exclusive control. Session IDs, increasing sequence numbers and deadlines reject stale or replayed commands. An expired session must be started again explicitly.
- Checks temperatures every 250 ms and before commands. A required sensor failure, peak at 85°C in Adaptive or 90°C in calibration, serious/critical macOS thermal pressure, stalled fan, disconnect or two-second command expiry triggers restoration. Preparation is bounded to eight seconds and is monitored throughout.
- Uses the SMC's per-fan minimum/maximum RPM (read on this Mac: 1,200–5,779 and 1,200–6,241). It never alters the minimum-speed keys. Optional `Ftst` support handles firmware that exposes that control; otherwise it uses per-fan mode keys directly.
- Checks both modes and RPM targets, allowing time for delayed controller reads. The watchdog retries restoration until automatic mode is confirmed. The helper waits up to 1.5 seconds for that confirmation before reporting pending recovery to the app. A root-owned recovery marker precedes the first write, so launchd restart can restore an interrupted session. Sleep notifications and orderly termination also request restoration. This software watchdog is not a hardware fail-safe.

Run the packaged read-only diagnostic without installing the service or writing to the fans.

```bash
"$HOME/Applications/MacFan.app"/Contents/Library/LaunchServices/MacFanHelper --inspect
```

To remove the helper, first select **System** and confirm restoration, then quit MacFan. Stop its service with `sudo launchctl bootout system/com.macfan.helper`. Do not remove the helper if `/Library/PrivilegedHelperTools/com.macfan.helper/active-session` remains: restart it with `sudo launchctl bootstrap system /Library/LaunchDaemons/com.macfan.helper.plist` to retry recovery. Once restoration is complete, its launch plist and helper directory can be removed; app recordings and calibration profiles are separate.

## First-launch guide

The four-step guide covers Observe, microphone permission, built-in calibration and Adaptive. **Skip for now** dismisses it for the current launch. **Never show again** disables future automatic reminders. **Open Observe** remembers completion. Use **?** to reopen the guide. On first launch microphone access starts after dismissal.

## Optional iPhone reference check

1. Connect and trust the iPhone over USB (preferred), or use wireless Continuity. Enable Continuity Camera; use the same Apple Account with two-factor authentication on both devices. Lock the iPhone and keep it stationary with the microphone uncovered.
2. Open **Calibrate → Refresh Microphones** and explicitly choose the iPhone microphone. A USB reference microphone can also be selected. The built-in Mac microphone is selected separately; the system default input is never changed.
3. Select Standard or Wide Spectrum microphone mode where available. Avoid Voice Isolation. Keep placement and input gain unchanged throughout a session.
4. Click **Check Microphone · 30 seconds** in a quiet room. The app records both microphones locally, displays relative levels, and checks stream freshness, timing gaps, clipping, digital silence and baseline variation. This action sends no fan commands.
5. Use **Show Saved Session** to inspect the results. A completed reference check does not establish calibrated SPL, absence of automatic gain control, or sensitivity to quiet fan noise.

Apple documents [using the iPhone microphone with Continuity](https://support.apple.com/en-au/102546) and [discovering Continuity audio devices](https://developer.apple.com/documentation/avfoundation/supporting-continuity-camera-in-your-macos-app). Continuity delivers processed audio; this app does not access raw iPhone microphone elements or disable the iPhone's DSP.

## Automatic calibration

The default uses only the built-in microphone. **Check Microphone · 30 seconds** verifies the selected inputs under system control. **Start Automatic Fan Calibration** also runs the fan measurements.

- The app takes a 30-second baseline at the current automatic RPM, then measures both fans together at 100%, 25%, 75% and 50%. The helper restores system control after each measurement.
- The left and right fans run in turn at 100%, 50% and 75% with the other at 25%. The paired 25% step supplies the low point. No step requests zero RPM.
- The app takes a second 30-second baseline in automatic mode. When a second microphone is explicitly selected, a 12-second room comparison follows. The app prompts for a steady paper rustle only in that optional mode.
- The app fits a profile after a complete, stable run. Separate Mac and reference measurements must yield a usable room comparison when both inputs were selected.

Allow about three minutes plus cooldowns. Before a step below 75% on either fan, MacFan waits under system control for a peak below 80°C for up to three minutes. The helper independently stops manual calibration at 90°C. A cancellation, missing audio, failed command or telemetry error ends the sweep. The app reports any restoration failure.

Background summaries use the final 15 seconds. Each controlled step must finish within 15 seconds. Both fans must settle within 150 RPM of their targets with a full second of audio at that speed. MacFan then collects ten consecutive measurements over about five seconds. An excursion resets the count.

Initial background spread over 3 dB stops the sweep before any fan commands. Drift over 3 dB between baselines keeps the recordings for review without activating the profile. The microphone must show a median rise of at least 3 dB across the 40 log-mel bands between both fans at 25% and 100%. The session report retains this change in the legacy field `referenceMedianBandRiseDB`. With one microphone, this is the Mac’s own reading.

## Saved data

Sessions live under `~/Library/Application Support/MacFan/Calibration/<session UUID>/`. Reference files and fields appear only with an optional second microphone.

| File | Contents |
| --- | --- |
| `mac.caf`, `reference.caf` | Local 16 kHz mono PCM recordings, including room audio |
| `mac.timing.jsonl`, `reference.timing.jsonl` | Per-buffer frame offsets, presentation timestamps mapped to host time, and receipt times |
| `measurements.jsonl` | One-second acoustic features, dBFS, requested targets, actual RPM and temperatures when available, telemetry errors |
| `session.json` | Device IDs/names, completion/cancellation/error status, per-step summaries and quality warnings |

Data is not uploaded. Incomplete sessions are retained for inspection. CAF files preserve each device's delivered samples; per-buffer logs support clock-based alignment. No acoustic latency has been measured or compensated: Continuity transport and DSP can contribute unknown delay. Stream end times must be within 500 ms; this is a dropout/alignment tolerance, not a low-latency guarantee. Correlation-based acoustic alignment remains future work.

Legacy rated sessions may include `listening-ratings.json` with measurement intervals and the source of each response. A successful guided calibration writes a private profile to `~/Library/Application Support/MacFan/AdaptiveProfile.json` by atomic replacement. It includes measured spectra, gains, band weights and the room response. New profiles store an empty ratings list. The helper cannot change these through its IPC interface. MacFan leaves earlier sessions and any legacy `calibration.json` untouched.

## Implementation

- `MacFanCore/AudioInput.swift`: explicit AVFoundation device capture, fixed PCM output, clock mapping, local recording and bounded feature history.
- `MacFanCore/AudioFeatures.swift`: streaming Hann/Slaney log-mel features with FFT overlap and synchronized access. CAF replay tests verify the saved features used in training.
- `MacFanApp/CalibrationManager.swift`: built-in or paired capture, quality checks, fan measurements and session journal.
- `MacFanCore/SMC.swift`: shared 80-byte SMC transport and explicit M1 Max mapping. Protocol and sensor-key references: [Stats SMC implementation](https://github.com/exelban/stats/blob/master/SMC/smc.swift), [Stats sensor catalog](https://github.com/exelban/stats/blob/master/Modules/Sensors/values.swift). Unexpected formats, missing required keys and non-finite values fail explicitly.
- `MacFanApp/SensorManager.swift`: read-only app telemetry using the shared mapping.
- `MacFanHelper/`: authenticated daemon, exclusive sessions, hardware limits, thermal monitoring, lease expiry and recovery.
- `MacFanApp/HelperClient.swift`: authenticated helper connection, session lifecycle and bounded replies.
- `MacFanApp/ModelManager.swift`: model loading and inference lifecycle.
- `MacFanApp/ListenerProfile.swift` fits and stores the local profile from a guided session.
- `TrainingPipeline/` exports the shared Core ML graph and replays recorded data.
- `MacFanCore/AdaptivePolicy.swift` checks estimated added sound and gates additional cooling.

The 12 temperature model channels are now: hottest CPU, hottest GPU, the eight performance cores (`Tp01`, `Tp05`, `Tp0D`, `Tp0H`, `Tp0L`, `Tp0P`, `Tp0X`, `Tp0b`), then the two efficiency cores (`Tp09`, `Tp0T`). GPU maximum uses `Tg05`, `Tg0D`, `Tg0L`, `Tg0T`. Training must use this exact order and feature definition. An optional mainboard reading is separate from the model input; it is absent on this Mac and is never substituted with a core reading. No case-surface temperature is measured. `.cpuAndNeuralEngine` is a compute preference, not proof of Neural Engine execution.

## Hardware validation still required

No microphone recordings or fan commands are run by the build script. Validate simultaneous Continuity capture, permission denial, disconnect/reconnect, timing, gain stability and quiet-fan detectability on your iPhone before using it as a training reference. USB microphone tests cannot establish iPhone performance.

## License

Copyright © 2026 SleepAviator. MacFan is source-available under the [MIT + No Claude License (MITNC-1.0)](LICENSE). Section 2 excludes Anthropic and the related parties it defines. The license preserves independent users’ choice of tools for their own non-Anthropic purposes.
