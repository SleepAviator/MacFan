import SwiftUI
import MacFanCore

// MARK: - Shared content for the main window and menu-bar popover

struct ContentView: View {
    @Environment(AppState.self) var state

    var body: some View {
        VStack(spacing: 0) {
            // Header
            headerView

            Divider()

            // Main content based on mode
            Group {
                if !state.isSupportedMac {
                    ContentUnavailableView {
                        Label("Unsupported Mac", systemImage: "laptopcomputer")
                    } description: {
                        Text("This version supports the 14-inch 2021 MacBook Pro with M1 Max (\(MacHardware.supportedModel)). This Mac reports \(state.hardwareModel). Microphone capture and fan control are off.")
                    } actions: {
                        Button("Quit MacFan") { NSApplication.shared.terminate(nil) }
                    }
                } else if state.isPowerIdle {
                    ContentUnavailableView {
                        Label(state.powerTask != nil ? "Pausing MacFan" : "MacFan paused", systemImage: "battery.75percent")
                    } description: {
                        if let error = state.powerIdleError {
                            Text(error)
                        } else if state.powerTask != nil {
                            Text("Stopping measurements and returning fan control to macOS…")
                        } else {
                            Text("MacFan is idle without AC power. macOS controls the fans. The microphone, sensors and predictions are off. Plug in to resume.")
                        }
                    } actions: {
                        Button("Quit MacFan") { NSApplication.shared.terminate(nil) }
                    }
                } else if state.showSetupGuide {
                    SetupGuideView()
                } else {
                    switch state.currentMode {
                    case .observe: observeView
                    case .adaptive: adaptiveView
                    case .calibrate: calibrateView
                    case .system: systemView
                    }
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)

            if state.isSupportedMac && !state.isPowerIdle && !state.showSetupGuide {
                Divider()
                footerView
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Color(NSColor.windowBackgroundColor))
        .alert("Error", isPresented: Binding(
            get: { state.showError },
            set: { state.showError = $0 }
        ), presenting: state.lastError) { _ in
            Button("OK") { state.dismissError() }
        } message: { error in
            Text(error)
        }
    }

    // MARK: - Header

    private var headerView: some View {
        HStack {
            if let rotor = MacFanMark.rotor {
                Image(nsImage: rotor).resizable().frame(width: 19, height: 19)
                    .accessibilityHidden(true)
            } else {
                Image(systemName: "fan.fill").font(.title2).foregroundStyle(.blue)
            }
            Text("MacFan")
                .font(.headline)
            if let version = Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String,
               let build = Bundle.main.object(forInfoDictionaryKey: "CFBundleVersion") as? String {
                Text("\(version) · Build \(build)")
                    .font(.caption.weight(.medium)).foregroundStyle(.secondary)
            }
            Spacer()
            if state.isSupportedMac && !state.isPowerIdle && !state.showSetupGuide {
                Button { state.openSetupGuide() } label: {
                    Image(systemName: "questionmark.circle")
                }
                .buttonStyle(.borderless)
                .help("Open the getting started guide")
                .accessibilityLabel("Getting started")
                .disabled(state.isCalibrating || state.isChangingMode || state.helperBusy)
            }
            if state.isSupportedMac && !state.isPowerIdle { thermalStatusIndicator }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 12)
    }

    private var thermalStatusIndicator: some View {
        Group {
            if let snapshot = state.currentSnapshot {
                let maxTemp = snapshot.temperatures.allTemps.max() ?? 0
                let color: Color = maxTemp > 80 ? .red : (maxTemp > 65 ? .orange : .green)
                Circle()
                    .fill(color)
                    .frame(width: 8, height: 8)
                    .help("Max temp: \(String(format: "%.1f", maxTemp))°C")
            } else {
                Circle()
                    .fill(.gray)
                    .frame(width: 8, height: 8)
                    .help("No sensor data")
            }
        }
    }

    // MARK: - Mode Views

    private var observeView: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                VStack(alignment: .leading, spacing: 6) {
                    Label("Observe • No fan commands", systemImage: "eye")
                        .font(.headline)
                    if state.modelAvailable {
                        Text("M1 Max • Fan measurements loaded").font(.subheadline)
                    }
                    Text(state.policyStatus).font(.callout).foregroundStyle(.secondary)
                    if let error = state.microphoneError {
                        Label(error, systemImage: "mic.slash")
                            .font(.callout).foregroundStyle(.orange)
                    } else if let policy = state.personalPolicy {
                        maskingInfo(policy)
                    } else if state.canCalibrate {
                        Button("Set Up Calibration") { state.setMode(.calibrate) }
                            .buttonStyle(.borderedProminent)
                    }
                    if !state.isBufferReady && !state.waitingForSensors && state.modelAvailable && state.sensorStatus == nil && state.microphoneError == nil {
                        Text("Allow about 5 seconds for the first readings.")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                    if state.inferenceStopped {
                        Button(state.microphoneError == nil ? "Restart Observe" : "Retry Microphone") {
                            state.setMode(.observe)
                        }
                        .disabled(state.isChangingMode || state.isInitializing || state.helperBusy)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                if state.sharedModelReady && !state.helperReady { helperStatusCard }
                readings
                if state.sharedModelReady && state.helperReady { helperStatusCard }

                // Performance
                performanceCard
            }
            .padding(16)
        }
    }

    private var adaptiveView: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                VStack(alignment: .leading, spacing: 6) {
                    Label("Adaptive • Extra cooling only", systemImage: "fan")
                        .font(.headline)
                    Text(state.policyStatus).font(.callout)
                    if let policy = state.personalPolicy { maskingInfo(policy) }
                    Button("Return to System") { state.setMode(.system) }
                }.frame(maxWidth: .infinity, alignment: .leading)

                // Current inference output
                readings

                // Helper status
                helperStatusCard
            }
            .padding(16)
        }
    }

    @ViewBuilder
    private func maskingInfo(_ policy: PersonalPolicy) -> some View {
        if policy.listenerScale == 0 {
            Text("The saved room comparison was inconclusive. Use built-in calibration to enable Adaptive.")
                .font(.caption).foregroundStyle(.orange)
        } else {
            Text(String(format: "Built-in mic · Estimated increase up to %.1f dB over the current sound", policy.changeBudgetDB))
                .font(.caption)
        }
    }

    private var calibrateView: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 12) {
                Text(calibrationTitle).font(.headline)
                if let policy = state.personalPolicy, !state.isCalibrating {
                    VStack(alignment: .leading, spacing: 5) {
                        Label("Fan measurements saved", systemImage: "waveform")
                            .font(.subheadline.weight(.semibold))
                        maskingInfo(policy)
                        if state.canUseAdaptive {
                            Text("You can skip calibration. Adaptive uses the built-in microphone.").font(.caption)
                            Button("Open Observe") { state.setMode(.observe) }
                        }
                    }.padding(12).background(Color(NSColor.controlBackgroundColor)).cornerRadius(8)
                }
                if !state.isCalibrating {
                    if state.sharedModelReady { helperStatusCard }
                    else { Text(state.policyStatus).font(.callout).foregroundStyle(.secondary) }
                    if let error = state.microphoneError {
                        Label(error, systemImage: "mic.slash")
                            .font(.callout).foregroundStyle(.orange)
                    } else if let error = state.sensorStatus {
                        Label(error, systemImage: "exclamationmark.triangle")
                            .font(.callout).foregroundStyle(.orange)
                    }
                    Text("Keep the Mac idle in a quiet room. MacFan measures the fans automatically. A second microphone is optional.")
                        .font(.caption).foregroundStyle(.secondary)
                    Picker("Calibration input", selection: Binding(get: { state.selectedReferenceID }, set: { state.selectedReferenceID = $0 })) {
                        Text("Built-in mic only").tag("")
                        ForEach(state.referenceDevices) { device in Text("Mac + \(device.name)").tag(device.id) }
                    }
                    Button("Refresh Microphones") { state.refreshMicrophones() }
                    Text("Calibration records the selected microphones locally, including room audio. Observe and Adaptive save no audio.")
                        .font(.caption).foregroundStyle(.secondary)
                    Button("Check Microphone · 30 seconds") { state.startCalibration(probeOnly: true) }
                        .disabled(state.isInitializing || state.isChangingMode || state.helperBusy || state.microphoneError != nil)
                    Button("Start Automatic Fan Calibration") { state.startCalibration(probeOnly: false) }
                        .disabled(!state.canCalibrate)
                    Text("The first test briefly runs both fans at 100%. Only a successful sweep replaces your profile.")
                        .font(.caption).foregroundStyle(.secondary)
                    if !state.selectedReferenceID.isEmpty {
                        Text("Keep the reference near your listening position. Rustle paper when prompted for the final comparison.")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                }
                if let mac = state.macLevel {
                    Text(String(format: "Mac %.1f dBFS", mac) + (state.referenceLevel.map { String(format: " · Reference %.1f dBFS", $0) } ?? ""))
                        .font(.caption.monospaced())
                }
                if state.isCalibrating, state.sensorStatus == nil, let fans = state.currentSnapshot?.fans {
                    Text("Actual RPM · Left \(fans.leftActualRPM) · Right \(fans.rightActualRPM)")
                        .font(.caption.monospacedDigit())
                }
                if state.isCalibrating || state.calibrationState != .idle {
                    ProgressView(value: state.calibrationProgress)
                }
                if !state.calibrationMessage.isEmpty {
                    Text(state.calibrationMessage).font(.caption).textSelection(.enabled)
                }
                if state.isCalibrating {
                    Button("Cancel Calibration", role: .cancel) { state.cancelCalibration() }
                }
                if let folder = state.calibrationSessionURL {
                    Button("Show Saved Session") { NSWorkspace.shared.open(folder) }
                }
            }.padding(16)
        }
    }

    private var calibrationTitle: String {
        switch state.calibrationState {
        case .idle: return state.isCalibrating ? "Starting Calibration" : "Fan Calibration"
        case .measuringAmbient: return "Measuring Background Sound"
        case .measuringRoom: return "Measuring Room Sound"
        case .cooling: return "Cooling Under macOS Control"
        case .sweepingLeft: return "Calibrating Left Fan"
        case .sweepingRight: return "Calibrating Right Fan"
        case .sweepingBoth: return "Calibrating Both Fans"
        case .referenceChecked: return "Microphone Check Complete"
        case .review: return "Recording Saved for Review"
        case .complete: return "Calibration Complete"
        case .failed: return "Calibration Failed"
        }
    }

    private var systemView: some View {
        VStack(spacing: 20) {
            Image(systemName: state.systemControlRestored ? "checkmark.circle" : "gear")
                .font(.system(size: 48))
                .foregroundStyle(state.systemControlRestored ? Color.green : Color.secondary)

            Text(state.systemControlRestored ? "System Control Restored" : "System Mode")
                .font(.title2)
                .fontWeight(.semibold)

            Text(state.systemControlRestored ? "The helper confirmed that macOS has automatic fan control." : "MacFan is not sending fan commands. Connect the helper to confirm fan control status.")
                .font(.body)
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
                .padding(.horizontal, 24)

            Label("Microphone off", systemImage: "mic.slash")
                .foregroundStyle(.secondary)
            Button("Resume Observe with Mic") {
                state.setMode(.observe)
            }
            .disabled(state.isChangingMode || state.helperBusy)
            .buttonStyle(.borderedProminent)
            .controlSize(.large)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .padding(16)
    }

    // MARK: - Cards

    @ViewBuilder private var readings: some View {
        if let output = state.currentOutput, let decision = state.latestDecision,
           let actual = decision.actualRPM, actual.count == 2, let limits = state.personalPolicy?.maxRPM,
           state.sensorStatus == nil {
            inferenceOutputCard(output, decision: decision, actual: actual, limits: limits)
        } else {
            sensorReadingsCard
        }
    }

    private func inferenceOutputCard(_ output: ModelOutput, decision: InferenceLogEntry,
                                     actual: [Int], limits: [Int]) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text(decision.fanHeading)
                    .font(.subheadline)
                    .fontWeight(.medium)
                Spacer()
                if let time = state.lastInferenceTime {
                    Text(time, style: .time)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }

            HStack(spacing: 20) {
                let increases = decision.increaseRPM
                let measured = decision.measuredIncreaseRPM
                ForEach(0..<2, id: \.self) { index in
                    fanSpeedView(label: index == 0 ? "Left" : "Right", rpm: actual[index],
                                 maximum: limits[index], increase: increases?[index], measured: measured?[index])
                }
            }

            HStack(spacing: 20) {
                temperature("CPU", decision.cpuC)
                temperature("GPU", decision.gpuC)
                if let board = state.currentSnapshot?.temperatures.proximityTemp {
                    temperature("Mainboard", board)
                }
            }
            .font(.caption.monospacedDigit())

            if output.thermalForecast.count == 2 {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Average internal temperature forecast")
                    Text(String(format: "Next 5 s   %.1f°C     ·     Next 2 min   %.1f°C",
                                output.thermalForecast[0], output.thermalForecast[1]))
                        .monospacedDigit()
                    if output.historySamples < MacFanConstants.historyLength {
                        Text("History \(output.historySamples)/60 s · macOS controls both fans")
                    } else {
                        if let room = decision.maskingBudgetDB, let load = decision.heatLoad {
                            Text(String(format: "Available masking %.1f dB · Sustained heat %.0f%%", room, load * 100))
                        }
                        if let ceiling = decision.effectiveLimit, let reference = decision.automaticReference {
                            Text(String(format: "Fan reference %.1f%% · Cooling limit %.1f%%",
                                        100 * reference, 100 * ceiling))
                        }
                        if let measured = decision.measuredSpeedChangeDB {
                            Text(String(format: "Estimated at measured RPM +%.3f dB", measured))
                                .foregroundStyle(measured > 0.6 ? Color.orange : Color.secondary)
                        }
                        if let change = decision.estimatedChangeDB, let guarded = decision.guardedChangeDB {
                            Text(String(format: "Target +%.3f dB · With reserve +%.3f dB", change, guarded))
                            if let budget = decision.guardedMaskingDB {
                                Text(String(format: "Masking used for control %.1f dB", budget))
                            }
                        }
                        if let reserve = decision.rpmReserve {
                            Text("Overshoot reserve \(reserve[0]) / \(reserve[1]) RPM")
                        }
                    }
                }
                .font(.caption)
                .foregroundStyle(.secondary)
            }

            if let error = state.decisionLogError {
                Text("Decision log unavailable. \(error)").font(.caption).foregroundStyle(.orange)
            } else {
                Button("Show Decision Log") {
                    if !NSWorkspace.shared.open(DecisionLog.folder) {
                        state.decisionLogError = "Finder could not open the log folder."
                    }
                }
                .font(.caption)
            }

            // Ambient estimate
            if !output.ambientEstimate.isEmpty {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Estimated room spectrum • relative dB")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    ambientSpectrumView(output.ambientEstimate)
                        .frame(height: 40)
                }
            }

            if output.fanTargets.count == 2, output.uncertainty.count == 2 {
                Text(String(format: "Core ML before limits %.0f%% / %.0f%% · Mismatch %.0f%% / %.0f%%",
                            100 * output.leftTarget, 100 * output.rightTarget,
                            100 * output.leftUncertainty, 100 * output.rightUncertainty))
                    .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
            }
        }
        .padding(12)
        .background(Color(NSColor.controlBackgroundColor))
        .clipShape(RoundedRectangle(cornerRadius: 8))
    }

    private func temperature(_ label: String, _ value: Double?) -> some View {
        HStack(spacing: 5) {
            Text(label).foregroundStyle(.secondary)
            Text(value.map { String(format: "%.1f°C", $0) } ?? "Unavailable")
                .fontWeight(.medium)
        }.accessibilityElement(children: .combine)
    }

    private func fanSpeedView(label: String, rpm: Int, maximum: Int, increase: Int?, measured: Int?) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(label)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Spacer()
                Text("\(rpm) RPM")
                    .font(.caption.monospaced())
            }
            ProgressView(value: Double(min(rpm, maximum)), total: Double(maximum))
                .tint(.blue)
                .accessibilityHidden(true)
            if let increase {
                Text(state.currentMode == .observe ? "Preview +\(increase) RPM" : "Requested +\(increase) RPM")
                    .font(.caption.monospacedDigit()).foregroundStyle(.blue)
                if let measured {
                    Text(String(format: "Measured %+d RPM", measured))
                        .font(.caption.monospacedDigit())
                        .help("Current fan speed compared with the macOS baseline at the start of this boost.")
                }
            }
        }
        .frame(maxWidth: .infinity)
        .accessibilityElement(children: .combine)
    }

    private func ambientSpectrumView(_ spectrum: [Float]) -> some View {
        GeometryReader { geo in
            let barWidth = geo.size.width / CGFloat(spectrum.count)
            let minDb: Float = -100
            let maxDb: Float = 0

            HStack(alignment: .bottom, spacing: 1) {
                ForEach(0..<spectrum.count, id: \.self) { i in
                    let normalized = (spectrum[i] - minDb) / (maxDb - minDb)
                    let height = geo.size.height * CGFloat(clamp(normalized, 0, 1))
                    Rectangle()
                        .fill(Color.blue.opacity(0.6 + 0.4 * Double(normalized)))
                        .frame(width: max(1, barWidth - 1), height: max(1, height))
                }
            }
        }
    }

    private var sensorReadingsCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Sensors")
                .font(.subheadline)
                .fontWeight(.medium)

            if let error = state.sensorStatus {
                Text(error).font(.caption).foregroundStyle(.orange)
            }
            if let snapshot = state.currentSnapshot {
                LazyVGrid(columns: [GridItem(.adaptive(minimum: 70))], spacing: 8) {
                    sensorTile("CPU", "\(String(format: "%.1f", snapshot.temperatures.cpuTemp))°C")
                    sensorTile("GPU", snapshot.temperatures.hasGPUReading
                        ? "\(String(format: "%.1f", snapshot.temperatures.gpuTemp))°C" : "Unavailable")
                    if let temperature = snapshot.temperatures.proximityTemp {
                        sensorTile("Mainboard", "\(String(format: "%.1f", temperature))°C")
                    }

                    sensorTile("Left Fan", "\(snapshot.fans.leftActualRPM) RPM")
                    sensorTile("Right Fan", "\(snapshot.fans.rightActualRPM) RPM")
                }
            } else {
                Text("No sensor data")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
        .padding(12)
        .background(Color(NSColor.controlBackgroundColor))
        .clipShape(RoundedRectangle(cornerRadius: 8))
    }

    private func sensorTile(_ label: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(label)
                .font(.caption2)
                .foregroundStyle(.secondary)
            Text(value)
                .font(.caption.monospaced())
                .fontWeight(.medium)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(8)
        .background(Color(NSColor.windowBackgroundColor))
        .clipShape(RoundedRectangle(cornerRadius: 6))
    }

    private var performanceCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Performance")
                .font(.subheadline)
                .fontWeight(.medium)

            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text("\(state.inferenceCount)")
                        .font(.title2.monospaced())
                        .fontWeight(.bold)
                    Text("Inferences")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                Spacer()
                VStack(alignment: .trailing, spacing: 2) {
                    Text(String(format: "%.1f ms", state.averageInferenceMs))
                        .font(.title2.monospaced())
                        .fontWeight(.bold)
                    Text("Avg Latency")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }

            if state.sharedModelReady {
                Label("Core ML plan · \(state.plannedDevices)", systemImage: "cpu")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .help("Core ML’s preferred devices for this model. Actual device use can vary.")
            }
        }
        .padding(12)
        .background(Color(NSColor.controlBackgroundColor))
        .clipShape(RoundedRectangle(cornerRadius: 8))
    }

    private var helperStatusCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            Label(state.helperReady ? "Fan Helper Ready" : state.helperReportsManualControl ? "Fan Control Unavailable" : "Fan Helper Setup",
                  systemImage: state.helperReady ? "checkmark.circle.fill" : "wrench.and.screwdriver")
                .font(.subheadline)
                .foregroundStyle(state.helperReady ? .green : .secondary)
            if !state.helperConnected && !state.helperBusy {
                DisclosureGroup("Connection details") {
                    Text(state.helperStatusText).font(.caption).textSelection(.enabled)
                }.font(.caption).foregroundStyle(.secondary)
            } else {
                Text(state.helperStatusText).font(.caption).foregroundStyle(.secondary)
                    .textSelection(.enabled)
            }
            if !state.helperConnected && !state.helperBusy {
                Text(state.helperNeedsUpdate
                     ? "The helper is linked to another MacFan build. Approve the update to use Adaptive and calibration. Your fan measurements stay in place."
                     : "Automatic calibration and Adaptive need the helper. macOS will ask for administrator approval.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            HStack {
                Button(state.helperInstallTitle) { state.installHelper() }
                    .disabled(state.helperReportsManualControl || state.isInitializing || !state.sharedModelReady)
                Button("Reconnect") { state.reconnectHelper() }
                if state.helperBusy { ProgressView().controlSize(.small) }
            }
            .disabled(state.helperBusy || state.isCalibrating || state.isChangingMode || state.currentMode == .adaptive)
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color(NSColor.controlBackgroundColor))
        .clipShape(RoundedRectangle(cornerRadius: 8))
    }

    // MARK: - Footer

    private var footerView: some View {
        VStack(spacing: 8) {
            // Mode picker
            Picker("Mode", selection: Binding(
                get: { state.currentMode },
                set: { state.setMode($0) }
            )) {
                ForEach(OperationMode.allCases) { mode in
                    Text(mode == .system ? "System" : mode.displayName)
                        .tag(mode)
                        .disabled(mode == .adaptive && state.currentMode != .adaptive && state.adaptiveBlocker != nil)
                }
            }
            .pickerStyle(.segmented)
            .disabled(state.isInitializing || state.isCalibrating || state.isChangingMode || state.helperBusy)
            .help(state.adaptiveBlocker ?? "Choose a MacFan mode")
            .padding(.horizontal, 16)

            // Status line
            HStack {
                if state.currentMode == .system {
                    Label(state.systemControlRestored ? "Automatic confirmed" : "System mode", systemImage: "gear")
                        .font(.caption)
                } else if state.isCalibrating {
                    Label("Calibration in progress", systemImage: "waveform")
                        .font(.caption)
                } else if !state.isInitializing && !state.sharedModelReady {
                    Label(state.sensorStatus == nil ? "Check model" : "Check sensors", systemImage: "exclamationmark.triangle")
                        .font(.caption).foregroundStyle(.orange)
                } else if !state.microphoneReady {
                    Label(state.microphoneError == nil ? "Waiting for microphone" : "Check microphone", systemImage: "mic")
                        .font(.caption)
                        .foregroundStyle(.orange)
                } else if state.waitingForSensors {
                    Label("Waiting for sensors", systemImage: "hourglass")
                        .font(.caption)
                        .foregroundStyle(.orange)
                } else if state.sensorStatus != nil {
                    Label("Check sensors", systemImage: "exclamationmark.triangle").font(.caption).foregroundStyle(.orange)
                } else if state.helperBusy {
                    Label("Checking helper", systemImage: "hourglass").font(.caption)
                } else if !state.helperConnected && state.helperNeedsUpdate {
                    Label("Update helper", systemImage: "arrow.triangle.2.circlepath")
                        .font(.caption).foregroundStyle(.orange)
                } else if !state.isInitializing && !state.helperReady {
                    Label(state.helperConnected ? "Check fan control" : "Helper needed", systemImage: "wrench.and.screwdriver")
                        .font(.caption).foregroundStyle(.orange)
                } else if !state.isInitializing && !state.canUseAdaptive {
                    Label(state.modelAvailable ? "Observe only" : "Setup needed", systemImage: "ear").font(.caption)
                } else if state.currentMode == .calibrate {
                    Label("Open Observe to preview", systemImage: "eye").font(.caption)
                } else if state.currentOutput != nil && state.latestDecision?.gpuC == nil {
                    Label("Waiting for GPU", systemImage: "hourglass").font(.caption).foregroundStyle(.orange)
                } else if state.adaptiveBlocker == nil {
                    Label(state.currentMode == .adaptive ? "Adaptive on" : "Adaptive ready", systemImage: "checkmark.circle.fill")
                        .font(.caption)
                        .foregroundStyle(.green)
                } else {
                    Label(state.inferenceStopped ? "Observe paused" : "Warming up…", systemImage: "hourglass")
                        .font(.caption)
                        .foregroundStyle(.orange)
                }
                Spacer()
                if let snapshot = state.currentSnapshot {
                    Text("Updated \(snapshot.timestamp, style: .time)")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                Button("Quit") { NSApplication.shared.terminate(nil) }
                    .buttonStyle(.borderless)
                    .font(.caption)
            }
            .padding(.horizontal, 16)
            .padding(.bottom, 12)
        }
    }
}

// MARK: - Helpers

extension InferenceLogEntry {
    var fanHeading: String {
        switch event {
        case .acknowledged: "Fan speeds · Boost requested"
        case .wouldBoost: "Fan speeds · Preview only"
        case .preparing: "Fan speeds · Checking baseline"
        default: "Fan speeds · No boost"
        }
    }

    var increaseRPM: [Int]? {
        let targets: [Int]?
        switch (mode, event) {
        case (.observe, .wouldBoost): targets = previewRPM
        case (.adaptive, .acknowledged): targets = acknowledgedRPM
        default: return nil
        }
        guard let targets, let baselineRPM, targets.count == 2, baselineRPM.count == 2 else { return nil }
        return zip(targets, baselineRPM).map(-)
    }

    /// The first acknowledgement still has a pre-command sample. Only subsequent
    /// readings with active feedback can show a measured change from the baseline.
    var measuredIncreaseRPM: [Int]? {
        guard mode == .adaptive, event == .acknowledged, measuredSpeedChangeDB != nil,
              let actualRPM, let baselineRPM, actualRPM.count == 2, baselineRPM.count == 2 else { return nil }
        return zip(actualRPM, baselineRPM).map(-)
    }
}

private func clamp<T: Comparable>(_ value: T, _ min: T, _ max: T) -> T {
    Swift.max(min, Swift.min(max, value))
}

// MARK: - Preview

#Preview {
    ContentView()
        .environment(AppState())
        .frame(width: 400, height: 600)
}
