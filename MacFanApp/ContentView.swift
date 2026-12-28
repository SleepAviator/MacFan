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
                if state.showSetupGuide {
                    SetupGuideView()
                } else {
                switch state.currentMode {
                case .observe:
                    observeView
                case .adaptive:
                    adaptiveView
                case .calibrate:
                    calibrateView
                case .system:
                    systemView
                }
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)

            if !state.showSetupGuide {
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
            Image(systemName: "fan.fill")
                .font(.title2)
                .foregroundStyle(.blue)
            Text("MacFan")
                .font(.headline)
            let version = Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "–"
            let build = Bundle.main.object(forInfoDictionaryKey: "CFBundleVersion") as? String ?? "–"
            Text("\(version) · Build \(build)")
                .font(.caption.weight(.medium)).foregroundStyle(.secondary)
            Spacer()
            if !state.showSetupGuide {
                Button { state.openSetupGuide() } label: {
                    Image(systemName: "questionmark.circle")
                }
                .buttonStyle(.borderless)
                .help("Open the getting started guide")
                .accessibilityLabel("Getting started")
                .disabled(state.isCalibrating || state.isChangingMode || state.helperBusy)
            }
            // Thermal status indicator
            thermalStatusIndicator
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
                    Text(state.modelAvailable ? "M1 Max • Fan measurements loaded" : (state.isInitializing ? "Starting…" : state.sharedModelReady ? "Measure this Mac’s fans" : "Shared model unavailable"))
                        .font(.subheadline)
                    Text(state.policyStatus).font(.callout).foregroundStyle(.secondary)
                    if let policy = state.personalPolicy {
                        maskingInfo(policy)
                    } else if state.sharedModelReady {
                        Button("Set Up Calibration") { state.setMode(.calibrate) }
                            .disabled(state.helperBusy || state.isChangingMode || state.isInitializing)
                    }
                    if !state.isBufferReady && !state.waitingForSensors && state.modelAvailable && state.sensorStatus == nil {
                        Text("Allow about 5 seconds for the first readings.")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                    if state.inferenceStopped {
                        Button("Restart Observe") { state.setMode(.observe) }
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                if let output = state.currentOutput { inferenceOutputCard(output) }
                sensorReadingsCard
                helperStatusCard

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
                    Text(state.waitingForSensors ? "Boosts paused. MacFan is monitoring readings only." :
                        "The built-in mic checks whether room sound can mask extra airflow. macOS controls the fans between boosts.")
                        .font(.caption).foregroundStyle(.secondary)
                    Button("Return to System") { state.setMode(.system) }
                }.frame(maxWidth: .infinity, alignment: .leading)

                // Current inference output
                if let output = state.currentOutput {
                    inferenceOutputCard(output)
                }

                // Sensor readings
                sensorReadingsCard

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
                helperStatusCard
                if !state.isCalibrating {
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
                        .disabled(state.isInitializing || state.isChangingMode || state.helperBusy)
                    Button("Start Automatic Fan Calibration") { state.startCalibration(probeOnly: false) }
                        .disabled(!state.sharedModelReady || !state.helperConnected || state.isInitializing || state.isChangingMode || state.helperBusy)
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
                ProgressView(value: state.calibrationProgress)
                Text(state.calibrationMessage).font(.caption).textSelection(.enabled)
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
        case .idle: return "Ready to Calibrate"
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
            Image(systemName: "gear.badge.checkmark")
                .font(.system(size: 48))
                .foregroundStyle(.green)

            Text(state.systemControlRestored ? "System Control Restored" : "System Mode")
                .font(.title2)
                .fontWeight(.semibold)

            Text(state.systemControlRestored ? "The helper confirmed that macOS has automatic fan control." : "MacFan is not sending fan commands. Connect the helper to confirm fan control status.")
                .font(.body)
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
                .padding(.horizontal, 24)

            Button("Switch to Observe Mode") {
                state.setMode(.observe)
            }
            .buttonStyle(.borderedProminent)
            .controlSize(.large)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .padding(16)
    }

    // MARK: - Cards

    private func inferenceOutputCard(_ output: ModelOutput) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("Core ML proposal")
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
                // Left fan
                fanTargetView(
                    label: "Left",
                    target: output.leftTarget,
                    uncertainty: output.leftUncertainty,
                    currentRPM: state.currentSnapshot?.fans.leftActualRPM ?? 0
                )

                // Right fan
                fanTargetView(
                    label: "Right",
                    target: output.rightTarget,
                    uncertainty: output.rightUncertainty,
                    currentRPM: state.currentSnapshot?.fans.rightActualRPM ?? 0
                )
            }

            if output.thermalForecast.count == 2 {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Average internal temperature forecast")
                    Text(String(format: "Next 5 s   %.1f°C     ·     Next 2 min   %.1f°C",
                                output.thermalForecast[0], output.thermalForecast[1]))
                        .monospacedDigit()
                    if output.historySamples < MacFanConstants.historyLength {
                        Text("History \(output.historySamples)/60 s · macOS controls both fans")
                    } else if let decision = state.latestDecision {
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
                            Text(String(format: "Target +%.3f dB · Quiet room + reserve +%.3f dB", change, guarded))
                        }
                        if let reserve = decision.rpmReserve {
                            Text("Overshoot reserve \(reserve[0]) / \(reserve[1]) RPM")
                        }
                        if let rpm = decision.acknowledgedRPM, let base = decision.baselineRPM {
                            Text("Requested above macOS +\(rpm[0] - base[0]) / +\(rpm[1] - base[1]) RPM")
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
        }
        .padding(12)
        .background(Color(NSColor.controlBackgroundColor))
        .clipShape(RoundedRectangle(cornerRadius: 8))
    }

    private func fanTargetView(label: String, target: Float, uncertainty: Float, currentRPM: Int) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(label)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Spacer()
                Text("\(currentRPM) RPM")
                    .font(.caption.monospaced())
                    .foregroundStyle(.secondary)
            }

            // Target slider visualization
            GeometryReader { geo in
                ZStack(alignment: .leading) {
                    // Track
                    RoundedRectangle(cornerRadius: 4)
                        .fill(Color.gray.opacity(0.2))
                        .frame(height: 8)

                    // Uncertainty range
                    if uncertainty > 0 {
                        let uncWidth = geo.size.width * CGFloat(uncertainty)
                        let centerX = geo.size.width * CGFloat(target)
                        RoundedRectangle(cornerRadius: 4)
                            .fill(Color.blue.opacity(0.2))
                            .frame(width: uncWidth, height: 8)
                            .position(x: centerX, y: 4)
                    }

                    // Target indicator
                    Circle()
                        .fill(Color.blue)
                        .frame(width: 12, height: 12)
                        .offset(x: geo.size.width * CGFloat(target) - 6, y: -2)
                }
            }
            .frame(height: 16)

            HStack {
                Text(target > 0 ? "\(Int((target * 100).rounded()))%" : "No boost")
                    .font(.caption.monospaced())
                    .fontWeight(.medium)
                Spacer()
                Text("Mismatch \(Int(uncertainty * 100))%")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
        .frame(width: 120)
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

            if let error = state.microphoneError {
                Text(error).font(.caption).foregroundStyle(.orange)
            }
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

            HStack {
                Image(systemName: state.modelManager?.isNEVerified == true ? "checkmark.circle.fill" : "circle")
                    .foregroundStyle(state.modelManager?.isNEVerified == true ? .green : .gray)
                Text(state.modelManager?.isNEVerified == true ? "Neural Engine verified" : "CPU and Neural Engine enabled • Device use unverified")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Spacer()
            }
        }
        .padding(12)
        .background(Color(NSColor.controlBackgroundColor))
        .clipShape(RoundedRectangle(cornerRadius: 8))
    }

    private var helperStatusCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            Label(state.helperConnected ? "Fan Helper Ready" : "Fan Helper Setup",
                  systemImage: state.helperConnected ? "checkmark.circle.fill" : "wrench.and.screwdriver")
                .font(.subheadline)
                .foregroundStyle(state.helperConnected ? .green : .secondary)
            if !state.helperConnected && !state.helperBusy {
                DisclosureGroup("Connection details") {
                    Text(state.helperStatusText).font(.caption).textSelection(.enabled)
                }.font(.caption).foregroundStyle(.secondary)
            } else {
                Text(state.helperStatusText).font(.caption).foregroundStyle(.secondary)
                    .textSelection(.enabled)
            }
            if !state.helperConnected {
                Text("Observe works without the helper. Install this build’s helper for Adaptive. macOS will request administrator approval.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            HStack {
                Button(state.helperConnected ? "Reinstall Helper…" : "Install Helper…") { state.installHelper() }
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
                        .disabled(mode == .adaptive && !state.canUseAdaptive)
                }
            }
            .pickerStyle(.segmented)
            .disabled(state.isCalibrating || state.isChangingMode || state.helperBusy)
            .padding(.horizontal, 16)

            // Status line
            HStack {
                if !state.microphoneReady {
                    Label(state.microphoneError == nil ? "Waiting for microphone" : "Check microphone", systemImage: "mic")
                        .font(.caption)
                        .foregroundStyle(.orange)
                } else if state.waitingForSensors {
                    Label("Waiting for sensors", systemImage: "hourglass")
                        .font(.caption)
                        .foregroundStyle(.orange)
                } else if !state.isInitializing && !state.canUseAdaptive {
                    Label(state.modelAvailable ? "Observe only" : "Setup needed", systemImage: "ear").font(.caption)
                } else if state.isBufferReady && !state.inferenceStopped && state.sensorStatus == nil {
                    Label("Ready", systemImage: "checkmark.circle.fill")
                        .font(.caption)
                        .foregroundStyle(.green)
                } else {
                    Label(state.sensorStatus != nil ? "Check sensors" : (state.inferenceStopped ? "Observe paused" : "Warming up…"), systemImage: "hourglass")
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

private func clamp<T: Comparable>(_ value: T, _ min: T, _ max: T) -> T {
    Swift.max(min, Swift.min(max, value))
}

// MARK: - Preview

#Preview {
    ContentView()
        .environment(AppState())
        .frame(width: 320, height: 480)
}
