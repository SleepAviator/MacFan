import SwiftUI
import os.log
import MacFanCore

// MARK: - App Entry Point

@main
struct MacFanApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) var appDelegate

    var body: some Scene {
        Window("MacFan", id: "main") {
            ContentView()
                .environment(appDelegate.appState)
                .frame(minWidth: 400, minHeight: 560)
        }
        .defaultSize(width: 400, height: 640)
        .defaultPosition(.center)
    }
}

// MARK: - App Delegate

@MainActor
class AppDelegate: NSObject, NSApplicationDelegate {
    private var statusItem: NSStatusItem?
    private var popover: NSPopover?
    let appState = AppState()
    private let logger = Logger(subsystem: "com.macfan", category: "AppDelegate")

    func applicationDidFinishLaunching(_ notification: Notification) {
        logger.info("MacFan App launching")

        // The main window and menu-bar popover observe the same state.
        let state = appState

        // Setup menu bar
        setupMenuBar(with: state)

        // Explain microphone use before starting services on the first launch.
        state.startIfReady()
    }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        Task { @MainActor in
            await appState.shutdown()
            sender.reply(toApplicationShouldTerminate: true)
        }
        return .terminateLater
    }

    private func setupMenuBar(with state: AppState) {
        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)

        if let button = statusItem?.button {
            button.image = NSImage(systemSymbolName: "fan.fill", accessibilityDescription: "MacFan")
            button.action = #selector(togglePopover(_:))
            button.target = self
            button.sendAction(on: [.leftMouseUp, .rightMouseUp])
        }

        // Create popover with content view
        let contentView = ContentView()
            .environment(state)
            .frame(width: 400, height: 600)

        popover = NSPopover()
        popover?.contentSize = NSSize(width: 400, height: 600)
        popover?.behavior = .transient
        popover?.contentViewController = NSHostingController(rootView: contentView)
    }

    @objc private func togglePopover(_ sender: NSStatusBarButton) {
        guard let popover = popover else { return }

        if popover.isShown {
            popover.performClose(sender)
        } else {
            if let button = statusItem?.button {
                popover.show(relativeTo: button.bounds, of: button, preferredEdge: .minY)
            }
        }
    }
}

// MARK: - App State

import Observation

@MainActor
@Observable
public final class AppState {
    private let preferences: UserDefaults
    private var hasStartedInitialization = false
    var showSetupGuide: Bool
    var setupGuideStep = 0

    public init(preferences: UserDefaults = .standard) {
        self.preferences = preferences
        showSetupGuide = !preferences.bool(forKey: "onboarding.completed")
            && !preferences.bool(forKey: "onboarding.neverShowAgain")
    }

    func openSetupGuide() {
        guard !isCalibrating else { return }
        setupGuideStep = 0
        showSetupGuide = true
    }

    enum GuideDismissal { case skipForNow, neverShowAgain, completed }

    func dismissSetupGuide(_ choice: GuideDismissal) {
        switch choice {
        case .skipForNow: break // Session only; offer the guide at the next launch.
        case .neverShowAgain: preferences.set(true, forKey: "onboarding.neverShowAgain")
        case .completed: preferences.set(true, forKey: "onboarding.completed")
        }
        showSetupGuide = false
        startIfReady()
    }

    func startIfReady() {
        guard !showSetupGuide, !hasStartedInitialization else { return }
        hasStartedInitialization = true
        Task { await initialize() }
    }

    // Mode
    var currentMode: OperationMode = .observe
    var isChangingMode = false
    var systemControlRestored = false

    // Sensor data
    var currentSnapshot: SensorSnapshot?
    var microphoneReady = false
    var microphoneError: String?
    var isBufferReady: Bool = false

    // Model output
    var currentOutput: ModelOutput?
    var latestDecision: InferenceLogEntry?
    var lastInferenceTime: Date?

    // Calibration
    var calibrationState: CalibrationManager.CalibrationState = .idle
    var calibrationProgress: Double = 0
    var calibrationMessage: String = ""
    var referenceDevices: [MicrophoneDevice] = []
    var selectedReferenceID = ""
    var calibrationTask: Task<Void, Never>?
    var isCalibrating = false
    var macLevel: Float?
    var referenceLevel: Float?
    var calibrationSessionURL: URL?
    var personalPolicy: PersonalPolicy?
    var sharedModelReady = false
    var modelAvailable: Bool { sharedModelReady && personalPolicy != nil }
    var canUseAdaptive: Bool { modelAvailable && (personalPolicy?.listenerScale ?? 0) > 0 }
    var policyStatus = "Loading shared M1 Max model…"
    var inferenceStopped = false
    var waitingForSensors = false
    var isInitializing = true
    var sensorStatus: String?
    var decisionLogError: String?
    @ObservationIgnored private lazy var decisionLog = DecisionLog { [weak self] message in
        self?.decisionLogError = message
        self?.logger.error("Decision logging stopped: \(message)")
    }

    // Performance
    var inferenceCount: Int = 0
    var averageInferenceMs: Double = 0

    // Errors
    var lastError: String?
    var showError: Bool = false

    // Helper connection
    var helperConnected: Bool = false
    var helperBusy = false
    var helperStatusText = "Checking helper…"

    // Components (initialized lazily)
    var sensorManager: SensorManager?
    var modelManager: ModelManager?
    var inferenceLoop: InferenceLoopManager?
    var calibrationManager: CalibrationManager?
    var helperClient: HelperClient?

    private let logger = Logger(subsystem: "com.macfan", category: "AppState")

    // MARK: - Initialization

    func initialize() async {
        defer { isInitializing = false }
        let extractor = AudioFeatureExtractor()
        let preparator = TensorPreparator(maxRPM: [5779, 6241])
        let sensors = SensorManager(audioSessionManager: AudioSessionManager(featureExtractor: extractor),
                                    tensorPreparator: preparator)
        let model = ModelManager()
        let helper = HelperClient()
        sensorManager = sensors
        modelManager = model
        helperClient = helper
        calibrationManager = CalibrationManager(sensorManager: sensors, helper: helper)
        setupCallbacks()
        refreshMicrophones()
        reconnectHelper()
        do { try sensors.startTelemetry() }
        catch {
            sensorStatus = error.localizedDescription
            setError(error)
        }
        do {
            try await model.loadModelFromBundle()
            sharedModelReady = true
            if let policy = try ListenerProfileStore.current.load() {
                activate(policy, model: model, sensors: sensors, helper: helper)
            } else {
                policyStatus = "Open Calibrate to measure the fans with the built-in mic. macOS controls both fans until then."
            }
        } catch {
            policyStatus = sharedModelReady
                ? "Your saved profile could not be used. Run Calibrate again. \(error.localizedDescription)"
                : error.localizedDescription
            calibrationMessage = policyStatus
            logger.error("Inference unavailable; calibration remains available: \(error.localizedDescription)")
        }
        do {
            try await sensors.startMicrophone()
        } catch {
            microphoneError = error.localizedDescription
            if modelAvailable { policyStatus = "Check microphone access in System Settings and reopen MacFan." }
            setError(error)
        }
    }

    /// Only run at startup or after the previous loop has stopped and released
    /// control. Never reuse old predictions or commands with a new listener.
    private func activate(_ policy: PersonalPolicy, model: ModelManager, sensors: SensorManager, helper: HelperClient) {
        personalPolicy = policy
        sensors.clearCommands()
        currentOutput = nil
        latestDecision = nil
        lastInferenceTime = nil
        inferenceStopped = false
        waitingForSensors = false
        inferenceLoop = InferenceLoopManager(modelManager: model, sensorManager: sensors,
            policy: policy, helperClient: helper)
        setupCallbacks()
        policyStatus = microphoneReady ? "Waiting for fresh predictions" : "Waiting for microphone access."
    }

    func shutdown() async {
        calibrationTask?.cancel()
        await calibrationTask?.value
        do { try await inferenceLoop?.stopAndWait() }
        catch { logger.error("Boost restoration: \(error.localizedDescription)") }
        do { try await sensorManager?.stop() }
        catch { logger.error("Audio shutdown: \(error.localizedDescription)") }
        if helperConnected {
            do {
                if let helperClient, !(try await helperClient.restoreSystemControl()) {
                    throw MacFanError.helperCommandFailed("Fan restoration was not acknowledged.")
                }
            } catch { logger.error("Fan restoration: \(error.localizedDescription)") }
        }
        await decisionLog.flush()
    }

    private func setupCallbacks() {
        sensorManager?.onSnapshot = { [weak self] snapshot in
            self?.currentSnapshot = snapshot
            self?.sensorStatus = nil
            self?.isBufferReady = self?.sensorManager?.isBufferReady ?? false
        }

        sensorManager?.onMicFeatures = { [weak self] _ in
            guard let self, !self.microphoneReady else { return }
            self.microphoneReady = true
            guard self.modelAvailable, self.sensorManager?.isActive == true else { return }
            self.policyStatus = self.isBufferReady ? "Preparing the first prediction" : "Collecting sensor history"
            if self.currentMode == .observe && !self.isChangingMode {
                self.inferenceLoop?.start(mode: .observe)
            }
        }

        sensorManager?.onError = { [weak self] error in
            self?.sensorStatus = error.localizedDescription
            self?.isBufferReady = false
            self?.currentOutput = nil
        }

        inferenceLoop?.onDecision = { [weak self] entry in
            self?.latestDecision = entry
            self?.decisionLog.append(entry)
        }
        inferenceLoop?.onWaiting = { [weak self] reason in
            guard let self else { return }
            self.waitingForSensors = true
            self.currentOutput = nil
            self.policyStatus = self.currentMode == .adaptive
                ? "\(reason) Adaptive will resume automatically when safe."
                : "\(reason) Observe will resume automatically."
        }
        inferenceLoop?.onInference = { [weak self] output, status in
            self?.waitingForSensors = false
            self?.currentOutput = output
            self?.policyStatus = status
            self?.lastInferenceTime = Date()
            self?.inferenceCount += 1
            self?.averageInferenceMs = self?.modelManager?.getPerformanceStats().averageInferenceTimeMs ?? 0
        }

        inferenceLoop?.onError = { [weak self] error in
            guard let self else { return }
            self.waitingForSensors = false
            let wasAdaptive = self.currentMode == .adaptive
            self.currentMode = .observe
            self.currentOutput = nil
            self.inferenceStopped = true
            self.policyStatus = error.localizedDescription
            if wasAdaptive { self.reconnectHelper() }
            self.setError(error)
        }

        calibrationManager?.onStateChange = { [weak self] state, progress in
            self?.calibrationState = state
            self?.calibrationProgress = progress
        }
        calibrationManager?.onProgress = { [weak self] message, progress in
            self?.calibrationMessage = message
            self?.calibrationProgress = progress
        }
    }

    func reconnectHelper() {
        guard !helperBusy, !isCalibrating, currentMode != .adaptive else { return }
        helperBusy = true
        Task {
            defer { helperBusy = false }
            await refreshHelperStatus(reconnect: true)
        }
    }

    private func refreshHelperStatus(reconnect: Bool) async {
        guard let helperClient else { return }
        if reconnect { helperClient.reconnect() }
        do {
            let status = try await helperClient.getStatus()
            helperConnected = true
            if status.manualControlActive {
                helperStatusText = "Connected. A controller is active. Return both fans to automatic before starting."
            } else {
                helperStatusText = "Connected to the local fan helper."
                if let event = status.lastSafetyEvent { helperStatusText += "\nLast event: \(event)" }
            }
        } catch {
            helperConnected = false
            helperStatusText = "The matching helper is unavailable. \(error.localizedDescription)"
        }
    }

    func installHelper() {
        guard !helperBusy, !isCalibrating, !isChangingMode, currentMode != .adaptive else { return }
        helperBusy = true
        helperStatusText = "Waiting for administrator approval…"
        Task {
            defer { helperBusy = false }
            do {
                if helperConnected { _ = try await helperClient?.restoreSystemControl() }
                helperClient?.reconnect()
                helperConnected = false
                try await HelperInstaller.install()
                await refreshHelperStatus(reconnect: true)
            } catch {
                helperStatusText = error.localizedDescription
                setError(error)
            }
        }
    }

    // MARK: - Actions

    func refreshMicrophones() {
        referenceDevices = MicrophoneDevice.available().filter { !$0.isBuiltIn }
        if !selectedReferenceID.isEmpty && !referenceDevices.contains(where: { $0.id == selectedReferenceID }) {
            selectedReferenceID = ""
            calibrationMessage = "Reference disconnected. Built-in mic selected for the next calibration."
        }
    }

    func setMode(_ mode: OperationMode) {
        guard !isCalibrating, !isChangingMode, !helperBusy else { return }
        if mode == .adaptive && !canUseAdaptive {
            let reason = modelAvailable ? "The saved room measurement is unavailable. Calibrate with the built-in mic."
                : "Open Calibrate and measure the fans before using Adaptive."
            setError(MacFanError.invalidSensorData(reason))
            return
        }
        if mode == .adaptive && (!helperConnected || !isBufferReady || inferenceStopped || currentOutput == nil) {
            setError(MacFanError.invalidSensorData("Use Observe until you see a prediction and the helper is connected. The first prediction needs about 5 seconds of sensor data."))
            return
        }
        isChangingMode = true
        Task {
            defer {
                waitingForSensors = false
                isChangingMode = false
            }
            do {
                try await inferenceLoop?.stopAndWait()
                systemControlRestored = false
                if helperConnected {
                    systemControlRestored = try await helperClient?.restoreSystemControl() == true
                }
                if mode == .adaptive {
                    guard let helperClient, let personalPolicy, let sensorManager else {
                        throw MacFanError.helperConnectionFailed
                    }
                    let status = try await helperClient.getStatus()
                    try status.validateAutomatic(for: personalPolicy)
                    try sensorManager.validateFreshness()
                }
                currentOutput = nil
                inferenceStopped = false
                if modelAvailable && microphoneReady { policyStatus = "Waiting for fresh predictions" }
                currentMode = mode
                if mode == .calibrate { refreshMicrophones() }
                else if modelAvailable && microphoneReady && mode != .system { inferenceLoop?.start(mode: mode) }
            } catch {
                currentMode = .observe
                currentOutput = nil
                inferenceStopped = true
                policyStatus = error.localizedDescription
                setError(error)
                await refreshHelperStatus(reconnect: true)
            }
        }
    }

    func startCalibration(probeOnly: Bool) {
        guard currentMode == .calibrate, !isCalibrating, !isInitializing, !isChangingMode, !helperBusy,
              let manager = calibrationManager, let model = modelManager, let sensors = sensorManager,
              let helper = helperClient else { return }
        guard probeOnly || (helperConnected && sharedModelReady) else { return }
        isCalibrating = true
        calibrationState = .idle
        calibrationMessage = "Connecting microphone…"
        macLevel = nil
        referenceLevel = nil
        calibrationProgress = 0
        calibrationSessionURL = nil
        manager.onLevels = { [weak self] mac, reference in
            self?.macLevel = mac
            self?.referenceLevel = reference
        }
        manager.onProgressValue = { [weak self] value in self?.calibrationProgress = value }
        let referenceID = selectedReferenceID
        calibrationTask = Task {
            defer { isCalibrating = false; calibrationTask = nil }
            do {
                try await inferenceLoop?.stopAndWait()
                currentOutput = nil
                latestDecision = nil
                if let profile = try await manager.startCalibration(referenceID: referenceID, probeOnly: probeOnly) {
                    try Task.checkCancellation()
                    try ListenerProfileStore.current.save(profile)
                    activate(profile, model: model, sensors: sensors, helper: helper)
                    calibrationMessage = "Fan measurements saved. Open Observe for fresh predictions from the built-in mic."
                }
                calibrationSessionURL = manager.sessionURL
            } catch {
                calibrationState = .failed
                calibrationMessage = error.localizedDescription
                calibrationSessionURL = manager.sessionURL
                if !probeOnly { await refreshHelperStatus(reconnect: true) }
                setError(error)
            }
        }
    }

    func cancelCalibration() {
        calibrationTask?.cancel()
        calibrationMessage = "Stopping recordings and restoring fan control…"
    }


    // MARK: - Error Handling

    private func setError(_ error: Error) {
        lastError = error.localizedDescription
        showError = true
        logger.error("Error: \(error.localizedDescription)")
    }

    func dismissError() {
        showError = false
        lastError = nil
    }
}

