import SwiftUI
import IOKit.ps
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

// The panel uses the Dock artwork in color. The status item gets a separate
// template so macOS can tint it for light and dark menu bars.
@MainActor
enum MacFanMark {
    static let rotor: NSImage? = {
        guard let url = Bundle.main.url(forResource: "MacFanRotor", withExtension: "svg"),
              let image = NSImage(contentsOf: url), image.isValid else { return nil }
        return image
    }()

    static var statusImage: NSImage? {
        guard let image = rotor?.copy() as? NSImage else {
            return NSImage(systemSymbolName: "fan.fill", accessibilityDescription: "MacFan")
        }
        image.size = NSSize(width: 18, height: 18)
        image.isTemplate = true
        image.accessibilityDescription = "MacFan"
        return image
    }
}

// MARK: - App Delegate

@MainActor
class AppDelegate: NSObject, NSApplicationDelegate {
    private var statusItem: NSStatusItem?
    private var popover: NSPopover?
    private var powerSource: CFRunLoopSource?
    let appState = AppState()
    private let logger = Logger(subsystem: "com.macfan", category: "AppDelegate")

    func applicationDidFinishLaunching(_ notification: Notification) {
        logger.info("MacFan App launching")

        // The main window and menu-bar popover observe the same state.
        let state = appState

        // Setup menu bar
        setupMenuBar(with: state)

        guard state.isSupportedMac else { return }
        // Subscribe before the first read so an unplug at launch cannot be lost.
        guard let source = IOPSCreateLimitedPowerNotification({ context in
            guard let context else { return }
            MainActor.assumeIsolated {
                Unmanaged<AppDelegate>.fromOpaque(context).takeUnretainedValue().refreshPower()
            }
        }, Unmanaged.passUnretained(self).toOpaque())?.takeRetainedValue() else {
            state.powerChanged(onAC: false)
            state.powerIdleError = "Power monitoring is unavailable. Reopen MacFan to retry."
            return
        }
        powerSource = source
        CFRunLoopAddSource(CFRunLoopGetMain(), source, .commonModes)
        NSWorkspace.shared.notificationCenter.addObserver(self, selector: #selector(didWake(_:)),
            name: NSWorkspace.didWakeNotification, object: nil)
        refreshPower()
    }

    @objc private func didWake(_ notification: Notification) { refreshPower() }

    private func refreshPower() {
        appState.powerChanged(onAC: PowerSource.onAC)
    }

    deinit {
        if let powerSource { CFRunLoopSourceInvalidate(powerSource) }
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
            button.image = MacFanMark.statusImage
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
    let hardwareModel: String
    var isSupportedMac: Bool { hardwareModel == MacHardware.supportedModel }
    private var hasStartedInitialization = false
    var showSetupGuide: Bool
    var setupGuideStep = 0

    public init(preferences: UserDefaults = .standard, hardwareModel: String = MacHardware().model) {
        self.preferences = preferences
        self.hardwareModel = hardwareModel
        let supported = hardwareModel == MacHardware.supportedModel
        showSetupGuide = supported && !preferences.bool(forKey: "onboarding.completed")
            && !preferences.bool(forKey: "onboarding.neverShowAgain")
        isInitializing = supported
    }

    func openSetupGuide() {
        guard isSupportedMac, !isPowerIdle, !isCalibrating else { return }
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
        guard isSupportedMac, !isPowerIdle, !shuttingDown, !showSetupGuide, !hasStartedInitialization else { return }
        hasStartedInitialization = true
        isInitializing = true
        initializationTask = Task { await initialize() }
    }

    // Keep only the power notification alive while unplugged. A quick reconnect
    // must wait for the previous session's microphone and fan lease to close.
    private(set) var isPowerIdle = false
    private(set) var powerTask: Task<Void, Never>?
    var powerIdleError: String?
    private var onAC = true
    private var shuttingDown = false
    private var initializationTask: Task<Void, Never>?
    private var helperTask: Task<Void, Never>?
    private var resumeMode: OperationMode = .observe

    func powerChanged(onAC: Bool) {
        guard isSupportedMac, !shuttingDown else { return }
        self.onAC = onAC
        if onAC {
            guard powerTask == nil else { return }
            if isPowerIdle {
                isPowerIdle = false
                currentMode = resumeMode == .system ? .system : .observe
            }
            startIfReady()
            return
        }
        guard !isPowerIdle else { return }
        isPowerIdle = true
        powerIdleError = nil
        // An interrupted mode change must never silently re-enable control.
        if isChangingMode {
            resumeMode = .system
        } else if currentMode != .observe {
            resumeMode = currentMode == .calibrate ? .observe : currentMode
        }
        currentMode = .system
        isInitializing = false
        guard hasStartedInitialization || sensorManager != nil || inferenceLoop != nil else { return }
        cancelWork()
        powerTask = Task {
            await stopServices()
            // A fresh sensor history and helper validation are required on AC.
            sensorManager = nil
            modelManager = nil
            inferenceLoop = nil
            calibrationManager = nil
            helperClient = nil
            helperConnected = false
            helperReportsManualControl = false
            systemControlRestored = false
            helperStatusText = "Checking helper…"
            currentSnapshot = nil
            currentOutput = nil
            latestDecision = nil
            lastInferenceTime = nil
            microphoneReady = false
            microphoneError = nil
            isBufferReady = false
            sensorStatus = nil
            sharedModelReady = false
            personalPolicy = nil
            inferenceStopped = false
            waitingForSensors = false
            hasStartedInitialization = false
            powerTask = nil
            if self.onAC { powerChanged(onAC: true) }
        }
    }

    // Mode
    var currentMode: OperationMode = .observe {
        didSet { sensorManager?.gpuMonitoringEnabled = currentMode != .system }
    }
    private(set) var modeTask: Task<Void, Never>?
    var isChangingMode: Bool { modeTask != nil }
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
    var plannedDevices = "Checking…"
    var modelAvailable: Bool { sharedModelReady && personalPolicy != nil }
    var canUseAdaptive: Bool { isSupportedMac && modelAvailable && (personalPolicy?.listenerScale ?? 0) > 0 }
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
    var helperReportsManualControl = false
    var helperBusy = false
    var helperNeedsUpdate = false
    var helperInstallTitle: String {
        if helperConnected { return "Reinstall Helper…" }
        return helperNeedsUpdate ? "Update Helper…" : "Install Helper…"
    }
    var helperStatusText = "Checking helper…"
    var helperReady: Bool { helperConnected && !helperReportsManualControl && !helperBusy }
    var canCalibrate: Bool {
        isSupportedMac && !isPowerIdle && sharedModelReady && helperReady && !isInitializing &&
            !isChangingMode && !isCalibrating && microphoneReady && microphoneError == nil && sensorStatus == nil
    }

    /// One reason shared by the picker, the setup prompts and programmatic requests.
    /// Five samples enable predictions. The controller still requires all 60 to boost.
    var adaptiveBlocker: String? {
        guard isSupportedMac else { return "This Mac is unsupported." }
        if isPowerIdle { return "Connect AC power to use Adaptive." }
        if isInitializing { return "Finishing setup…" }
        if let microphoneError { return microphoneError }
        if !sharedModelReady { return "The shared model could not be loaded." }
        if !canUseAdaptive { return "Measure this Mac’s fans in Calibrate first." }
        if helperBusy { return "Checking the fan helper…" }
        if !helperConnected && helperNeedsUpdate { return "Choose Update Helper in Observe to authorize this build." }
        if !helperConnected { return "Install or reconnect the fan helper in Observe." }
        if helperReportsManualControl { return "Return both fans to automatic, then click Reconnect." }
        if let sensorStatus { return sensorStatus }
        if inferenceStopped { return "Restart Observe to get a fresh prediction." }
        if !microphoneReady || !isBufferReady || currentOutput == nil || waitingForSensors {
            return "Wait for a fresh prediction in Observe."
        }
        return nil
    }

    // Components (initialized lazily)
    var sensorManager: SensorManager?
    var modelManager: ModelManager?
    var inferenceLoop: InferenceLoopManager?
    var calibrationManager: CalibrationManager?
    var helperClient: HelperClient?

    private let logger = Logger(subsystem: "com.macfan", category: "AppState")

    // MARK: - Initialization

    private func initialize() async {
        defer { isInitializing = false; initializationTask = nil }
        guard !Task.isCancelled else { return }
        let extractor = AudioFeatureExtractor()
        let preparator = TensorPreparator(maxRPM: [5779, 6241])
        let sensors = SensorManager(audioSessionManager: AudioSessionManager(featureExtractor: extractor),
                                    tensorPreparator: preparator)
        let model = ModelManager()
        let helper = HelperClient()
        sensorManager = sensors
        sensors.gpuMonitoringEnabled = currentMode != .system
        modelManager = model
        helperClient = helper
        calibrationManager = CalibrationManager(sensorManager: sensors, helper: helper)
        setupCallbacks()
        do { try sensors.startTelemetry() }
        catch {
            sensorStatus = error.localizedDescription
            policyStatus = "Could not start the temperature and fan sensors. Reopen MacFan to retry."
            setError(error)
            return
        }
        refreshMicrophones()
        reconnectHelper()
        do {
            let compiled = try await model.loadModelFromBundle()
            guard !Task.isCancelled else { return }
            sharedModelReady = true
            if #available(macOS 14.4, *) {
                // Diagnostics must not delay setup or disable a usable model.
                Task {
                    guard !isPowerIdle, modelManager === model else { return }
                    do { plannedDevices = try await ModelManager.plannedDevices(for: compiled) }
                    catch {
                        plannedDevices = "Unavailable"
                        logger.notice("Could not inspect the Core ML plan: \(error.localizedDescription)")
                    }
                }
            } else {
                plannedDevices = "Requires macOS 14.4"
            }
            if let policy = try ListenerProfileStore.current.load() {
                activate(policy, model: model, sensors: sensors, helper: helper)
            } else {
                policyStatus = "Measure the sound of your fans once with the built-in mic to enable Adaptive."
            }
        } catch {
            guard !Task.isCancelled else { return }
            policyStatus = sharedModelReady
                ? "Your saved profile could not be used. Run Calibrate again. \(error.localizedDescription)"
                : error.localizedDescription
            calibrationMessage = policyStatus
            logger.error("Inference unavailable; calibration remains available: \(error.localizedDescription)")
        }
        guard !Task.isCancelled, currentMode != .system else { return }
        do { try await startMonitoring(sensors) }
        catch {
            guard !Task.isCancelled else { return }
            inferenceStopped = true
            setError(error)
        }
    }

    private func startMonitoring(_ sensors: SensorManager) async throws {
        microphoneReady = false
        microphoneError = nil
        if modelAvailable { policyStatus = "Waiting for a fresh built-in microphone reading." }
        do { try await sensors.startMicrophone() }
        catch {
            if modelAvailable { policyStatus = "Observe is paused until the built-in microphone is available." }
            if case MacFanError.microphonePermissionDenied = error {
                microphoneError = "Enable MacFan in System Settings → Privacy & Security → Microphone, then retry."
            } else {
                microphoneError = error.localizedDescription
            }
            throw error
        }
    }

    private func noteCaptureFailure(_ error: Error) {
        guard case MacFanError.audioEngineFailed(let cause) = error, currentMode != .system else { return }
        microphoneReady = false
        microphoneError = cause.localizedDescription
        inferenceStopped = true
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

    private func cancelWork() {
        initializationTask?.cancel()
        helperTask?.cancel()
        modeTask?.cancel()
        calibrationTask?.cancel()
        inferenceLoop?.cancel()
        sensorManager?.suspend()
    }

    func shutdown() async {
        shuttingDown = true
        if isPowerIdle {
            await powerTask?.value
            return
        }
        cancelWork()
        await stopServices()
    }

    private func stopServices() async {
        await initializationTask?.value
        await modeTask?.value
        await calibrationTask?.value
        var failures: [String] = []
        do { try await inferenceLoop?.stopAndWait() }
        catch {
            failures.append("Fan handback was not confirmed. \(error.localizedDescription)")
            logger.error("Boost restoration: \(error.localizedDescription)")
        }
        do { try await sensorManager?.stop() }
        catch {
            failures.append("Audio shutdown: \(error.localizedDescription)")
            logger.error("Audio shutdown: \(error.localizedDescription)")
        }
        await helperTask?.value
        if helperConnected {
            do {
                if let helperClient, !(try await helperClient.restoreSystemControl()) {
                    throw MacFanError.helperCommandFailed("Fan restoration was not acknowledged.")
                }
            } catch {
                failures.append("Fan handback was not confirmed. \(error.localizedDescription)")
                logger.error("Fan restoration: \(error.localizedDescription)")
            }
        }
        if !failures.isEmpty {
            powerIdleError = failures.joined(separator: "\n")
            resumeMode = .system
        }
        await decisionLog.flush()
    }

    func setupCallbacks() {
        sensorManager?.onSnapshot = { [weak self] snapshot in
            guard self?.isPowerIdle == false else { return }
            self?.currentSnapshot = snapshot
            self?.sensorStatus = nil
            self?.isBufferReady = self?.sensorManager?.isBufferReady ?? false
        }

        sensorManager?.onMicFeatures = { [weak self] _ in
            guard let self, !self.isPowerIdle, self.currentMode != .system, self.microphoneError == nil,
                  !self.microphoneReady else { return }
            self.microphoneReady = true
            guard self.modelAvailable, self.sensorManager?.isActive == true else { return }
            self.policyStatus = self.isBufferReady ? "Preparing the first prediction" : "Collecting sensor history"
            if self.currentMode == .observe && !self.isChangingMode {
                self.inferenceLoop?.start(mode: .observe)
            }
        }

        sensorManager?.onError = { [weak self] error in
            guard let self, !self.isPowerIdle else { return }
            self.noteCaptureFailure(error)
            if self.sensorManager?.hasTelemetry != true { self.currentSnapshot = nil }
            self.sensorStatus = error.localizedDescription
            self.isBufferReady = false
            self.currentOutput = nil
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
            guard let self, !self.isPowerIdle else { return }
            self.waitingForSensors = false
            self.currentOutput = output
            self.policyStatus = status
            self.lastInferenceTime = Date()
            self.inferenceCount += 1
            self.averageInferenceMs = self.modelManager?.getPerformanceStats().averageInferenceTimeMs ?? 0
            if self.resumeMode == .adaptive, self.currentMode == .observe, self.adaptiveBlocker == nil {
                self.setMode(.adaptive)
            }
        }

        inferenceLoop?.onError = { [weak self] error in
            guard let self, !self.isPowerIdle else { return }
            self.noteCaptureFailure(error)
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
        guard isSupportedMac, !isPowerIdle, !helperBusy, !isCalibrating, currentMode != .adaptive else { return }
        helperBusy = true
        helperTask = Task {
            defer { helperBusy = false; helperTask = nil }
            guard !Task.isCancelled else { return }
            await refreshHelperStatus()
        }
    }

    @discardableResult
    private func refreshHelperStatus() async -> Bool {
        guard !isPowerIdle, let helperClient else { return false }
        helperClient.reconnect()
        do {
            let status = try await helperClient.getStatus()
            guard !isPowerIdle, self.helperClient === helperClient else { return false }
            try status.validateHardware()
            helperConnected = true
            helperNeedsUpdate = false
            helperReportsManualControl = status.manualControlActive
            if status.manualControlActive {
                helperStatusText = "The fans are in manual mode. Return both fans to automatic, then click Reconnect."
            } else {
                helperStatusText = "Connected to the local fan helper."
                if let event = status.lastSafetyEvent { helperStatusText += "\nLast event: \(event)" }
            }
            return true
        } catch {
            guard !isPowerIdle, self.helperClient === helperClient else { return false }
            helperConnected = false
            helperReportsManualControl = false
            helperStatusText = "The matching helper is unavailable. \(error.localizedDescription)"
            do {
                helperNeedsUpdate = try HelperInstaller.needsUpdate()
            } catch {
                helperNeedsUpdate = false
                helperStatusText += "\nCould not check the installed helper policy. \(error.localizedDescription)"
            }
            return false
        }
    }

    func installHelper() {
        guard isSupportedMac, !isPowerIdle, sharedModelReady, !isInitializing, !helperBusy, !helperReportsManualControl,
              !isCalibrating, !isChangingMode, currentMode != .adaptive, let helperClient else { return }
        helperBusy = true
        helperStatusText = "Waiting for administrator approval…"
        helperTask = Task {
            defer { helperBusy = false; helperTask = nil }
            do {
                try Task.checkCancellation()
                if helperConnected, !(try await helperClient.restoreSystemControl()) {
                    throw MacFanError.helperCommandFailed("Automatic control was not confirmed. Installation stopped.")
                }
                try Task.checkCancellation()
                helperClient.reconnect()
                helperConnected = false
                try await HelperInstaller.install {
                    self.helperStatusText = "Checking the installed helper…"
                    return await self.refreshHelperStatus()
                }
            } catch {
                guard !Task.isCancelled else { return }
                helperConnected = false
                helperReportsManualControl = false
                helperStatusText = error.localizedDescription
                setError(error)
            }
        }
    }

    // MARK: - Actions

    func refreshMicrophones() {
        guard !isPowerIdle else { return }
        referenceDevices = MicrophoneDevice.available().filter { !$0.isBuiltIn }
        if !selectedReferenceID.isEmpty && !referenceDevices.contains(where: { $0.id == selectedReferenceID }) {
            selectedReferenceID = ""
            calibrationMessage = "Reference disconnected. Built-in mic selected for the next calibration."
        }
    }

    func setMode(_ mode: OperationMode) {
        guard isSupportedMac, !isPowerIdle, !shuttingDown, !isInitializing, !isCalibrating, !isChangingMode, !helperBusy else { return }
        if mode == .adaptive, let reason = adaptiveBlocker {
            presentError(reason)
            return
        }
        resumeMode = .observe
        modeTask = Task {
            defer {
                waitingForSensors = false
                modeTask = nil
            }
            systemControlRestored = false
            do {
                try await inferenceLoop?.stopAndWait()
                try Task.checkCancellation()
                let restartAudio = currentMode == .system || microphoneError != nil ||
                    (inferenceStopped && !microphoneReady)
                if mode == .system || (restartAudio && currentMode != .system) {
                    microphoneReady = false
                    try await sensorManager?.pauseMicrophone()
                    try Task.checkCancellation()
                    if mode == .system { currentMode = .system }
                }
                if helperConnected {
                    guard try await helperClient?.restoreSystemControl() == true else {
                        throw MacFanError.helperCommandFailed("Automatic fan control was not confirmed.")
                    }
                    systemControlRestored = true
                }
                try Task.checkCancellation()
                if mode == .adaptive {
                    guard let helperClient, let personalPolicy, let sensorManager else {
                        throw MacFanError.helperConnectionFailed
                    }
                    let status = try await helperClient.getStatus()
                    try Task.checkCancellation()
                    try status.validateAutomatic(for: personalPolicy)
                    try sensorManager.validateFreshness()
                }
                currentOutput = nil
                latestDecision = nil
                lastInferenceTime = nil
                inferenceStopped = false
                currentMode = mode
                if mode != .system, restartAudio, let sensorManager {
                    try await startMonitoring(sensorManager)
                    try Task.checkCancellation()
                }
                if modelAvailable && microphoneReady { policyStatus = "Waiting for fresh predictions" }
                if mode == .calibrate { refreshMicrophones() }
                else if modelAvailable && microphoneReady && mode != .system { inferenceLoop?.start(mode: mode) }
            } catch {
                guard !Task.isCancelled else { return }
                if currentMode != .system { currentMode = .observe }
                currentOutput = nil
                inferenceStopped = true
                policyStatus = error.localizedDescription
                setError(error)
                await refreshHelperStatus()
            }
        }
    }

    func startCalibration(probeOnly: Bool) {
        guard isSupportedMac, !isPowerIdle, currentMode == .calibrate, !isCalibrating, !isInitializing,
              !isChangingMode, !helperBusy, microphoneError == nil,
              let manager = calibrationManager, let model = modelManager, let sensors = sensorManager,
              let helper = helperClient else { return }
        guard probeOnly || canCalibrate else { return }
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
                try Task.checkCancellation()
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
                guard !isPowerIdle, !shuttingDown else { return }
                if !probeOnly { await refreshHelperStatus() }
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
        presentError(error.localizedDescription)
    }

    private func presentError(_ message: String) {
        lastError = message
        showError = true
        logger.error("Error: \(message)")
    }

    func dismissError() {
        showError = false
        lastError = nil
    }
}

