import Foundation
import os.log
import MacFanCore

/// One serialized hardware owner and an independent timer, never an app-driven watchdog.
final class FanController: @unchecked Sendable {
    private let hardware = MacHardware()
    private let queue = DispatchQueue(label: "com.macfan.helper.hardware", qos: .userInteractive)
    private let logger = Logger(subsystem: "com.macfan.helper", category: "FanController")
    private var timer: DispatchSourceTimer?
    private var modeKeys: [String] = []
    private var minimum: [Int] = []
    private var maximum: [Int] = []
    private var baseline: [Int] = []
    private var adaptive = false
    private var hasUnlockKey = false
    private var manualStartedAt: Double = 0
    private var owner: UUID?
    private var session: String?
    private var lastSequence: UInt64 = 0
    private var leaseUntil: Double = 0
    private var prepareAfter: Double = 0
    private var prepareDeadline: Double = 0
    private var prepareReply: ((Bool, NSString?) -> Void)?
    private struct TargetReadback {
        let rpm: [Int]
        let deadline: Double
        let commandReply: ((NSData?, NSString?) -> Void)?
    }
    private var pendingReadback: TargetReadback?
    private var acknowledgedRPM: [Int] = []
    private var needsRestore = false
    private var restoreReply: ((Bool, NSString?) -> Void)?
    private var restoreDeadline: Double = 0
    private var lastSafetyEvent: String?
    private var lastRestoreError: String?
    private var initializationError: Error?
    private var shutdownCompletion: ((Bool) -> Void)?
    private var shutdownDeadline: Double = 0

    init() {
        needsRestore = FileManager.default.fileExists(atPath: HelperConfiguration.recoveryPath)
        do { try initializeHardware() }
        catch {
            initializationError = error
            logger.error("Hardware unavailable: \(error.localizedDescription, privacy: .public)")
        }
        if needsRestore { startWatchdog() }
    }

    // Run independently of the client for the entire time we might own the
    // fans, including crash recovery. No timer is needed between sessions.
    private func startWatchdog() {
        guard timer == nil else { return }
        let source = DispatchSource.makeTimerSource(queue: queue)
        source.schedule(deadline: .now(), repeating: .milliseconds(250), leeway: .milliseconds(20))
        source.setEventHandler { [weak self] in self?.watchdog() }
        timer = source
        source.resume()
    }

    private func initializeHardware() throws {
        try hardware.open()
        try hardware.requireSupportedModel()
        modeKeys = try hardware.modeKeys()
        hasUnlockKey = try hardware.smc.contains("Ftst")
        if hasUnlockKey {
            let unlock = try hardware.smc.read("Ftst")
            guard unlock.type == "ui8 ", unlock.bytes.count == 1 else {
                throw MacFanError.invalidSensorData("Unsupported Ftst control format.")
            }
        }
        // Recovery does not depend on healthy temperature or fan-limit reads.
        if needsRestore {
            lastSafetyEvent = "Restoring an interrupted MacFan session after helper restart."
            try restoreHardware()
        }
        let limits = try hardware.limits()
        minimum = limits.min
        maximum = limits.max
    }

    private func requireHardware() throws {
        if let initializationError { throw initializationError }
        guard !needsRestore || owner != nil else {
            throw MacFanError.helperCommandFailed(lastRestoreError ?? "System fan restoration is still pending.")
        }
    }

    func status(reply: @escaping (NSData?, NSString?) -> Void) {
        queue.async {
            do {
                try self.requireHardware()
                let modes = try self.modeKeys.map { try self.hardware.smc.number($0) }
                let unlocked = try self.hasUnlockKey && self.hardware.smc.number("Ftst") != 0
                let status = HelperStatus(model: self.hardware.model, snapshot: try self.hardware.snapshot(),
                    minimumRPM: self.minimum, maximumRPM: self.maximum,
                    manualControlActive: self.needsRestore || modes != [0, 0] || unlocked, lastSafetyEvent: self.lastSafetyEvent)
                reply(try JSONEncoder().encode(status) as NSData, nil)
            } catch { reply(nil, error.localizedDescription as NSString) }
        }
    }

    func begin(owner: UUID, session: String, validUntil: Double, adaptive: Bool, reply: @escaping (Bool, NSString?) -> Void) {
        queue.async {
            var ownsPreparation = false
            do {
                try self.requireHardware()
                guard self.shutdownCompletion == nil else { throw self.failure("Helper is stopping.") }
                try self.requireFresh(validUntil)
                guard UUID(uuidString: session) != nil else { throw self.failure("Invalid control session.") }
                guard self.owner == nil, !self.needsRestore else { throw self.failure("Another control session is active.") }
                try self.checkSafety(adaptive: adaptive)
                let modes = try self.modeKeys.map { try self.hardware.smc.number($0) }
                let unlocked = try self.hasUnlockKey && self.hardware.smc.number("Ftst") != 0
                guard !unlocked, modes == [0, 0] else {
                    throw self.failure("Another fan utility has manual control. Return it to automatic mode first.")
                }
                let fans = try self.hardware.fans()
                self.baseline = try fans.automaticFloor(minimum: self.minimum, maximum: self.maximum)
                if adaptive && !AdaptiveController.permits(self.baseline, baseline: self.baseline, maxRPM: self.maximum) {
                    throw self.failure("Automatic cooling already exceeds the boost limit.")
                }
                // Durable recovery intent precedes the very first write. launchd restarts us after crashes.
                try Data("restore-system-control\n".utf8).write(to: URL(fileURLWithPath: HelperConfiguration.recoveryPath), options: .atomic)
                self.needsRestore = true
                self.startWatchdog()
                self.adaptive = adaptive
                self.owner = owner
                self.session = session
                self.lastSequence = 0
                self.prepareReply = reply
                ownsPreparation = true
                self.prepareDeadline = HelperConfiguration.now + 8
                self.prepareAfter = HelperConfiguration.now + (self.hasUnlockKey ? 3 : 0)
                if self.hasUnlockKey { try self.hardware.smc.writeNumber("Ftst", value: 1) }
                // Older firmware needs time to yield after Ftst; newer versions use direct mode writes.
                // The watchdog remains running during either preparation path.
            } catch {
                if ownsPreparation { self.abort(error.localizedDescription) }
                else { reply(false, error.localizedDescription as NSString) }
            }
        }
    }

    func setSpeeds(owner: UUID, session: String, sequence: UInt64, validUntil: Double,
                   left: Float, right: Float, reply: @escaping (NSData?, NSString?) -> Void) {
        queue.async {
            do {
                // A watchdog stop closes the session before firmware reports automatic
                // mode. Return the cause of that stop even while recovery is pending.
                guard self.owner == owner, self.session == session, self.prepareReply == nil else {
                    let reason = self.owner == nil ? (self.lastSafetyEvent ?? "No active control session.") : "Invalid control session."
                    throw AdaptiveThermalHold.commandError(reason)
                }
                try self.requireHardware()
                guard self.pendingReadback == nil else { throw self.failure("Previous command is still pending.") }
                guard HelperConfiguration.now < self.leaseUntil else { throw MacFanError.leaseExpired }
                try self.requireFresh(validUntil)
                guard sequence > self.lastSequence else { throw self.failure("Stale fan command.") }
                guard left.isFinite, right.isFinite, (0...1).contains(left), (0...1).contains(right) else {
                    throw self.failure("Fan targets must be finite values between zero and one.")
                }
                try self.checkSafety(adaptive: self.adaptive)
                let targets = [left, right].enumerated().map { index, normalized in
                    // Preserve physical minimums. 0 means minimum command, never stopped fans.
                    max(self.minimum[index], min(self.maximum[index], Int((Double(normalized) * Double(self.maximum[index])).rounded())))
                }
                // Targets can change between the app's decision and this write.
                // This applies to calibration as well as Adaptive.
                try self.checkTargets(self.hardware.fans())
                guard zip(targets, self.baseline).allSatisfy(>=) else {
                    throw self.failure("Automatic cooling demand exceeds the requested speed. Try again when the Mac is idle.")
                }
                if self.adaptive {
                    guard HelperConfiguration.now - self.manualStartedAt < 17,
                          AdaptiveController.permits(targets, baseline: self.baseline, maxRPM: self.maximum) else {
                        throw self.failure("Adaptive request outside the allowed boost range or duration.")
                    }
                }
                for index in targets.indices {
                    guard try self.hardware.smc.number(self.modeKeys[index]) == 1 else {
                        throw self.failure("Firmware released manual fan control.")
                    }
                    try self.hardware.smc.writeNumber("F\(index)Tg", value: Double(targets[index]))
                }
                self.lastSequence = sequence
                self.leaseUntil = validUntil
                self.startReadback(targets, reply: reply)
            } catch {
                let message = error.localizedDescription
                if self.owner == owner { self.abort(message) }
                reply(nil, message as NSString)
            }
        }
    }

    func restore(owner: UUID, reply: @escaping (Bool, NSString?) -> Void) {
        queue.async {
            guard self.owner == nil || self.owner == owner else {
                reply(false, "Another MacFan connection owns fan control."); return
            }
            guard self.restoreReply == nil else {
                reply(false, "Already waiting for automatic fan control."); return
            }
            self.closeSession("Control session ended.")
            do {
                if let initializationError = self.initializationError { throw initializationError }
                if self.needsRestore { try self.restoreHardware() }
                else { try self.confirmAutomatic() }
                reply(true, nil)
            } catch {
                guard self.needsRestore else {
                    reply(false, error.localizedDescription as NSString)
                    return
                }
                // The watchdog retries restoration every 250 ms. Wait for its
                // readback before replying, within the client's 3 s timeout.
                self.restoreReply = reply
                self.restoreDeadline = HelperConfiguration.now + 1.5
                self.recordRestoreError(error)
            }
        }
    }

    func disconnected(owner: UUID) {
        queue.async {
            if self.owner == owner { self.abort("App disconnected; returning fans to macOS.") }
        }
    }

    /// Dispatch-source signals use the same queue boundary as normal requests.
    func shutdown(completion: @escaping (Bool) -> Void) {
        queue.async {
            self.abort("Helper is stopping; returning fans to macOS.")
            if !self.needsRestore { completion(true) }
            else {
                self.shutdownCompletion = completion
                self.shutdownDeadline = HelperConfiguration.now + 8
            }
        }
    }

    func systemWillSleep(completion: @escaping () -> Void) {
        queue.async {
            if self.needsRestore { self.abort("Mac went to sleep during fan control.") }
            // Firmware power management remains authoritative; recovery intent is retained
            // if this final pre-sleep write fails, and the timer retries on wake.
            completion()
        }
    }

    private func watchdog() {
        defer {
            if let reply = restoreReply, !needsRestore || HelperConfiguration.now >= restoreDeadline {
                restoreReply = nil
                if needsRestore {
                    reply(false, (lastRestoreError ?? "Automatic fan control still unconfirmed.") as NSString)
                } else { reply(true, nil) }
            }
            if let completion = shutdownCompletion, !needsRestore || HelperConfiguration.now >= shutdownDeadline {
                shutdownCompletion = nil
                if needsRestore { logger.fault("Shutdown restoration failed; recovery marker retained.") }
                completion(!needsRestore)
            }
            if !needsRestore && owner == nil && restoreReply == nil && shutdownCompletion == nil {
                timer?.cancel()
                timer = nil
            }
        }
        if initializationError != nil {
            if needsRestore {
                do { try initializeHardware(); initializationError = nil }
                catch { recordRestoreError(error) }
            }
            return
        }
        if needsRestore, owner == nil {
            do { try restoreHardware() } catch { recordRestoreError(error) }
            return
        }
        guard owner != nil else { return }
        do {
            try checkSafety(adaptive: adaptive)
            let now = HelperConfiguration.now
            if prepareReply != nil {
                guard now < prepareDeadline else { throw failure("Fan-control preparation timed out.") }
                if pendingReadback != nil {
                    try checkReadback()
                } else if now >= prepareAfter {
                    // A rejected mode write is retried on the next tick, without blocking thermal checks.
                    do {
                        let current = try hardware.fans().automaticFloor(minimum: minimum, maximum: maximum)
                        baseline = zip(baseline, current).map(max)
                        if adaptive && !AdaptiveController.permits(baseline, baseline: baseline, maxRPM: maximum) {
                            throw failure("Cooling demand increased during preparation.")
                        }
                        for index in 0..<2 {
                            try hardware.smc.writeNumber(modeKeys[index], value: 1)
                            try hardware.smc.writeNumber("F\(index)Tg", value: Double(baseline[index]))
                        }
                        startReadback(baseline, reply: nil)
                    } catch MacFanError.smcWriteFailed(let key, let code) where modeKeys.contains(key) {
                        // A mode write can be temporarily refused while firmware yields.
                        lastSafetyEvent = "Preparing fan control: \(key) returned \(code)."
                    } catch {
                        throw error
                    }
                }
            } else if now >= leaseUntil || (adaptive && now - manualStartedAt >= 17) {
                throw MacFanError.leaseExpired
            } else {
                let modes = try modeKeys.map { try hardware.smc.number($0) }
                guard modes == [1, 1] else { throw failure("Firmware released manual fan control.") }
                let fans = try hardware.fans()
                if now - manualStartedAt > 10, fans.actualRPMs.contains(where: { $0 < 300 }) {
                    throw failure("A fan is not spinning while under manual control.")
                }
                if pendingReadback != nil {
                    try checkReadback(modes: modes, fans: fans)
                } else {
                    try checkTargets(fans)
                }
            }
        } catch { abort(error.localizedDescription) }
    }

    private func checkTargets(_ fans: FanReading) throws {
        guard fans.matchesTargets(acknowledgedRPM) else {
            throw failure("Fan targets changed outside MacFan. Returning control to macOS.")
        }
    }

    private func checkSafety(adaptive: Bool) throws {
        guard PowerSource.onAC else {
            throw failure("AC power unavailable. Returning fan control to macOS.")
        }
        let temperatures = try hardware.temperatures()
        if adaptive && !temperatures.hasGPUReading {
            throw MacFanError.adaptiveThermalHold(AdaptiveThermalHold.gpu.rawValue)
        }
        guard temperatures.hasGPUReading else { throw failure("GPU temperature unavailable. Returning to automatic cooling.") }
        let peak = (temperatures.allTemps + [temperatures.proximityTemp].compactMap { $0 }).max()!
        if adaptive && peak >= 85 { throw MacFanError.adaptiveThermalHold(AdaptiveThermalHold.temperature.rawValue) }
        guard peak < MacFanConstants.thermalGuardThreshold else { throw MacFanError.thermalGuardTriggered(peak) }
        guard ProcessInfo.processInfo.thermalState != .serious,
              ProcessInfo.processInfo.thermalState != .critical else {
            if adaptive { throw MacFanError.adaptiveThermalHold(AdaptiveThermalHold.pressure.rawValue) }
            throw failure("macOS reports high thermal pressure.")
        }
    }

    private func requireFresh(_ validUntil: Double) throws {
        let remaining = validUntil - HelperConfiguration.now
        guard remaining.isFinite, remaining > 0, remaining <= MacFanConstants.commandLeaseDuration else {
            throw failure("Expired or invalid command deadline.")
        }
    }

    // The first SMC read can still show the old target. Retry only the reads on
    // watchdog ticks so temperature, sleep, disconnect and expiry stay live.
    private func startReadback(_ rpm: [Int], reply: ((NSData?, NSString?) -> Void)?) {
        pendingReadback = TargetReadback(rpm: rpm, deadline: HelperConfiguration.now + 1, commandReply: reply)
        do { try checkReadback() } catch { abort(error.localizedDescription) }
    }

    private func checkReadback(modes currentModes: [Double]? = nil, fans currentFans: FanReading? = nil) throws {
        guard let pending = pendingReadback else { return }
        let modes = try currentModes ?? modeKeys.map { try hardware.smc.number($0) }
        let fans = try currentFans ?? hardware.fans()
        let now = HelperConfiguration.now
        for index in pending.rpm.indices {
            let requested = pending.rpm[index], reported = fans.targetRPMs[index]
            guard modes[index] == 1, abs(reported - requested) <= 5 else {
                if now < pending.deadline { return }
                let phase = prepareReply == nil ? "command" : "preparation"
                throw failure("Fan \(index + 1) \(phase) failed. Requested \(requested) RPM, controller reported \(reported) RPM, mode \(modes[index]).")
            }
        }
        acknowledgedRPM = pending.rpm
        if let reply = pending.commandReply {
            guard now < leaseUntil else { throw MacFanError.leaseExpired }
            let response = HelperResponse(success: true, leftActualRPM: fans.leftActualRPM,
                rightActualRPM: fans.rightActualRPM, leaseExpiresAt: Date().addingTimeInterval(leaseUntil - now))
            let data = try JSONEncoder().encode(response)
            pendingReadback = nil
            reply(data as NSData, nil)
        } else {
            guard now < prepareDeadline else { throw failure("Fan-control preparation timed out.") }
            pendingReadback = nil
            let reply = prepareReply
            prepareReply = nil
            manualStartedAt = now
            leaseUntil = now + MacFanConstants.commandLeaseDuration
            lastSafetyEvent = nil
            reply?(true, nil)
        }
    }

    private func closeSession(_ reason: String) {
        owner = nil
        adaptive = false
        session = nil
        leaseUntil = 0
        let reply = prepareReply
        prepareReply = nil
        let commandReply = pendingReadback?.commandReply
        pendingReadback = nil
        acknowledgedRPM = []
        reply?(false, reason as NSString)
        commandReply?(nil, reason as NSString)
    }

    private func abort(_ reason: String) {
        lastSafetyEvent = reason
        logger.warning("\(reason, privacy: .public)")
        closeSession(reason)
        if needsRestore {
            do { try restoreHardware() } catch { recordRestoreError(error) }
        }
    }

    private func restoreHardware() throws {
        var errors: [String] = []
        // Attempt every reset even if one fails. The final mode readback determines ownership.
        for key in modeKeys {
            do { try hardware.smc.writeNumber(key, value: 0) }
            catch { errors.append(error.localizedDescription) }
        }
        if hasUnlockKey {
            do { try hardware.smc.writeNumber("Ftst", value: 0) }
            catch { errors.append(error.localizedDescription) }
        }
        // Once mode is automatic, only the system should write the RPM target.
        do { try confirmAutomatic() }
        catch {
            if errors.isEmpty { throw error }
            throw failure("Automatic mode not acknowledged. \(error.localizedDescription) \(errors.joined(separator: "; "))")
        }
        if !errors.isEmpty { logger.warning("Reset writes reported errors, but automatic mode was read back: \(errors.joined(separator: "; "), privacy: .public)") }
        if FileManager.default.fileExists(atPath: HelperConfiguration.recoveryPath) {
            try FileManager.default.removeItem(atPath: HelperConfiguration.recoveryPath)
        }
        needsRestore = false
        lastRestoreError = nil
    }

    private func confirmAutomatic() throws {
        let modes = try modeKeys.map { try hardware.smc.number($0) }
        let unlocked = try hasUnlockKey && hardware.smc.number("Ftst") != 0
        guard !unlocked, modes == [0, 0] else {
            throw failure("Automatic mode not yet confirmed. Fan modes \(modes), override \(unlocked).")
        }
    }

    private func recordRestoreError(_ error: Error) {
        let message = error.localizedDescription
        if lastRestoreError != message { logger.fault("Fan restoration pending: \(message, privacy: .public)") }
        lastRestoreError = message
    }
    private func failure(_ message: String) -> MacFanError { .helperCommandFailed(message) }
}
