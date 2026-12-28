import Foundation
import Security
import IOKit
import IOKit.pwr_mgt
import os.log
import MacFanCore

// This executable also provides a read-only diagnostic entry point. It never installs,
// restores or writes fan state in --inspect mode and can run as a normal user.
if CommandLine.arguments.dropFirst() == ["--inspect"] {
    do {
        let hardware = MacHardware()
        try hardware.open()
        var values: [String: Any] = [:]
        let keys = MacHardware.performanceKeys + MacHardware.efficiencyKeys + MacHardware.gpuKeys
            + ["Tm0P", "FNum", "F0Ac", "F1Ac", "F0Tg", "F1Tg", "F0Mn", "F1Mn", "F0Mx", "F1Mx", "F0Md", "F1Md", "F0md", "F1md", "Ftst"]
        for key in keys {
            do {
                let value = try hardware.smc.read(key)
                values[key] = ["type": value.type, "value": try value.number(key: key)]
            } catch { values[key] = ["error": error.localizedDescription] }
        }
        var report: [String: Any] = ["model": hardware.model, "readOnly": true, "values": values]
        var telemetryFailed = false
        do {
            let snapshot = try hardware.snapshot()
            report["snapshot"] = try JSONSerialization.jsonObject(with: JSONEncoder().encode(snapshot))
            report["modelTemperatureChannels"] = snapshot.temperatures.allTemps.count
        } catch {
            report["telemetryError"] = error.localizedDescription
            telemetryFailed = true
        }
        let data = try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
        FileHandle.standardOutput.write(data)
        FileHandle.standardOutput.write(Data("\n".utf8))
        exit(telemetryFailed ? 2 : 0)
    } catch {
        FileHandle.standardError.write(Data("\(error.localizedDescription)\n".utf8))
        exit(1)
    }
}

struct ClientPolicy {
    let requirement: String
    let userID: uid_t

    init() throws {
        guard geteuid() == 0 else { throw MacFanError.helperCommandFailed("Install the helper before starting its daemon.") }
        // Trust roots must not be writable by the user whose signature is being checked.
        for path in ["/Library", "/Library/PrivilegedHelperTools", HelperConfiguration.installDirectory, HelperConfiguration.policyPath] {
            var metadata = stat()
            guard lstat(path, &metadata) == 0, metadata.st_uid == 0,
                  metadata.st_mode & 0o022 == 0, metadata.st_mode & S_IFMT != S_IFLNK else {
                throw MacFanError.helperCommandFailed("Untrusted helper installation at \(path).")
            }
        }
        let data = try Data(contentsOf: URL(fileURLWithPath: HelperConfiguration.policyPath))
        guard let policy = try PropertyListSerialization.propertyList(from: data, format: nil) as? [String: Any],
              let hash = policy["AppCDHash"] as? String, hash.range(of: "^[0-9a-f]{40}$", options: .regularExpression) != nil,
              let uid = policy["UserID"] as? NSNumber, uid.uint32Value >= 501 else {
            throw MacFanError.helperCommandFailed("Invalid installed client policy.")
        }
        requirement = "identifier \"com.macfan.app\" and cdhash H\"\(hash)\""
        userID = uid.uint32Value
        var parsed: SecRequirement?
        guard SecRequirementCreateWithString(requirement as CFString, [], &parsed) == errSecSuccess else {
            throw MacFanError.helperCommandFailed("Invalid code-signing requirement.")
        }
    }
}

final class FanControlService: NSObject, FanControlProtocol {
    let owner = UUID()
    let controller: FanController
    init(_ controller: FanController) { self.controller = controller }
    func getStatus(reply: @escaping (NSData?, NSString?) -> Void) { controller.status(reply: reply) }
    func beginControl(session: String, validUntil: Double, adaptive: Bool, reply: @escaping (Bool, NSString?) -> Void) {
        controller.begin(owner: owner, session: session, validUntil: validUntil, adaptive: adaptive, reply: reply)
    }
    func setFanSpeeds(session: String, sequence: UInt64, validUntil: Double, left: Float, right: Float, reply: @escaping (NSData?, NSString?) -> Void) {
        controller.setSpeeds(owner: owner, session: session, sequence: sequence, validUntil: validUntil, left: left, right: right, reply: reply)
    }
    func restoreSystemControl(reply: @escaping (Bool, NSString?) -> Void) { controller.restore(owner: owner, reply: reply) }
}

final class HelperListener: NSObject, NSXPCListenerDelegate {
    let controller: FanController
    let policy: ClientPolicy
    init(controller: FanController, policy: ClientPolicy) { self.controller = controller; self.policy = policy }
    func listener(_ listener: NSXPCListener, shouldAcceptNewConnection connection: NSXPCConnection) -> Bool {
        guard connection.effectiveUserIdentifier == policy.userID else { return false }
        // macOS checks the authenticated sender of every message, without PID lookup races.
        connection.setCodeSigningRequirement(policy.requirement)
        let service = FanControlService(controller)
        connection.exportedInterface = NSXPCInterface(with: FanControlProtocol.self)
        connection.exportedObject = service
        let owner = service.owner
        let controller = self.controller
        connection.invalidationHandler = { controller.disconnected(owner: owner) }
        connection.interruptionHandler = { controller.disconnected(owner: owner) }
        connection.resume()
        return true
    }
}

final class PowerObserver {
    let controller: FanController
    var connection: io_connect_t = 0
    var port: IONotificationPortRef?
    var notifier: io_object_t = 0
    init(controller: FanController) throws {
        self.controller = controller
        connection = IORegisterForSystemPower(Unmanaged.passUnretained(self).toOpaque(), &port, { context, _, message, argument in
            guard let context else { return }
            let observer = Unmanaged<PowerObserver>.fromOpaque(context).takeUnretainedValue()
            let token = Int(bitPattern: argument)
            // IOKit's function-like iokit_common_msg macros are not imported by Swift.
            // IOMessage.h defines these as (0x38 << 26) | 0x270 / 0x280.
            if message == 0xe0000270 { // kIOMessageCanSystemSleep
                IOAllowPowerChange(observer.connection, token)
            } else if message == 0xe0000280 { // kIOMessageSystemWillSleep
                observer.controller.systemWillSleep { IOAllowPowerChange(observer.connection, token) }
            }
        }, &notifier)
        guard connection != 0, let port, let source = IONotificationPortGetRunLoopSource(port)?.takeUnretainedValue() else {
            throw MacFanError.helperCommandFailed("Cannot register sleep notifications.")
        }
        CFRunLoopAddSource(CFRunLoopGetMain(), source, .defaultMode)
    }
    deinit {
        if notifier != 0 { IODeregisterForSystemPower(&notifier) }
        if connection != 0 { IOServiceClose(connection) }
        if let port { IONotificationPortDestroy(port) }
    }
}

do {
    let policy = try ClientPolicy()
    let controller = FanController()
    let powerObserver = try PowerObserver(controller: controller)
    let delegate = HelperListener(controller: controller, policy: policy)
    let listener = NSXPCListener(machServiceName: HelperConfiguration.serviceName)
    listener.delegate = delegate
    // Signal handlers only enqueue work; never call IOKit or Foundation from POSIX handlers.
    signal(SIGTERM, SIG_IGN)
    signal(SIGINT, SIG_IGN)
    let signals = [SIGTERM, SIGINT].map { number -> DispatchSourceSignal in
        let source = DispatchSource.makeSignalSource(signal: number, queue: .main)
        source.setEventHandler { controller.shutdown { success in exit(success ? 0 : 1) } }
        source.resume()
        return source
    }
    listener.resume()
    withExtendedLifetime((listener, delegate, signals, powerObserver)) { RunLoop.main.run() }
} catch {
    Logger(subsystem: "com.macfan.helper", category: "Startup").fault("\(error.localizedDescription, privacy: .public)")
    FileHandle.standardError.write(Data("\(error.localizedDescription)\n".utf8))
    exit(1)
}
