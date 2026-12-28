import Foundation
import Darwin

/// Exact, shared responses on the existing XPC error channel. Only adaptive
/// begin/set can report a recoverable hold. Restoration errors remain fatal.
public enum AdaptiveThermalHold: String {
    case temperature = "Adaptive paused at the 85°C thermal limit."
    case pressure = "Adaptive paused for high macOS thermal pressure."
    case gpu = "Adaptive paused for unavailable GPU temperature."

    public static func commandError(_ message: String) -> MacFanError {
        if let hold = Self(rawValue: message) { return .adaptiveThermalHold(hold.rawValue) }
        return .helperCommandFailed(message)
    }
}

public enum HelperConfiguration {
    public static let serviceName = "com.macfan.helper"
    public static let protocolVersion = 2
    public static let installDirectory = "/Library/PrivilegedHelperTools/com.macfan.helper"
    public static let policyPath = installDirectory + "/client.plist"
    public static let recoveryPath = installDirectory + "/active-session"

    /// Same host-wide clock in both processes, including time spent asleep.
    public static var now: Double {
        var info = mach_timebase_info_data_t()
        mach_timebase_info(&info)
        return Double(mach_continuous_time()) * Double(info.numer) / Double(info.denom) / 1_000_000_000
    }
}

public struct HelperStatus: Codable, Sendable {
    public let protocolVersion: Int
    public let model: String
    public let snapshot: SensorSnapshot
    public let minimumRPM: [Int]
    public let maximumRPM: [Int]
    public let manualControlActive: Bool
    public let lastSafetyEvent: String?

    public init(model: String, snapshot: SensorSnapshot, minimumRPM: [Int], maximumRPM: [Int],
                manualControlActive: Bool, lastSafetyEvent: String?) {
        protocolVersion = HelperConfiguration.protocolVersion
        self.model = model
        self.snapshot = snapshot
        self.minimumRPM = minimumRPM
        self.maximumRPM = maximumRPM
        self.manualControlActive = manualControlActive
        self.lastSafetyEvent = lastSafetyEvent
    }
}

/// Only bounded fan operations are exposed. No file paths, shell commands, minimum-RPM
/// writes or arbitrary SMC keys cross the privileged boundary.
@objc public protocol FanControlProtocol {
    func getStatus(reply: @escaping (NSData?, NSString?) -> Void)
    func beginControl(session: String, validUntil: Double, adaptive: Bool, reply: @escaping (Bool, NSString?) -> Void)
    func setFanSpeeds(session: String, sequence: UInt64, validUntil: Double, left: Float, right: Float,
                      reply: @escaping (NSData?, NSString?) -> Void)
    func restoreSystemControl(reply: @escaping (Bool, NSString?) -> Void)
}
