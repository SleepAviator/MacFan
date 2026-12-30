import Foundation
import IOKit.ps

/// Check the supplying source, not whether the battery is currently charging.
/// Missing or unrecognized power information must never authorize fan control.
public enum PowerSource {
    public static var onAC: Bool {
        guard let snapshot = IOPSCopyPowerSourcesInfo()?.takeRetainedValue(),
              let source = IOPSGetProvidingPowerSourceType(snapshot)?.takeUnretainedValue()
        else { return false }
        return permitsControl(source as String)
    }

    static func permitsControl(_ source: String?) -> Bool {
        source == kIOPMACPowerKey
    }
}
