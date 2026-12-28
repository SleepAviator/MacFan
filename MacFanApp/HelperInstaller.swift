import Foundation
import MacFanCore

/// The administrator dialog is shown only after an explicit Install/Reinstall click.
enum HelperInstaller {
    static func install() async throws {
        guard let installer = Bundle.main.url(forResource: "install-helper", withExtension: "sh") else {
            throw MacFanError.helperCommandFailed("Installer missing. Rebuild with scripts/build-app.sh.")
        }
        func shellQuote(_ value: String) -> String { "'" + value.replacingOccurrences(of: "'", with: "'\\''") + "'" }
        let command = "/bin/bash " + shellQuote(installer.path) + " " + shellQuote(Bundle.main.bundleURL.path) + " " + String(getuid())
        let quoted = command.replacingOccurrences(of: "\\", with: "\\\\").replacingOccurrences(of: "\"", with: "\\\"")
        let source = "do shell script \"\(quoted)\" with administrator privileges"
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            DispatchQueue.global(qos: .userInitiated).async {
                do {
                    let process = Process()
                    let pipe = Pipe()
                    process.executableURL = URL(fileURLWithPath: "/usr/bin/osascript")
                    process.arguments = ["-e", source]
                    process.standardOutput = pipe
                    process.standardError = pipe
                    try process.run()
                    let output = pipe.fileHandleForReading.readDataToEndOfFile()
                    process.waitUntilExit()
                    guard process.terminationStatus == 0 else {
                        throw MacFanError.helperCommandFailed(String(data: output, encoding: .utf8) ?? "Helper installation failed.")
                    }
                    continuation.resume()
                } catch { continuation.resume(throwing: error) }
            }
        }
    }
}
