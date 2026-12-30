import Foundation
import Security
import MacFanCore

/// The administrator dialog is shown only after an explicit click.
@MainActor
enum HelperInstaller {
    /// Explain a failed connection after an app update. This is a UI hint only.
    /// The XPC session still requires authentication in both directions.
    static func needsUpdate() throws -> Bool {
        let file = URL(fileURLWithPath: HelperConfiguration.policyPath)
        guard FileManager.default.fileExists(atPath: file.path) else { return false }
        var running: SecCode?
        var code: SecStaticCode?
        var info: CFDictionary?
        guard SecCodeCopySelf([], &running) == errSecSuccess, let running,
              SecCodeCopyStaticCode(running, [], &code) == errSecSuccess, let code,
              SecCodeCopySigningInformation(code, [], &info) == errSecSuccess,
              let hash = (info as? [String: Any])?[kSecCodeInfoUnique as String] as? Data else {
            throw MacFanError.helperCommandFailed("Could not identify this signed build.")
        }
        return try needsUpdate(policy: Data(contentsOf: file), userID: getuid(), appHash: hash)
    }

    static func needsUpdate(policy: Data, userID: uid_t, appHash: Data) throws -> Bool {
        struct Client: Decodable {
            let UserID: uid_t
            let AppCDHash: String
        }
        let installed = try PropertyListDecoder().decode(Client.self, from: policy)
        guard installed.UserID == userID, appHash.count == 20,
              installed.AppCDHash.range(of: "^[0-9a-f]{40}$", options: .regularExpression) != nil else { return false }
        return installed.AppCDHash != appHash.map { String(format: "%02x", $0) }.joined()
    }

    static func install(verify: () async -> Bool) async throws {
        guard let installer = Bundle.main.url(forResource: "install-helper", withExtension: "sh") else {
            throw MacFanError.helperCommandFailed("Installer missing. Rebuild with scripts/build-app.sh.")
        }
        func shellQuote(_ value: String) -> String { "'" + value.replacingOccurrences(of: "'", with: "'\\''") + "'" }
        let command = "/bin/bash " + shellQuote(installer.path) + " " + shellQuote(Bundle.main.bundleURL.path) + " " + String(getuid())
        let quoted = command.replacingOccurrences(of: "\\", with: "\\\\").replacingOccurrences(of: "\"", with: "\\\"")
        let source = "do shell script \"\(quoted)\" with administrator privileges"
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/osascript")
        process.arguments = ["-e", source]
        try await run(process, verify: verify)
    }

    static func run(_ process: Process, verify: () async -> Bool) async throws {
        // A child can inherit the pipe and keep EOF pending after launchd has
        // already started the service. Read diagnostics only after an error.
        guard let output = tmpfile() else {
            throw MacFanError.helperCommandFailed("Could not open temporary installer output.")
        }
        defer { fclose(output) }
        process.standardOutput = FileHandle.nullDevice
        let errors = FileHandle(fileDescriptor: fileno(output), closeOnDealloc: false)
        process.standardError = errors
        let previous = policyFileID()
        try process.run()
        defer { if process.isRunning { process.terminate() } }
        try await waitForConnection(status: {
            if process.isRunning {
                // The installer atomically replaces client.plist. An already
                // connected old helper must never count as a new installation.
                guard let current = policyFileID(), current != previous else { return .authorizing }
                return .starting
            }
            guard process.terminationStatus == 0 else {
                try errors.seek(toOffset: 0)
                let data = try errors.read(upToCount: 4096) ?? Data()
                let message = String(decoding: data, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
                throw MacFanError.helperCommandFailed(message.isEmpty ? "Installation failed or was cancelled." : message)
            }
            return .starting
        }, verify: verify)
    }

    private static func policyFileID() -> ino_t? {
        var info = stat()
        return lstat(HelperConfiguration.policyPath, &info) == 0 ? info.st_ino : nil
    }

    enum Stage { case authorizing, starting }

    static func waitForConnection(status: () throws -> Stage, verify: () async -> Bool,
                                  now: () -> Double = { HelperConfiguration.now },
                                  pause: () async throws -> Void = { try await Task.sleep(for: .milliseconds(500)) }) async throws {
        let approvalDeadline = now() + 120
        var startupDeadline: Double?
        while true {
            try Task.checkCancellation()
            switch try status() {
            case .authorizing:
                guard now() < approvalDeadline else {
                    throw MacFanError.helperCommandFailed("Administrator approval timed out. Reconnect to check the helper before trying again.")
                }
            case .starting:
                if startupDeadline == nil { startupDeadline = now() + 10 }
                if await verify() { return }
                if let startupDeadline, now() >= startupDeadline {
                    throw MacFanError.helperCommandFailed("Could not confirm the installed helper. Click Reconnect to check again.")
                }
            }
            try await pause()
        }
    }
}
