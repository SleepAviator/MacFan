import Foundation
import MacFanCore

/// Disk I/O must never delay a control lease or an automatic handback.
final class DecisionLog: @unchecked Sendable {
    static let folder = URL.applicationSupportDirectory.appending(path: "MacFan/Decisions", directoryHint: .isDirectory)
    private let queue = DispatchQueue(label: "com.macfan.decisions", qos: .utility)
    private let directory: URL
    private let byteLimit: UInt64
    private let onError: @MainActor @Sendable (String) -> Void
    private var failed = false

    init(directory: URL = DecisionLog.folder, byteLimit: UInt64 = 8 * 1024 * 1024,
         onError: @escaping @MainActor @Sendable (String) -> Void) {
        self.directory = directory
        self.byteLimit = byteLimit
        self.onError = onError
    }

    func append(_ entry: InferenceLogEntry) {
        queue.async { [self] in
            guard !failed else { return }
            do {
                let encoder = JSONEncoder()
                encoder.dateEncodingStrategy = .iso8601
                var data = try encoder.encode(entry)
                data.append(0x0a)
                let files = FileManager.default
                let current = directory.appendingPathComponent("current.jsonl")
                if !files.fileExists(atPath: current.path) {
                    try files.createDirectory(at: directory, withIntermediateDirectories: true,
                                              attributes: [.posixPermissions: 0o700])
                    try data.write(to: current, options: .withoutOverwriting)
                    return
                }
                let handle = try FileHandle(forWritingTo: current)
                let length = try handle.seekToEnd()
                if length + UInt64(data.count) <= byteLimit {
                    try handle.write(contentsOf: data)
                    try handle.close()
                    return
                }
                try handle.close()
                let previous = directory.appendingPathComponent("previous.jsonl")
                if files.fileExists(atPath: previous.path) {
                    _ = try files.replaceItemAt(previous, withItemAt: current)
                } else {
                    try files.moveItem(at: current, to: previous)
                }
                try data.write(to: current, options: .withoutOverwriting)
            } catch {
                failed = true
                let message = error.localizedDescription
                Task { @MainActor in onError(message) }
            }
        }
    }

    func flush() async {
        await withCheckedContinuation { continuation in
            queue.async { continuation.resume() }
        }
    }
}
