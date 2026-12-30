import Foundation
import MacFanCore

@MainActor
public protocol HelperClientProtocol {
    func beginControl(adaptive: Bool) async throws
    func setFanSpeeds(left: Float, right: Float) async throws -> HelperResponse
    func getStatus() async throws -> HelperStatus
    func getFanStatus() async throws -> FanReading
    func restoreSystemControl() async throws -> Bool
}

extension HelperStatus {
    func validateHardware() throws {
        guard protocolVersion == HelperConfiguration.protocolVersion,
              model == MacHardware.supportedModel, minimumRPM == [1200, 1200],
              maximumRPM == [5779, 6241] else {
            throw MacFanError.invalidSensorData("The helper or the fan limits do not match the supported M1 Max.")
        }
    }

    func validateAutomatic(for policy: PersonalPolicy) throws {
        try validateHardware()
        guard model == policy.model, maximumRPM == policy.maxRPM, !manualControlActive else {
            throw MacFanError.invalidSensorData("Check the fan limits and automatic mode on this Mac.")
        }
    }
}

/// Resolves timeout, connection error and late-reply races exactly once.
private final class HelperReply<Value>: @unchecked Sendable {
    private let lock = NSLock()
    private var continuation: CheckedContinuation<Value, Error>?
    init(_ continuation: CheckedContinuation<Value, Error>) { self.continuation = continuation }
    func resolve(_ result: Result<Value, Error>) {
        lock.lock()
        let pending = continuation
        continuation = nil
        lock.unlock()
        pending?.resume(with: result)
    }
}

@MainActor
public final class HelperClient: HelperClientProtocol {
    private var connection: NSXPCConnection?
    private var session: String?
    private var sequence: UInt64 = 0
    public init() {}
    deinit { connection?.invalidate() }

    public func reconnect() {
        connection?.invalidate()
        connection = nil
        session = nil
    }

    private func connect() throws -> NSXPCConnection {
        if let connection { return connection }
        guard let hash = Bundle.main.object(forInfoDictionaryKey: "MacFanHelperCDHash") as? String,
              hash.range(of: "^[0-9a-f]{40}$", options: .regularExpression) != nil else {
            throw MacFanError.helperCommandFailed("Open the packaged MacFan.app to use the helper.")
        }
        let connection = NSXPCConnection(machServiceName: HelperConfiguration.serviceName, options: .privileged)
        connection.setCodeSigningRequirement("identifier \"com.macfan.helper\" and cdhash H\"\(hash)\"")
        connection.remoteObjectInterface = NSXPCInterface(with: FanControlProtocol.self)
        connection.invalidationHandler = { [weak self, weak connection] in
            Task { @MainActor in
                guard let self, self.connection === connection else { return }
                self.connection = nil
                self.session = nil
            }
        }
        connection.interruptionHandler = { [weak self, weak connection] in
            Task { @MainActor in
                guard let self, self.connection === connection else { return }
                self.reconnect()
            }
        }
        connection.resume()
        self.connection = connection
        return connection
    }

    private func request<Value>(timeout: Double = 3, _ operation: @escaping (FanControlProtocol, HelperReply<Value>) -> Void) async throws -> Value {
        let active = try connect()
        do {
            return try await withCheckedThrowingContinuation { continuation in
                let reply = HelperReply(continuation)
                DispatchQueue.global().asyncAfter(deadline: .now() + timeout) {
                    reply.resolve(.failure(MacFanError.helperCommandFailed("The helper did not reply. Reconnect or reinstall it.")))
                }
                guard let proxy = active.remoteObjectProxyWithErrorHandler({ error in
                    reply.resolve(.failure(MacFanError.helperCommandFailed(error.localizedDescription)))
                }) as? FanControlProtocol else {
                    reply.resolve(.failure(MacFanError.helperConnectionFailed)); return
                }
                operation(proxy, reply)
            }
        } catch {
            // Any ambiguous result closes the owning connection, forcing helper-side restoration.
            if connection === active { reconnect() }
            throw error
        }
    }

    public func getStatus() async throws -> HelperStatus {
        let data: Data = try await request { proxy, reply in
            proxy.getStatus { data, error in
                if let data { reply.resolve(.success(data as Data)) }
                else { reply.resolve(.failure(MacFanError.helperCommandFailed(error as String? ?? "Missing helper status."))) }
            }
        }
        let status = try JSONDecoder().decode(HelperStatus.self, from: data)
        guard status.protocolVersion == HelperConfiguration.protocolVersion else {
            reconnect()
            throw MacFanError.helperCommandFailed("The helper version differs from the app. Reinstall the helper.")
        }
        return status
    }

    public func getFanStatus() async throws -> FanReading { try await getStatus().snapshot.fans }

    public func beginControl(adaptive: Bool) async throws {
        try Task.checkCancellation()
        guard session == nil else { throw MacFanError.helperCommandFailed("A control session is already active.") }
        let token = UUID().uuidString
        session = token
        sequence = 0
        let deadline = HelperConfiguration.now + MacFanConstants.commandLeaseDuration
        let accepted: Bool = try await request(timeout: 10) { proxy, reply in
            proxy.beginControl(session: token, validUntil: deadline, adaptive: adaptive) { success, error in
                if success { reply.resolve(.success(true)) }
                else { reply.resolve(.failure(AdaptiveThermalHold.commandError(error as String? ?? "Could not acquire fan control."))) }
            }
        }
        guard accepted, session == token, !Task.isCancelled else {
            _ = try await restoreSystemControl()
            throw CancellationError()
        }
    }

    public func setFanSpeeds(left: Float, right: Float) async throws -> HelperResponse {
        try Task.checkCancellation()
        guard let session else { throw MacFanError.helperCommandFailed("Start a new control session before commanding fans.") }
        sequence += 1
        let currentSequence = sequence
        let deadline = HelperConfiguration.now + MacFanConstants.commandLeaseDuration
        let data: Data = try await request { proxy, reply in
            proxy.setFanSpeeds(session: session, sequence: currentSequence, validUntil: deadline, left: left, right: right) { data, error in
                if let data { reply.resolve(.success(data as Data)) }
                else { reply.resolve(.failure(AdaptiveThermalHold.commandError(error as String? ?? "Fan command failed."))) }
            }
        }
        return try JSONDecoder().decode(HelperResponse.self, from: data)
    }

    public func restoreSystemControl() async throws -> Bool {
        session = nil
        return try await request { proxy, reply in
            proxy.restoreSystemControl { success, error in
                if success { reply.resolve(.success(true)) }
                else { reply.resolve(.failure(MacFanError.helperCommandFailed(error as String? ?? "System fan restoration failed."))) }
            }
        }
    }
}
