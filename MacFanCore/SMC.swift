import Foundation
import IOKit
import Darwin

/// AppleSMC's fixed 80-byte ABI. All calls on a connection are serialized.
/// Protocol reference: https://github.com/exelban/stats/blob/master/SMC/smc.swift
public final class SMCConnection: @unchecked Sendable {
    public struct Value: Codable, Sendable {
        public let type: String
        public let bytes: [UInt8]

        public func number(key: String) throws -> Double {
            let number: Double
            switch (type, bytes.count) {
            case ("flt ", 4): number = Double(bytes.withUnsafeBytes { $0.loadUnaligned(as: Float.self) })
            case ("sp78", 2): number = Double(Int16(bitPattern: UInt16(bytes[0]) << 8 | UInt16(bytes[1]))) / 256
            case ("fpe2", 2): number = Double(UInt16(bytes[0]) << 8 | UInt16(bytes[1])) / 4
            case ("ui8 ", 1): number = Double(bytes[0])
            case ("ui16", 2): number = Double(UInt16(bytes[0]) << 8 | UInt16(bytes[1]))
            case ("ui32", 4): number = Double(bytes.reduce(UInt32(0)) { ($0 << 8) | UInt32($1) })
            default: throw MacFanError.invalidSensorData("Unsupported SMC type \(type) (\(bytes.count) bytes) for \(key).")
            }
            guard number.isFinite else { throw MacFanError.invalidSensorData("Non-finite value for \(key).") }
            return number
        }
    }

    private var connection: io_connect_t = 0
    private let lock = NSLock()
    public init() {}
    deinit { close() }

    public func open() throws {
        lock.lock(); defer { lock.unlock() }
        guard connection == 0 else { return }
        let service = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("AppleSMC"))
        guard service != 0 else { throw MacFanError.smcUnavailable }
        defer { IOObjectRelease(service) }
        let result = IOServiceOpen(service, mach_task_self_, 0, &connection)
        guard result == KERN_SUCCESS else { connection = 0; throw MacFanError.smcUnavailable }
    }

    public func close() {
        lock.lock(); defer { lock.unlock() }
        if connection != 0 { IOServiceClose(connection); connection = 0 }
    }

    public func read(_ key: String) throws -> Value {
        lock.lock(); defer { lock.unlock() }
        let info = try infoRequest(key)
        let size = Int(Self.uint32(info, at: 28))
        var request = try packet(key)
        Self.put(UInt32(size), into: &request, at: 28)
        request[42] = 5
        let output = try call(request, key: key)
        let code = Self.uint32(info, at: 32)
        let type = String(bytes: (0..<4).reversed().map { UInt8(truncatingIfNeeded: code >> ($0 * 8)) }, encoding: .ascii) ?? "????"
        return Value(type: type, bytes: Array(output[48..<(48 + size)]))
    }

    public func number(_ key: String) throws -> Double { try read(key).number(key: key) }

    /// Only genuine missing-key results are optional; transport failures remain errors.
    public func contains(_ key: String) throws -> Bool {
        do { _ = try read(key); return true }
        catch MacFanError.smcReadFailed(_, let code) where code == 0x84 { return false }
    }

    /// The helper is the only caller of this operation; no arbitrary-key write RPC exists.
    public func write(_ key: String, bytes: [UInt8]) throws {
        lock.lock(); defer { lock.unlock() }
        let info = try infoRequest(key)
        guard bytes.count == Int(Self.uint32(info, at: 28)) else {
            throw MacFanError.invalidSensorData("Write size does not match \(key).")
        }
        var request = try packet(key)
        Self.put(UInt32(bytes.count), into: &request, at: 28)
        request[42] = 6
        request.replaceSubrange(48..<(48 + bytes.count), with: bytes)
        _ = try call(request, key: key, writing: true)
    }

    public func writeNumber(_ key: String, value: Double) throws {
        guard value.isFinite, value >= 0 else { throw MacFanError.invalidSensorData("Invalid write value for \(key).") }
        let current = try read(key)
        let bytes: [UInt8]
        switch (current.type, current.bytes.count) {
        case ("flt ", 4) where value <= Double(Float.greatestFiniteMagnitude):
            var float = Float(value)
            bytes = withUnsafeBytes(of: &float) { Array($0) }
        case ("fpe2", 2) where value <= 16383:
            let fixed = UInt16((value * 4).rounded())
            bytes = [UInt8(fixed >> 8), UInt8(truncatingIfNeeded: fixed)]
        case ("ui8 ", 1) where value <= 255 && value.rounded() == value:
            bytes = [UInt8(value)]
        default: throw MacFanError.invalidSensorData("Unsupported write type or range for \(key).")
        }
        try write(key, bytes: bytes)
    }

    private func infoRequest(_ key: String) throws -> [UInt8] {
        var request = try packet(key)
        request[42] = 9
        let reply = try call(request, key: key)
        guard (1...32).contains(Int(Self.uint32(reply, at: 28))) else {
            throw MacFanError.invalidSensorData("Invalid payload size for \(key).")
        }
        return reply
    }

    private func packet(_ key: String) throws -> [UInt8] {
        guard key.utf8.count == 4 else { throw MacFanError.invalidSensorData("SMC keys must be four bytes.") }
        var request = [UInt8](repeating: 0, count: 80)
        Self.put(key.utf8.reduce(UInt32(0)) { ($0 << 8) | UInt32($1) }, into: &request, at: 0)
        return request
    }

    private func call(_ request: [UInt8], key: String, writing: Bool = false) throws -> [UInt8] {
        guard connection != 0 else { throw MacFanError.smcUnavailable }
        var reply = [UInt8](repeating: 0, count: 80)
        var size = 80
        let result = request.withUnsafeBytes { input in
            reply.withUnsafeMutableBytes { output in
                IOConnectCallStructMethod(connection, 2, input.baseAddress, request.count, output.baseAddress, &size)
            }
        }
        guard result == KERN_SUCCESS, size == 80, reply[40] == 0 else {
            let code = result != KERN_SUCCESS ? result : (size != 80 ? Int32(-1) : Int32(reply[40]))
            if writing { throw MacFanError.smcWriteFailed(key: key, code: code) }
            throw MacFanError.smcReadFailed(key: key, code: code)
        }
        return reply
    }

    private static func put(_ value: UInt32, into bytes: inout [UInt8], at offset: Int) {
        for i in 0..<4 { bytes[offset + i] = UInt8(truncatingIfNeeded: value >> (8 * i)) }
    }
    private static func uint32(_ bytes: [UInt8], at offset: Int) -> UInt32 {
        (0..<4).reduce(UInt32(0)) { $0 | UInt32(bytes[offset + $1]) << (8 * $1) }
    }
}

/// Explicitly scoped to the first supported Mac. Unknown hardware cannot acquire control.
public final class MacHardware: @unchecked Sendable {
    public static let supportedModel = "MacBookPro18,4"
    public static let performanceKeys = ["Tp01", "Tp05", "Tp0D", "Tp0H", "Tp0L", "Tp0P", "Tp0X", "Tp0b"]
    public static let efficiencyKeys = ["Tp09", "Tp0T"]
    public static let gpuKeys = ["Tg05", "Tg0D", "Tg0L", "Tg0T"]
    public let smc = SMCConnection()
    public let model: String

    public init() {
        var bytes = [CChar](repeating: 0, count: 128)
        var size = bytes.count
        model = sysctlbyname("hw.model", &bytes, &size, nil, 0) == 0 ? String(cString: bytes) : "unknown"
    }
    public func open() throws { try smc.open() }
    public func close() { smc.close() }
    public func requireSupportedModel() throws {
        guard model == Self.supportedModel else {
            throw MacFanError.invalidSensorData("Fan control supports \(Self.supportedModel); this Mac is \(model).")
        }
        guard try smc.number("FNum") == 2 else { throw MacFanError.invalidSensorData("Expected two fans.") }
    }
    /// The SMC updates the four channels together, but reads them individually.
    /// Retry a split update once without sleeping or using an older snapshot.
    static func readGPU(_ read: (String) throws -> Double) throws -> Double {
        let first = try gpuKeys.map(read)
        let missing = first.filter(TemperatureReading.isGPUPlaceholder)
        guard let placeholder = missing.first else { return first.max()! }
        guard missing.count < gpuKeys.count else { return placeholder }
        let second = try gpuKeys.map(read)
        guard !second.contains(where: TemperatureReading.isGPUPlaceholder) else { return placeholder }
        // A split read must never hide a hot value seen in the first pass.
        return max(first.max()!, second.max()!)
    }

    public func temperatures() throws -> TemperatureReading {
        try requireSupportedModel()
        func temperature(_ key: String) throws -> Double {
            let value = try smc.number(key)
            guard value > 0, value < 125 else { throw MacFanError.invalidSensorData("Invalid temperature \(value) for \(key).") }
            return value
        }
        let performance = try Self.performanceKeys.map(temperature)
        let efficiency = try Self.efficiencyKeys.map(temperature)
        let gpu = try Self.readGPU(temperature)
        // This board key is absent on the initial M1 Max. Never substitute a core
        // reading and label it as the case surface or manufacture a zero reading.
        let board = try smc.contains("Tm0P") ? temperature("Tm0P") : nil
        return TemperatureReading(cpuTemp: (performance + efficiency).max()!, gpuTemp: gpu,
                                  coreTemps: performance, proximityTemp: board, efficiencyTemps: efficiency)
    }
    public func fans() throws -> FanReading {
        try FanReading(leftActualRPM: rpm("F0Ac"), rightActualRPM: rpm("F1Ac"),
                       leftTargetRPM: rpm("F0Tg"), rightTargetRPM: rpm("F1Tg"))
    }
    public func snapshot() throws -> SensorSnapshot {
        try SensorSnapshot(temperatures: temperatures(), fans: fans())
    }
    public func limits() throws -> (min: [Int], max: [Int]) {
        let minimum = try [rpm("F0Mn"), rpm("F1Mn")]
        let maximum = try [rpm("F0Mx"), rpm("F1Mx")]
        guard zip(minimum, maximum).allSatisfy({ $0 > 0 && $1 > $0 && $1 <= 20000 }) else {
            throw MacFanError.invalidSensorData("Invalid hardware fan limits.")
        }
        return (minimum, maximum)
    }
    public func modeKeys() throws -> [String] {
        try (0..<2).map { index in
            let lower = "F\(index)md"
            let key = try smc.contains(lower) ? lower : "F\(index)Md"
            let value = try smc.read(key)
            guard value.type == "ui8 ", value.bytes.count == 1, value.bytes[0] <= 1 else {
                throw MacFanError.invalidSensorData("Unsupported fan mode \(key).")
            }
            return key
        }
    }
    private func rpm(_ key: String) throws -> Int {
        let value = try smc.number(key)
        guard (0...20000).contains(value) else { throw MacFanError.invalidSensorData("Invalid RPM for \(key).") }
        return Int(value.rounded())
    }
}
