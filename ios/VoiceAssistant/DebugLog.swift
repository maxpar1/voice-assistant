import Foundation

enum AppDiag {
    #if DEBUG
    static var enabled: Bool = ProcessInfo.processInfo.environment["KOKORO_DEBUG_LOG"] != "0"
    static var logDeltaChunks: Bool = ProcessInfo.processInfo.environment["KOKORO_DEBUG_DELTAS"] == "1"
    static var textMaxChars: Int = {
        let raw = ProcessInfo.processInfo.environment["KOKORO_DEBUG_TEXT_MAX"] ?? "4000"
        return max(200, Int(raw) ?? 4000)
    }()
    #else
    static var enabled: Bool = false
    static var logDeltaChunks: Bool = false
    static var textMaxChars: Int = 0
    #endif

    static func info(_ scope: String, _ message: @autoclosure () -> String) {
        emit(level: "INFO", scope: scope, message: message)
    }

    static func warn(_ scope: String, _ message: @autoclosure () -> String) {
        emit(level: "WARN", scope: scope, message: message)
    }

    static func error(_ scope: String, _ message: @autoclosure () -> String) {
        emit(level: "ERROR", scope: scope, message: message)
    }

    static func text(_ scope: String, _ label: String, _ value: String) {
        guard enabled else { return }
        let compact = value
            .replacingOccurrences(of: "\\", with: "\\\\")
            .replacingOccurrences(of: "\n", with: "\\n")
            .replacingOccurrences(of: "\r", with: "\\r")
            .replacingOccurrences(of: "\t", with: "\\t")
        let clipped = compact.count > textMaxChars
            ? String(compact.prefix(textMaxChars)) + "...<truncated>"
            : compact
        emit(level: "TEXT", scope: scope, message: {
            "\(label) chars=\(value.count) payload=\"\(clipped)\""
        })
    }

    /// Epoch for relative timestamps (set once at app launch).
    private static let epoch = CFAbsoluteTimeGetCurrent()

    /// Current time in seconds since app launch, for latency measurement.
    static var now: Double { CFAbsoluteTimeGetCurrent() - epoch }

    private static func emit(level: String, scope: String, message: () -> String) {
        guard enabled else { return }
        let t = String(format: "%.3f", now)
        let text = "[\(t)][KOKORO][\(level)][\(scope)] \(message())"
        print(text)
    }
}
