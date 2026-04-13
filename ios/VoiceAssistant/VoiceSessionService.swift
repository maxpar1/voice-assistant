import AVFoundation
import Combine
import Foundation
import Speech

@MainActor
final class VoiceSessionService: NSObject, ObservableObject {
    private enum ServerConfig {
        static let defaultWSURL = "ws://10.168.168.6:8765/ws/assistant"
        static let wsURLInfoKey = "AssistantWSURL"
        static let wsTokenOverrideKey = "assistant_ws_token"
        static let wsRefreshTokenKey = "assistant_ws_refresh_token"
        static let wsTokenExpiryEpochKey = "assistant_ws_token_expiry_epoch"
        static let authEmailKey = "assistant_auth_email"
        static let authUserEmailKey = "assistant_auth_user_email"
    }

    private struct AuthUserPayload: Decodable {
        let id: Int
        let email: String
    }

    private struct AuthTokenResponse: Decodable {
        let accessToken: String
        let refreshToken: String
        let tokenType: String
        let expiresIn: Int
        let user: AuthUserPayload

        enum CodingKeys: String, CodingKey {
            case accessToken = "access_token"
            case refreshToken = "refresh_token"
            case tokenType = "token_type"
            case expiresIn = "expires_in"
            case user
        }
    }

    private struct AuthErrorResponse: Decodable {
        let detail: String?
    }

    private struct AuthCredentialsPayload: Encodable {
        let email: String
        let password: String
    }

    private struct RefreshTokenPayload: Encodable {
        let refreshToken: String

        enum CodingKeys: String, CodingKey {
            case refreshToken = "refresh_token"
        }
    }

    private struct HistoryItemPayload: Decodable {
        let role: String
        let content: String
    }

    private struct HistoryResponsePayload: Decodable {
        let items: [HistoryItemPayload]
    }

    enum OnDeviceTTSEngine: String, Identifiable {
        case kokoro

        var id: String { rawValue }

        var title: String {
            "Kokoro-82M"
        }
    }

    struct ChatEntry: Identifiable {
        enum Role: Equatable {
            case user
            case assistant
            case system
        }

        let id = UUID()
        let role: Role
        let text: String
    }

    static let fixedServerURL = ServerConfig.defaultWSURL
    @Published var isConnected: Bool = false
    @Published var isConnecting: Bool = false
    @Published var isRecording: Bool = false
    @Published var status: String = "Disconnected"
    @Published var asrPartialText: String = ""
    @Published var assistantDraftText: String = ""
    @Published var useOnDeviceASR: Bool = true {
        didSet {
            if !useOnDeviceASR {
                useOnDeviceASR = true
            }
        }
    }
    @Published var useOnDeviceTTS: Bool = true {
        didSet {
            if !useOnDeviceTTS {
                useOnDeviceTTS = true
            }
        }
    }
    @Published var onDeviceTTSEngine: OnDeviceTTSEngine = .kokoro {
        didSet {
            if onDeviceTTSEngine != .kokoro {
                onDeviceTTSEngine = .kokoro
            }
        }
    }
    @Published var ttsVolume: Float = 1.0
    @Published private(set) var activeTTSVoiceLabel: String = "Kokoro-82M"
    @Published private(set) var kokoroStatus: String = "Not prepared"
    @Published var messages: [ChatEntry] = []
    @Published var lastError: String?
    @Published private(set) var lastSpokenCharacterCount: Int = 0
    @Published var authEmail: String = UserDefaults.standard.string(forKey: ServerConfig.authEmailKey) ?? ""
    @Published var authPassword: String = ""
    @Published private(set) var loggedInEmail: String = UserDefaults.standard.string(forKey: ServerConfig.authUserEmailKey) ?? ""
    @Published private(set) var isLoggedIn: Bool = false
    @Published private(set) var isAuthenticating: Bool = false

    private var session: URLSession?
    private var webSocketTask: URLSessionWebSocketTask?
    private var receiveTask: Task<Void, Never>?

    private let audioEngine = AVAudioEngine()

    private var speechRecognizer: SFSpeechRecognizer?
    private var speechRequest: SFSpeechAudioBufferRecognitionRequest?
    private var speechTask: SFSpeechRecognitionTask?
    private var localTranscribedText: String = ""
    private var localTurnID: Int = 0

    private let kokoroTTS = KokoroTTSService()

    private var lastAssistantDoneSignature: String = ""
    private var lastAssistantDoneAt: Date = .distantPast
    private let maxRetainedChatMessages = 120

    /// Accumulates assistant.delta tokens until a [BREAK] marker is found.
    private var sentenceBuffer: String = ""
    /// Live continuation for pushing sentences into KokoroTTSService as they arrive.
    private var streamingContinuation: AsyncStream<String>.Continuation?
    /// Whether we've already started streaming TTS for the current turn.
    private var isStreamingTTS: Bool = false

    override init() {
        super.init()
        refreshKokoroStatus()
        enforceKokoroOnlyMode()
        refreshAuthState()
    }

    private var configuredServerURLString: String {
        let value = (Bundle.main.object(forInfoDictionaryKey: ServerConfig.wsURLInfoKey) as? String)?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        if let value, !value.isEmpty {
            return value
        }
        return Self.fixedServerURL
    }

    private var configuredServerBaseHTTPURL: URL? {
        guard let wsURL = URL(string: configuredServerURLString),
              var components = URLComponents(url: wsURL, resolvingAgainstBaseURL: false) else {
            return nil
        }
        switch components.scheme?.lowercased() {
        case "ws":
            components.scheme = "http"
        case "wss":
            components.scheme = "https"
        default:
            return nil
        }
        components.path = ""
        components.query = nil
        components.fragment = nil
        return components.url
    }

    private var configuredOverrideAuthToken: String? {
        let overrideToken = UserDefaults.standard.string(forKey: ServerConfig.wsTokenOverrideKey)?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        if let overrideToken, !overrideToken.isEmpty {
            return overrideToken
        }
        return nil
    }

    private var configuredAuthToken: String? {
        return configuredOverrideAuthToken
    }

    private var configuredRefreshToken: String? {
        let refreshToken = UserDefaults.standard.string(forKey: ServerConfig.wsRefreshTokenKey)?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        if let refreshToken, !refreshToken.isEmpty {
            return refreshToken
        }
        return nil
    }

    private var configuredTokenExpiryEpoch: TimeInterval? {
        let epoch = UserDefaults.standard.double(forKey: ServerConfig.wsTokenExpiryEpochKey)
        if epoch > 0 {
            return epoch
        }
        return nil
    }

    private var shouldRefreshAccessToken: Bool {
        guard configuredOverrideAuthToken != nil else { return false }
        guard let expiry = configuredTokenExpiryEpoch else { return false }
        return Date().addingTimeInterval(30).timeIntervalSince1970 >= expiry
    }

    private func refreshAuthState() {
        let hasStoredAccessToken = configuredOverrideAuthToken != nil
        isLoggedIn = hasStoredAccessToken
        if hasStoredAccessToken {
            loggedInEmail = UserDefaults.standard.string(forKey: ServerConfig.authUserEmailKey) ?? ""
        } else {
            loggedInEmail = ""
        }
    }

    private func storeAuthSession(_ response: AuthTokenResponse) {
        let userDefaults = UserDefaults.standard
        let safeExpiry = max(60, response.expiresIn - 15)
        userDefaults.set(response.accessToken, forKey: ServerConfig.wsTokenOverrideKey)
        userDefaults.set(response.refreshToken, forKey: ServerConfig.wsRefreshTokenKey)
        userDefaults.set(Date().addingTimeInterval(TimeInterval(safeExpiry)).timeIntervalSince1970, forKey: ServerConfig.wsTokenExpiryEpochKey)
        userDefaults.set(authEmail.trimmingCharacters(in: .whitespacesAndNewlines), forKey: ServerConfig.authEmailKey)
        userDefaults.set(response.user.email, forKey: ServerConfig.authUserEmailKey)
        refreshAuthState()
    }

    private func clearAuthSession() {
        let userDefaults = UserDefaults.standard
        userDefaults.removeObject(forKey: ServerConfig.wsTokenOverrideKey)
        userDefaults.removeObject(forKey: ServerConfig.wsRefreshTokenKey)
        userDefaults.removeObject(forKey: ServerConfig.wsTokenExpiryEpochKey)
        userDefaults.removeObject(forKey: ServerConfig.authUserEmailKey)
        refreshAuthState()
    }

    private func authURL(path: String, queryItems: [URLQueryItem]? = nil) -> URL? {
        guard let base = configuredServerBaseHTTPURL else { return nil }
        let pathURL = base.appendingPathComponent(path)
        guard let queryItems, !queryItems.isEmpty else {
            return pathURL
        }
        guard var components = URLComponents(url: pathURL, resolvingAgainstBaseURL: false) else {
            return pathURL
        }
        components.queryItems = queryItems
        return components.url
    }

    private func decodeAuthErrorMessage(data: Data, fallback: String) -> String {
        if let decoded = try? JSONDecoder().decode(AuthErrorResponse.self, from: data),
           let detail = decoded.detail,
           !detail.isEmpty {
            return detail
        }
        if let text = String(data: data, encoding: .utf8),
           !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return text
        }
        return fallback
    }

    private func runCredentialAuth(path: String) async {
        let email = authEmail.trimmingCharacters(in: .whitespacesAndNewlines)
        let password = authPassword
        guard !email.isEmpty, !password.isEmpty else {
            lastError = "Email and password are required"
            return
        }
        guard let url = authURL(path: path) else {
            lastError = "Invalid auth URL derived from AssistantWSURL"
            return
        }

        isAuthenticating = true
        defer { isAuthenticating = false }

        do {
            var request = URLRequest(url: url)
            request.httpMethod = "POST"
            request.setValue("application/json", forHTTPHeaderField: "Content-Type")
            request.httpBody = try JSONEncoder().encode(AuthCredentialsPayload(email: email, password: password))
            let (data, response) = try await URLSession.shared.data(for: request)
            guard let http = response as? HTTPURLResponse else {
                lastError = "Auth server returned invalid response"
                return
            }
            guard (200..<300).contains(http.statusCode) else {
                lastError = decodeAuthErrorMessage(
                    data: data,
                    fallback: "Authentication failed (HTTP \(http.statusCode))"
                )
                return
            }
            let decoded = try JSONDecoder().decode(AuthTokenResponse.self, from: data)
            storeAuthSession(decoded)
            authPassword = ""
            lastError = nil
        } catch {
            lastError = "Authentication failed: \(error.localizedDescription)"
        }
    }

    private func makeAuthorizedRequest(
        path: String,
        method: String = "GET",
        body: Data? = nil,
        queryItems: [URLQueryItem]? = nil
    ) async throws -> (Data, HTTPURLResponse) {
        guard let url = authURL(path: path, queryItems: queryItems) else {
            throw NSError(
                domain: "VoiceSessionService",
                code: -201,
                userInfo: [NSLocalizedDescriptionKey: "Invalid auth URL derived from AssistantWSURL"]
            )
        }
        guard let token = await resolveWebSocketTokenForConnect() else {
            throw NSError(
                domain: "VoiceSessionService",
                code: -202,
                userInfo: [NSLocalizedDescriptionKey: "Missing auth token. Login first."]
            )
        }

        var request = URLRequest(url: url)
        request.httpMethod = method
        request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        if let body {
            request.httpBody = body
            request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        }

        let (data, response) = try await URLSession.shared.data(for: request)
        guard let http = response as? HTTPURLResponse else {
            throw NSError(
                domain: "VoiceSessionService",
                code: -203,
                userInfo: [NSLocalizedDescriptionKey: "Auth server returned invalid response"]
            )
        }

        if http.statusCode != 401 {
            return (data, http)
        }

        guard let refreshed = await refreshAccessToken(), !refreshed.isEmpty else {
            return (data, http)
        }

        var retry = URLRequest(url: url)
        retry.httpMethod = method
        retry.setValue("Bearer \(refreshed)", forHTTPHeaderField: "Authorization")
        if let body {
            retry.httpBody = body
            retry.setValue("application/json", forHTTPHeaderField: "Content-Type")
        }
        let (retryData, retryResponse) = try await URLSession.shared.data(for: retry)
        guard let retryHTTP = retryResponse as? HTTPURLResponse else {
            throw NSError(
                domain: "VoiceSessionService",
                code: -204,
                userInfo: [NSLocalizedDescriptionKey: "Auth server returned invalid response"]
            )
        }
        return (retryData, retryHTTP)
    }

    private func syncServerHistoryAfterConnect() {
        Task { [weak self] in
            await self?.loadServerHistory()
        }
    }

    private func loadServerHistory() async {
        let connectedSystemMessage = ChatEntry(role: .system, text: "Connected to assistant server.")

        do {
            let (data, response) = try await makeAuthorizedRequest(
                path: "history",
                queryItems: [URLQueryItem(name: "limit", value: "100")]
            )
            guard (200..<300).contains(response.statusCode) else {
                messages = [connectedSystemMessage]
                return
            }
            let decoded = try JSONDecoder().decode(HistoryResponsePayload.self, from: data)
            var rebuilt: [ChatEntry] = []
            rebuilt.reserveCapacity(decoded.items.count + 1)
            for item in decoded.items {
                switch item.role {
                case "user":
                    rebuilt.append(ChatEntry(role: .user, text: item.content))
                case "assistant":
                    rebuilt.append(ChatEntry(role: .assistant, text: item.content))
                default:
                    continue
                }
            }
            rebuilt.append(connectedSystemMessage)
            messages = rebuilt
            trimMessagesIfNeeded()
        } catch {
            messages = [connectedSystemMessage]
        }
    }

    private func refreshAccessToken() async -> String? {
        guard let refreshToken = configuredRefreshToken else { return nil }
        guard let url = authURL(path: "auth/refresh") else { return nil }
        do {
            var request = URLRequest(url: url)
            request.httpMethod = "POST"
            request.setValue("application/json", forHTTPHeaderField: "Content-Type")
            request.httpBody = try JSONEncoder().encode(RefreshTokenPayload(refreshToken: refreshToken))
            let (data, response) = try await URLSession.shared.data(for: request)
            guard let http = response as? HTTPURLResponse else { return nil }
            guard (200..<300).contains(http.statusCode) else {
                clearAuthSession()
                return nil
            }
            let decoded = try JSONDecoder().decode(AuthTokenResponse.self, from: data)
            storeAuthSession(decoded)
            return decoded.accessToken
        } catch {
            return nil
        }
    }

    private func resolveWebSocketTokenForConnect() async -> String? {
        if shouldRefreshAccessToken {
            if let refreshed = await refreshAccessToken(), !refreshed.isEmpty {
                return refreshed
            }
        }
        if let token = configuredAuthToken, !token.isEmpty {
            return token
        }
        return nil
    }

    func registerAccount() {
        Task { [weak self] in
            await self?.runCredentialAuth(path: "auth/register")
        }
    }

    func loginAccount() {
        Task { [weak self] in
            await self?.runCredentialAuth(path: "auth/login")
        }
    }

    func logoutAccount() {
        Task { [weak self] in
            await self?.performLogout()
        }
    }

    func clearHistory() {
        Task { [weak self] in
            await self?.performClearHistory()
        }
    }

    private func performLogout() async {
        disconnect()
        defer {
            clearAuthSession()
            authPassword = ""
        }
        guard let refreshToken = configuredRefreshToken,
              let url = authURL(path: "auth/logout") else {
            return
        }
        do {
            var request = URLRequest(url: url)
            request.httpMethod = "POST"
            request.setValue("application/json", forHTTPHeaderField: "Content-Type")
            request.httpBody = try JSONEncoder().encode(RefreshTokenPayload(refreshToken: refreshToken))
            _ = try await URLSession.shared.data(for: request)
        } catch {
            // Best effort logout; local token state is still cleared.
        }
    }

    private func performClearHistory() async {
        do {
            let (data, response) = try await makeAuthorizedRequest(path: "history", method: "DELETE")
            guard (200..<300).contains(response.statusCode) else {
                lastError = decodeAuthErrorMessage(
                    data: data,
                    fallback: "Failed to clear history (HTTP \(response.statusCode))"
                )
                return
            }
            assistantDraftText = ""
            asrPartialText = ""
            messages = isConnected ? [ChatEntry(role: .system, text: "Connected to assistant server.")] : []
            lastError = nil
        } catch {
            lastError = "Failed to clear history: \(error.localizedDescription)"
        }
    }

    func enforceKokoroOnlyMode() {
        useOnDeviceASR = true
        useOnDeviceTTS = true
        onDeviceTTSEngine = .kokoro
    }

    func connect() {
        Task { [weak self] in
            await self?.connectWithCurrentAuth()
        }
    }

    private func connectWithCurrentAuth() async {
        guard !isConnected, !isConnecting else { return }

        isConnecting = true
        isConnected = false
        status = "Connecting"
        lastError = nil

        guard let token = await resolveWebSocketTokenForConnect() else {
            isConnecting = false
            status = "Disconnected"
            lastError = "Login first."
            return
        }

        let urlString = configuredServerURLString
        guard let url = URL(string: urlString) else {
            isConnecting = false
            status = "Disconnected"
            lastError = "Invalid WebSocket URL"
            return
        }
        AppDiag.info("WS", "Connecting to \(urlString)")

        cleanupConnectionObjects()

        let config = URLSessionConfiguration.default
        config.waitsForConnectivity = true

        let session = URLSession(configuration: config)
        self.session = session

        var request = URLRequest(url: url)
        request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        let task = session.webSocketTask(with: request)
        self.webSocketTask = task

        task.resume()

        receiveTask = Task { [weak self] in
            await self?.receiveLoop()
        }
    }

    func disconnect() {
        AppDiag.info("WS", "Disconnect requested")
        cancelTalking()
        stopPlayback()
        cleanupConnectionObjects(closeSocket: true)
        isConnecting = false
        isConnected = false
        status = "Disconnected"
    }

    func startTalking() {
        guard isConnected else {
            lastError = "Connect to server first"
            return
        }
        guard !isRecording else { return }

        stopPlayback()

        requestMicPermissionIfNeeded { [weak self] micGranted in
            guard let self else { return }
            guard micGranted else {
                Task { @MainActor in
                    self.lastError = "Microphone permission denied"
                }
                return
            }

            self.requestSpeechPermissionIfNeeded { [weak self] speechGranted in
                guard let self else { return }
                Task { @MainActor in
                    if !speechGranted {
                        self.lastError = "Speech recognition permission denied"
                        return
                    }
                    do {
                        try self.configureAudioSession()
                        try self.startOnDeviceASRCapture()
                        self.isRecording = true
                        self.status = "Listening (on-device)"
                    } catch {
                        self.lastError = "Failed to start on-device ASR: \(error.localizedDescription)"
                    }
                }
            }
        }
    }

    func stopTalking() {
        guard isRecording else { return }
        stopOnDeviceASRCapture()
    }

    func interruptAssistant() {
        if useOnDeviceTTS, onDeviceTTSEngine == .kokoro {
            kokoroTTS.stop()
        }
        stopPlayback()
        sentenceBuffer = ""
        streamingContinuation?.finish()
        streamingContinuation = nil
        isStreamingTTS = false
        sendJSON(.assistantCancel())
    }

    func updateSessionPreferences() {
        enforceKokoroOnlyMode()
        stopServerAudioPlaybackOnly()
    }

    func prepareKokoroModel() {
        do {
            try kokoroTTS.prepareModelIfNeeded()
            kokoroStatus = kokoroTTS.status
            lastError = nil
            AppDiag.info("TTS", "Model prepared; status=\(kokoroStatus)")
        } catch {
            kokoroStatus = "Not ready"
            lastError = "Kokoro model prep failed: \(error.localizedDescription)"
            AppDiag.error("TTS", "Model prep failed: \(error.localizedDescription)")
        }
    }

    func refreshKokoroStatus() {
        kokoroStatus = kokoroTTS.status
    }

    private func requestMicPermissionIfNeeded(_ completion: @escaping (Bool) -> Void) {
        let audioSession = AVAudioSession.sharedInstance()
        switch audioSession.recordPermission {
        case .granted:
            completion(true)
        case .denied:
            completion(false)
        case .undetermined:
            audioSession.requestRecordPermission { granted in
                completion(granted)
            }
        @unknown default:
            completion(false)
        }
    }

    private func requestSpeechPermissionIfNeeded(_ completion: @escaping (Bool) -> Void) {
        switch SFSpeechRecognizer.authorizationStatus() {
        case .authorized:
            completion(true)
        case .denied, .restricted:
            completion(false)
        case .notDetermined:
            SFSpeechRecognizer.requestAuthorization { status in
                completion(status == .authorized)
            }
        @unknown default:
            completion(false)
        }
    }

    private func configureAudioSession() throws {
        let session = AVAudioSession.sharedInstance()
        // Capture-only path for on-device ASR: avoid voice-chat DSP coloration.
        try session.setCategory(.record, mode: .measurement, options: [.allowBluetoothHFP])
        try session.setPreferredIOBufferDuration(0.02)
        try session.setActive(true)
    }

    private func startOnDeviceASRCapture() throws {
        let locale = Locale(identifier: Locale.preferredLanguages.first ?? "en-US")
        guard let recognizer = SFSpeechRecognizer(locale: locale) ?? SFSpeechRecognizer() else {
            throw NSError(
                domain: "VoiceSessionService",
                code: -10,
                userInfo: [NSLocalizedDescriptionKey: "No speech recognizer is available for this locale."]
            )
        }
        guard recognizer.isAvailable else {
            throw NSError(
                domain: "VoiceSessionService",
                code: -11,
                userInfo: [NSLocalizedDescriptionKey: "Speech recognizer is currently unavailable."]
            )
        }
        guard recognizer.supportsOnDeviceRecognition else {
            throw NSError(
                domain: "VoiceSessionService",
                code: -12,
                userInfo: [NSLocalizedDescriptionKey: "On-device speech recognition is not supported for this locale."]
            )
        }

        localTranscribedText = ""
        asrPartialText = ""

        let request = SFSpeechAudioBufferRecognitionRequest()
        request.shouldReportPartialResults = true
        request.requiresOnDeviceRecognition = true
        if #available(iOS 16.0, *) {
            request.addsPunctuation = true
        }

        speechRecognizer = recognizer
        speechRequest = request
        speechTask?.cancel()
        speechTask = recognizer.recognitionTask(with: request) { [weak self] result, error in
            guard let self else { return }
            Task { @MainActor in
                if let result {
                    let text = result.bestTranscription.formattedString
                        .trimmingCharacters(in: .whitespacesAndNewlines)
                    self.localTranscribedText = text
                    self.asrPartialText = text
                }

                if let error, self.isRecording {
                    self.lastError = "Speech recognition error: \(error.localizedDescription)"
                }
            }
        }

        let input = audioEngine.inputNode
        let format = input.inputFormat(forBus: 0)
        input.removeTap(onBus: 0)
        input.installTap(onBus: 0, bufferSize: 1024, format: format) { [weak self] buffer, _ in
            guard let self else { return }
            self.speechRequest?.append(buffer)
        }

        audioEngine.prepare()
        try audioEngine.start()
    }

    private func stopOnDeviceASRCapture() {
        audioEngine.inputNode.removeTap(onBus: 0)
        audioEngine.stop()
        isRecording = false

        speechRequest?.endAudio()
        speechTask?.cancel()
        speechTask = nil
        speechRequest = nil
        speechRecognizer = nil

        // Move back to playback mode before assistant audio arrives so first turn
        // is not rendered under voice-chat capture processing.
        do {
            try configureSpeechPlaybackSession()
            // Pre-start the TTS audio engine so the first buffer plays instantly.
            kokoroTTS.prewarmAudioEngine()
        } catch {
            AppDiag.warn("Audio", "Playback session reconfigure failed: \(error.localizedDescription)")
        }

        let userText = localTranscribedText.trimmingCharacters(in: .whitespacesAndNewlines)
        localTranscribedText = ""
        asrPartialText = ""

        guard !userText.isEmpty else {
            status = isConnected ? "Ready" : "Disconnected"
            return
        }

        status = isConnected ? "Thinking" : "Disconnected"
        appendUserMessageIfNeeded(userText)
        localTurnID += 1
        AppDiag.info("Timing", "▶ user_turn_sent t=\(String(format: "%.3f", AppDiag.now))")
        sendJSON(.userTurn(text: userText, turnID: localTurnID))
    }

    private func sendJSON(_ msg: VoiceWSOutgoingMessage) {
        guard let task = webSocketTask else { return }
        do {
            let data = try JSONEncoder().encode(msg)
            guard let text = String(data: data, encoding: .utf8) else { return }
            task.send(.string(text)) { [weak self] error in
                if let error {
                    Task { @MainActor in
                        self?.socketFailed("WebSocket send error", error: error)
                    }
                }
            }
        } catch {
            lastError = "Encode error: \(error.localizedDescription)"
        }
    }

    private func receiveLoop() async {
        guard let task = webSocketTask else { return }

        while !Task.isCancelled {
            do {
                let incoming = try await task.receive()
                switch incoming {
                case .string(let text):
                    handleTextMessage(text)
                case .data:
                    AppDiag.warn("WS", "Ignoring unexpected binary frame in text-only protocol")
                @unknown default:
                    break
                }
            } catch {
                if !Task.isCancelled {
                    socketFailed("WebSocket receive error", error: error)
                }
                return
            }
        }
    }

    private func handleTextMessage(_ text: String) {
        guard let data = text.data(using: .utf8) else { return }
        guard let msg = try? JSONDecoder().decode(VoiceWSIncomingMessage.self, from: data) else {
            return
        }

        switch msg.type {
        case "session.ready":
            isConnecting = false
            isConnected = true
            status = "Ready"
            lastError = nil
            updateSessionPreferences()
            syncServerHistoryAfterConnect()
        case "session.updated":
            break
        case "user.turn.accepted":
            status = "Thinking"
        case "assistant.start":
            status = "Thinking"
            AppDiag.info("Timing", "▶ assistant.start t=\(String(format: "%.3f", AppDiag.now))")
        case "assistant.delta":
            let delta = msg.text ?? ""
            if assistantDraftText.isEmpty, !delta.isEmpty {
                AppDiag.info("Timing", "▶ first_delta t=\(String(format: "%.3f", AppDiag.now))")
            }
            assistantDraftText += delta
            if AppDiag.logDeltaChunks, !delta.isEmpty {
                AppDiag.text("WS", "assistant.delta", delta)
            }
            status = "Assistant speaking"

            // Buffer deltas and extract sentences at [BREAK] markers
            if useOnDeviceTTS, !delta.isEmpty {
                sentenceBuffer += delta
                extractAndQueueSentences()
            }
        case "assistant.done":
            let finalText = (msg.text?.trimmingCharacters(in: .whitespacesAndNewlines) ?? "")
            let fallbackText = assistantDraftText.trimmingCharacters(in: .whitespacesAndNewlines)
            let resolvedText = resolveAssistantText(finalText: finalText, streamedText: fallbackText)
            let doneSignature = "\(msg.turnID ?? -1)|\(resolvedText)"
            let now = Date()
            if doneSignature == lastAssistantDoneSignature,
               now.timeIntervalSince(lastAssistantDoneAt) < 8.0 {
                AppDiag.warn(
                    "WS",
                    "Ignoring duplicate assistant.done turn_id=\(msg.turnID ?? -1) chars=\(resolvedText.count)"
                )
                assistantDraftText = ""
                sentenceBuffer = ""
                streamingContinuation?.finish()
                streamingContinuation = nil
                isStreamingTTS = false
                break
            }
            lastAssistantDoneSignature = doneSignature
            lastAssistantDoneAt = now
            AppDiag.info(
                "WS",
                "assistant.done turn_id=\(msg.turnID ?? -1) final_chars=\(finalText.count) streamed_chars=\(fallbackText.count) resolved_chars=\(resolvedText.count)"
            )
            if !finalText.isEmpty {
                AppDiag.text("WS", "assistant.done.final", finalText)
            }
            if !fallbackText.isEmpty {
                AppDiag.text("WS", "assistant.done.streamed", fallbackText)
            }
            if !resolvedText.isEmpty {
                AppDiag.text("WS", "assistant.done.resolved", resolvedText)
            }
            if !resolvedText.isEmpty {
                messages.append(ChatEntry(role: .assistant, text: resolvedText))
                trimMessagesIfNeeded()
            }
            if useOnDeviceTTS, !resolvedText.isEmpty {
                // Flush any remaining text in the sentence buffer (last sentence may lack [BREAK])
                flushSentenceBuffer()

                if streamingContinuation != nil {
                    // Streaming path: signal no more sentences coming
                    AppDiag.info("TTS", "finishing streaming session")
                    streamingContinuation?.finish()
                    streamingContinuation = nil
                } else {
                    // Fallback: no [BREAK] markers found — speak the full text as before
                    let speechText = normalizeAssistantTextForSpeech(resolvedText)
                    AppDiag.text("TTS", "speak.normalized", speechText)
                    speakAssistantText(speechText)
                }
            } else {
                status = isConnected ? "Ready" : "Disconnected"
            }
            assistantDraftText = ""
            sentenceBuffer = ""
            isStreamingTTS = false
        case "assistant.interrupted":
            assistantDraftText = ""
            sentenceBuffer = ""
            streamingContinuation?.finish()
            streamingContinuation = nil
            isStreamingTTS = false
            AppDiag.warn("WS", "assistant.interrupted received; local_tts=\(useOnDeviceTTS)")
            status = "Interrupted"
        case "error":
            let serverMessage = msg.message ?? "Unknown server error"
            AppDiag.error("WS", "Server error event: \(serverMessage)")
            lastError = serverMessage
            if !isConnected {
                socketFailed("Server error", error: NSError(domain: "VoiceServer", code: -1, userInfo: [NSLocalizedDescriptionKey: serverMessage]))
            }
        default:
            break
        }
    }

    private func socketFailed(_ prefix: String, error: Error) {
        lastError = "\(prefix): \(error.localizedDescription)"
        AppDiag.error("WS", "\(prefix): \(error.localizedDescription)")
        cancelTalking()
        stopPlayback()
        cleanupConnectionObjects(closeSocket: true)
        isConnecting = false
        isConnected = false
        status = "Disconnected"
    }

    private func cleanupConnectionObjects(closeSocket: Bool = false) {
        receiveTask?.cancel()
        receiveTask = nil

        if closeSocket {
            webSocketTask?.cancel(with: .normalClosure, reason: nil)
        }
        webSocketTask = nil
        session = nil
    }

    private func cancelTalking() {
        guard isRecording else { return }
        audioEngine.inputNode.removeTap(onBus: 0)
        audioEngine.stop()
        isRecording = false
        asrPartialText = ""
        localTranscribedText = ""
        sentenceBuffer = ""
        streamingContinuation?.finish()
        streamingContinuation = nil
        isStreamingTTS = false
        speechRequest?.endAudio()
        speechTask?.cancel()
        speechTask = nil
        speechRequest = nil
        speechRecognizer = nil
        kokoroTTS.stop()
    }

    private func appendUserMessageIfNeeded(_ text: String) {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        if let last = messages.last, last.role == .user, last.text == trimmed {
            return
        }
        messages.append(ChatEntry(role: .user, text: trimmed))
        trimMessagesIfNeeded()
    }

    private func trimMessagesIfNeeded() {
        guard messages.count > maxRetainedChatMessages else { return }
        messages = Array(messages.suffix(maxRetainedChatMessages))
    }

    private func speakAssistantText(_ text: String) {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        lastSpokenCharacterCount = trimmed.count
        AppDiag.info("TTS", "Speak request chars=\(trimmed.count)")
        AppDiag.text("TTS", "speak.request", trimmed)
        speakAssistantTextWithKokoro(trimmed)
    }

    /// Scan sentenceBuffer for [BREAK] markers and push complete sentences
    /// directly into the streaming TTS pipeline.
    private func extractAndQueueSentences() {
        while let range = sentenceBuffer.range(of: "[BREAK]") {
            let sentence = String(sentenceBuffer[sentenceBuffer.startIndex..<range.lowerBound])
            sentenceBuffer = String(sentenceBuffer[range.upperBound...])

            let normalized = normalizeAssistantTextForSpeech(sentence)
            guard !normalized.isEmpty else { continue }

            // Start streaming session on first sentence
            if streamingContinuation == nil {
                guard ensureStreamingSession() else { return }
            }

            streamingContinuation?.yield(normalized)
            lastSpokenCharacterCount += normalized.count
            AppDiag.info("Stream", "sentence yielded chars=\(normalized.count)")
            AppDiag.text("Stream", "sentence.yielded", normalized)
        }
    }

    /// Flush any remaining text in sentenceBuffer as a final sentence.
    private func flushSentenceBuffer() {
        let remaining = sentenceBuffer.trimmingCharacters(in: .whitespacesAndNewlines)
        sentenceBuffer = ""
        guard !remaining.isEmpty else { return }

        // Strip any trailing [BREAK] fragments that didn't complete
        let cleaned = remaining
            .replacingOccurrences(of: "[BREAK]", with: "")
            .replacingOccurrences(of: "[BREAK", with: "")
            .replacingOccurrences(of: "BREAK]", with: "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleaned.isEmpty else { return }

        let normalized = normalizeAssistantTextForSpeech(cleaned)
        guard !normalized.isEmpty else { return }

        // Start streaming session if this is the first (and only) sentence
        if streamingContinuation == nil {
            guard ensureStreamingSession() else { return }
        }

        streamingContinuation?.yield(normalized)
        lastSpokenCharacterCount += normalized.count
        AppDiag.info("Stream", "flushed final sentence chars=\(normalized.count)")
    }

    /// Start a streaming TTS session and store the continuation.
    /// Returns true on success, false on failure.
    @discardableResult
    private func ensureStreamingSession() -> Bool {
        guard streamingContinuation == nil else { return true }

        AppDiag.info("Timing", "▶ first_break t=\(String(format: "%.3f", AppDiag.now))")
        do {
            try configureSpeechPlaybackSession()
            let continuation = try kokoroTTS.startStreamingSession(volume: ttsVolume)
            streamingContinuation = continuation
            kokoroStatus = kokoroTTS.status
            activeTTSVoiceLabel = "Kokoro-82M"
            status = "Assistant speaking"
            isStreamingTTS = true
            lastSpokenCharacterCount = 0
            AppDiag.info("Timing", "▶ session_ready t=\(String(format: "%.3f", AppDiag.now))")
            return true
        } catch {
            sentenceBuffer = ""
            streamingContinuation = nil
            isStreamingTTS = false
            kokoroStatus = "Not ready"
            lastError = "Kokoro streaming TTS failed: \(error.localizedDescription)."
            status = isConnected ? "Ready" : "Disconnected"
            AppDiag.error("TTS", "Streaming session start failed: \(error.localizedDescription)")
            return false
        }
    }

    private func resolveAssistantText(finalText: String, streamedText: String) -> String {
        if finalText.isEmpty { return streamedText }
        if streamedText.isEmpty { return finalText }

        if finalText == streamedText {
            return finalText
        }
        if finalText.hasPrefix(streamedText) {
            return finalText
        }
        if streamedText.hasPrefix(finalText) {
            return streamedText
        }

        // Prefer the longer payload when server `assistant.done` is truncated.
        return streamedText.count > finalText.count ? streamedText : finalText
    }

    private func normalizeAssistantTextForSpeech(_ text: String) -> String {
        var out = text
            .replacingOccurrences(of: "\r\n", with: "\n")
            .replacingOccurrences(of: "\r", with: "\n")
            .replacingOccurrences(of: "\u{00A0}", with: " ")

        // Strip [BREAK] sentence markers and common markdown control characters.
        out = out
            .replacingOccurrences(of: "[BREAK]", with: " ")
            .replacingOccurrences(of: "**", with: "")
            .replacingOccurrences(of: "__", with: "")
            .replacingOccurrences(of: "`", with: "")
            .replacingOccurrences(of: "~~", with: "")

        // Convert markdown headings/bullets/numbered items into plain speech text.
        out = regexReplace(#"(?m)^\s*#{1,6}\s*"#, in: out, with: "")
        out = regexReplace(#"(?m)^\s*[-*•]\s+"#, in: out, with: "")
        out = regexReplace(#"(?m)^\s*\d+[\.\)]\s+"#, in: out, with: "")

        // Turn hard line breaks into pauses.
        out = out.replacingOccurrences(of: "\n\n", with: ". ")
        out = out.replacingOccurrences(of: "\n", with: " ")

        // Normalize numeric ranges and leading decimals to avoid unstable G2P tokenization.
        out = regexReplace(#"(?<!\d)\.(\d+)"#, in: out, with: "0.$1")
        out = regexReplace(#"(\d+(?:\.\d+)?)\s*[-–—]\s*(\d+(?:\.\d+)?)"#, in: out, with: "$1 to $2")

        // Collapse whitespace and normalize punctuation spacing.
        out = regexReplace(#"\s+"#, in: out, with: " ")
        out = regexReplace(#"\s+([,.;:!?])"#, in: out, with: "$1")
        out = out.trimmingCharacters(in: .whitespacesAndNewlines)
        return out
    }

    private func regexReplace(
        _ pattern: String,
        in input: String,
        with template: String
    ) -> String {
        guard let regex = try? NSRegularExpression(pattern: pattern) else {
            return input
        }
        let range = NSRange(input.startIndex..<input.endIndex, in: input)
        return regex.stringByReplacingMatches(in: input, options: [], range: range, withTemplate: template)
    }

    private func speakAssistantTextWithKokoro(_ text: String) {
        do {
            try configureSpeechPlaybackSession()
            try kokoroTTS.speak(text: text, volume: ttsVolume)
            kokoroStatus = kokoroTTS.status
            activeTTSVoiceLabel = "Kokoro-82M"
            status = "Assistant speaking"
            AppDiag.info("TTS", "Speak started; chars=\(text.count) status=\(kokoroStatus)")
        } catch {
            kokoroStatus = "Not ready"
            lastError = "Kokoro TTS failed: \(error.localizedDescription)."
            status = isConnected ? "Ready" : "Disconnected"
            AppDiag.error("TTS", "Speak failed: \(error.localizedDescription)")
        }
    }

    private func configureSpeechPlaybackSession() throws {
        let session = AVAudioSession.sharedInstance()
        try session.setCategory(.playback, mode: .default, options: [.duckOthers])
        try session.setActive(true)
    }


    private func stopServerAudioPlaybackOnly() {
        // Text-only WS mode: server audio playback is disabled.
    }

    private func stopPlayback() {
        stopServerAudioPlaybackOnly()
        kokoroTTS.stop()
    }
}
