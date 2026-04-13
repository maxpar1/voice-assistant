import SwiftUI

struct AIView: View {
    @ObservedObject var voice: VoiceSessionService

    var body: some View {
        Group {
            if voice.isLoggedIn {
                VoiceAssistantView(voice: voice)
            } else {
                VoiceAuthIntroView(voice: voice)
            }
        }
        .onAppear {
            voice.enforceKokoroOnlyMode()
            voice.refreshKokoroStatus()
            voice.updateSessionPreferences()
        }
        .onChange(of: voice.useOnDeviceTTS) { _, _ in
            voice.updateSessionPreferences()
        }
    }
}

private struct VoiceAuthIntroView: View {
    @ObservedObject var voice: VoiceSessionService

    var body: some View {
        VStack(spacing: 16) {
            Spacer(minLength: 12)

            VStack(spacing: 8) {
                Text("Voice Assistant")
                    .font(.title2.weight(.semibold))
                Text("Sign in to load your history and memory.")
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
            }
            .frame(maxWidth: .infinity, alignment: .leading)

            TextField("Email", text: $voice.authEmail)
                .textInputAutocapitalization(.never)
                .autocorrectionDisabled()
                .keyboardType(.emailAddress)
                .textFieldStyle(.roundedBorder)

            SecureField("Password", text: $voice.authPassword)
                .textFieldStyle(.roundedBorder)

            HStack(spacing: 10) {
                Button("Register") {
                    voice.registerAccount()
                }
                .buttonStyle(.bordered)
                .disabled(voice.isAuthenticating)

                Button("Login") {
                    voice.loginAccount()
                }
                .buttonStyle(.borderedProminent)
                .disabled(voice.isAuthenticating)
            }

            if voice.isAuthenticating {
                Text("Authenticating...")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }

            Spacer(minLength: 12)

            if let err = voice.lastError, !err.isEmpty {
                Text(err)
                    .font(.caption)
                    .foregroundStyle(.red)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
        .padding()
        .navigationTitle("Sign In")
    }
}

private struct VoiceAssistantView: View {
    @ObservedObject var voice: VoiceSessionService
    @State private var isPressingToTalk = false

    var body: some View {
        VStack(spacing: 14) {
            HStack(spacing: 10) {
                Button(connectButtonTitle) {
                    if voice.isConnected || voice.isConnecting {
                        voice.disconnect()
                    } else {
                        voice.connect()
                    }
                }
                .buttonStyle(.borderedProminent)

                Button("Interrupt") {
                    voice.interruptAssistant()
                }
                .buttonStyle(.bordered)
                .disabled(!voice.isConnected)

                Button("Clear History") {
                    voice.clearHistory()
                }
                .buttonStyle(.bordered)
                .disabled(!voice.isLoggedIn)
            }

            HStack(spacing: 10) {
                Text("Status: \(voice.status)")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Spacer()
                if !voice.loggedInEmail.isEmpty {
                    Text(voice.loggedInEmail)
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }
                Button("Logout") {
                    voice.logoutAccount()
                }
                .buttonStyle(.borderless)
            }

            if voice.useOnDeviceTTS {
                VStack(alignment: .leading, spacing: 6) {
                    Text("Kokoro model: \(voice.kokoroStatus)")
                        .font(.caption2)
                        .foregroundStyle(.secondary)

                    Button("Prepare Kokoro Model") {
                        voice.prepareKokoroModel()
                    }
                    .buttonStyle(.bordered)
                    .font(.caption2)

                    HStack {
                        Text("Volume")
                            .font(.caption2)
                        Slider(
                            value: Binding(
                                get: { Double(voice.ttsVolume) },
                                set: { voice.ttsVolume = Float($0) }
                            ),
                            in: 0.7...1.0
                        )
                        Text("\(voice.ttsVolume, specifier: "%.2f")")
                            .font(.caption2.monospacedDigit())
                            .frame(width: 44, alignment: .trailing)
                    }
                }
            }

            RoundedRectangle(cornerRadius: 16)
                .fill(isPressingToTalk ? Color.red.opacity(0.9) : Color.blue.opacity(0.85))
                .frame(height: 60)
                .overlay(
                    Text(isPressingToTalk ? "Release to Send" : "Hold to Talk")
                        .font(.headline)
                        .foregroundColor(.white)
                )
                .gesture(
                    DragGesture(minimumDistance: 0)
                        .onChanged { _ in
                            guard voice.isConnected else { return }
                            if !isPressingToTalk {
                                isPressingToTalk = true
                                voice.startTalking()
                            }
                        }
                        .onEnded { _ in
                            if isPressingToTalk {
                                isPressingToTalk = false
                                voice.stopTalking()
                            }
                        }
                )

            if !voice.asrPartialText.isEmpty {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Listening")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Text(voice.asrPartialText)
                        .font(.body)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(10)
                .background(Color(.secondarySystemBackground))
                .clipShape(RoundedRectangle(cornerRadius: 10))
            }

            if !voice.assistantDraftText.isEmpty {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Assistant (streaming)")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Text(voice.assistantDraftText)
                        .font(.body)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(10)
                .background(Color(.secondarySystemBackground))
                .clipShape(RoundedRectangle(cornerRadius: 10))
            }

            ScrollView {
                LazyVStack(alignment: .leading, spacing: 8) {
                    ForEach(voice.messages) { msg in
                        HStack {
                            Text(msg.role == .user ? "You" : msg.role == .assistant ? "AI" : "System")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                                .frame(width: 55, alignment: .leading)
                            Text(msg.text)
                                .font(.body)
                                .frame(maxWidth: .infinity, alignment: .leading)
                        }
                        .padding(10)
                        .background(Color(.tertiarySystemBackground))
                        .clipShape(RoundedRectangle(cornerRadius: 10))
                    }
                }
            }

            if let err = voice.lastError, !err.isEmpty {
                Text(err)
                    .font(.caption)
                    .foregroundStyle(.red)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
        .padding()
        .navigationTitle("Voice Assistant")
    }

    private var connectButtonTitle: String {
        if voice.isConnecting {
            return "Connecting..."
        }
        return voice.isConnected ? "Disconnect" : "Connect"
    }
}

#Preview {
    NavigationView {
        AIView(voice: VoiceSessionService())
    }
}
