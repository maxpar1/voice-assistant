import Foundation

struct VoiceWSOutgoingMessage: Encodable {
    let type: String
    let text: String?
    let turnID: Int?
    let t: Int?
    let maxTokens: Int?
    let reasoningEffort: String?
    let systemPrompt: String?

    enum CodingKeys: String, CodingKey {
        case type
        case text
        case turnID = "turn_id"
        case t
        case maxTokens = "max_tokens"
        case reasoningEffort = "reasoning_effort"
        case systemPrompt = "system_prompt"
    }

    static func sessionUpdate(
        maxTokens: Int? = nil,
        reasoningEffort: String? = nil,
        systemPrompt: String? = nil
    ) -> VoiceWSOutgoingMessage {
        VoiceWSOutgoingMessage(
            type: "session.update",
            text: nil,
            turnID: nil,
            t: nil,
            maxTokens: maxTokens,
            reasoningEffort: reasoningEffort,
            systemPrompt: systemPrompt
        )
    }

    static func assistantCancel() -> VoiceWSOutgoingMessage {
        VoiceWSOutgoingMessage(
            type: "assistant.cancel",
            text: nil,
            turnID: nil,
            t: nil,
            maxTokens: nil,
            reasoningEffort: nil,
            systemPrompt: nil
        )
    }

    static func sessionReset() -> VoiceWSOutgoingMessage {
        VoiceWSOutgoingMessage(
            type: "session.reset",
            text: nil,
            turnID: nil,
            t: nil,
            maxTokens: nil,
            reasoningEffort: nil,
            systemPrompt: nil
        )
    }

    static func userTurn(text: String, turnID: Int) -> VoiceWSOutgoingMessage {
        VoiceWSOutgoingMessage(
            type: "user.turn",
            text: text,
            turnID: turnID,
            t: nil,
            maxTokens: nil,
            reasoningEffort: nil,
            systemPrompt: nil
        )
    }
}

struct VoiceWSIncomingMessage: Decodable {
    let type: String
    let sessionID: String?
    let mode: String?
    let protocolName: String?
    let text: String?
    let source: String?
    let turnID: Int?
    let interrupted: Bool?
    let timing: String?
    let maxTokens: Int?
    let reasoningEffort: String?
    let message: String?

    enum CodingKeys: String, CodingKey {
        case type
        case sessionID = "session_id"
        case mode
        case protocolName = "protocol"
        case text
        case source
        case turnID = "turn_id"
        case interrupted
        case timing
        case maxTokens = "max_tokens"
        case reasoningEffort = "reasoning_effort"
        case message
    }
}
