// Saved conversations of the Chat screen. One JSON file per conversation
// under ~/Library/Application Support/oMLX/chats/, plus the attached images
// as JPEG files in chats/images/, so a long chat with pictures does not
// rewrite megabytes of base64 on every message.

import Foundation

struct ChatConversation: Codable, Identifiable, Equatable, Sendable {
    var id: UUID
    var title: String
    var model: String
    var systemPrompt: String
    var createdAt: Date
    var updatedAt: Date
    var messages: [ChatStoredMessage]
    // Added later; optional so chats saved before still load.
    /// Sampling overrides; nil or all-nil fields use the model's settings.
    var sampling: ChatSampling?
    /// Offer the built-in web_search and fetch_url tools.
    var webSearch: Bool?
    /// Offer MCP tools; nil means on, as in the web chat.
    var mcpTools: Bool?
    /// MCP servers whose tools are not offered in this chat.
    var disabledMCPServers: [String]?
    /// Server API that answers in this chat; nil means chat completions.
    var api: ChatAPI?
    /// Id of the web chat entry this chat was imported from, kept so a
    /// second import or an export round trip matches it again.
    var webID: String?

    init(id: UUID = UUID(), title: String = "", model: String = "", systemPrompt: String = "",
         createdAt: Date = Date(), messages: [ChatStoredMessage] = []) {
        self.id = id
        self.title = title
        self.model = model
        self.systemPrompt = systemPrompt
        self.createdAt = createdAt
        self.updatedAt = createdAt
        self.messages = messages
    }

    /// Title from the first user message: its first line, cut at 60 characters.
    static func title(from text: String) -> String {
        let firstLine = text
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .split(whereSeparator: \.isNewline)
            .first
            .map(String.init) ?? ""
        let collapsed = firstLine.split(whereSeparator: \.isWhitespace).joined(separator: " ")
        guard collapsed.count > 60 else { return collapsed }
        return String(collapsed.prefix(59)).trimmingCharacters(in: .whitespaces) + "…"
    }
}

struct ChatStoredToolCall: Codable, Equatable, Sendable {
    var id: String
    var name: String
    var arguments: String
}

struct ChatStoredMessage: Codable, Identifiable, Equatable, Sendable {
    enum Role: String, Codable, Sendable { case user, assistant, tool }

    var id: UUID
    var role: Role
    var content: String
    var reasoning: String
    /// File names in `chats/images/`.
    var images: [String]
    var error: String?
    var wasStopped: Bool
    /// Model that wrote an assistant message.
    var model: String?
    /// Calls an assistant message made; such a message is one tool round.
    var toolCalls: [ChatStoredToolCall]?
    /// For a tool message: the call it answers.
    var toolCallID: String?
    var toolFailed: Bool?
    /// Token counts and timings of an assistant answer. Chats saved before
    /// stats existed have none.
    var stats: ChatResponseStats?

    var isToolRound: Bool { role == .assistant && !(toolCalls ?? []).isEmpty }

    init(id: UUID = UUID(), role: Role, content: String = "", reasoning: String = "",
         images: [String] = [], error: String? = nil, wasStopped: Bool = false, model: String? = nil,
         toolCalls: [ChatStoredToolCall]? = nil, toolCallID: String? = nil, toolFailed: Bool? = nil,
         stats: ChatResponseStats? = nil) {
        self.id = id
        self.role = role
        self.content = content
        self.reasoning = reasoning
        self.images = images
        self.error = error
        self.wasStopped = wasStopped
        self.model = model
        self.toolCalls = toolCalls
        self.toolCallID = toolCallID
        self.toolFailed = toolFailed
        self.stats = stats
    }

    /// Answer and thinking for display. Models served without a reasoning
    /// parser put their thinking inline as `<think>…</think>`.
    var split: ChatThinkSplit {
        ChatThinkSplit.split(content: content, reasoning: reasoning)
    }
}

/// What the web chat shows about one answer: token counts and speeds from
/// the server's usage chunk, thinking time and total time measured here.
struct ChatResponseStats: Codable, Equatable, Sendable {
    var promptTokens: Int?
    var completionTokens: Int?
    var promptTokensPerSecond: Double?
    var generationTokensPerSecond: Double?
    var timeToFirstToken: Double?
    var thinkingSeconds: Double?
    var totalSeconds: Double?

    enum CodingKeys: String, CodingKey {
        case promptTokens = "prompt_tokens"
        case completionTokens = "completion_tokens"
        case promptTokensPerSecond = "prompt_tokens_per_second"
        case generationTokensPerSecond = "generation_tokens_per_second"
        case timeToFirstToken = "time_to_first_token"
        case thinkingSeconds = "thinking_seconds"
        case totalSeconds = "total_seconds"
    }

    init(usage: ChatUsage? = nil, thinkingSeconds: Double? = nil, totalSeconds: Double? = nil) {
        promptTokens = usage?.promptTokens
        completionTokens = usage?.completionTokens
        promptTokensPerSecond = usage?.promptTokensPerSecond
        generationTokensPerSecond = usage?.generationTokensPerSecond
        timeToFirstToken = usage?.timeToFirstToken
        self.thinkingSeconds = thinkingSeconds
        self.totalSeconds = totalSeconds
    }

    /// The parts of the stats line in the web chat's order and wording:
    /// prompt and generated tokens, prefill and generation speed, time to
    /// first token, thinking time, total time. Missing values are left out.
    var parts: [String] {
        var out: [String] = []
        if let promptTokens {
            out.append(String(localized: "chat.stats.prompt_tokens", defaultValue: "\(promptTokens)t prompt",
                              comment: "Stats under a chat answer: number of prompt tokens"))
        }
        if let completionTokens {
            out.append(String(localized: "chat.stats.generated_tokens",
                              defaultValue: "\(completionTokens)t generated",
                              comment: "Stats under a chat answer: number of generated tokens"))
        }
        if let promptTokensPerSecond {
            let speed = Self.speed(promptTokensPerSecond)
            out.append(String(localized: "chat.stats.prefill_speed", defaultValue: "prefill \(speed) tok/s",
                              comment: "Stats under a chat answer: prompt processing speed in tokens per second"))
        }
        if let generationTokensPerSecond {
            let speed = Self.speed(generationTokensPerSecond)
            out.append(String(localized: "chat.stats.generation_speed", defaultValue: "gen \(speed) tok/s",
                              comment: "Stats under a chat answer: generation speed in tokens per second"))
        }
        if let timeToFirstToken {
            let seconds = Self.seconds(timeToFirstToken, digits: 2)
            out.append(String(localized: "chat.stats.ttft", defaultValue: "TTFT \(seconds)s",
                              comment: "Stats under a chat answer: time to first token in seconds"))
        }
        if let thinkingSeconds, thinkingSeconds > 0 {
            let seconds = Self.seconds(thinkingSeconds, digits: 1)
            out.append(String(localized: "chat.stats.thought_for", defaultValue: "Thought for \(seconds)s",
                              comment: "Stats under a chat answer: how long the model was thinking, in seconds"))
        }
        if let totalSeconds {
            let seconds = Self.seconds(totalSeconds, digits: 1)
            out.append(String(localized: "chat.stats.total_time", defaultValue: "\(seconds)s total",
                              comment: "Stats under a chat answer: time from sending to the end of the answer, in seconds"))
        }
        return out
    }

    /// Speeds are whole tokens per second, as in the web chat.
    static func speed(_ value: Double) -> String {
        String(Int(value.rounded()))
    }

    /// Seconds with at most `digits` decimals and no trailing zeros, so 0.5
    /// reads "0.5" and 2.0 reads "2", like the web chat.
    static func seconds(_ value: Double, digits: Int) -> String {
        var text = String(format: "%.\(digits)f", value)
        if text.contains(".") {
            while text.hasSuffix("0") { text.removeLast() }
            if text.hasSuffix(".") { text.removeLast() }
        }
        return text
    }
}

/// Sampling overrides of one chat, with the web chat's `modelSettings`
/// keys so exports and imports carry them over. nil fields send nothing,
/// so the model's own settings apply.
struct ChatSampling: Codable, Equatable, Sendable {
    var temperature: Double?
    var maxTokens: Int?
    var topP: Double?
    var topK: Int?
    var minP: Double?
    var repetitionPenalty: Double?
    var presencePenalty: Double?
    /// nil: the model decides. true/false: sent as `chat_template_kwargs.enable_thinking`.
    var enableThinking: Bool?
    var reasoningEffort: String?
    var thinkingBudgetEnabled: Bool?
    var thinkingBudgetTokens: Int?

    enum CodingKeys: String, CodingKey {
        case temperature
        case maxTokens = "max_tokens"
        case topP = "top_p"
        case topK = "top_k"
        case minP = "min_p"
        case repetitionPenalty = "repetition_penalty"
        case presencePenalty = "presence_penalty"
        case enableThinking = "enable_thinking"
        case reasoningEffort = "reasoning_effort"
        case thinkingBudgetEnabled = "thinking_budget_enabled"
        case thinkingBudgetTokens = "thinking_budget_tokens"
    }

    init() {}

    /// True when nothing would be sent, so the model's settings apply.
    var isDefault: Bool {
        requestFields(thinkingForced: false, effortOptions: [reasoningEffort].compactMap { $0 }).isEmpty
    }

    /// Top-level request fields, built the way the web chat's
    /// `snapshotGenerationSettings` builds them. A model whose template
    /// forces thinking gets no thinking switch; an effort level is sent only
    /// when the model offers it.
    func requestFields(thinkingForced: Bool, effortOptions: [String]) -> [String: Any] {
        var out: [String: Any] = [:]
        if let temperature { out["temperature"] = temperature }
        if let maxTokens { out["max_tokens"] = maxTokens }
        if let topP { out["top_p"] = topP }
        if let topK { out["top_k"] = topK }
        if let minP { out["min_p"] = minP }
        if let repetitionPenalty { out["repetition_penalty"] = repetitionPenalty }
        if let presencePenalty { out["presence_penalty"] = presencePenalty }
        if let enableThinking, !thinkingForced {
            out["chat_template_kwargs"] = ["enable_thinking": enableThinking]
        }
        if thinkingBudgetEnabled == true, enableThinking != false {
            out["thinking_budget"] = max(1, thinkingBudgetTokens ?? 1024)
        }
        if let reasoningEffort, effortOptions.contains(reasoningEffort) {
            out["reasoning_effort"] = reasoningEffort
        }
        return out
    }
}

/// An answer separated from the thinking that came before it.
struct ChatThinkSplit: Equatable, Sendable {
    var reasoning: String
    var answer: String
    /// True while an inline `<think>` block has not been closed yet.
    var isThinkingOpen: Bool

    static func split(content: String, reasoning: String) -> ChatThinkSplit {
        let trimmed = content.drop(while: \.isWhitespace)
        // Some templates open the block in the prompt, so only `</think>` arrives.
        if !trimmed.hasPrefix("<think>"), let close = content.range(of: "</think>"),
           !content[..<close.lowerBound].contains("<think>") {
            let inline = String(content[..<close.lowerBound])
            return ChatThinkSplit(
                reasoning: join(reasoning, inline),
                answer: String(content[close.upperBound...]).trimmingLeadingNewlines(),
                isThinkingOpen: false
            )
        }
        guard trimmed.hasPrefix("<think>") else {
            return ChatThinkSplit(reasoning: reasoning, answer: content, isThinkingOpen: false)
        }
        let body = trimmed.dropFirst("<think>".count)
        guard let close = body.range(of: "</think>") else {
            return ChatThinkSplit(reasoning: join(reasoning, String(body)), answer: "",
                                  isThinkingOpen: true)
        }
        return ChatThinkSplit(
            reasoning: join(reasoning, String(body[..<close.lowerBound])),
            answer: String(body[close.upperBound...]).trimmingLeadingNewlines(),
            isThinkingOpen: false
        )
    }

    private static func join(_ a: String, _ b: String) -> String {
        let b = b.trimmingCharacters(in: .whitespacesAndNewlines)
        if a.isEmpty { return b }
        if b.isEmpty { return a }
        return a + "\n\n" + b
    }
}

private extension String {
    func trimmingLeadingNewlines() -> String {
        String(drop(while: \.isNewline))
    }
}

/// Reads and writes conversations. Synchronous file IO: a chat file is a few
/// kilobytes, written once per finished answer.
struct ChatStore: Sendable {
    let directory: URL

    static var defaultDirectory: URL {
        AppConfig.appSupportURL().appendingPathComponent("chats", isDirectory: true)
    }

    init(directory: URL = ChatStore.defaultDirectory) {
        self.directory = directory
    }

    var imagesDirectory: URL {
        directory.appendingPathComponent("images", isDirectory: true)
    }

    private static let encoder: JSONEncoder = {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        return encoder
    }()

    private static let decoder: JSONDecoder = {
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        return decoder
    }()

    private func fileURL(for id: UUID) -> URL {
        directory.appendingPathComponent("\(id.uuidString).json")
    }

    /// Every readable conversation, newest first. Unreadable files are skipped.
    func loadAll() -> [ChatConversation] {
        let files = (try? FileManager.default.contentsOfDirectory(
            at: directory, includingPropertiesForKeys: nil
        )) ?? []
        return files
            .filter { $0.pathExtension == "json" }
            .compactMap { url in
                guard let data = try? Data(contentsOf: url) else { return nil }
                return try? Self.decoder.decode(ChatConversation.self, from: data)
            }
            .sorted { $0.updatedAt > $1.updatedAt }
    }

    func save(_ conversation: ChatConversation) throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let data = try Self.encoder.encode(conversation)
        try data.write(to: fileURL(for: conversation.id), options: .atomic)
    }

    /// Removes the conversation and the images only it refers to.
    func delete(_ conversation: ChatConversation) {
        try? FileManager.default.removeItem(at: fileURL(for: conversation.id))
        for name in conversation.messages.flatMap(\.images) {
            try? FileManager.default.removeItem(at: imageURL(name))
        }
    }

    /// Stores JPEG bytes and returns the file name to keep in a message.
    func saveImage(_ jpeg: Data) throws -> String {
        try FileManager.default.createDirectory(at: imagesDirectory, withIntermediateDirectories: true)
        let name = "\(UUID().uuidString).jpg"
        try jpeg.write(to: imageURL(name), options: .atomic)
        return name
    }

    func imageURL(_ name: String) -> URL {
        // Names come from our own files; never let one leave the folder.
        imagesDirectory.appendingPathComponent((name as NSString).lastPathComponent)
    }

    func imageData(_ name: String) -> Data? {
        try? Data(contentsOf: imageURL(name))
    }
}

/// Short form of a long error for the transcript; the full text stays
/// available under "Details".
enum ChatErrorText {
    static let maxSummary = 200

    /// The first line, cut down to whole `: `-separated parts (or a
    /// sentence) when it is long, e.g. "Model 'X' failed to load: Received
    /// 81 parameters not in model" without the parameter list.
    /// `isTruncated` is true when the full text says more.
    static func summary(_ text: String) -> (summary: String, isTruncated: Bool) {
        let full = text.trimmingCharacters(in: .whitespacesAndNewlines)
        var head = full.split(separator: "\n", maxSplits: 1).first.map(String.init) ?? ""
        head = head.trimmingCharacters(in: .whitespaces)
        if head.count > maxSummary {
            let parts = head.components(separatedBy: ": ")
            var kept = ""
            for part in parts {
                let next = kept.isEmpty ? part : kept + ": " + part
                if next.count > maxSummary { break }
                kept = next
            }
            if kept.isEmpty, let end = head.prefix(maxSummary).range(of: ". ", options: .backwards) {
                kept = String(head[..<end.lowerBound]) + "."
            }
            head = kept.isEmpty
                ? String(head.prefix(maxSummary)).trimmingCharacters(in: .whitespaces) + "…"
                : kept
        }
        while let last = head.last, last == ":" || last == "," {
            head.removeLast()
            head = head.trimmingCharacters(in: .whitespaces)
        }
        return (head, head != full)
    }
}
