// State of the native Chat screen: saved conversations, the selected one,
// the draft with its image attachments, the model and tool lists, and the
// answers that are streaming. Owned by AppServices, so an answer keeps
// streaming and the draft is kept while another section is shown.
//
// Requests follow the web chat (chat.html): sampling fields and thinking
// switches as top-level request fields, MCP tools from /v1/mcp/tools, the
// built-in web tools when web search is on, and a tool-call loop of at most
// ten rounds. Streaming reuses Ask AI's ChatCompletionClient.

import AppKit
import Foundation
import Observation
import UniformTypeIdentifiers

@MainActor
@Observable
final class ChatScreenVM {
    enum VoiceState: Equatable { case idle, recording, transcribing }

    private(set) var conversations: [ChatConversation] = []
    /// nil shows a new, empty chat that is saved with its first message.
    var selectedID: UUID?
    var draft = ""
    private(set) var attachments: [AskAIImage] = []
    private(set) var isLoadingAttachments = false
    /// One-line problem or result shown above the input.
    var notice: String?
    /// Every model of the server; nil until the first load.
    private(set) var allModels: [ModelDTO]?
    private(set) var modelsUnavailable = false
    /// Model for new chats, remembered across launches.
    private(set) var defaultModel: String
    /// Settings typed for the new chat before its first message.
    private(set) var pending = ChatConversation()
    /// Conversation id → id of the assistant message that is streaming.
    private(set) var streaming: [UUID: UUID] = [:]
    /// Conversation id → tool calls running right now.
    private(set) var runningTools: [UUID: Set<String>] = [:]
    private(set) var mcpTools: [ChatMCPTool] = []
    private(set) var voiceState = VoiceState.idle

    @ObservationIgnored let inputFocus = AskAIInputFocus()
    @ObservationIgnored private let store: ChatStore
    @ObservationIgnored private let defaults: UserDefaults
    @ObservationIgnored private weak var services: AppServices?
    @ObservationIgnored private var tasks: [UUID: Task<Void, Never>] = [:]
    @ObservationIgnored private var didLoad = false
    @ObservationIgnored private var thumbnails: [String: NSImage] = [:]
    @ObservationIgnored private let recorder = ChatVoiceRecorder()
    @ObservationIgnored private var voiceTask: Task<Void, Never>?
    @ObservationIgnored private var voiceModel = ""
    /// Overrides the client in tests.
    @ObservationIgnored var makeClient: ((URL, String?) -> any ChatStreaming)?
    /// Overrides tool execution in tests.
    @ObservationIgnored var runTool: ((ChatToolCall, Bool) async -> ChatToolOutcome)?
    /// Overrides the endpoint in tests.
    @ObservationIgnored var endpointOverride: AskAIEndpoint?

    static let lastModelKey = "chat.lastModel"
    static let webSearchKey = "chat.webSearch"
    static let mcpToolsKey = "chat.mcpTools"

    init(store: ChatStore = ChatStore(), defaults: UserDefaults = .standard) {
        self.store = store
        self.defaults = defaults
        self.defaultModel = defaults.string(forKey: Self.lastModelKey) ?? ""
        resetPending()
    }

    private func resetPending() {
        var next = ChatConversation()
        next.webSearch = defaults.bool(forKey: Self.webSearchKey)
        next.mcpTools = defaults.object(forKey: Self.mcpToolsKey) as? Bool ?? true
        pending = next
    }

    // MARK: - Lifecycle

    /// Loads saved chats once and binds the server connection.
    func start(services: AppServices) {
        self.services = services
        guard !didLoad else { return }
        didLoad = true
        conversations = store.loadAll()
        selectedID = conversations.first?.id
    }

    private var endpoint: AskAIEndpoint? {
        if let endpointOverride { return endpointOverride }
        return services.map { AskAIEndpoint(local: $0.config) }
    }

    func loadModels() async {
        guard let client = services?.client else { return }
        do {
            let all = try await client.listModels().models
            allModels = all
            modelsUnavailable = false
            let chat = chatModels
            if defaultModel.isEmpty || !chat.contains(where: { $0.id == defaultModel }) {
                let pick = chat.first(where: { $0.isDefault == true })
                    ?? chat.first(where: \.loaded)
                    ?? chat.first
                if let pick { defaultModel = pick.id }
            }
        } catch {
            modelsUnavailable = true
        }
        await loadMCPTools()
    }

    /// Chat-capable models, loaded ones first.
    var chatModels: [ModelDTO] {
        let chat = Self.chatModels(in: allModels ?? [])
        return chat.filter(\.loaded) + chat.filter { !$0.loaded }
    }

    /// Models a chat can answer with: the web chat's rule (text and vision
    /// models from `/v1/models`, so no hidden, embedding, reranker or audio
    /// models), plus no speculative-decoding drafters. A drafter is a model
    /// the server flags as helper that is either a drafter by its config
    /// (`*_mtp` / `*_assistant` type) or used as another model's DFlash or
    /// VLM MTP draft; those checkpoints cannot answer on their own. A full
    /// model that is only some model's SpecPrefill draft stays.
    nonisolated static func chatModels(in all: [ModelDTO]) -> [ModelDTO] {
        var drafts = Set<String>()
        for model in all {
            for ref in [model.settings?.dflashDraftModel, model.settings?.vlmMtpDraftModel] {
                if let ref, !ref.isEmpty { drafts.insert(ref) }
            }
        }
        return all.filter { model in
            let type = model.modelType ?? ""
            guard type.isEmpty || type == "llm" || type == "vlm", model.virtual != true,
                  model.isHidden != true else { return false }
            guard model.isHelper == true else { return true }
            let configType = (model.configModelType ?? "").lowercased()
            if configType.hasSuffix("_mtp") || configType.hasSuffix("_assistant") { return false }
            let names = [model.id, model.modelPath, model.sourceRepoId].compactMap { $0 }
            return !names.contains(where: drafts.contains)
        }
    }

    /// Speech-to-text models for voice input.
    var speechModels: [ModelDTO] {
        (allModels ?? []).filter { $0.modelType == "audio_stt" && $0.virtual != true }
    }

    private func loadMCPTools() async {
        guard let endpoint, let url = endpoint.httpURL(path: "/v1/mcp/tools") else { return }
        var request = URLRequest(url: url, timeoutInterval: 15)
        if let apiKey = endpoint.apiKey, !apiKey.isEmpty {
            request.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")
        }
        guard let (data, response) = try? await URLSession.shared.data(for: request),
              (response as? HTTPURLResponse)?.statusCode == 200 else {
            mcpTools = []
            return
        }
        mcpTools = ChatMCPTool.parse(data)
    }

    // MARK: - Selection and chat settings

    var selected: ChatConversation? {
        guard let selectedID else { return nil }
        return conversations.first { $0.id == selectedID }
    }

    /// The shown chat, or the settings of the new chat.
    var current: ChatConversation { selected ?? pending }

    private func index(of id: UUID) -> Int? {
        conversations.firstIndex { $0.id == id }
    }

    /// Model of the shown chat, or the one a new chat starts with.
    var currentModel: String {
        if let model = selected?.model, !model.isEmpty { return model }
        return defaultModel
    }

    var currentModelInfo: ModelDTO? {
        allModels?.first { $0.id == currentModel }
    }

    /// Applies a change to the shown chat (saved) or to the new chat's settings.
    private func updateCurrent(_ change: (inout ChatConversation) -> Void) {
        if let selectedID, let i = index(of: selectedID) {
            change(&conversations[i])
            persist(conversations[i])
        } else {
            change(&pending)
        }
    }

    func setModel(_ model: String) {
        defaultModel = model
        defaults.set(model, forKey: Self.lastModelKey)
        notice = nil
        if selected != nil { updateCurrent { $0.model = model } }
    }

    func setSystemPrompt(_ prompt: String) {
        guard current.systemPrompt != prompt else { return }
        updateCurrent { $0.systemPrompt = prompt }
    }

    func setSampling(_ sampling: ChatSampling) {
        let value: ChatSampling? = sampling.isDefault ? nil : sampling
        guard current.sampling != value else { return }
        updateCurrent { $0.sampling = value }
    }

    /// Server API that answers in this chat.
    var currentAPI: ChatAPI { current.api ?? .chatCompletions }

    func setAPI(_ api: ChatAPI) {
        notice = nil
        updateCurrent { $0.api = api == .chatCompletions ? nil : api }
    }

    var webSearchOn: Bool { current.webSearch ?? false }
    var mcpToolsOn: Bool { current.mcpTools ?? true }

    func setWebSearch(_ on: Bool) {
        defaults.set(on, forKey: Self.webSearchKey)
        updateCurrent { $0.webSearch = on }
    }

    func setMCPTools(_ on: Bool) {
        defaults.set(on, forKey: Self.mcpToolsKey)
        updateCurrent { $0.mcpTools = on }
    }

    var mcpServers: [String] {
        Array(Set(mcpTools.map(\.server))).sorted()
    }

    func isServerEnabled(_ server: String) -> Bool {
        !(current.disabledMCPServers ?? []).contains(server)
    }

    func setServer(_ server: String, enabled: Bool) {
        updateCurrent { chat in
            var off = Set(chat.disabledMCPServers ?? [])
            if enabled { off.remove(server) } else { off.insert(server) }
            chat.disabledMCPServers = off.isEmpty ? nil : off.sorted()
        }
    }

    /// MCP tools offered in a chat with these settings.
    func activeMCPTools(for chat: ChatConversation) -> [ChatMCPTool] {
        guard chat.mcpTools ?? true else { return [] }
        let off = Set(chat.disabledMCPServers ?? [])
        return mcpTools.filter { !off.contains($0.server) }
    }

    var activeToolCount: Int {
        guard currentAPI.takesImagesAndTools else { return 0 }
        return activeMCPTools(for: current).count + (webSearchOn ? 2 : 0)
    }

    func newChat() {
        selectedID = nil
        resetPending()
        notice = nil
        inputFocus.focus()
    }

    func select(_ id: UUID?) {
        selectedID = id
        notice = nil
    }

    func rename(_ id: UUID, to title: String) {
        let title = title.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !title.isEmpty, let i = index(of: id) else { return }
        conversations[i].title = title
        persist(conversations[i])
    }

    func delete(_ id: UUID) {
        stop(id)
        guard let i = index(of: id) else { return }
        store.delete(conversations[i])
        conversations.remove(at: i)
        if selectedID == id { selectedID = conversations.first?.id }
    }

    func isStreaming(_ id: UUID?) -> Bool {
        guard let id else { return false }
        return streaming[id] != nil
    }

    var selectedIsStreaming: Bool { isStreaming(selectedID) }

    // MARK: - Sending

    func handle(_ command: AskAIInputCommand) {
        switch command {
        case .submit: send()
        case .stop, .escape: stop(selectedID)
        case .newConversation: newChat()
        case .copyLastAnswer: copyLastAnswer()
        case .suggestionUp, .suggestionDown, .acceptSuggestion: break
        }
    }

    var canSend: Bool {
        let hasInput = !draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || !attachments.isEmpty
        return hasInput && !isLoadingAttachments && !selectedIsStreaming && !currentModel.isEmpty
            && voiceState == .idle
    }

    func send() {
        guard !selectedIsStreaming, !isLoadingAttachments else { return }
        let text = draft.trimmingCharacters(in: .whitespacesAndNewlines)
        let images = attachments
        guard !text.isEmpty || !images.isEmpty else { return }
        let model = currentModel
        guard !model.isEmpty else {
            notice = Self.noModelNotice
            return
        }
        if !images.isEmpty, !currentAPI.takesImagesAndTools {
            notice = Self.completionsNoImagesNotice
            return
        }
        if !images.isEmpty, let refusal = imageRefusal(model: model) {
            notice = refusal
            return
        }

        var names: [String] = []
        do {
            names = try images.map { try store.saveImage($0.jpegData) }
        } catch {
            notice = error.localizedDescription
            return
        }

        let conversationID: UUID
        if let selectedID, index(of: selectedID) != nil {
            conversationID = selectedID
        } else {
            var conversation = pending
            conversation.id = UUID()
            conversation.createdAt = Date()
            conversation.updatedAt = Date()
            let title = ChatConversation.title(from: text)
            conversation.title = title.isEmpty ? Self.imageChatTitle : title
            conversation.model = model
            conversations.insert(conversation, at: 0)
            conversationID = conversation.id
            selectedID = conversation.id
            resetPending()
        }
        guard let i = index(of: conversationID) else { return }
        conversations[i].model = model
        conversations[i].messages.append(ChatStoredMessage(role: .user, content: text, images: names))
        draft = ""
        attachments = []
        notice = nil
        startAnswer(in: conversationID)
    }

    /// Answers the last user message again, replacing everything after it.
    func regenerate() {
        guard let selectedID, !isStreaming(selectedID), let i = index(of: selectedID),
              let user = conversations[i].messages.lastIndex(where: { $0.role == .user }) else { return }
        conversations[i].messages.removeSubrange((user + 1)...)
        if conversations[i].model.isEmpty { conversations[i].model = defaultModel }
        startAnswer(in: selectedID)
    }

    /// Replaces the text of a user message, drops everything after it, and
    /// answers again.
    func edit(_ messageID: UUID, to text: String) {
        let text = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let selectedID, !isStreaming(selectedID), let i = index(of: selectedID),
              let m = conversations[i].messages.firstIndex(where: { $0.id == messageID }),
              conversations[i].messages[m].role == .user,
              !text.isEmpty || !conversations[i].messages[m].images.isEmpty else { return }
        conversations[i].messages[m].content = text
        conversations[i].messages.removeSubrange((m + 1)...)
        if m == 0 {
            let title = ChatConversation.title(from: text)
            if !title.isEmpty { conversations[i].title = title }
        }
        if conversations[i].model.isEmpty { conversations[i].model = defaultModel }
        startAnswer(in: selectedID)
    }

    /// Removes a message with its turn: a question with its answer and tool
    /// rounds, or an answer with the tool rounds that led to it.
    func deleteMessage(_ messageID: UUID) {
        guard let selectedID, !isStreaming(selectedID), let i = index(of: selectedID) else { return }
        conversations[i].messages = Self.removingTurn(of: messageID, from: conversations[i].messages)
        persist(conversations[i])
    }

    nonisolated static func removingTurn(of messageID: UUID,
                                         from messages: [ChatStoredMessage]) -> [ChatStoredMessage] {
        guard let m = messages.firstIndex(where: { $0.id == messageID }) else { return messages }
        var out = messages
        if messages[m].role == .user {
            let end = messages[(m + 1)...].firstIndex { $0.role == .user } ?? messages.endIndex
            out.removeSubrange(m..<end)
        } else {
            let start = (messages[..<m].lastIndex { $0.role == .user }).map { $0 + 1 } ?? 0
            out.removeSubrange(start...m)
        }
        return out
    }

    func stop(_ id: UUID?) {
        guard let id, let messageID = streaming[id] else { return }
        tasks[id]?.cancel()
        tasks[id] = nil
        streaming[id] = nil
        runningTools[id] = nil
        guard let i = index(of: id),
              let m = conversations[i].messages.firstIndex(where: { $0.id == messageID }) else { return }
        conversations[i].messages[m].wasStopped = true
        persist(conversations[i])
    }

    /// Messages for the request: system prompt, then every exchange before
    /// the answer being written, with tool rounds and their results.
    /// Thinking is not sent back. Failed or empty answers are left out, and
    /// so is a tool round whose results are missing (stopped mid-round).
    nonisolated static func requestMessages(for conversation: ChatConversation,
                                            excluding excluded: UUID? = nil,
                                            imageURL: (String) -> String?) -> [ChatMessage] {
        var out: [ChatMessage] = []
        let system = conversation.systemPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
        if !system.isEmpty {
            out.append(ChatMessage(role: .system, content: system))
        }
        let messages = conversation.messages.filter { $0.id != excluded }
        let answered = Set(messages.compactMap(\.toolCallID))
        var keptCalls = Set<String>()
        for message in messages {
            switch message.role {
            case .user:
                out.append(ChatMessage(role: .user, content: message.content,
                                       imageURLs: message.images.compactMap(imageURL)))
            case .assistant:
                let answer = message.split.answer.trimmingCharacters(in: .whitespacesAndNewlines)
                if let calls = message.toolCalls, !calls.isEmpty {
                    guard calls.allSatisfy({ answered.contains($0.id) }) else { continue }
                    keptCalls.formUnion(calls.map(\.id))
                    out.append(ChatMessage(role: .assistant, content: answer, toolCalls: calls.map {
                        ChatToolCall(id: $0.id, name: $0.name, arguments: $0.arguments)
                    }))
                    continue
                }
                guard message.error == nil, !answer.isEmpty else { continue }
                out.append(ChatMessage(role: .assistant, content: answer))
            case .tool:
                guard let callID = message.toolCallID, keptCalls.contains(callID) else { continue }
                out.append(ChatMessage(role: .tool, content: message.content, toolCallID: callID))
            }
        }
        return out
    }

    /// Top-level request fields besides model and messages: sampling, the
    /// thinking switch, and tools, as a JSON object.
    func extraFields(for chat: ChatConversation, includeTools: Bool) -> Data? {
        let info = allModels?.first { $0.id == chat.model }
        var fields = (chat.sampling ?? ChatSampling()).requestFields(
            thinkingForced: info?.thinkingForced == true,
            effortOptions: info?.reasoningEffortOptions ?? []
        )
        if includeTools {
            let tools = ChatTools.definitions(mcp: activeMCPTools(for: chat), webSearch: chat.webSearch ?? false)
            if !tools.isEmpty { fields["tools"] = tools }
        }
        guard !fields.isEmpty else { return nil }
        return try? JSONSerialization.data(withJSONObject: fields)
    }

    private func startAnswer(in id: UUID) {
        guard let i = index(of: id) else { return }
        let answer = ChatStoredMessage(role: .assistant, model: conversations[i].model)
        conversations[i].messages.append(answer)
        conversations[i].updatedAt = Date()
        moveToTop(id)
        if let i = index(of: id) { persist(conversations[i]) }

        let api = conversations.first { $0.id == id }?.api ?? .chatCompletions
        guard let endpoint, let url = endpoint.httpURL(path: api.path) else {
            fail(answer.id, in: id, message: AskAIConversation.describe(URLError(.cannotFindHost)))
            return
        }
        let client: any ChatStreaming
        if let makeClient {
            client = makeClient(url, endpoint.apiKey)
        } else if api == .chatCompletions {
            client = ChatCompletionClient(url: url, apiKey: endpoint.apiKey)
        } else {
            client = ChatAPIClient(api: api, url: url, apiKey: endpoint.apiKey,
                                   maxTokens: currentModelInfo?.settings?.maxTokens ?? ChatAPI.defaultMaxTokens)
        }
        let webSearch = current(id)?.webSearch ?? false
        let executor = ChatToolExecutor(endpoint: endpoint, webSearch: webSearch)
        let runTool = self.runTool

        streaming[id] = answer.id
        tasks[id] = Task { [weak self] in
            var answerID = answer.id
            var timing = ChatRoundTiming(startedAt: .now)
            do {
                for round in 0... {
                    guard let self, let chat = self.current(id) else { return }
                    let messages = Self.requestMessages(for: chat, excluding: answerID) { [store] name in
                        store.imageData(name).map { "data:image/jpeg;base64,\($0.base64EncodedString())" }
                    }
                    var body = ChatCompletionBody(model: chat.model, messages: messages, allowThinking: true)
                    body.streamOptions = .init(includeUsage: true)
                    body.extra = self.extraFields(for: chat, includeTools: true)
                    let calls = try await self.streamRound(client.stream(body), answer: answerID, in: id,
                                                           timing: &timing)
                    guard !calls.isEmpty else { break }
                    if round >= ChatTools.maxToolRounds {
                        self.fail(answerID, in: id, message: Self.maxToolRoundsNotice)
                        break
                    }
                    self.markToolRound(answerID, calls: calls, in: id)
                    for call in calls {
                        self.runningTools[id, default: []].insert(call.id)
                        let outcome = if let runTool {
                            await runTool(call, webSearch)
                        } else {
                            await executor.run(call)
                        }
                        try Task.checkCancellation()
                        guard self.streaming[id] == answerID else { return }
                        self.runningTools[id]?.remove(call.id)
                        self.appendToolResult(outcome, for: call, in: id)
                    }
                    answerID = self.appendAnswerPlaceholder(in: id)
                }
                self?.finish(answerID, in: id, error: nil)
            } catch {
                self?.finish(answerID, in: id, error: error)
            }
        }
    }

    private func current(_ id: UUID) -> ChatConversation? {
        index(of: id).map { conversations[$0] }
    }

    /// Streams one completion into the answer and returns the tool calls it
    /// asked for. Stores the answer's stats when the round ends, also when it
    /// fails or is stopped.
    private func streamRound(_ stream: AsyncThrowingStream<ChatStreamEvent, Error>,
                             answer messageID: UUID, in id: UUID,
                             timing: inout ChatRoundTiming) async throws -> [ChatToolCall] {
        var content = ""
        var reasoning = ""
        var calls: [Int: ChatToolCall] = [:]
        var lastFlush = ContinuousClock.now
        var usage: ChatUsage?
        timing.beginRound()
        do {
            for try await event in stream {
                switch event {
                case .content(let delta):
                    content += delta
                    timing.content(delta)
                case .reasoning(let delta):
                    reasoning += delta
                    timing.reasoning(delta)
                case .usage(let value):
                    usage = value
                case .toolCall(let delta):
                    var call = calls[delta.index] ?? ChatToolCall(id: "", name: "", arguments: "")
                    if let callID = delta.id { call.id = callID }
                    if let name = delta.name { call.name = name }
                    call.arguments += delta.arguments ?? ""
                    calls[delta.index] = call
                }
                // Batch deltas: Markdown re-parses the whole answer per update.
                if ContinuousClock.now - lastFlush >= .milliseconds(50) {
                    append(content, reasoning, to: messageID, in: id)
                    content = ""
                    reasoning = ""
                    lastFlush = .now
                }
            }
        } catch {
            append(content, reasoning, to: messageID, in: id)
            setStats(timing.stats(usage: usage), on: messageID, in: id)
            throw error
        }
        append(content, reasoning, to: messageID, in: id)
        setStats(timing.stats(usage: usage), on: messageID, in: id)
        return calls.sorted { $0.key < $1.key }.map { _, call in
            var call = call
            if call.id.isEmpty { call.id = "call_\(UUID().uuidString.prefix(8).lowercased())" }
            if call.arguments.isEmpty { call.arguments = "{}" }
            return call
        }.filter { !$0.name.isEmpty }
    }

    private func append(_ content: String, _ reasoning: String, to messageID: UUID, in id: UUID) {
        guard streaming[id] == messageID, !(content.isEmpty && reasoning.isEmpty),
              let i = index(of: id),
              let m = conversations[i].messages.firstIndex(where: { $0.id == messageID }) else { return }
        conversations[i].messages[m].content += content
        conversations[i].messages[m].reasoning += reasoning
    }

    private func setStats(_ stats: ChatResponseStats, on messageID: UUID, in id: UUID) {
        guard let i = index(of: id),
              let m = conversations[i].messages.firstIndex(where: { $0.id == messageID }) else { return }
        conversations[i].messages[m].stats = stats
    }

    private func markToolRound(_ messageID: UUID, calls: [ChatToolCall], in id: UUID) {
        guard let i = index(of: id),
              let m = conversations[i].messages.firstIndex(where: { $0.id == messageID }) else { return }
        conversations[i].messages[m].toolCalls = calls.map {
            ChatStoredToolCall(id: $0.id, name: $0.name, arguments: $0.arguments)
        }
        persist(conversations[i])
    }

    private func appendToolResult(_ outcome: ChatToolOutcome, for call: ChatToolCall, in id: UUID) {
        guard let i = index(of: id) else { return }
        conversations[i].messages.append(ChatStoredMessage(
            role: .tool, content: outcome.content, toolCallID: call.id, toolFailed: outcome.failed
        ))
        persist(conversations[i])
    }

    /// Starts the next round's answer and makes it the streaming one.
    private func appendAnswerPlaceholder(in id: UUID) -> UUID {
        let answer = ChatStoredMessage(role: .assistant, model: current(id)?.model)
        if let i = index(of: id) { conversations[i].messages.append(answer) }
        streaming[id] = answer.id
        return answer.id
    }

    private func finish(_ messageID: UUID, in id: UUID, error: Error?) {
        guard streaming[id] == messageID else { return }
        streaming[id] = nil
        tasks[id] = nil
        runningTools[id] = nil
        guard let i = index(of: id),
              let m = conversations[i].messages.firstIndex(where: { $0.id == messageID }) else { return }
        if let error, !(error is CancellationError) {
            conversations[i].messages[m].error = AskAIConversation.describe(error)
        }
        conversations[i].updatedAt = Date()
        persist(conversations[i])
    }

    private func fail(_ messageID: UUID, in id: UUID, message: String) {
        guard let i = index(of: id),
              let m = conversations[i].messages.firstIndex(where: { $0.id == messageID }) else { return }
        conversations[i].messages[m].error = message
        persist(conversations[i])
    }

    private func moveToTop(_ id: UUID) {
        guard let i = index(of: id), i != 0 else { return }
        let conversation = conversations.remove(at: i)
        conversations.insert(conversation, at: 0)
    }

    private func persist(_ conversation: ChatConversation) {
        do {
            try store.save(conversation)
        } catch {
            notice = String(localized: "chat.error.save_failed",
                            defaultValue: "Couldn't save the chat: \(error.localizedDescription)",
                            comment: "Notice on the Chat screen when a conversation cannot be written to disk")
        }
    }

    private func copyLastAnswer() {
        guard let answer = selected?.messages.last(where: { $0.role == .assistant && !$0.isToolRound })?
                .split.answer,
              !answer.isEmpty else { return }
        AskAIClipboard.copy(answer.trimmingCharacters(in: .whitespacesAndNewlines))
    }

    // MARK: - Export and import

    func exportJSON(all: Bool) {
        let chats = all ? conversations : (selected.map { [$0] } ?? [])
        guard let first = chats.first else {
            notice = String(localized: "chat.notice.nothing_to_export", defaultValue: "There are no chats to export.",
                            comment: "Notice when Export is chosen but there is no chat")
            return
        }
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.json]
        panel.nameFieldStringValue = all ? "omlx-chats.json" : "\(Self.fileName(first.title)).json"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            try ChatExport.webJSON(chats).write(to: url, options: .atomic)
        } catch {
            notice = error.localizedDescription
        }
    }

    func exportMarkdown() {
        guard let chat = selected else { return }
        let panel = NSSavePanel()
        panel.allowedContentTypes = [UTType(filenameExtension: "md") ?? .plainText]
        panel.nameFieldStringValue = "\(Self.fileName(chat.title)).md"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            try Data(ChatExport.markdown(chat).utf8).write(to: url, options: .atomic)
        } catch {
            notice = error.localizedDescription
        }
    }

    func importJSON() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.json]
        panel.allowsMultipleSelection = false
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            let count = try importChats(from: Data(contentsOf: url))
            notice = String(localized: "chat.notice.imported", defaultValue: "Imported \(count) chats.",
                            comment: "Notice after chats were imported; the argument is the number of chats")
        } catch {
            notice = error.localizedDescription
        }
    }

    /// Merges chats from a web chat export. A chat already here is replaced
    /// only by a newer copy, and never while it streams. Returns how many
    /// chats were added or replaced.
    @discardableResult
    func importChats(from data: Data) throws -> Int {
        let imported = try ChatExport.importWebJSON(data) { [store] in try? store.saveImage($0) }
        var changed = 0
        for var chat in imported {
            let existing = conversations.firstIndex {
                $0.id == chat.id || ($0.webID != nil && $0.webID == chat.webID)
            }
            if let existing {
                let old = conversations[existing]
                guard !isStreaming(old.id), chat.updatedAt > old.updatedAt else { continue }
                chat.id = old.id
                store.delete(old)
                conversations[existing] = chat
            } else {
                conversations.append(chat)
            }
            persist(chat)
            changed += 1
        }
        conversations.sort { $0.updatedAt > $1.updatedAt }
        if selectedID == nil { selectedID = conversations.first?.id }
        return changed
    }

    private static func fileName(_ title: String) -> String {
        let cleaned = title.components(separatedBy: CharacterSet(charactersIn: "/:\\?%*|\"<>")).joined(separator: "-")
        let trimmed = cleaned.trimmingCharacters(in: .whitespaces)
        return trimmed.isEmpty ? "chat" : String(trimmed.prefix(80))
    }

    // MARK: - Voice input

    /// Starts recording, or stops and transcribes into the draft.
    func toggleVoice() {
        switch voiceState {
        case .idle: startVoice()
        case .recording: finishVoice()
        case .transcribing: break
        }
    }

    func cancelVoice() {
        voiceTask?.cancel()
        voiceTask = nil
        recorder.discard()
        voiceState = .idle
    }

    private func startVoice() {
        guard let model = speechModels.first(where: \.loaded)?.id ?? speechModels.first?.id else {
            notice = ChatVoiceError.noSpeechModel.localizedDescription
            return
        }
        notice = nil
        voiceTask = Task {
            guard MicrophoneAccess.hasInputDevice, await MicrophoneAccess.request() else {
                notice = ChatVoiceError.microphoneUnavailable.localizedDescription
                return
            }
            do {
                try recorder.start()
                voiceModel = model
                voiceState = .recording
            } catch {
                notice = ChatVoiceError.microphoneUnavailable.localizedDescription
            }
        }
    }

    private func finishVoice() {
        guard let file = recorder.stop(), let endpoint else {
            voiceState = .idle
            return
        }
        voiceState = .transcribing
        let model = voiceModel
        voiceTask = Task {
            defer { try? FileManager.default.removeItem(at: file) }
            do {
                let text = try await ChatTranscriber(endpoint: endpoint).transcribe(file: file, model: model)
                guard !Task.isCancelled else { return }
                if !text.isEmpty {
                    let separator = draft.isEmpty || draft.hasSuffix(" ") || draft.hasSuffix("\n") ? "" : " "
                    draft += separator + text
                }
                inputFocus.focus()
            } catch {
                if !Task.isCancelled { notice = AskAIConversation.describe(error) }
            }
            voiceState = .idle
        }
    }

    // MARK: - Images

    func thumbnail(_ name: String) -> NSImage? {
        if let cached = thumbnails[name] { return cached }
        guard let image = NSImage(contentsOf: store.imageURL(name)) else { return nil }
        thumbnails[name] = image
        return image
    }

    func imageURL(_ name: String) -> URL { store.imageURL(name) }

    /// Returns true when the pasteboard carried images and they are being attached.
    func attachImages(from pasteboard: NSPasteboard) -> Bool {
        let sources = AskAIImage.sources(on: pasteboard)
        guard !sources.isEmpty else { return false }
        load(sources)
        return true
    }

    func chooseImages() {
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = true
        panel.canChooseDirectories = false
        panel.allowedContentTypes = [.image]
        guard panel.runModal() == .OK else { return }
        load(panel.urls.map(AskAIImage.Source.file))
    }

    func removeAttachment(_ id: UUID) {
        attachments.removeAll { $0.id == id }
    }

    private func load(_ sources: [AskAIImage.Source]) {
        let room = AskAIImage.maxCount - attachments.count
        guard room > 0 else {
            notice = Self.tooManyImagesNotice
            return
        }
        if let refusal = imageRefusal(model: currentModel) { notice = refusal }
        isLoadingAttachments = true
        Task {
            for source in sources.prefix(room) {
                if let image = await AskAIImage.make(from: source) {
                    attachments.append(image)
                }
            }
            isLoadingAttachments = false
            inputFocus.focus()
        }
    }

    /// Nil when the model reads images or its type is not known yet.
    private func imageRefusal(model: String) -> String? {
        guard let type = allModels?.first(where: { $0.id == model })?.modelType, type != "vlm" else {
            return nil
        }
        return String(localized: "chat.notice.model_no_images",
                      defaultValue: "\(model) can't read images. Pick a vision (VLM) model for messages with images.",
                      comment: "Notice on the Chat screen when images are attached for a text-only model")
    }

    // MARK: - Strings

    static var noModelNotice: String {
        String(localized: "chat.notice.no_model",
               defaultValue: "Pick a model first.",
               comment: "Notice on the Chat screen when no model is selected")
    }

    static var completionsNoImagesNotice: String {
        String(localized: "chat.notice.completions_no_images",
               defaultValue: "The Completions API takes text only. Pick another API for messages with images.",
               comment: "Notice on the Chat screen when images are attached while the plain text Completions API is chosen")
    }

    static var tooManyImagesNotice: String {
        String(localized: "chat.notice.too_many_images",
               defaultValue: "A message can carry at most 4 images.",
               comment: "Notice on the Chat screen when more images are attached than allowed")
    }

    static var imageChatTitle: String {
        String(localized: "chat.title.image",
               defaultValue: "Image",
               comment: "Title of a chat whose first message has only an image")
    }

    static var maxToolRoundsNotice: String {
        String(localized: "chat.error.max_tool_rounds",
               defaultValue: "Stopped after \(ChatTools.maxToolRounds) tool rounds without a final answer.",
               comment: "Error under a chat answer when the model kept calling tools; the argument is the limit")
    }
}

/// Times one answer the way the web chat does. Thinking runs from the first
/// visible reasoning text to the first answer text, summed over tool
/// rounds; the total runs from sending the first round to the end of the
/// current one.
struct ChatRoundTiming {
    let startedAt: ContinuousClock.Instant
    private var thinkingStart: ContinuousClock.Instant?
    private var thinking: Duration = .zero
    private let now: () -> ContinuousClock.Instant

    init(startedAt: ContinuousClock.Instant, now: @escaping () -> ContinuousClock.Instant = { .now }) {
        self.startedAt = startedAt
        self.now = now
    }

    mutating func beginRound() {
        thinkingStart = nil
    }

    mutating func reasoning(_ delta: String) {
        guard thinkingStart == nil, delta.contains(where: { !$0.isWhitespace }) else { return }
        thinkingStart = now()
    }

    mutating func content(_ delta: String) {
        endThinking()
    }

    /// The stats so far; a round that ends while thinking counts up to now.
    mutating func stats(usage: ChatUsage?) -> ChatResponseStats {
        endThinking()
        let total = now() - startedAt
        return ChatResponseStats(usage: usage,
                                 thinkingSeconds: thinking > .zero ? Self.seconds(thinking) : nil,
                                 totalSeconds: Self.seconds(total))
    }

    private mutating func endThinking() {
        guard let start = thinkingStart else { return }
        thinking += now() - start
        thinkingStart = nil
    }

    private static func seconds(_ duration: Duration) -> Double {
        let parts = duration.components
        return Double(parts.seconds) + Double(parts.attoseconds) / 1e18
    }
}
