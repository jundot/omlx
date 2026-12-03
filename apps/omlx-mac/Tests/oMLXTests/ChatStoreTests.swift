// Chat screen logic: titles, inline <think> splitting, conversation
// persistence, request building, sampling settings, tool rounds, export and
// import in the web chat's format, editing and deleting messages, and
// streamed answers end to end.

import XCTest
@testable import oMLX

final class ChatStoreTests: XCTestCase {
    private var directory: URL!

    override func setUpWithError() throws {
        directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("chat-store-tests-\(UUID().uuidString)", isDirectory: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: directory)
    }

    func testTitleUsesFirstLineAndTruncates() {
        XCTAssertEqual(ChatConversation.title(from: "  Hello   world\nsecond line"), "Hello world")
        let long = String(repeating: "a", count: 80)
        let title = ChatConversation.title(from: long)
        XCTAssertEqual(title.count, 60)
        XCTAssertTrue(title.hasSuffix("…"))
        XCTAssertEqual(ChatConversation.title(from: "   "), "")
    }

    func testThinkSplit() {
        XCTAssertEqual(ChatThinkSplit.split(content: "Plain", reasoning: ""),
                       ChatThinkSplit(reasoning: "", answer: "Plain", isThinkingOpen: false))
        XCTAssertEqual(ChatThinkSplit.split(content: "<think>hmm</think>\n\nAnswer", reasoning: ""),
                       ChatThinkSplit(reasoning: "hmm", answer: "Answer", isThinkingOpen: false))
        XCTAssertEqual(ChatThinkSplit.split(content: "<think>still going", reasoning: ""),
                       ChatThinkSplit(reasoning: "still going", answer: "", isThinkingOpen: true))
        // Template opened the block in the prompt: only the close tag streams.
        XCTAssertEqual(ChatThinkSplit.split(content: "hmm</think>Answer", reasoning: ""),
                       ChatThinkSplit(reasoning: "hmm", answer: "Answer", isThinkingOpen: false))
        // Server-side reasoning stays as is.
        XCTAssertEqual(ChatThinkSplit.split(content: "Answer", reasoning: "r"),
                       ChatThinkSplit(reasoning: "r", answer: "Answer", isThinkingOpen: false))
    }

    func testStoreRoundTripAndDelete() throws {
        let store = ChatStore(directory: directory)
        let image = try store.saveImage(Data([0xFF, 0xD8, 0xFF]))
        var older = ChatConversation(title: "Old", model: "m")
        older.updatedAt = Date(timeIntervalSinceNow: -60)
        var newer = ChatConversation(title: "New", model: "m", systemPrompt: "Be brief.")
        newer.messages = [
            ChatStoredMessage(role: .user, content: "hi", images: [image]),
            ChatStoredMessage(role: .assistant, content: "hello", reasoning: "r", wasStopped: true, model: "m"),
        ]
        try store.save(older)
        try store.save(newer)
        // A broken file is skipped, not fatal.
        try Data("{".utf8).write(to: directory.appendingPathComponent("broken.json"))

        let loaded = store.loadAll()
        XCTAssertEqual(loaded.map(\.title), ["New", "Old"])
        XCTAssertEqual(loaded.first?.messages, newer.messages)
        XCTAssertEqual(loaded.first?.systemPrompt, "Be brief.")
        XCTAssertNotNil(store.imageData(image))

        store.delete(newer)
        XCTAssertEqual(store.loadAll().map(\.title), ["Old"])
        XCTAssertNil(store.imageData(image))
    }

    func testImageNamesCannotLeaveTheFolder() {
        let store = ChatStore(directory: directory)
        XCTAssertEqual(store.imageURL("../../etc/passwd").deletingLastPathComponent().standardizedFileURL,
                       store.imagesDirectory.standardizedFileURL)
    }

    func testRequestMessagesSkipThinkingAndFailedAnswers() {
        var conversation = ChatConversation(model: "m", systemPrompt: "sys")
        conversation.messages = [
            ChatStoredMessage(role: .user, content: "q1", images: ["a.jpg"]),
            ChatStoredMessage(role: .assistant, content: "<think>x</think>a1"),
            ChatStoredMessage(role: .user, content: "q2"),
            ChatStoredMessage(role: .assistant, content: "", error: "boom"),
            ChatStoredMessage(role: .user, content: "q3"),
        ]
        let messages = ChatScreenVM.requestMessages(for: conversation) { "data:\($0)" }
        XCTAssertEqual(messages.map(\.role), [.system, .user, .assistant, .user, .user])
        XCTAssertEqual(messages.map(\.content), ["sys", "q1", "a1", "q2", "q3"])
        XCTAssertEqual(messages[1].imageURLs, ["data:a.jpg"])
    }

    @MainActor
    func testSendStreamsAnswerAndPersists() async throws {
        let store = ChatStore(directory: directory)
        let defaults = try XCTUnwrap(UserDefaults(suiteName: "chat-tests-\(UUID().uuidString)"))
        let vm = ChatScreenVM(store: store, defaults: defaults)
        let fake = FakeChat(events: [.reasoning("think"), .content("Hel"), .content("lo")])
        vm.makeClient = { _, _ in fake }
        // The VM holds services weakly, as AppServices owns it in the app.
        let services = AppServices()
        vm.start(services: services)
        vm.setModel("test-model")
        vm.draft = "Hi there"
        vm.send()

        let id = try XCTUnwrap(vm.selectedID)
        for _ in 0..<200 where vm.isStreaming(id) {
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertFalse(vm.isStreaming(id))
        let answer = try XCTUnwrap(vm.selected?.messages.last)
        XCTAssertEqual(answer.content, "Hello")
        XCTAssertEqual(answer.reasoning, "think")
        XCTAssertEqual(vm.selected?.title, "Hi there")
        XCTAssertEqual(store.loadAll().first?.messages.count, 2)
        XCTAssertEqual(defaults.string(forKey: ChatScreenVM.lastModelKey), "test-model")
        withExtendedLifetime(services) {}
    }

    // MARK: - Stats

    func testStreamLineParsesUsageChunk() throws {
        let line = #"data: {"id":"x","choices":[],"usage":{"prompt_tokens":120,"completion_tokens":48,"#
            + #""total_tokens":168,"prompt_tokens_details":{"cached_tokens":0},"time_to_first_token":0.35,"#
            + #""prompt_tokens_per_second":512.4,"generation_tokens_per_second":61.27,"total_time":1.2}}"#
        XCTAssertEqual(try ChatStreamLine.parse(line), .usage(ChatUsage(
            promptTokens: 120, completionTokens: 48, promptTokensPerSecond: 512.4,
            generationTokensPerSecond: 61.27, timeToFirstToken: 0.35
        )))
        // Content still wins over a usage field on the same chunk.
        XCTAssertEqual(
            try ChatStreamLine.parse(#"data: {"choices":[{"delta":{"content":"Hi"}}],"usage":{"prompt_tokens":1}}"#),
            .delta(content: "Hi", reasoning: "")
        )
    }

    func testRequestAsksForUsage() throws {
        var body = ChatCompletionBody(model: "m", messages: [ChatMessage(role: .user, content: "Hi")],
                                      allowThinking: true)
        var json = try XCTUnwrap(JSONSerialization.jsonObject(with: body.encoded()) as? [String: Any])
        XCTAssertNil(json["stream_options"])
        body.streamOptions = .init(includeUsage: true)
        json = try XCTUnwrap(JSONSerialization.jsonObject(with: body.encoded()) as? [String: Any])
        XCTAssertEqual((json["stream_options"] as? [String: Any])?["include_usage"] as? Bool, true)
    }

    func testStatsRoundTripAndOldMessagesWithoutStats() throws {
        var message = ChatStoredMessage(role: .assistant, content: "Hello", model: "m")
        message.stats = ChatResponseStats(
            usage: ChatUsage(promptTokens: 10, completionTokens: 5, promptTokensPerSecond: 100,
                             generationTokensPerSecond: 50, timeToFirstToken: 0.1),
            thinkingSeconds: 1.5, totalSeconds: 2.25
        )
        let data = try JSONEncoder().encode(message)
        XCTAssertEqual(try JSONDecoder().decode(ChatStoredMessage.self, from: data), message)
        var json = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        XCTAssertEqual((json["stats"] as? [String: Any])?["prompt_tokens"] as? Int, 10)

        // A message saved before stats existed still loads, without stats.
        json["stats"] = nil
        let old = try JSONDecoder().decode(ChatStoredMessage.self,
                                           from: JSONSerialization.data(withJSONObject: json))
        XCTAssertNil(old.stats)
        XCTAssertEqual(old.content, "Hello")
    }

    func testStatsLineFormatting() {
        let full = ChatResponseStats(
            usage: ChatUsage(promptTokens: 120, completionTokens: 48, promptTokensPerSecond: 512.4,
                             generationTokensPerSecond: 61.5, timeToFirstToken: 0.35),
            thinkingSeconds: 2.04, totalSeconds: 3.0
        )
        XCTAssertEqual(full.parts, [
            "120t prompt", "48t generated", "prefill 512 tok/s", "gen 62 tok/s",
            "TTFT 0.35s", "Thought for 2s", "3s total",
        ])
        // A stopped answer has no usage chunk: only the measured times show.
        let stopped = ChatResponseStats(usage: nil, thinkingSeconds: nil, totalSeconds: 0.84)
        XCTAssertEqual(stopped.parts, ["0.8s total"])
        XCTAssertEqual(ChatResponseStats.seconds(1.25, digits: 2), "1.25")
        XCTAssertEqual(ChatResponseStats.seconds(10, digits: 1), "10")
    }

    func testRoundTimingCountsThinkingAcrossRounds() {
        let start = ContinuousClock.now
        var clock = start
        var timing = ChatRoundTiming(startedAt: start, now: { clock })
        timing.beginRound()
        timing.reasoning("  ")                 // whitespace does not start thinking
        clock = start + .seconds(1)
        timing.reasoning("hmm")
        clock = start + .seconds(3)
        timing.content("Hi")
        timing.content(" there")
        var stats = timing.stats(usage: nil)
        XCTAssertEqual(stats.thinkingSeconds, 2)
        XCTAssertEqual(stats.totalSeconds, 3)

        // A tool round that ends while thinking counts up to its end.
        timing.beginRound()
        timing.reasoning("more")
        clock = start + .seconds(4)
        stats = timing.stats(usage: ChatUsage(promptTokens: 7))
        XCTAssertEqual(stats.thinkingSeconds, 3)
        XCTAssertEqual(stats.totalSeconds, 4)
        XCTAssertEqual(stats.promptTokens, 7)
    }

    @MainActor
    func testSendStoresAnswerStats() async throws {
        let store = ChatStore(directory: directory)
        let defaults = try XCTUnwrap(UserDefaults(suiteName: "chat-tests-\(UUID().uuidString)"))
        let vm = ChatScreenVM(store: store, defaults: defaults)
        let fake = ScriptedChat(rounds: [[
            .reasoning("think"), .content("Hello"),
            .usage(ChatUsage(promptTokens: 12, completionTokens: 3, promptTokensPerSecond: 240,
                             generationTokensPerSecond: 30, timeToFirstToken: 0.05)),
        ]])
        vm.makeClient = { _, _ in fake }
        let services = AppServices()
        vm.start(services: services)
        vm.setModel("test-model")
        vm.draft = "Hi"
        vm.send()

        let id = try XCTUnwrap(vm.selectedID)
        for _ in 0..<200 where vm.isStreaming(id) {
            try await Task.sleep(for: .milliseconds(10))
        }
        let stats = try XCTUnwrap(vm.selected?.messages.last?.stats)
        XCTAssertEqual(stats.promptTokens, 12)
        XCTAssertEqual(stats.completionTokens, 3)
        XCTAssertEqual(stats.generationTokensPerSecond, 30)
        XCTAssertNotNil(stats.totalSeconds)
        XCTAssertEqual(store.loadAll().first?.messages.last?.stats, stats)
        XCTAssertEqual(fake.bodies.first?.streamOptions?.includeUsage, true)
        withExtendedLifetime(services) {}
    }

    // MARK: - Sampling

    func testSamplingRoundTripAndOldFilesWithoutNewFields() throws {
        var chat = ChatConversation(title: "T", model: "m")
        var sampling = ChatSampling()
        sampling.temperature = 0.4
        sampling.maxTokens = 512
        sampling.enableThinking = false
        sampling.reasoningEffort = "high"
        chat.sampling = sampling
        chat.webSearch = true
        chat.mcpTools = false
        chat.disabledMCPServers = ["time-date"]
        let data = try JSONEncoder().encode(chat)
        let json = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        let stored = try XCTUnwrap(json["sampling"] as? [String: Any])
        // Same keys as the web chat's modelSettings.
        XCTAssertEqual(stored["max_tokens"] as? Int, 512)
        XCTAssertEqual(stored["enable_thinking"] as? Bool, false)
        XCTAssertEqual(try JSONDecoder().decode(ChatConversation.self, from: data), chat)

        // A chat saved before these fields existed still loads.
        var old = json
        for key in ["sampling", "webSearch", "mcpTools", "disabledMCPServers", "webID"] { old[key] = nil }
        let decoded = try JSONDecoder().decode(
            ChatConversation.self, from: JSONSerialization.data(withJSONObject: old))
        XCTAssertNil(decoded.sampling)
        XCTAssertNil(decoded.webSearch)
        XCTAssertEqual(decoded.messages, chat.messages)
    }

    func testSamplingRequestFields() {
        XCTAssertTrue(ChatSampling().isDefault)
        var s = ChatSampling()
        s.temperature = 0.2
        s.topK = 40
        s.enableThinking = true
        s.thinkingBudgetEnabled = true
        s.thinkingBudgetTokens = 256
        s.reasoningEffort = "low"
        let fields = s.requestFields(thinkingForced: false, effortOptions: ["low", "high"])
        XCTAssertEqual(fields["temperature"] as? Double, 0.2)
        XCTAssertEqual(fields["top_k"] as? Int, 40)
        XCTAssertEqual((fields["chat_template_kwargs"] as? [String: Bool])?["enable_thinking"], true)
        XCTAssertEqual(fields["thinking_budget"] as? Int, 256)
        XCTAssertEqual(fields["reasoning_effort"] as? String, "low")
        // Forced thinking gets no switch; an effort the model lacks is not sent.
        let forced = s.requestFields(thinkingForced: true, effortOptions: [])
        XCTAssertNil(forced["chat_template_kwargs"])
        XCTAssertNil(forced["reasoning_effort"])
        // Thinking off drops the budget.
        s.enableThinking = false
        XCTAssertNil(s.requestFields(thinkingForced: false, effortOptions: [])["thinking_budget"])
        XCTAssertThrowsError(try ChatSamplingEditor.positiveInt("0", name: "Max Tokens"))
        XCTAssertEqual(try ChatSamplingEditor.positiveInt(" 12 ", name: "Max Tokens"), 12)
        XCTAssertNil(try ChatSamplingEditor.positiveInt("", name: "Max Tokens"))
    }

    // MARK: - Tools

    func testToolDefinitionsLetBuiltinWebToolsWin() throws {
        let raw = Data("""
        {"tools":[{"name":"web_search","description":"mcp search","server":"web-search","parameters":{"type":"object"}},
                  {"name":"time-date/now","description":"Time","server":"time-date"},
                  {"description":"no name"}],"count":3}
        """.utf8)
        let mcp = ChatMCPTool.parse(raw)
        XCTAssertEqual(mcp.map(\.name), ["web_search", "time-date/now"])
        XCTAssertEqual(mcp[1].server, "time-date")

        func names(_ defs: [[String: Any]]) -> [String] {
            defs.compactMap { ($0["function"] as? [String: Any])?["name"] as? String }
        }
        XCTAssertEqual(names(ChatTools.definitions(mcp: mcp, webSearch: true)),
                       ["web_search", "fetch_url", "time-date/now"])
        XCTAssertEqual(names(ChatTools.definitions(mcp: mcp, webSearch: false)),
                       ["web_search", "time-date/now"])
        let search = try XCTUnwrap(ChatTools.definitions(mcp: [], webSearch: true).first)
        let parameters = try XCTUnwrap((search["function"] as? [String: Any])?["parameters"] as? [String: Any])
        XCTAssertEqual(parameters["required"] as? [String], ["query"])
    }

    func testMCPContentText() {
        let content: [Any] = ["first", ["type": "text", "text": "x"],
                              ["mime_type": "image/png", "data": "AAAA"]]
        let text = ChatTools.text(fromMCPContent: content)
        XCTAssertTrue(text.hasPrefix("[1 image(s) returned by the tool"))
        XCTAssertTrue(text.contains("first"))
        XCTAssertFalse(text.contains("AAAA"))
    }

    func testWebCardParsing() throws {
        let card = try XCTUnwrap(ChatWebCard.make(
            tool: "web_search", arguments: #"{"query":"omlx"}"#,
            content: #"{"ok":true,"provider":"x","results":[{"title":"A","url":"https://a.example"},{"title":"B","url":"javascript:alert(1)"}]}"#))
        XCTAssertTrue(card.ok)
        XCTAssertEqual(card.query, "omlx")
        XCTAssertEqual(card.results.map(\.title), ["A"])
        let failed = try XCTUnwrap(ChatWebCard.make(
            tool: "fetch_url", arguments: #"{"url":"https://b.example"}"#,
            content: #"{"ok":false,"error":{"message":"blocked"}}"#))
        XCTAssertEqual(failed.error, "blocked")
        XCTAssertEqual(failed.url?.host, "b.example")
        XCTAssertNil(ChatWebCard.make(tool: "time-date/now", arguments: "{}", content: "{}"))
    }

    func testRequestMessagesIncludeAnsweredToolRoundsOnly() {
        var conversation = ChatConversation(model: "m")
        conversation.messages = [
            ChatStoredMessage(role: .user, content: "q1"),
            ChatStoredMessage(role: .assistant, toolCalls: [ChatStoredToolCall(id: "c1", name: "t", arguments: "{}")]),
            ChatStoredMessage(role: .tool, content: "r1", toolCallID: "c1"),
            ChatStoredMessage(role: .assistant, content: "a1"),
            ChatStoredMessage(role: .user, content: "q2"),
            // Stopped mid-round: the call has no result, so the round is left out.
            ChatStoredMessage(role: .assistant, toolCalls: [ChatStoredToolCall(id: "c2", name: "t", arguments: "{}")]),
            ChatStoredMessage(role: .user, content: "q3"),
        ]
        let messages = ChatScreenVM.requestMessages(for: conversation) { _ in nil }
        XCTAssertEqual(messages.map(\.role), [.user, .assistant, .tool, .assistant, .user, .user])
        XCTAssertEqual(messages[1].toolCalls, [ChatToolCall(id: "c1", name: "t", arguments: "{}")])
        XCTAssertEqual(messages[2].toolCallID, "c1")
        XCTAssertEqual(messages[2].content, "r1")
    }

    @MainActor
    func testToolLoopRunsToolsAndAnswers() async throws {
        let store = ChatStore(directory: directory)
        let defaults = try XCTUnwrap(UserDefaults(suiteName: "chat-tests-\(UUID().uuidString)"))
        let vm = ChatScreenVM(store: store, defaults: defaults)
        let fake = ScriptedChat(rounds: [
            [.content("Let me check."),
             .toolCall(ChatToolCallDelta(index: 0, id: "call_1", name: "web_search", arguments: #"{"query":"#)),
             .toolCall(ChatToolCallDelta(index: 0, arguments: #""omlx"}"#))],
            [.content("Found it.")],
        ])
        vm.makeClient = { _, _ in fake }
        vm.endpointOverride = AskAIEndpoint(remoteAddress: "127.0.0.1:9", apiKey: nil)
        let ran = ToolLog()
        vm.runTool = { call, webSearch in
            await ran.add("\(call.name) \(call.arguments) \(webSearch)")
            return ChatToolOutcome(content: #"{"ok":true,"results":[]}"#, failed: false)
        }
        let services = AppServices()
        vm.start(services: services)
        vm.setModel("test-model")
        vm.setWebSearch(true)
        vm.draft = "Search omlx"
        vm.send()

        let id = try XCTUnwrap(vm.selectedID)
        for _ in 0..<300 where vm.isStreaming(id) {
            try await Task.sleep(for: .milliseconds(10))
        }
        let messages = try XCTUnwrap(vm.selected?.messages)
        XCTAssertEqual(messages.map(\.role), [.user, .assistant, .tool, .assistant])
        XCTAssertEqual(messages[1].toolCalls?.first?.arguments, #"{"query":"omlx"}"#)
        XCTAssertEqual(messages[2].toolCallID, "call_1")
        XCTAssertEqual(messages[3].content, "Found it.")
        let calls = await ran.entries
        XCTAssertEqual(calls, [#"web_search {"query":"omlx"} true"#])

        // The second request carried the tool round and the tools.
        let bodies = fake.bodies
        XCTAssertEqual(bodies.count, 2)
        XCTAssertEqual(bodies.last?.messages.map(\.role), ["user", "assistant", "tool"])
        let extra = try XCTUnwrap(bodies.last?.extra)
        let fields = try XCTUnwrap(JSONSerialization.jsonObject(with: extra) as? [String: Any])
        XCTAssertNotNil(fields["tools"])
        withExtendedLifetime(services) {}
    }

    // MARK: - Editing

    func testRemovingTurn() {
        let q1 = ChatStoredMessage(role: .user, content: "q1")
        let call = ChatStoredMessage(role: .assistant, toolCalls: [ChatStoredToolCall(id: "c", name: "t", arguments: "{}")])
        let result = ChatStoredMessage(role: .tool, content: "r", toolCallID: "c")
        let a1 = ChatStoredMessage(role: .assistant, content: "a1")
        let q2 = ChatStoredMessage(role: .user, content: "q2")
        let a2 = ChatStoredMessage(role: .assistant, content: "a2")
        let all = [q1, call, result, a1, q2, a2]
        XCTAssertEqual(ChatScreenVM.removingTurn(of: q1.id, from: all).map(\.id), [q2.id, a2.id])
        XCTAssertEqual(ChatScreenVM.removingTurn(of: a1.id, from: all).map(\.id), [q1.id, q2.id, a2.id])
        XCTAssertEqual(ChatScreenVM.removingTurn(of: a2.id, from: all).map(\.id), [q1.id, call.id, result.id, a1.id, q2.id])
        XCTAssertEqual(ChatScreenVM.removingTurn(of: UUID(), from: all), all)
    }

    @MainActor
    func testEditTruncatesAndAnswersAgain() async throws {
        let store = ChatStore(directory: directory)
        let defaults = try XCTUnwrap(UserDefaults(suiteName: "chat-tests-\(UUID().uuidString)"))
        let vm = ChatScreenVM(store: store, defaults: defaults)
        let fake = ScriptedChat(rounds: [[.content("first")], [.content("second")], [.content("edited")]])
        vm.makeClient = { _, _ in fake }
        vm.endpointOverride = AskAIEndpoint(remoteAddress: "127.0.0.1:9", apiKey: nil)
        let services = AppServices()
        vm.start(services: services)
        vm.setModel("test-model")
        func wait() async throws {
            for _ in 0..<200 where vm.isStreaming(vm.selectedID) {
                try await Task.sleep(for: .milliseconds(10))
            }
        }
        vm.draft = "one"
        vm.send()
        try await wait()
        vm.draft = "two"
        vm.send()
        try await wait()
        let first = try XCTUnwrap(vm.selected?.messages.first)
        XCTAssertEqual(vm.selected?.messages.count, 4)

        vm.edit(first.id, to: "uno")
        try await wait()
        let messages = try XCTUnwrap(vm.selected?.messages)
        XCTAssertEqual(messages.map(\.content), ["uno", "edited"])
        XCTAssertEqual(vm.selected?.title, "uno")
        XCTAssertEqual(fake.bodies.last?.messages.map(\.content), ["uno"])

        vm.deleteMessage(messages[1].id)
        XCTAssertEqual(vm.selected?.messages.map(\.content), ["uno"])
        XCTAssertEqual(store.loadAll().first?.messages.count, 1)
        withExtendedLifetime(services) {}
    }

    // MARK: - Model picker and errors

    func testChatModelsLeaveOutDraftersAndNonChatModels() throws {
        let json = """
        [
          {"id": "Qwen3.8-27B", "loaded": false, "is_loading": false, "estimated_size": 1, "model_type": "llm",
           "settings": {"dflash_draft_model": "/hub/models--incoai--Qwen3.8-27B-DFlash2/snapshots/x"}},
          {"id": "incoai--Qwen3.8-27B-DFlash2", "loaded": false, "is_loading": false, "estimated_size": 1,
           "model_type": "llm", "config_model_type": "qwen3", "is_helper": true,
           "model_path": "/hub/models--incoai--Qwen3.8-27B-DFlash2/snapshots/x"},
          {"id": "Qwen3.5-0.8B", "loaded": false, "is_loading": false, "estimated_size": 1, "model_type": "vlm",
           "config_model_type": "qwen3_5", "is_helper": true},
          {"id": "gemma-assistant", "loaded": false, "is_loading": false, "estimated_size": 1, "model_type": "llm",
           "config_model_type": "gemma4_assistant", "is_helper": true},
          {"id": "hidden", "loaded": false, "is_loading": false, "estimated_size": 1, "model_type": "llm", "is_hidden": true},
          {"id": "embed", "loaded": false, "is_loading": false, "estimated_size": 1, "model_type": "embedding"},
          {"id": "whisper", "loaded": false, "is_loading": false, "estimated_size": 1, "model_type": "audio_stt"},
          {"id": "markitdown", "loaded": false, "is_loading": false, "estimated_size": 1, "virtual": true}
        ]
        """
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let models = try decoder.decode([ModelDTO].self, from: Data(json.utf8))
        // A model used only as a SpecPrefill draft is a full model and stays.
        XCTAssertEqual(ChatScreenVM.chatModels(in: models).map(\.id), ["Qwen3.8-27B", "Qwen3.5-0.8B"])
    }

    func testErrorSummary() {
        let list = (0..<81).map { "layers.\($0).weight" }.joined(separator: ",\n")
        let error = "Model 'incoai--Qwen3.8-27B-DFlash2' failed to load: Received 81 parameters not in model: \n"
            + list + ".. Reload models after fixing the files to retry."
        let short = ChatErrorText.summary(error)
        XCTAssertEqual(short.summary,
                       "Model 'incoai--Qwen3.8-27B-DFlash2' failed to load: Received 81 parameters not in model")
        XCTAssertTrue(short.isTruncated)

        // The same list on one line is cut at the last part that fits.
        let oneLine = ChatErrorText.summary(error.replacingOccurrences(of: "\n", with: " "))
        XCTAssertEqual(oneLine.summary, short.summary)

        XCTAssertEqual(ChatErrorText.summary("HTTP 500: boom").summary, "HTTP 500: boom")
        XCTAssertFalse(ChatErrorText.summary("  HTTP 500: boom\n").isTruncated)
        let long = String(repeating: "word ", count: 80)
        XCTAssertTrue(ChatErrorText.summary(long).summary.hasSuffix("…"))
    }

    // MARK: - Export and import

    func testWebExportShapeAndImportRoundTrip() throws {
        let store = ChatStore(directory: directory)
        let image = try store.saveImage(Data([0xFF, 0xD8, 0xFF]))
        var chat = ChatConversation(title: "Trip", model: "m", systemPrompt: "sys")
        var sampling = ChatSampling()
        sampling.temperature = 0.5
        chat.sampling = sampling
        chat.messages = [
            ChatStoredMessage(role: .user, content: "look", images: [image]),
            ChatStoredMessage(role: .assistant, content: "<think>hm</think>", model: "m",
                              toolCalls: [ChatStoredToolCall(id: "c1", name: "web_search", arguments: #"{"query":"x"}"#)]),
            ChatStoredMessage(role: .tool, content: "result", toolCallID: "c1"),
            ChatStoredMessage(role: .assistant, content: "done", model: "m"),
        ]
        let data = try ChatExport.webJSON([chat])
        let entries = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [[String: Any]])
        let entry = try XCTUnwrap(entries.first)
        XCTAssertEqual(Set(entry.keys), ["id", "title", "manualTitle", "pinned", "messages", "model",
                                         "systemPrompt", "activeProfile", "modelSettings", "updatedAt"])
        XCTAssertEqual(entry["id"] as? String, chat.id.uuidString)
        XCTAssertEqual((entry["modelSettings"] as? [String: Any])?["temperature"] as? Double, 0.5)
        let messages = try XCTUnwrap(entry["messages"] as? [[String: Any]])
        // Image data stays out, like the web chat's own export.
        let parts = try XCTUnwrap(messages[0]["content"] as? [[String: Any]])
        XCTAssertEqual(parts.map { $0["type"] as? String }, ["text", "image_url"])
        XCTAssertEqual((parts[1]["image_url"] as? [String: String])?["url"], "")
        XCTAssertEqual(messages[1]["reasoning_content"] as? String, "hm")
        XCTAssertEqual(messages[1]["_toolRound"] as? Bool, true)
        let calls = try XCTUnwrap(messages[1]["tool_calls"] as? [[String: Any]])
        XCTAssertEqual((calls[0]["function"] as? [String: Any])?["name"] as? String, "web_search")
        XCTAssertEqual(messages[2]["tool_call_id"] as? String, "c1")

        let imported = try ChatExport.importWebJSON(data) { _ in nil }
        let back = try XCTUnwrap(imported.first)
        XCTAssertEqual(back.id, chat.id)
        XCTAssertNil(back.webID)
        XCTAssertEqual(back.sampling, sampling)
        XCTAssertEqual(back.messages.map(\.role), [.user, .assistant, .tool, .assistant])
        XCTAssertEqual(back.messages[1].toolCalls, chat.messages[1].toolCalls)
        XCTAssertEqual(back.messages[1].reasoning, "hm")
        XCTAssertEqual(back.messages[3].content, "done")

        // A web chat id that is no UUID is kept for merging later imports.
        let web = Data(#"[{"id":"chat_17","title":"","messages":[{"role":"user","content":"hello web"}],"updatedAt":"2026-01-02T03:04:05.000Z"}]"#.utf8)
        let fromWeb = try XCTUnwrap(ChatExport.importWebJSON(web) { _ in nil }.first)
        XCTAssertEqual(fromWeb.webID, "chat_17")
        XCTAssertEqual(fromWeb.title, "hello web")
        XCTAssertThrowsError(try ChatExport.importWebJSON(Data("{}".utf8)) { _ in nil })

        let markdown = ChatExport.markdown(chat)
        XCTAssertTrue(markdown.hasPrefix("# Trip\n"))
        XCTAssertTrue(markdown.contains("**Tool:** `web_search`"))
        XCTAssertTrue(markdown.contains("done"))
    }

    func testTranscriptionBody() {
        let body = ChatTranscriber.body(audio: Data("RIFF".utf8), filename: "a.wav", model: "whisper", boundary: "B")
        let text = String(decoding: body, as: UTF8.self)
        XCTAssertTrue(text.contains("name=\"model\"\r\n\r\nwhisper\r\n"))
        XCTAssertTrue(text.contains("name=\"file\"; filename=\"a.wav\""))
        XCTAssertTrue(text.hasSuffix("--B--\r\n"))
    }
}

private struct FakeChat: ChatStreaming {
    let events: [ChatStreamEvent]

    func stream(_ body: ChatCompletionBody) -> AsyncThrowingStream<ChatStreamEvent, Error> {
        AsyncThrowingStream { continuation in
            events.forEach { continuation.yield($0) }
            continuation.finish()
        }
    }
}

/// Replies round by round and records each request body.
private final class ScriptedChat: ChatStreaming, @unchecked Sendable {
    private let lock = NSLock()
    private var rounds: [[ChatStreamEvent]]
    private var recorded: [ChatCompletionBody] = []

    init(rounds: [[ChatStreamEvent]]) { self.rounds = rounds }

    var bodies: [ChatCompletionBody] { lock.withLock { recorded } }

    func stream(_ body: ChatCompletionBody) -> AsyncThrowingStream<ChatStreamEvent, Error> {
        let events: [ChatStreamEvent] = lock.withLock {
            recorded.append(body)
            return rounds.isEmpty ? [] : rounds.removeFirst()
        }
        return AsyncThrowingStream { continuation in
            events.forEach { continuation.yield($0) }
            continuation.finish()
        }
    }
}

private actor ToolLog {
    var entries: [String] = []
    func add(_ entry: String) { entries.append(entry) }
}
