import XCTest
@testable import oMLX

final class ChatAPITests: XCTestCase {
    /// A chat body with a system prompt, an image, a tool round with two
    /// results, sampling fields and a thinking budget.
    private func chatBody() throws -> [String: Any] {
        let messages = [
            ChatMessage(role: .system, content: "Be brief."),
            ChatMessage(role: .user, content: "Look", imageURLs: ["data:image/jpeg;base64,QUJD"]),
            ChatMessage(role: .assistant, content: "", toolCalls: [
                ChatToolCall(id: "a", name: "web_search", arguments: #"{"query":"x"}"#),
                ChatToolCall(id: "b", name: "fetch_url", arguments: "{}"),
            ]),
            ChatMessage(role: .tool, content: "one", toolCallID: "a"),
            ChatMessage(role: .tool, content: "two", toolCallID: "b"),
        ]
        var body = ChatCompletionBody(model: "m", messages: messages, allowThinking: true)
        body.streamOptions = .init(includeUsage: true)
        body.extra = try JSONSerialization.data(withJSONObject: [
            "max_tokens": 99, "top_k": 5, "min_p": 0.1, "thinking_budget": 64, "reasoning_effort": "low",
            "chat_template_kwargs": ["enable_thinking": true],
            "tools": ChatTools.definitions(mcp: [], webSearch: true),
        ])
        return try XCTUnwrap(JSONSerialization.jsonObject(with: body.encoded()) as? [String: Any])
    }

    func testResponsesBody() throws {
        let out = ChatAPI.responses.body(from: try chatBody())
        XCTAssertEqual(out["instructions"] as? String, "Be brief.")
        XCTAssertEqual(out["max_output_tokens"] as? Int, 99)
        XCTAssertEqual(out["top_k"] as? Int, 5)
        XCTAssertEqual((out["reasoning"] as? [String: Any])?["effort"] as? String, "low")
        for key in ["messages", "max_tokens", "stream_options"] { XCTAssertNil(out[key], key) }
        let input = try XCTUnwrap(out["input"] as? [[String: Any]])
        XCTAssertEqual(input.map { $0["type"] as? String },
                       ["message", "function_call", "function_call", "function_call_output", "function_call_output"])
        let parts = try XCTUnwrap(input[0]["content"] as? [[String: Any]])
        XCTAssertTrue(parts.contains { $0["image_url"] as? String == "data:image/jpeg;base64,QUJD" })
        XCTAssertEqual(input[3]["call_id"] as? String, "a")
        XCTAssertEqual((out["tools"] as? [[String: Any]])?.first?["name"] as? String, "web_search")
    }

    func testMessagesBody() throws {
        let out = ChatAPI.messages.body(from: try chatBody())
        XCTAssertEqual(out["system"] as? String, "Be brief.")
        XCTAssertEqual(out["max_tokens"] as? Int, 99)
        XCTAssertNil(out["min_p"])
        let thinking = try XCTUnwrap(out["thinking"] as? [String: Any])
        XCTAssertEqual(thinking["type"] as? String, "enabled")
        XCTAssertEqual(thinking["budget_tokens"] as? Int, 64)
        let messages = try XCTUnwrap(out["messages"] as? [[String: Any]])
        XCTAssertEqual(messages.map { $0["role"] as? String }, ["user", "assistant", "user"])
        let user = try XCTUnwrap(messages[0]["content"] as? [[String: Any]])
        let source = try XCTUnwrap(user.first { $0["type"] as? String == "image" }?["source"] as? [String: Any])
        XCTAssertEqual(source["media_type"] as? String, "image/jpeg")
        XCTAssertEqual(source["data"] as? String, "QUJD")
        let calls = try XCTUnwrap(messages[1]["content"] as? [[String: Any]])
        XCTAssertEqual((calls[0]["input"] as? [String: Any])?["query"] as? String, "x")
        let results = try XCTUnwrap(messages[2]["content"] as? [[String: Any]])
        XCTAssertEqual(results.map { $0["tool_use_id"] as? String }, ["a", "b"])
        XCTAssertNotNil((out["tools"] as? [[String: Any]])?.first?["input_schema"])
    }

    func testMessagesNeedsMaxTokensAndCanTurnThinkingOff() {
        let out = ChatAPI.messages.body(from: [
            "messages": [["role": "user", "content": "Hi"]],
            "chat_template_kwargs": ["enable_thinking": false],
        ], maxTokens: 123)
        XCTAssertEqual(out["max_tokens"] as? Int, 123)
        XCTAssertEqual((out["thinking"] as? [String: Any])?["type"] as? String, "disabled")
    }

    func testCompletionsBodyIsPlainText() throws {
        let out = ChatAPI.completions.body(from: [
            "messages": [["role": "user", "content": "Once upon"], ["role": "assistant", "content": "a time"]],
            "tools": [["type": "function"]], "stream_options": ["include_usage": true], "min_p": 0.1,
        ])
        XCTAssertEqual(out["prompt"] as? String, "Once upon\n\na time")
        XCTAssertNil(out["messages"])
        XCTAssertNil(out["tools"])
        XCTAssertNotNil(out["stream_options"])
        XCTAssertEqual(out["min_p"] as? Double, 0.1)
    }

    private func events(_ api: ChatAPI, _ lines: [String]) throws -> [ChatStreamEvent] {
        var out: [ChatStreamEvent] = []
        for line in lines {
            let (events, isDone) = try api.parse(line)
            out += events
            if isDone { return out }
        }
        XCTFail("stream did not end")
        return out
    }

    func testResponsesStream() throws {
        let out = try events(.responses, [
            "event: response.created", ": keepalive",
            #"data: {"type":"response.created","response":{"error":null}}"#,
            #"data: {"type":"response.reasoning_summary_text.delta","delta":"hm"}"#,
            #"data: {"type":"response.output_text.delta","delta":"Hi"}"#,
            #"data: {"type":"response.output_item.added","output_index":2,"item":{"type":"function_call","call_id":"c","name":"f"}}"#,
            #"data: {"type":"response.function_call_arguments.delta","output_index":2,"delta":"{}"}"#,
            #"data: {"type":"response.completed","response":{"usage":{"input_tokens":3,"output_tokens":4}}}"#,
        ])
        XCTAssertEqual(out, [
            .reasoning("hm"), .content("Hi"),
            .toolCall(ChatToolCallDelta(index: 2, id: "c", name: "f", arguments: nil)),
            .toolCall(ChatToolCallDelta(index: 2, id: nil, name: nil, arguments: "{}")),
            .usage(ChatUsage(promptTokens: 3, completionTokens: 4)),
        ])
        XCTAssertThrowsError(try ChatAPI.responses.parse(
            #"data: {"type":"response.failed","response":{"error":{"message":"no"}}}"#))
    }

    func testMessagesStream() throws {
        let out = try events(.messages, [
            #"data: {"type":"message_start","message":{"usage":{"input_tokens":0}}}"#,
            #"data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"hm"}}"#,
            #"data: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Hi"}}"#,
            #"data: {"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"c","name":"f","input":{}}}"#,
            #"data: {"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{}"}}"#,
            #"data: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"input_tokens":3,"output_tokens":4}}"#,
            #"data: {"type":"message_stop"}"#,
        ])
        XCTAssertEqual(out, [
            .reasoning("hm"), .content("Hi"),
            .toolCall(ChatToolCallDelta(index: 2, id: "c", name: "f", arguments: nil)),
            .toolCall(ChatToolCallDelta(index: 2, id: nil, name: nil, arguments: "{}")),
            .usage(ChatUsage(promptTokens: 3, completionTokens: 4)),
        ])
        XCTAssertThrowsError(try ChatAPI.messages.parse(#"data: {"type":"error","error":{"message":"no"}}"#))
    }

    func testCompletionsStreamAndMeasuredTimings() throws {
        let out = try events(.completions, [
            #"data: {"choices":[{"index":0,"text":"Hi"}]}"#,
            #"data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":4,"time_to_first_token":0.5}}"#,
            "data: [DONE]",
        ])
        XCTAssertEqual(out, [.content("Hi"),
                             .usage(ChatUsage(promptTokens: 3, completionTokens: 4, timeToFirstToken: 0.5))])
        let start = Date(timeIntervalSince1970: 0)
        let timed = ChatAPIClient.timed(ChatUsage(completionTokens: 20), start: start,
                                        firstToken: start.addingTimeInterval(1), end: start.addingTimeInterval(3))
        XCTAssertEqual(timed.timeToFirstToken, 1)
        XCTAssertEqual(timed.generationTokensPerSecond, 10)
    }

    @MainActor
    func testChatUsesItsAPIAndOldChatsStillLoad() throws {
        let old = try JSONDecoder().decode(ChatConversation.self, from: JSONEncoder().encode(ChatConversation()))
        XCTAssertNil(old.api)

        let defaults = try XCTUnwrap(UserDefaults(suiteName: "chat-api-\(UUID().uuidString)"))
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let vm = ChatScreenVM(store: ChatStore(directory: directory), defaults: defaults)
        vm.endpointOverride = try XCTUnwrap(AskAIEndpoint(remoteAddress: "127.0.0.1:1", apiKey: nil))
        var urls: [URL] = []
        vm.makeClient = { url, _ in urls.append(url); return SilentChat() }
        vm.setModel("m")
        vm.setAPI(.messages)
        vm.draft = "Hi"
        vm.send()
        XCTAssertEqual(urls.map(\.path), ["/v1/messages"])
        XCTAssertEqual(vm.selected?.api, .messages)
        vm.newChat()
        XCTAssertEqual(vm.currentAPI, .chatCompletions)
        try? FileManager.default.removeItem(at: directory)
    }

    // MARK: - Endpoints screen

    func testEndpointBodies() throws {
        var input = EndpointInput(text: "a\n\n b ", second: "Urgent?")
        XCTAssertEqual(try EndpointTester.body(.embeddings, model: "m", input: input)["input"] as? [String], ["a", "b"])

        input.question = .choice
        XCTAssertThrowsError(try EndpointTester.body(.decisions, model: "m", input: input))
        input.options = "low, high"
        let decision = try EndpointTester.body(.decisions, model: "m", input: input)
        let question = try XCTUnwrap((decision["questions"] as? [[String: Any]])?.first)
        XCTAssertEqual(question["choices"] as? [String], ["low", "high"])
        let system = try EndpointTester.body(.systemone, model: "m", input: input)
        let named = try XCTUnwrap((system["questions"] as? [String: [String: Any]])?["answer"])
        XCTAssertEqual((named["criteria"] as? [String: Any])?.keys.sorted(), ["high", "low"])

        XCTAssertEqual(try EndpointTester.body(.detokenize, model: "m", input: .init(text: "[1, 2 3]"))["tokens"] as? [Int],
                       [1, 2, 3])
        XCTAssertThrowsError(try EndpointTester.body(.detokenize, model: "m", input: .init(text: "1 x")))
        XCTAssertThrowsError(try EndpointTester.body(.rerank, model: "m", input: .init(text: "q")))
    }

    func testEndpointResults() {
        let embeddings = EndpointTester.result(
            .embeddings, data: Data(#"{"data":[{"embedding":[1,0]},{"embedding":[1,0]},{"embedding":[0,1]}]}"#.utf8),
            input: .init())
        XCTAssertEqual(embeddings.summary, "3 × 2\ncos(1, 2) = 1.0000\ncos(1, 3) = 0.0000")
        let rerank = EndpointTester.result(
            .rerank, data: Data(#"{"results":[{"index":1,"relevance_score":0.9},{"index":0,"relevance_score":0.1}]}"#.utf8),
            input: .init(second: "a\nb"))
        XCTAssertEqual(rerank.summary, "0.9000  b\n0.1000  a")
        XCTAssertEqual(EndpointTester.result(.speech, data: Data([1, 2]), input: .init()).audio, Data([1, 2]))
    }
}

private struct SilentChat: ChatStreaming {
    func stream(_ body: ChatCompletionBody) -> AsyncThrowingStream<ChatStreamEvent, Error> {
        AsyncThrowingStream { $0.finish() }
    }
}
