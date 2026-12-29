// The other generation APIs of the server, usable from the Chat screen:
// /v1/responses, /v1/messages (Anthropic) and /v1/completions (raw prompt).
//
// The chat always builds a chat-completions body. ChatAPI rewrites that body
// for the chosen API, and reads its event stream back into the same
// ChatStreamEvents, so nothing else in the chat depends on the API.

import Foundation

enum ChatAPI: String, Codable, CaseIterable, Identifiable, Sendable {
    case chatCompletions, responses, messages, completions

    var id: String { rawValue }

    var path: String {
        switch self {
        case .chatCompletions: return "/v1/chat/completions"
        case .responses: return "/v1/responses"
        case .messages: return "/v1/messages"
        case .completions: return "/v1/completions"
        }
    }

    /// API names, the same in every language.
    var title: String {
        switch self {
        case .chatCompletions: return "Chat Completions"
        case .responses: return "Responses"
        case .messages: return "Messages"
        case .completions: return "Completions"
        }
    }

    /// /v1/completions takes plain text only.
    var takesImagesAndTools: Bool { self != .completions }

    /// Sent to /v1/messages, which requires `max_tokens`, when neither the
    /// chat nor the model sets a limit. Same number as the server's default.
    static let defaultMaxTokens = 32768

    // MARK: Request

    /// Rewrites a chat-completions body for this API.
    func body(from chat: [String: Any], maxTokens: Int = ChatAPI.defaultMaxTokens) -> [String: Any] {
        let messages = chat["messages"] as? [[String: Any]] ?? []
        var out = chat
        for key in ["messages", "stream_options", "tools", "reasoning_effort"] { out[key] = nil }
        let tools = (chat["tools"] as? [[String: Any]] ?? []).compactMap { $0["function"] as? [String: Any] }
        let effort = chat["reasoning_effort"]

        switch self {
        case .chatCompletions:
            return chat

        case .responses:
            // Other sampling fields keep their names; the server reads them as extras.
            out["max_tokens"] = nil
            out["max_output_tokens"] = chat["max_tokens"]
            out["store"] = false
            out["instructions"] = Self.systemText(messages)
            out["input"] = Self.responsesInput(messages)
            if let effort { out["reasoning"] = ["effort": effort] }
            if !tools.isEmpty {
                out["tools"] = tools.map { $0.merging(["type": "function"]) { _, new in new } }
            }

        case .messages:
            for key in ["min_p", "repetition_penalty", "presence_penalty", "thinking_budget",
                        "chat_template_kwargs"] { out[key] = nil }
            out["max_tokens"] = chat["max_tokens"] ?? maxTokens
            out["system"] = Self.systemText(messages)
            out["messages"] = Self.anthropicMessages(messages)
            let thinking = (chat["chat_template_kwargs"] as? [String: Any])?["enable_thinking"] as? Bool
            if thinking == false {
                out["thinking"] = ["type": "disabled"]
            } else if let budget = chat["thinking_budget"] {
                out["thinking"] = ["type": "enabled", "budget_tokens": budget]
            } else if thinking == true {
                out["thinking"] = ["type": "enabled"]
            }
            if let effort { out["output_config"] = ["effort": effort] }
            if !tools.isEmpty {
                out["tools"] = tools.map { tool in
                    ["name": tool["name"] ?? "", "description": tool["description"] ?? "",
                     "input_schema": tool["parameters"] ?? ["type": "object"]]
                }
            }

        case .completions:
            // No chat template and no roles: the model continues this text.
            out["chat_template_kwargs"] = nil
            out["stream_options"] = chat["stream_options"]
            out["prompt"] = messages.map { Self.text($0["content"]) }.filter { !$0.isEmpty }
                .joined(separator: "\n\n")
        }
        return out
    }

    private static func parts(_ content: Any?) -> [[String: Any]] {
        if let text = content as? String { return text.isEmpty ? [] : [["type": "text", "text": text]] }
        return content as? [[String: Any]] ?? []
    }

    private static func text(_ content: Any?) -> String {
        parts(content).compactMap { $0["text"] as? String }.joined(separator: "\n")
    }

    private static func imageURL(_ part: [String: Any]) -> String? {
        (part["image_url"] as? [String: Any])?["url"] as? String
    }

    private static func systemText(_ messages: [[String: Any]]) -> String? {
        let system = messages.filter { $0["role"] as? String == "system" }.map { text($0["content"]) }
        return system.isEmpty ? nil : system.joined(separator: "\n\n")
    }

    private static func toolCalls(_ message: [String: Any]) -> [(id: String, name: String, arguments: String)] {
        (message["tool_calls"] as? [[String: Any]] ?? []).map { call in
            let function = call["function"] as? [String: Any]
            return (call["id"] as? String ?? "", function?["name"] as? String ?? "",
                    function?["arguments"] as? String ?? "{}")
        }
    }

    private static func responsesInput(_ messages: [[String: Any]]) -> [[String: Any]] {
        var out: [[String: Any]] = []
        for message in messages {
            let role = message["role"] as? String ?? "user"
            switch role {
            case "system":
                continue
            case "tool":
                out.append(["type": "function_call_output", "call_id": message["tool_call_id"] ?? "",
                            "output": text(message["content"])])
            default:
                let content: [[String: Any]] = parts(message["content"]).compactMap { part in
                    if let url = imageURL(part) { return ["type": "input_image", "image_url": url] }
                    guard let text = part["text"] else { return nil }
                    return ["type": role == "assistant" ? "output_text" : "input_text", "text": text]
                }
                if !content.isEmpty { out.append(["type": "message", "role": role, "content": content]) }
                out += toolCalls(message).map {
                    ["type": "function_call", "call_id": $0.id, "name": $0.name, "arguments": $0.arguments]
                }
            }
        }
        return out
    }

    private static func anthropicMessages(_ messages: [[String: Any]]) -> [[String: Any]] {
        var out: [(role: String, blocks: [[String: Any]])] = []
        for message in messages {
            let role = message["role"] as? String ?? "user"
            var blocks: [[String: Any]]
            switch role {
            case "system":
                continue
            case "tool":
                blocks = [["type": "tool_result", "tool_use_id": message["tool_call_id"] ?? "",
                           "content": text(message["content"])]]
            default:
                blocks = parts(message["content"]).compactMap { part in
                    if let url = imageURL(part) { return imageBlock(url) }
                    return part["text"].map { ["type": "text", "text": $0] }
                }
                blocks += toolCalls(message).map { call in
                    let input = try? JSONSerialization.jsonObject(with: Data(call.arguments.utf8))
                    return ["type": "tool_use", "id": call.id, "name": call.name,
                            "input": input as? [String: Any] ?? [:]]
                }
            }
            guard !blocks.isEmpty else { continue }
            // All results of one tool round belong into a single user message.
            let target = role == "assistant" ? "assistant" : "user"
            if role == "tool", out.last?.role == "user" {
                out[out.count - 1].blocks += blocks
            } else {
                out.append((target, blocks))
            }
        }
        return out.map { ["role": $0.role, "content": $0.blocks] }
    }

    private static func imageBlock(_ url: String) -> [String: Any] {
        guard url.hasPrefix("data:"), let comma = url.firstIndex(of: ",") else {
            return ["type": "image", "source": ["type": "url", "url": url]]
        }
        let mime = url.dropFirst(5).prefix { $0 != ";" && $0 != "," }
        return ["type": "image", "source": ["type": "base64", "media_type": String(mime),
                                            "data": String(url[url.index(after: comma)...])]]
    }

    // MARK: Response

    /// One line of the event stream. `isDone` ends the stream; throws the
    /// error the server reports inside it.
    func parse(_ rawLine: String) throws -> (events: [ChatStreamEvent], isDone: Bool) {
        guard rawLine.hasPrefix("data:") else { return ([], false) }
        let payload = rawLine.dropFirst(5).trimmingCharacters(in: .whitespacesAndNewlines)
        if payload == "[DONE]" { return ([], true) }
        guard let event = try? JSONSerialization.jsonObject(with: Data(payload.utf8)) as? [String: Any] else {
            return ([], false)
        }
        let type = event["type"] as? String ?? ""
        let response = event["response"] as? [String: Any]
        if let error = (event["error"] ?? response?["error"]) as? [String: Any] {
            throw ChatStreamError.server(error["message"] as? String ?? "Unknown server error")
        }
        if type == "response.failed" { throw ChatStreamError.server("Unknown server error") }

        func tool(_ index: Any?, id: Any? = nil, name: Any? = nil, arguments: Any? = nil) -> ChatStreamEvent {
            .toolCall(ChatToolCallDelta(index: index as? Int ?? 0, id: id as? String,
                                        name: name as? String, arguments: arguments as? String))
        }
        let delta = event["delta"] as? [String: Any]

        switch type {
        // /v1/responses
        case "response.output_text.delta":
            return ([.content(event["delta"] as? String ?? "")], false)
        case "response.reasoning_summary_text.delta":
            return ([.reasoning(event["delta"] as? String ?? "")], false)
        case "response.output_item.added":
            guard let item = event["item"] as? [String: Any],
                  item["type"] as? String == "function_call" else { return ([], false) }
            return ([tool(event["output_index"], id: item["call_id"], name: item["name"])], false)
        case "response.function_call_arguments.delta":
            return ([tool(event["output_index"], arguments: event["delta"])], false)
        case "response.completed", "response.incomplete":
            return (Self.usage(response?["usage"]), true)

        // /v1/messages
        case "content_block_start":
            guard let block = event["content_block"] as? [String: Any],
                  block["type"] as? String == "tool_use" else { return ([], false) }
            return ([tool(event["index"], id: block["id"], name: block["name"])], false)
        case "content_block_delta":
            if let text = delta?["text"] as? String { return ([.content(text)], false) }
            if let text = delta?["thinking"] as? String { return ([.reasoning(text)], false) }
            if let json = delta?["partial_json"] { return ([tool(event["index"], arguments: json)], false) }
            return ([], false)
        case "message_delta":
            return (Self.usage(event["usage"]), false)
        case "message_stop":
            return ([], true)

        // /v1/completions, whose chunks have no type
        default:
            let choice = (event["choices"] as? [[String: Any]])?.first
            if let text = choice?["text"] as? String, !text.isEmpty { return ([.content(text)], false) }
            return (Self.usage(event["usage"]), false)
        }
    }

    private static func usage(_ value: Any?) -> [ChatStreamEvent] {
        guard let usage = value as? [String: Any] else { return [] }
        return [.usage(ChatUsage(
            promptTokens: (usage["prompt_tokens"] ?? usage["input_tokens"]) as? Int,
            completionTokens: (usage["completion_tokens"] ?? usage["output_tokens"]) as? Int,
            promptTokensPerSecond: usage["prompt_tokens_per_second"] as? Double,
            generationTokensPerSecond: usage["generation_tokens_per_second"] as? Double,
            timeToFirstToken: usage["time_to_first_token"] as? Double
        ))]
    }
}

/// Streams an answer from one of the other APIs.
struct ChatAPIClient: ChatStreaming {
    let api: ChatAPI
    let url: URL
    let apiKey: String?
    var maxTokens = ChatAPI.defaultMaxTokens

    func request(_ body: ChatCompletionBody) throws -> URLRequest {
        let chat = try JSONSerialization.jsonObject(with: body.encoded()) as? [String: Any] ?? [:]
        // Loading a model can take minutes before the headers arrive.
        var request = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 600)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue("text/event-stream", forHTTPHeaderField: "Accept")
        if let apiKey, !apiKey.isEmpty {
            request.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")
        }
        request.httpBody = try JSONSerialization.data(withJSONObject: api.body(from: chat, maxTokens: maxTokens))
        return request
    }

    func stream(_ body: ChatCompletionBody) -> AsyncThrowingStream<ChatStreamEvent, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    let start = Date()
                    var firstToken: Date?
                    let (bytes, response) = try await URLSession.shared.bytes(for: request(body))
                    let status = (response as? HTTPURLResponse)?.statusCode ?? 0
                    guard status == 200 else {
                        var data = Data()
                        for try await byte in bytes.prefix(8192) { data.append(byte) }
                        throw ChatStreamError.http(status: status,
                                                   message: ChatStreamLine.errorMessage(fromBody: data))
                    }
                    for try await line in bytes.lines {
                        let (events, isDone) = try api.parse(line)
                        for event in events {
                            switch event {
                            case .usage(let usage):
                                continuation.yield(.usage(Self.timed(usage, start: start, firstToken: firstToken)))
                                continue
                            // Tool calls arrive in one piece at the end, which says nothing about speed.
                            case .toolCall: break
                            case .content, .reasoning: firstToken = firstToken ?? Date()
                            }
                            continuation.yield(event)
                        }
                        if isDone { break }
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    /// Only the chat and text completion APIs report timings. For the others
    /// they are measured here.
    static func timed(_ usage: ChatUsage, start: Date, firstToken: Date?, end: Date = Date()) -> ChatUsage {
        guard usage.timeToFirstToken == nil, let firstToken else { return usage }
        let seconds = end.timeIntervalSince(firstToken)
        return ChatUsage(
            promptTokens: usage.promptTokens, completionTokens: usage.completionTokens,
            promptTokensPerSecond: usage.promptTokensPerSecond,
            generationTokensPerSecond: usage.generationTokensPerSecond
                ?? (seconds > 0 ? usage.completionTokens.map { Double($0) / seconds } : nil),
            timeToFirstToken: firstToken.timeIntervalSince(start)
        )
    }
}
