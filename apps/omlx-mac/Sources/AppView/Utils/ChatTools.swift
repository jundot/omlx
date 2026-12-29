// Tools for the Chat screen, the same way the web chat (chat.html) offers
// them: MCP tools from `/v1/mcp/tools` run through `/v1/mcp/execute`, and
// with web search on, the built-in `web_search` and `fetch_url` tools run
// through `/v1/web/search` and `/v1/web/fetch` and win name collisions
// against MCP tools. Tool calls loop until the model answers in plain text.

import Foundation

/// One tool the server's MCP manager offers.
struct ChatMCPTool: Equatable, Sendable, Identifiable {
    let name: String
    let description: String
    /// MCP server the tool comes from; empty when the server does not say.
    let server: String
    /// JSON schema of the arguments, kept as raw JSON.
    let parameters: Data

    var id: String { name }

    /// Parses the `/v1/mcp/tools` response.
    static func parse(_ data: Data) -> [ChatMCPTool] {
        guard let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let tools = object["tools"] as? [[String: Any]] else { return [] }
        return tools.compactMap { tool in
            guard let name = tool["name"] as? String, !name.isEmpty else { return nil }
            let parameters = tool["parameters"] as? [String: Any] ?? ["type": "object", "properties": [:]]
            return ChatMCPTool(
                name: name,
                description: tool["description"] as? String ?? "",
                server: tool["server"] as? String ?? "",
                parameters: (try? JSONSerialization.data(withJSONObject: parameters)) ?? Data("{}".utf8)
            )
        }
    }
}

enum ChatTools {
    static let builtinWebRoutes = ["web_search": "/v1/web/search", "fetch_url": "/v1/web/fetch"]
    /// Same default limit as the web chat's "max tool rounds".
    static let maxToolRounds = 10

    /// OpenAI tool definitions for the request, as JSON objects. With web
    /// search on, the built-in web tools come first and replace MCP tools of
    /// the same name.
    static func definitions(mcp: [ChatMCPTool], webSearch: Bool) -> [[String: Any]] {
        var out: [[String: Any]] = []
        if webSearch {
            out += [AskAITool.webSearch, AskAITool.fetchURL].map(definition)
        }
        for tool in mcp where !(webSearch && builtinWebRoutes[tool.name] != nil) {
            let parameters = (try? JSONSerialization.jsonObject(with: tool.parameters))
                ?? ["type": "object", "properties": [String: Any]()]
            out.append([
                "type": "function",
                "function": [
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": parameters,
                ] as [String: Any],
            ])
        }
        return out
    }

    private static func definition(_ tool: ChatTool) -> [String: Any] {
        let properties = Dictionary(uniqueKeysWithValues: tool.arguments.map {
            ($0.name, ["type": "string", "description": $0.description])
        })
        return [
            "type": "function",
            "function": [
                "name": tool.name,
                "description": tool.description,
                "parameters": [
                    "type": "object",
                    "properties": properties,
                    "required": tool.arguments.map(\.name),
                ] as [String: Any],
            ] as [String: Any],
        ]
    }

    /// Splits an MCP result into text for the model. Image and other binary
    /// blocks are left out with a note, like the web chat does, so a large
    /// image does not fill the model's context.
    static func text(fromMCPContent content: Any?) -> String {
        let parts: [Any] = (content as? [Any]) ?? (content.map { [$0] } ?? [])
        var text: [String] = []
        var images = 0
        var blobs = 0
        for part in parts {
            if let block = part as? [String: Any],
               let mime = (block["mime_type"] ?? block["mimeType"]) as? String, !mime.isEmpty,
               let data = block["data"] as? String, !data.isEmpty {
                if mime.hasPrefix("image/") { images += 1 } else { blobs += 1 }
            } else if let string = part as? String {
                text.append(string)
            } else if !(part is NSNull),
                      let data = try? JSONSerialization.data(withJSONObject: part, options: [.fragmentsAllowed]) {
                text.append(String(decoding: data, as: UTF8.self))
            }
        }
        if blobs > 0 { text.insert("[\(blobs) binary attachment(s) omitted]", at: 0) }
        if images > 0 { text.insert("[\(images) image(s) returned by the tool, not shown to the model]", at: 0) }
        return text.joined(separator: "\n")
    }
}

/// Result of one tool call, as stored in the tool message.
struct ChatToolOutcome: Equatable, Sendable {
    var content: String
    var failed: Bool
}

/// Runs tool calls against the local server.
struct ChatToolExecutor: Sendable {
    let endpoint: AskAIEndpoint
    let webSearch: Bool

    private static let timeout: TimeInterval = 120

    private static let session: URLSession = {
        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = timeout
        cfg.urlCache = nil
        return URLSession(configuration: cfg)
    }()

    /// Arguments as parsed JSON; `{}` when the model sent none or broken JSON.
    static func arguments(_ json: String) -> [String: Any] {
        (try? JSONSerialization.jsonObject(with: Data(json.utf8))) as? [String: Any] ?? [:]
    }

    /// Built-in web route for the call, or nil for an MCP tool.
    func webRoute(for name: String) -> String? {
        webSearch ? ChatTools.builtinWebRoutes[name] : nil
    }

    func run(_ call: ChatToolCall) async -> ChatToolOutcome {
        let args = Self.arguments(call.arguments)
        let route = webRoute(for: call.name)
        guard let url = endpoint.httpURL(path: route ?? "/v1/mcp/execute") else {
            return ChatToolOutcome(content: "Error: invalid server address", failed: true)
        }
        let body: [String: Any] = route != nil ? args : ["tool_name": call.name, "arguments": args]
        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        if let apiKey = endpoint.apiKey, !apiKey.isEmpty {
            request.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")
        }
        request.httpBody = try? JSONSerialization.data(withJSONObject: body)
        do {
            let (data, response) = try await Self.session.data(for: request)
            let status = (response as? HTTPURLResponse)?.statusCode ?? 0
            guard status == 200 else {
                return ChatToolOutcome(content: "Error: HTTP \(status)", failed: true)
            }
            if route != nil {
                // /v1/web endpoints return the whole payload with an `ok` flag.
                let payload = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
                return ChatToolOutcome(content: String(decoding: data, as: UTF8.self),
                                       failed: payload?["ok"] as? Bool != true)
            }
            let payload = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
            let failed = payload?["is_error"] as? Bool == true
            var text = ChatTools.text(fromMCPContent: payload?["content"] ?? payload)
            if text.isEmpty, failed, let message = payload?["error_message"] as? String {
                text = "Error: \(message)"
            }
            return ChatToolOutcome(content: text, failed: failed)
        } catch is CancellationError {
            return ChatToolOutcome(content: "Error: cancelled", failed: true)
        } catch {
            return ChatToolOutcome(content: "Error: \(error.localizedDescription)", failed: true)
        }
    }
}

/// Source card for a built-in web tool result, parsed from the stored JSON.
struct ChatWebCard: Equatable, Sendable {
    struct Result: Equatable, Sendable, Identifiable {
        let title: String
        let url: URL
        var id: URL { url }
    }

    let tool: String
    let ok: Bool
    let query: String
    let url: URL?
    let results: [Result]
    let error: String

    /// Nil for a tool that is not a built-in web tool.
    static func make(tool: String, arguments: String, content: String) -> ChatWebCard? {
        guard ChatTools.builtinWebRoutes[tool] != nil else { return nil }
        let args = ChatToolExecutor.arguments(arguments)
        let payload = (try? JSONSerialization.jsonObject(with: Data(content.utf8))) as? [String: Any]
        let ok = payload?["ok"] as? Bool == true
        let results: [Result] = ok && tool == "web_search"
            ? ((payload?["results"] as? [[String: Any]]) ?? []).compactMap { item in
                guard let url = safeURL(item["url"]) else { return nil }
                return Result(title: item["title"] as? String ?? url.absoluteString, url: url)
            }
            : []
        let errorMessage = (payload?["error"] as? [String: Any])?["message"] as? String
        return ChatWebCard(
            tool: tool,
            ok: ok,
            query: args["query"] as? String ?? "",
            url: safeURL(payload?["url"]) ?? safeURL(args["url"]),
            results: results,
            error: ok ? "" : (errorMessage ?? (content.hasPrefix("Error:") ? content : "failed"))
        )
    }

    /// Only http(s) URLs become links.
    private static func safeURL(_ value: Any?) -> URL? {
        guard let string = value as? String, let url = URL(string: string),
              let scheme = url.scheme?.lowercased(), scheme == "http" || scheme == "https" else { return nil }
        return url
    }
}
