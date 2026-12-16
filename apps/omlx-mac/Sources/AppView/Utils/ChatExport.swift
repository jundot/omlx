// Export and import for the Chat screen. JSON uses the shape of the web
// chat's `omlx-chats.json` download (an array of chat entries with `id`,
// `title`, `messages`, `model`, `systemPrompt`, `modelSettings`,
// `updatedAt`), so a file moves between the app and the web chat in both
// directions. Like the web chat's own export, image data is left out and
// only the image slot is kept. Markdown is for reading one chat.

import Foundation

enum ChatExport {
    // MARK: - JSON (web chat format)

    static func webJSON(_ conversations: [ChatConversation]) throws -> Data {
        let entries = conversations.map(webEntry)
        return try JSONSerialization.data(withJSONObject: entries, options: [.prettyPrinted, .sortedKeys])
    }

    static func webEntry(_ conversation: ChatConversation) -> [String: Any] {
        var settings: Any = NSNull()
        if let sampling = conversation.sampling,
           let data = try? JSONEncoder().encode(sampling),
           let object = try? JSONSerialization.jsonObject(with: data) {
            settings = object
        }
        return [
            "id": conversation.webID ?? conversation.id.uuidString,
            "title": conversation.title,
            "manualTitle": false,
            "pinned": false,
            "messages": conversation.messages.compactMap(webMessage),
            "model": conversation.model,
            "systemPrompt": conversation.systemPrompt,
            "activeProfile": NSNull(),
            "modelSettings": settings,
            "updatedAt": iso8601.string(from: conversation.updatedAt),
        ]
    }

    private static func webMessage(_ message: ChatStoredMessage) -> [String: Any]? {
        var out: [String: Any] = ["id": message.id.uuidString, "role": message.role.rawValue]
        switch message.role {
        case .user:
            if message.images.isEmpty {
                out["content"] = message.content
            } else {
                var parts: [[String: Any]] = message.images.map { _ in
                    ["type": "image_url", "image_url": ["url": ""]]
                }
                if !message.content.isEmpty {
                    parts.insert(["type": "text", "text": message.content], at: 0)
                }
                out["content"] = parts
            }
        case .assistant:
            let split = message.split
            var content = split.answer
            if content.isEmpty, let error = message.error { content = error }
            out["content"] = content
            out["reasoning_content"] = split.reasoning.isEmpty ? NSNull() : split.reasoning
            if let model = message.model { out["model"] = model }
            if let calls = message.toolCalls, !calls.isEmpty {
                out["tool_calls"] = calls.map {
                    ["id": $0.id, "type": "function",
                     "function": ["name": $0.name, "arguments": $0.arguments]] as [String: Any]
                }
                out["_toolRound"] = true
                out["_ui"] = false
            }
        case .tool:
            out["content"] = message.content
            out["tool_call_id"] = message.toolCallID ?? ""
            out["_ui"] = false
        }
        return out
    }

    // MARK: - Import

    /// Chats in a web chat export. Entries without an id or a message list
    /// are skipped, like the web chat's import does. Images inside the file
    /// are saved through `saveImage`.
    static func importWebJSON(_ data: Data, saveImage: (Data) -> String?) throws -> [ChatConversation] {
        guard let entries = try JSONSerialization.jsonObject(with: data) as? [[String: Any]] else {
            throw ImportError.invalid
        }
        let chats = entries.compactMap { entry -> ChatConversation? in
            guard let id = entry["id"] as? String, !id.isEmpty,
                  let messages = entry["messages"] as? [[String: Any]] else { return nil }
            let updated = (entry["updatedAt"] as? String).flatMap(parseDate) ?? Date()
            var chat = ChatConversation(
                id: UUID(uuidString: id) ?? UUID(),
                title: entry["title"] as? String ?? "",
                model: entry["model"] as? String ?? "",
                systemPrompt: entry["systemPrompt"] as? String ?? "",
                createdAt: updated
            )
            chat.updatedAt = updated
            chat.webID = UUID(uuidString: id) == nil ? id : nil
            if let settings = entry["modelSettings"] as? [String: Any],
               let raw = try? JSONSerialization.data(withJSONObject: settings),
               let sampling = try? JSONDecoder().decode(ChatSampling.self, from: raw),
               !sampling.isDefault {
                chat.sampling = sampling
            }
            chat.messages = messages.compactMap { importMessage($0, saveImage: saveImage) }
            if chat.title.isEmpty {
                chat.title = ChatConversation.title(
                    from: chat.messages.first(where: { $0.role == .user })?.content ?? ""
                )
            }
            return chat
        }
        guard !chats.isEmpty else { throw ImportError.invalid }
        return chats
    }

    enum ImportError: LocalizedError {
        case invalid

        var errorDescription: String? {
            String(localized: "chat.error.import_invalid",
                   defaultValue: "The file is not a chat export.",
                   comment: "Error when an imported file holds no chats in the web chat export format")
        }
    }

    private static func importMessage(_ raw: [String: Any],
                                      saveImage: (Data) -> String?) -> ChatStoredMessage? {
        guard let roleName = raw["role"] as? String,
              let role = ChatStoredMessage.Role(rawValue: roleName) else { return nil }
        var text = ""
        var images: [String] = []
        if let string = raw["content"] as? String {
            text = string
        } else if let parts = raw["content"] as? [[String: Any]] {
            var texts: [String] = []
            for part in parts {
                switch part["type"] as? String {
                case "text":
                    if let t = part["text"] as? String { texts.append(t) }
                case "image_url":
                    let url = (part["image_url"] as? [String: Any])?["url"] as? String ?? ""
                    if let data = imageData(fromDataURL: url), let name = saveImage(data) {
                        images.append(name)
                    }
                default:
                    break
                }
            }
            text = texts.joined(separator: "\n")
        }
        let calls = (raw["tool_calls"] as? [[String: Any]])?.compactMap { call -> ChatStoredToolCall? in
            let function = call["function"] as? [String: Any]
            guard let name = function?["name"] as? String else { return nil }
            return ChatStoredToolCall(id: call["id"] as? String ?? UUID().uuidString,
                                      name: name,
                                      arguments: function?["arguments"] as? String ?? "{}")
        }
        let id = (raw["id"] as? String).flatMap(UUID.init(uuidString:)) ?? UUID()
        return ChatStoredMessage(
            id: id,
            role: role,
            content: text,
            reasoning: raw["reasoning_content"] as? String ?? "",
            images: images,
            model: raw["model"] as? String,
            toolCalls: (calls?.isEmpty ?? true) ? nil : calls,
            toolCallID: raw["tool_call_id"] as? String
        )
    }

    private static func imageData(fromDataURL url: String) -> Data? {
        guard url.hasPrefix("data:"), let comma = url.firstIndex(of: ",") else { return nil }
        return Data(base64Encoded: String(url[url.index(after: comma)...]))
    }

    // MARK: - Markdown

    static func markdown(_ conversation: ChatConversation) -> String {
        var out = "# \(conversation.title)\n\n"
        var meta: [String] = []
        if !conversation.model.isEmpty { meta.append("Model: `\(conversation.model)`") }
        meta.append(DateFormatter.localizedString(from: conversation.updatedAt, dateStyle: .medium, timeStyle: .short))
        out += "_\(meta.joined(separator: " · "))_\n\n"
        let system = conversation.systemPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
        if !system.isEmpty {
            out += "> **System prompt:** \(system.replacingOccurrences(of: "\n", with: "\n> "))\n\n"
        }
        for message in conversation.messages {
            switch message.role {
            case .user:
                out += "## \(userHeading)\n\n"
                if !message.images.isEmpty { out += "_[\(message.images.count) image(s)]_\n\n" }
                out += "\(message.content)\n\n"
            case .assistant:
                let split = message.split
                if !message.isToolRound {
                    out += "## \(assistantHeading)"
                    if let model = message.model, !model.isEmpty { out += " (\(model))" }
                    out += "\n\n"
                }
                if !split.reasoning.isEmpty {
                    out += "<details><summary>Thinking</summary>\n\n\(split.reasoning)\n\n</details>\n\n"
                }
                if !split.answer.isEmpty { out += "\(split.answer)\n\n" }
                for call in message.toolCalls ?? [] {
                    out += "**Tool:** `\(call.name)` `\(call.arguments)`\n\n"
                }
                if let error = message.error { out += "> **Error:** \(error)\n\n" }
            case .tool:
                let preview = message.content.count > 600
                    ? String(message.content.prefix(600)) + "…" : message.content
                out += "<details><summary>Tool result</summary>\n\n```\n\(preview)\n```\n\n</details>\n\n"
            }
        }
        return out
    }

    private static var userHeading: String {
        String(localized: "chat.export.user", defaultValue: "You",
               comment: "Heading of a user message in a chat exported as Markdown")
    }

    private static var assistantHeading: String {
        String(localized: "chat.export.assistant", defaultValue: "Assistant",
               comment: "Heading of an answer in a chat exported as Markdown")
    }

    // MARK: - Dates

    nonisolated(unsafe) private static let iso8601: ISO8601DateFormatter = {
        let formatter = ISO8601DateFormatter()
        formatter.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        return formatter
    }()

    private static func parseDate(_ string: String) -> Date? {
        if let date = iso8601.date(from: string) { return date }
        let plain = ISO8601DateFormatter()
        return plain.date(from: string)
    }
}
