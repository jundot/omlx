// Requests and result summaries for the Endpoints screen: one small case per
// inference endpoint that is not a conversation.

import Foundation

enum EndpointTest: String, CaseIterable, Identifiable, Sendable {
    case embeddings, rerank, decisions, systemone
    case tokenize, detokenize, countTokens
    case speech, transcription, audioProcess

    var id: String { rawValue }

    var path: String {
        switch self {
        case .embeddings: return "/v1/embeddings"
        case .rerank: return "/v1/rerank"
        case .decisions: return "/v1/decisions"
        case .systemone: return "/v1/systemone"
        case .tokenize: return "/v1/tokenize"
        case .detokenize: return "/v1/detokenize"
        case .countTokens: return "/v1/messages/count_tokens"
        case .speech: return "/v1/audio/speech"
        case .transcription: return "/v1/audio/transcriptions"
        case .audioProcess: return "/v1/audio/process"
        }
    }

    /// Model types of `/admin/api/models` this endpoint can use.
    var modelTypes: Set<String> {
        switch self {
        case .embeddings: return ["embedding"]
        case .rerank: return ["reranker"]
        case .decisions, .systemone: return ["decision", "llm", "vlm"]
        case .tokenize, .detokenize, .countTokens: return ["llm", "vlm"]
        case .speech: return ["audio_tts"]
        case .transcription: return ["audio_stt"]
        case .audioProcess: return ["audio_sts"]
        }
    }

    var takesFile: Bool { self == .transcription || self == .audioProcess }
    var isDecision: Bool { self == .decisions || self == .systemone }
    /// Endpoints with a second text: the documents, or the question.
    var hasSecondText: Bool { self == .rerank || isDecision }
}

enum EndpointQuestion: String, CaseIterable, Sendable { case yesNo, choice, score }

struct EndpointInput: Equatable, Sendable {
    var text = ""
    /// Documents (one per line) or the question.
    var second = ""
    var question = EndpointQuestion.yesNo
    /// Options of a choice or levels of a score, comma separated.
    var options = ""
    var voice = ""
    var file: URL?
}

struct EndpointResult: Equatable, Sendable {
    var summary: String
    /// The response body, indented; empty when it is audio.
    var json = ""
    var audio: Data?
    var seconds: Double = 0
}

enum EndpointTestError: LocalizedError, Equatable {
    case needsText, needsFile, needsOptions, needsTokens

    var errorDescription: String? {
        switch self {
        case .needsText:
            return String(localized: "endpoints.error.text", defaultValue: "Fill in all text fields first.",
                          comment: "Endpoints screen error when a text field is empty")
        case .needsFile:
            return String(localized: "endpoints.error.file", defaultValue: "Choose an audio file first.",
                          comment: "Endpoints screen error when no audio file is chosen")
        case .needsOptions:
            return String(localized: "endpoints.error.options",
                          defaultValue: "Enter at least two options, separated by commas.",
                          comment: "Endpoints screen error when a choice or score question has too few options")
        case .needsTokens:
            return String(localized: "endpoints.error.tokens",
                          defaultValue: "Enter token IDs as numbers, separated by spaces or commas.",
                          comment: "Endpoints screen error when the token list for detokenize is not numeric")
        }
    }
}

struct EndpointTester: Sendable {
    let endpoint: AskAIEndpoint

    static func lines(_ text: String) -> [String] {
        split(text) { $0.isNewline }
    }

    private static func split(_ text: String, _ separator: (Character) -> Bool) -> [String] {
        text.split(whereSeparator: separator).map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty }
    }

    /// JSON body of every endpoint that does not take a file.
    static func body(_ test: EndpointTest, model: String, input: EndpointInput) throws -> [String: Any] {
        let text = input.text.trimmingCharacters(in: .whitespacesAndNewlines)
        let second = input.second.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty, !test.hasSecondText || !second.isEmpty else { throw EndpointTestError.needsText }
        var body: [String: Any] = ["model": model]
        switch test {
        case .embeddings:
            body["input"] = lines(text)
        case .rerank:
            body["query"] = text
            body["documents"] = lines(second)
        case .decisions, .systemone:
            let options = split(input.options) { $0 == "," }
            guard input.question == .yesNo || options.count >= 2 else { throw EndpointTestError.needsOptions }
            var question: [String: Any] = ["instructions": second]
            if test == .decisions {
                question["name"] = "answer"
                switch input.question {
                case .yesNo: question["type"] = "predicate"
                case .choice: question["type"] = "choice"; question["choices"] = options
                case .score: question["type"] = "score"; question["levels"] = options
                }
                body["input"] = text
                body["questions"] = [question]
            } else {
                switch input.question {
                case .yesNo: question["type"] = "noul"
                case .choice:
                    question["type"] = "choice"
                    question["criteria"] = Dictionary(options.map { ($0, NSNull()) }) { first, _ in first }
                case .score: question["type"] = "score"; question["criteria"] = options
                }
                body["state"] = text
                body["questions"] = ["answer": question]
            }
        case .tokenize:
            body["prompt"] = input.text
            body["return_token_strs"] = true
        case .detokenize:
            let parts = split(text) { $0 == "," || $0.isWhitespace || $0 == "[" || $0 == "]" }
            let tokens = parts.compactMap { Int($0) }
            guard !tokens.isEmpty, tokens.count == parts.count else { throw EndpointTestError.needsTokens }
            body["tokens"] = tokens
        case .countTokens:
            body["messages"] = [["role": "user", "content": text]]
        case .speech:
            body["input"] = text
            body["response_format"] = "wav"
            let voice = input.voice.trimmingCharacters(in: .whitespaces)
            if !voice.isEmpty { body["voice"] = voice }
        case .transcription, .audioProcess:
            throw EndpointTestError.needsFile
        }
        return body
    }

    func run(_ test: EndpointTest, model: String, input: EndpointInput) async throws -> EndpointResult {
        guard let url = endpoint.httpURL(path: test.path) else { throw OMLXClientError.invalidURL }
        var request = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 600)
        request.httpMethod = "POST"
        if test.takesFile {
            guard let file = input.file else { throw EndpointTestError.needsFile }
            let boundary = "omlx-\(UUID().uuidString)"
            request.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")
            request.httpBody = ChatTranscriber.body(audio: try Data(contentsOf: file),
                                                    filename: file.lastPathComponent,
                                                    model: model, boundary: boundary)
        } else {
            request.setValue("application/json", forHTTPHeaderField: "Content-Type")
            request.httpBody = try JSONSerialization.data(
                withJSONObject: Self.body(test, model: model, input: input))
        }
        let start = Date()
        let data = try await send(request)
        var result = Self.result(test, data: data, input: input)
        result.seconds = Date().timeIntervalSince(start)
        return result
    }

    /// Voices a TTS model names; empty when it has none.
    func voices(model: String) async -> [String] {
        guard let base = endpoint.httpURL(path: "/v1/audio/voices"),
              let data = try? await send(URLRequest(url: base.appending(
                queryItems: [URLQueryItem(name: "model", value: model)]))) else { return [] }
        return Self.object(data)["voices"] as? [String] ?? []
    }

    /// The macOS voice is no model on disk, so only `/v1/models` lists it.
    func offersMacOSVoice() async -> Bool {
        guard let url = endpoint.httpURL(path: "/v1/models"),
              let data = try? await send(URLRequest(url: url)) else { return false }
        let models = Self.object(data)["data"] as? [[String: Any]] ?? []
        return models.contains { $0["id"] as? String == Self.macOSVoice }
    }

    static let macOSVoice = "macos-say"

    private func send(_ request: URLRequest) async throws -> Data {
        var request = request
        if let apiKey = endpoint.apiKey, !apiKey.isEmpty {
            request.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")
        }
        let (data, response) = try await URLSession.shared.data(for: request)
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        guard status == 200 else {
            throw ChatStreamError.http(status: status, message: ChatStreamLine.errorMessage(fromBody: data))
        }
        // Slow requests get keepalive whitespace first, so an error can
        // still arrive with status 200.
        if let error = Self.object(data)["error"] as? [String: Any] {
            throw ChatStreamError.server(error["message"] as? String ?? "Unknown server error")
        }
        return data
    }

    private static func object(_ data: Data) -> [String: Any] {
        (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] ?? [:]
    }

    // MARK: Results

    static func result(_ test: EndpointTest, data: Data, input: EndpointInput) -> EndpointResult {
        if test == .speech || test == .audioProcess {
            let size = ByteCountFormatter.string(fromByteCount: Int64(data.count), countStyle: .file)
            return EndpointResult(summary: "WAV, \(size)", audio: data)
        }
        let object = object(data)
        let pretty = (try? JSONSerialization.data(withJSONObject: object,
                                                  options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]))
            .map { String(decoding: $0, as: UTF8.self) } ?? String(decoding: data, as: UTF8.self)
        return EndpointResult(summary: summary(test, object, input: input), json: pretty)
    }

    private static func summary(_ test: EndpointTest, _ object: [String: Any], input: EndpointInput) -> String {
        switch test {
        case .embeddings:
            let vectors = (object["data"] as? [[String: Any]] ?? []).compactMap { $0["embedding"] as? [Double] }
            var out = ["\(vectors.count) × \(vectors.first?.count ?? 0)"]
            for i in vectors.indices.dropFirst() {
                out.append(String(format: "cos(1, %d) = %.4f", i + 1, cosine(vectors[0], vectors[i])))
            }
            return out.joined(separator: "\n")
        case .rerank:
            let documents = lines(input.second)
            return (object["results"] as? [[String: Any]] ?? []).map { item in
                let index = item["index"] as? Int ?? 0
                let text = documents.indices.contains(index) ? documents[index] : ""
                return String(format: "%.4f  ", item["relevance_score"] as? Double ?? 0) + text
            }.joined(separator: "\n")
        case .decisions, .systemone:
            return flatten(object["answers"]).joined(separator: "\n")
        case .tokenize:
            let tokens = object["tokens"] as? [Int] ?? []
            return "\(tokens.count)\n" + tokens.map(String.init).joined(separator: " ")
        case .detokenize:
            return object["prompt"] as? String ?? ""
        case .countTokens:
            return "\(object["input_tokens"] as? Int ?? 0)"
        case .transcription:
            return (object["text"] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        case .speech, .audioProcess:
            return ""
        }
    }

    static func cosine(_ a: [Double], _ b: [Double]) -> Double {
        let dot = zip(a, b).reduce(0) { $0 + $1.0 * $1.1 }
        let norm = sqrt(a.reduce(0) { $0 + $1 * $1 }) * sqrt(b.reduce(0) { $0 + $1 * $1 })
        return norm > 0 ? dot / norm : 0
    }

    /// `path: value` for every value inside the answers of a decision.
    private static func flatten(_ value: Any?, _ path: String = "") -> [String] {
        if let object = value as? [String: Any] {
            return object.sorted { $0.key < $1.key }
                .flatMap { flatten($0.value, path.isEmpty ? $0.key : "\(path).\($0.key)") }
        }
        if let array = value as? [Any] {
            return array.enumerated().flatMap { flatten($0.element, "\(path)[\($0.offset)]") }
        }
        guard let value, !(value is NSNull) else { return [] }
        return ["\(path): \(value)"]
    }
}
