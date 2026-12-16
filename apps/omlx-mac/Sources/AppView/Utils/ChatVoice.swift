// Voice input for the Chat screen: records the microphone to a 16 kHz mono
// WAV file, then sends it to the server's `/v1/audio/transcriptions` (the
// endpoint the web chat uses for audio files) with a speech-to-text model,
// and the text goes into the prompt field.

import AVFoundation
import Foundation

@MainActor
final class ChatVoiceRecorder: NSObject {
    private var recorder: AVAudioRecorder?
    private(set) var fileURL: URL?

    var isRecording: Bool { recorder?.isRecording == true }

    /// Starts a new recording. Throws when the microphone cannot be opened.
    func start() throws {
        stop()
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("omlx-chat-voice-\(UUID().uuidString).wav")
        let settings: [String: Any] = [
            AVFormatIDKey: kAudioFormatLinearPCM,
            AVSampleRateKey: 16_000,
            AVNumberOfChannelsKey: 1,
            AVLinearPCMBitDepthKey: 16,
            AVLinearPCMIsFloatKey: false,
            AVLinearPCMIsBigEndianKey: false,
        ]
        let recorder = try AVAudioRecorder(url: url, settings: settings)
        guard recorder.record() else { throw ChatVoiceError.microphoneUnavailable }
        self.recorder = recorder
        fileURL = url
    }

    /// Stops and returns the recorded file, or nil when nothing was recorded.
    @discardableResult
    func stop() -> URL? {
        guard let recorder else { return nil }
        recorder.stop()
        self.recorder = nil
        return fileURL
    }

    func discard() {
        stop()
        if let fileURL { try? FileManager.default.removeItem(at: fileURL) }
        fileURL = nil
    }
}

enum ChatVoiceError: LocalizedError {
    case microphoneUnavailable
    case noSpeechModel
    case notAvailable

    var errorDescription: String? {
        switch self {
        case .microphoneUnavailable:
            return String(localized: "chat.voice.error.microphone",
                          defaultValue: "The microphone couldn't be opened. Allow oMLX in System Settings → Privacy & Security → Microphone.",
                          comment: "Error when voice input cannot use the microphone")
        case .noSpeechModel:
            return String(localized: "chat.voice.error.no_model",
                          defaultValue: "No speech-to-text model is installed. Download one (model type Audio STT, e.g. Whisper) to use voice input.",
                          comment: "Error when voice input is used but the server has no speech-to-text model")
        case .notAvailable:
            return String(localized: "chat.voice.error.not_available",
                          defaultValue: "The server can't transcribe audio.",
                          comment: "Error when the server's transcription endpoint is missing (HTTP 404)")
        }
    }
}

struct ChatTranscriber: Sendable {
    let endpoint: AskAIEndpoint

    /// Multipart body with the same fields the web chat sends, without `stream`.
    static func body(audio: Data, filename: String, model: String, boundary: String) -> Data {
        var body = Data()
        func field(_ name: String, _ value: String) {
            body.append(Data("--\(boundary)\r\nContent-Disposition: form-data; name=\"\(name)\"\r\n\r\n\(value)\r\n".utf8))
        }
        field("model", model)
        body.append(Data("--\(boundary)\r\nContent-Disposition: form-data; name=\"file\"; filename=\"\(filename)\"\r\nContent-Type: audio/wav\r\n\r\n".utf8))
        body.append(audio)
        body.append(Data("\r\n--\(boundary)--\r\n".utf8))
        return body
    }

    func transcribe(file: URL, model: String) async throws -> String {
        guard let url = endpoint.httpURL(path: "/v1/audio/transcriptions") else {
            throw OMLXClientError.invalidURL
        }
        let audio = try Data(contentsOf: file)
        let boundary = "omlx-\(UUID().uuidString)"
        var request = URLRequest(url: url, timeoutInterval: 300)
        request.httpMethod = "POST"
        request.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")
        if let apiKey = endpoint.apiKey, !apiKey.isEmpty {
            request.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")
        }
        request.httpBody = Self.body(audio: audio, filename: file.lastPathComponent, model: model,
                                     boundary: boundary)
        let (data, response) = try await URLSession.shared.data(for: request)
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        if status == 404 { throw ChatVoiceError.notAvailable }
        guard status == 200 else {
            throw ChatStreamError.http(status: status, message: ChatStreamLine.errorMessage(fromBody: data))
        }
        let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        return (object?["text"] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
    }
}
