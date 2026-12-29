// Endpoints screen: tries the server's inference endpoints that are not a
// conversation (embeddings, reranking, decisions, tokens, audio) with one
// request and shows the result. Conversations are on the Chat screen.

import AVFoundation
import SwiftUI
import UniformTypeIdentifiers

@MainActor
@Observable
final class EndpointsScreenVM {
    var test = EndpointTest.embeddings
    /// Inputs, models and results are kept per endpoint.
    private var inputs: [EndpointTest: EndpointInput] = [:]
    private var chosen: [EndpointTest: String] = [:]
    private(set) var results: [EndpointTest: EndpointResult] = [:]
    private(set) var errors: [EndpointTest: String] = [:]
    private(set) var running: EndpointTest?
    private(set) var models: [ModelDTO] = []
    private(set) var macOSVoice = false
    private(set) var voices: [String] = []

    @ObservationIgnored private var task: Task<Void, Never>?
    @ObservationIgnored private var player: AVAudioPlayer?

    var input: EndpointInput {
        get { inputs[test] ?? Self.example(test) }
        set { inputs[test] = newValue }
    }

    var model: String {
        get {
            let options = modelOptions
            if let id = chosen[test], options.contains(id) { return id }
            return options.first ?? ""
        }
        set { chosen[test] = newValue }
    }

    /// Fitting models, specialised ones first, then loaded ones.
    var modelOptions: [String] {
        let types = test.modelTypes
        let chat = Set(ChatScreenVM.chatModels(in: models).map(\.id))
        let fitting = models.filter { model in
            guard let type = model.modelType, types.contains(type) else { return false }
            if type == "llm" || type == "vlm" { return chat.contains(model.id) }
            return model.virtual != true && model.isHidden != true
        }
        func rank(_ model: ModelDTO) -> Int { (model.modelType == "decision" ? 0 : 2) + (model.loaded ? 0 : 1) }
        let ids = (0..<4).flatMap { step in fitting.filter { rank($0) == step }.map(\.id) }
        return ids + (test == .speech && macOSVoice ? [EndpointTester.macOSVoice] : [])
    }

    func load(services: AppServices) async {
        if let list = try? await services.client.listModels().models { models = list }
        macOSVoice = await EndpointTester(endpoint: AskAIEndpoint(local: services.config)).offersMacOSVoice()
    }

    func loadVoices(services: AppServices) async {
        voices = []
        guard test == .speech, !model.isEmpty, model != EndpointTester.macOSVoice else { return }
        voices = await EndpointTester(endpoint: AskAIEndpoint(local: services.config)).voices(model: model)
    }

    func run(services: AppServices) {
        guard running == nil, !model.isEmpty else { return }
        let (test, model, input) = (test, model, input)
        let tester = EndpointTester(endpoint: AskAIEndpoint(local: services.config))
        running = test
        results[test] = nil
        errors[test] = nil
        player?.stop()
        task = Task {
            do {
                let result = try await tester.run(test, model: model, input: input)
                results[test] = result
                if test == .tokenize { prefillDetokenize(from: result) }
            } catch {
                if !Task.isCancelled { errors[test] = AskAIConversation.describe(error) }
            }
            running = nil
        }
    }

    func cancel() { task?.cancel() }

    /// Tokenize fills in Detokenize, so the way back takes one click.
    private func prefillDetokenize(from result: EndpointResult) {
        guard let tokens = result.summary.split(separator: "\n").last else { return }
        inputs[.detokenize] = EndpointInput(text: String(tokens))
    }

    func play(_ audio: Data) {
        do {
            player = try AVAudioPlayer(data: audio)
            player?.play()
        } catch {
            errors[test] = error.localizedDescription
        }
    }

    func save(_ audio: Data) {
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.wav]
        panel.nameFieldStringValue = "omlx-\(test.rawValue).wav"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do { try audio.write(to: url, options: .atomic) } catch { errors[test] = error.localizedDescription }
    }

    func chooseFile() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.audio]
        if panel.runModal() == .OK { input.file = panel.url }
    }

    static func example(_ test: EndpointTest) -> EndpointInput {
        let sentence = String(localized: "endpoints.example.sentence",
                              defaultValue: "The checkout fails for every customer since the last update.",
                              comment: "Example input text on the Endpoints screen")
        var input = EndpointInput()
        switch test {
        case .embeddings:
            input.text = String(localized: "endpoints.example.embeddings",
                                defaultValue: "The cat sleeps on the sofa.\nA kitten naps on the couch.\nThe stock market fell today.",
                                comment: "Example texts for embeddings, one per line: two similar sentences and an unrelated one")
        case .rerank:
            input.text = String(localized: "endpoints.example.query", defaultValue: "What is the capital of Austria?",
                                comment: "Example search query for reranking")
            input.second = String(localized: "endpoints.example.documents",
                                  defaultValue: "Bananas are rich in potassium.\nVienna is the capital of Austria.\nBerlin is the capital of Germany.",
                                  comment: "Example documents for reranking, one per line")
        case .decisions, .systemone:
            input.text = sentence
            input.second = String(localized: "endpoints.example.question", defaultValue: "Is this urgent?",
                                  comment: "Example yes/no question about the example text")
        case .detokenize, .transcription, .audioProcess:
            break
        case .tokenize, .countTokens, .speech:
            input.text = sentence
        }
        return input
    }
}

struct EndpointsScreen: View {
    @Bindable var vm: EndpointsScreenVM

    @Environment(AppServices.self) private var services
    @Environment(\.omlxTheme) private var theme

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            ScreenHeader(
                eyebrow: String(localized: "sidebar.endpoints", defaultValue: "Endpoints",
                                comment: "Sidebar row label / navigation title for the Endpoints section"),
                title: String(localized: "endpoints.title", defaultValue: "Try the server's endpoints",
                              comment: "Endpoints screen title"),
                subtitle: String(localized: "endpoints.subtitle",
                                 defaultValue: "Sends one request to the running server. The chat APIs are on the Chat screen.",
                                 comment: "Endpoints screen subtitle")
            )
            ListGroup {
                Row(label: Self.name(vm.test), sublabel: Self.hint(vm.test)) {
                    Popup(selection: $vm.test, width: .controlWide,
                          options: EndpointTest.allCases.map { ($0, $0.path) })
                }
                Row(label: String(localized: "endpoints.model", defaultValue: "Model",
                                  comment: "Endpoints screen model picker label"),
                    sublabel: vm.modelOptions.isEmpty ? noModel : nil) {
                    if !vm.modelOptions.isEmpty {
                        Popup(selection: $vm.model, width: .controlWide, options: vm.modelOptions.map { ($0, $0) })
                    }
                }
                inputRows
                Row(isLast: true) {
                    Spacer()
                    if vm.running == vm.test {
                        ProgressView().controlSize(.small)
                        Button(String(localized: "common.cancel", defaultValue: "Cancel",
                                      comment: "Generic cancel button")) { vm.cancel() }
                            .buttonStyle(.omlx(.normal, size: .small))
                    } else {
                        Button(String(localized: "endpoints.run", defaultValue: "Send Request",
                                      comment: "Button that sends the request on the Endpoints screen")) {
                            vm.run(services: services)
                        }
                        .buttonStyle(.omlx(.primary, size: .small))
                        .disabled(vm.model.isEmpty || vm.running != nil)
                    }
                }
            }
            MessageBanner(error: vm.errors[vm.test])
            if let result = vm.results[vm.test] { resultView(result) }
        }
        .task(id: services.serverState.isRunningLike) { await vm.load(services: services) }
        .task(id: "\(vm.test.rawValue) \(vm.model)") { await vm.loadVoices(services: services) }
    }

    // MARK: Input

    @ViewBuilder
    private var inputRows: some View {
        if vm.test.takesFile {
            Row(label: String(localized: "endpoints.file", defaultValue: "Audio File",
                              comment: "Endpoints screen label of the audio file"),
                sublabel: vm.input.file?.lastPathComponent) {
                Button(String(localized: "endpoints.file.choose", defaultValue: "Choose…",
                              comment: "Button that chooses an audio file on the Endpoints screen")) {
                    vm.chooseFile()
                }
                .buttonStyle(.omlx(.normal, size: .small))
            }
        } else {
            editor(Self.textLabel(vm.test), $vm.input.text)
        }
        if vm.test.hasSecondText {
            editor(vm.test == .rerank
                   ? String(localized: "endpoints.documents", defaultValue: "Documents, one per line",
                            comment: "Endpoints screen label of the documents to rerank")
                   : String(localized: "endpoints.question", defaultValue: "Question",
                            comment: "Endpoints screen label of the question about the text"),
                   $vm.input.second)
        }
        if vm.test.isDecision {
            Row(label: String(localized: "endpoints.answer", defaultValue: "Answer Type",
                              comment: "Endpoints screen label of the kind of answer a question wants")) {
                Segmented(selection: $vm.input.question, options: [
                    (.yesNo, String(localized: "endpoints.answer.yes_no", defaultValue: "Yes/No",
                                    comment: "Answer type: yes or no")),
                    (.choice, String(localized: "endpoints.answer.choice", defaultValue: "Choice",
                                     comment: "Answer type: one of several options")),
                    (.score, String(localized: "endpoints.answer.score", defaultValue: "Score",
                                    comment: "Answer type: a level on a scale")),
                ])
                .fixedSize()
            }
            if vm.input.question != .yesNo {
                Row(label: String(localized: "endpoints.options", defaultValue: "Options",
                                  comment: "Endpoints screen label of the comma separated answer options")) {
                    TextInput(text: $vm.input.options,
                              placeholder: String(localized: "endpoints.options.placeholder",
                                                  defaultValue: "low, medium, high",
                                                  comment: "Placeholder for comma separated answer options"),
                              width: .controlWide)
                }
            }
        }
        if vm.test == .speech {
            Row(label: String(localized: "endpoints.voice", defaultValue: "Voice",
                              comment: "Endpoints screen label of the speech voice"),
                sublabel: vm.voices.isEmpty ? nil : vm.voices.prefix(8).joined(separator: ", ")) {
                TextInput(text: $vm.input.voice,
                          placeholder: String(localized: "endpoints.voice.placeholder", defaultValue: "Automatic",
                                              comment: "Placeholder of the voice field when the model picks the voice"),
                          width: .controlMedium)
            }
        }
    }

    private func editor(_ label: String, _ text: Binding<String>) -> some View {
        FreeRow {
            VStack(alignment: .leading, spacing: 6) {
                Text(label).font(.omlxText(DesignTokens.FontSize.body, weight: .medium))
                TextEditor(text: text)
                    .font(.omlxText(DesignTokens.FontSize.body))
                    .scrollContentBackground(.hidden)
                    .padding(6)
                    .frame(height: 76)
                    .background(theme.inputBg)
                    .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                    .overlay(RoundedRectangle(cornerRadius: 6, style: .continuous)
                        .strokeBorder(theme.inputBorder, lineWidth: 0.5))
                    .accessibilityLabel(Text(label))
            }
        }
    }

    // MARK: Result

    @ViewBuilder
    private func resultView(_ result: EndpointResult) -> some View {
        SectionHeader(String(localized: "endpoints.result", defaultValue: "Result",
                             comment: "Endpoints screen section header of the result"),
                      subtitle: String(format: "%.2f s", result.seconds))
        ListGroup {
            FreeRow(isLast: result.json.isEmpty) {
                HStack(spacing: 10) {
                    block(result.summary)
                    if let audio = result.audio {
                        Button(String(localized: "endpoints.play", defaultValue: "Play",
                                      comment: "Button that plays the audio result")) { vm.play(audio) }
                        Button(String(localized: "endpoints.save", defaultValue: "Save…",
                                      comment: "Button that saves the audio result")) { vm.save(audio) }
                    }
                }
                .buttonStyle(.omlx(.normal, size: .small))
            }
            if !result.json.isEmpty {
                FreeRow(isLast: true) {
                    DisclosureGroup {
                        block(result.json.count > 20_000 ? result.json.prefix(20_000) + "\n…" : result.json)
                    } label: {
                        HStack {
                            Text(verbatim: "JSON")
                            CopyIconButton(value: result.json, helpText: String(
                                localized: "endpoints.copy", defaultValue: "Copy Response",
                                comment: "Button that copies the JSON response"))
                        }
                    }
                }
            }
        }
    }

    private func block(_ text: String) -> some View {
        ScrollView {
            Text(text)
                .font(.omlxMono(DesignTokens.FontSize.callout))
                .textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
        .frame(maxHeight: 220)
        .fixedSize(horizontal: false, vertical: true)
    }

    // MARK: Strings

    private var noModel: String {
        String(localized: "endpoints.model.none",
               defaultValue: "No suitable model is installed (\(vm.test.modelTypes.sorted().joined(separator: ", "))).",
               comment: "Shown when no model fits the endpoint; the argument lists the model types that would")
    }

    private static func name(_ test: EndpointTest) -> String {
        switch test {
        case .embeddings:
            return String(localized: "endpoints.name.embeddings", defaultValue: "Embeddings",
                          comment: "Endpoint name: turns texts into vectors")
        case .rerank:
            return String(localized: "endpoints.name.rerank", defaultValue: "Rerank",
                          comment: "Endpoint name: sorts documents by relevance")
        case .decisions:
            return String(localized: "endpoints.name.decisions", defaultValue: "Decisions",
                          comment: "Endpoint name: OpenAI Decisions API")
        case .systemone:
            return String(localized: "endpoints.name.systemone", defaultValue: "System One",
                          comment: "Endpoint name: TypeSafe System One API")
        case .tokenize:
            return String(localized: "endpoints.name.tokenize", defaultValue: "Tokenize",
                          comment: "Endpoint name: text to token IDs")
        case .detokenize:
            return String(localized: "endpoints.name.detokenize", defaultValue: "Detokenize",
                          comment: "Endpoint name: token IDs to text")
        case .countTokens:
            return String(localized: "endpoints.name.count_tokens", defaultValue: "Count Tokens",
                          comment: "Endpoint name: Anthropic token counting")
        case .speech:
            return String(localized: "endpoints.name.speech", defaultValue: "Speech",
                          comment: "Endpoint name: text to speech")
        case .transcription:
            return String(localized: "endpoints.name.transcription", defaultValue: "Transcription",
                          comment: "Endpoint name: speech to text")
        case .audioProcess:
            return String(localized: "endpoints.name.audio_process", defaultValue: "Audio Processing",
                          comment: "Endpoint name: speech enhancement and source separation")
        }
    }

    private static func hint(_ test: EndpointTest) -> String {
        switch test {
        case .embeddings:
            return String(localized: "endpoints.hint.embeddings",
                          defaultValue: "Turns each line into a vector and compares it with the first.",
                          comment: "What the embeddings endpoint does on the Endpoints screen")
        case .rerank:
            return String(localized: "endpoints.hint.rerank", defaultValue: "Sorts documents by how well they answer the query.",
                          comment: "What the rerank endpoint does")
        case .decisions, .systemone:
            return String(localized: "endpoints.hint.decisions",
                          defaultValue: "Answers a question about a text with probabilities.",
                          comment: "What the decisions and System One endpoints do")
        case .tokenize:
            return String(localized: "endpoints.hint.tokenize", defaultValue: "Shows the token IDs of a text.",
                          comment: "What the tokenize endpoint does")
        case .detokenize:
            return String(localized: "endpoints.hint.detokenize", defaultValue: "Turns token IDs back into text.",
                          comment: "What the detokenize endpoint does")
        case .countTokens:
            return String(localized: "endpoints.hint.count_tokens",
                          defaultValue: "Counts the tokens of a message, chat template included.",
                          comment: "What the Anthropic count_tokens endpoint does")
        case .speech:
            return String(localized: "endpoints.hint.speech", defaultValue: "Reads a text aloud.",
                          comment: "What the speech endpoint does")
        case .transcription:
            return String(localized: "endpoints.hint.transcription", defaultValue: "Writes down what is said in an audio file.",
                          comment: "What the transcription endpoint does")
        case .audioProcess:
            return String(localized: "endpoints.hint.audio_process",
                          defaultValue: "Cleans up or separates the sound of an audio file.",
                          comment: "What the audio processing endpoint does")
        }
    }

    private static func textLabel(_ test: EndpointTest) -> String {
        switch test {
        case .embeddings:
            return String(localized: "endpoints.texts", defaultValue: "Texts, one per line",
                          comment: "Endpoints screen label of the texts to embed")
        case .rerank:
            return String(localized: "endpoints.query", defaultValue: "Query",
                          comment: "Endpoints screen label of the search query")
        case .detokenize:
            return String(localized: "endpoints.tokens", defaultValue: "Token IDs",
                          comment: "Endpoints screen label of the token IDs")
        default:
            return String(localized: "endpoints.text", defaultValue: "Text",
                          comment: "Endpoints screen label of the input text")
        }
    }
}
