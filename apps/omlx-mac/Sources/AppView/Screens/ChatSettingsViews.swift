// Popovers of the Chat header: per-chat sampling settings (the web chat's
// model settings panel) and the tool switches (MCP servers and web search).

import SwiftUI

// MARK: - Sampling

struct ChatSamplingEditor: View {
    let initial: ChatSampling
    let model: ModelDTO?
    let onApply: (ChatSampling) -> Void
    let onClose: () -> Void

    @Environment(\.omlxTheme) private var theme
    @State private var temperature = ""
    @State private var topP = ""
    @State private var topK = ""
    @State private var minP = ""
    @State private var maxTokens = ""
    @State private var repetition = ""
    @State private var presence = ""
    @State private var thinking = ThinkingMode.auto
    @State private var budget = ""
    @State private var effort = ""
    @State private var error: String?

    enum ThinkingMode: Hashable { case auto, on, off, onLimit }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text(String(localized: "chat.sampling.title", defaultValue: "Settings for this chat",
                        comment: "Title of the Chat sampling settings popover"))
                .font(.omlxText(DesignTokens.FontSize.body, weight: .semibold))
            Text(String(localized: "chat.sampling.hint",
                        defaultValue: "Empty fields use the model's own settings.",
                        comment: "Hint in the Chat sampling settings popover"))
                .font(.omlxText(DesignTokens.FontSize.callout))
                .foregroundStyle(theme.textSecondary)

            Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 8) {
                field(String(localized: "chat.sampling.temperature", defaultValue: "Temperature",
                             comment: "Chat sampling field label"), $temperature, "0.7")
                field(String(localized: "chat.sampling.top_p", defaultValue: "Top P",
                             comment: "Chat sampling field label"), $topP, "0.95")
                field(String(localized: "chat.sampling.top_k", defaultValue: "Top K",
                             comment: "Chat sampling field label"), $topK, "20")
                field(String(localized: "chat.sampling.min_p", defaultValue: "Min P",
                             comment: "Chat sampling field label"), $minP, "0")
                field(String(localized: "chat.sampling.max_tokens", defaultValue: "Max Tokens",
                             comment: "Chat sampling field label"), $maxTokens, "4096")
                field(String(localized: "chat.sampling.repetition_penalty", defaultValue: "Repetition Penalty",
                             comment: "Chat sampling field label"), $repetition, "1.0")
                field(String(localized: "chat.sampling.presence_penalty", defaultValue: "Presence Penalty",
                             comment: "Chat sampling field label"), $presence, "0")
                if model?.thinkingForced != true {
                    GridRow {
                        label(String(localized: "chat.sampling.thinking", defaultValue: "Thinking",
                                     comment: "Chat sampling field label for the thinking switch"))
                        Picker(selection: $thinking) {
                            Text(String(localized: "chat.sampling.thinking.auto", defaultValue: "Model Default",
                                        comment: "Thinking option: leave it to the model")).tag(ThinkingMode.auto)
                            Text(String(localized: "chat.sampling.thinking.on", defaultValue: "On",
                                        comment: "Thinking option: on without limit")).tag(ThinkingMode.on)
                            Text(String(localized: "chat.sampling.thinking.on_limit", defaultValue: "On, with Limit",
                                        comment: "Thinking option: on with a token budget")).tag(ThinkingMode.onLimit)
                            Text(String(localized: "chat.sampling.thinking.off", defaultValue: "Off",
                                        comment: "Thinking option: off")).tag(ThinkingMode.off)
                        } label: { EmptyView() }
                        .labelsHidden()
                        .fixedSize()
                    }
                    if thinking == .onLimit {
                        field(String(localized: "chat.sampling.thinking_budget", defaultValue: "Thinking Budget",
                                     comment: "Chat sampling field label for the thinking token budget"),
                              $budget, "1024")
                    }
                }
                if let options = model?.reasoningEffortOptions, !options.isEmpty {
                    GridRow {
                        label(String(localized: "chat.sampling.reasoning_effort", defaultValue: "Reasoning Effort",
                                     comment: "Chat sampling field label"))
                        Picker(selection: $effort) {
                            Text(String(localized: "chat.sampling.thinking.auto", defaultValue: "Model Default",
                                        comment: "Thinking option: leave it to the model")).tag("")
                            ForEach(options, id: \.self) { Text($0).tag($0) }
                        } label: { EmptyView() }
                        .labelsHidden()
                        .fixedSize()
                    }
                }
            }

            if let error {
                Label(error, systemImage: "exclamationmark.triangle.fill")
                    .font(.omlxText(DesignTokens.FontSize.callout))
                    .foregroundStyle(theme.redDot)
                    .fixedSize(horizontal: false, vertical: true)
            }

            HStack {
                Button(String(localized: "chat.sampling.reset", defaultValue: "Use Model Defaults",
                              comment: "Button that clears every chat sampling override")) {
                    load(ChatSampling())
                    error = nil
                }
                .buttonStyle(.omlx(.normal, size: .small))
                Spacer()
                Button(String(localized: "common.cancel", defaultValue: "Cancel",
                              comment: "Generic cancel button"), action: onClose)
                    .buttonStyle(.omlx(.plain, size: .small))
                    .keyboardShortcut(.cancelAction)
                Button(String(localized: "chat.sampling.apply", defaultValue: "Apply",
                              comment: "Button that saves the chat sampling settings")) {
                    apply()
                }
                .buttonStyle(.omlx(.primary, size: .small))
                .keyboardShortcut(.defaultAction)
            }
        }
        .padding(14)
        .frame(width: 360)
        .onAppear { load(initial) }
    }

    private func label(_ text: String) -> some View {
        Text(text)
            .font(.omlxText(DesignTokens.FontSize.callout))
            .foregroundStyle(theme.textSecondary)
            .gridColumnAlignment(.trailing)
    }

    private func field(_ title: String, _ text: Binding<String>, _ placeholder: String) -> some View {
        GridRow {
            label(title)
            TextInput(text: text, placeholder: placeholder, mono: true, width: 120)
        }
    }

    private func load(_ s: ChatSampling) {
        temperature = s.temperature.map { "\($0)" } ?? ""
        topP = s.topP.map { "\($0)" } ?? ""
        topK = s.topK.map { "\($0)" } ?? ""
        minP = s.minP.map { "\($0)" } ?? ""
        maxTokens = s.maxTokens.map { "\($0)" } ?? ""
        repetition = s.repetitionPenalty.map { "\($0)" } ?? ""
        presence = s.presencePenalty.map { "\($0)" } ?? ""
        budget = s.thinkingBudgetTokens.map { "\($0)" } ?? ""
        effort = s.reasoningEffort ?? ""
        switch (s.enableThinking, s.thinkingBudgetEnabled == true) {
        case (false, _): thinking = .off
        case (_, true): thinking = .onLimit
        case (true, false): thinking = .on
        case (nil, false): thinking = .auto
        }
    }

    private func apply() {
        do {
            var s = ChatSampling()
            s.temperature = try SamplingValidator.temperature(temperature).get()
            s.topP = try SamplingValidator.topP(topP).get()
            s.topK = try SamplingValidator.topK(topK).get()
            s.minP = try SamplingValidator.minP(minP).get()
            s.repetitionPenalty = try SamplingValidator.penalty(
                repetition, name: String(localized: "chat.sampling.repetition_penalty",
                                         defaultValue: "Repetition Penalty", comment: "Chat sampling field label")
            ).get()
            s.presencePenalty = try SamplingValidator.penalty(
                presence, name: String(localized: "chat.sampling.presence_penalty",
                                       defaultValue: "Presence Penalty", comment: "Chat sampling field label")
            ).get()
            s.maxTokens = try Self.positiveInt(maxTokens, name: String(
                localized: "chat.sampling.max_tokens", defaultValue: "Max Tokens", comment: "Chat sampling field label"))
            switch thinking {
            case .auto: break
            case .on: s.enableThinking = true
            case .off: s.enableThinking = false
            case .onLimit:
                s.enableThinking = true
                s.thinkingBudgetEnabled = true
                s.thinkingBudgetTokens = try Self.positiveInt(budget, name: String(
                    localized: "chat.sampling.thinking_budget", defaultValue: "Thinking Budget",
                    comment: "Chat sampling field label for the thinking token budget")) ?? 1024
            }
            s.reasoningEffort = effort.isEmpty ? nil : effort
            error = nil
            onApply(s)
            onClose()
        } catch let failure as SamplingValidationError {
            error = failure.message
        } catch {
            self.error = error.localizedDescription
        }
    }

    nonisolated static func positiveInt(_ raw: String, name: String) throws -> Int? {
        let t = raw.trimmingCharacters(in: .whitespaces)
        if t.isEmpty { return nil }
        guard let v = Int(t), v > 0 else {
            throw SamplingValidationError(message: String(
                localized: "chat.sampling.positive_int",
                defaultValue: "\(name) must be a whole number above 0.",
                comment: "Validation error for a token count in the chat settings; the argument is the field name"))
        }
        return v
    }
}

// MARK: - Tools

struct ChatToolsPopover: View {
    @Bindable var vm: ChatScreenVM

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(String(localized: "chat.tools.title", defaultValue: "Tools for this chat",
                        comment: "Title of the Chat tools popover"))
                .font(.omlxText(DesignTokens.FontSize.body, weight: .semibold))

            Toggle(isOn: Binding(get: { vm.webSearchOn }, set: { vm.setWebSearch($0) })) {
                VStack(alignment: .leading, spacing: 2) {
                    Text(String(localized: "chat.tools.web_search", defaultValue: "Web Search",
                                comment: "Toggle that offers the built-in web search and page fetch tools"))
                    Text(String(localized: "chat.tools.web_search.hint",
                                defaultValue: "web_search and fetch_url, run by the server's search provider.",
                                comment: "Hint under the Chat web search toggle"))
                        .font(.omlxText(DesignTokens.FontSize.subheadline))
                        .foregroundStyle(theme.textSecondary)
                }
            }
            .toggleStyle(.switch)

            Divider()

            Toggle(isOn: Binding(get: { vm.mcpToolsOn }, set: { vm.setMCPTools($0) })) {
                VStack(alignment: .leading, spacing: 2) {
                    Text(String(localized: "chat.tools.mcp", defaultValue: "MCP Tools",
                                comment: "Toggle that offers the server's MCP tools in a chat"))
                    Text(vm.mcpTools.isEmpty
                         ? String(localized: "chat.tools.mcp.none",
                                  defaultValue: "The server has no MCP servers connected.",
                                  comment: "Hint when the server offers no MCP tools")
                         : String(localized: "chat.tools.mcp.count",
                                  defaultValue: "\(vm.mcpTools.count) tools from \(vm.mcpServers.count) servers",
                                  comment: "Hint with the number of MCP tools and servers"))
                        .font(.omlxText(DesignTokens.FontSize.subheadline))
                        .foregroundStyle(theme.textSecondary)
                }
            }
            .toggleStyle(.switch)
            .disabled(vm.mcpTools.isEmpty)

            if vm.mcpToolsOn && !vm.mcpTools.isEmpty {
                VStack(alignment: .leading, spacing: 4) {
                    ForEach(vm.mcpServers, id: \.self) { server in
                        let count = vm.mcpTools.filter { $0.server == server }.count
                        Toggle(isOn: Binding(get: { vm.isServerEnabled(server) },
                                             set: { vm.setServer(server, enabled: $0) })) {
                            HStack(spacing: 6) {
                                Text(server.isEmpty ? "—" : server)
                                    .font(.omlxMono(DesignTokens.FontSize.callout))
                                Text("\(count)")
                                    .font(.omlxText(DesignTokens.FontSize.subheadline))
                                    .foregroundStyle(theme.textTertiary)
                            }
                        }
                        .toggleStyle(.checkbox)
                    }
                }
                .padding(.leading, 4)
            }
        }
        .font(.omlxText(DesignTokens.FontSize.body))
        .padding(14)
        .frame(width: 320)
    }
}
