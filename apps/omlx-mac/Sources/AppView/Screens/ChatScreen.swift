// Chat screen: a native chat with the models of the local oMLX server.
// Saved conversations on the left, the selected conversation on the right,
// with a model picker, Markdown answers that stream live, a collapsible
// thinking section, and a prompt field that takes images for vision models.
//
// State lives in ChatScreenVM (owned by AppServices), so an answer keeps
// streaming while another section is shown. The prompt field, Markdown
// theme, thinking section, attachment strip, and streaming client are the
// ones the Ask AI panel uses.

import AppKit
import MarkdownUI
import SwiftUI

struct ChatScreen: View {
    @Environment(AppServices.self) private var services
    @Environment(\.omlxTheme) private var theme

    var body: some View {
        let vm = services.chat
        let running = services.serverState.isRunningLike

        Group {
            if running {
                HStack(spacing: 0) {
                    ChatSidebar(vm: vm)
                        .frame(width: 230)
                    Rectangle()
                        .fill(theme.separator)
                        .frame(width: 0.5)
                    ChatConversationPane(vm: vm)
                }
            } else {
                offlineView
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(theme.windowBg)
        .toolbar {
            ToolbarItemGroup(placement: .primaryAction) {
                Button {
                    vm.newChat()
                } label: {
                    Label(ChatStrings.newChat, systemImage: "square.and.pencil")
                }
                .help(ChatStrings.newChat)
                .disabled(!running)

                Menu {
                    Button(String(localized: "chat.export.markdown", defaultValue: "Export Chat as Markdown…",
                                  comment: "Menu item that saves the shown chat as Markdown")) {
                        vm.exportMarkdown()
                    }
                    .disabled(vm.selected == nil)
                    Button(String(localized: "chat.export.json", defaultValue: "Export Chat as JSON…",
                                  comment: "Menu item that saves the shown chat in the web chat's JSON format")) {
                        vm.exportJSON(all: false)
                    }
                    .disabled(vm.selected == nil)
                    Button(String(localized: "chat.export.all_json", defaultValue: "Export All Chats as JSON…",
                                  comment: "Menu item that saves every chat in the web chat's JSON format")) {
                        vm.exportJSON(all: true)
                    }
                    .disabled(vm.conversations.isEmpty)
                    Divider()
                    Button(String(localized: "chat.import.json", defaultValue: "Import Chats…",
                                  comment: "Menu item that imports chats from a web chat JSON export")) {
                        vm.importJSON()
                    }
                } label: {
                    Label(String(localized: "chat.button.export", defaultValue: "Export and Import",
                                 comment: "Toolbar menu with chat export and import"),
                          systemImage: "square.and.arrow.up")
                }
                .help(String(localized: "chat.button.export", defaultValue: "Export and Import",
                             comment: "Toolbar menu with chat export and import"))
                .disabled(!running)

                Button {
                    openInBrowser()
                } label: {
                    Label(String(localized: "chat.button.open_browser",
                                 defaultValue: "Open in Browser",
                                 comment: "Toolbar button that opens the chat in the default web browser"),
                          systemImage: "safari")
                }
                .help(String(localized: "chat.button.open_browser",
                             defaultValue: "Open in Browser",
                             comment: "Toolbar button that opens the chat in the default web browser"))
                .disabled(!running)
            }
        }
        .onAppear { vm.start(services: services) }
        .task(id: running) {
            vm.start(services: services)
            if running { await vm.loadModels() }
        }
    }

    private var offlineView: some View {
        ContentUnavailableView {
            Label(String(localized: "chat.offline.title",
                         defaultValue: "Server is not running",
                         comment: "Title shown on the Chat screen while the oMLX server is stopped"),
                  systemImage: "bubble.left.and.bubble.right")
        } description: {
            Text(String(localized: "chat.offline.message",
                        defaultValue: "Start the server to chat with your models.",
                        comment: "Message shown on the Chat screen while the oMLX server is stopped"))
        } actions: {
            if case .starting = services.serverState {
                ProgressView().controlSize(.small)
            } else if services.hasServer {
                Button(String(localized: "chat.button.start_server",
                              defaultValue: "Start Server",
                              comment: "Button on the Chat screen that starts the oMLX server")) {
                    _ = try? services.startServer()
                }
                .buttonStyle(.omlx(.primary, size: .small))
            }
        }
    }

    private func openInBrowser() {
        let config = services.config
        guard let url = MenubarController.webAdminURL(
            host: AppConfig.connectableHost(for: config.host),
            port: config.port,
            apiKey: config.apiKey,
            redirect: "/admin/chat"
        ) else { return }
        NSWorkspace.shared.open(url)
    }
}

// MARK: - Strings

/// An error in the transcript: the first sentence, with the full text in a
/// scrollable "Details" box and a copy button when it says more.
struct ChatErrorView: View {
    let text: String
    var compact = false

    @Environment(\.omlxTheme) private var theme
    @State private var expanded = false

    var body: some View {
        let short = ChatErrorText.summary(text)
        VStack(alignment: .leading, spacing: 6) {
            Label(short.summary, systemImage: "exclamationmark.triangle.fill")
                .font(.omlxText(compact ? DesignTokens.FontSize.subheadline : DesignTokens.FontSize.callout))
                .foregroundStyle(theme.redDot)
                .textSelection(.enabled)
                .fixedSize(horizontal: false, vertical: true)
            if short.isTruncated {
                HStack(spacing: 8) {
                    Button {
                        withAnimation(.easeInOut(duration: 0.15)) { expanded.toggle() }
                    } label: {
                        Label(expanded ? ChatStrings.hideErrorDetails : ChatStrings.errorDetails,
                              systemImage: expanded ? "chevron.down" : "chevron.right")
                            .font(.omlxText(DesignTokens.FontSize.subheadline))
                            .foregroundStyle(theme.textSecondary)
                    }
                    .buttonStyle(.plain)
                    CopyIconButton(value: text, helpText: ChatStrings.copyError)
                }
                if expanded {
                    ScrollView {
                        Text(text)
                            .font(.omlxMono(DesignTokens.FontSize.subheadline))
                            .foregroundStyle(theme.text)
                            .textSelection(.enabled)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding(8)
                    }
                    .frame(maxHeight: 200)
                    .fixedSize(horizontal: false, vertical: true)
                    .background(theme.codeBg)
                    .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: 6, style: .continuous)
                            .strokeBorder(theme.separator)
                    )
                }
            }
        }
    }
}

enum ChatStrings {
    static var errorDetails: String {
        String(localized: "chat.error.details", defaultValue: "Details",
               comment: "Button that shows the full text of a long error in the chat transcript")
    }
    static var hideErrorDetails: String {
        String(localized: "chat.error.hide_details", defaultValue: "Hide Details",
               comment: "Button that hides the full text of a long error in the chat transcript")
    }
    static var copyError: String {
        String(localized: "chat.error.copy", defaultValue: "Copy error",
               comment: "Tooltip on the button that copies the full text of an error in the chat transcript")
    }
    static var newChat: String {
        String(localized: "chat.button.new_chat", defaultValue: "New Chat",
               comment: "Button that starts a new conversation on the Chat screen")
    }
    static var copyMessage: String {
        String(localized: "chat.message.copy", defaultValue: "Copy message",
               comment: "Tooltip on the button that copies one chat message")
    }
    static var regenerate: String {
        String(localized: "chat.message.regenerate", defaultValue: "Regenerate",
               comment: "Tooltip on the button that writes the last chat answer again")
    }
    static var editMessage: String {
        String(localized: "chat.message.edit", defaultValue: "Edit message",
               comment: "Tooltip on the button that edits a sent chat message")
    }
    static var deleteMessage: String {
        String(localized: "chat.message.delete", defaultValue: "Delete message",
               comment: "Tooltip on the button that deletes a chat message with its answer")
    }
}

// MARK: - Sidebar

private struct ChatSidebar: View {
    @Bindable var vm: ChatScreenVM

    @Environment(\.omlxTheme) private var theme
    @State private var renamingID: UUID?
    @State private var renameText = ""
    @State private var deletingID: UUID?

    var body: some View {
        VStack(spacing: 0) {
            Button {
                vm.newChat()
            } label: {
                Label(ChatStrings.newChat, systemImage: "square.and.pencil")
                    .frame(maxWidth: .infinity)
            }
            .buttonStyle(.omlx(.normal, size: .small))
            .padding(.horizontal, 12)
            .padding(.vertical, 10)

            if vm.conversations.isEmpty {
                Spacer()
                Text(String(localized: "chat.sidebar.empty", defaultValue: "No chats yet",
                            comment: "Shown in the chat list while there are no saved chats"))
                    .font(.omlxText(DesignTokens.FontSize.callout))
                    .foregroundStyle(theme.textTertiary)
                Spacer()
            } else {
                List(selection: Binding(get: { vm.selectedID }, set: { vm.select($0) })) {
                    ForEach(vm.conversations) { conversation in
                        row(conversation)
                            .tag(Optional(conversation.id))
                            .contextMenu {
                                Button(String(localized: "chat.menu.rename", defaultValue: "Rename…",
                                              comment: "Context menu item that renames a chat")) {
                                    renameText = conversation.title
                                    renamingID = conversation.id
                                }
                                Button(String(localized: "chat.menu.delete", defaultValue: "Delete",
                                              comment: "Context menu item that deletes a chat"),
                                       role: .destructive) {
                                    deletingID = conversation.id
                                }
                            }
                    }
                }
                .listStyle(.sidebar)
                .scrollContentBackground(.hidden)
            }
        }
        .alert(String(localized: "chat.rename.title", defaultValue: "Rename Chat",
                      comment: "Title of the alert that renames a chat"),
               isPresented: Binding(get: { renamingID != nil }, set: { if !$0 { renamingID = nil } })) {
            TextField(String(localized: "chat.rename.field", defaultValue: "Title",
                             comment: "Text field label in the alert that renames a chat"),
                      text: $renameText)
            Button(String(localized: "chat.rename.save", defaultValue: "Rename",
                          comment: "Button that confirms renaming a chat")) {
                if let renamingID { vm.rename(renamingID, to: renameText) }
                renamingID = nil
            }
            Button(String(localized: "common.cancel", defaultValue: "Cancel",
                          comment: "Generic cancel button"), role: .cancel) {
                renamingID = nil
            }
        }
        .confirmationDialog(
            String(localized: "chat.delete.title", defaultValue: "Delete this chat?",
                   comment: "Title of the confirmation before a chat is deleted"),
            isPresented: Binding(get: { deletingID != nil }, set: { if !$0 { deletingID = nil } })
        ) {
            Button(String(localized: "chat.menu.delete", defaultValue: "Delete",
                          comment: "Context menu item that deletes a chat"), role: .destructive) {
                if let deletingID { vm.delete(deletingID) }
                deletingID = nil
            }
        } message: {
            Text(String(localized: "chat.delete.message", defaultValue: "The chat and its images are removed. This can't be undone.",
                        comment: "Message of the confirmation before a chat is deleted"))
        }
    }

    private func row(_ conversation: ChatConversation) -> some View {
        HStack(spacing: 6) {
            VStack(alignment: .leading, spacing: 2) {
                Text(conversation.title)
                    .font(.omlxText(DesignTokens.FontSize.body))
                    .lineLimit(1)
                    .truncationMode(.tail)
                Text(conversation.updatedAt, format: .relative(presentation: .named))
                    .font(.omlxText(DesignTokens.FontSize.caption))
                    .foregroundStyle(theme.textTertiary)
                    .lineLimit(1)
            }
            Spacer(minLength: 0)
            if vm.isStreaming(conversation.id) {
                ProgressView().controlSize(.mini)
            }
        }
        .padding(.vertical, 2)
    }
}

// MARK: - Conversation

private struct ChatConversationPane: View {
    @Bindable var vm: ChatScreenVM

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        VStack(spacing: 0) {
            ChatHeader(vm: vm)
            Rectangle().fill(theme.separator).frame(height: 0.5)
            if let conversation = vm.selected, !conversation.messages.isEmpty {
                ChatTranscript(vm: vm, conversation: conversation)
            } else {
                emptyState
            }
            ChatComposer(vm: vm)
                .frame(maxWidth: ChatLayout.columnWidth)
                .padding(.horizontal, 20)
                .padding(.bottom, 16)
                .padding(.top, 8)
        }
    }

    private var emptyState: some View {
        VStack(spacing: 10) {
            Spacer()
            Image(systemName: "bubble.left.and.bubble.right")
                .font(.system(size: 34, weight: .light))
                .foregroundStyle(theme.textTertiary)
            Text(String(localized: "chat.empty.title", defaultValue: "Start a conversation",
                        comment: "Title on the Chat screen before the first message"))
                .font(.omlxDisplay(DesignTokens.FontSize.title2))
                .foregroundStyle(theme.text)
            if !vm.currentModel.isEmpty {
                Text(String(localized: "chat.empty.message",
                            defaultValue: "Messages go to \(vm.currentModel) on your oMLX server.",
                            comment: "Subtitle on the Chat screen before the first message; the argument is the model name"))
                    .font(.omlxText(DesignTokens.FontSize.callout))
                    .foregroundStyle(theme.textSecondary)
                    .multilineTextAlignment(.center)
            }
            Spacer()
        }
        .frame(maxWidth: .infinity)
        .padding(.horizontal, 24)
    }
}

private enum ChatLayout {
    /// Reading width of the transcript and the prompt field.
    static let columnWidth: CGFloat = 780
}

// MARK: - Header

private struct ChatHeader: View {
    @Bindable var vm: ChatScreenVM

    @Environment(\.omlxTheme) private var theme
    @State private var editingPrompt = false
    @State private var promptText = ""
    @State private var editingSampling = false
    @State private var showingTools = false

    var body: some View {
        HStack(spacing: 10) {
            modelPicker
            apiPicker
            Button {
                promptText = vm.current.systemPrompt
                editingPrompt = true
            } label: {
                Label(String(localized: "chat.system_prompt.button", defaultValue: "System Prompt",
                             comment: "Button that edits the system prompt of the current chat"),
                      systemImage: vm.current.systemPrompt.isEmpty ? "text.quote" : "text.quote.rtl")
                    .labelStyle(.iconOnly)
            }
            .buttonStyle(.omlx(vm.current.systemPrompt.isEmpty ? .plain : .normal, size: .small))
            .help(String(localized: "chat.system_prompt.button", defaultValue: "System Prompt",
                         comment: "Button that edits the system prompt of the current chat"))
            .popover(isPresented: $editingPrompt, arrowEdge: .bottom) {
                systemPromptEditor
            }
            Button {
                editingSampling = true
            } label: {
                Label(String(localized: "chat.sampling.button", defaultValue: "Sampling Settings",
                             comment: "Button that opens the sampling settings of the current chat"),
                      systemImage: "slider.horizontal.3")
                    .labelStyle(.iconOnly)
            }
            .buttonStyle(.omlx(vm.current.sampling == nil ? .plain : .normal, size: .small))
            .help(String(localized: "chat.sampling.button", defaultValue: "Sampling Settings",
                         comment: "Button that opens the sampling settings of the current chat"))
            .popover(isPresented: $editingSampling, arrowEdge: .bottom) {
                ChatSamplingEditor(initial: vm.current.sampling ?? ChatSampling(),
                                   model: vm.currentModelInfo,
                                   onApply: { vm.setSampling($0) },
                                   onClose: { editingSampling = false })
            }
            Button {
                vm.setWebSearch(!vm.webSearchOn)
            } label: {
                Label(String(localized: "chat.tools.web_search", defaultValue: "Web Search",
                             comment: "Toggle that offers the built-in web search and page fetch tools"),
                      systemImage: "globe")
                    .labelStyle(.iconOnly)
            }
            .buttonStyle(.omlx(vm.webSearchOn ? .normal : .plain, size: .small))
            .foregroundStyle(vm.webSearchOn ? theme.accent : theme.textSecondary)
            .disabled(!vm.currentAPI.takesImagesAndTools)
            .help(vm.webSearchOn
                  ? String(localized: "chat.tools.web_search.on", defaultValue: "Web search is on",
                           comment: "Tooltip on the Chat web search button while it is on")
                  : String(localized: "chat.tools.web_search.off", defaultValue: "Web search is off",
                           comment: "Tooltip on the Chat web search button while it is off"))
            Button {
                showingTools = true
            } label: {
                HStack(spacing: 4) {
                    Image(systemName: "wrench.and.screwdriver")
                    if vm.activeToolCount > 0 {
                        Text("\(vm.activeToolCount)")
                            .font(.omlxText(DesignTokens.FontSize.subheadline))
                    }
                }
            }
            .buttonStyle(.omlx(.plain, size: .small))
            .disabled(!vm.currentAPI.takesImagesAndTools)
            .help(String(localized: "chat.tools.title", defaultValue: "Tools for this chat",
                         comment: "Title of the Chat tools popover"))
            .popover(isPresented: $showingTools, arrowEdge: .bottom) {
                ChatToolsPopover(vm: vm)
            }
            Spacer(minLength: 8)
            if let title = vm.selected?.title {
                Text(title)
                    .font(.omlxText(DesignTokens.FontSize.callout, weight: .medium))
                    .foregroundStyle(theme.textSecondary)
                    .lineLimit(1)
                    .truncationMode(.tail)
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 8)
    }

    @ViewBuilder
    private var modelPicker: some View {
        let current = vm.currentModel
        let models = vm.chatModels
        let loaded = models.filter(\.loaded)
        let unloaded = models.filter { !$0.loaded }
        Picker(selection: Binding(get: { current }, set: { vm.setModel($0) })) {
            if current.isEmpty {
                Text(String(localized: "chat.model.placeholder", defaultValue: "Choose a model",
                            comment: "Model picker entry on the Chat screen when no model is chosen"))
                    .tag("")
            } else if !models.contains(where: { $0.id == current }) {
                Text(current).tag(current)
            }
            if !loaded.isEmpty {
                Section(String(localized: "chat.model.loaded", defaultValue: "Loaded",
                               comment: "Model picker section with models already in memory")) {
                    ForEach(loaded) { Text($0.id).tag($0.id) }
                }
            }
            if !unloaded.isEmpty {
                Section(String(localized: "chat.model.available", defaultValue: "Not Loaded",
                               comment: "Model picker section with models that load on first use")) {
                    ForEach(unloaded) { Text($0.id).tag($0.id) }
                }
            }
        } label: {
            EmptyView()
        }
        .labelsHidden()
        .pickerStyle(.menu)
        // Not fixedSize: that takes the width of the longest model name and
        // pushes the pane past the edge of a narrow window.
        .frame(minWidth: 120, maxWidth: 240)
        .disabled(vm.selectedIsStreaming)
        .help(vm.modelsUnavailable
              ? String(localized: "chat.model.unavailable", defaultValue: "The model list couldn't be loaded.",
                       comment: "Tooltip on the Chat model picker when the server model list failed to load")
              : String(localized: "chat.model.help", defaultValue: "Model for this chat",
                       comment: "Tooltip on the Chat model picker"))
    }

    private var apiPicker: some View {
        Picker(selection: Binding(get: { vm.currentAPI }, set: { vm.setAPI($0) })) {
            ForEach(ChatAPI.allCases) { Text(verbatim: $0.title).tag($0) }
        } label: {
            Text(String(localized: "chat.api.label", defaultValue: "Server API",
                        comment: "Accessibility label of the Chat picker for the server API"))
        }
        .labelsHidden()
        .pickerStyle(.menu)
        .frame(minWidth: 90, maxWidth: 150)
        .disabled(vm.selectedIsStreaming)
        .help(Self.apiHelp(vm.currentAPI))
    }

    /// Path and what the API leaves out, so a missing setting is no surprise.
    private static func apiHelp(_ api: ChatAPI) -> String {
        switch api {
        case .chatCompletions, .responses:
            return api.path
        case .messages:
            return String(localized: "chat.api.help.messages",
                          defaultValue: "\(api.path) (Anthropic). Min P and the penalties are not sent.",
                          comment: "Tooltip on the Chat API picker for the Anthropic Messages API; the argument is the path")
        case .completions:
            return String(localized: "chat.api.help.completions",
                          defaultValue: "\(api.path): the model continues the plain text, without chat template, images or tools.",
                          comment: "Tooltip on the Chat API picker for the text completion API; the argument is the path")
        }
    }

    private var systemPromptEditor: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(String(localized: "chat.system_prompt.title", defaultValue: "System prompt for this chat",
                        comment: "Title of the popover that edits a chat's system prompt"))
                .font(.omlxText(DesignTokens.FontSize.body, weight: .semibold))
            TextEditor(text: $promptText)
                .font(.omlxText(DesignTokens.FontSize.body))
                .scrollContentBackground(.hidden)
                .padding(6)
                .background(theme.inputBg)
                .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 6, style: .continuous)
                        .strokeBorder(theme.inputBorder, lineWidth: 0.5)
                )
                .frame(width: 380, height: 150)
            HStack {
                Spacer()
                Button(String(localized: "chat.system_prompt.done", defaultValue: "Done",
                              comment: "Button that closes the system prompt popover")) {
                    editingPrompt = false
                }
                .buttonStyle(.omlx(.primary, size: .small))
                .keyboardShortcut(.defaultAction)
            }
        }
        .padding(14)
        .onDisappear { vm.setSystemPrompt(promptText) }
    }
}

// MARK: - Transcript

private struct ChatTranscript: View {
    @Bindable var vm: ChatScreenVM
    let conversation: ChatConversation

    @State private var scrollPosition = ScrollPosition(edge: .bottom)
    /// Follows streamed text until the user scrolls up, then again once
    /// they scroll back to the bottom.
    @State private var followsBottom = true

    var body: some View {
        let streamingID = vm.streaming[conversation.id]
        let running = vm.runningTools[conversation.id] ?? []
        let isBusy = streamingID != nil
        let lastAnswerID = conversation.messages.last(where: { $0.role == .assistant })?.id
        let results = Dictionary(
            conversation.messages.filter { $0.role == .tool }.compactMap { m in m.toolCallID.map { ($0, m) } },
            uniquingKeysWith: { first, _ in first }
        )
        ScrollView {
            LazyVStack(alignment: .leading, spacing: 18) {
                ForEach(conversation.messages) { message in
                    switch message.role {
                    case .user:
                        UserMessageRow(vm: vm, message: message, canEdit: !isBusy)
                    case .assistant:
                        AssistantMessageRow(
                            message: message,
                            results: results,
                            runningTools: running,
                            isStreaming: message.id == streamingID,
                            canModify: !isBusy,
                            canRegenerate: message.id == lastAnswerID && !isBusy,
                            onRegenerate: { vm.regenerate() },
                            onDelete: { vm.deleteMessage(message.id) }
                        )
                    case .tool:
                        // Shown with the call it answers.
                        EmptyView()
                    }
                }
            }
            .frame(maxWidth: ChatLayout.columnWidth, alignment: .leading)
            .padding(.horizontal, 24)
            .padding(.vertical, 18)
            .frame(maxWidth: .infinity)
        }
        .scrollPosition($scrollPosition)
        .onScrollGeometryChange(for: ScrollGeometry.self) { $0 } action: { old, new in
            // Content or viewport size changed: growth, not a user scroll.
            if new.contentSize != old.contentSize || new.containerSize != old.containerSize {
                if followsBottom { scrollPosition.scrollTo(edge: .bottom) }
                return
            }
            if new.visibleRect.maxY >= new.contentSize.height - 24 {
                followsBottom = true
            } else if new.contentOffset.y < old.contentOffset.y - 0.5 {
                followsBottom = false
            }
        }
        .onChange(of: conversation.messages.count) {
            followsBottom = true
            scrollPosition.scrollTo(edge: .bottom)
        }
        .onChange(of: conversation.id, initial: true) {
            followsBottom = true
            scrollPosition.scrollTo(edge: .bottom)
        }
    }
}

/// Small icon button for message actions (copy, edit, delete, regenerate).
private struct MessageActionButton: View {
    let systemImage: String
    let help: String
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            Image(systemName: systemImage)
                .font(.system(size: 10.5, weight: .medium))
                .frame(width: 22, height: 22)
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .help(help)
        .accessibilityLabel(Text(help))
    }
}

private struct UserMessageRow: View {
    let vm: ChatScreenVM
    let message: ChatStoredMessage
    let canEdit: Bool

    @Environment(\.omlxTheme) private var theme
    @State private var hovering = false
    @State private var editing = false
    @State private var editText = ""

    var body: some View {
        HStack(alignment: .top, spacing: 6) {
            Spacer(minLength: 80)
            if !editing {
                HStack(spacing: 0) {
                    if canEdit {
                        MessageActionButton(systemImage: "pencil", help: ChatStrings.editMessage) {
                            editText = message.content
                            editing = true
                        }
                        MessageActionButton(systemImage: "trash", help: ChatStrings.deleteMessage) {
                            vm.deleteMessage(message.id)
                        }
                    }
                    if !message.content.isEmpty {
                        CopyIconButton(value: message.content, helpText: ChatStrings.copyMessage)
                    }
                }
                .foregroundStyle(theme.textTertiary)
                .opacity(hovering ? 1 : 0)
            }
            VStack(alignment: .trailing, spacing: 8) {
                if !message.images.isEmpty {
                    HStack(spacing: 6) {
                        ForEach(message.images, id: \.self) { name in
                            StoredImageThumbnail(vm: vm, name: name)
                        }
                    }
                }
                if editing {
                    editor
                } else if !message.content.isEmpty {
                    Text(message.content)
                        .font(.omlxText(DesignTokens.FontSize.body))
                        .foregroundStyle(theme.text)
                        .textSelection(.enabled)
                        .fixedSize(horizontal: false, vertical: true)
                        .padding(.horizontal, 12)
                        .padding(.vertical, 8)
                        .background(theme.accentSoft)
                        .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .trailing)
        .onHover { hovering = $0 }
    }

    private var editor: some View {
        VStack(alignment: .trailing, spacing: 8) {
            TextEditor(text: $editText)
                .font(.omlxText(DesignTokens.FontSize.body))
                .scrollContentBackground(.hidden)
                .padding(6)
                .frame(minWidth: 320, minHeight: 60, maxHeight: 220)
                .fixedSize(horizontal: false, vertical: true)
                .background(theme.inputBg)
                .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                        .strokeBorder(theme.inputBorderFocus, lineWidth: 1)
                )
            HStack(spacing: 8) {
                Text(String(localized: "chat.edit.hint",
                            defaultValue: "Later messages are replaced by a new answer.",
                            comment: "Hint under the editor of a sent chat message"))
                    .font(.omlxText(DesignTokens.FontSize.subheadline))
                    .foregroundStyle(theme.textTertiary)
                Button(String(localized: "common.cancel", defaultValue: "Cancel",
                              comment: "Generic cancel button")) {
                    editing = false
                }
                .buttonStyle(.omlx(.plain, size: .small))
                .keyboardShortcut(.cancelAction)
                Button(String(localized: "chat.edit.send", defaultValue: "Save and Send",
                              comment: "Button that saves an edited chat message and answers it again")) {
                    editing = false
                    vm.edit(message.id, to: editText)
                }
                .buttonStyle(.omlx(.primary, size: .small))
                .disabled(editText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                          && message.images.isEmpty)
            }
        }
    }
}

private struct StoredImageThumbnail: View {
    let vm: ChatScreenVM
    let name: String

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        Group {
            if let image = vm.thumbnail(name) {
                Image(nsImage: image)
                    .resizable()
                    .scaledToFill()
            } else {
                Image(systemName: "photo")
                    .foregroundStyle(theme.textTertiary)
            }
        }
        .frame(width: 96, height: 96)
        .background(theme.codeBg)
        .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .strokeBorder(theme.separator, lineWidth: 0.5)
        )
        .onTapGesture(count: 2) { NSWorkspace.shared.open(vm.imageURL(name)) }
    }
}

private struct AssistantMessageRow: View {
    let message: ChatStoredMessage
    /// Tool messages by the call id they answer.
    let results: [String: ChatStoredMessage]
    let runningTools: Set<String>
    let isStreaming: Bool
    let canModify: Bool
    let canRegenerate: Bool
    let onRegenerate: () -> Void
    let onDelete: () -> Void

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        let split = message.split
        let calls = message.toolCalls ?? []
        VStack(alignment: .leading, spacing: 8) {
            if !split.reasoning.isEmpty {
                ThinkingView(text: split.reasoning,
                             isThinking: isStreaming && (split.answer.isEmpty || split.isThinkingOpen))
            }

            if !split.answer.isEmpty {
                Markdown(split.answer)
                    .markdownTheme(.askAI)
                    .textSelection(.enabled)
            } else if isStreaming && split.reasoning.isEmpty && calls.isEmpty {
                ProgressView()
                    .controlSize(.small)
            }

            ForEach(calls, id: \.id) { call in
                ToolCallRow(call: call, result: results[call.id], isRunning: runningTools.contains(call.id))
            }

            if let error = message.error {
                ChatErrorView(text: error)
            }

            if !isStreaming && !message.isToolRound {
                HStack(spacing: 8) {
                    if let model = message.model, !model.isEmpty {
                        Text(model)
                            .lineLimit(1)
                            .truncationMode(.middle)
                    }
                    if message.wasStopped {
                        Text(String(localized: "chat.message.stopped", defaultValue: "Stopped",
                                    comment: "Marker under a chat answer that was stopped early"))
                    }
                    if !split.answer.isEmpty {
                        CopyIconButton(value: split.answer.trimmingCharacters(in: .whitespacesAndNewlines),
                                       helpText: ChatStrings.copyMessage)
                    }
                    if canRegenerate {
                        MessageActionButton(systemImage: "arrow.clockwise", help: ChatStrings.regenerate,
                                            action: onRegenerate)
                    }
                    if canModify {
                        MessageActionButton(systemImage: "trash", help: ChatStrings.deleteMessage,
                                            action: onDelete)
                    }
                    Spacer(minLength: 0)
                }
                .font(.omlxText(DesignTokens.FontSize.subheadline))
                .foregroundStyle(theme.textTertiary)

                if let parts = message.stats?.parts, !parts.isEmpty {
                    Text(parts.joined(separator: " · "))
                        .font(.omlxText(DesignTokens.FontSize.caption).monospacedDigit())
                        .foregroundStyle(theme.textTertiary)
                        .textSelection(.enabled)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

/// One tool call with its result: a source card for the built-in web
/// tools, otherwise a collapsible row with arguments and result text.
private struct ToolCallRow: View {
    let call: ChatStoredToolCall
    let result: ChatStoredMessage?
    let isRunning: Bool

    @Environment(\.omlxTheme) private var theme
    @State private var expanded = false

    var body: some View {
        if let result, let card = ChatWebCard.make(tool: call.name, arguments: call.arguments,
                                                   content: result.content) {
            WebCardView(card: card)
        } else {
            DisclosureGroup(isExpanded: $expanded) {
                VStack(alignment: .leading, spacing: 6) {
                    detail(String(localized: "chat.tool.arguments", defaultValue: "Arguments",
                                  comment: "Label above the arguments of a tool call"), call.arguments)
                    if let result {
                        detail(String(localized: "chat.tool.result", defaultValue: "Result",
                                      comment: "Label above the result of a tool call"), result.content)
                    }
                }
                .padding(.top, 4)
            } label: {
                HStack(spacing: 6) {
                    if isRunning {
                        ProgressView().controlSize(.mini)
                    } else {
                        Image(systemName: statusIcon)
                            .foregroundStyle(result?.toolFailed == true ? theme.redDot : theme.textTertiary)
                    }
                    Text(call.name)
                        .font(.omlxMono(DesignTokens.FontSize.callout, weight: .medium))
                        .lineLimit(1)
                        .truncationMode(.middle)
                    Text(statusText)
                        .foregroundStyle(theme.textTertiary)
                }
                .font(.omlxText(DesignTokens.FontSize.callout))
                .foregroundStyle(theme.textSecondary)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 6)
            .background(theme.codeBg)
            .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
        }
    }

    private var statusIcon: String {
        if result == nil { return "wrench.and.screwdriver" }
        return result?.toolFailed == true ? "exclamationmark.triangle" : "checkmark.circle"
    }

    private var statusText: String {
        if isRunning {
            return String(localized: "chat.tool.running", defaultValue: "running…",
                          comment: "Status of a tool call that is running")
        }
        guard let result else {
            return String(localized: "chat.tool.no_result", defaultValue: "no result",
                          comment: "Status of a tool call without a result (stopped)")
        }
        return result.toolFailed == true
            ? String(localized: "chat.tool.failed", defaultValue: "failed",
                     comment: "Status of a tool call that failed")
            : String(localized: "chat.tool.done", defaultValue: "done",
                     comment: "Status of a tool call that finished")
    }

    private func detail(_ title: String, _ text: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title)
                .font(.omlxText(DesignTokens.FontSize.subheadline, weight: .medium))
                .foregroundStyle(theme.textTertiary)
            Text(text.count > 4000 ? String(text.prefix(4000)) + "…" : text)
                .font(.omlxMono(DesignTokens.FontSize.subheadline))
                .foregroundStyle(theme.textSecondary)
                .textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
    }
}

private struct WebCardView: View {
    let card: ChatWebCard

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                Image(systemName: card.ok ? (card.tool == "web_search" ? "magnifyingglass" : "doc.text")
                                          : "exclamationmark.triangle")
                    .foregroundStyle(card.ok ? theme.textTertiary : theme.redDot)
                Text(title)
                    .font(.omlxText(DesignTokens.FontSize.callout, weight: .medium))
                    .foregroundStyle(theme.textSecondary)
                    .lineLimit(1)
                    .truncationMode(.tail)
            }
            if !card.ok, !card.error.isEmpty {
                ChatErrorView(text: card.error, compact: true)
            }
            ForEach(card.results.prefix(8)) { result in
                Link(destination: result.url) {
                    VStack(alignment: .leading, spacing: 1) {
                        Text(result.title)
                            .font(.omlxText(DesignTokens.FontSize.callout))
                            .foregroundStyle(theme.accent)
                            .lineLimit(1)
                        Text(result.url.host() ?? result.url.absoluteString)
                            .font(.omlxText(DesignTokens.FontSize.caption))
                            .foregroundStyle(theme.textTertiary)
                            .lineLimit(1)
                    }
                }
                .help(result.url.absoluteString)
            }
            if card.tool == "fetch_url", let url = card.url {
                Link(url.absoluteString, destination: url)
                    .font(.omlxText(DesignTokens.FontSize.subheadline))
                    .lineLimit(1)
                    .truncationMode(.middle)
            }
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(theme.codeBg)
        .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
    }

    private var title: String {
        if card.tool == "web_search" {
            return String(localized: "chat.web.searched", defaultValue: "Web search: \(card.query)",
                          comment: "Title of a web search source card; the argument is the query")
        }
        let host = card.url?.host() ?? card.url?.absoluteString ?? ""
        return String(localized: "chat.web.fetched", defaultValue: "Read page: \(host)",
                      comment: "Title of a fetched page card; the argument is the site")
    }
}

// MARK: - Composer

private struct ChatComposer: View {
    @Bindable var vm: ChatScreenVM

    @Environment(\.omlxTheme) private var theme
    @State private var inputHeight: CGFloat = 22

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            if let notice = vm.notice {
                HStack(spacing: 8) {
                    Image(systemName: "exclamationmark.circle")
                        .foregroundStyle(theme.warningText)
                    Text(notice)
                        .font(.omlxText(DesignTokens.FontSize.callout))
                        .foregroundStyle(theme.text)
                        .fixedSize(horizontal: false, vertical: true)
                    Spacer(minLength: 8)
                    Button {
                        vm.notice = nil
                    } label: {
                        Image(systemName: "xmark")
                    }
                    .buttonStyle(.plain)
                    .foregroundStyle(theme.textTertiary)
                }
            }
            if !vm.attachments.isEmpty {
                AttachmentStrip(images: vm.attachments) { vm.removeAttachment($0) }
            }
            HStack(alignment: .bottom, spacing: 10) {
                Button {
                    vm.chooseImages()
                } label: {
                    Image(systemName: "photo.badge.plus")
                        .font(.system(size: 15))
                        .foregroundStyle(theme.textSecondary)
                }
                .buttonStyle(.plain)
                .help(String(localized: "chat.button.attach", defaultValue: "Attach Images",
                             comment: "Tooltip on the Chat button that attaches images to the next message"))
                .padding(.bottom, 2)

                ZStack(alignment: .topLeading) {
                    if vm.draft.isEmpty {
                        Text(String(localized: "chat.input.placeholder", defaultValue: "Message oMLX…",
                                    comment: "Placeholder in the Chat prompt field"))
                            .font(.system(size: 15))
                            .foregroundStyle(theme.textTertiary)
                            .padding(.top, 2)
                            .allowsHitTesting(false)
                    }
                    AskAIInputView(
                        text: $vm.draft,
                        height: $inputHeight,
                        suggestionsVisible: false,
                        sendOnEnter: true,
                        focus: vm.inputFocus,
                        onCommand: vm.handle,
                        onPasteImages: vm.attachImages
                    )
                    .frame(height: inputHeight)
                }

                if vm.isLoadingAttachments || vm.voiceState == .transcribing {
                    ProgressView().controlSize(.small)
                        .help(vm.voiceState == .transcribing
                              ? String(localized: "chat.voice.transcribing", defaultValue: "Transcribing…",
                                       comment: "Tooltip while recorded speech is transcribed")
                              : "")
                }
                Button {
                    vm.toggleVoice()
                } label: {
                    Image(systemName: vm.voiceState == .recording ? "stop.circle" : "mic")
                        .font(.system(size: 16))
                        .foregroundStyle(vm.voiceState == .recording ? theme.redDot : theme.textSecondary)
                        .symbolEffect(.pulse, isActive: vm.voiceState == .recording)
                }
                .buttonStyle(.plain)
                .disabled(vm.voiceState == .transcribing)
                .help(vm.voiceState == .recording
                      ? String(localized: "chat.voice.stop", defaultValue: "Stop Recording and Transcribe",
                               comment: "Tooltip on the mic button while recording")
                      : String(localized: "chat.voice.start", defaultValue: "Dictate",
                               comment: "Tooltip on the mic button that starts voice input"))
                .padding(.bottom, 2)
                if vm.selectedIsStreaming {
                    Button {
                        vm.stop(vm.selectedID)
                    } label: {
                        Image(systemName: "stop.circle.fill")
                            .font(.system(size: 20))
                            .foregroundStyle(theme.textSecondary)
                    }
                    .buttonStyle(.plain)
                    .help(String(localized: "chat.button.stop", defaultValue: "Stop (Esc)",
                                 comment: "Tooltip on the button that stops a streaming chat answer"))
                } else {
                    Button {
                        vm.send()
                    } label: {
                        Image(systemName: "arrow.up.circle.fill")
                            .font(.system(size: 20))
                            .foregroundStyle(vm.canSend ? theme.accent : theme.textTertiary)
                    }
                    .buttonStyle(.plain)
                    .disabled(!vm.canSend)
                    .help(String(localized: "chat.button.send", defaultValue: "Send (↩)",
                                 comment: "Tooltip on the button that sends the chat message"))
                }
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
        .background(theme.inputBg)
        .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 14, style: .continuous)
                .strokeBorder(theme.inputBorder, lineWidth: 0.5)
        )
        .onAppear { vm.inputFocus.focus() }
    }
}
