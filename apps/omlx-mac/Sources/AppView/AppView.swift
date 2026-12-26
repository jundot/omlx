// AppView shell. NavigationSplitView backed by the `AppSection` enum, one
// sidebar row per screen, grouped into Server / App / Models / Benchmark / General
// sections. Sized close to the minimum comfortable settings window so the
// first open does not feel oversized, while still surviving a resize.
//
// The shell is the entry point for the menubar's `Admin Panel` item and is
// hosted in the SwiftUI `Window` scene declared in `oMLXApp.swift`.

import AppKit
import MarkdownUI
import SwiftUI

struct AppView: View {
    @State private var selection: AppSection? = .status
    @State private var presentedUpdate: AvailableUpdate?
    @State private var settingsQuery = ""
    @State private var highlightedSettingID: String?
    @FocusState private var settingsSearchFocused: Bool
    @FocusState private var settingsResultsFocused: Bool

    @AppStorage(EnhancedReadability.enabledKey) private var enhancedReadability = false

    @Environment(\.colorScheme) private var scheme
    @Environment(AppServices.self) private var services

    var body: some View {
        let theme = OMLXTheme.resolved(
            for: scheme, enhancedReadability: enhancedReadability
        )
        let section = selectedSection
        let searchResults = SettingsSearch.results(for: settingsQuery)

        // The sidebar is the only way to switch screens, so it must never
        // collapse: pin visibility to `.all` and remove the toolbar toggle,
        // matching System Settings.
        NavigationSplitView(columnVisibility: .constant(.all)) {
            Group {
                if settingsQuery.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    SettingsSidebar(selection: bindingForSelection())
                } else {
                    SettingsSearchResults(results: searchResults, selection: $highlightedSettingID,
                                          activate: openSetting)
                        .focused($settingsResultsFocused)
                }
            }
            .toolbar(removing: .sidebarToggle)
            .navigationSplitViewColumnWidth(min: 180, ideal: 195, max: 215)
        } detail: {
            ContentScaffold(
                section: section,
                detailTitle: detailTitle,
                detailSubtitle: detailSubtitle,
                ownsScrollView: section == .models && services.modelDetailID != nil
            ) {
                screen(for: section)
            }
        }
        .searchable(text: $settingsQuery, placement: .sidebar,
                    prompt: Text(String(localized: "settings.search.prompt", defaultValue: "Search Settings",
                                        comment: "Placeholder for the global settings search field")))
        .searchFocused($settingsSearchFocused)
        .onSubmit(of: .search) {
            openHighlightedSetting()
        }
        // Sidebar search can consume Return before onSubmit; scope key handling to search and its results.
        .onKeyPress(.return) {
            guard settingsSearchFocused || settingsResultsFocused else { return .ignored }
            openHighlightedSetting()
            return .handled
        }
        .onChange(of: settingsQuery) { _, _ in
            highlightedSettingID = nil
        }
        .navigationSplitViewStyle(.balanced)
        // A normal, freely resizable window. The size never depends on the
        // section: a width limit that changed per screen let the window
        // stay wider than the content, and the AppKit split view then laid
        // the sidebar out partly off the left edge. Screens keep their
        // 720 pt column centered (ContentScaffold); Chat fills the width.
        .frame(minWidth: 920, idealWidth: 1100, maxWidth: .infinity,
               minHeight: 600, idealHeight: 720, maxHeight: .infinity)
        // The theme resolves this through the dynamic macOS window color so
        // the shell tracks System Settings instead of a fixed canvas color.
        .background(theme.windowBg)
        .environment(\.omlxTheme, theme)
        .onChange(of: services.requestedSection, initial: true) { _, requested in
            // A screen asked us to navigate elsewhere (e.g. "Edit on
            // Server →" from the per-model Profiles tab). Clear the
            // request after applying so the same section can be requested
            // twice in a row. `initial: true` also applies a request set
            // before the window first mounted (e.g. "Model Settings…" from
            // the menubar while AppView had never been opened).
            if let requested {
                if requested != .models { services.modelDetailID = nil }
                if requested != .askAI { services.askAIPage = nil }
                selection = requested
                services.requestedSection = nil
            }
        }
        .onChange(of: services.modelDetailID) { _, _ in
            services.modelDetailPage = nil
        }
        .onChange(of: services.updates.confirmationUpdate, initial: true) { _, update in
            presentedUpdate = update
        }
        .sheet(item: $presentedUpdate, onDismiss: {
            services.updates.dismissUpdateConfirmation()
        }) { update in
            UpdateConfirmationSheet(
                update: update,
                updates: services.updates,
                onLater: {
                    services.updates.deferUpdate(update)
                    presentedUpdate = nil
                },
                onConfirm: {
                    services.updates.confirmUpdate(update)
                    if services.updates.confirmationUpdate == nil {
                        presentedUpdate = nil
                    }
                }
            )
                .environment(\.omlxTheme, theme)
        }
    }

    private func openHighlightedSetting() {
        let results = SettingsSearch.results(for: settingsQuery)
        if let entry = results.first(where: { $0.id == highlightedSettingID }) ?? results.first {
            openSetting(entry)
        }
    }

    private func openSetting(_ entry: SettingsSearchEntry) {
        highlightedSettingID = entry.id
        services.requestedServerAnchor = nil
        bindingForSelection().wrappedValue = entry.section
        services.askAIPage = entry.askAIPage
    }

    /// Drilling out of ModelSettingsScreen via the sidebar (changing section)
    /// must clear the per-model detail id so we don't accidentally re-enter
    /// the detail when the user returns to Models.
    private func bindingForSelection() -> Binding<AppSection?> {
        Binding(
            get: { selection },
            set: { newValue in
                guard let newValue else { return }
                if newValue != .models { services.modelDetailID = nil }
                if newValue != .askAI { services.askAIPage = nil }
                selection = newValue
            }
        )
    }

    private var selectedSection: AppSection {
        selection ?? .status
    }

    private var detailTitle: String? {
        if selectedSection == .models, let id = services.modelDetailID, !id.isEmpty {
            return services.modelDetailPage?.title ?? id
        }
        if selectedSection == .askAI, let page = services.askAIPage {
            return page.title
        }
        return nil
    }

    /// A sub-page keeps its parent visible under its title: the section on
    /// Ask AI pages, the model id on model settings pages.
    private var detailSubtitle: String? {
        if selectedSection == .askAI, let page = services.askAIPage {
            return page.sectionTitle
        }
        guard selectedSection == .models, services.modelDetailPage != nil else { return nil }
        return services.modelDetailID
    }

    @ViewBuilder
    private func screen(for section: AppSection) -> some View {
        switch section {
        case .server:       ServerScreen()
        case .appearance:   AppearanceScreen()
        case .network:      NetworkScreen()
        case .performance:  PerformanceScreen()
        case .askAI:        AskAIScreen()
        case .chat:         ChatScreen()
        case .endpoints:    EndpointsScreen(vm: services.endpoints)
        case .status:       StatusScreen()
        case .logs:         LogsScreen()
        case .models:
            if let id = services.modelDetailID {
                ModelSettingsScreen(modelID: id, vm: services.modelSettingsVM(for: id))
            } else {
                ModelsScreen()
            }
        case .downloads:    DownloadsScreen()
        case .integrations: IntegrationsScreen()
        case .quantization: QuantizationScreen()
        case .throughputBench: ThroughputBenchScreen(vm: services.throughputBench)
        case .accuracyBench:   AccuracyBenchScreen(vm: services.accuracyBench)
        case .contextBench:    ContextBenchScreen(vm: services.contextBench)
        case .security:     SecurityScreen()
        case .about:        AboutScreen()
        }
    }
}

// MARK: - Update confirmation

@MainActor
private struct UpdateConfirmationSheet: View {
    let update: AvailableUpdate
    let updates: UpdateController
    let onLater: () -> Void
    let onConfirm: () -> Void

    @Environment(\.omlxTheme) private var theme

    private var trimmedNotes: String {
        update.notes.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private var noteBlocks: [ReleaseNotesBlock] {
        ReleaseNotesHTML.blocks(from: trimmedNotes)
    }

    private var isStaged: Bool {
        if case .ready(let ready) = updates.state {
            return ready.version == update.version
        }
        return false
    }

    var body: some View {
        VStack(spacing: 0) {
            header
            Divider()
            notesBody
            Divider()
            footer
        }
        .frame(width: 680, height: 560)
        .background(theme.windowBg)
    }

    private var header: some View {
        HStack(spacing: 12) {
            Squircle(systemSymbol: "arrow.down.circle.fill",
                     size: 34,
                     gradient: SquircleGradient.update)
            VStack(alignment: .leading, spacing: 4) {
                Text(String(localized: "update.confirm.title",
                            defaultValue: "oMLX \(update.version) is available",
                            comment: "Update confirmation sheet title; placeholder is the version"))
                    .font(.omlxText(DesignTokens.FontSize.title2, weight: .semibold))
                    .foregroundStyle(theme.text)
                Text(isStaged
                     ? String(localized: "update.confirm.subtitle_ready",
                              defaultValue: "The update is downloaded. Review the release notes before relaunching.",
                              comment: "Subtitle for the update confirmation sheet when the update is already downloaded")
                     : String(localized: "update.confirm.subtitle",
                              defaultValue: "Review the release notes before downloading and relaunching.",
                              comment: "Subtitle for the update confirmation sheet"))
                    .font(.omlxText(DesignTokens.FontSize.callout))
                    .foregroundStyle(theme.textSecondary)
            }
            Spacer()
            Button {
                NSWorkspace.shared.open(update.htmlURL)
            } label: {
                Image(systemName: "arrow.up.right.square")
                    .font(.system(size: 13, weight: .semibold))
            }
            .buttonStyle(.omlx(.plain, size: .small))
            .help(String(localized: "update.confirm.view_release",
                         defaultValue: "View release on GitHub",
                         comment: "Tooltip for the release link button in the update confirmation sheet"))
        }
        .padding(.horizontal, 20)
        .padding(.vertical, 16)
    }

    @ViewBuilder
    private var notesBody: some View {
        if trimmedNotes.isEmpty {
            VStack(spacing: 10) {
                Image(systemName: "doc.text.magnifyingglass")
                    .font(.system(size: 30, weight: .light))
                    .foregroundStyle(theme.textTertiary)
                Text(String(localized: "update.confirm.empty_notes",
                            defaultValue: "This release does not include detailed notes.",
                            comment: "Empty state when a GitHub release has no release notes"))
                    .font(.omlxText(DesignTokens.FontSize.body))
                    .foregroundStyle(theme.textSecondary)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .padding(24)
        } else {
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 16) {
                    ForEach(noteBlocks) { block in
                        switch block {
                        case .markdown(let text):
                            Markdown(text)
                                .markdownTheme(.docC)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .textSelection(.enabled)
                        case .imageGroup(let images):
                            ReleaseNotesImageGroup(images: images)
                        }
                    }
                }
                .padding(20)
            }
        }
    }

    private var footer: some View {
        HStack(spacing: 10) {
            VStack(alignment: .leading, spacing: 3) {
                if let error = updates.lastError {
                    Text(error)
                        .font(.omlxText(DesignTokens.FontSize.subheadline))
                        .foregroundStyle(theme.redDot)
                }
                Text(isStaged
                     ? String(localized: "update.confirm.downloaded",
                              defaultValue: "Downloaded and ready to install",
                              comment: "Update confirmation footer line when the update is already downloaded")
                     : String(localized: "update.confirm.size",
                              defaultValue: "Download size: \(update.sizeText ?? "Unknown")",
                              comment: "Update confirmation download size line; placeholder is a formatted byte size or Unknown"))
                    .font(.omlxText(DesignTokens.FontSize.subheadline))
                    .foregroundStyle(theme.textSecondary)
                Text(String(localized: "update.confirm.restart_notice",
                            defaultValue: "oMLX will quit, install the update, and relaunch.",
                            comment: "Notice explaining what happens after confirming an update"))
                    .font(.omlxText(DesignTokens.FontSize.subheadline))
                    .foregroundStyle(theme.textTertiary)
            }
            Spacer()
            Button(String(localized: "update.confirm.later",
                          defaultValue: "Later",
                          comment: "Dismiss button in the update confirmation sheet")) {
                onLater()
            }
            .buttonStyle(.omlx(.normal))
            Button(primaryButtonTitle) {
                onConfirm()
            }
            .buttonStyle(.omlx(.primary))
        }
        .padding(.horizontal, 20)
        .padding(.vertical, 14)
    }

    private var primaryButtonTitle: String {
        if isStaged {
            return String(localized: "update.confirm.install_ready",
                          defaultValue: "Install & Relaunch",
                          comment: "Primary button when the update is already staged")
        }
        return String(localized: "update.confirm.install",
                      defaultValue: "Download, Install & Relaunch",
                      comment: "Primary button to download, install, and relaunch")
    }
}

enum ReleaseNotesBlock: Identifiable, Equatable {
    case markdown(String)
    case imageGroup([ReleaseNotesImage])

    var id: String {
        switch self {
        case .markdown(let text):
            return "markdown:\(text.hashValue)"
        case .imageGroup(let images):
            return "images:\(images.map(\.id).joined(separator: ","))"
        }
    }
}

struct ReleaseNotesImage: Identifiable, Equatable {
    let url: URL
    let alt: String

    var id: String { "\(url.absoluteString):\(alt)" }
}

enum ReleaseNotesHTML {
    private static let imageTagPattern = #"(?>(?:\s+[A-Za-z_:][-A-Za-z0-9_:.]*\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+))*\s*/?)"#
    private static let paragraphTagPattern = #"(?:[^>"']|"[^"]*"|'[^']*')*"#
    private static let imageBlockPattern = #"(?is)<p\b\#(paragraphTagPattern)>\s*((?:<img\b\#(imageTagPattern)>\s*)+)</p>|(?<![^\n])<p\b\#(paragraphTagPattern)>(?:(?!</p>).)*<img\b(?:(?!</p>).)*</p>|(?<![^\n])<p\b\#(paragraphTagPattern)>(?:(?!</p>).)*\z|(?:^|\r?\n\r?\n)[ \t]*((?:<img\b\#(imageTagPattern)>[ \t]*)+(?:\r?\n[ \t]*(?:<img\b\#(imageTagPattern)>[ \t]*)+)*)(?=\r?\n\r?\n|\z)"#
    private static let imagePattern = #"(?is)<img\b(\#(imageTagPattern))>"#
    private static let attributePattern = #"([A-Za-z_:][-A-Za-z0-9_:.]*)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))"#

    static func blocks(from raw: String) -> [ReleaseNotesBlock] {
        let blockRegex = try! NSRegularExpression(pattern: imageBlockPattern)
        let matches = unfencedRanges(in: raw).flatMap {
            blockRegex.matches(in: raw, range: NSRange($0, in: raw))
        }

        var blocks: [ReleaseNotesBlock] = []
        var hasImages = false
        var cursor = raw.startIndex

        for match in matches {
            let matchRange = Range(match.range, in: raw)!
            appendMarkdown(String(raw[cursor..<matchRange.lowerBound]), to: &blocks)

            guard let bodyRange = Range(match.range(at: 1), in: raw) ?? Range(match.range(at: 2), in: raw) else {
                appendMarkdown(String(raw[matchRange]), to: &blocks)
                cursor = matchRange.upperBound
                continue
            }

            guard let images = extractImages(from: String(raw[bodyRange])), !images.isEmpty else {
                appendMarkdown(String(raw[matchRange]), to: &blocks)
                cursor = matchRange.upperBound
                continue
            }

            blocks.append(.imageGroup(images))
            hasImages = true
            cursor = matchRange.upperBound
        }

        appendMarkdown(String(raw[cursor..<raw.endIndex]), to: &blocks)
        return hasImages ? blocks : markdownBlocks(raw)
    }

    private static func unfencedRanges(in raw: String) -> [Range<String.Index>] {
        var ranges: [Range<String.Index>] = []
        var openFence: Substring?
        var segmentStart = raw.startIndex
        var lineStart = raw.startIndex
        while lineStart < raw.endIndex {
            let lineEnd = raw[lineStart...].firstIndex(where: \.isNewline) ?? raw.endIndex
            let line = raw[lineStart..<lineEnd].trimmingCharacters(in: .whitespaces)
            let fence = fenceMarker(line)
            if let open = openFence {
                if let fence, fence.first == open.first, fence.count >= open.count, fence.count == line.count {
                    openFence = nil
                    segmentStart = lineEnd
                }
            } else if let fence {
                ranges.append(segmentStart..<lineStart)
                openFence = fence
            }
            lineStart = lineEnd == raw.endIndex ? raw.endIndex : raw.index(after: lineEnd)
        }
        if openFence == nil {
            ranges.append(segmentStart..<raw.endIndex)
        }
        return ranges
    }

    private static func fenceMarker(_ line: String) -> Substring? {
        guard let marker = line.first, marker == "`" || marker == "~" else { return nil }
        let fence = line.prefix(while: { $0 == marker })
        guard fence.count >= 3, !line.dropFirst(fence.count).contains(marker) else { return nil }
        return fence
    }

    private static func markdownBlocks(_ raw: String) -> [ReleaseNotesBlock] {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? [] : [.markdown(trimmed)]
    }

    private static func appendMarkdown(_ raw: String, to blocks: inout [ReleaseNotesBlock]) {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmed.isEmpty {
            blocks.append(.markdown(trimmed))
        }
    }

    private static func extractImages(from html: String) -> [ReleaseNotesImage]? {
        let imageRegex = try! NSRegularExpression(pattern: imagePattern)
        let fullRange = NSRange(html.startIndex..<html.endIndex, in: html)
        var images: [ReleaseNotesImage] = []
        for match in imageRegex.matches(in: html, range: fullRange) {
            let attrsRange = Range(match.range(at: 1), in: html)!

            let attrs = attributes(from: String(html[attrsRange]))
            guard let src = attrs["src"],
                  let url = URL(string: decodeHTMLEntities(src)) else { return nil }

            images.append(ReleaseNotesImage(
                url: url,
                alt: attrs["alt"].map(decodeHTMLEntities) ?? ""
            ))
        }
        return images
    }

    private static func attributes(from raw: String) -> [String: String] {
        let attrRegex = try! NSRegularExpression(pattern: attributePattern)
        var attrs: [String: String] = [:]
        let fullRange = NSRange(raw.startIndex..<raw.endIndex, in: raw)
        for match in attrRegex.matches(in: raw, range: fullRange) {
            let keyRange = Range(match.range(at: 1), in: raw)!

            for index in 2...4 {
                guard match.numberOfRanges > index,
                      let valueRange = Range(match.range(at: index), in: raw) else { continue }
                attrs[String(raw[keyRange]).lowercased()] = String(raw[valueRange])
                break
            }
        }
        return attrs
    }

    private static func decodeHTMLEntities(_ raw: String) -> String {
        guard let data = raw.data(using: .utf8),
              let decoded = try? NSAttributedString(
                data: data,
                options: [
                    .documentType: NSAttributedString.DocumentType.html,
                    .characterEncoding: String.Encoding.utf8.rawValue,
                ],
                documentAttributes: nil
              ).string
        else { return raw }
        return decoded
    }
}

private struct ReleaseNotesImageGroup: View {
    let images: [ReleaseNotesImage]

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        HStack(alignment: .top, spacing: 8) {
            ForEach(images) { image in
                AsyncImage(url: image.url) { phase in
                    switch phase {
                    case .empty:
                        ProgressView()
                            .frame(maxWidth: .infinity, minHeight: 120)
                    case .success(let rendered):
                        rendered
                            .resizable()
                            .scaledToFit()
                            .accessibilityLabel(image.alt)
                    case .failure:
                        VStack(spacing: 8) {
                            Image(systemName: "photo")
                                .font(.system(size: 24, weight: .light))
                                .foregroundStyle(theme.textTertiary)
                            if !image.alt.isEmpty {
                                Text(image.alt)
                                    .font(.omlxText(DesignTokens.FontSize.subheadline))
                                    .foregroundStyle(theme.textSecondary)
                                    .multilineTextAlignment(.center)
                            }
                        }
                        .frame(maxWidth: .infinity, minHeight: 120)
                    @unknown default:
                        EmptyView()
                    }
                }
                .frame(maxWidth: .infinity)
                .clipShape(RoundedRectangle(cornerRadius: 6))
                .overlay(
                    RoundedRectangle(cornerRadius: 6)
                        .stroke(theme.groupBorder.opacity(0.55), lineWidth: 1)
                )
            }
        }
        .frame(maxWidth: .infinity)
    }
}

// MARK: - Sidebar

private struct SettingsSidebar: View {
    @Binding var selection: AppSection?

    var body: some View {
        List(selection: $selection) {
            Section {
                SidebarRow(section: .status)
                SidebarRow(section: .server)
                SidebarRow(section: .network)
                SidebarRow(section: .performance)
                SidebarRow(section: .logs)
            } header: {
                Text(String(localized: "sidebar.group.server",
                            defaultValue: "Server",
                            comment: "Sidebar group heading for server-related screens"))
            }
            Section {
                SidebarRow(section: .appearance)
                SidebarRow(section: .askAI)
            } header: {
                Text(String(localized: "sidebar.group.app",
                            defaultValue: "App",
                            comment: "Sidebar group heading for settings stored by the Mac app itself"))
            }
            Section {
                SidebarRow(section: .models)
                SidebarRow(section: .downloads)
                SidebarRow(section: .integrations)
                SidebarRow(section: .quantization)
                SidebarRow(section: .chat)
                SidebarRow(section: .endpoints)
            } header: {
                Text(String(localized: "sidebar.group.models",
                            defaultValue: "Models",
                            comment: "Sidebar group heading for models/downloads/quant screens"))
            }
            Section {
                SidebarRow(section: .throughputBench)
                SidebarRow(section: .accuracyBench)
                SidebarRow(section: .contextBench)
            } header: {
                Text(String(localized: "sidebar.group.benchmark",
                            defaultValue: "Benchmark",
                            comment: "Sidebar group heading for accuracy + throughput bench screens"))
            }
            Section {
                SidebarRow(section: .security)
                SidebarRow(section: .about)
            } header: {
                Text(String(localized: "sidebar.group.general",
                            defaultValue: "General",
                            comment: "Sidebar group heading for the about/integrations/logs screens"))
            }
        }
        .listStyle(.sidebar)
    }
}

private struct SettingsSearchResults: View {
    let results: [SettingsSearchEntry]
    @Binding var selection: String?
    let activate: (SettingsSearchEntry) -> Void

    var body: some View {
        List(selection: $selection) {
            ForEach(results) { entry in
                Button {
                    activate(entry)
                } label: {
                    VStack(alignment: .leading, spacing: 3) {
                        Text(entry.title())
                            .font(.body)
                        Text(entry.breadcrumb())
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.vertical, 3)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .tag(entry.id)
                .help("\(entry.title()) — \(entry.breadcrumb())")
                .accessibilityLabel("\(entry.title()), \(entry.breadcrumb())")
                .accessibilityIdentifier("settings-search-result-\(entry.id)")
            }
        }
        .listStyle(.sidebar)
        .overlay {
            if results.isEmpty {
                Text(String(localized: "settings.search.empty", defaultValue: "No settings found",
                            comment: "Empty state for global settings search results"))
                    .font(.callout)
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
                    .padding()
            }
        }
    }
}

private struct SidebarRow: View {
    let section: AppSection

    var body: some View {
        NavigationLink(value: section) {
            Label(section.title, systemImage: section.symbol)
        }
    }
}

// MARK: - Detail scaffold

/// Wraps the per-section view with the design's toolbar title + scroll body.
/// Mirrors `ContentArea` from the design (omlx-components.jsx:250-292):
/// 42 pt toolbar, 720 pt max content width, 20/28/36 pt padding.
private struct ContentScaffold<Content: View>: View {
    let section: AppSection
    let detailTitle: String?
    var detailSubtitle: String? = nil
    /// The screen brings its own ScrollView, e.g. to reset scrolling per page.
    var ownsScrollView = false
    @ViewBuilder var content: () -> Content

    @Environment(\.omlxTheme) private var theme
    @Environment(AppServices.self) private var services

    private var titleText: String { detailTitle ?? section.title }

    var body: some View {
        Group {
            if section.isEdgeToEdge {
                content()
                    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
                    .background(theme.windowBg)
            } else if section.fillsContentArea {
                content()
                    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
                    .frame(maxWidth: 720, alignment: .topLeading)
                    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
                    .padding(.bottom, 18)
                    .background(theme.windowBg)
            } else if ownsScrollView {
                content()
                    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
                    .background(theme.windowBg)
            } else {
                ScrollViewReader { proxy in
                    ScrollView {
                        content()
                        // Wrap title + content together in a single max-width
                        // frame so the section title and the cards share the
                        // same left edge (Settings.app pattern: large title
                        // sits flush with content, not offset).
                            .frame(maxWidth: 720, alignment: .topLeading)
                            .frame(maxWidth: .infinity, alignment: .top)
                            .padding(.bottom, 36)
                    }
                    // Deep-link scroll: when another screen (e.g. the
                    // per-model "Edit on Server →" link) requested a
                    // jump to a named anchor *inside the section we just
                    // switched to*, scroll there once the inner view has
                    // had a runloop tick to lay out. The id includes
                    // both section and anchor so re-requesting the same
                    // anchor in the same section still fires.
                    .task(id: ScrollAnchorKey(section: section,
                                              anchor: services.requestedServerAnchor)) {
                        guard let anchor = services.requestedServerAnchor,
                              section == .server else { return }
                        // One render cycle to let ServerScreen mount its
                        // SectionHeader with the `.id()` we're targeting.
                        try? await Task.sleep(nanoseconds: 60_000_000)
                        withAnimation(.easeInOut(duration: 0.25)) {
                            proxy.scrollTo(anchor.rawValue, anchor: .top)
                        }
                        services.requestedServerAnchor = nil
                    }
                    .scrollContentBackground(.hidden)
                    .background(theme.windowBg)
                }
            }
        }
        .navigationTitle(titleText)
        .navigationSubtitle(detailSubtitle ?? "")
        .modifier(ToolbarHeightKeeper())
        .background(theme.windowBg)
    }
}

/// macOS collapses the unified toolbar to a compact title bar on panes
/// that contribute no toolbar items. With the sidebar toggle removed,
/// only screens with their own items (Logs, Model Settings) kept the
/// full-height bar — so every screen contributes an invisible item to
/// keep the height uniform. On macOS 26 the Liquid Glass capsule that
/// toolbars draw around every item must be hidden explicitly, or the
/// invisible item shows up as a small vertical bar.
private struct ToolbarHeightKeeper: ViewModifier {
    func body(content: Content) -> some View {
        if #available(macOS 26.0, *) {
            content.toolbar {
                ToolbarItem {
                    Color.clear.frame(width: 1, height: 1)
                }
                .sharedBackgroundVisibility(.hidden)
            }
        } else {
            content.toolbar {
                ToolbarItem {
                    Color.clear.frame(width: 1, height: 1)
                }
            }
        }
    }
}

/// Composite identity used by `ContentScaffold`'s deep-link scroll
/// `.task(id:)` so the scroll fires whenever either the section or the
/// anchor changes — and re-fires if the same anchor is requested twice.
private struct ScrollAnchorKey: Equatable {
    let section: AppSection
    let anchor: ServerAnchor?
}

#Preview("AppView — light") {
    AppView()
        .frame(width: 1140, height: 760)
        .preferredColorScheme(.light)
}

#Preview("AppView — dark") {
    AppView()
        .frame(width: 1140, height: 760)
        .preferredColorScheme(.dark)
}
