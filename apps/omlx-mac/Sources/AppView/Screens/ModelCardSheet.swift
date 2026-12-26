// PR — Downloads model card.
//
// Sheet that renders the upstream README for a model in the Downloads
// screen. Wired to two API surfaces:
//   • HF       → OMLXClient.getHFModelCard(repoId:)
//   • MS       → OMLXClient.getMSModelCard(modelId:)
//
// Both surface the same shape (model card + metadata; YAML front-matter
// stripped server-side, empty `model_card` when the upstream has no
// README), so a single sheet handles both — the `target`'s source enum
// just picks which client method to call and which upstream URL the
// "View on …" link points at.
//
// Rendering uses `MarkdownUI` (swift-markdown-ui) for full block support
// (headings, code blocks, tables, lists, images). Native
// `AttributedString(markdown:)` only handles inline formatting which
// would flatten the typical mlx-community README to plain text.

import SwiftUI
import AppKit
import MarkdownUI

// MARK: - Target / source

/// What the sheet is showing. Identifiable so `.sheet(item:)` can
/// drive presentation off the VM's `modelCardTarget` binding.
struct ModelCardTarget: Identifiable, Equatable, Sendable {
    let repoId: String
    let source: ModelCardSource
    /// Tab the sheet opens on; a download opens on Files to pick them.
    var startTab: ModelCardTab = .card
    var checkpoint: String?

    /// `.sheet(item:)` uses this to decide when to re-present. Composing
    /// source into the id means switching HF↔MS for the same string
    /// re-fires the sheet's `.task(id:)` and refetches.
    var id: String {
        let repo = "\(source.rawValue):\(repoId)"
        return checkpoint.map { "\(repo):\($0)" } ?? repo
    }
}

enum ModelCardSource: String, Sendable, Equatable {
    case huggingFace = "hf"
    case modelScope  = "ms"

    var displayName: String {
        switch self {
        case .huggingFace: return "Hugging Face"
        case .modelScope:  return "ModelScope"
        }
    }

    /// Canonical upstream URL for the repo — used by the "View on …"
    /// footer link. Always points at the canonical origin even when the
    /// user has a mirror configured for downloads; the mirror is for
    /// transport, not browsing.
    func upstreamURL(repoId: String) -> URL? {
        switch self {
        case .huggingFace: return URL(string: "https://huggingface.co/\(repoId)")
        case .modelScope:  return URL(string: "https://modelscope.cn/models/\(repoId)")
        }
    }
}

/// Tabs available inside the sheet. The Files tab is HF-only — matches
/// the HTML admin which hides it for MS (MS file lists are usually
/// opaque sharded blobs that don't help the user decide).
enum ModelCardTab: Hashable, CaseIterable {
    case card, files, tags

    var label: String {
        switch self {
        case .card:
            return String(localized: "downloads.card.tab.card",
                          defaultValue: "Model Card",
                          comment: "Tab label in the model card sheet for the README content")
        case .files:
            return String(localized: "downloads.card.tab.files",
                          defaultValue: "Files",
                          comment: "Tab label in the model card sheet for the repo file list")
        case .tags:
            return String(localized: "downloads.card.tab.tags",
                          defaultValue: "Tags",
                          comment: "Tab label in the model card sheet for the repo tag list")
        }
    }

    static func available(for source: ModelCardSource) -> [ModelCardTab] {
        switch source {
        case .huggingFace: return [.card, .files, .tags]
        case .modelScope:  return [.card, .tags]
        }
    }
}

// MARK: - Sheet

@MainActor
struct ModelCardSheet: View {
    let target: ModelCardTarget
    let client: OMLXClient
    /// Triggered by the in-sheet download buttons with the repo and the
    /// files to fetch (nil for the whole repo). The host wires this to
    /// `vm.startDownload(repo:files:)` so the action plays nicely with
    /// the existing source-routed downloader plumbing. Sheet dismisses
    /// itself on tap so the user lands back on the row with the task
    /// already moving in the Active section.
    let onDownload: (String, [String]?) -> Void

    @State private var state: LoadState = .idle
    /// Files picked in the Files tab, beside the locked ones.
    @State private var selected: Set<String> = []
    /// Currently selected tab in the sheet. Reset to `.card` whenever
    /// the target changes (different repo opened) so we never inherit
    /// a stale Files/Tags selection from a previous model.
    @State private var activeTab: ModelCardTab = .card
    @Environment(\.dismiss) private var dismiss
    @Environment(\.omlxTheme) private var theme

    enum LoadState: Equatable {
        case idle
        case loading
        case loaded(ModelCardDTO)
        case failed(String)
    }

    var body: some View {
        VStack(spacing: 0) {
            header
            stateRegion
        }
        .frame(width: 720, height: 600)
        .background(theme.windowBg)
        .task(id: target.id) {
            // Reset tab selection on every (re)open so a tab the
            // previous repo had (e.g. Files on HF) doesn't stick when
            // the user opens an MS card next.
            activeTab = target.startTab
            await load()
        }
    }

    // MARK: Header

    private var header: some View {
        HStack(alignment: .center, spacing: 12) {
            VStack(alignment: .leading, spacing: 4) {
                Text(target.repoId)
                    .font(.omlxText(DesignTokens.FontSize.title3, weight: .semibold))
                    .foregroundStyle(theme.text)
                    .textSelection(.enabled)
                    .lineLimit(1)
                    .truncationMode(.middle)
                Text(target.source.displayName)
                    .font(.omlxText(DesignTokens.FontSize.subheadline, weight: .medium))
                    .foregroundStyle(theme.textSecondary)
                    .textCase(.uppercase)
                    .kerning(0.6)
            }
            Spacer(minLength: 12)
            Button {
                dismiss()
            } label: {
                Image(systemName: "xmark")
                    .font(.system(size: 11, weight: .bold))
                    .foregroundStyle(theme.textSecondary)
                    .padding(6)
                    .background(theme.controlBg)
                    .clipShape(Circle())
            }
            .buttonStyle(.plain)
            .keyboardShortcut(.cancelAction)
            .help(String(localized: "downloads.card.close",
                         defaultValue: "Close",
                         comment: "Tooltip on the model card sheet's close button"))
        }
        .padding(.horizontal, 20)
        .padding(.vertical, 14)
    }

    // MARK: State-dependent region

    @ViewBuilder
    private var stateRegion: some View {
        switch state {
        case .idle, .loading:
            Divider().overlay(theme.groupBorder)
            loadingView
        case .failed(let message):
            Divider().overlay(theme.groupBorder)
            errorView(message: message)
        case .loaded(let dto):
            metadataRow(dto: dto)
            if dto.isAdapter == true {
                loraBanner
            }
            tabBar
            Divider().overlay(theme.groupBorder)
            tabBody(dto: dto)
            footer(dto: dto)
        }
    }

    // MARK: Tab bar

    private var tabBar: some View {
        let available = ModelCardTab.available(for: target.source)
        return HStack(spacing: 6) {
            ForEach(available, id: \.self) { tab in
                tabButton(tab: tab, isSelected: activeTab == tab)
            }
            Spacer(minLength: 0)
        }
        .padding(.horizontal, 20)
        .padding(.bottom, 6)
    }

    private func tabButton(tab: ModelCardTab, isSelected: Bool) -> some View {
        Button {
            activeTab = tab
        } label: {
            Text(tab.label)
                .font(.omlxText(11.5, weight: .semibold))
                .foregroundStyle(isSelected ? theme.text : theme.textSecondary)
                .padding(.horizontal, 10)
                .padding(.vertical, 4)
                .background(
                    Capsule().fill(isSelected ? theme.controlBg : Color.clear)
                )
                .overlay(
                    Capsule().strokeBorder(isSelected ? theme.inputBorder : Color.clear,
                                           lineWidth: 0.5)
                )
        }
        .buttonStyle(.plain)
    }

    // MARK: Tab body switch

    @ViewBuilder
    private func tabBody(dto: ModelCardDTO) -> some View {
        switch activeTab {
        case .card:
            cardBody(markdown: dto.modelCard)
        case .files:
            filesBody(dto: dto)
        case .tags:
            tagsBody(tags: dto.tags ?? [])
        }
    }

    // MARK: Metadata badges (gap #1)

    @ViewBuilder
    private func metadataRow(dto: ModelCardDTO) -> some View {
        // Skip rendering the row entirely when none of the fields are
        // populated — keeps the sheet from showing a hollow strip on
        // metadata-poor repos.
        let hasAnyMetadata = dto.paramsFormatted != nil
            || dto.sizeFormatted != nil
            || dto.pipelineTag != nil
            || (dto.downloads ?? 0) > 0
            || (dto.likes ?? 0) > 0
        if hasAnyMetadata {
            HStack(spacing: 8) {
                if let p = dto.paramsFormatted, !p.isEmpty {
                    metaChip(text: p, accent: false)
                }
                if let s = dto.sizeFormatted, !s.isEmpty {
                    metaChip(text: s, accent: false)
                }
                if let tag = dto.pipelineTag, !tag.isEmpty {
                    metaChip(text: tag, accent: true)
                }
                Spacer(minLength: 6)
                if let d = dto.downloads, d > 0 {
                    metaCounter(symbol: "arrow.down.circle", value: d)
                }
                if let l = dto.likes, l > 0 {
                    metaCounter(symbol: "heart", value: l)
                }
            }
            .padding(.horizontal, 20)
            .padding(.bottom, 12)
        }
    }

    private func metaChip(text: String, accent: Bool) -> some View {
        Text(text)
            .font(.omlxText(10.5, weight: .heavy))
            .kerning(0.4)
            .textCase(.uppercase)
            .foregroundStyle(accent ? theme.accent : theme.textSecondary)
            .padding(.horizontal, 8)
            .frame(height: 22)
            .background(
                Capsule().fill(accent ? theme.accent.opacity(0.12) : theme.codeBg)
            )
            .overlay(
                Capsule().strokeBorder(accent ? theme.accent.opacity(0.25) : theme.inputBorder,
                                       lineWidth: 0.5)
            )
    }

    private func metaCounter(symbol: String, value: Int) -> some View {
        HStack(spacing: 3) {
            Image(systemName: symbol)
                .font(.system(size: 10, weight: .medium))
            Text(CountFormat.count(value))
                .font(.omlxMono(DesignTokens.FontSize.subheadline))
        }
        .foregroundStyle(theme.textSecondary)
    }

    // MARK: LoRA adapter note

    private var loraBanner: some View {
        HStack(alignment: .top, spacing: 8) {
            Image(systemName: "info.circle.fill")
                .font(.system(size: 12))
                .foregroundStyle(theme.textSecondary)
            Text(String(localized: "downloads.card.lora_info",
                        defaultValue: "This is a LoRA adapter. After it downloads, choose it in a base model's Advanced Settings.",
                        comment: "Note in the model card sheet when the repo is a LoRA adapter rather than a full model"))
                .font(.omlxText(DesignTokens.FontSize.subheadline))
                .foregroundStyle(theme.text)
                .fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 0)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
        .background(theme.groupBg)
        .overlay(
            RoundedRectangle(cornerRadius: 6, style: .continuous)
                .strokeBorder(theme.textSecondary.opacity(0.25), lineWidth: 0.5)
        )
        .padding(.horizontal, 20)
        .padding(.bottom, 10)
    }

    // MARK: Card body

    @ViewBuilder
    private func cardBody(markdown raw: String) -> some View {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty {
            VStack(spacing: 10) {
                Image(systemName: "doc.text.magnifyingglass")
                    .font(.system(size: 32, weight: .light))
                    .foregroundStyle(theme.textTertiary)
                Text(String(localized: "downloads.card.empty",
                            defaultValue: "This model doesn't ship a README.",
                            comment: "Empty state shown when the upstream repo has no model card"))
                    .font(.omlxText(DesignTokens.FontSize.body))
                    .foregroundStyle(theme.textSecondary)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .padding(24)
        } else {
            ScrollView {
                Markdown(trimmed)
                    .markdownTheme(.docC)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(20)
                    .textSelection(.enabled)
            }
        }
    }

    // MARK: Files tab (gap #5)

    @ViewBuilder
    private func filesBody(dto: ModelCardDTO) -> some View {
        let files = dto.files ?? []
        if let checkpoints = dto.checkpoints, !checkpoints.isEmpty {
            ScrollView {
                VStack(alignment: .leading, spacing: 8) {
                    ForEach(checkpoints) { checkpoint in
                        Toggle(isOn: Binding(
                            get: { checkpoint.files.allSatisfy { selected.contains($0) } },
                            set: { on in
                                if on {
                                    selected.formUnion(checkpoint.files)
                                } else {
                                    selected.subtract(checkpoint.files)
                                }
                            }
                        )) {
                            HStack {
                                Text(checkpoint.name)
                                Spacer()
                                if checkpoint.files.isEmpty {
                                    Text(String(localized: "downloads.card.files.downloaded",
                                                defaultValue: "Downloaded",
                                                comment: "Marker on a file in the model card's Files tab that is already in the model folder"))
                                } else {
                                    Text(formatBytes(checkpoint.downloadSize))
                                }
                            }
                            .font(.omlxMono(DesignTokens.FontSize.callout))
                        }
                        .toggleStyle(.checkbox)
                        .disabled(checkpoint.files.isEmpty)
                    }
                    let ggufFiles = files.filter { ["gguf", "mmproj", "imatrix"].contains($0.kind ?? "") }
                    if !ggufFiles.isEmpty {
                        Text(ggufFilesHint)
                            .font(.omlxText(DesignTokens.FontSize.subheadline))
                            .foregroundStyle(theme.textSecondary)
                    }
                    ForEach(ggufFiles) { file in
                        fileRow(file, files: ggufFiles)
                    }
                }
                .padding(20)
            }
        } else if files.isEmpty {
            emptyStateView(
                symbol: "doc.text.below.ecg",
                message: String(localized: "downloads.card.files.empty",
                                defaultValue: "No files reported.",
                                comment: "Empty state in the Files tab when the upstream API doesn't list any files")
            )
        } else {
            VStack(alignment: .leading, spacing: 0) {
                if target.source == .huggingFace, dto.isAdapter != true, dto.unsupportedReason == nil,
                   dto.layout == "safetensors" || dto.layout == "gguf" {
                    Text(dto.layout == "safetensors" ? checkpointFilesHint : ggufFilesHint)
                        .font(.omlxText(DesignTokens.FontSize.subheadline))
                        .foregroundStyle(theme.textSecondary)
                        .fixedSize(horizontal: false, vertical: true)
                        .padding(.horizontal, 20)
                        .padding(.top, 8)
                }
                ScrollView {
                    VStack(alignment: .leading, spacing: 0) {
                        ForEach(Array(files.enumerated()), id: \.element.id) { idx, file in
                            fileRow(file, files: files)
                            if idx < files.count - 1 {
                                Divider().opacity(0.4)
                            }
                        }
                    }
                    .padding(.vertical, 4)
                }
            }
        }
    }

    private func fileRow(_ file: ModelCardFile, files: [ModelCardFile]) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            if target.source == .huggingFace {
                Toggle("", isOn: Binding(
                    get: { file.local == true || isSelected(file) },
                    set: { _ in toggle(file, files: files) }
                ))
                .toggleStyle(.checkbox)
                .labelsHidden()
                .disabled(isLocked(file))
            }
            Text(file.name)
                .font(.omlxMono(DesignTokens.FontSize.callout))
                .foregroundStyle(theme.text)
                .textSelection(.enabled)
                .lineLimit(1)
                .truncationMode(.middle)
            Spacer(minLength: 8)
            if file.local == true {
                Text(String(localized: "downloads.card.files.downloaded",
                            defaultValue: "Downloaded",
                            comment: "Marker on a file in the model card's Files tab that is already in the model folder"))
                    .font(.omlxText(10.5, weight: .medium))
                    .foregroundStyle(theme.successText)
            } else if file.outdated == true {
                Text(String(localized: "downloads.card.files.outdated",
                            defaultValue: "Changed",
                            comment: "Marker on a file in the model card's Files tab whose copy in the model folder differs from the Hub"))
                    .font(.omlxText(10.5, weight: .medium))
                    .foregroundStyle(theme.warningText)
            } else if file.required == true {
                Text(String(localized: "downloads.card.files.required",
                            defaultValue: "Required",
                            comment: "Marker on a file in the model card's Files tab that the model cannot load without"))
                    .font(.omlxText(10.5))
                    .foregroundStyle(theme.textTertiary)
            }
            if let s = file.sizeFormatted, !s.isEmpty {
                Text(s)
                    .font(.omlxMono(DesignTokens.FontSize.subheadline))
                    .foregroundStyle(theme.textSecondary)
            }
        }
        .padding(.horizontal, 20)
        .padding(.vertical, 8)
    }

    private var checkpointFilesHint: String {
        String(localized: "downloads.card.files.hint.checkpoint",
               defaultValue: "Files the model needs are checked. Uncheck the extras you do not want.",
               comment: "Hint above the Files tab of a safetensors repo")
    }

    private var ggufFilesHint: String {
        String(localized: "downloads.card.files.hint.gguf",
               defaultValue: "Check the GGUF files to download. A GGUF brings its vision projector with it.",
               comment: "Hint above the Files tab of a GGUF repo")
    }

    // MARK: File selection

    private func isLocked(_ file: ModelCardFile) -> Bool {
        file.local == true || (file.required == true && file.kind != "weights")
    }

    private func isSelected(_ file: ModelCardFile) -> Bool {
        file.local != true && (isLocked(file) || selected.contains(file.name))
    }

    private func skipsRequired(_ dto: ModelCardDTO) -> Bool {
        dto.checkpoints?.isEmpty != false && (dto.files ?? []).contains {
            $0.required == true && $0.local != true && !isSelected($0)
        }
    }

    /// A split GGUF's parts toggle together; a GGUF brings its projector.
    private func toggle(_ file: ModelCardFile, files: [ModelCardFile]) {
        guard !isLocked(file) else { return }
        let on = !selected.contains(file.name)
        let members = file.group.map { group in files.filter { $0.group == group } } ?? [file]
        for member in members where member.local != true {
            if on { selected.insert(member.name) } else { selected.remove(member.name) }
        }
        if on, let projector = file.mmproj,
           files.contains(where: { $0.name == projector && $0.local != true }) {
            selected.insert(projector)
        }
    }

    private func selectedFiles(_ dto: ModelCardDTO) -> [ModelCardFile] {
        if let checkpoints = dto.checkpoints, !checkpoints.isEmpty {
            return (dto.files ?? []).filter { selected.contains($0.name) }
        }
        return (dto.files ?? []).filter(isSelected)
    }

    private func fitsDisk(_ bytes: Int64, _ dto: ModelCardDTO) -> Bool {
        guard let free = dto.diskFree, free > 0 else { return true }
        return bytes <= free
    }

    // MARK: Tags tab (gap #6)

    @ViewBuilder
    private func tagsBody(tags: [String]) -> some View {
        if tags.isEmpty {
            emptyStateView(
                symbol: "tag",
                message: String(localized: "downloads.card.tags.empty",
                                defaultValue: "No tags.",
                                comment: "Empty state in the Tags tab when the upstream API doesn't list any tags")
            )
        } else {
            ScrollView {
                FlowLayout(spacing: 6) {
                    ForEach(tags, id: \.self) { tag in
                        tagPill(tag)
                    }
                }
                .padding(20)
            }
        }
    }

    private func tagPill(_ tag: String) -> some View {
        Text(tag)
            .font(.omlxMono(DesignTokens.FontSize.subheadline))
            .foregroundStyle(theme.textSecondary)
            .padding(.horizontal, 8)
            .padding(.vertical, 4)
            .background(
                Capsule().fill(theme.codeBg)
            )
            .overlay(
                Capsule().strokeBorder(theme.inputBorder, lineWidth: 0.5)
            )
            .textSelection(.enabled)
    }

    private func emptyStateView(symbol: String, message: String) -> some View {
        VStack(spacing: 10) {
            Image(systemName: symbol)
                .font(.system(size: 28, weight: .light))
                .foregroundStyle(theme.textTertiary)
            Text(message)
                .font(.omlxText(DesignTokens.FontSize.body))
                .foregroundStyle(theme.textSecondary)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .padding(24)
    }

    // MARK: Footer (gaps #2 + #3)

    @ViewBuilder
    private func footer(dto: ModelCardDTO) -> some View {
        if skipsRequired(dto) {
            Text(String(localized: "downloads.card.files.weights_unchecked",
                        defaultValue: "You unchecked a weight file. The model may not work without it. Only uncheck files you know it does not need.",
                        comment: "Warning above the model card sheet's buttons when a weight file in the Files tab is unchecked"))
                .font(.omlxText(DesignTokens.FontSize.subheadline))
                .foregroundStyle(theme.warningText)
                .fixedSize(horizontal: false, vertical: true)
                .padding(.horizontal, 20)
                .padding(.vertical, 8)
        }
        Divider().overlay(theme.groupBorder)
        HStack(spacing: 10) {
            if let url = target.source.upstreamURL(repoId: target.repoId) {
                Button {
                    NSWorkspace.shared.open(url)
                } label: {
                    Label {
                        Text(viewUpstreamLabel)
                    } icon: {
                        Image(systemName: "arrow.up.right.square")
                            .font(.system(size: 11))
                    }
                    .font(.omlxText(11.5, weight: .medium))
                    .foregroundStyle(theme.textSecondary)
                }
                .buttonStyle(.plain)
            }
            Spacer()
            Group {
                if let reason = dto.unsupportedReason, !reason.isEmpty {
                    Text(reason)
                        .font(.omlxText(DesignTokens.FontSize.subheadline))
                        .foregroundStyle(theme.warningText)
                        .fixedSize(horizontal: false, vertical: true)
                } else if target.source == .huggingFace {
                    hfDownloadButtons(dto: dto)
                } else {
                    Button {
                        onDownload(target.repoId, nil)
                        dismiss()
                    } label: {
                        Label(String(localized: "downloads.card.download",
                                     defaultValue: "Download",
                                     comment: "Primary button in the model card sheet that starts downloading the displayed model"),
                              systemImage: "icloud.and.arrow.down")
                            .labelStyle(.titleAndIcon)
                    }
                    .buttonStyle(.omlx(.primary))
                    .keyboardShortcut(.defaultAction)
                }
            }
        }
        .padding(.horizontal, 20)
        .padding(.vertical, 12)
    }

    @ViewBuilder
    private func hfDownloadButtons(dto: ModelCardDTO) -> some View {
        let picked = selectedFiles(dto)
        let pickedSize = picked.reduce(Int64(0)) { $0 + $1.size }
        let updateFiles = dto.updateFiles ?? []
        let update = Set(target.checkpoint.map { checkpoint in
            updateFiles.filter { $0.hasPrefix(checkpoint + "/") }
        } ?? updateFiles).intersection(picked.map(\.name))
        let updateSize = (dto.files ?? [])
            .filter { update.contains($0.name) }
            .reduce(Int64(0)) { $0 + $1.size }
        // What "Download All" still fetches: its files not downloaded yet.
        let allSize = dto.downloadAllSize ?? 0
        if !fitsDisk(update.isEmpty ? pickedSize : updateSize, dto) {
            Text(String(localized: "downloads.card.not_enough_space",
                        defaultValue: "Not enough free space in the model folder",
                        comment: "Warning beside the download buttons when the selection does not fit on disk"))
                .font(.omlxText(DesignTokens.FontSize.subheadline))
                .foregroundStyle(theme.redDot)
        }
        Button(String(localized: "downloads.card.cancel",
                      defaultValue: "Cancel",
                      comment: "Button in the model card sheet that closes it without downloading")) {
            dismiss()
        }
        .buttonStyle(.omlx(.normal))
        Button {
            onDownload(target.repoId, nil)
            dismiss()
        } label: {
            Text(allSize > 0 ? "\(downloadAllLabel) · \(formatBytes(allSize))" : downloadAllLabel)
        }
        .buttonStyle(.omlx(.normal))
        .disabled(!fitsDisk(allSize, dto))
        Button {
            onDownload(target.repoId, picked.map(\.name))
            dismiss()
        } label: {
            Label(pickedSize > 0 ? "\(downloadSelectedLabel) · \(formatBytes(pickedSize))" : downloadSelectedLabel,
                  systemImage: "icloud.and.arrow.down")
                .labelStyle(.titleAndIcon)
        }
        .buttonStyle(.omlx(update.isEmpty ? .primary : .normal))
        .keyboardShortcut(update.isEmpty ? .defaultAction : nil)
        .disabled(picked.isEmpty || !fitsDisk(pickedSize, dto))
        if !update.isEmpty {
            Button {
                onDownload(target.repoId, update.sorted())
                dismiss()
            } label: {
                Label("\(updateLabel) · \(formatBytes(updateSize))",
                      systemImage: "arrow.triangle.2.circlepath")
                    .labelStyle(.titleAndIcon)
            }
            .buttonStyle(.omlx(.primary))
            .keyboardShortcut(.defaultAction)
            .disabled(!fitsDisk(updateSize, dto))
        }
    }

    private var updateLabel: String {
        String(localized: "downloads.card.update",
               defaultValue: "Update",
               comment: "Primary button in the model card sheet that fetches the files changed on the Hub since the model was downloaded")
    }

    private var downloadAllLabel: String {
        String(localized: "downloads.card.download_all",
               defaultValue: "Download All",
               comment: "Button in the model card sheet that downloads every file of the repo")
    }

    private var downloadSelectedLabel: String {
        String(localized: "downloads.card.download_selected",
               defaultValue: "Download Selected",
               comment: "Primary button in the model card sheet that downloads the files checked in the Files tab")
    }

    /// Source-specific label for the "View on …" link. Localized via
    /// inline interpolation of the source's display name.
    private var viewUpstreamLabel: String {
        String(localized: "downloads.card.view_upstream",
               defaultValue: "View on \(target.source.displayName)",
               comment: "Link button in the model card sheet that opens the upstream model page; placeholder is 'Hugging Face' or 'ModelScope'")
    }

    // MARK: Error / loading

    private var loadingView: some View {
        VStack(spacing: 10) {
            ProgressView()
            Text(String(localized: "downloads.card.loading",
                        defaultValue: "Loading model card…",
                        comment: "Status text shown while the model README is being fetched"))
                .font(.omlxText(DesignTokens.FontSize.subheadline))
                .foregroundStyle(theme.textSecondary)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private func errorView(message: String) -> some View {
        VStack(spacing: 12) {
            Image(systemName: "exclamationmark.triangle")
                .font(.system(size: 32, weight: .light))
                .foregroundStyle(theme.redDot)
            Text(String(localized: "downloads.card.error",
                        defaultValue: "Couldn't load model card",
                        comment: "Title shown in the model card sheet when the fetch failed"))
                .font(.omlxText(DesignTokens.FontSize.body, weight: .semibold))
                .foregroundStyle(theme.text)
            Text(message)
                .font(.omlxText(DesignTokens.FontSize.subheadline))
                .foregroundStyle(theme.textSecondary)
                .multilineTextAlignment(.center)
                .textSelection(.enabled)
            HStack(spacing: 8) {
                Button(String(localized: "downloads.card.retry",
                              defaultValue: "Retry",
                              comment: "Retry button shown after the model card fetch failed")) {
                    Task { await load() }
                }
                .buttonStyle(.omlx(.primary))
                // A download still starts when the file list does not load.
                if target.source == .huggingFace && target.startTab == .files {
                    Button(downloadAllLabel) {
                        onDownload(target.repoId, nil)
                        dismiss()
                    }
                    .buttonStyle(.omlx(.normal))
                }
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .padding(24)
    }

    // MARK: Fetch

    private func load() async {
        state = .loading
        do {
            let dto: ModelCardDTO
            switch target.source {
            case .huggingFace:
                dto = try await client.getHFModelCard(repoId: target.repoId)
            case .modelScope:
                dto = try await client.getMSModelCard(modelId: target.repoId)
            }
            if dto.checkpoints?.isEmpty == false {
                selected = Set((dto.updateFiles ?? []).filter { name in
                    target.checkpoint.map { name.hasPrefix($0 + "/") } ?? true
                })
            } else {
                selected = Set((dto.files ?? [])
                    .filter { ($0.preselected == true || $0.outdated == true) && $0.local != true }
                    .map(\.name))
            }
            state = .loaded(dto)
        } catch {
            state = .failed(error.omlxDescription)
        }
    }
}

// `FlowLayout` (used by the Tags tab) lives in ProfileViews.swift —
// reused here for consistency. If it ever needs to specialize for the
// model-card sheet, prefer extending the shared type over forking.
