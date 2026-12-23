// Per-model settings, drilled into from ModelsScreen via the chevron.
//
// Layout follows System Settings: the top page keeps the settings people
// change most (Basic, Generation Defaults) inline, and every other section
// is a row that opens its own page (`ModelSettingsPage`):
// - Profiles: preset / global / model profile chips
// - Acceleration: Lightning MTP, DFlash, VLM MTP, family prefill/decode kernels
// - Memory Saving: SSD N-gram offload, MoE expert offload, TurboQuant KV
// - Advanced: external engine, trust remote code, thinking and tool limits,
//   guided grammar, reasoning parser, kwargs, audio
// - Experimental: ANE prompt processing, IndexCache, SpecPrefill
//
// Every edit saves to the model: per-model fields on commit, profile fields
// after a short pause. Saving them as a profile is a manual action on the
// Profiles page.

import SwiftUI

struct ModelSettingsScreen: View {
    let modelID: String

    @Environment(AppServices.self) private var services
    let vm: ModelSettingsScreenVM

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 0) {
                page
                FooterBar(error: vm.lastError)
            }
            .frame(maxWidth: 720, alignment: .topLeading)
            .frame(maxWidth: .infinity, alignment: .top)
            .padding(.bottom, 36)
        }
        // A new page starts at the top instead of the previous offset.
        .id(services.modelDetailPage)
        .scrollContentBackground(.hidden)
        .modifier(SnapshotPresentation(vm: vm, client: services.client))
        .toolbar {
            ToolbarItem(placement: .navigation) {
                backButton
            }
            ToolbarItem(placement: .primaryAction) {
                SnapshotMenu(vm: vm, client: services.client)
            }
        }
        .task(id: modelID) { await vm.load(modelID: modelID, client: services.client) }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
            Task { await vm.load(modelID: modelID, client: services.client, preservingEdits: true) }
        }
    }

    @ViewBuilder
    private var page: some View {
        switch services.modelDetailPage {
        case nil:
            Header(model: vm.model)
            TopPage(vm: vm, client: services.client) { services.modelDetailPage = $0 }
        case .profiles:
            ProfilesTab(
                vm: vm,
                presetStore: services.presetBundle,
                client: services.client,
                serverDefaults: vm.serverDefaultSampling,
                // Deep-link to the Server tab's Default Profile
                // section. Setting the anchor *before* the section
                // means ContentScaffold's `.task(id:)` sees both
                // pieces in one go and scrolls without a noop pass.
                onEditServer: {
                    services.requestedServerAnchor = .defaultProfile
                    services.requestedSection = .server
                }
            )
            .padding(.top, 14)
        case .acceleration:
            EnginePage(vm: vm) {
                VStack(alignment: .leading, spacing: 16) {
                    if let drafterError = vm.model?.drafterError {
                        HintLine(text: drafterError, icon: "exclamationmark.triangle")
                            .padding(.horizontal, 28)
                    }
                    AccelerationSection(vm: vm, client: services.client)
                    if vm.prefillHelperSupported {
                        PrefillAcceleratorGroup(vm: vm, client: services.client) {
                            // Pairing lives in the web dashboard's Cluster tab.
                            let config = services.config
                            if let url = MenubarController.webAdminURL(
                                host: config.host, port: config.port, apiKey: config.apiKey,
                                redirect: "/admin/dashboard?tab=cluster"
                            ) {
                                NSWorkspace.shared.open(url)
                            }
                        }
                    }
                }
            }
        case .memory:
            EnginePage(vm: vm) { MemorySavingSection(vm: vm, client: services.client) }
        case .advanced:
            AdvancedPage(vm: vm, client: services.client)
        case .experimental:
            EnginePage(vm: vm) { ExperimentalSection(vm: vm, client: services.client) }
        }
    }

    @ViewBuilder
    private var backButton: some View {
        Button {
            if services.modelDetailPage != nil {
                services.modelDetailPage = nil
            } else {
                services.modelDetailID = nil
            }
        } label: {
            Label(services.modelDetailPage == nil
                  ? String(localized: "settings.header.back_to_models",
                           defaultValue: "Back to Models",
                           comment: "Back button label at the top of the per-model settings screen")
                  : String(localized: "settings.header.back_to_model",
                           defaultValue: "Back to Model Settings",
                           comment: "Back button label on a per-model settings sub-page"),
                  systemImage: "chevron.left")
                .labelStyle(.iconOnly)
        }
    }
}

// MARK: - Header

private struct Header: View {
    let model: ModelDTO?
    @Environment(\.omlxTheme) private var theme

    var body: some View {
        HStack(spacing: 12) {
            ModelIconTile(modelType: model?.modelType, size: 44)
            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 4) {
                    Text(model?.displayTitle ?? "—")
                        .font(.omlxText(DesignTokens.FontSize.title2, weight: .semibold))
                        .foregroundStyle(theme.text)
                        .lineLimit(1)
                        .truncationMode(.tail)
                    if let id = model?.id {
                        CopyIconButton(value: id)
                    }
                }
                if let m = model {
                    Text([m.idNotInTitle, m.estimatedSizeFormatted ?? formatBytes(m.estimatedSize)]
                        .compactMap { $0 }
                        .joined(separator: " · "))
                        .font(.omlxText(DesignTokens.FontSize.subheadline))
                        .foregroundStyle(theme.textSecondary)
                        .lineLimit(1)
                        .truncationMode(.middle)
                }
            }
            .layoutPriority(1)
            Spacer()
        }
        .padding(.horizontal, 14)
        .padding(.bottom, 10)
    }
}


// MARK: - Snapshot actions (reset / optimal / recipe)

/// Toolbar pull-down for the whole-model snapshot actions. Every item opens
/// a dialog first, so each title ends with an ellipsis.
private struct SnapshotMenu: View {
    let vm: ModelSettingsScreenVM
    let client: OMLXClient

    var body: some View {
        HStack(spacing: 6) {
            if vm.isApplyingSettings {
                ProgressView().controlSize(.small)
            }
            Menu {
                Button(String(localized: "settings.actions.optimal",
                              defaultValue: "Apply Optimal Settings…",
                              comment: "Menu item that lists the best omlx.ai benchmark settings for this device and model")) {
                    Task { await vm.loadOptimalCandidates(client: client) }
                }
                Button(String(localized: "settings.actions.recipe",
                              defaultValue: "Apply Custom Recipe…",
                              comment: "Menu item that opens the paste-a-recipe sheet")) {
                    vm.applyError = nil
                    vm.applyOutcome = .recipeInput
                }
                Divider()
                Button(String(localized: "settings.actions.reset",
                              defaultValue: "Reset to Defaults…",
                              comment: "Menu item that returns every setting of the model to its default"),
                       role: .destructive) {
                    vm.pendingReset = true
                }
            } label: {
                Label(String(localized: "settings.actions.menu",
                             defaultValue: "Settings Actions",
                             comment: "Toolbar menu holding the reset, optimal and recipe actions"),
                      systemImage: "ellipsis.circle")
            }
            .help(String(localized: "settings.actions.menu",
                         defaultValue: "Settings Actions",
                         comment: "Toolbar menu holding the reset, optimal and recipe actions"))
            .disabled(vm.isApplyingSettings)
        }
    }
}

/// Reset confirmation and the optimal / recipe sheet, driven by VM state
/// that `SnapshotMenu` sets.
private struct SnapshotPresentation: ViewModifier {
    let vm: ModelSettingsScreenVM
    let client: OMLXClient
    @Environment(\.omlxTheme) private var theme

    func body(content: Content) -> some View {
        content
            .confirmationDialog(
                String(localized: "settings.actions.reset.confirm_title",
                       defaultValue: "Reset every setting of this model?",
                       comment: "Confirmation dialog title before resetting all model settings"),
                isPresented: Binding(
                    get: { vm.pendingReset },
                    set: { if !$0 { vm.pendingReset = false } }
                ),
                titleVisibility: .visible
            ) {
                Button(String(localized: "settings.actions.reset.confirm_button",
                              defaultValue: "Reset",
                              comment: "Destructive button inside the reset-settings confirmation dialog"),
                       role: .destructive) {
                    vm.pendingReset = false
                    Task { await vm.resetDefaults(client: client) }
                }
                Button(String(localized: "common.cancel",
                              defaultValue: "Cancel",
                              comment: "Generic cancel button"),
                       role: .cancel) { vm.pendingReset = false }
            } message: {
                Text(String(localized: "settings.actions.reset.confirm_message",
                            defaultValue: "Sampling, acceleration, pinned/default flags, aliases and the display name all return to their defaults.",
                            comment: "Body text inside the reset-settings confirmation dialog"))
            }
            .sheet(isPresented: Binding(
                get: { vm.applyOutcome != nil },
                set: { if !$0 && !vm.isApplyingSettings { vm.applyOutcome = nil } }
            )) {
                SettingsApplySheet(vm: vm, client: client)
                    .environment(\.omlxTheme, theme)
            }
    }
}

private struct SettingsApplySheet: View {
    let vm: ModelSettingsScreenVM
    let client: OMLXClient
    @Environment(\.omlxTheme) private var theme
    @State private var recipeText = ""

    private static let benchmarksURL = URL(string: "https://omlx.ai/benchmarks/performance")!

    var body: some View {
        Group {
            switch vm.applyOutcome {
            case .optimalCandidates(let candidates):
                candidatesBody(candidates)
            case .optimal(let result):
                resultBody(result, fromRecipe: false)
            case .recipe(let result):
                resultBody(result, fromRecipe: true)
            case .recipeInput, nil:
                inputBody
            }
        }
        .padding(20)
        .frame(width: 560)
        .background(theme.windowBg)
    }

    private var closeButton: some View {
        Button(String(localized: "common.close",
                      defaultValue: "Close",
                      comment: "Generic close button")) { vm.applyOutcome = nil }
            .buttonStyle(.omlx(.primary, size: .small))
            .disabled(vm.isApplyingSettings)
    }

    @ViewBuilder
    private var errorLine: some View {
        if let error = vm.applyError {
            Text(error)
                .font(.omlxText(DesignTokens.FontSize.callout))
                .foregroundStyle(theme.redDot)
                .textSelection(.enabled)
        }
    }

    private var inputBody: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text(String(localized: "settings.apply.recipe.title",
                        defaultValue: "Apply custom recipe",
                        comment: "Title of the paste-a-recipe sheet"))
                .font(.omlxText(DesignTokens.FontSize.title2, weight: .semibold))
                .foregroundStyle(theme.text)
            Text(String(localized: "settings.apply.recipe.hint",
                        defaultValue: "Paste a recipe copied from the Recipe row of a benchmark detail page on omlx.ai.",
                        comment: "Hint explaining where a settings recipe can be copied from"))
                .font(.omlxText(DesignTokens.FontSize.callout))
                .foregroundStyle(theme.textSecondary)
            linkButton(Self.benchmarksURL,
                       title: String(localized: "settings.apply.result.open_search",
                                     defaultValue: "Open community benchmarks",
                                     comment: "Link button that opens the omlx.ai performance leaderboard"))
            TextEditor(text: $recipeText)
                .font(.omlxMono(DesignTokens.FontSize.subheadline))
                .scrollContentBackground(.hidden)
                .frame(height: 110)
                .padding(6)
                .background(theme.inputBg)
                .overlay(
                    RoundedRectangle(cornerRadius: 6, style: .continuous)
                        .strokeBorder(theme.inputBorder, lineWidth: 0.5)
                )
            errorLine
            HStack(spacing: 10) {
                if vm.isApplyingSettings {
                    ProgressView().controlSize(.small)
                    Text(String(localized: "settings.apply.recipe.applying",
                                defaultValue: "Applying the recipe...",
                                comment: "Progress text while a pasted recipe is being applied"))
                        .font(.omlxText(DesignTokens.FontSize.callout))
                        .foregroundStyle(theme.textSecondary)
                }
                Spacer()
                Button(String(localized: "common.cancel",
                              defaultValue: "Cancel",
                              comment: "Generic cancel button")) { vm.applyOutcome = nil }
                    .buttonStyle(.omlx(.normal, size: .small))
                    .disabled(vm.isApplyingSettings)
                Button(String(localized: "settings.apply.recipe.apply",
                              defaultValue: "Apply",
                              comment: "Primary button of the paste-a-recipe sheet")) {
                    Task { await vm.applyRecipe(recipeText, client: client) }
                }
                .buttonStyle(.omlx(.primary, size: .small))
                .disabled(recipeText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                          || vm.isApplyingSettings)
            }
        }
    }

    @ViewBuilder
    private func candidatesBody(_ candidates: OptimalCandidatesDTO?) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            Text(String(localized: "settings.apply.result.title_optimal",
                        defaultValue: "Optimal settings from omlx.ai",
                        comment: "Title of the optimal-settings sheet"))
                .font(.omlxText(DesignTokens.FontSize.title2, weight: .semibold))
                .foregroundStyle(theme.text)
            if let candidates {
                if candidates.found {
                    Text(String(localized: "settings.apply.choose.hint",
                                defaultValue: "Pick a benchmark result to apply its settings. Rows are the best matches for this chip and model with the same or less memory, at a 4k prompt.",
                                comment: "Hint above the benchmark candidate list"))
                        .font(.omlxText(DesignTokens.FontSize.callout))
                        .foregroundStyle(theme.textSecondary)
                    ScrollView {
                        VStack(alignment: .leading, spacing: 12) {
                            candidateGroup(
                                String(localized: "settings.apply.choose.group_pp",
                                       defaultValue: "Best prompt processing (PP)",
                                       comment: "Label above the candidates ranked by prompt processing speed"),
                                rows: candidates.byPp)
                            candidateGroup(
                                String(localized: "settings.apply.choose.group_tg",
                                       defaultValue: "Best token generation (TG)",
                                       comment: "Label above the candidates ranked by token generation speed"),
                                rows: candidates.byTg)
                        }
                    }
                    .frame(maxHeight: 360)
                } else {
                    noneBody(searchUrl: candidates.searchUrl)
                }
                errorLine
            } else if let error = vm.applyError {
                Text(error)
                    .font(.omlxText(DesignTokens.FontSize.callout))
                    .foregroundStyle(theme.redDot)
                    .textSelection(.enabled)
            } else {
                HStack(spacing: 10) {
                    ProgressView().controlSize(.small)
                    Text(String(localized: "settings.apply.optimal.loading",
                                defaultValue: "Fetching the best benchmark results from omlx.ai...",
                                comment: "Progress text while omlx.ai candidates are fetched"))
                        .font(.omlxText(DesignTokens.FontSize.callout))
                        .foregroundStyle(theme.textSecondary)
                }
                .padding(.vertical, 12)
            }
            HStack(spacing: 10) {
                if vm.isApplyingSettings, candidates != nil {
                    ProgressView().controlSize(.small)
                    Text(String(localized: "settings.apply.optimal.applying",
                                defaultValue: "Applying the benchmark settings...",
                                comment: "Progress text while a chosen benchmark snapshot is applied"))
                        .font(.omlxText(DesignTokens.FontSize.callout))
                        .foregroundStyle(theme.textSecondary)
                }
                Spacer()
                closeButton
            }
        }
    }

    @ViewBuilder
    private func candidateGroup(_ label: String, rows: [OptimalCandidateDTO]) -> some View {
        if !rows.isEmpty {
            VStack(alignment: .leading, spacing: 6) {
                Text(label)
                    .font(.omlxText(DesignTokens.FontSize.subheadline, weight: .semibold))
                    .foregroundStyle(theme.textSecondary)
                ForEach(rows) { row in
                    HStack(alignment: .center, spacing: 10) {
                        VStack(alignment: .leading, spacing: 3) {
                            if let urlText = row.benchmarkUrl, let url = URL(string: urlText) {
                                linkButton(url, title: urlText)
                            } else {
                                Text(row.benchmarkId)
                                    .font(.omlxMono(DesignTokens.FontSize.subheadline))
                                    .foregroundStyle(theme.text)
                            }
                            Text(ModelSettingsScreenVM.candidateStats(
                                pp: row.ppTps, tg: row.tgTps, memoryGb: row.memoryGb,
                                quantization: row.quantization, omlxVersion: row.omlxVersion))
                                .font(.omlxMono(DesignTokens.FontSize.subheadline))
                                .foregroundStyle(theme.textSecondary)
                        }
                        Spacer()
                        Button(String(localized: "settings.apply.recipe.apply",
                                      defaultValue: "Apply",
                                      comment: "Primary button of the paste-a-recipe sheet")) {
                            Task { await vm.applyOptimalCandidate(row.benchmarkId, client: client) }
                        }
                        .buttonStyle(.omlx(.primary, size: .small))
                        .disabled(vm.isApplyingSettings)
                    }
                    .padding(10)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(theme.groupBg)
                    .overlay(
                        RoundedRectangle(cornerRadius: 6, style: .continuous)
                            .strokeBorder(theme.groupBorder, lineWidth: 0.5)
                    )
                    .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                }
            }
        }
    }

    @ViewBuilder
    private func noneBody(searchUrl: String?) -> some View {
        Text(String(localized: "settings.apply.result.none_title",
                    defaultValue: "No benchmark result matches this device and model.",
                    comment: "Headline when omlx.ai has no benchmark for the current device and model"))
            .font(.omlxText(DesignTokens.FontSize.body, weight: .medium))
            .foregroundStyle(theme.text)
        Text(String(localized: "settings.apply.result.none_body",
                    defaultValue: "Find a similar model on the community benchmarks and apply its recipe with Apply custom recipe.",
                    comment: "Guidance shown when no matching benchmark exists"))
            .font(.omlxText(DesignTokens.FontSize.callout))
            .foregroundStyle(theme.textSecondary)
        linkButton(URL(string: searchUrl ?? "") ?? Self.benchmarksURL,
                   title: String(localized: "settings.apply.result.open_search",
                                 defaultValue: "Open community benchmarks",
                                 comment: "Link button that opens the omlx.ai performance leaderboard"))
    }

    @ViewBuilder
    private func resultBody(_ result: SettingsApplyResultDTO, fromRecipe: Bool) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            Text(fromRecipe
                 ? String(localized: "settings.apply.result.title_recipe",
                          defaultValue: "Custom recipe applied",
                          comment: "Title of the result sheet after applying a pasted recipe")
                 : String(localized: "settings.apply.result.title_optimal",
                          defaultValue: "Optimal settings from omlx.ai",
                          comment: "Title of the optimal-settings sheet"))
                .font(.omlxText(DesignTokens.FontSize.title2, weight: .semibold))
                .foregroundStyle(theme.text)
            Text(result.changed == false
                 ? String(localized: "settings.apply.result.no_change",
                          defaultValue: "Settings already matched; nothing changed.",
                          comment: "Result line when the snapshot equals the current settings")
                 : (fromRecipe
                    ? String(localized: "settings.apply.result.done_recipe",
                             defaultValue: "The settings below were applied from the recipe!",
                             comment: "Result line after a pasted recipe was applied")
                    : String(localized: "settings.apply.result.done_optimal",
                             defaultValue: "The settings below were applied from the selected benchmark!",
                             comment: "Result line after a chosen benchmark snapshot was applied")))
                .font(.omlxText(DesignTokens.FontSize.body, weight: .medium))
                .foregroundStyle(theme.text)
            if let urlText = result.benchmarkUrl, let url = URL(string: urlText) {
                linkButton(url, title: urlText)
                Text(ModelSettingsScreenVM.candidateStats(
                    pp: result.ppTps, tg: result.tgTps,
                    quantization: result.quantization, omlxVersion: result.omlxVersion))
                    .font(.omlxMono(DesignTokens.FontSize.subheadline))
                    .foregroundStyle(theme.textSecondary)
            }
            let skipped = ModelSettingsScreenVM.summarizeSkipped(result.skipped)
            if !skipped.isEmpty {
                VStack(alignment: .leading, spacing: 4) {
                    Text(String(localized: "settings.apply.result.skipped",
                                defaultValue: "Skipped on this machine",
                                comment: "Label above the list of features the server dropped while applying a snapshot"))
                        .font(.omlxText(DesignTokens.FontSize.callout, weight: .semibold))
                        .foregroundStyle(theme.warningText)
                    ForEach(skipped, id: \.self) { line in
                        Text(line)
                            .font(.omlxText(DesignTokens.FontSize.callout))
                            .foregroundStyle(theme.warningText)
                    }
                }
                .padding(10)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(theme.warningBg)
                .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
            }
            Text(String(localized: "settings.apply.result.applied",
                        defaultValue: "Applied settings",
                        comment: "Label above the JSON of the applied settings"))
                .font(.omlxText(DesignTokens.FontSize.subheadline, weight: .medium))
                .foregroundStyle(theme.textSecondary)
            ScrollView {
                Text(ModelSettingsScreenVM.appliedJSON(result.applied))
                    .font(.omlxMono(DesignTokens.FontSize.subheadline))
                    .foregroundStyle(theme.text)
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            .frame(height: 220)
            .padding(8)
            .background(theme.codeBg)
            .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
            if result.requiresReload == true {
                Text(String(localized: "settings.apply.result.reload_note",
                            defaultValue: "The model will use the new settings after its next load.",
                            comment: "Note shown when applied settings only take effect at model load"))
                    .font(.omlxText(DesignTokens.FontSize.callout))
                    .foregroundStyle(theme.textSecondary)
            }
            HStack {
                Spacer()
                closeButton
            }
        }
    }

    private func linkButton(_ url: URL, title: String) -> some View {
        Button {
            NSWorkspace.shared.open(url)
        } label: {
            Label(title, systemImage: "arrow.up.right.square")
                .lineLimit(1)
                .truncationMode(.middle)
        }
        .buttonStyle(.omlx(.plain, size: .small))
    }
}

// MARK: - Profiles tab

private struct ProfilesTab: View {
    var vm: ModelSettingsScreenVM
    /// Source of `.preset` chips — the shipped JSON bundle, refreshable
    /// from omlx.ai via `POST /api/presets/refresh`. Replaces the legacy
    /// `vm.templates.filter { isBuiltin }` source after Phase 1 retired
    /// the server-side builtin templates.
    let presetStore: PresetBundleStore
    let client: OMLXClient
    /// Optional binding to a Server-Defaults DTO surfaced read-only at
    /// the bottom of the tab. Lives on the parent (a `@State`-
    /// owned VM) so Phase 3's Server screen and this tab share state.
    var serverDefaults: GlobalSettingsDTO.SamplingDTO?
    /// Action handler for "Edit on Server →" link in the Server
    /// Defaults section. Lifted by the parent so we don't introduce a
    /// hard dep on AppServices from inside this view.
    var onEditServer: () -> Void

    /// Currently previewed chip (overrides the active-state detail card).
    @State private var preview: ActiveProfileState.NamedProfileRef? = nil
    /// Save-as popover state. Non-nil → popover visible. Pre-set + switchable
    /// scope per chat2.md decisions.
    @State private var saveAsName: String = ""
    @State private var saveAsScope: ProfileScope = .global
    @State private var saveAsOpen: Bool = false

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            // Active state banner — three variants (working / named / defaults).
            ActiveProfileBanner(
                state: vm.displayProfileState,
                isSlim: false,
                onUpdateBasedOn: {
                    if case .working(let basedOn) = vm.activeProfileState, let basedOn {
                        Task {
                            await vm.updateProfileWithWorking(
                                scope: basedOn.scope, name: basedOn.name, client: client
                            )
                        }
                    }
                },
                onSaveAsNew: { openSaveAs(scope: .model) },
                onRevert: {
                    Task { await vm.revertWorking(client: client) }
                }
            )

            if saveAsOpen {
                SaveAsPopover(
                    name: $saveAsName,
                    scope: $saveAsScope,
                    onCommit: {
                        Task {
                            await vm.saveWorkingAs(
                                scope: saveAsScope, name: saveAsName, client: client
                            )
                            saveAsOpen = false
                        }
                    },
                    onCancel: { saveAsOpen = false }
                )
            }

            ProfileGroup(
                scope: .preset,
                label: String(localized: "settings.profiles.preset.label",
                              defaultValue: "Preset Profiles",
                              comment: "Section label above the bundled preset profiles chip group"),
                names: presetStore.entries.map(\.name),
                activeName: vm.activeProfileState.activeName(in: .preset),
                basedOnName: vm.activeProfileState.basedOnName(in: .preset),
                previewName: preview?.scope == .preset ? preview?.name : nil,
                canSaveCurrent: false,
                onSelect: { previewChip(scope: .preset, name: $0) },
                onSaveCurrent: { },
                onRefresh: {
                    Task { await presetStore.refresh(client: client) }
                },
                isRefreshing: presetStore.isRefreshing
            )

            ProfileGroup(
                scope: .global,
                label: String(localized: "settings.profiles.global.label",
                              defaultValue: "Global Profiles",
                              comment: "Section label above the user-defined global profile templates chip group"),
                names: vm.templates.filter { $0.templateScope == .global }.map(\.name),
                displayNames: Dictionary(uniqueKeysWithValues: vm.templates.map { ($0.name, $0.displayName) }),
                activeName: vm.activeProfileState.activeName(in: .global),
                basedOnName: vm.activeProfileState.basedOnName(in: .global),
                previewName: preview?.scope == .global ? preview?.name : nil,
                canSaveCurrent: true,
                onSelect: { previewChip(scope: .global, name: $0) },
                onSaveCurrent: { openSaveAs(scope: .global) },
                onRename: { original, renamed in
                    Task { await vm.renameTemplate(from: original, to: renamed, client: client) }
                }
            )

            ProfileGroup(
                scope: .model,
                label: String(localized: "settings.profiles.model.label",
                              defaultValue: "Model Profiles · \(vm.model?.id ?? vm.modelID)",
                              comment: "Section label for the per-model profile chip group; placeholder is the model id"),
                names: vm.profiles
                    .filter { profile in
                        profile.exposeAsModel == true || profile.matchingTemplate(in: vm.templates) == nil
                    }
                    .map(\.name),
                displayNames: Dictionary(uniqueKeysWithValues: vm.profiles.map { ($0.name, $0.displayName) }),
                activeName: vm.activeProfileState.activeName(in: .model),
                basedOnName: vm.activeProfileState.basedOnName(in: .model),
                previewName: preview?.scope == .model ? preview?.name : nil,
                canSaveCurrent: true,
                onSelect: { previewChip(scope: .model, name: $0) },
                onSaveCurrent: { openSaveAs(scope: .model) },
                onRename: { original, renamed in
                    Task { await vm.renameModelProfile(from: original, to: renamed, client: client) }
                }
            )

            detailCard

            SectionHeader(
                String(localized: "settings.profiles.server_defaults.title",
                       defaultValue: "Server Defaults",
                       comment: "Section header above the read-only Server Defaults card"),
                subtitle: String(localized: "settings.profiles.server_defaults.subtitle",
                                 defaultValue: "Used when no profile is set, or when a profile leaves a field empty",
                                 comment: "Subtitle explaining the role of the Server Defaults profile")
            ) {
                Button(String(localized: "settings.profiles.edit_on_server",
                              defaultValue: "Edit on Server →",
                              comment: "Plain link button that deep-links to the Server screen's Default Profile section")) {
                    onEditServer()
                }
                    .buttonStyle(.omlx(.plain, size: .small))
            }
            ProfileDetailCard(
                name: String(localized: "settings.profiles.server_default.name",
                             defaultValue: "Server Default Profile",
                             comment: "Display name of the synthesized 'Server Default' profile card"),
                scope: nil,
                settings: serverDefaultsAsDict(serverDefaults),
                isActive: false,
                isWorking: false,
                basedOn: nil,
                isWorkingBase: false,
                compact: true,
                hasWorking: false
            )
        }
    }

    @ViewBuilder
    private var detailCard: some View {
        if let preview, let tpl = lookupSettings(scope: preview.scope, name: preview.name) {
            ProfileDetailCard(
                name: vm.profileDisplayName(scope: preview.scope, name: preview.name),
                scope: preview.scope,
                settings: tpl,
                isActive: vm.activeProfileState.activeName(in: preview.scope) == preview.name,
                isWorking: false,
                basedOn: nil,
                isWorkingBase: vm.activeProfileState.basedOnName(in: preview.scope) == preview.name,
                compact: false,
                hasWorking: vm.profileDirty,
                onApply: {
                    Task {
                        if preview.scope == .preset,
                           let entry = presetStore.entries
                                .first(where: { $0.name == preview.name }) {
                            await vm.applyPreset(entry, client: client)
                        } else {
                            await vm.applyChip(
                                scope: preview.scope, name: preview.name, client: client
                            )
                        }
                        self.preview = nil
                    }
                },
                onUpdateFromWorking: preview.scope != .preset
                    ? {
                        Task {
                            await vm.updateProfileWithWorking(
                                scope: preview.scope, name: preview.name, client: client
                            )
                            self.preview = nil
                        }
                    }
                    : nil,
                onDelete: preview.scope == .preset ? nil : {
                    Task {
                        await deleteChip(scope: preview.scope, name: preview.name)
                        self.preview = nil
                    }
                },
                onClosePreview: { self.preview = nil },
                exposeAsModel: modelProfile(scope: preview.scope, named: preview.name)?.exposeAsModel ?? false,
                exposedModelId: modelProfile(scope: preview.scope, named: preview.name)?.modelId,
                hasEngineFields: modelProfile(scope: preview.scope, named: preview.name)?.hasEngineFields ?? false,
                onToggleExpose: preview.scope == .model
                    ? { exposed in
                        Task {
                            await vm.setExposeAsModel(
                                name: preview.name, exposed: exposed, client: client
                            )
                        }
                    }
                    : nil
            )
        } else {
            // No preview → show the active state's detail.
            switch vm.activeProfileState {
            case .working(let basedOn):
                ProfileDetailCard(
                    name: String(localized: "settings.profiles.working.name",
                                 defaultValue: "Working profile",
                                 comment: "Display name for the in-progress (unsaved) working profile detail card"),
                    scope: basedOn?.scope,
                    settings: vm.currentSettingsDict(),
                    isActive: true,
                    isWorking: true,
                    basedOn: basedOn.map {
                        .init(scope: $0.scope, name: vm.profileDisplayName(scope: $0.scope, name: $0.name))
                    },
                    isWorkingBase: false,
                    compact: false,
                    hasWorking: true
                )
            case .named(let scope, let name):
                let settings = lookupSettings(scope: scope, name: name) ?? [:]
                ProfileDetailCard(
                    name: vm.profileDisplayName(scope: scope, name: name),
                    scope: scope,
                    settings: settings,
                    isActive: true,
                    isWorking: false,
                    basedOn: nil,
                    isWorkingBase: false,
                    compact: false,
                    hasWorking: false,
                    exposeAsModel: modelProfile(scope: scope, named: name)?.exposeAsModel ?? false,
                    exposedModelId: modelProfile(scope: scope, named: name)?.modelId,
                    hasEngineFields: modelProfile(scope: scope, named: name)?.hasEngineFields ?? false,
                    onToggleExpose: scope == .model
                        ? { exposed in
                            Task {
                                await vm.setExposeAsModel(
                                    name: name, exposed: exposed, client: client
                                )
                            }
                        }
                        : nil
                )
            case .defaults:
                ProfileDetailCard(
                    name: String(localized: "settings.profiles.no_profile.name",
                                 defaultValue: "No profile",
                                 comment: "Display name shown in the profile detail card when no profile is active"),
                    scope: nil,
                    settings: serverDefaultsAsDict(serverDefaults),
                    isActive: true,
                    isWorking: false,
                    basedOn: nil,
                    isWorkingBase: false,
                    compact: false,
                    hasWorking: false
                )
            }
        }
    }

    /// Per-model profile DTO lookup — source of the expose-as-model state
    /// and the derived model ID shown on the detail card.
    private func modelProfile(scope: ProfileScope, named name: String) -> ProfileDTO? {
        if scope == .model { return vm.profiles.first { $0.name == name } }
        return vm.profiles.first { $0.matchingTemplate(in: vm.templates)?.name == name }
    }

    private func previewChip(scope: ProfileScope, name: String) {
        // Toggle off when re-clicking the same chip.
        if preview?.scope == scope && preview?.name == name {
            preview = nil
        } else {
            preview = .init(scope: scope, name: name)
        }
    }

    private func openSaveAs(scope: ProfileScope) {
        saveAsScope = scope
        saveAsName = vm.suggestSaveAsName()
        saveAsOpen = true
    }

    private func deleteChip(scope: ProfileScope, name: String) async {
        do {
            switch scope {
            case .global:
                _ = try await client.deleteProfileTemplate(name: name)
            case .model:
                _ = try await client.deleteModelProfile(id: vm.modelID, name: name)
            case .preset:
                return
            }
            await vm.load(modelID: vm.modelID, client: client)
        } catch {
            // Surfaces via the screen's lastError banner — set on the VM.
            await MainActor.run { vm.lastError = error.omlxDescription }
        }
    }

    private func lookupSettings(scope: ProfileScope, name: String) -> [String: AnyCodable]? {
        switch scope {
        case .preset:
            return presetStore.entries.first(where: { $0.name == name })?.settings
        case .global:
            return vm.templates.first(where: { $0.name == name })?.settings
        case .model:
            return vm.profiles.first(where: { $0.name == name })?.settings
        }
    }

}

/// Translate the server's typed SamplingDTO into the loose dict the
/// ProfileDetailCard renders against. Keys match `ProfileSettingsKey`.
private func serverDefaultsAsDict(_ s: GlobalSettingsDTO.SamplingDTO?) -> [String: AnyCodable] {
    guard let s else { return [:] }
    return [
        ProfileSettingsKey.maxContextWindow:  AnyCodable(s.maxContextWindow),
        ProfileSettingsKey.maxTokens:         AnyCodable(s.maxTokens),
        ProfileSettingsKey.temperature:       AnyCodable(s.temperature),
        ProfileSettingsKey.topP:              AnyCodable(s.topP),
        ProfileSettingsKey.topK:              AnyCodable(s.topK),
        ProfileSettingsKey.repetitionPenalty: AnyCodable(s.repetitionPenalty),
    ]
}

private extension ActiveProfileState {
    /// Name of the active profile if it lives in the given scope, else nil.
    func activeName(in scope: ProfileScope) -> String? {
        if case .named(let s, let n) = self, s == scope { return n }
        return nil
    }

    /// Name of the "based on" reference if it lives in the given scope.
    func basedOnName(in scope: ProfileScope) -> String? {
        if case .working(let basedOn) = self, let basedOn, basedOn.scope == scope {
            return basedOn.name
        }
        return nil
    }
}

// ProfileChips / ChipView / FlowHStack / FlowLayout were the v1 layout
// of the Profiles tab. Replaced by ProfileGroup + ProfileViews.FlowLayout
// when the working-profile redesign landed.

// MARK: - Top page

private struct TopPage: View {
    @Bindable var vm: ModelSettingsScreenVM
    let client: OMLXClient
    let open: (ModelSettingsPage) -> Void

    var body: some View {
        ListGroup {
            pageRow(.profiles, symbol: "square.stack.3d.up.fill",
                    gradient: SquircleGradient.models, isLast: true)
        }

        BasicSection(vm: vm, client: client)

        if vm.showsGenerationSection {
            GenerationSection(vm: vm, client: client)
        }

        // System Settings style: rows without a header that open a page.
        ListGroup {
            if vm.showsEnginePages {
                pageRow(.acceleration, symbol: "bolt.fill",
                        gradient: SquircleGradient.performance)
                pageRow(.memory, symbol: "memorychip.fill",
                        gradient: SquircleGradient.downloads)
            }
            pageRow(.advanced, symbol: "gearshape.fill",
                    gradient: SquircleGradient.server,
                    isLast: !vm.showsEnginePages)
            if vm.showsEnginePages {
                pageRow(.experimental, symbol: "flask.fill",
                        gradient: SquircleGradient.quantization, isLast: true)
            }
        }
        .padding(.top, 14)
    }

    private func pageRow(
        _ page: ModelSettingsPage, symbol: String, gradient: [Color], isLast: Bool = false
    ) -> some View {
        let enginePage = page == .acceleration || page == .memory || page == .experimental
        return NavRow(label: page.title,
                      value: vm.summary(for: page),
                      isLast: isLast,
                      isDimmed: enginePage && !vm.effectiveExternalEngine.isEmpty,
                      action: { open(page) }) {
            Squircle(systemSymbol: symbol, gradient: gradient)
        }
    }
}

private struct BasicSection: View {
    @Bindable var vm: ModelSettingsScreenVM
    let client: OMLXClient

    var body: some View {
        SectionHeader(String(localized: "settings.basic.section",
                             defaultValue: "Basic Settings",
                             comment: "Section header above the Basic tab fields"))

        // These are per-model fields (never stored in profiles), so each
        // one saves on commit. Context Window and Enable Thinking are the
        // profile exceptions.
        ListGroup {
            Row(label: String(localized: "settings.basic.alias.label",
                              defaultValue: "Model Alias",
                              comment: "Row label for the model alias field"),
                sublabel: String(localized: "settings.basic.alias.sub",
                                 defaultValue: "API requests can also call this model by its alias instead of the model name.",
                                 comment: "Sublabel for the model alias field")) {
                TextInput(text: $vm.alias, placeholder: vm.modelID, mono: true, width: .controlMedium)
                    .onSubmit { Task { await vm.save(.alias, client: client) } }
            }
            // A GGUF's type comes from its file.
            if vm.model?.isGGUF != true {
                Row(label: String(localized: "settings.basic.model_type.label",
                                  defaultValue: "Model Type",
                                  comment: "Row label for the model type override popup")) {
                    Popup(
                        selection: vm.bind($vm.modelTypeOverride, save: { Task { await vm.save(.modelType, client: client) } }),
                        width: .controlMedium,
                        options: ModelSettingsScreenVM.modelTypeOptions
                    )
                }
            }
            if vm.showsEmbeddingContextWindow || vm.showsRerankerContextWindow {
                Row(label: String(localized: "settings.basic.context_window.label",
                                  defaultValue: "Context Window",
                                  comment: "Row label for the context window field"),
                    sublabel: vm.showsRerankerContextWindow
                        ? String(localized: "settings.basic.reranker_context_window.sub",
                                 defaultValue: "Used when a request does not set max_length. Jina rerankers read documents together up to this many tokens, other rerankers cut each query-document pair to this length.",
                                 comment: "Sublabel for the context window field of a reranker model")
                        : String(localized: "settings.basic.embedding_context_window.sub",
                                 defaultValue: "Longer inputs are truncated to this length when a request does not set max_length.",
                                 comment: "Sublabel for the context window field of an embedding model")) {
                    TextInput(text: vm.bindProfile($vm.contextLength), mono: true, suffix: "tk", width: .controlCompact)
                }
            }
            Row(label: String(localized: "settings.basic.ttl.label",
                              defaultValue: "TTL",
                              comment: "Row label for the idle-unload TTL field"),
                sublabel: String(localized: "settings.basic.ttl.sub",
                                 defaultValue: "Unloads the model automatically after it stays idle this long.",
                                 comment: "Sublabel for the idle-unload TTL field")) {
                TextInput(text: $vm.ttlSeconds,
                          placeholder: String(localized: "settings.basic.ttl.placeholder",
                                              defaultValue: "No TTL",
                                              comment: "Placeholder shown when no TTL is configured"),
                          mono: true, suffix: "s", width: .controlCompact)
                    .onSubmit { Task { await vm.save(.ttl, client: client) } }
            }
            Row(label: String(localized: "settings.advanced.pin_memory.label",
                              defaultValue: "Pin in memory",
                              comment: "Row label for the pin-in-memory toggle"),
                sublabel: String(localized: "settings.advanced.pin_memory.sub",
                                 defaultValue: "Keep this model resident between requests",
                                 comment: "Sublabel for the pin-in-memory toggle")) {
                RowSwitch(isOn: vm.bind($vm.isPinned, save: {
                    Task { await vm.save(.isPinned, client: client) }
                }))
            }
            Row(label: String(localized: "settings.advanced.favorite.label",
                              defaultValue: "Favorite",
                              comment: "Row label for the favorite toggle"),
                sublabel: String(localized: "settings.advanced.favorite.sub",
                                 defaultValue: "List this model first in model lists",
                                 comment: "Sublabel for the favorite toggle"),
                isLast: !showsThinking) {
                RowSwitch(isOn: vm.bind($vm.isFavorite, save: {
                    Task { await vm.save(.isFavorite, client: client) }
                }))
            }
            if showsThinking {
                Row(label: String(localized: "settings.advanced.enable_thinking.label",
                                  defaultValue: "Enable Thinking",
                                  comment: "Row label for the enable-thinking toggle"),
                    sublabel: vm.thinkingForced ? String(
                        localized: "settings.k2.thinking_hint",
                        defaultValue: "K2 uses reasoning effort. Use Thinking Budget to limit reasoning.")
                        : String(localized: "settings.advanced.enable_thinking.sub",
                                 defaultValue: "Enable reasoning/thinking mode for this model",
                                 comment: "Sublabel for the enable-thinking toggle"),
                    isLast: true) {
                    RowSwitch(isOn: vm.thinkingForced ? .constant(true) : vm.bindProfile($vm.enableThinking))
                        .disabled(vm.thinkingForced)
                }
            }
        }
    }

    private var showsThinking: Bool { vm.isLLMLike && !vm.isDiffusionModel }
}

private struct GenerationSection: View {
    @Bindable var vm: ModelSettingsScreenVM
    let client: OMLXClient

    var body: some View {
        SectionHeader(
            String(localized: "settings.generation.section",
                   defaultValue: "Generation Defaults",
                   comment: "Section header above the per-model sampling and length defaults"),
            subtitle: String(localized: "settings.generation.subtitle",
                             defaultValue: "Leave empty to use global defaults",
                             comment: "Subtitle explaining that empty generation fields fall back to the server defaults")
        ) {
            HStack(spacing: 6) {
                if vm.isLoadingGenerationDefaults {
                    ProgressView().controlSize(.small)
                }
                Button(String(localized: "settings.generation.load_defaults",
                              defaultValue: "Load Defaults",
                              comment: "Button that fills Generation Defaults from the model's own config files")) {
                    Task { await vm.loadGenerationDefaults(client: client) }
                }
                .buttonStyle(.omlx(.plain, size: .small))
                .disabled(vm.isLoadingGenerationDefaults)
            }
        }

        // Profile fields: edits auto-save after a short pause.
        ListGroup {
            Row(label: String(localized: "settings.basic.context_window.label",
                              defaultValue: "Context Window",
                              comment: "Row label for the context window field"),
                sublabel: String(localized: "settings.basic.context_window.sub",
                                 defaultValue: "Sets the total context size the model can handle. Longer prompts are rejected.",
                                 comment: "Sublabel for the context window field")) {
                TextInput(text: vm.bindProfile($vm.contextLength), mono: true, suffix: "tk", width: .controlCompact)
            }
            Row(label: String(localized: "settings.basic.max_tokens.label",
                              defaultValue: "Max Tokens",
                              comment: "Row label for the max generated tokens field"),
                sublabel: String(localized: "settings.basic.max_tokens.sub",
                                 defaultValue: "Limits how many tokens the model generates in one turn when the request does not set max_tokens.",
                                 comment: "Sublabel for the max generated tokens field")) {
                TextInput(text: vm.bindProfile($vm.maxTokens),
                          placeholder: String(localized: "settings.basic.max_tokens.placeholder",
                                              defaultValue: "Default",
                                              comment: "Placeholder shown when Max Tokens is empty (server default applies)"),
                          mono: true, width: .controlCompact)
            }
            Row(label: String(localized: "settings.basic.temperature.label",
                              defaultValue: "Temperature",
                              comment: "Row label for the sampling temperature field"),
                sublabel: String(localized: "settings.basic.temperature.sub",
                                 defaultValue: "Sampling randomness (≥ 0). 0 = deterministic.",
                                 comment: "Sublabel describing the temperature field range"),
                isLast: vm.isDiffusionModel) {
                TextInput(text: vm.bindProfile($vm.temperature), placeholder: "0.7", mono: true, width: .controlNarrow)
            }
            // The diffusion lane ignores the remaining sampling controls.
            if !vm.isDiffusionModel {
                Row(label: String(localized: "settings.basic.top_p.label",
                                  defaultValue: "Top P",
                                  comment: "Row label for the top-p nucleus sampling field"),
                    sublabel: String(localized: "settings.basic.top_p.sub",
                                     defaultValue: "Nucleus sampling cutoff (0 < p ≤ 1).",
                                     comment: "Sublabel describing the top-p valid range")) {
                    TextInput(text: vm.bindProfile($vm.topP), mono: true, width: .controlNarrow)
                }
                Row(label: String(localized: "settings.basic.top_k.label",
                                  defaultValue: "Top K",
                                  comment: "Row label for the top-k sampling field"),
                    sublabel: String(localized: "settings.basic.top_k.sub",
                                     defaultValue: "Limit candidates to top K (0 turns it off).",
                                     comment: "Sublabel describing the top-k field")) {
                    TextInput(text: vm.bindProfile($vm.topK), mono: true, width: .controlNarrow)
                }
                Row(label: String(localized: "settings.basic.min_p.label",
                                  defaultValue: "Min P",
                                  comment: "Row label for the min-p sampling field"),
                    sublabel: String(localized: "settings.basic.min_p.sub",
                                     defaultValue: "Minimum probability floor (0 ≤ p ≤ 1).",
                                     comment: "Sublabel describing the min-p field range")) {
                    TextInput(text: vm.bindProfile($vm.minP), mono: true, width: .controlNarrow)
                }
                Row(label: String(localized: "settings.basic.repetition_penalty.label",
                                  defaultValue: "Repetition Penalty",
                                  comment: "Row label for the repetition-penalty field"),
                    sublabel: vm.vlmMtpEnabled
                        ? vm.vlmMtpProcessorLockedReason
                        : String(localized: "settings.basic.repetition_penalty.sub",
                                 defaultValue: "Penalize repeated tokens (−2 to 2).",
                                 comment: "Sublabel describing repetition-penalty range")) {
                    TextInput(text: vm.bindProfile($vm.repetitionPenalty), mono: true, width: .controlNarrow)
                        .disabled(vm.vlmMtpEnabled)
                        .help(vm.vlmMtpEnabled ? vm.vlmMtpProcessorLockedReason : "")
                }
                Row(label: String(localized: "settings.basic.presence_penalty.label",
                                  defaultValue: "Presence Penalty",
                                  comment: "Row label for the presence-penalty field"),
                    sublabel: vm.vlmMtpEnabled
                        ? vm.vlmMtpProcessorLockedReason
                        : String(localized: "settings.basic.presence_penalty.sub",
                                 defaultValue: "Penalize tokens already present (−2 to 2).",
                                 comment: "Sublabel describing presence-penalty range")) {
                    TextInput(text: vm.bindProfile($vm.presencePenalty), mono: true, width: .controlNarrow)
                        .disabled(vm.vlmMtpEnabled)
                        .help(vm.vlmMtpEnabled ? vm.vlmMtpProcessorLockedReason : "")
                }
                Row(label: String(localized: "settings.advanced.force_sampling.label",
                                  defaultValue: "Force Sampling",
                                  comment: "Row label for the force-sampling toggle"),
                    sublabel: String(localized: "settings.advanced.force_sampling.sub",
                                     defaultValue: "Uses these Temperature, Top P and Top K values even when a client or agent requests different ones.",
                                     comment: "Sublabel for the force-sampling toggle"),
                    isLast: true) {
                    RowSwitch(isOn: vm.bindProfile($vm.forceSampling))
                }
            }
        }
    }
}

// MARK: - Advanced page

private struct AdvancedPage: View {
    @Bindable var vm: ModelSettingsScreenVM
    let client: OMLXClient

    @Environment(\.omlxTheme) private var theme

    private var showsLLMRows: Bool { vm.isLLMLike && !vm.isDiffusionModel }

    var body: some View {
        // Trust Remote Code and the external engine stay per-model (the
        // server excludes them from profiles) and save on commit. The other
        // rows are profile fields that auto-save after a short pause.
        ListGroup {
            if !vm.isDiffusionModel, let engines = vm.model?.externalEngines, !engines.isEmpty {
                ExternalEngineRow(vm: vm, client: client, engines: engines)
            }
            // Security-sensitive row — flagged red to match the HTML
            // editor's visual treatment. HF custom-code execution gives
            // the model author the ability to run arbitrary Python in
            // the server process; never propagated via profiles.
            Row(label: String(localized: "settings.advanced.trust_remote_code.label",
                              defaultValue: "Trust Remote Code",
                              comment: "Row label for the security-sensitive trust-remote-code toggle"),
                sublabel: String(localized: "settings.advanced.trust_remote_code.sub",
                                 defaultValue: "Execute HuggingFace custom model code. Only enable for models you trust. Per-model only — never inherited from profiles.",
                                 comment: "Sublabel describing the security implications of trust-remote-code"),
                isLast: !vm.isLLMLike) {
                RowSwitch(isOn: vm.bind($vm.trustRemoteCode, save: {
                    Task { await vm.save(.trustRemoteCode, client: client) }
                }))
                .tint(theme.redDot)
            }
            if showsLLMRows && vm.model?.activationFp16Supported == true {
                Row(label: String(localized: "settings.advanced.activation_fp16.label",
                                  defaultValue: "Float16 Activations",
                                  comment: "Row label for the load-time bfloat16 to float16 recast toggle"),
                    sublabel: vm.activationFp16ConflictReason ?? String(localized: "settings.advanced.activation_fp16.sub",
                                     defaultValue: "Converts the bfloat16 scales, norms and embeddings of this model to float16 at load. M1 and M2 GPUs emulate bfloat16, so prefill and decode run faster. Output can differ slightly from bfloat16.",
                                     comment: "Sublabel for the load-time bfloat16 to float16 recast toggle")) {
                    RowSwitch(isOn: vm.bind($vm.activationFp16Enabled, save: {
                        Task { await vm.save(.activationFp16, client: client) }
                    }))
                    .disabled(vm.activationFp16ConflictReason != nil && !vm.activationFp16Enabled)
                }
            }
            if showsLLMRows {
                Row(label: String(localized: "settings.advanced.thinking_budget.label",
                                  defaultValue: "Thinking Budget",
                                  comment: "Row label for the thinking budget field"),
                    sublabel: String(localized: "settings.advanced.thinking_budget.sub",
                                     defaultValue: "Limit thinking tokens for reasoning models. Forces end of thinking when exceeded.",
                                     comment: "Sublabel for the thinking budget field")) {
                    HStack(spacing: 8) {
                        if vm.thinkingBudgetEnabled {
                            TextInput(text: vm.bindProfile($vm.thinkingBudgetTokens),
                                      mono: true, suffix: "tk", width: .controlCompact)
                        }
                        RowSwitch(isOn: vm.bindProfile($vm.thinkingBudgetEnabled))
                    }
                }
            }
            // The cap applies to every generating engine, diffusion included.
            if vm.isLLMLike {
                Row(label: String(localized: "settings.advanced.gpu_power_limit.label",
                                  defaultValue: "GPU Power Limit",
                                  comment: "Row label for the per-model GPU power limit"),
                    sublabel: vm.gpuPowerLimitSupported
                        ? String(localized: "settings.advanced.gpu_power_limit.sub",
                                 defaultValue: "Caps GPU power for the whole Mac while this model generates, from 2 to 1000 W. It only helps below the usual draw. For example, an M5 Max uses about 25 W to generate an answer: 10 W saves about 40% energy per token and 5 W about half.",
                                 comment: "Sublabel for the per-model GPU power limit")
                        : GPUPowerGuide.unsupportedText,
                    isLast: !showsLLMRows) {
                    HStack(spacing: 8) {
                        if vm.limitGpuPower {
                            TextInput(text: vm.bindProfile($vm.gpuPowerLimitWatts),
                                      placeholder: "2-1000", mono: true, isNumeric: true,
                                      range: 2...1000, step: 1, suffix: "W",
                                      width: .controlCompact)
                        }
                        GPUPowerGuideButton()
                        // Unsupported GPUs can still turn an existing limit off.
                        RowSwitch(isOn: vm.bindProfile($vm.limitGpuPower))
                            .disabled(!vm.gpuPowerLimitSupported && !vm.limitGpuPower)
                    }
                }
            }
            if showsLLMRows {
                Row(label: String(localized: "settings.advanced.tool_result_limit.label",
                                  defaultValue: "Limit Tool Result Tokens",
                                  comment: "Row label for the tool-result token limit field"),
                    sublabel: String(localized: "settings.advanced.tool_result_limit.sub",
                                     defaultValue: "Truncate large tool results (e.g. file reads) to a token limit",
                                     comment: "Sublabel for the tool-result token limit field")) {
                    HStack(spacing: 8) {
                        if vm.limitToolResults {
                            TextInput(text: vm.bindProfile($vm.toolResultLimitTokens),
                                      placeholder: "4096",
                                      mono: true, suffix: "tk", width: .controlCompact)
                        }
                        RowSwitch(isOn: vm.bindProfile($vm.limitToolResults))
                    }
                }
                Row(label: String(localized: "settings.advanced.guided_grammar.label",
                                  defaultValue: "Guided Grammar",
                                  comment: "Row label for the default guided grammar toggle"),
                    sublabel: vm.vlmMtpEnabled
                        ? vm.vlmMtpProcessorLockedReason
                        : String(localized: "settings.advanced.guided_grammar.sub",
                                 defaultValue: "Apply an EBNF grammar by default for this model.",
                                 comment: "Sublabel for the default guided grammar toggle")) {
                    RowSwitch(isOn: vm.bindProfile(Binding(
                        get: { vm.guidedGrammarEnabled },
                        set: { on in
                            vm.guidedGrammarEnabled = on
                            if !on { vm.guidedGrammar = "" }
                        }
                    )))
                    .disabled(vm.vlmMtpEnabled && !vm.guidedGrammarEnabled)
                    .help(vm.vlmMtpEnabled ? vm.vlmMtpProcessorLockedReason : "")
                }
                if vm.guidedGrammarEnabled {
                    FreeRow {
                        GrammarEditor(text: vm.bindProfile($vm.guidedGrammar))
                    }
                }
                Row(label: String(localized: "settings.advanced.reasoning_parser.label",
                                  defaultValue: "Reasoning Parser",
                                  comment: "Row label for the reasoning-parser override field"),
                    sublabel: String(localized: "settings.advanced.reasoning_parser.sub",
                                     defaultValue: "Override the chain-of-thought parser. Leave empty to use the model's default.",
                                     comment: "Sublabel for the reasoning-parser override field"),
                    isLast: true) {
                    TextInput(text: vm.bindProfile($vm.reasoningParser),
                              placeholder: "auto", mono: true, width: .controlCompact)
                }
            }
        }
        .padding(.top, 14)

        if vm.isLLMLike {
            SectionHeader(
                String(localized: "settings.advanced.chat_template.section",
                       defaultValue: "Chat Template Kwargs",
                       comment: "Section header above the chat-template kwargs editor"),
                subtitle: String(localized: "settings.advanced.chat_template.subtitle",
                                 defaultValue: "Forwarded to the model's chat template. Toggle Force to override per-request values.",
                                 comment: "Subtitle for the chat-template kwargs section")
            )
            ChatTemplateKwargsEditor(vm: vm, client: client)
        }

        if showsLLMRows {
            SectionHeader(
                String(localized: "settings.advanced.lora_adapter.section",
                       defaultValue: "LoRA Adapter",
                       comment: "Section header above the LoRA adapter picker"),
                subtitle: String(localized: "settings.advanced.lora_adapter.subtitle",
                                 defaultValue: "Apply a LoRA adapter from the model folders on top of these weights.",
                                 comment: "Subtitle for the LoRA adapter section")
            )
            ListGroup {
                Row(label: String(localized: "settings.advanced.lora_adapter.label",
                                  defaultValue: "Adapter",
                                  comment: "Row label for the LoRA adapter picker"),
                    sublabel: vm.loraAdapterDetail,
                    isLast: true) {
                    Popup(
                        selection: vm.bindProfile($vm.loraAdapter),
                        width: .controlWide,
                        options: vm.loraAdapterOptions()
                    )
                }
            }
        }

        if vm.embeddingAudioSupported {
            SectionHeader(String(localized: "settings.advanced.embedding_audio.section",
                                 defaultValue: "Audio",
                                 comment: "Section header above the embedding audio-input settings"))
            ListGroup {
                Row(label: String(localized: "settings.advanced.embedding_audio.label",
                                  defaultValue: "Audio Input",
                                  comment: "Row label for the embedding audio-input toggle"),
                    sublabel: String(localized: "settings.advanced.embedding_audio.sub",
                                     defaultValue: "Load the audio encoder so /v1/embeddings accepts audio items. Uses more memory even for text-only requests. Applies after the model reloads.",
                                     comment: "Sublabel for the embedding audio-input toggle"),
                    isLast: !vm.embeddingAudioEnabled) {
                    RowSwitch(isOn: vm.bind($vm.embeddingAudioEnabled, save: {
                        Task { await vm.save(.embeddingAudioEnabled, client: client) }
                    }))
                }
                if vm.embeddingAudioEnabled {
                    Row(label: String(localized: "settings.advanced.embedding_audio_max_seconds.label",
                                      defaultValue: "Max Audio Length",
                                      comment: "Row label for the embedding audio length limit"),
                        sublabel: String(localized: "settings.advanced.embedding_audio_max_seconds.sub",
                                         defaultValue: "Longer audio is cut at this length (empty = 30 s). The model context caps it at about 5 minutes.",
                                         comment: "Sublabel for the embedding audio length limit"),
                        isLast: true) {
                        TextInput(text: $vm.embeddingAudioMaxSeconds,
                                  placeholder: "30", mono: true, suffix: "s", width: .controlCompact)
                            .onSubmit { Task { await vm.save(.embeddingAudioMaxSeconds, client: client) } }
                    }
                }
            }
        }
    }
}

/// Multi-line EBNF editor for the default guided grammar.
private struct GrammarEditor: View {
    @Binding var text: String

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        TextEditor(text: $text)
            .font(.omlxMono(DesignTokens.FontSize.subheadline))
            .scrollContentBackground(.hidden)
            .frame(height: 96)
            .padding(6)
            .background(theme.inputBg)
            .overlay(alignment: .topLeading) {
                if text.isEmpty {
                    Text(verbatim: #"root ::= "YES""#)
                        .font(.omlxMono(DesignTokens.FontSize.subheadline))
                        .foregroundStyle(theme.textTertiary)
                        .padding(.horizontal, 11)
                        .padding(.vertical, 6)
                        .allowsHitTesting(false)
                }
            }
            .overlay(
                RoundedRectangle(cornerRadius: 6, style: .continuous)
                    .strokeBorder(theme.inputBorder, lineWidth: 0.5)
            )
    }
}

// MARK: - Engine pages

/// Page of MLX engine settings. An external engine serving the model
/// bypasses all of them, so the page says so and locks its rows.
private struct EnginePage<Content: View>: View {
    var vm: ModelSettingsScreenVM
    @ViewBuilder var content: () -> Content

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            if !vm.effectiveExternalEngine.isEmpty {
                HintLine(text: String(localized: "settings.advanced.external_engine.section_note",
                                      defaultValue: "These settings do not apply while an external engine serves this model.",
                                      comment: "Note above MLX-only settings while an external engine serves the model"),
                         icon: "exclamationmark.triangle")
                    .padding(.horizontal, 28)
                    .padding(.bottom, 8)
            }
            content()
                .disabled(!vm.effectiveExternalEngine.isEmpty)
        }
        .padding(.top, 14)
    }
}

// MARK: - Prefill Accelerator

private struct PrefillAcceleratorGroup: View {
    @Bindable var vm: ModelSettingsScreenVM
    let client: OMLXClient
    let openCluster: () -> Void

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        ListGroup {
            Row(label: String(localized: "settings.acceleration.prefill_helper.label",
                              defaultValue: "Prefill Accelerator",
                              comment: "Row label for choosing the Mac that helps prefill"),
                sublabel: String(localized: "settings.acceleration.prefill_helper.sub",
                                 defaultValue: "Another Mac runs the first layers of long prompts, so prefill finishes sooner. Decoding stays on this Mac.",
                                 comment: "Sublabel for the Prefill Accelerator picker"),
                warning: takeoverWarning ?? batteryWarning,
                isLast: !vm.prefillHelperAvailable ? false : vm.prefillHelperNodeID.isEmpty && statusText == nil) {
                if vm.prefillHelperAvailable {
                    Popup(selection: Binding(
                              get: { vm.prefillHelperNodeID },
                              set: { node in
                                  guard node != vm.prefillHelperNodeID else { return }
                                  vm.prefillHelperNodeID = node
                                  save()
                              }),
                          width: .controlWide, options: macOptions)
                }
            }
            if !vm.prefillHelperAvailable {
                FreeRow(isLast: true) {
                    HStack(spacing: 10) {
                        HintLine(text: String(localized: "settings.acceleration.prefill_helper.needs_cluster",
                                              defaultValue: "In the web dashboard, turn on Global Settings > Advanced > Enable Distributed Inference on both Macs and restart oMLX, then pair a Mac in the Cluster tab.",
                                              comment: "Hint when no Mac can be paired for the Prefill Accelerator"))
                        Spacer(minLength: 8)
                        Button(String(localized: "settings.acceleration.prefill_helper.open_cluster",
                                      defaultValue: "Open Cluster Tab",
                                      comment: "Button opening the web dashboard's Cluster tab"),
                               action: openCluster)
                            .buttonStyle(.omlx(.normal, size: .small))
                    }
                }
            } else {
                if !vm.prefillHelperNodeID.isEmpty {
                    Row(label: String(localized: "settings.acceleration.prefill_helper.layers.label",
                                      defaultValue: "Layers on the helper",
                                      comment: "Row label for the number of layers the helper Mac runs"),
                        sublabel: String(localized: "settings.acceleration.prefill_helper.layers.sub",
                                         defaultValue: "Auto splits the work by the measured speed of both Macs.",
                                         comment: "Sublabel for the Prefill Accelerator layer count"),
                        isLast: statusText == nil) {
                        Popup(selection: vm.bind($vm.prefillHelperLayers, save: save),
                              width: .controlCompact, options: layerOptions)
                    }
                }
                if let text = statusText {
                    FreeRow(isLast: true) {
                        HStack(spacing: 10) {
                            StatusPill(status: pill, compact: true)
                            Text(text)
                                .font(.omlxText(11.5))
                                .foregroundStyle(theme.textSecondary)
                                .fixedSize(horizontal: false, vertical: true)
                            Spacer(minLength: 8)
                            actionButtons
                        }
                    }
                }
            }
        }
        .task(id: vm.modelID) {
            await vm.loadPrefillHelperCandidates(client: client)
            var checked = false
            while !Task.isCancelled {
                await vm.refreshPrefillHelperStatus(client: client)
                // A saved helper of an unloaded model: see whether its files
                // are already there (nothing is copied).
                if !checked, vm.prefillHelperStatus?.state == "unloaded",
                   !vm.prefillHelperNodeID.isEmpty {
                    checked = true
                    await vm.prefillHelperAction("check", client: client)
                }
                try? await Task.sleep(for: .seconds(2))
            }
        }
    }

    private func save() {
        Task { await vm.save(.prefillHelper, client: client) }
    }

    private var macOptions: [(String, String)] {
        var options = [("", String(localized: "settings.acceleration.prefill_helper.off",
                                   defaultValue: "Off",
                                   comment: "Picker option that turns the Prefill Accelerator off"))]
        for device in vm.prefillHelperCandidates {
            options.append((device.nodeId, describe(device)))
        }
        if !vm.prefillHelperNodeID.isEmpty,
           !vm.prefillHelperCandidates.contains(where: { $0.nodeId == vm.prefillHelperNodeID }) {
            options.append((vm.prefillHelperNodeID, vm.prefillHelperStatus?.name ?? vm.prefillHelperNodeID))
        }
        return options
    }

    private func describe(_ device: PrefillHelperCandidatesDTO.Device) -> String {
        var parts = [device.name]
        if !device.online {
            parts.append(String(localized: "settings.acceleration.prefill_helper.offline",
                                defaultValue: "offline",
                                comment: "Picker suffix for a paired Mac that does not answer"))
        } else if device.versionOk != true {
            parts.append(String(localized: "settings.acceleration.prefill_helper.update",
                                defaultValue: "needs an update",
                                comment: "Picker suffix for a paired helper that needs an update"))
        } else if let fit = device.layersFit, fit > 0 {
            parts.append(String(localized: "settings.acceleration.prefill_helper.fits",
                                defaultValue: "\(fit) layers fit",
                                comment: "Picker suffix with how many layers fit on the helper Mac"))
        } else {
            parts.append(String(localized: "settings.acceleration.prefill_helper.no_memory",
                                defaultValue: "not enough memory",
                                comment: "Picker suffix for a paired Mac without room for one layer"))
        }
        return parts.joined(separator: " · ")
    }

    private var layerOptions: [(Int?, String)] {
        [(nil, String(localized: "settings.acceleration.prefill_helper.auto",
                      defaultValue: "Auto",
                      comment: "Layer count option that splits by measured speed"))]
            + vm.prefillHelperLayerChoices.map { (Optional($0), "\($0)") }
    }

    private var takeoverWarning: String? {
        guard let device = vm.prefillHelperCandidates.first(where: { $0.nodeId == vm.prefillHelperNodeID }),
              let lending = device.lending else { return nil }
        let name = device.name
        if device.searching == true {
            return String(localized: "settings.acceleration.prefill_helper.waits_for_search",
                          defaultValue: "\(name) is running an oQh search for \(lending.host ?? "another Mac"). It starts helping here when that ends.",
                          comment: "Warning when the chosen helper runs an oQh search for another Mac and helps once it ends")
        }
        return String(localized: "settings.acceleration.prefill_helper.takes_over",
                      defaultValue: "\(name) is helping \(lending.host ?? "another Mac") with \(lending.model ?? "another model"). Using it here stops that.",
                      comment: "Warning when the chosen helper Mac already helps another model")
    }

    private var batteryWarning: String? {
        let device = vm.prefillHelperCandidates.first { $0.nodeId == vm.prefillHelperNodeID }
        guard device?.onBattery == true || vm.prefillHelperStatus?.onBattery == true else { return nil }
        let name = device?.name ?? vm.prefillHelperStatus?.name ?? ""
        return String(localized: "settings.acceleration.prefill_helper.battery",
                      defaultValue: "\(name) is on battery power. Prefill drains its battery quickly.",
                      comment: "Warning when the helper Mac runs on battery")
    }

    private var pill: StatusPill.Status {
        switch vm.prefillHelperStatus?.state {
        case "ready", "working": return .running
        case "connecting", "starting", "copying", "needs_files": return .starting
        case "offline", "stopped": return .custom(color: theme.amberDot, label: "", fillBg: true)
        case "error": return .error
        default: return .stopped
        }
    }

    private var statusText: String? {
        guard !vm.prefillHelperNodeID.isEmpty, let status = vm.prefillHelperStatus else { return nil }
        let name = status.name ?? ""
        let size = { (bytes: Int64?) in
            ByteCountFormatter.string(fromByteCount: bytes ?? 0, countStyle: .file)
        }
        switch status.state {
        case "connecting":
            return String(localized: "settings.acceleration.prefill_helper.state.connecting",
                          defaultValue: "Connecting to \(name)...",
                          comment: "Prefill Accelerator status while connecting")
        case "starting":
            let layers = status.layers ?? 0
            return String(localized: "settings.acceleration.prefill_helper.state.starting",
                          defaultValue: "Loading \(layers) layers on \(name)...",
                          comment: "Prefill Accelerator status while the helper loads layers")
        case "needs_files":
            let need = size(status.bytes), left = size(status.left)
            if status.prompt == "make_room" {
                let copies = (status.delete ?? [])
                    .map { "\($0.name) (\(size($0.bytes)))" }
                    .joined(separator: ", ")
                return String(localized: "settings.acceleration.prefill_helper.state.make_room",
                              defaultValue: "\(name) needs \(need) of model files. To keep 50 GB free, copying first deletes these older model copies: \(copies). \(left) stays free.",
                              comment: "Prefill Accelerator status asking to delete older model copies on the helper Mac before copying")
            }
            return String(localized: "settings.acceleration.prefill_helper.state.low_space",
                          defaultValue: "\(name) is low on disk space. Copying \(need) of model files leaves only \(left) free.",
                          comment: "Prefill Accelerator status asking to copy model files to a nearly full helper Mac")
        case "copying":
            let done = size(status.done), total = size(status.bytes)
            let text = String(localized: "settings.acceleration.prefill_helper.state.copying",
                              defaultValue: "Copying model files to \(name): \(done) of \(total)",
                              comment: "Prefill Accelerator status while copying files")
            guard let seconds = status.secondsLeft else { return text }
            let left = seconds < 90
                ? String(localized: "settings.acceleration.prefill_helper.state.seconds_left",
                         defaultValue: "about \(seconds) s left",
                         comment: "Prefill Accelerator copy time left, in seconds")
                : String(localized: "settings.acceleration.prefill_helper.state.minutes_left",
                         defaultValue: "about \((seconds + 59) / 60) min left",
                         comment: "Prefill Accelerator copy time left, in minutes")
            return text + " · " + left
        case "files_missing":
            let held = status.held ?? 0, need = size(status.bytes)
            return String(localized: "settings.acceleration.prefill_helper.state.files_missing",
                          defaultValue: "\(name) needs \(need) of model files for \(held) layers. They are copied when this model loads, or copy them now.",
                          comment: "Prefill Accelerator status when the helper Mac lacks model files before the model is loaded")
        case "files_ready":
            let held = status.held ?? 0
            return String(localized: "settings.acceleration.prefill_helper.state.files_ready",
                          defaultValue: "Model files for \(held) layers are ready on \(name). The Prefill Accelerator starts when this model is loaded.",
                          comment: "Prefill Accelerator status after copying files before the model is loaded")
        case "ready", "working":
            let held = status.held ?? 0
            var text = String(localized: "settings.acceleration.prefill_helper.state.ready",
                              defaultValue: "Ready on \(name) with \(held) layers",
                              comment: "Prefill Accelerator status when the helper is ready")
            if let last = status.lastPrompt {
                let seconds = String(format: "%.1f", last.seconds)
                text += " · " + String(localized: "settings.acceleration.prefill_helper.state.last_prompt",
                                       defaultValue: "last prompt \(last.tokens) tokens in \(seconds)s",
                                       comment: "Prefill Accelerator status suffix with the last prompt timing")
            }
            if status.outOfMemory == true {
                text += " · " + String(localized: "settings.acceleration.prefill_helper.state.out_of_memory",
                                       defaultValue: "ran out of GPU memory for a prompt",
                                       comment: "Prefill Accelerator status suffix after a prompt went past the helper's GPU memory and ran on this Mac")
            }
            return text
        case "offline":
            let reason = status.reason ?? ""
            return String(localized: "settings.acceleration.prefill_helper.state.offline",
                          defaultValue: "\(name) is unreachable (\(reason)). Retrying.",
                          comment: "Prefill Accelerator status while the helper is unreachable")
        case "stopped":
            return status.reason.map { $0 + "." } ?? String(
                localized: "settings.acceleration.prefill_helper.state.stopped",
                defaultValue: "Stopped.",
                comment: "Prefill Accelerator status after Stop")
        case "error":
            return status.reason ?? ""
        case "unloaded":
            return String(localized: "settings.acceleration.prefill_helper.state.unloaded",
                          defaultValue: "Starts when this model is loaded.",
                          comment: "Prefill Accelerator status while the model is not loaded")
        default:
            return nil
        }
    }

    @ViewBuilder
    private var actionButtons: some View {
        let state = vm.prefillHelperStatus?.state ?? ""
        if state == "needs_files" {
            Button(vm.prefillHelperStatus?.prompt == "make_room"
                   ? String(localized: "settings.acceleration.prefill_helper.delete_and_copy",
                            defaultValue: "Delete and Copy",
                            comment: "Button that deletes older model copies on the helper Mac, then copies model files")
                   : String(localized: "settings.acceleration.prefill_helper.copy_anyway",
                            defaultValue: "Copy Anyway",
                            comment: "Button that copies model files to a nearly full helper Mac")) {
                Task { await vm.prefillHelperAction("copy", client: client) }
            }
            .buttonStyle(.omlx(.primary, size: .small))
            .disabled(vm.prefillHelperBusy)
        }
        if state == "files_missing" {
            Button(String(localized: "settings.acceleration.prefill_helper.copy_now",
                          defaultValue: "Copy Files Now",
                          comment: "Button that copies model files to the helper Mac before the model is loaded")) {
                save()
            }
            .buttonStyle(.omlx(.normal, size: .small))
            .disabled(vm.prefillHelperBusy)
        }
        if ["offline", "error", "stopped"].contains(state) {
            Button(state == "stopped"
                   ? String(localized: "settings.acceleration.prefill_helper.start",
                            defaultValue: "Start Again",
                            comment: "Button that restarts a stopped helper")
                   : String(localized: "settings.acceleration.prefill_helper.retry",
                            defaultValue: "Retry",
                            comment: "Button that retries starting the helper")) {
                Task { await vm.prefillHelperAction("retry", client: client) }
            }
            .buttonStyle(.omlx(.normal, size: .small))
            .disabled(vm.prefillHelperBusy)
        }
        if ["connecting", "needs_files", "copying", "starting", "ready", "working", "offline"].contains(state) {
            Button(String(localized: "settings.acceleration.prefill_helper.stop",
                          defaultValue: "Stop",
                          comment: "Button that stops the helper")) {
                Task { await vm.prefillHelperAction("stop", client: client) }
            }
            .buttonStyle(.omlx(.normal, size: .small))
            .disabled(vm.prefillHelperBusy)
        }
    }
}

private struct MemorySavingSection: View {
    @Bindable var vm: ModelSettingsScreenVM
    let client: OMLXClient

    var body: some View {
        ListGroup {
            // Per-model residency choice: saves on commit and never enters
            // a profile.
            if vm.ssdNgramOffloadSupported {
                Row(label: String(localized: "settings.memory.ssd_ngram_offload.label",
                                  defaultValue: "SSD N-gram Offload",
                                  comment: "Row label for the shared Qwen4 PLE / DeepSeek V4.1 Engram SSD offload toggle"),
                    sublabel: vm.ssdNgramOffloadForced
                        ? String(localized: "settings.advanced.qwen4_ssd_offload.forced",
                                 defaultValue: "Required because resident loading exceeds the configured model-memory limit.",
                                 comment: "Sublabel when SSD N-gram offload is forced by memory limits")
                        : String(localized: "settings.memory.ssd_ngram_offload.sub",
                                 defaultValue: "Keeps the large N-gram table (Qwen4 PLE or DeepSeek V4.1 Engram) on SSD and reads only the rows it needs. Saves memory, but speed depends on SSD reads. Changing this setting reloads the model.",
                                 comment: "Sublabel for the shared SSD N-gram offload toggle")) {
                    RowSwitch(isOn: vm.bind($vm.ssdNgramOffload, save: {
                        Task { await vm.save(.ssdNgramOffload, client: client) }
                    }))
                    .disabled(vm.ssdNgramOffloadForced)
                }
            }
            if vm.skipVisionEncoderSupported {
                Row(label: String(localized: "settings.memory.skip_vision_encoder.label",
                                  defaultValue: "Skip Vision Encoder",
                                  comment: "Row label for the toggle that loads a vision model without its vision encoder"),
                    sublabel: String(localized: "settings.memory.skip_vision_encoder.sub",
                                     defaultValue: "Image and video input stops working. Frees about \(formatBytes(vm.model?.visionEncoderBytes ?? 0)).",
                                     comment: "Sublabel for the skip vision encoder toggle; placeholder is the memory it frees")) {
                    RowSwitch(isOn: vm.bind($vm.skipVisionEncoder, save: {
                        Task { await vm.save(.skipVisionEncoder, client: client) }
                    }))
                }
            }
            if vm.moeExpertOffloadSupported {
                Row(label: String(localized: "settings.memory.moe_offload.label",
                                  defaultValue: "MoE Expert Offload",
                                  comment: "Row label for the MoE expert offload toggle"),
                    sublabel: moeSublabel) {
                    RowSwitch(isOn: vm.bindProfile($vm.moeExpertOffloadEnabled))
                        .disabled(vm.moeExpertOffloadConflictReason != nil && !vm.moeExpertOffloadEnabled)
                        .help(vm.moeExpertOffloadConflictReason ?? moeSpeculativeHint)
                }
                if vm.moeExpertOffloadEnabled {
                    Row(label: String(localized: "settings.memory.moe_offload.resident.label",
                                      defaultValue: "Resident Experts",
                                      comment: "Row label for the share of MoE experts kept in memory"),
                        sublabel: vm.moeExpertOffloadResidentFraction == nil
                            ? vm.moeResidentRangeError
                            : String(localized: "settings.memory.moe_offload.resident.sub",
                                     defaultValue: "Share of expert weights kept in memory (5-95%).",
                                     comment: "Sublabel for the MoE resident expert share")) {
                        TextInput(text: vm.bindProfile($vm.moeExpertOffloadResidentPercent),
                                  placeholder: "25", mono: true, suffix: "%", width: .controlCompact)
                    }
                }
            }
            Row(label: String(localized: "settings.experimental.turboquant.label",
                              defaultValue: "TurboQuant KV Cache",
                              comment: "Row label for the TurboQuant KV cache toggle"),
                sublabel: turboquantSublabel,
                isLast: true) {
                HStack(spacing: 8) {
                    if vm.turboquantKvEnabled {
                        Popup(
                            selection: vm.bindProfile($vm.turboquantKvScheme),
                            width: .controlMedium,
                            options: ModelSettingsScreenVM.turboquantKvSchemeOptions
                        )
                        if vm.turboquantKvScheme == "turboquant" {
                            Popup(
                                selection: vm.bindProfile($vm.turboquantKvBits),
                                width: .controlCompact,
                                options: ModelSettingsScreenVM.turboquantKvBitsOptions
                            )
                        }
                    }
                    RowSwitch(isOn: vm.bindProfile($vm.turboquantKvEnabled))
                        .disabled(vm.vlmMtpEnabled)
                        .help(vm.vlmMtpEnabled ? ModelSettingsScreenVM.vlmMtpOwnsSpeculativePathReason : "")
                }
            }
        }
    }

    private var moeSublabel: String {
        if let reason = vm.moeExpertOffloadConflictReason { return reason }
        return String(localized: "settings.memory.moe_offload.sub",
                      defaultValue: "Stream Mixture-of-Experts weights from the checkpoint on demand, keeping only a fraction resident. Fits MoE models larger than memory; costs decode speed. Requires reload.",
                      comment: "Sublabel for the MoE expert offload toggle")
    }

    private var moeSpeculativeHint: String {
        vm.model?.moeOffloadAllowsMtp == true
            ? String(localized: "settings.memory.moe_offload.speculative_mtp",
                     defaultValue: "Can be combined with Lightning MTP: the draft head stays resident while backbone experts stream. Not with VLM MTP or DFlash.",
                     comment: "Tooltip on MoE expert offload for families that keep the MTP head resident")
            : String(localized: "settings.memory.moe_offload.speculative",
                     defaultValue: "Cannot be combined with Lightning MTP, VLM MTP, or DFlash.",
                     comment: "Tooltip on MoE expert offload listing the speculative decoders it excludes")
    }

    private var turboquantSublabel: String {
        if vm.vlmMtpEnabled { return ModelSettingsScreenVM.vlmMtpOwnsSpeculativePathReason }
        return String(localized: "settings.experimental.turboquant.sub",
                      defaultValue: "Quantize the KV cache during prefill. Saves memory at a small quality cost.",
                      comment: "Sublabel describing TurboQuant KV cache")
    }
}

/// "Use External Engine" toggle plus the engine to use. Engines that cannot
/// serve the model stay out of the menu; the first that can is the default.
private struct ExternalEngineRow: View {
    @Bindable var vm: ModelSettingsScreenVM
    let client: OMLXClient
    let engines: [ExternalEngineOption]
    @State private var draftStarted = false
    /// Why the last draft download did not start; the button retries.
    @State private var draftError: String?

    private var usableEngine: String? {
        engines.first(where: { $0.compatible })?.id
    }

    private var isGGUF: Bool { vm.model?.isGGUF == true }

    private var draftRepo: String? {
        let engine = engines.first(where: { $0.id == vm.effectiveExternalEngine }) ?? engines.first
        guard let engine, !engine.compatible else { return nil }
        return engine.draftRepo
    }

    private var sublabel: String {
        if let draftError { return draftError }
        let selected = engines.first(where: { $0.id == vm.effectiveExternalEngine })
        if let selected, !selected.compatible, let reason = selected.reason, !reason.isEmpty {
            return reason
        }
        if usableEngine == nil {
            let reasons = engines.compactMap { engine in
                engine.reason.flatMap { $0.isEmpty ? nil : engines.count > 1 ? "\(engine.label): \($0)" : $0 }
            }
            if !reasons.isEmpty { return reasons.joined(separator: " ") }
        }
        if let selected, let note = selected.note, !note.isEmpty {
            return note
        }
        if (selected?.id ?? engines.first?.id) == "transformers" {
            return String(localized: "settings.advanced.external_engine.transformers",
                          defaultValue: "Experimental. Run this model with Hugging Face Transformers on PyTorch instead of MLX. Turn on the engine in Settings → Integrations first.",
                          comment: "Sublabel for the engine toggle when the Transformers engine is picked or is the only engine")
        }
        if isGGUF {
            return String(localized: "settings.advanced.external_engine.gguf",
                          defaultValue: "GGUF models run on an external engine only.",
                          comment: "Sublabel for the external engine toggle of a GGUF model")
        }
        return String(localized: "settings.advanced.external_engine.sub",
                      defaultValue: "Serve this model with another inference engine instead of oMLX's MLX engines.",
                      comment: "Sublabel for the external engine toggle")
    }

    var body: some View {
        Row(label: String(localized: "settings.advanced.external_engine.label",
                          defaultValue: "Use External Engine",
                          comment: "Row label for serving a model with an external engine"),
            sublabel: sublabel) {
            HStack(spacing: 7) {
                if let draftRepo {
                    Button(draftStarted
                           ? String(localized: "settings.advanced.external_engine.draft_started",
                                    defaultValue: "Downloading…",
                                    comment: "Draft download button label after the download starts")
                           : String(localized: "settings.advanced.external_engine.get_draft",
                                    defaultValue: "Download \(draftRepo)",
                                    comment: "Button that downloads the draft model an external engine needs; placeholder is the Hugging Face repo")) {
                        Task { await downloadDraft(draftRepo) }
                    }
                    .buttonStyle(.omlx(.normal, size: .small))
                    .disabled(draftStarted)
                    .help(draftError ?? "")
                }
                if !vm.externalEngine.isEmpty {
                    Popup(selection: vm.bind($vm.externalEngine, save: save),
                          width: .controlCompact,
                          options: engines
                              .filter { $0.compatible || $0.id == vm.externalEngine }
                              .map { ($0.id, $0.label) })
                }
                RowSwitch(isOn: Binding(
                    get: { !vm.effectiveExternalEngine.isEmpty },
                    set: { on in
                        vm.externalEngine = on ? (usableEngine ?? "") : ""
                        save()
                    }
                ))
                .disabled(isGGUF || (vm.externalEngine.isEmpty && usableEngine == nil))
            }
        }
    }

    private func save() {
        Task { await vm.save(.externalEngine, client: client) }
    }

    private func downloadDraft(_ repo: String) async {
        do {
            _ = try await client.startHFDownload(repoId: repo)
            draftStarted = true
            draftError = nil
        } catch {
            draftError = error.omlxDescription
        }
    }
}

// MARK: - Chat-template kwargs editor

private struct ChatTemplateKwargsEditor: View {
    var vm: ModelSettingsScreenVM
    let client: OMLXClient

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        ListGroup {
            FreeRow {
                HStack {
                    Text(vm.chatTemplateEntries.isEmpty
                         ? String(localized: "settings.advanced.chat_template.empty",
                                  defaultValue: "No chat-template kwargs.",
                                  comment: "Placeholder text shown when no chat-template kwargs are configured")
                         : String(localized: "settings.advanced.chat_template.count",
                                  defaultValue: "kwargs: \(vm.chatTemplateEntries.count)",
                                  comment: "Count summary in the chat-template editor; placeholder is the entry count"))
                        .font(.omlxText(DesignTokens.FontSize.callout))
                        .foregroundStyle(theme.textSecondary)
                    Spacer()
                    addMenu
                }
            }
            ForEach(vm.chatTemplateEntries) { entry in
                let isLast = entry.id == vm.chatTemplateEntries.last?.id
                FreeRow(isLast: isLast) {
                    EntryEditor(
                        vm: vm,
                        client: client,
                        entryID: entry.id
                    )
                }
            }
        }
    }

    @ViewBuilder
    private var addMenu: some View {
        Menu {
            // `enable_thinking` and `reasoning_effort` are server-side
            // singletons — once added, the menu hides them so the user
            // can't push duplicate keys into `chat_template_kwargs`.
            if !vm.isDiffusionModel, !vm.thinkingForced,
               !vm.chatTemplateEntries.contains(where: { $0.kind == .enableThinking }) {
                Button("enable_thinking") {
                    vm.addKwarg(.enableThinking)
                }
            }
            if !vm.isDiffusionModel,
               !vm.chatTemplateEntries.contains(where: { $0.kind == .reasoningEffort }) {
                Button("reasoning_effort") {
                    vm.addKwarg(.reasoningEffort)
                }
            }
            Button(String(localized: "settings.advanced.chat_template.add_custom",
                          defaultValue: "custom…",
                          comment: "Menu item for adding a custom (free-form key/value) chat-template kwarg")) {
                vm.addKwarg(.custom)
            }
        } label: {
            Label(String(localized: "settings.advanced.chat_template.add_kwarg",
                         defaultValue: "Add kwarg",
                         comment: "Plus-button label for adding a chat-template kwarg row"),
                  systemImage: "plus")
                .labelStyle(.titleAndIcon)
        }
        .menuStyle(.borderlessButton)
        .fixedSize()
    }
}

private struct EntryEditor: View {
    var vm: ModelSettingsScreenVM
    let client: OMLXClient
    let entryID: UUID

    private static let reasoningEffortValueWidth: CGFloat = .controlCompact

    @Environment(\.omlxTheme) private var theme

    private var entry: ChatTemplateKwargEntry {
        vm.chatTemplateEntries.first { $0.id == entryID } ?? ChatTemplateKwargEntry(kind: .custom, value: "")
    }

    private var binding: Binding<ChatTemplateKwargEntry> {
        Binding(
            get: { vm.chatTemplateEntries.first { $0.id == entryID } ?? ChatTemplateKwargEntry(kind: .custom, value: "") },
            set: { newValue in
                if let idx = vm.chatTemplateEntries.firstIndex(where: { $0.id == entryID }) {
                    vm.chatTemplateEntries[idx] = newValue
                }
            }
        )
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                Text(typeLabel)
                    .font(.omlxText(DesignTokens.FontSize.subheadline, weight: .semibold))
                    .foregroundStyle(theme.textSecondary)
                Spacer()
                Button {
                    vm.removeKwarg(id: entryID)
                } label: {
                    Image(systemName: "xmark")
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(theme.textSecondary)
                        .frame(width: 22, height: 22)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .help(String(localized: "settings.advanced.chat_template.remove",
                             defaultValue: "Remove kwarg",
                             comment: "Tooltip on the trash/xmark button that deletes a chat-template kwarg row"))
            }
            valueRow
        }
    }

    private var typeLabel: String {
        // These are eyebrow labels rendered uppercase above each editor.
        // Keeping the localization keys aligned with display text rather
        // than the server kwarg key.
        switch entry.kind {
        case .enableThinking:
            return String(localized: "settings.advanced.chat_template.type.enable_thinking",
                          defaultValue: "ENABLE_THINKING",
                          comment: "Eyebrow label above the enable_thinking kwarg editor")
        case .reasoningEffort:
            return String(localized: "settings.advanced.chat_template.type.reasoning_effort",
                          defaultValue: "REASONING_EFFORT",
                          comment: "Eyebrow label above the reasoning_effort kwarg editor")
        case .custom:
            return String(localized: "settings.advanced.chat_template.type.custom",
                          defaultValue: "CUSTOM",
                          comment: "Eyebrow label above a custom (free-form) chat-template kwarg editor")
        }
    }

    @ViewBuilder
    private var valueRow: some View {
        switch entry.kind {
        case .enableThinking:
            HStack(spacing: 8) {
                Popup(
                    selection: vm.bindProfile(binding.value),
                    width: .controlCompact,
                    options: [("true", "true"), ("false", "false")]
                )
                forceCheckbox
            }
        case .reasoningEffort:
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 8) {
                    customReasoningEffortToggle
                    reasoningEffortValueControl
                        .frame(width: Self.reasoningEffortValueWidth)
                    forceCheckbox
                }
                VStack(alignment: .leading, spacing: 6) {
                    HStack(spacing: 8) {
                        customReasoningEffortToggle
                        reasoningEffortValueControl
                            .frame(width: Self.reasoningEffortValueWidth)
                    }
                    forceCheckbox
                }
            }
        case .custom:
            VStack(alignment: .leading, spacing: 6) {
                TextInput(text: vm.bindProfile(binding.customKey),
                          placeholder: String(localized: "settings.advanced.chat_template.key_placeholder",
                                              defaultValue: "key",
                                              comment: "Placeholder for the custom kwarg key field"),
                          mono: true)
                HStack(spacing: 8) {
                    TextInput(text: vm.bindProfile(binding.value),
                              placeholder: String(localized: "settings.advanced.chat_template.value_placeholder",
                                                  defaultValue: "value",
                                                  comment: "Placeholder for the custom kwarg value field"),
                              mono: true)
                    forceCheckbox
                }
            }
        }
    }

    private var customReasoningEffortToggle: some View {
        Toggle(isOn: vm.bindProfile(binding.usesCustomReasoningEffort)) {
            Text(String(
                localized: "settings.advanced.chat_template.reasoning_effort.custom",
                defaultValue: "Custom",
                comment: "Checkbox label that enables a custom reasoning_effort value"
            ))
            .font(.omlxText(DesignTokens.FontSize.subheadline))
            .foregroundStyle(theme.textSecondary)
        }
        .toggleStyle(.checkbox)
        .disabled(vm.model?.reasoningEffortCustom != true && !entry.usesCustomReasoningEffort)
    }

    @ViewBuilder
    private var reasoningEffortValueControl: some View {
        if entry.usesCustomReasoningEffort {
            TextInput(
                text: vm.bindProfile(binding.reasoningEffortCustomValue),
                placeholder: "0.9",
                mono: true,
                width: Self.reasoningEffortValueWidth
            )
        } else {
            Popup(
                selection: vm.bindProfile(binding.value),
                width: Self.reasoningEffortValueWidth,
                options: vm.reasoningEffortPresets.map {
                    ($0, $0)
                }
            )
        }
    }

    private var forceCheckbox: some View {
        Toggle(isOn: vm.bindProfile(binding.force)) {
            Text(String(localized: "settings.advanced.chat_template.force",
                        defaultValue: "Force",
                        comment: "Checkbox label for forcing a chat-template kwarg via forced_ct_kwargs"))
                .font(.omlxText(DesignTokens.FontSize.subheadline))
                .foregroundStyle(theme.textSecondary)
        }
        .toggleStyle(.checkbox)
        .help(String(localized: "settings.advanced.chat_template.force.help",
                     defaultValue: "Add this key to forced_ct_kwargs so the request body can't override it.",
                     comment: "Tooltip explaining the Force checkbox"))
    }
}

// MARK: - Acceleration section

private struct AccelerationSection: View {
    @Bindable var vm: ModelSettingsScreenVM
    let client: OMLXClient

    var body: some View {
        // Profile-eligible like the experimental fields: edits auto-save
        // through bindProfile.
        ListGroup {
            // Lightning MTP
            Row(label: String(localized: "settings.acceleration.mtp.label",
                              defaultValue: "Lightning MTP",
                              comment: "Row label for the Lightning MTP toggle"),
                sublabel: mtpSublabel) {
                RowSwitch(isOn: vm.bindProfile($vm.mtpEnabled))
                    .disabled(mtpToggleDisabled)
                    .help(vm.mtpConflictReason ?? vm.model?.mtpCompatibilityReason ?? "")
            }
            if vm.mtpEnabled {
                Row(label: String(localized: "settings.acceleration.mtp.depth.label",
                                  defaultValue: "Adaptive max depth",
                                  comment: "Row label for the Lightning MTP draft depth picker"),
                    sublabel: String(localized: "settings.acceleration.mtp.depth.sub",
                                     defaultValue: "Automatically adjusts the draft depth up to the selected maximum.",
                                     comment: "Sublabel for the Lightning MTP draft depth picker")) {
                    Popup(
                        selection: vm.bindProfile($vm.mtpAdaptiveMaxDepth),
                        width: .controlWide,
                        options: ModelSettingsScreenVM.mtpDepthOptions
                    )
                }
            }

            if vm.canImportMtplxSidecar {
                Row(label: String(localized: "settings.acceleration.mtplx_import.label",
                                  defaultValue: "MTPLX Side-car",
                                  comment: "Row label for the one-time MTPLX side-car import action"),
                    sublabel: String(localized: "settings.acceleration.mtplx_import.sub",
                                     defaultValue: "Import the model's MTP head into its checkpoint index to unlock Lightning MTP.",
                                     comment: "Sublabel for the MTPLX side-car import action")) {
                    Button {
                        Task { await vm.importMtplxSidecar(client: client) }
                    } label: {
                        if vm.isImportingMtplxSidecar {
                            ProgressView().controlSize(.small)
                        } else {
                            Text(String(localized: "settings.acceleration.mtplx_import.button",
                                        defaultValue: "Import MTPLX Side-car",
                                        comment: "Button title that imports an MTPLX MTP side-car"))
                        }
                    }
                    .buttonStyle(.omlx(.primary, size: .small))
                    .disabled(vm.isImportingMtplxSidecar)
                }
            }

            // DFlash
            Row(label: String(localized: "settings.experimental.dflash.label",
                              defaultValue: "DFlash",
                              comment: "Row label for the DFlash toggle"),
                sublabel: dflashSublabel) {
                RowSwitch(isOn: vm.bindProfile($vm.dflashEnabled))
                    .disabled(dflashToggleDisabled)
                    .help(dflashHelp)
            }
            if vm.dflashEnabled {
                Row(label: String(localized: "settings.experimental.dflash.draft.label",
                                  defaultValue: "DFlash Draft Model",
                                  comment: "Row label for the DFlash draft-model picker")) {
                    Popup(
                        selection: vm.bindProfile($vm.dflashDraftModel),
                        width: .controlWide,
                        options: vm.dflashDraftModelOptions()
                    )
                }
                Row(label: String(localized: "settings.experimental.dflash.quantized_draft.label",
                                  defaultValue: "Use a Quantized Draft Model for Faster Decoding",
                                  comment: "Row label for the DFlash quantized draft model switch"),
                    sublabel: String(localized: "settings.experimental.dflash.quantized_draft.sub",
                                     defaultValue: "Loads the draft model as 4-bit. The draft also uses less memory.",
                                     comment: "Sublabel for the DFlash quantized draft model switch")) {
                    RowSwitch(isOn: vm.bindProfile($vm.dflashDraftQuantEnabled))
                }
            }

            // VLM MTP reveals the draft-model picker and block-size field
            // when enabled.
            Row(label: String(localized: "settings.experimental.vlm_mtp.label",
                              defaultValue: "VLM MTP",
                              comment: "Row label for the VLM MTP toggle"),
                sublabel: vlmMtpSublabel,
                isLast: !vm.vlmMtpEnabled && !hasFamilyRows) {
                RowSwitch(isOn: vm.bindProfile($vm.vlmMtpEnabled))
                    .disabled(vlmMtpToggleDisabled)
                    .help(vm.vlmMtpConflictReason ?? "")
            }
            if vm.vlmMtpEnabled {
                Row(label: String(localized: "settings.experimental.vlm_mtp.draft.label",
                                  defaultValue: "VLM Draft Model",
                                  comment: "Row label for the VLM MTP draft-model picker"),
                    sublabel: String(localized: "settings.experimental.vlm_mtp.draft.sub",
                                     defaultValue: "Assistant drafter sharing the target's tokenizer.",
                                     comment: "Sublabel for the VLM MTP draft-model picker")) {
                    Popup(
                        selection: vm.bindProfile($vm.vlmMtpDraftModel),
                        width: .controlWide,
                        options: vm.vlmMtpDraftModelOptions()
                    )
                }
                Row(label: String(localized: "settings.experimental.vlm_mtp.block_size.label",
                                  defaultValue: "Draft Block Size",
                                  comment: "Row label for the VLM MTP draft block-size field"),
                    sublabel: String(localized: "settings.experimental.vlm_mtp.block_size.sub",
                                     defaultValue: "Tokens drafted per round. Empty uses the mlx-vlm default.",
                                     comment: "Sublabel for the VLM MTP draft block-size field"),
                    isLast: !hasFamilyRows) {
                    TextInput(text: vm.bindProfile($vm.vlmMtpDraftBlockSize),
                              placeholder: "4", mono: true, width: .controlNarrow)
                }
            }

            if vm.isDeepseekV41 {
                Row(label: String(localized: "settings.acceleration.ced_prefill.label",
                                  defaultValue: "CED Prefill Acceleration (DeepSeek V4.1)",
                                  comment: "Row label for the DeepSeek V4.1 CED prefill toggle"),
                    sublabel: String(localized: "settings.acceleration.ced_prefill.sub",
                                     defaultValue: "Improves prefill speed by approximately 74–79% in tested configurations. Uses the model’s Causal Encoder–Decoder architecture to reduce decoder prefill computation.",
                                     comment: "Sublabel for the DeepSeek V4.1 CED prefill toggle"),
                    isLast: !vm.showsA8Prefill) {
                    RowSwitch(isOn: vm.bind($vm.deepseekV41CedPrefillEnabled, save: {
                        Task { await vm.save(.deepseekV41CedPrefill, client: client) }
                    }))
                }
            }
            // The A8 rows do not depend on an ANE backend, which several A8 families lack.
            if vm.showsA8Prefill {
                Row(label: String(localized: "settings.experimental.qwen_oq_a8.label",
                                  defaultValue: "INT8 Activation Prefill",
                                  comment: "Row label for the oQ INT8-activation prefill kernels"),
                    sublabel: a8PrefillSublabel,
                    warning: String(localized: "settings.experimental.qwen_oq_a8.quality_warning",
                                    defaultValue: "May reduce quality",
                                    comment: "Warning on the INT8 prefill row: INT8 activations can lower output quality"),
                    isLast: !vm.a8PrefillEnabled) {
                    RowSwitch(isOn: vm.bindProfile($vm.a8PrefillEnabled))
                        .disabled(vm.a8PrefillConflictReason != nil)
                        .help(vm.a8PrefillConflictReason ?? "")
                }
                if vm.a8PrefillEnabled {
                    Row(label: String(localized: "settings.experimental.qwen_oq_a8.min_tokens.label",
                                      defaultValue: "Minimum Prompt Tokens",
                                      comment: "Row label for the oQ A8 minimum prompt length"),
                        sublabel: String(localized: "settings.experimental.qwen_oq_a8.min_tokens.sub",
                                         defaultValue: "Shorter prompts stay on the existing path, where the activation-quantization pass costs more than the faster matmul saves.",
                                         comment: "Sublabel explaining the oQ A8 minimum prompt length"),
                        isLast: true) {
                        TextInput(text: vm.bindProfile($vm.a8PrefillMinTokens),
                                  placeholder: "128", mono: true,
                                  isNumeric: true, range: 1...262_144,
                                  step: 64, width: .controlCompact)
                    }
                }
            }
        }
    }

    private var hasFamilyRows: Bool {
        vm.isDeepseekV41 || vm.showsA8Prefill
    }

    private var a8PrefillSublabel: String {
        if let reason = vm.a8PrefillConflictReason { return reason }
        let text = String(localized: "settings.experimental.qwen_oq_a8.sub",
                      defaultValue: "Experimental GPU INT8 activation quantization for supported Q4/Q5/Q6/Q8 prefill operations on Qwen3.5/3.6/3.8, routed expert gate/up projections on Qwen3.8 Flash-Next, the expert and attention projections of DeepSeek V4.1 and MiniMax M3, and Muse Glimmer's dense attention and MLP projections. Requires M5-series or newer and the native kernels. Outputs and model quality may change; some quantization formats receive no acceleration. Cannot be combined with ANE prefill. Applies after the model reloads.",
                      comment: "Sublabel describing the oQ INT8-activation prefill kernels")
        guard vm.model?.a8PrefillSupported != true, !vm.prefillHelperNodeID.isEmpty else {
            return text
        }
        return text + " " + String(localized: "settings.experimental.qwen_oq_a8.helper_only",
                                   defaultValue: "This Mac has no INT8 tensor units, so only the layers on the Prefill Accelerator Mac use INT8 activations.",
                                   comment: "Added to the INT8 prefill sublabel when only the Prefill Accelerator Mac can run it")
    }

    private var mtpToggleDisabled: Bool {
        let compatible = vm.model?.mtpCompatible ?? true
        if !compatible && !vm.mtpEnabled { return true }
        if vm.mtpConflictReason != nil { return true }
        return false
    }

    private var mtpSublabel: String {
        if let reason = vm.mtpConflictReason { return reason }
        if let reason = vm.model?.mtpCompatibilityReason,
           !(vm.model?.mtpCompatible ?? true) {
            return reason
        }
        return String(localized: "settings.acceleration.mtp.sub",
                      defaultValue: "Drafts several tokens per step with the model's built-in MTP head. Up to ~1.5x faster decoding for supported models.",
                      comment: "Default sublabel for the Lightning MTP toggle")
    }

    private var dflashToggleDisabled: Bool {
        !(vm.model?.dflashCompatible ?? true) || vm.dflashConflictReason != nil
    }

    private var dflashHelp: String {
        if let reason = vm.model?.dflashCompatibilityReason,
           !(vm.model?.dflashCompatible ?? true) {
            return reason
        }
        return vm.dflashConflictReason ?? ""
    }

    private var dflashSublabel: String {
        if let reason = vm.model?.dflashCompatibilityReason,
           !(vm.model?.dflashCompatible ?? true) {
            return reason
        }
        if let reason = vm.dflashConflictReason { return reason }
        return String(localized: "settings.experimental.dflash.sub",
                      defaultValue: "Block-diffusion speculative decoding.",
                      comment: "Default sublabel for the DFlash toggle (used when the model is compatible)")
    }

    private var vlmMtpToggleDisabled: Bool {
        vm.vlmMtpConflictReason != nil
    }

    private var vlmMtpSublabel: String {
        if let reason = vm.vlmMtpConflictReason { return reason }
        return String(localized: "settings.experimental.vlm_mtp.sub",
                      defaultValue: "External drafter (Gemma 4 assistant or Qwen MTP) speeds up single requests.",
                      comment: "Default sublabel for the VLM MTP toggle")
    }
}

// MARK: - Experimental section

private struct ExperimentalSection: View {
    @Bindable var vm: ModelSettingsScreenVM
    let client: OMLXClient

    @Environment(\.omlxTheme) private var theme

    @State private var aneAdvanced = false

    var body: some View {
        ListGroup {
            if vm.model?.anePrefillBackend != nil {
                Row(label: String(localized: "settings.ane.title", defaultValue: "ANE Acceleration"),
                    sublabel: aneSublabel) {
                    RowSwitch(isOn: vm.bindProfile($vm.qwen35AnePrefillEnabled))
                        .disabled(vm.aneTuningIsRunning || vm.qwen35AnePrefillConflictReason != nil)
                        .help(vm.qwen35AnePrefillConflictReason ?? "")
                }
                .onChange(of: vm.modelID) { aneAdvanced = false }
                .onChange(of: vm.qwen35AnePrefillEnabled) { aneAdvanced = false }
                if vm.qwen35AnePrefillEnabled {
                    aneTuningRow
                    if vm.model?.anePrefillBackend == "k2" && aneAdvanced {
                        Row(label: String(localized: "settings.experimental.qwen_ane.sequence.label", defaultValue: "ANE Prompt Block")) {
                            TextInput(text: vm.bindProfile($vm.qwen35AnePrefillSequenceLength), placeholder: "2048", mono: true,
                                      isNumeric: true, range: 1024...262_144, step: 64, width: .controlCompact)
                        }
                        Row(label: String(localized: "settings.experimental.k2_ane.dense", defaultValue: "Dense MLP on ANE")) {
                            Popup(selection: vm.bindProfile($vm.qwen35AnePrefillFraction), width: .controlCompact,
                                  options: ModelSettingsScreenVM.aneFractionOptions(current: vm.qwen35AnePrefillFraction, presets: vm.model?.anePrefillMlpFractions ?? []))
                        }
                        Row(label: String(localized: "settings.experimental.k2_ane.shared", defaultValue: "Shared MLP on ANE")) {
                            Popup(selection: vm.bindProfile($vm.qwen35AnePrefillSharedFraction), width: .controlCompact,
                                  options: ModelSettingsScreenVM.aneFractionOptions(current: vm.qwen35AnePrefillSharedFraction, presets: vm.model?.anePrefillSharedFractions ?? []))
                        }
                    }
                    if vm.isMistral5AnePrefillModel && aneAdvanced {
                        Row {
                            Menu(String(localized: "settings.experimental.qwen_ane.tuner.menu",
                                        defaultValue: "Tuner overrides",
                                        comment: "Menu label for hardware overrides in the ANE split tuner")) {
                                Toggle(String(localized: "settings.experimental.qwen_ane.tuner.allow_ane_gdn",
                                              defaultValue: "Allow GDN on ANE",
                                              comment: "ANE tuner override: allow GDN layers on the ANE"),
                                       isOn: $vm.aneTuningAllowANEGDN)
                                Toggle(
                                    String(localized: "settings.experimental.qwen_ane.tuner.allow_causal_pipeline",
                                           defaultValue: "Allow causal 2-chunk pipeline",
                                           comment: "ANE tuner override: allow causal 2-chunk ANE/GPU staggered pipelining"),
                                    isOn: $vm.aneTuningAllowCausalPipeline
                                )
                                .disabled(!vm.aneTuningAllowANEGDN)
                            }
                            .menuStyle(.borderlessButton)
                            .fixedSize()
                        }
                        Row(label: String(localized: "settings.experimental.qwen_ane.sequence.label", defaultValue: "ANE Prompt Block")) {
                            TextInput(text: vm.bindProfile($vm.qwen35AnePrefillSequenceLength), placeholder: "2048", mono: true,
                                      isNumeric: true, range: 1024...262_144, step: 64, width: .controlCompact)
                        }
                        Row(label: String(localized: "settings.experimental.qwen_ane.tail_padding.label",
                                          defaultValue: "Pad Intermediate Tails From",
                                          comment: "Row label for the Qwen ANE intermediate tail threshold"),
                            sublabel: String(localized: "settings.experimental.qwen_ane.tail_padding.sub",
                                             defaultValue: "Residual projection blocks at least this large are zero-padded to the ANE shape. Zero disables padding; Tune ANE Split calculates the crossover.",
                                             comment: "Sublabel explaining Qwen ANE intermediate tail padding")) {
                            TextInput(text: vm.bindProfile($vm.qwen35AnePrefillTailPaddingMinTokens),
                                      placeholder: "0", mono: true,
                                      isNumeric: true, range: 0...262_143,
                                      step: 1, width: .controlCompact)
                        }
                        Row(label: String(localized: "settings.experimental.qwen_ane.gdn_fraction.label", defaultValue: "GDN on ANE")) {
                            TextInput(text: vm.bindProfile($vm.qwen35AnePrefillGdnFraction), placeholder: "1.0", mono: true,
                                      isNumeric: true, range: 0.0...1.0, step: 0.05, width: .controlCompact)
                        }
                        Row(label: String(localized: "settings.experimental.qwen_ane.mlp_fraction.label", defaultValue: "MLP on ANE")) {
                            TextInput(text: vm.bindProfile($vm.qwen35AnePrefillFraction), placeholder: "0.55", mono: true,
                                      isNumeric: true, range: 0.0...1.0, step: 0.05, width: .controlCompact)
                        }
                        Row(label: String(localized: "settings.experimental.k2_ane.shared", defaultValue: "Shared MLP on ANE")) {
                            TextInput(text: vm.bindProfile($vm.qwen35AnePrefillSharedFraction), placeholder: "0.0", mono: true,
                                      isNumeric: true, range: 0.0...1.0, step: 0.05, width: .controlCompact)
                                .disabled(vm.qwen35AnePrefillCausalPipeline)
                        }
                        Row(label: String(localized: "settings.experimental.qwen_ane.dual.label", defaultValue: "Use Both ANEs"),
                            sublabel: String(localized: "settings.experimental.qwen_ane.dual.sub",
                                             defaultValue: "Pin one resident procedure bank to each physical ANE. Recommended on M3 Ultra.")) {
                            RowSwitch(isOn: vm.bindProfile($vm.qwen35AnePrefillDualAne))
                                .disabled(vm.qwen35AnePrefillCausalPipeline)
                        }
                        Row(label: String(localized: "settings.experimental.qwen_ane.causal_pipeline.label",
                                          defaultValue: "Process two blocks together"),
                            sublabel: String(localized: "settings.experimental.qwen_ane.causal_pipeline.sub",
                                             defaultValue: "Uses both ANEs and GDN. CPU sharing and fused down projection are disabled.")) {
                            RowSwitch(isOn: Binding(
                                get: { vm.qwen35AnePrefillCausalPipeline },
                                set: { enabled in
                                    vm.qwen35AnePrefillCausalPipeline = enabled
                                    if enabled {
                                        vm.qwen35AnePrefillDualAne = true
                                        vm.qwen35AnePrefillGdn = true
                                        vm.qwen35AnePrefillSharedFraction = "0"
                                    }
                                    vm.refreshProfileDirty()
                                }
                            ))
                        }
                    }
                    if vm.isQwen4AnePrefillModel && aneAdvanced {
                        Row {
                            Menu(String(localized: "settings.experimental.qwen_ane.tuner.menu",
                                        defaultValue: "Tuner overrides",
                                        comment: "Menu label for hardware overrides in the ANE split tuner")) {
                                Toggle(
                                    String(localized: "settings.experimental.qwen_ane.tuner.allow_causal_pipeline",
                                           defaultValue: "Allow causal 2-chunk pipeline",
                                           comment: "ANE tuner override: allow causal 2-chunk ANE/GPU staggered pipelining"),
                                    isOn: $vm.aneTuningAllowCausalPipeline
                                )
                            }
                            .menuStyle(.borderlessButton)
                            .fixedSize()
                        }
                        Row(label: String(localized: "settings.experimental.qwen_ane.sequence.label", defaultValue: "ANE Prompt Block")) {
                            TextInput(text: vm.bindProfile($vm.qwen35AnePrefillSequenceLength), placeholder: "4096", mono: true,
                                      isNumeric: true, range: 1024...262_144, step: 64, width: .controlCompact)
                        }
                        Row(label: String(localized: "settings.experimental.qwen_ane.tail_padding.label",
                                          defaultValue: "Pad Intermediate Tails From",
                                          comment: "Row label for the Qwen ANE intermediate tail threshold"),
                            sublabel: String(localized: "settings.experimental.qwen_ane.tail_padding.sub",
                                             defaultValue: "Residual projection blocks at least this large are zero-padded to the ANE shape. Zero disables padding; Tune ANE Split calculates the crossover.",
                                             comment: "Sublabel explaining Qwen ANE intermediate tail padding")) {
                            TextInput(text: vm.bindProfile($vm.qwen35AnePrefillTailPaddingMinTokens),
                                      placeholder: "0", mono: true,
                                      isNumeric: true, range: 0...262_143,
                                      step: 1, width: .controlCompact)
                        }
                        Row(label: String(localized: "settings.experimental.k2_ane.shared", defaultValue: "Shared MLP on ANE")) {
                            TextInput(text: vm.bindProfile($vm.qwen35AnePrefillSharedFraction), placeholder: "0.0", mono: true,
                                      isNumeric: true, range: 0.0...1.0, step: 0.5, width: .controlCompact)
                        }
                        Row(label: String(localized: "settings.experimental.qwen_ane.dual.label", defaultValue: "Use Both ANEs"),
                            sublabel: String(localized: "settings.experimental.qwen_ane.dual.sub",
                                             defaultValue: "Pin one resident procedure bank to each physical ANE. Recommended on M3 Ultra.")) {
                            RowSwitch(isOn: vm.bindProfile($vm.qwen35AnePrefillDualAne))
                        }
                        Row(label: String(localized: "settings.experimental.qwen_ane.causal_pipeline.label",
                                          defaultValue: "Process two blocks together"),
                            sublabel: String(localized: "settings.experimental.qwen_ane.causal_pipeline.sub",
                                             defaultValue: "Uses both ANEs and GDN. CPU sharing and fused down projection are disabled.")) {
                            RowSwitch(isOn: Binding(
                                get: { vm.qwen35AnePrefillCausalPipeline },
                                set: { enabled in
                                    vm.qwen35AnePrefillCausalPipeline = enabled
                                    if enabled {
                                        vm.qwen35AnePrefillGdn = true
                                    }
                                    vm.refreshProfileDirty()
                                }
                            ))
                        }
                    }
                    if vm.isGlimmerAnePrefillModel && aneAdvanced {
                        Row {
                            Menu(String(localized: "settings.experimental.qwen_ane.tuner.menu",
                                        defaultValue: "Tuner overrides",
                                        comment: "Menu label for hardware overrides in the ANE split tuner")) {
                                Toggle(String(localized: "settings.experimental.qwen_ane.tuner.allow_ane_gdn",
                                              defaultValue: "Allow attention on ANE",
                                              comment: "ANE tuner override: allow attention projections on the ANE"),
                                       isOn: $vm.aneTuningAllowANEGDN)
                                Toggle(
                                    String(localized: "settings.experimental.qwen_ane.tuner.allow_causal_pipeline",
                                           defaultValue: "Allow causal 2-chunk pipeline",
                                           comment: "ANE tuner override: allow causal 2-chunk ANE/GPU staggered pipelining"),
                                    isOn: $vm.aneTuningAllowCausalPipeline
                                )
                            }
                            .menuStyle(.borderlessButton)
                            .fixedSize()
                        }
                        Row(label: String(localized: "settings.experimental.qwen_ane.sequence.label", defaultValue: "ANE Prompt Block")) {
                            TextInput(text: vm.bindProfile($vm.qwen35AnePrefillSequenceLength), placeholder: "2048", mono: true,
                                      isNumeric: true, range: 1024...262_144, step: 64, width: .controlCompact)
                        }
                        Row(label: String(localized: "settings.experimental.qwen_ane.tail_padding.label",
                                          defaultValue: "Pad Intermediate Tails From",
                                          comment: "Row label for the Qwen ANE intermediate tail threshold"),
                            sublabel: String(localized: "settings.experimental.qwen_ane.tail_padding.sub",
                                             defaultValue: "Residual projection blocks at least this large are zero-padded to the ANE shape. Zero disables padding; Tune ANE Split calculates the crossover.",
                                             comment: "Sublabel explaining Qwen ANE intermediate tail padding")) {
                            TextInput(text: vm.bindProfile($vm.qwen35AnePrefillTailPaddingMinTokens),
                                      placeholder: "0", mono: true,
                                      isNumeric: true, range: 0...262_143,
                                      step: 1, width: .controlCompact)
                        }
                        Row(label: String(localized: "settings.experimental.qwen_ane.mlp_fraction.label", defaultValue: "MLP on ANE")) {
                            TextInput(text: vm.bindProfile($vm.qwen35AnePrefillFraction), placeholder: "0.65", mono: true,
                                      isNumeric: true, range: 0.0...1.0, step: 0.05, width: .controlCompact)
                        }
                        Row(label: String(localized: "settings.experimental.qwen_ane.gdn_fraction.label", defaultValue: "Attention on ANE")) {
                            TextInput(text: vm.bindProfile($vm.qwen35AnePrefillGdnFraction), placeholder: "1.0", mono: true,
                                      isNumeric: true, range: 0.0...1.0, step: 0.25, width: .controlCompact)
                        }
                        Row(label: String(localized: "settings.experimental.qwen_ane.dual.label", defaultValue: "Use Both ANEs"),
                            sublabel: String(localized: "settings.experimental.qwen_ane.dual.sub",
                                             defaultValue: "Pin one resident procedure bank to each physical ANE. Recommended on M3 Ultra.")) {
                            RowSwitch(isOn: vm.bindProfile($vm.qwen35AnePrefillDualAne))
                        }
                        Row(label: String(localized: "settings.experimental.qwen_ane.causal_pipeline.label",
                                          defaultValue: "Process two blocks together"),
                            sublabel: String(localized: "settings.experimental.qwen_ane.causal_pipeline.sub",
                                             defaultValue: "Uses both ANEs and attention offload for causal 2-chunk overlap.")) {
                            RowSwitch(isOn: vm.bindProfile($vm.qwen35AnePrefillCausalPipeline))
                        }
                    }
                }
                if vm.isQwen35AnePrefillModel && vm.qwen35AnePrefillEnabled && aneAdvanced {
                    Row {
                        Menu(String(localized: "settings.experimental.qwen_ane.tuner.menu",
                                    defaultValue: "Tuner overrides",
                                    comment: "Menu label for hardware overrides in the ANE split tuner")) {
                            Toggle(String(localized: "settings.experimental.qwen_ane.tuner.allow_cpu_offload",
                                          defaultValue: "Allow CPU offload",
                                          comment: "ANE tuner override: allow offloading work to the CPU"),
                                   isOn: $vm.aneTuningAllowCPU)
                            Toggle(String(localized: "settings.experimental.qwen_ane.tuner.allow_cpu_gate",
                                          defaultValue: "Allow CPU gate/up",
                                          comment: "ANE tuner override: allow the gate and up projections on the CPU"),
                                   isOn: $vm.aneTuningAllowCPUGate)
                                .disabled(!vm.aneTuningAllowCPU)
                            Toggle(String(localized: "settings.experimental.qwen_ane.tuner.allow_cpu_down",
                                          defaultValue: "Allow CPU down projection",
                                          comment: "ANE tuner override: allow the down projection on the CPU"),
                                   isOn: $vm.aneTuningAllowCPUDown)
                                .disabled(!vm.aneTuningAllowCPU)
                            Toggle(String(localized: "settings.experimental.qwen_ane.tuner.allow_ane_gdn",
                                          defaultValue: "Allow GDN on ANE",
                                          comment: "ANE tuner override: allow GDN layers on the ANE"),
                                   isOn: $vm.aneTuningAllowANEGDN)
                            Toggle(String(localized: "settings.experimental.qwen_ane.tuner.allow_cpu_gdn",
                                          defaultValue: "Allow GDN on CPU",
                                          comment: "ANE tuner override: allow GDN layers on the CPU"),
                                   isOn: $vm.aneTuningAllowCPUGDN)
                                .disabled(!vm.aneTuningAllowCPU || !vm.aneTuningAllowANEGDN)
                            Toggle(
                                String(localized: "settings.experimental.qwen_ane.tuner.allow_cpu_shared",
                                       defaultValue: "Allow performance-aware CPU scheduling",
                                       comment: "ANE tuner override: allow performance-aware CPU scheduling"),
                                isOn: $vm.aneTuningAllowCPUSharedResource
                            )
                            .disabled(!vm.aneTuningAllowCPU)
                            Toggle(
                                String(localized: "settings.experimental.qwen_ane.tuner.allow_causal_pipeline",
                                       defaultValue: "Allow causal 2-chunk pipeline",
                                       comment: "ANE tuner override: allow causal 2-chunk ANE/GPU staggered pipelining"),
                                isOn: $vm.aneTuningAllowCausalPipeline
                            )
                            .disabled(!vm.aneTuningAllowANEGDN)
                        }
                        .menuStyle(.borderlessButton)
                        .fixedSize()
                    }
                    Row(label: String(localized: "settings.experimental.qwen_ane.sequence.label",
                                      defaultValue: "ANE Prompt Block",
                                      comment: "Row label for the fixed Qwen ANE prompt block size"),
                        sublabel: String(localized: "settings.experimental.qwen_ane.sequence.sub",
                                         defaultValue: "Only prompt chunks exactly matching this token count use the ANE path. 2,048 is the measured default.",
                                         comment: "Sublabel explaining the fixed Qwen ANE prompt block size")) {
                        TextInput(text: vm.bindProfile($vm.qwen35AnePrefillSequenceLength),
                                  placeholder: "2048", mono: true,
                                  isNumeric: true, range: 1024...262_144,
                                  step: 64, width: .controlCompact)
                    }
                    Row(label: String(localized: "settings.experimental.qwen_ane.tail_padding.label",
                                      defaultValue: "Pad Intermediate Tails From",
                                      comment: "Row label for the Qwen ANE intermediate tail threshold"),
                        sublabel: String(localized: "settings.experimental.qwen_ane.tail_padding.sub",
                                         defaultValue: "Residual projection blocks at least this large are zero-padded to the ANE shape. Zero disables padding; Tune ANE Split calculates the crossover.",
                                         comment: "Sublabel explaining Qwen ANE intermediate tail padding")) {
                        TextInput(text: vm.bindProfile($vm.qwen35AnePrefillTailPaddingMinTokens),
                                  placeholder: "0", mono: true,
                                  isNumeric: true, range: 0...262_143,
                                  step: 1, width: .controlCompact)
                    }
                    Row(label: String(localized: "settings.experimental.qwen_ane.mlp_fraction.label",
                                      defaultValue: "MLP on ANE",
                                      comment: "Row label for the Qwen MLP ANE workload fraction"),
                        sublabel: String(localized: "settings.experimental.qwen_ane.mlp_fraction.sub",
                                         defaultValue: "Output channels assigned to both ANEs; the GPU handles the remainder.",
                                         comment: "Sublabel explaining the Qwen MLP ANE workload fraction")) {
                        TextInput(text: vm.bindProfile($vm.qwen35AnePrefillFraction),
                                  placeholder: "0.53", mono: true,
                                  isNumeric: true,
                                  range: vm.qwen35AnePrefillCausalPipeline ? 0.05...1.0 : 0.05...0.90,
                                  step: 0.005, width: .controlCompact)
                    }
                    Row(label: String(localized: "settings.experimental.qwen_ane.mlp_layers.label",
                                      defaultValue: "MLP Layer Limit",
                                      comment: "Row label for the maximum number of Qwen MLP layers placed on ANE"),
                        sublabel: String(localized: "settings.experimental.qwen_ane.mlp_layers.sub",
                                         defaultValue: "Maximum eligible MLP layers prepared eagerly. The selected default covers the measured 64-layer model.",
                                         comment: "Sublabel explaining the maximum number of Qwen MLP ANE layers")) {
                        TextInput(text: vm.bindProfile($vm.qwen35AnePrefillMaxLayers),
                                  placeholder: "64", mono: true,
                                  isNumeric: true, range: 1...256,
                                  step: 1, width: .controlCompact)
                    }
                    Row(label: String(localized: "settings.experimental.qwen_ane.dual.label",
                                      defaultValue: "Use Both ANEs",
                                      comment: "Row label for dual-ANE Qwen prefill"),
                        sublabel: String(localized: "settings.experimental.qwen_ane.dual.sub",
                                         defaultValue: "Pin one resident procedure bank to each physical ANE. Recommended on M3 Ultra.",
                                         comment: "Sublabel describing dual-ANE Qwen prefill")) {
                        RowSwitch(isOn: vm.bindProfile($vm.qwen35AnePrefillDualAne))
                            .disabled(vm.qwen35AnePrefillCausalPipeline)
                    }
                    Row(label: String(localized: "settings.experimental.qwen_ane.causal_pipeline.label",
                                      defaultValue: "Process two blocks together",
                                      comment: "Row label for causal 2-chunk staggered ANE/GPU prefill pipelining"),
                        sublabel: String(localized: "settings.experimental.qwen_ane.causal_pipeline.sub",
                                         defaultValue: "Uses both ANEs and GDN. CPU sharing and fused down projection are disabled.",
                                         comment: "Sublabel describing causal 2-chunk ANE/GPU prefill pipelining")) {
                        RowSwitch(isOn: Binding(
                            get: { vm.qwen35AnePrefillCausalPipeline },
                            set: { enabled in
                                vm.qwen35AnePrefillCausalPipeline = enabled
                                if enabled {
                                    vm.qwen35AnePrefillDualAne = true
                                    vm.qwen35AnePrefillGdn = true
                                    vm.qwen35AnePrefillCpuEnabled = false
                                    vm.qwen35AnePrefillFusedDown = false
                                } else {
                                    vm.qwen35AnePrefillAttnQGate = false
                                    vm.qwen35AnePrefillAttnMlpFraction = nil
                                }
                                vm.refreshProfileDirty()
                            }
                        ))
                    }
                    if vm.qwen35AnePrefillCausalPipeline {
                        Row(label: String(localized: "settings.experimental.qwen_ane.attn_q_gate.label",
                                          defaultValue: "Run attention Q-gate on ANE",
                                          comment: "Row label for offloading Full-Attention q_proj gate to ANE in causal pipeline mode"),
                            sublabel: String(localized: "settings.experimental.qwen_ane.attn_q_gate.sub",
                                             defaultValue: "Move the attention gate calculation to the ANE.",
                                             comment: "Sublabel explaining Full-Attention q_proj gate ANE offload")) {
                            RowSwitch(isOn: vm.bindProfile($vm.qwen35AnePrefillAttnQGate))
                        }
                    }
                    Row(label: String(localized: "settings.experimental.qwen_ane.cpu.label",
                                      defaultValue: "Share MLP Work with CPU",
                                      comment: "Row label for optional CPU participation in Qwen MLP prefill"),
                        sublabel: String(localized: "settings.experimental.qwen_ane.cpu.sub",
                                         defaultValue: "Requires a separate q4 checkpoint clone whose floating tensors are FP16. Retune the ANE MLP share when enabled.",
                                         comment: "Constraint and tuning guidance for Qwen CPU prefill sharing")) {
                        RowSwitch(isOn: vm.bindProfile($vm.qwen35AnePrefillCpuEnabled))
                            .disabled(vm.qwen35AnePrefillCausalPipeline)
                    }
                    if vm.qwen35AnePrefillCpuEnabled {
                        Row(label: String(localized: "settings.experimental.qwen_ane.cpu_fraction.label",
                                          defaultValue: "MLP on CPU",
                                          comment: "Row label for the Qwen MLP CPU workload fraction"),
                            sublabel: String(localized: "settings.experimental.qwen_ane.cpu_fraction.sub",
                                             defaultValue: "Gate/up output channels assigned to CPU FP16 matrix multiplication.",
                                             comment: "Sublabel explaining the Qwen MLP CPU workload fraction")) {
                            TextInput(text: vm.bindProfile($vm.qwen35AnePrefillCpuFraction),
                                      placeholder: "0.135", mono: true,
                                      isNumeric: true, range: 0...0.25,
                                      step: 0.005, width: .controlCompact)
                        }
                        Row(label: String(localized: "settings.experimental.qwen_ane.cpu_threads.label",
                                          defaultValue: "CPU Workers",
                                          comment: "Row label for the requested Accelerate CPU worker count"),
                            sublabel: String(localized: "settings.experimental.qwen_ane.cpu_threads.sub",
                                             defaultValue: "Eight is the measured starting point. Automatic delegates worker selection to Accelerate.",
                                             comment: "Sublabel explaining the Qwen CPU worker setting")) {
                            TextInput(text: vm.bindProfile($vm.qwen35AnePrefillCpuThreads),
                                      placeholder: "8", mono: true,
                                      isNumeric: true, range: 0...64,
                                      step: 1, width: .controlCompact)
                        }
                        Row(label: String(localized: "settings.experimental.qwen_ane.cpu_down_fraction.label",
                                          defaultValue: "Down Projection on CPU",
                                          comment: "Row label for the Qwen MLP down-projection CPU workload fraction"),
                            sublabel: String(localized: "settings.experimental.qwen_ane.cpu_down_fraction.sub",
                                             defaultValue: "Optional second-stage split. Disabled by default; 20% was the best isolated starting point.",
                                             comment: "Sublabel explaining the Qwen down-projection CPU workload fraction")) {
                            TextInput(text: vm.bindProfile($vm.qwen35AnePrefillCpuDownFraction),
                                      placeholder: "0", mono: true,
                                      isNumeric: true, range: 0...0.50,
                                      step: 0.005, width: .controlCompact)
                        }
                        Row(label: String(localized: "settings.experimental.qwen_ane.cpu_gdn_fraction.label",
                                          defaultValue: "GDN on CPU",
                                          comment: "Row label for the Qwen GDN CPU workload fraction"),
                            sublabel: String(localized: "settings.experimental.qwen_ane.cpu_gdn_fraction.sub",
                                             defaultValue: "Residual GDN QKV channels assigned to CPU FP16 matrix multiplication alongside ANE and GPU.",
                                             comment: "Sublabel explaining the Qwen GDN CPU workload fraction")) {
                            TextInput(text: vm.bindProfile($vm.qwen35AnePrefillCpuGdnFraction),
                                      placeholder: "0", mono: true,
                                      isNumeric: true, range: 0...0.50,
                                      step: 0.005, width: .controlCompact)
                        }
                        Row(label: String(localized: "settings.experimental.qwen_ane.cpu_scheduler.label",
                                          defaultValue: "Performance-Aware Scheduling",
                                          comment: "Row label for the shared-resource CPU scheduler hint"),
                            sublabel: String(localized: "settings.experimental.qwen_ane.cpu_scheduler.sub",
                                             defaultValue: "Distributes independent CPU shards across processor clusters and falls back automatically when unsupported.",
                                             comment: "Sublabel explaining performance-aware CPU scheduling")) {
                            RowSwitch(isOn: vm.bindProfile($vm.qwen35AnePrefillCpuSharedResource))
                        }
                    }
                    Row(label: String(localized: "settings.experimental.qwen_ane.gdn.label",
                                      defaultValue: "Accelerate GDN",
                                      comment: "Row label for Qwen GDN ANE acceleration"),
                        sublabel: String(localized: "settings.experimental.qwen_ane.gdn.sub",
                                         defaultValue: "Also split eligible GDN z+qkv input projections across ANE and GPU.",
                                         comment: "Sublabel describing Qwen GDN ANE acceleration")) {
                        RowSwitch(isOn: vm.bindProfile($vm.qwen35AnePrefillGdn))
                            .disabled(vm.qwen35AnePrefillCausalPipeline)
                    }
                    if vm.qwen35AnePrefillGdn {
                        Row(label: String(localized: "settings.experimental.qwen_ane.gdn_fraction.label",
                                          defaultValue: "GDN on ANE",
                                          comment: "Row label for the Qwen GDN ANE workload fraction"),
                            sublabel: String(localized: "settings.experimental.qwen_ane.gdn_fraction.sub",
                                             defaultValue: "GDN projection channels assigned to both ANEs; the GPU handles the remainder.",
                                             comment: "Sublabel explaining the Qwen GDN ANE workload fraction")) {
                            TextInput(text: vm.bindProfile($vm.qwen35AnePrefillGdnFraction),
                                      placeholder: "0.5", mono: true,
                                      isNumeric: true, range: 0.05...0.90,
                                      step: 0.005, width: .controlCompact)
                        }
                        Row(label: String(localized: "settings.experimental.qwen_ane.gdn_layers.label",
                                          defaultValue: "GDN Layer Limit",
                                          comment: "Row label for the maximum number of Qwen GDN layers placed on ANE"),
                            sublabel: String(localized: "settings.experimental.qwen_ane.gdn_layers.sub",
                                             defaultValue: "Maximum eligible GDN layers prepared eagerly. The selected default covers 48 layers.",
                                             comment: "Sublabel explaining the maximum number of Qwen GDN ANE layers")) {
                            TextInput(text: vm.bindProfile($vm.qwen35AnePrefillGdnMaxLayers),
                                      placeholder: "48", mono: true,
                                      isNumeric: true, range: 0...256,
                                      step: 1, width: .controlCompact)
                        }
                    }
                }
            }

            // IndexCache (DSA-only — surface to the user that the row
            // only applies to models whose config matches the DSA set).
            if vm.isDSAConfigModel {
                Row(label: String(localized: "settings.experimental.indexcache.label",
                                  defaultValue: "IndexCache",
                                  comment: "Row label for the DSA IndexCache toggle"),
                    sublabel: String(localized: "settings.experimental.indexcache.sub",
                                     defaultValue: "Sparse attention index cache for DSA models. THUDM/IndexCache.",
                                     comment: "Sublabel describing the DSA IndexCache feature")) {
                    HStack(spacing: 8) {
                        if vm.indexCacheEnabled {
                            TextInput(text: vm.bindProfile($vm.indexCacheFreq),
                                      placeholder: "4", mono: true, width: .controlNarrow)
                        }
                        RowSwitch(isOn: vm.bindProfile($vm.indexCacheEnabled))
                    }
                }
            }

            if vm.loopcdSupported {
                Row(label: String(localized: "settings.experimental.loopcd.label",
                                  defaultValue: "LoopCD",
                                  comment: "Row label for the LoopCD toggle"),
                    sublabel: String(localized: "settings.experimental.loopcd.sub",
                                     defaultValue: "Contrast the last loop pass with the first to choose tokens. Can improve answers, but is slower and uses more memory.",
                                     comment: "Sublabel describing LoopCD")) {
                    RowSwitch(isOn: vm.bindProfile($vm.loopcdEnabled))
                }
                if vm.loopcdEnabled {
                    Row(label: String(localized: "settings.experimental.loopcd.skip_thinking.label",
                                      defaultValue: "Exclude Thinking Blocks",
                                      comment: "Row label for the toggle that keeps LoopCD out of thinking blocks"),
                        sublabel: String(localized: "settings.experimental.loopcd.skip_thinking.sub",
                                         defaultValue: "Apply LoopCD only to the answer and tool calls. Recommended by its authors for coding agents.",
                                         comment: "Sublabel for the toggle that keeps LoopCD out of thinking blocks")) {
                        RowSwitch(isOn: vm.bindProfile($vm.loopcdSkipThinking))
                    }
                }
            }

            // SpecPrefill
            Row(label: String(localized: "settings.experimental.specprefill.label",
                              defaultValue: "SpecPrefill",
                              comment: "Row label for the SpecPrefill toggle"),
                sublabel: specprefillSublabel,
                isLast: !vm.specprefillEnabled) {
                RowSwitch(isOn: vm.bindProfile($vm.specprefillEnabled))
                    .disabled(vm.vlmMtpEnabled)
                    .help(vm.vlmMtpEnabled ? ModelSettingsScreenVM.vlmMtpOwnsSpeculativePathReason : "")
            }
            if vm.specprefillEnabled {
                Row(label: String(localized: "settings.experimental.specprefill.draft.label",
                                  defaultValue: "Draft Model",
                                  comment: "Row label for the SpecPrefill draft-model picker"),
                    sublabel: String(localized: "settings.experimental.specprefill.draft.sub",
                                     defaultValue: "Small model sharing tokenizer with target.",
                                     comment: "Sublabel for the SpecPrefill draft-model picker")) {
                    Popup(
                        selection: vm.bindProfile($vm.specprefillDraftModel),
                        width: .controlWide,
                        options: vm.draftModelOptions()
                    )
                }
                Row(label: String(localized: "settings.experimental.specprefill.keep_rate.label",
                                  defaultValue: "Keep Rate",
                                  comment: "Row label for the SpecPrefill keep-rate dropdown")) {
                    Popup(
                        selection: vm.bindProfile($vm.specprefillKeepPct),
                        width: .controlWide,
                        options: ModelSettingsScreenVM.specprefillKeepPctOptions
                    )
                }
                Row(label: String(localized: "settings.experimental.specprefill.threshold.label",
                                  defaultValue: "Threshold",
                                  comment: "Row label for the SpecPrefill threshold field"),
                    sublabel: String(localized: "settings.experimental.specprefill.threshold.sub",
                                     defaultValue: "Min prompt tokens to trigger (shorter prompts use full prefill).",
                                     comment: "Sublabel for the SpecPrefill threshold field"),
                    isLast: true) {
                    TextInput(text: vm.bindProfile($vm.specprefillThreshold),
                              placeholder: "8192", mono: true, suffix: "tk", width: .controlCompact)
                }
            }
        }
    }

    private var specprefillSublabel: String {
        if vm.vlmMtpEnabled { return ModelSettingsScreenVM.vlmMtpOwnsSpeculativePathReason }
        return String(localized: "settings.experimental.specprefill.sub",
                      defaultValue: "Attention-based sparse prefill for MoE/hybrid models.",
                      comment: "Sublabel describing SpecPrefill")
    }

    private var aneSublabel: String {
        if let reason = vm.qwen35AnePrefillConflictReason { return reason }
        if let status = vm.aneTuningStatus, !vm.aneTuningIsRunning {
            if let reason = status.terminationReason, !reason.isEmpty { return reason }
            if status.status == "completed" {
                guard let result = status.recommendation, result.processingTps != nil else {
                    return status.message
                }
                if result.enabled == vm.qwen35AnePrefillEnabled {
                    if !result.enabled {
                        return String(localized: "settings.ane.gpu", defaultValue: "GPU only was the best choice. ANE acceleration is off.")
                    }
                    let format = String(localized: "settings.ane.gain", defaultValue: "Prompt throughput increased by %lld%% over GPU only.")
                    return String(format: format, Int((result.speedupPercent ?? 0).rounded()))
                }
            }
        }
        if vm.qwen35AnePrefillEnabled {
            return String(localized: "settings.ane.tune_hint", defaultValue: "Tune compares settings on this Mac and automatically applies the fastest one.")
        }
        return String(localized: "settings.ane.hint", defaultValue: "Use the Apple Neural Engine to process long prompts.")
    }

    private var aneTuningRow: some View {
        Row {
            if vm.aneTuningIsRunning {
                if let status = vm.aneTuningStatus {
                    VStack(alignment: .leading, spacing: 4) {
                        Text(status.message)
                            .font(.omlxText(DesignTokens.FontSize.subheadline))
                            .foregroundStyle(theme.textSecondary)
                        ProgressView(value: Double(status.current), total: Double(max(status.total, 1)))
                    }
                } else {
                    ProgressView().controlSize(.small)
                }
                Spacer()
                Button(String(localized: "common.cancel", defaultValue: "Cancel")) {
                    Task { await vm.cancelANETuning(client: client) }
                }
                .buttonStyle(.omlx(.destructive, size: .small))
                .disabled(vm.aneTuningID == nil)
            } else {
                Button {
                    aneAdvanced.toggle()
                } label: {
                    HStack(spacing: 5) {
                        Image(systemName: aneAdvanced ? "chevron.down" : "chevron.right")
                        Text(String(localized: "settings.ane.advanced", defaultValue: "Advanced"))
                    }
                    .foregroundStyle(theme.textSecondary)
                }
                .buttonStyle(.plain)
                Spacer()
                Button(vm.aneTuningStatus?.recommendation?.enabled == true
                       ? String(localized: "settings.experimental.qwen_ane.tuner.tune_again", defaultValue: "Tune again")
                       : String(localized: "settings.ane.tune", defaultValue: "Tune")) {
                    aneAdvanced = false
                    Task { await vm.startANETuning(client: client) }
                }
                .buttonStyle(.omlx(.primary, size: .small))
            }
        }
    }
}

// MARK: - Sampling validators
//
// Empty input is always valid and maps to nil — the server treats nil as
// "unset, fall back to model default". A non-empty value that fails to
// parse or falls outside the documented range is rejected before the
// patch is sent, so a slipped keystroke can't silently overwrite the
// server with an out-of-band value.

struct SamplingValidationError: Error, Equatable {
    let message: String
}

enum SamplingValidator {
    static func temperature(_ raw: String) -> Result<Double?, SamplingValidationError> {
        let label = String(localized: "settings.validator.temperature.name",
                           defaultValue: "Temperature",
                           comment: "Field name embedded in validation errors for temperature")
        return parseDouble(raw, label: label) { v in
            v >= 0 ? nil : String(localized: "settings.validator.temperature.range",
                                  defaultValue: "Temperature must be ≥ 0.",
                                  comment: "Validation error when temperature is below the allowed range")
        }
    }

    static func topP(_ raw: String) -> Result<Double?, SamplingValidationError> {
        let label = String(localized: "settings.validator.top_p.name",
                           defaultValue: "Top P",
                           comment: "Field name embedded in validation errors for top-p")
        return parseDouble(raw, label: label) { v in
            (v > 0 && v <= 1) ? nil : String(localized: "settings.validator.top_p.range",
                                             defaultValue: "Top P must be in (0, 1].",
                                             comment: "Validation error when top-p falls outside the allowed range")
        }
    }

    static func minP(_ raw: String) -> Result<Double?, SamplingValidationError> {
        let label = String(localized: "settings.validator.min_p.name",
                           defaultValue: "Min P",
                           comment: "Field name embedded in validation errors for min-p")
        return parseDouble(raw, label: label) { v in
            (v >= 0 && v <= 1) ? nil : String(localized: "settings.validator.min_p.range",
                                              defaultValue: "Min P must be in [0, 1].",
                                              comment: "Validation error when min-p falls outside the allowed range")
        }
    }

    static func topK(_ raw: String) -> Result<Int?, SamplingValidationError> {
        let t = raw.trimmingCharacters(in: .whitespaces)
        if t.isEmpty { return .success(nil) }
        guard let v = Int(t) else {
            return .failure(.init(message: String(localized: "settings.validator.top_k.integer",
                                                  defaultValue: "Top K must be an integer.",
                                                  comment: "Validation error when top-k isn't an integer")))
        }
        // 0 turns top-k off: that is how the server's settings, the web dashboard
        // and mlx-lm's sampler already read it, and the global Server screen
        // accepts it too; only this per-model check refused it (#4649).
        guard v >= 0 else {
            return .failure(.init(message: String(localized: "settings.validator.top_k.positive",
                                                  defaultValue: "Top K must be 0 or a positive integer.",
                                                  comment: "Validation error when top-k is negative")))
        }
        return .success(v)
    }

    static func penalty(_ raw: String, name: String) -> Result<Double?, SamplingValidationError> {
        parseDouble(raw, label: name) { v in
            (v >= -2 && v <= 2) ? nil : String(localized: "settings.validator.penalty.range",
                                               defaultValue: "\(name) must be in [-2, 2].",
                                               comment: "Validation error when a penalty field is outside [-2,2]; placeholder is the field name")
        }
    }

    private static func parseDouble(
        _ raw: String,
        label: String,
        check: (Double) -> String?
    ) -> Result<Double?, SamplingValidationError> {
        let t = raw.trimmingCharacters(in: .whitespaces)
        if t.isEmpty { return .success(nil) }
        guard let v = Double(t) else {
            return .failure(.init(message: String(localized: "settings.validator.must_be_number",
                                                  defaultValue: "\(label) must be a number.",
                                                  comment: "Validation error when a sampling field isn't a number; placeholder is the field name")))
        }
        if let msg = check(v) { return .failure(.init(message: msg)) }
        return .success(v)
    }
}

// MARK: - GPU power limit guide

/// M5 Max measurements that show what a GPU power limit costs and saves.
/// Shared by the model settings and Ask AI rows.
struct GPUPowerGuide: View {
    static var unsupportedText: String {
        String(localized: "settings.gpu_power_guide.unsupported",
               defaultValue: "This Mac's GPU does not support a power limit.",
               comment: "Shown instead of the GPU power limit description when the GPU rejects a power cap")
    }

    /// Limit, answer speed, energy per token, prompt speed.
    private static let rows: [(String, String, String, String)] = [
        ("30-40 W", "0%", "0%", "-14 ~ -30%"),
        ("20 W", "-3 ~ -4%", "-11 ~ -12%", "-38 ~ -44%"),
        ("15 W", "-6 ~ -7%", "-25 ~ -29%", "-49 ~ -53%"),
        ("10 W", "-14 ~ -18%", "-37 ~ -43%", "-59 ~ -64%"),
        ("5 W", "-36 ~ -48%", "-49 ~ -52%", "-75 ~ -78%"),
        ("2 W", "-67 ~ -78%", "-47 ~ -52%", "-90 ~ -91%"),
    ]

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(String(localized: "settings.gpu_power_guide.title",
                        defaultValue: "Measured on M5 Max (other chips differ)",
                        comment: "Title of the GPU power limit guide popover"))
                .font(.omlxText(DesignTokens.FontSize.callout, weight: .semibold))
            Grid(alignment: .leading, horizontalSpacing: 14, verticalSpacing: 4) {
                GridRow {
                    Text(String(localized: "settings.gpu_power_guide.limit",
                                defaultValue: "Limit",
                                comment: "GPU power guide column: the power limit"))
                    Text(String(localized: "settings.gpu_power_guide.answer",
                                defaultValue: "Answer speed",
                                comment: "GPU power guide column: change in token generation speed"))
                    Text(String(localized: "settings.gpu_power_guide.energy",
                                defaultValue: "Energy per token",
                                comment: "GPU power guide column: change in energy used per generated token"))
                    Text(String(localized: "settings.gpu_power_guide.prompt",
                                defaultValue: "Prompt speed",
                                comment: "GPU power guide column: change in prompt processing speed"))
                }
                .foregroundStyle(theme.textSecondary)
                GridRow {
                    Text(String(localized: "settings.gpu_power_guide.none",
                                defaultValue: "No limit",
                                comment: "GPU power guide row for running without a power limit"))
                    Text(verbatim: "GPU 23-27 W")
                    Text(verbatim: "-")
                    Text(verbatim: "GPU 67-76 W")
                }
                ForEach(Self.rows, id: \.0) { row in
                    GridRow {
                        Text(verbatim: row.0)
                        Text(verbatim: row.1)
                        Text(verbatim: row.2)
                        Text(verbatim: row.3)
                    }
                }
            }
            .font(.omlxText(DesignTokens.FontSize.subheadline).monospacedDigit())
            Text(String(localized: "settings.gpu_power_guide.note",
                        defaultValue: "30 W or more barely changes answer speed. Below 5 W, energy per token stops falling and answers only get slower. The minimum is 2 W. Other requests and apps also slow down while the limit is active. Benchmarks run without it.",
                        comment: "Footnote of the GPU power limit guide popover"))
                .font(.omlxText(DesignTokens.FontSize.subheadline))
                .foregroundStyle(theme.textSecondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(14)
        .frame(width: 400, alignment: .leading)
    }
}

struct GPUPowerGuideButton: View {
    @State private var isShown = false
    @Environment(\.omlxTheme) private var theme

    var body: some View {
        Button {
            isShown.toggle()
        } label: {
            Image(systemName: "info.circle")
                .font(.system(size: 12))
                .foregroundStyle(theme.textSecondary)
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .help(String(localized: "settings.gpu_power_guide.button",
                     defaultValue: "How much does a limit save?",
                     comment: "Tooltip on the info button that opens the GPU power limit guide"))
        .popover(isPresented: $isShown, arrowEdge: .bottom) {
            GPUPowerGuide()
        }
    }
}

/// Shown under a benchmark model picker: benchmarks never take a model's
/// GPU power limit, so their numbers are full-power numbers.
struct GPUPowerBenchNotice: View {
    let model: ModelDTO?

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        if let watts = model?.settings?.gpuPowerLimitW, watts > 0 {
            FreeRow {
                Label(String(localized: "bench.gpu_power_limit_note",
                             defaultValue: "This model's \(watts) W GPU power limit does not apply to benchmarks.",
                             comment: "Note under a benchmark model picker when the model has a GPU power limit; placeholder is the watt value"),
                      systemImage: "info.circle")
                    .font(.omlxText(DesignTokens.FontSize.callout))
                    .foregroundStyle(theme.textSecondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }
}
