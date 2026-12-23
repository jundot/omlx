// PR 12 — Quantization screen (oQ universal dynamic quantization).
//
// Mirrors the "Quantizer" tab from the HTML admin panel
// (apps/omlx-web/omlx_web/templates/dashboard/_models.html:1025-1280 + dashboard.js:3437-
// 3680). Wires the /admin/api/oq/* endpoints — list / estimate / start /
// tasks / cancel / remove — onto a stack of sections:
//
//   Source Model section  — model picker, sensitivity picker (conditional
//                            on the source model offering candidates), oQ
//                            level picker, Start button, status banner.
//
//   Estimate strip        — memory / effective bpw / output size pills
//                            (live from /api/oq/estimate, debounced at
//                            300 ms to match the JS dashboard).
//
//   Advanced settings     — collapsible block with text-only toggle (VLM
//                            only), preserve-MTP toggle (only when the
//                            source model exposes MTP heads), and the
//                            non-quant dtype segmented control.
//
//   Queue                 — every task `_oq_manager` returns. Polls at 2 Hz
//                            while any task is active, idles otherwise.
//                            Completed quant tasks expose an "Upload to HF"
//                            button that opens the upload sheet.
//
//   Upload Tasks          — mirror of the Queue section for upload jobs.
//                            Polled in the same iteration as quant tasks
//                            (2 s while either side is active, 6 s idle).
//
//   About                 — static documentation card (matches the marketing
//                            copy in the HTML so users get the same context
//                            in either UI).

import SwiftUI
import Security

struct QuantizationScreen: View {
    @Environment(AppServices.self) private var services
    @State private var vm = QuantizationScreenVM()

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            ScreenHeader(
                eyebrow: String(localized: "quant.header.eyebrow",
                                defaultValue: "oQ Quantization",
                                comment: "Eyebrow text above the Quantization screen header"),
                title: String(localized: "quant.header.title",
                              defaultValue: "Quantize on device",
                              comment: "Main title for the Quantization screen header"),
                subtitle: String(localized: "quant.header.subtitle",
                                 defaultValue: "Pick a full-precision model, choose an oQ level, and oMLX builds a mixed-precision plan tuned to that model's per-layer sensitivity. Output is standard mlx-lm safetensors — usable in any MLX runtime.",
                                 comment: "Subtitle paragraph describing what the Quantization screen does")
            )

            SourceModelSection(
                models: vm.models,
                sensitivityCandidates: vm.sensitivityCandidates,
                selectedModelPath: $vm.selectedModelPath,
                sensitivityModelPath: $vm.sensitivityModelPath,
                oqLevel: $vm.oqLevel,
                precision: $vm.precision,
                supportsOqh: vm.selectedSupportsOqh,
                searchHelpers: vm.searchHelpers,
                searchHelperIds: $vm.searchHelperIds,
                variantSuffix: vm.variantSuffix,
                isStarting: vm.isStarting,
                modelsLoaded: vm.modelsLoaded,
                onStart: { vm.startQuantization(client: services.client) }
            )

            if vm.selectedModelPath.isEmpty == false {
                EstimateStrip(
                    memoryText: vm.memoryText,
                    bpwText: vm.bpwText,
                    outputSizeText: vm.outputSizeText
                )
            }

            if vm.precision != .oq {
                EnhancedQuantizationSection(
                    reuseCache: $vm.imatrixReuseCache,
                    cachePath: $vm.imatrixCachePath,
                    strictCoverage: $vm.imatrixStrict
                )
                .padding(.bottom, 12)
            }

            AdvancedSection(
                isOpen: $vm.advancedOpen,
                selectedIsVLM: vm.selectedIsVLM,
                selectedHasMTP: vm.selectedHasMTP,
                selectedHasBundledDspark: vm.selectedHasBundledDspark,
                selectedHasEngram: vm.selectedHasEngram,
                selectedEngramIsV41: vm.selectedEngramIsV41,
                textOnly: $vm.textOnly,
                preserveMtp: $vm.preserveMtp,
                preserveNgram: $vm.preserveNgram,
                dtype: $vm.dtype
            )
            .padding(.bottom, 12)

            MessageBanner(error: vm.lastError, success: vm.lastSuccess)

            if vm.modelsLoaded && vm.models.isEmpty {
                HintLine(text: String(localized: "quant.empty_models",
                                      defaultValue: "No full-precision models found on disk. Download one from the Downloads tab first.",
                                      comment: "Banner shown when no full-precision models are available to quantize"))
                    .padding(.horizontal, 14)
                    .padding(.top, 6)
            }

            QueueSection(
                tasks: vm.tasks,
                searchHelpers: vm.searchHelpers,
                onCancel: { id in vm.cancelTask(taskId: id, client: services.client) },
                onRemove: { id in vm.removeTask(taskId: id, client: services.client) },
                onUpload: { task in vm.uploadTarget = task },
                onAddHelper: { taskId, nodeId in
                    vm.addSearchHelper(taskId: taskId, nodeId: nodeId, client: services.client)
                },
                onHelperAction: { taskId, nodeId, action in
                    vm.searchHelperAction(taskId: taskId, nodeId: nodeId, action: action, client: services.client)
                }
            )

            UploadTasksSection(
                tasks: vm.uploadTasks,
                onCancel: { id in vm.cancelUpload(taskId: id, client: services.client) },
                onRemove: { id in vm.removeUpload(taskId: id, client: services.client) }
            )

            AboutSection()
        }
        .task { await vm.start(client: services.client) }
        .task(id: vm.precision) {
            while vm.precision == .oqh, !Task.isCancelled {
                if !vm.isStarting { await vm.loadSearchHelpers(client: services.client) }
                try? await Task.sleep(for: .seconds(15))
            }
        }
        .onDisappear { vm.stop() }
        .onChange(of: vm.selectedModelPath) { _, _ in
            // Sensitivity choice is per-source-model; reset when source changes
            // so the dropdown can't dangle at a stale path.
            vm.sensitivityModelPath = ""
            vm.preserveMtp = vm.selectedHasMTP
            vm.applyPrecisionSupport()
            vm.scheduleEstimateRefresh(client: services.client)
        }
        .onChange(of: vm.oqLevel) { _, _ in
            vm.applyPrecisionSupport()
            vm.scheduleEstimateRefresh(client: services.client)
        }
        .onChange(of: vm.preserveMtp) { _, _ in
            vm.scheduleEstimateRefresh(client: services.client)
        }
        .onChange(of: vm.preserveNgram) { _, _ in
            vm.scheduleEstimateRefresh(client: services.client)
        }
        .onChange(of: vm.textOnly) { _, _ in
            vm.scheduleEstimateRefresh(client: services.client)
        }
        .onChange(of: vm.dtype) { _, _ in
            vm.scheduleEstimateRefresh(client: services.client)
        }
        .sheet(item: $vm.uploadTarget) { task in
            UploadModalView(task: task, vm: vm, client: services.client)
        }
    }
}

// MARK: - Source model + start

private struct SourceModelSection: View {
    let models: [OQModelInfo]
    let sensitivityCandidates: [OQModelInfo]
    @Binding var selectedModelPath: String
    @Binding var sensitivityModelPath: String
    @Binding var oqLevel: Double
    @Binding var precision: OQPrecision
    let supportsOqh: Bool
    let searchHelpers: [OQSearchHelper]
    @Binding var searchHelperIds: [String]
    let variantSuffix: String
    let isStarting: Bool
    let modelsLoaded: Bool
    let onStart: () -> Void

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        SectionHeader(
            String(localized: "quant.source.title",
                   defaultValue: "Source Model",
                   comment: "Section heading for the source-model picker on the Quantization screen"),
            subtitle: modelsLoaded
                ? String(localized: "quant.source.subtitle.available",
                         defaultValue: "Full-precision models available: \(models.count)",
                         comment: "Subtitle for Source Model section. Placeholder is the full-precision model count")
                : String(localized: "quant.source.subtitle.loading",
                         defaultValue: "Loading…",
                         comment: "Subtitle while the source model list is loading")
        )

        ListGroup {
            Row(
                label: String(localized: "quant.source.row.source.label",
                              defaultValue: "Source",
                              comment: "Row label for the source-model picker"),
                sublabel: String(localized: "quant.source.row.source.sub",
                                 defaultValue: "Only full-precision models can be quantized",
                                 comment: "Row sublabel explaining the source-model picker constraint")
            ) {
                Popup(
                    selection: $selectedModelPath,
                    width: .controlWide,
                    options: modelOptions
                )
            }

            if !sensitivityCandidates.isEmpty && !selectedModelPath.isEmpty {
                Row(
                    label: String(localized: "quant.source.row.sensitivity.label",
                                  defaultValue: "Sensitivity model",
                                  comment: "Row label for the optional sensitivity-model picker"),
                    sublabel: String(localized: "quant.source.row.sensitivity.sub",
                                     defaultValue: "Use a quantized variant to analyze layer sensitivity with ~4× less memory",
                                     comment: "Row sublabel for the sensitivity-model picker")
                ) {
                    Popup(
                        selection: $sensitivityModelPath,
                        width: .controlWide,
                        options: sensitivityOptions
                    )
                }
            }

            Row(label: String(localized: "quant.source.row.level.label",
                              defaultValue: "oQ level",
                              comment: "Row label for the oQ level picker"),
                sublabel: String(localized: "quant.source.row.level.sub",
                                 defaultValue: "Lower bits = smaller, faster, less accurate",
                                 comment: "Row sublabel explaining the oQ level tradeoff")) {
                Popup(
                    selection: $oqLevel,
                    width: .controlCompact,
                    options: levelOptions
                )
            }

            Row(label: String(localized: "quant.source.row.precision.label",
                              defaultValue: "Precision",
                              comment: "Row label for the oQ, oQe or oQh precision picker"),
                sublabel: precisionSublabel,
                warning: precision == .oqh
                    ? String(localized: "quant.precision.oqh.time_warning",
                             defaultValue: "oQh can take hours to days, about 20 hours for Qwen3.8-Flash-Next on an M3 Ultra 512GB. CUDA helpers make it faster.",
                             comment: "Precision row warning when oQh is picked")
                    : nil) {
                Popup(
                    selection: $precision,
                    width: .controlMedium,
                    options: precisionOptions
                )
            }

            if precision == .oqh && !searchHelpers.isEmpty {
                Row(label: String(localized: "quant.source.row.search_helpers.label",
                                  defaultValue: "Search on CUDA helpers",
                                  comment: "Row label for the checkboxes that pick paired CUDA helpers for the oQh trellis search"),
                    sublabel: String(localized: "quant.source.row.search_helpers.sub",
                                     defaultValue: "Shares the oQh trellis search with paired NVIDIA helpers. The result is the same; it only finishes sooner.",
                                     comment: "Row sublabel explaining what searching on CUDA helpers does")) {
                    VStack(alignment: .leading, spacing: 6) {
                        ForEach(searchHelpers) { helper in
                            Toggle(isOn: searchHelperBinding(helper.nodeId)) {
                                VStack(alignment: .leading, spacing: 1) {
                                    Text(searchHelperLabel(helper))
                                        .font(.omlxText(DesignTokens.FontSize.subheadline))
                                    if !helper.available, let reason = helper.reason {
                                        Text(reason)
                                            .font(.omlxText(11.5))
                                            .foregroundStyle(theme.textSecondary)
                                    }
                                }
                            }
                            .toggleStyle(.checkbox)
                            .disabled(!helper.available)
                        }
                    }
                }
            }

            Row(isLast: true) {
                HStack {
                    Spacer()
                    Button {
                        onStart()
                    } label: {
                        if isStarting {
                            ProgressView()
                                .controlSize(.small)
                                .padding(.trailing, 2)
                            Text(String(localized: "quant.button.starting",
                                        defaultValue: "Starting…",
                                        comment: "Button label shown while a quantization start request is in flight"))
                        } else {
                            Label(String(localized: "quant.button.start",
                                         defaultValue: "Start Quantization",
                                         comment: "Primary button label that submits a quantization job"),
                                  systemImage: "sparkles")
                                .labelStyle(.titleAndIcon)
                        }
                    }
                    .buttonStyle(.omlx(.primary))
                    .disabled(isStarting || selectedModelPath.isEmpty)
                }
            }
        }
    }

    private func searchHelperLabel(_ helper: OQSearchHelper) -> String {
        guard helper.gpus > 0 else { return helper.name }
        let gpus = String(localized: "quant.source.row.search_helpers.gpus",
                          defaultValue: "GPUs: \(helper.gpus)",
                          comment: "GPU count next to a CUDA helper name. Placeholder is the number of GPUs")
        return "\(helper.name) · \(gpus)"
    }

    private func searchHelperBinding(_ nodeId: String) -> Binding<Bool> {
        Binding(
            get: { searchHelperIds.contains(nodeId) },
            set: { on in
                searchHelperIds.removeAll { $0 == nodeId }
                if on { searchHelperIds.append(nodeId) }
            }
        )
    }

    private var modelOptions: [PopupOption<String>] {
        var opts = [PopupOption(value: "",
                                label: String(localized: "quant.source.option.select",
                                              defaultValue: "Select a model…",
                                              comment: "Placeholder option in the source-model dropdown"))]
        opts += models.map { m in
            PopupOption(value: m.path, label: "\(m.sourceRepoId ?? m.name) (\(m.sizeFormatted))")
        }
        return opts
    }

    private var sensitivityOptions: [PopupOption<String>] {
        var opts = [PopupOption(value: "",
                                label: String(localized: "quant.source.option.no_sensitivity",
                                              defaultValue: "None (use source model)",
                                              comment: "Sentinel option meaning no sensitivity-model override"))]
        opts += sensitivityCandidates.map { m in
            PopupOption(value: m.path, label: "\(m.sourceRepoId ?? m.name) (\(m.sizeFormatted))")
        }
        return opts
    }

    private var precisionOptions: [PopupOption<OQPrecision>] {
        var opts = [
            PopupOption(value: OQPrecision.oq, label: "oQ"),
            PopupOption(value: .oqe,
                        label: String(localized: "quant.precision.oqe",
                                      defaultValue: "oQe (enhanced)",
                                      comment: "Precision picker option for oQe")),
        ]
        if supportsOqh {
            opts.append(PopupOption(value: .oqh,
                                    label: String(localized: "quant.precision.oqh",
                                                  defaultValue: "oQh (high precision)",
                                                  comment: "Precision picker option for oQh")))
        }
        return opts
    }

    private var precisionSublabel: String {
        switch precision {
        case .oq:
            String(localized: "quant.precision.oq.sub",
                   defaultValue: "Standard MLX model.",
                   comment: "Precision row sublabel when oQ is picked")
        case .oqe:
            String(localized: "quant.precision.oqe.sub",
                   defaultValue: "Standard MLX model, better rounding. Recommended.",
                   comment: "Precision row sublabel when oQe is picked")
        case .oqh:
            String(localized: "quant.precision.oqh.sub",
                   defaultValue: "Most accurate at low bits. Runs only in oMLX.",
                   comment: "Precision row sublabel when oQh is picked")
        }
    }

    // Mirrors the HTML <option>s. oQe and oQh keep the same bit levels, but
    // make the output variant explicit in the picker, as the web UI does.
    private var levelOptions: [PopupOption<Double>] {
        Self.levelValues.map { level in
            let number = level.rounded() == level ? String(Int(level)) : String(level)
            return PopupOption(value: level, label: "oQ\(number)\(variantSuffix)")
        }
    }

    private static let levelValues: [Double] = [2, 2.5, 2.7, 2.8, 3, 3.5, 4, 5, 6, 8]
}

// MARK: - Estimate strip

private struct EstimateStrip: View {
    let memoryText: String
    let bpwText: String
    let outputSizeText: String

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        HStack(spacing: 18) {
            pill(icon: "memorychip",
                 text: String(localized: "quant.estimate.memory",
                              defaultValue: "Est. memory: ~\(memoryText.isEmpty ? "—" : memoryText)",
                              comment: "Estimate pill: peak memory required to quantize. Placeholder is the formatted byte string"))
            pill(icon: "gauge.with.dots.needle.50percent",
                 text: bpwText.isEmpty
                    ? String(localized: "quant.estimate.calculating",
                             defaultValue: "Calculating…",
                             comment: "Estimate pill placeholder shown while values are being computed")
                    : String(localized: "quant.estimate.bpw",
                             defaultValue: "Effective \(bpwText) bpw",
                             comment: "Estimate pill: effective bits-per-weight. Placeholder is the formatted bpw value"))
            pill(icon: "shippingbox",
                 text: outputSizeText.isEmpty
                    ? String(localized: "quant.estimate.calculating",
                             defaultValue: "Calculating…",
                             comment: "Estimate pill placeholder shown while values are being computed")
                    : String(localized: "quant.estimate.output_size",
                             defaultValue: "Output size: ~\(outputSizeText)",
                             comment: "Estimate pill: predicted on-disk size of the quantized output. Placeholder is the formatted byte string"))
        }
        .padding(.horizontal, 14)
        .padding(.top, 4)
        .padding(.bottom, 10)
    }

    private func pill(icon: String, text: String) -> some View {
        HStack(spacing: 5) {
            Image(systemName: icon)
                .font(.system(size: 10.5))
                .foregroundStyle(theme.textTertiary)
            Text(text)
                .font(.omlxText(DesignTokens.FontSize.subheadline))
                .foregroundStyle(theme.textSecondary)
        }
    }
}

// MARK: - Advanced

private struct AdvancedSection: View {
    @Binding var isOpen: Bool
    let selectedIsVLM: Bool
    let selectedHasMTP: Bool
    let selectedHasBundledDspark: Bool
    let selectedHasEngram: Bool
    let selectedEngramIsV41: Bool
    @Binding var textOnly: Bool
    @Binding var preserveMtp: Bool
    @Binding var preserveNgram: Bool
    @Binding var dtype: String

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Button {
                withAnimation(.easeOut(duration: 0.15)) { isOpen.toggle() }
            } label: {
                HStack(spacing: 6) {
                    Image(systemName: isOpen ? "chevron.down" : "chevron.right")
                        .font(.system(size: 9, weight: .semibold))
                        .foregroundStyle(theme.textSecondary)
                    Text(String(localized: "quant.advanced.title",
                                defaultValue: "Advanced settings",
                                comment: "Collapsible header for the Quantization advanced-settings block"))
                        .font(.omlxText(DesignTokens.FontSize.subheadline, weight: .semibold))
                        .foregroundStyle(theme.textSecondary)
                        .textCase(.uppercase)
                        .kerning(0.6)
                    Spacer(minLength: 0)
                }
                .padding(.horizontal, 14)
                .padding(.top, 10)
                .padding(.bottom, 6)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)

            if isOpen {
                ListGroup {
                    if selectedIsVLM {
                        Row(
                            label: String(localized: "quant.advanced.text_only.label",
                                          defaultValue: "Text only",
                                          comment: "Toggle row label: drop vision encoder weights when quantizing a VLM"),
                            sublabel: String(localized: "quant.advanced.text_only.sub",
                                             defaultValue: "Exclude vision encoder weights (~2-3% smaller, text-only output)",
                                             comment: "Toggle row sublabel: text-only quantization effect")
                        ) {
                            RowSwitch(isOn: $textOnly)
                        }
                    }

                    if selectedHasBundledDspark {
                        Row(
                            label: String(localized: "quant.advanced.bundled_dspark.label",
                                          defaultValue: "Bundled DSpark drafter",
                                          comment: "Row label: the source ships a DSpark draft model that quantization keeps"),
                            sublabel: String(localized: "quant.advanced.bundled_dspark.sub",
                                             defaultValue: "Automatically preserved during quantization.",
                                             comment: "Row sublabel: the bundled DSpark draft is always kept")
                        )
                    } else {
                        Row(
                            label: String(localized: "quant.advanced.preserve_mtp.label",
                                          defaultValue: "Preserve MTP",
                                          comment: "Toggle row label: keep multi-token prediction heads"),
                            sublabel: selectedHasMTP
                                ? String(localized: "quant.advanced.preserve_mtp.sub.available",
                                         defaultValue: "Keep multi-token prediction heads in the quantized output",
                                         comment: "Toggle row sublabel when MTP is available")
                                : String(localized: "quant.advanced.preserve_mtp.sub.unavailable",
                                         defaultValue: "Unavailable — source model has no MTP heads",
                                         comment: "Toggle row sublabel when MTP isn't supported by the chosen source")
                        ) {
                            RowSwitch(isOn: $preserveMtp)
                                .disabled(!selectedHasMTP)
                        }
                    }

                    if selectedHasEngram {
                        Row(
                            label: selectedEngramIsV41
                                ? String(localized: "quant.advanced.preserve_ngram.label",
                                         defaultValue: "Keep original Engram tables",
                                         comment: "Toggle row label: keep DeepSeek V4.1 Engram tables in FP8")
                                : String(localized: "quant.advanced.preserve_ngram_qwen4.label",
                                         defaultValue: "Keep original PLE table",
                                         comment: "Toggle row label: keep the Qwen4 n-gram PLE table at full precision"),
                            sublabel: selectedEngramIsV41
                                ? String(localized: "quant.advanced.preserve_ngram.sub",
                                         defaultValue: "Keep the Engram tables in FP8 instead of 4-bit (larger on disk)",
                                         comment: "Toggle row sublabel: effect of keeping the original Engram tables")
                                : String(localized: "quant.advanced.preserve_ngram_qwen4.sub",
                                         defaultValue: "Keep the n-gram PLE table at its original precision instead of quantizing it (larger on disk)",
                                         comment: "Toggle row sublabel: effect of keeping the Qwen4 PLE table")
                        ) {
                            RowSwitch(isOn: $preserveNgram)
                        }
                    }

                    Row(
                        label: String(localized: "quant.advanced.dtype.label",
                                      defaultValue: "Non-quant dtype",
                                      comment: "Segmented row label: precision for tensors not getting quantized"),
                        sublabel: String(localized: "quant.advanced.dtype.sub",
                                         defaultValue: "Precision for tensors that stay un-quantized (norms, scales)",
                                         comment: "Segmented row sublabel explaining what dtype controls"),
                        isLast: true
                    ) {
                        Segmented(selection: $dtype, options: [
                            ("bfloat16", "bfloat16"),
                            ("float16",  "float16"),
                        ])
                    }
                }
            }
        }
    }
}

// MARK: - Enhanced quantization (oQe)

/// Controls the optional imatrix calibration pass used by oQe. The server
/// generates a cache path when this field is left blank, so an empty value is
/// intentionally sent rather than replaced with a client-specific path.
private struct EnhancedQuantizationSection: View {
    @Binding var reuseCache: Bool
    @Binding var cachePath: String
    @Binding var strictCoverage: Bool

    var body: some View {
        SectionHeader(
            String(localized: "quant.enhanced.title",
                   defaultValue: "Imatrix calibration",
                   comment: "Section title for the optional oQe imatrix-calibration controls"),
            subtitle: String(localized: "quant.enhanced.subtitle",
                             defaultValue: "Used by oQe and oQh.",
                             comment: "Section subtitle explaining oQe imatrix calibration")
        )

        ListGroup {
            Row(
                label: String(localized: "quant.enhanced.reuse.label",
                              defaultValue: "Reuse imatrix cache",
                              comment: "Toggle label for reusing a compatible oQe imatrix cache"),
                sublabel: String(localized: "quant.enhanced.reuse.sub",
                                 defaultValue: "Use a compatible cached imatrix when available; otherwise collect a new one.",
                                 comment: "Toggle sublabel for the oQe imatrix cache reuse option")
            ) {
                RowSwitch(isOn: $reuseCache)
            }

            Row(
                label: String(localized: "quant.enhanced.cache_path.label",
                              defaultValue: "Imatrix cache path",
                              comment: "Label for the optional oQe imatrix cache path input"),
                sublabel: String(localized: "quant.enhanced.cache_path.sub",
                                 defaultValue: "Leave empty to use an automatic cache location.",
                                 comment: "Sublabel for the optional oQe imatrix cache path input")
            ) {
                TextInput(
                    text: $cachePath,
                    placeholder: String(localized: "quant.enhanced.cache_path.placeholder",
                                        defaultValue: "Automatic",
                                        comment: "Placeholder for an automatically selected oQe imatrix cache path"),
                    mono: true,
                    width: .controlWide
                )
            }

            Row(
                label: String(localized: "quant.enhanced.strict.label",
                              defaultValue: "Strict imatrix coverage",
                              comment: "Toggle label for requiring imatrix entries for every quantized tensor"),
                sublabel: String(localized: "quant.enhanced.strict.sub",
                                 defaultValue: "Fail when a quantized tensor has no matching imatrix entry instead of falling back to standard oQ.",
                                 comment: "Toggle sublabel for strict oQe imatrix coverage"),
                isLast: true
            ) {
                RowSwitch(isOn: $strictCoverage)
            }
        }
    }
}

// MARK: - Queue

private struct QueueSection: View {
    let tasks: [OQTaskDTO]
    let searchHelpers: [OQSearchHelper]
    let onCancel: (String) -> Void
    let onRemove: (String) -> Void
    let onUpload: (OQTaskDTO) -> Void
    let onAddHelper: (String, String) -> Void
    let onHelperAction: (String, String, String) -> Void

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        if tasks.isEmpty {
            EmptyView()
        } else {
            SectionHeader(String(localized: "quant.queue.title",
                                  defaultValue: "Queue",
                                  comment: "Section heading for the quantization task queue"),
                          subtitle: String(localized: "quant.queue.subtitle",
                                           defaultValue: "Tasks: \(tasks.count)",
                                           comment: "Subtitle for the Queue section. Placeholder is the task count"))

            ListGroup {
                ForEach(Array(tasks.enumerated()), id: \.element.id) { idx, task in
                    FreeRow(isLast: idx == tasks.count - 1) {
                        QueueRow(
                            task: task,
                            searchHelpers: searchHelpers,
                            onCancel: { onCancel(task.taskId) },
                            onRemove: { onRemove(task.taskId) },
                            onUpload: { onUpload(task) },
                            onAddHelper: { nodeId in onAddHelper(task.taskId, nodeId) },
                            onHelperAction: { nodeId, action in
                                onHelperAction(task.taskId, nodeId, action)
                            }
                        )
                    }
                }
            }
        }
    }
}

private struct QueueRow: View {
    let task: OQTaskDTO
    let searchHelpers: [OQSearchHelper]
    let onCancel: () -> Void
    let onRemove: () -> Void
    let onUpload: () -> Void
    let onAddHelper: (String) -> Void
    let onHelperAction: (String, String) -> Void

    @Environment(\.omlxTheme) private var theme

    private var helperStatuses: [OQTaskHelperStatus] {
        task.searchHelperStatus ?? []
    }

    private var addableHelpers: [OQSearchHelper] {
        let known = Set(helperStatuses.map { $0.nodeId })
        return searchHelpers.filter { $0.available && !known.contains($0.nodeId) }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                Image(systemName: "sparkles")
                    .font(.system(size: 12))
                    .foregroundStyle(theme.blueDot)
                Text(task.outputName)
                    .font(.omlxMono(DesignTokens.FontSize.callout))
                    .foregroundStyle(theme.text)
                    .lineLimit(1)
                    .truncationMode(.middle)
                StatusChip(status: task.statusEnum)
                Spacer(minLength: 4)
                Text(elapsedText)
                    .font(.omlxMono(DesignTokens.FontSize.subheadline))
                    .foregroundStyle(theme.textTertiary)
                if task.statusEnum == .completed {
                    Button {
                        onUpload()
                    } label: {
                        Label(String(localized: "quant.queue.upload",
                                     defaultValue: "Upload to HF",
                                     comment: "Button label on a completed quant task that opens the HF upload sheet"),
                              systemImage: "arrow.up.circle")
                            .labelStyle(.titleAndIcon)
                    }
                    .buttonStyle(.omlx(.normal, size: .small))
                    .help(String(localized: "quant.queue.upload.help",
                                 defaultValue: "Upload to Hugging Face Hub",
                                 comment: "Tooltip on the Upload to HF button"))
                }
                Button {
                    if task.isActive { onCancel() } else { onRemove() }
                } label: {
                    Image(systemName: "xmark")
                        .font(.system(size: 11))
                }
                .buttonStyle(.omlx(.plain, size: .small))
                .help(task.isActive
                      ? String(localized: "quant.queue.cancel.help",
                               defaultValue: "Cancel",
                               comment: "Tooltip on the X button for an active quant task")
                      : String(localized: "quant.queue.remove.help",
                               defaultValue: "Remove",
                               comment: "Tooltip on the X button for a terminal quant task"))
            }
            if task.isActive {
                ProgressBar(progress: max(0, min(task.progress / 100, 1)), colors: [Color(rgb24: 0xFF2D55), Color(rgb24: 0xAF52DE)])
                HStack(spacing: 8) {
                    if !task.phase.isEmpty {
                        Text(task.phase)
                            .font(.omlxText(DesignTokens.FontSize.subheadline))
                            .foregroundStyle(theme.textSecondary)
                    }
                    Spacer(minLength: 0)
                    Text(progressText)
                        .font(.omlxMono(DesignTokens.FontSize.subheadline))
                        .foregroundStyle(theme.textTertiary)
                }
            }
            if task.isActive && task.hadamard == true
                && (!helperStatuses.isEmpty || !addableHelpers.isEmpty) {
                VStack(alignment: .leading, spacing: 4) {
                    Text(String(localized: "quant.queue.helpers",
                                defaultValue: "CUDA search helpers",
                                comment: "Label above the live CUDA search helper controls of a running oQh task"))
                        .font(.omlxText(DesignTokens.FontSize.subheadline, weight: .semibold))
                        .foregroundStyle(theme.textSecondary)
                    ForEach(helperStatuses) { helper in
                        HStack(spacing: 6) {
                            Text(helper.name)
                                .font(.omlxMono(DesignTokens.FontSize.subheadline))
                                .foregroundStyle(theme.text)
                            Text(helperStateLabel(helper.state))
                                .font(.omlxText(DesignTokens.FontSize.subheadline))
                                .foregroundStyle(theme.textTertiary)
                            Spacer(minLength: 4)
                            if helper.state == "active" {
                                Button(String(localized: "quant.queue.helper.pause",
                                              defaultValue: "Pause",
                                              comment: "Button that pauses a CUDA search helper during oQh quantization")) {
                                    onHelperAction(helper.nodeId, "pause")
                                }
                                .buttonStyle(.omlx(.normal, size: .small))
                            } else if helper.state == "paused" {
                                Button(String(localized: "quant.queue.helper.resume",
                                              defaultValue: "Resume",
                                              comment: "Button that resumes a paused CUDA search helper during oQh quantization")) {
                                    onHelperAction(helper.nodeId, "resume")
                                }
                                .buttonStyle(.omlx(.normal, size: .small))
                            } else if helper.state == "connecting" || helper.state == "disconnected" {
                                Button(String(localized: "quant.queue.helper.reconnect",
                                              defaultValue: "Reconnect",
                                              comment: "Button that reconnects a CUDA search helper during oQh quantization")) {
                                    onHelperAction(helper.nodeId, "reconnect")
                                }
                                .buttonStyle(.omlx(.normal, size: .small))
                            }
                            Button(String(localized: "quant.queue.helper.remove",
                                          defaultValue: "Remove",
                                          comment: "Button that removes a CUDA search helper from an oQh task")) {
                                onHelperAction(helper.nodeId, "remove")
                            }
                            .buttonStyle(.omlx(.normal, size: .small))
                        }
                        if !helper.lastError.isEmpty {
                            Text(helper.lastError)
                                .font(.omlxMono(10.5))
                                .foregroundStyle(theme.redDot)
                                .lineLimit(2)
                        }
                    }
                    if !addableHelpers.isEmpty {
                        HStack(spacing: 6) {
                            ForEach(addableHelpers) { helper in
                                Button("+ \(helper.name)") {
                                    onAddHelper(helper.nodeId)
                                }
                                .buttonStyle(.omlx(.normal, size: .small))
                            }
                        }
                    }
                }
                .padding(.top, 2)
            }
            if !task.error.isEmpty {
                Text(task.error)
                    .font(.omlxMono(10.5))
                    .foregroundStyle(theme.redDot)
                    .lineLimit(3)
            }
        }
    }

    private func helperStateLabel(_ state: String) -> String {
        switch state {
        case "active":
            return String(localized: "quant.queue.helper.state.active",
                          defaultValue: "active",
                          comment: "State label for a CUDA search helper taking oQh search chunks")
        case "paused":
            return String(localized: "quant.queue.helper.state.paused",
                          defaultValue: "paused",
                          comment: "State label for a paused CUDA search helper")
        case "pausing":
            return String(localized: "quant.queue.helper.state.pausing",
                          defaultValue: "pausing",
                          comment: "State label for a CUDA search helper waiting for in-flight chunks to finish")
        case "connecting":
            return String(localized: "quant.queue.helper.state.connecting",
                          defaultValue: "connecting",
                          comment: "State label for a CUDA search helper being reconnected")
        case "disconnected":
            return String(localized: "quant.queue.helper.state.disconnected",
                          defaultValue: "disconnected",
                          comment: "State label for a disconnected CUDA search helper")
        case "pending":
            return String(localized: "quant.queue.helper.state.pending",
                          defaultValue: "waiting for oQh",
                          comment: "State label for a CUDA search helper queued until the oQh search starts")
        default:
            return state
        }
    }

    private var progressText: String {
        // While running, show "67%". When complete, server emits 100 anyway.
        "\(Int(task.progress.rounded()))%"
    }

    private var elapsedText: String {
        let now = Date().timeIntervalSince1970
        let start = task.startedAt > 0 ? task.startedAt : task.createdAt
        let end = task.completedAt > 0 ? task.completedAt : now
        let secs = max(0, end - start)
        if secs < 60 { return "\(Int(secs))s" }
        let m = Int(secs / 60)
        let s = Int(secs.truncatingRemainder(dividingBy: 60))
        return "\(m)m \(s)s"
    }
}

private struct StatusChip: View {
    let status: OQTaskDTO.Status?
    @Environment(\.omlxTheme) private var theme

    var body: some View {
        let cfg: (Color, String) = {
            switch status {
            case .pending:    return (theme.textTertiary,
                                       String(localized: "quant.status.pending",
                                              defaultValue: "Pending",
                                              comment: "Status chip label for a queued quantization task"))
            case .loading:    return (theme.blueDot,
                                       String(localized: "quant.status.loading",
                                              defaultValue: "Loading",
                                              comment: "Status chip label while the source model is being loaded"))
            case .quantizing: return (theme.blueDot,
                                       String(localized: "quant.status.quantizing",
                                              defaultValue: "Quantizing",
                                              comment: "Status chip label while quantization is running"))
            case .saving:     return (theme.blueDot,
                                       String(localized: "quant.status.saving",
                                              defaultValue: "Saving",
                                              comment: "Status chip label while the quantized output is being written"))
            case .completed:  return (theme.greenDot,
                                       String(localized: "quant.status.completed",
                                              defaultValue: "Completed",
                                              comment: "Status chip label for a finished quantization"))
            case .failed:     return (theme.redDot,
                                       String(localized: "quant.status.failed",
                                              defaultValue: "Failed",
                                              comment: "Status chip label for a failed quantization"))
            case .cancelled:  return (theme.textTertiary,
                                       String(localized: "quant.status.cancelled",
                                              defaultValue: "Cancelled",
                                              comment: "Status chip label for a quantization cancelled by the user"))
            case .none:       return (theme.textTertiary, "—")
            }
        }()
        Text(cfg.1)
            .font(.omlxText(DesignTokens.FontSize.caption, weight: .semibold))
            .foregroundStyle(cfg.0)
            .padding(.horizontal, 6)
            .padding(.vertical, 1)
            .background(cfg.0.opacity(0.12))
            .clipShape(Capsule())
    }
}

// MARK: - Upload tasks

// Renders the HF upload queue. Mirrors `QueueSection` for visual parity but
// reads from `vm.uploadTasks` and exposes an "Open" link for completed jobs
// so the user can jump to the freshly published repo on huggingface.co.
private struct UploadTasksSection: View {
    let tasks: [HFUploadTaskDTO]
    let onCancel: (String) -> Void
    let onRemove: (String) -> Void

    @Environment(\.omlxTheme) private var theme

    private var activeCount: Int { tasks.filter { $0.isActive }.count }
    private var completedCount: Int { tasks.filter { $0.statusEnum == .completed }.count }

    var body: some View {
        if tasks.isEmpty {
            EmptyView()
        } else {
            SectionHeader(
                String(localized: "quant.uploads.title",
                       defaultValue: "Uploads",
                       comment: "Section heading for the HF upload task list"),
                subtitle: String(localized: "quant.uploads.subtitle",
                                 defaultValue: "Active: \(activeCount) / completed: \(completedCount)",
                                 comment: "Subtitle for Uploads section. Placeholders: active count, completed count")
            )

            ListGroup {
                ForEach(Array(tasks.enumerated()), id: \.element.id) { idx, task in
                    FreeRow(isLast: idx == tasks.count - 1) {
                        UploadRow(
                            task: task,
                            onCancel: { onCancel(task.taskId) },
                            onRemove: { onRemove(task.taskId) }
                        )
                    }
                }
            }
        }
    }
}

private struct UploadRow: View {
    let task: HFUploadTaskDTO
    let onCancel: () -> Void
    let onRemove: () -> Void

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                Image(systemName: "arrow.up.circle")
                    .font(.system(size: 12))
                    .foregroundStyle(theme.blueDot)
                Text(task.modelName)
                    .font(.omlxMono(DesignTokens.FontSize.callout))
                    .foregroundStyle(theme.text)
                    .lineLimit(1)
                    .truncationMode(.middle)
                UploadStatusChip(status: task.statusEnum)
                Spacer(minLength: 4)
                if task.statusEnum == .completed, !task.repoUrl.isEmpty,
                   let url = URL(string: task.repoUrl) {
                    Button {
                        NSWorkspace.shared.open(url)
                    } label: {
                        Label(String(localized: "quant.uploads.open",
                                     defaultValue: "Open",
                                     comment: "Button label that opens the published HF repo URL in a browser"),
                              systemImage: "arrow.up.right.square")
                            .labelStyle(.titleAndIcon)
                    }
                    .buttonStyle(.omlx(.plain, size: .small))
                    .help(task.repoUrl)
                }
                Button {
                    if task.isActive { onCancel() } else { onRemove() }
                } label: {
                    Image(systemName: "xmark")
                        .font(.system(size: 11))
                }
                .buttonStyle(.omlx(.plain, size: .small))
                .help(task.isActive
                      ? String(localized: "quant.uploads.cancel.help",
                               defaultValue: "Cancel",
                               comment: "Tooltip on the X button for an active upload task")
                      : String(localized: "quant.uploads.remove.help",
                               defaultValue: "Remove",
                               comment: "Tooltip on the X button for a terminal upload task"))
            }
            if task.isActive {
                ProgressBar(progress: max(0, min(task.progress / 100, 1)), colors: [Color(rgb24: 0xFF2D55), Color(rgb24: 0xAF52DE)])
                HStack(spacing: 8) {
                    Text(task.repoId)
                        .font(.omlxMono(DesignTokens.FontSize.subheadline))
                        .foregroundStyle(theme.textSecondary)
                        .lineLimit(1)
                        .truncationMode(.middle)
                    Spacer(minLength: 0)
                    Text("\(Int(task.progress.rounded()))%")
                        .font(.omlxMono(DesignTokens.FontSize.subheadline))
                        .foregroundStyle(theme.textTertiary)
                }
            } else if !task.repoId.isEmpty {
                Text(task.repoId)
                    .font(.omlxMono(DesignTokens.FontSize.subheadline))
                    .foregroundStyle(theme.textTertiary)
                    .lineLimit(1)
                    .truncationMode(.middle)
            }
            if !task.error.isEmpty {
                Text(task.error)
                    .font(.omlxMono(10.5))
                    .foregroundStyle(theme.redDot)
                    .lineLimit(3)
            }
        }
    }
}

private struct UploadStatusChip: View {
    let status: HFUploadTaskDTO.Status?
    @Environment(\.omlxTheme) private var theme

    var body: some View {
        let cfg: (Color, String) = {
            switch status {
            case .pending:   return (theme.textTertiary,
                                      String(localized: "quant.upload_status.pending",
                                             defaultValue: "Pending",
                                             comment: "Status chip label for a queued upload"))
            case .uploading: return (theme.blueDot,
                                      String(localized: "quant.upload_status.uploading",
                                             defaultValue: "Uploading",
                                             comment: "Status chip label while an upload is in progress"))
            case .completed: return (theme.greenDot,
                                      String(localized: "quant.upload_status.completed",
                                             defaultValue: "Completed",
                                             comment: "Status chip label for a finished upload"))
            case .failed:    return (theme.redDot,
                                      String(localized: "quant.upload_status.failed",
                                             defaultValue: "Failed",
                                             comment: "Status chip label for a failed upload"))
            case .cancelled: return (theme.textTertiary,
                                      String(localized: "quant.upload_status.cancelled",
                                             defaultValue: "Cancelled",
                                             comment: "Status chip label for an upload cancelled by the user"))
            case .none:      return (theme.textTertiary, "—")
            }
        }()
        Text(cfg.1)
            .font(.omlxText(DesignTokens.FontSize.caption, weight: .semibold))
            .foregroundStyle(cfg.0)
            .padding(.horizontal, 6)
            .padding(.vertical, 1)
            .background(cfg.0.opacity(0.12))
            .clipShape(Capsule())
    }
}

// MARK: - Upload modal

// Sheet presented when the user taps "Upload to HF" on a completed quant
// task. Three sections (Credentials / Repository / README) feed
// `POST /admin/api/upload/start` once the token has been validated and a
// repo name entered. Body submission closes the sheet via uploadTarget=nil.
private struct UploadModalView: View {
    let task: OQTaskDTO
    @Bindable var vm: QuantizationScreenVM
    let client: OMLXClient

    @Environment(\.omlxTheme) private var theme

    /// Editable repo name. Pre-filled with the quant task's output name —
    /// users are free to rename before publish.
    @State private var repoName: String = ""
    @State private var isPrivate: Bool = false
    /// "" sentinel triggers the auto-generated README path. Any other value
    /// is the absolute path of another local model whose README will be
    /// copied verbatim.
    @State private var readmeSourcePath: String = ""
    @State private var addRedownloadNotice: Bool = true
    @State private var isStarting: Bool = false
    @State private var localError: String?

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            // Sheet header — explicit since `SectionHeader` styles map to a
            // scrollable screen, not a modal.
            VStack(alignment: .leading, spacing: 4) {
                Text(String(localized: "quant.upload_modal.title",
                            defaultValue: "Upload to Hugging Face",
                            comment: "Title of the upload-to-HF sheet"))
                    .font(.omlxText(DesignTokens.FontSize.title3, weight: .semibold))
                    .foregroundStyle(theme.text)
                Text(task.outputName)
                    .font(.omlxMono(11.5))
                    .foregroundStyle(theme.textSecondary)
                    .lineLimit(1)
                    .truncationMode(.middle)
            }
            .padding(.horizontal, 14)
            .padding(.top, 16)
            .padding(.bottom, 8)

            credentialsSection
            repositorySection
            readmeSection

            if let err = localError, !err.isEmpty {
                HStack(alignment: .top, spacing: 8) {
                    Image(systemName: "exclamationmark.triangle.fill")
                        .foregroundStyle(theme.redDot)
                        .font(.system(size: 11))
                        .padding(.top, 1)
                    Text(err)
                        .font(.omlxText(11.5))
                        .foregroundStyle(theme.text)
                        .fixedSize(horizontal: false, vertical: true)
                    Spacer(minLength: 0)
                }
                .padding(10)
                .background(theme.redDot.opacity(0.08))
                .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                .padding(.horizontal, 14)
                .padding(.top, 6)
            }

            footer
        }
        .frame(width: 560)
        .frame(minHeight: 480)
        .background(theme.windowBg)
        .onAppear {
            repoName = task.outputName
            readmeSourcePath = ""
            addRedownloadNotice = true
            localError = nil
        }
    }

    // MARK: Credentials

    private var credentialsSection: some View {
        VStack(alignment: .leading, spacing: 0) {
            SectionHeader(
                String(localized: "quant.upload_modal.credentials.title",
                       defaultValue: "Credentials",
                       comment: "Section heading inside the upload sheet for the HF token row"),
                subtitle: vm.uploadValidatedUsername.map {
                    String(localized: "quant.upload_modal.credentials.subtitle.logged_in",
                           defaultValue: "Logged in as @\($0)",
                           comment: "Subtitle when a token has been validated. Placeholder is the HF username")
                }
                    ?? String(localized: "quant.upload_modal.credentials.subtitle.needs_validate",
                              defaultValue: "Validate a token to enable upload",
                              comment: "Subtitle when no token has been validated yet")
            )

            ListGroup {
                Row(
                    label: String(localized: "quant.upload_modal.token.label",
                                  defaultValue: "HF token",
                                  comment: "Row label for the HF token input"),
                    sublabel: String(localized: "quant.upload_modal.token.set_in_settings",
                                     defaultValue: "Set in Settings > Server. Needs write access to your account.",
                                     comment: "Row sublabel explaining where the HF token is set")
                ) {
                    Button {
                        Task {
                            await vm.validateUploadToken(client: client)
                            localError = vm.lastUploadError
                        }
                    } label: {
                        if vm.isValidatingToken {
                            ProgressView().controlSize(.small)
                            Text(String(localized: "quant.upload_modal.token.validating",
                                        defaultValue: "Validating…",
                                        comment: "Button label while the HF token validation request is in flight"))
                        } else {
                            Text(vm.uploadValidatedUsername == nil
                                 ? String(localized: "quant.upload_modal.token.validate",
                                          defaultValue: "Validate",
                                          comment: "Button label that triggers HF token validation")
                                 : String(localized: "quant.upload_modal.token.revalidate",
                                          defaultValue: "Re-validate",
                                          comment: "Button label that re-runs HF token validation after a successful one"))
                        }
                    }
                    .buttonStyle(.omlx(.normal, size: .small))
                    .disabled(vm.isValidatingToken)
                }

                if vm.uploadValidatedUsername != nil && !vm.uploadOrgs.isEmpty {
                    Row(
                        label: String(localized: "quant.upload_modal.namespace.label",
                                      defaultValue: "Target namespace",
                                      comment: "Row label for the HF namespace picker (user or org)"),
                        sublabel: String(localized: "quant.upload_modal.namespace.sub.with_orgs",
                                         defaultValue: "Publish under your account or one of your orgs",
                                         comment: "Row sublabel when orgs are available to publish under"),
                        isLast: true
                    ) {
                        Popup(
                            selection: $vm.uploadNamespace,
                            width: .controlMedium,
                            options: namespaceOptions
                        )
                    }
                } else {
                    // Make the last visible row in the group flush with the
                    // bottom rounded edge by toggling `isLast` on it.
                    Row(
                        label: String(localized: "quant.upload_modal.namespace.label",
                                      defaultValue: "Target namespace",
                                      comment: "Row label for the HF namespace picker (user or org)"),
                        sublabel: vm.uploadValidatedUsername == nil
                            ? String(localized: "quant.upload_modal.namespace.sub.unvalidated",
                                     defaultValue: "Available after validation",
                                     comment: "Row sublabel before any token has been validated")
                            : String(localized: "quant.upload_modal.namespace.sub.user_only",
                                     defaultValue: "Your account is the only available namespace",
                                     comment: "Row sublabel when the validated user has no orgs"),
                        isLast: true
                    ) {
                        Text(vm.uploadNamespace.isEmpty ? "—" : "@\(vm.uploadNamespace)")
                            .font(.omlxText(DesignTokens.FontSize.body, weight: .medium))
                            .foregroundStyle(theme.textSecondary)
                    }
                }
            }
        }
    }

    // MARK: Repository

    private var repositorySection: some View {
        VStack(alignment: .leading, spacing: 0) {
            SectionHeader(String(localized: "quant.upload_modal.repo.title",
                                  defaultValue: "Repository",
                                  comment: "Section heading for the repo-config rows inside the upload sheet"))
            ListGroup {
                Row(
                    label: String(localized: "quant.upload_modal.repo_name.label",
                                  defaultValue: "Repo name",
                                  comment: "Row label for the editable HF repo name"),
                    sublabel: String(localized: "quant.upload_modal.repo_name.sub",
                                     defaultValue: "Full repo id will be \(vm.uploadNamespace.isEmpty ? "<namespace>" : vm.uploadNamespace)/<repo-name>",
                                     comment: "Row sublabel previewing the full repo id. Placeholder is namespace or <namespace> sentinel")
                ) {
                    HStack(spacing: 6) {
                        Text(vm.uploadNamespace.isEmpty ? "<namespace>/" : "\(vm.uploadNamespace)/")
                            .font(.omlxMono(11.5))
                            .foregroundStyle(theme.textSecondary)
                            .lineLimit(1)
                            .truncationMode(.head)
                            .frame(maxWidth: 120, alignment: .trailing)
                            .fixedSize()
                        TextInput(
                            text: $repoName,
                            placeholder: "model-id",
                            mono: true,
                            width: .controlMedium
                        )
                    }
                }

                Row(
                    label: String(localized: "quant.upload_modal.private.label",
                                  defaultValue: "Private repo",
                                  comment: "Toggle row label: publish as private"),
                    sublabel: String(localized: "quant.upload_modal.private.sub",
                                     defaultValue: "Only you and your org will see this model",
                                     comment: "Toggle row sublabel explaining the private flag"),
                    isLast: true
                ) {
                    RowSwitch(isOn: $isPrivate)
                }
            }
        }
    }

    // MARK: README

    private var readmeSection: some View {
        VStack(alignment: .leading, spacing: 0) {
            SectionHeader(String(localized: "quant.upload_modal.readme.title",
                                  defaultValue: "README",
                                  comment: "Section heading for the README configuration inside the upload sheet"))
            ListGroup {
                Row(
                    label: String(localized: "quant.upload_modal.readme_source.label",
                                  defaultValue: "Source",
                                  comment: "Row label for the README source picker"),
                    sublabel: String(localized: "quant.upload_modal.readme_source.sub",
                                     defaultValue: "Generate a default card or copy from another local model",
                                     comment: "Row sublabel explaining the README source options")
                ) {
                    Popup(
                        selection: $readmeSourcePath,
                        width: .controlWide,
                        options: readmeOptions
                    )
                }
                if readmeSourcePath.isEmpty {
                    Row(
                        label: String(localized: "quant.upload_modal.notice.label.add",
                                      defaultValue: "Add re-download notice",
                                      comment: "Toggle row label: append a re-download banner to the auto-generated README"),
                        sublabel: String(localized: "quant.upload_modal.notice.sub.add",
                                         defaultValue: "Append a banner reminding downstream users to re-pull",
                                         comment: "Toggle row sublabel for the re-download notice"),
                        isLast: true
                    ) {
                        RowSwitch(isOn: $addRedownloadNotice)
                    }
                } else {
                    // Trailing row stays flush even when the toggle is hidden.
                    Row(
                        label: String(localized: "quant.upload_modal.notice.label.copied",
                                      defaultValue: "Re-download notice",
                                      comment: "Row label when README is copied — notice toggle is disabled"),
                        sublabel: String(localized: "quant.upload_modal.notice.sub.copied",
                                         defaultValue: "Disabled when copying an existing README",
                                         comment: "Row sublabel explaining why the notice toggle is off"),
                        isLast: true
                    ) {
                        Text(String(localized: "quant.upload_modal.notice.off",
                                    defaultValue: "Off",
                                    comment: "Value text displayed when the re-download notice is unavailable"))
                            .font(.omlxText(DesignTokens.FontSize.body, weight: .medium))
                            .foregroundStyle(theme.textTertiary)
                    }
                }
            }
        }
    }

    // MARK: Footer

    private var footer: some View {
        HStack(spacing: 8) {
            Spacer()
            Button(String(localized: "common.cancel",
                          defaultValue: "Cancel",
                          comment: "Generic cancel button")) { vm.uploadTarget = nil }
                .buttonStyle(.omlx(.normal, size: .regular))
                .keyboardShortcut(.cancelAction)
            Button {
                submit()
            } label: {
                if isStarting {
                    ProgressView().controlSize(.small)
                    Text(String(localized: "quant.upload_modal.uploading",
                                defaultValue: "Uploading…",
                                comment: "Footer button label shown while the upload start request is in flight"))
                } else {
                    Label(String(localized: "quant.upload_modal.upload",
                                 defaultValue: "Upload",
                                 comment: "Primary footer button label that starts the HF upload"),
                          systemImage: "arrow.up.circle.fill")
                        .labelStyle(.titleAndIcon)
                }
            }
            .buttonStyle(.omlx(.primary))
            .disabled(!canSubmit || isStarting)
            .keyboardShortcut(.defaultAction)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 12)
    }

    // MARK: Helpers

    private var canSubmit: Bool {
        vm.uploadValidatedUsername != nil
        && !vm.uploadNamespace.isEmpty
        && !repoName.trimmingCharacters(in: .whitespaces).isEmpty
    }

    private var namespaceOptions: [PopupOption<String>] {
        var opts: [PopupOption<String>] = []
        if let user = vm.uploadValidatedUsername {
            opts.append(PopupOption(value: user, label: "@\(user)"))
        }
        for org in vm.uploadOrgs {
            opts.append(PopupOption(value: org.name, label: org.name))
        }
        return opts
    }

    private var readmeOptions: [PopupOption<String>] {
        var opts = [PopupOption(value: "",
                                label: String(localized: "quant.upload_modal.readme_source.auto",
                                              defaultValue: "Auto-generate",
                                              comment: "Default option in the README source picker meaning generate a default card"))]
        opts += vm.uploadCandidateModels.map { m in
            PopupOption(value: m.path,
                        label: String(localized: "quant.upload_modal.readme_source.copy_from",
                                      defaultValue: "Copy from \(m.name)",
                                      comment: "README source option that copies an existing model's README. Placeholder is the source model name"))
        }
        return opts
    }

    private func submit() {
        let trimmed = repoName.trimmingCharacters(in: .whitespaces)
        guard canSubmit else { return }
        isStarting = true
        localError = nil
        let body = HFUploadStartRequest(
            modelPath: task.outputPath,
            repoId: "\(vm.uploadNamespace)/\(trimmed)",
            readmeSourcePath: readmeSourcePath,
            autoReadme: readmeSourcePath.isEmpty,
            redownloadNotice: readmeSourcePath.isEmpty && addRedownloadNotice,
            private: isPrivate
        )
        Task { @MainActor in
            await vm.startUpload(body: body, client: client)
            isStarting = false
            if let err = vm.lastUploadError, !err.isEmpty {
                localError = err
            } else {
                vm.uploadTarget = nil
            }
        }
    }
}

// MARK: - About

private struct AboutSection: View {
    @State private var isOpen = false

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Button {
                withAnimation(.easeOut(duration: 0.15)) { isOpen.toggle() }
            } label: {
                HStack(alignment: .center, spacing: 12) {
                    VStack(alignment: .leading, spacing: 3) {
                        Text(String(localized: "quant.about.title",
                                    defaultValue: "About oQ Quantization",
                                    comment: "Title of the collapsible About oQ Quantization card"))
                            .font(.omlxText(DesignTokens.FontSize.body, weight: .semibold))
                            .foregroundStyle(theme.text)
                        Text(String(localized: "quant.about.subtitle",
                                    defaultValue: "oQ, oQe and oQh compared.",
                                    comment: "Subtitle of the collapsible About oQ Quantization card"))
                            .font(.omlxText(11.5))
                            .foregroundStyle(theme.textSecondary)
                    }
                    Spacer(minLength: 12)
                    Image(systemName: isOpen ? "chevron.up" : "chevron.down")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(theme.textTertiary)
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 12)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)

            if isOpen {
                Rectangle().fill(theme.rowSep).frame(height: 0.5)
                aboutContent
                    .padding(14)
            }
        }
        .background(theme.groupBg)
        .overlay {
            RoundedRectangle(cornerRadius: theme.cornerRadius, style: .continuous)
                .stroke(theme.rowSep, lineWidth: 0.5)
        }
        .clipShape(RoundedRectangle(cornerRadius: theme.cornerRadius, style: .continuous))
        .padding(.horizontal, 14)
        .padding(.bottom, 18)
    }

    private static let guideURL = URL(string: "https://github.com/jundot/omlx/blob/main/docs/oQ_Quantization.md")!

    private var aboutContent: some View {
        VStack(alignment: .leading, spacing: 18) {
            VStack(alignment: .leading, spacing: 10) {
                paragraph(
                    String(localized: "quant.about.intro",
                        defaultValue: "oQ makes a full-precision model smaller. It comes in three grades.",
                        comment: "Opening line inside the expanded About oQ card")
                )
                comparisonTable
            }

            VStack(alignment: .leading, spacing: 6) {
                bullet(
                    String(localized: "quant.about.point.standard",
                        defaultValue: "oQ and oQe are standard MLX models. Any MLX app can load them.",
                        comment: "Key point under the grade table in the About oQ card")
                )
                bullet(
                    String(localized: "quant.about.point.accuracy",
                        defaultValue: "oQh is more accurate than oQe at the same size, most of all at 2 to 3.5 bits.",
                        comment: "Key point under the grade table in the About oQ card")
                )
                bullet(
                    String(localized: "quant.about.point.oqh_only",
                        defaultValue: "Only oMLX can run oQh.",
                        comment: "Key point under the grade table in the About oQ card")
                )
            }

            VStack(alignment: .leading, spacing: 10) {
                heading(
                    String(localized: "quant.about.how.heading",
                        defaultValue: "How it works",
                        comment: "Heading for the how-it-works list in the About oQ card")
                )
                feature(
                    icon: "waveform.path.ecg",
                    text: String(localized: "quant.about.how.oq",
                        defaultValue: "oQ measures each layer and gives more bits to the layers that need them.",
                        comment: "How oQ works, one line in the About oQ card")
                )
                feature(
                    icon: "slider.horizontal.3",
                    text: String(localized: "quant.about.how.oqe",
                        defaultValue: "oQe rounds more carefully. An imatrix tells it which inputs matter most.",
                        comment: "How oQe works, one line in the About oQ card")
                )
                feature(
                    icon: "point.bottomleft.forward.to.point.topright.scurvepath",
                    text: String(localized: "quant.about.how.oqh",
                        defaultValue: "oQh stores weights as trellis codes. oMLX's own Metal engine encodes and decodes them.",
                        comment: "How oQh works, one line in the About oQ card")
                )
            }

            Link(destination: Self.guideURL) {
                Label(String(localized: "quant.about.guide_link",
                             defaultValue: "Read the full guide",
                             comment: "Link to the full oQ guide on GitHub"),
                      systemImage: "arrow.up.right.square")
                    .font(.omlxText(11.5, weight: .medium))
            }
            .foregroundStyle(theme.accent)
        }
    }

    private var comparisonTable: some View {
        let columns = Array(repeating: GridItem(.flexible(minimum: 72), alignment: .leading), count: 4)
        return LazyVGrid(columns: columns, alignment: .leading, spacing: 8) {
            tableCell(String(localized: "quant.about.table.header.grade", defaultValue: "Grade", comment: "Header cell in the oQ grade comparison table"), header: true)
            tableCell(String(localized: "quant.about.table.header.format", defaultValue: "Format", comment: "Header cell in the oQ grade comparison table"), header: true)
            tableCell(String(localized: "quant.about.table.header.runs_in", defaultValue: "Runs in", comment: "Header cell in the oQ grade comparison table"), header: true)
            tableCell(String(localized: "quant.about.table.header.use", defaultValue: "Choose it for", comment: "Header cell in the oQ grade comparison table"), header: true)
            tableCell("oQ", header: true)
            tableCell(String(localized: "quant.about.table.oq.format", defaultValue: "MLX affine", comment: "oQ row cell in the grade comparison table"))
            tableCell(String(localized: "quant.about.table.oq.runs_in", defaultValue: "oMLX, mlx-lm, mlx-vlm, other MLX apps", comment: "oQ row cell in the grade comparison table"))
            tableCell(String(localized: "quant.about.table.oq.use", defaultValue: "Quick builds, widest compatibility", comment: "oQ row cell in the grade comparison table"))
            tableCell(String(localized: "quant.about.table.oqe.grade", defaultValue: "oQe (enhanced)", comment: "oQe row label in the grade comparison table"), header: true)
            tableCell(String(localized: "quant.about.table.oqe.format", defaultValue: "MLX affine, better rounding", comment: "oQe row cell in the grade comparison table"))
            tableCell(String(localized: "quant.about.table.oqe.runs_in", defaultValue: "Same as oQ", comment: "oQe row cell in the grade comparison table"))
            tableCell(String(localized: "quant.about.table.oqe.use", defaultValue: "Better quality, still standard MLX", comment: "oQe row cell in the grade comparison table"))
            tableCell(String(localized: "quant.about.table.oqh.grade", defaultValue: "oQh (high precision)", comment: "oQh row label in the grade comparison table"), header: true)
            tableCell(String(localized: "quant.about.table.oqh.format", defaultValue: "oQh trellis codes", comment: "oQh row cell in the grade comparison table"))
            tableCell(String(localized: "quant.about.table.oqh.runs_in", defaultValue: "oMLX only", comment: "oQh row cell in the grade comparison table"))
            tableCell(String(localized: "quant.about.table.oqh.use", defaultValue: "Best quality per size at low bits", comment: "oQh row cell in the grade comparison table"))
        }
        .padding(.top, 2)
    }

    private func paragraph(_ value: String) -> some View {
        Text(value)
            .font(.omlxText(11.5))
            .foregroundStyle(theme.textSecondary)
            .fixedSize(horizontal: false, vertical: true)
    }

    private func heading(_ value: String) -> some View {
        Text(value)
            .font(.omlxText(DesignTokens.FontSize.body, weight: .semibold))
            .foregroundStyle(theme.text)
    }

    private func bullet(_ value: String) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Text(verbatim: "•")
                .font(.omlxText(11.5))
                .foregroundStyle(theme.textTertiary)
            paragraph(value)
        }
    }

    private func feature(icon: String, text: String) -> some View {
        HStack(alignment: .top, spacing: 10) {
            Image(systemName: icon)
                .font(.system(size: 13))
                .foregroundStyle(theme.textTertiary)
                .frame(width: 16)
            paragraph(text)
        }
    }

    private func tableCell(_ value: String, header: Bool = false) -> some View {
        Text(value)
            .font(.omlxText(10.5, weight: header ? .semibold : .regular))
            .foregroundStyle(header ? theme.text : theme.textSecondary)
            .fixedSize(horizontal: false, vertical: true)
    }
}

// MARK: - Keychain helper

enum Keychain {
    struct Item: Sendable {
        let service: String
        let account: String

        static let askAIRemoteKey = Item(service: "app.omlx.ask-ai-remote", account: "api-key")
    }

    /// Returns the stored token or `nil` if no item exists / the read fails.
    static func read(_ item: Item) -> String? {
        let service = item.service
        let account = item.account
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: account,
            kSecMatchLimit as String: kSecMatchLimitOne,
            kSecReturnData as String: true,
        ]
        var item: CFTypeRef?
        let status = SecItemCopyMatching(query as CFDictionary, &item)
        guard status == errSecSuccess,
              let data = item as? Data,
              let str = String(data: data, encoding: .utf8) else {
            return nil
        }
        return str
    }

    /// Writes (or updates) the stored token. No-op on empty input so we
    /// don't accidentally clobber an existing entry with an empty string.
    @discardableResult
    static func write(_ value: String, to item: Item) -> Bool {
        guard let data = value.data(using: .utf8), !value.isEmpty else { return false }
        let service = item.service
        let account = item.account
        let baseQuery: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: account,
        ]
        let updateStatus = SecItemUpdate(
            baseQuery as CFDictionary,
            [kSecValueData as String: data] as CFDictionary
        )
        if updateStatus == errSecSuccess { return true }
        if updateStatus == errSecItemNotFound {
            var addQuery = baseQuery
            addQuery[kSecValueData as String] = data
            return SecItemAdd(addQuery as CFDictionary, nil) == errSecSuccess
        }
        return false
    }

    @discardableResult
    static func delete(_ item: Item) -> Bool {
        let service = item.service
        let account = item.account
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: account,
        ]
        let status = SecItemDelete(query as CFDictionary)
        return status == errSecSuccess || status == errSecItemNotFound
    }
}
