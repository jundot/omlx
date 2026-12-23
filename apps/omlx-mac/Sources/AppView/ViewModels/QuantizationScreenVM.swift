import SwiftUI

enum OQPrecision: Hashable {
    case oq, oqe, oqh
}

@MainActor
@Observable
final class QuantizationScreenVM {
    // Form state
    var selectedModelPath: String = ""
    var sensitivityModelPath: String = ""
    var oqLevel: Double = 4
    var textOnly: Bool = false
    var preserveMtp: Bool = false
    var preserveNgram: Bool = false
    var dtype: String = "bfloat16"
    var precision: OQPrecision = .oqe
    var imatrixReuseCache: Bool = true
    var imatrixCachePath: String = ""
    var imatrixStrict: Bool = false
    var searchHelperIds: [String] = []
    var advancedOpen: Bool = false

    // Server state
    private(set) var models: [OQModelInfo] = []
    private(set) var allModels: [OQModelInfo] = []
    private(set) var modelsLoaded: Bool = false
    private(set) var tasks: [OQTaskDTO] = []
    private(set) var estimate: OQEstimateResponse?
    private(set) var searchHelpers: [OQSearchHelper] = []

    var uploadTasks: [HFUploadTaskDTO] = []
    var uploadTarget: OQTaskDTO?
    var uploadCandidateModels: [HFUploadModelInfo] = []
    var uploadValidatedUsername: String?
    var uploadOrgs: [HFOrgInfo] = []
    var uploadNamespace: String = ""
    var isValidatingToken: Bool = false
    var lastUploadError: String?

    // UI state
    private(set) var isStarting: Bool = false
    var lastError: String?
    var lastSuccess: String?

    @ObservationIgnored
    private weak var client: OMLXClient?
    @ObservationIgnored
    private var pollTask: Task<Void, Never>?
    @ObservationIgnored
    private var estimateDebounceTask: Task<Void, Never>?
    @ObservationIgnored
    private var successClearTask: Task<Void, Never>?
    @ObservationIgnored
    private var helperPollAt = Date.distantPast

    // Settings (no Codable persistence — form lives only while screen is open).
    private static let groupSize = 64

    // MARK: Derived

    /// True iff the source model offers sensible sensitivity candidates
    /// (same model family at lower precision, etc.). The HTML hides the
    /// dropdown entirely when this is empty.
    var sensitivityCandidates: [OQModelInfo] {
        guard let source = models.first(where: { $0.path == selectedModelPath })
        else { return [] }
        return allModels.filter { m in
            m.path != selectedModelPath
            && m.isQuantized
            && m.modelType == source.modelType
        }
    }

    var selectedIsVLM: Bool {
        models.first(where: { $0.path == selectedModelPath })?.isVlm ?? false
    }

    var selectedSupportsOqh: Bool {
        guard let model = models.first(where: { $0.path == selectedModelPath }),
              model.oqhSupported == true
        else { return false }
        return model.oqhMaxLevel.map { oqLevel < $0 } ?? true
    }

    func applyPrecisionSupport() {
        if precision == .oqh && !selectedSupportsOqh { precision = .oqe }
    }

    /// Output-name suffix of the selected variant, as `resolve_output_name` adds it.
    var variantSuffix: String {
        switch precision {
        case .oq: ""
        case .oqe: "e"
        case .oqh: "h"
        }
    }

    var selectedHasMTP: Bool {
        models.first(where: { $0.path == selectedModelPath })?.hasMtpHeads ?? false
    }

    var selectedHasBundledDspark: Bool {
        models.first(where: { $0.path == selectedModelPath })?.hasBundledDspark ?? false
    }

    var selectedHasEngram: Bool {
        Self.ngramTableModelTypes.contains(selectedModelTypeNormalized)
    }

    var selectedEngramIsV41: Bool {
        models.first(where: { $0.path == selectedModelPath })?.modelType == "deepseek_v41"
    }

    private var selectedModelTypeNormalized: String {
        let raw = models.first(where: { $0.path == selectedModelPath })?.modelType ?? ""
        let normalized = raw.lowercased().replacingOccurrences(of: "-", with: "_")
        return normalized.hasSuffix("_text")
            ? String(normalized.dropLast("_text".count))
            : normalized
    }

    private static let ngramTableModelTypes: Set<String> = [
        "deepseek_v41", "qwen4_exp", "qwen4_moe",
    ]

    /// Estimate strip — memory pill. Mirrors `oqEstimatedMemory` in JS:
    /// if a sensitivity model is picked memory ≈ sens.size × 1.5 + 5 GB,
    /// else the `memory_streaming_formatted` from the API, else the source
    /// model's static `memory_streaming.peak_formatted`.
    var memoryText: String {
        if let est = estimate {
            if !sensitivityModelPath.isEmpty,
               let sens = allModels.first(where: { $0.path == sensitivityModelPath }) {
                let bytes = Int64(Double(sens.size) * 1.5) + 5 * 1024 * 1024 * 1024
                return formatBytes(bytes)
            }
            if let m = est.memoryStreamingFormatted, !m.isEmpty { return m }
        }
        return models.first(where: { $0.path == selectedModelPath })?
            .memoryStreaming?.peakFormatted ?? ""
    }

    var bpwText: String {
        guard let est = estimate else { return "" }
        return String(format: "%.1f", est.effectiveBpw)
    }

    var outputSizeText: String {
        estimate?.outputSizeFormatted ?? ""
    }

    // MARK: Lifecycle

    func start(client: OMLXClient) async {
        self.client = client
        await loadModels()
        await loadUploadCandidates()
        await loadTasks()
        await loadUploadTasks()
        startPollingIfNeeded()
    }

    func stop() {
        pollTask?.cancel(); pollTask = nil
        estimateDebounceTask?.cancel(); estimateDebounceTask = nil
        successClearTask?.cancel(); successClearTask = nil
    }

    // MARK: Loaders

    private func loadModels() async {
        guard let client else { return }
        do {
            let resp = try await client.listOQModels()
            self.models = resp.models
            self.allModels = resp.allModels
            self.modelsLoaded = true
        } catch {
            self.modelsLoaded = true
            self.lastError = String(localized: "quant.error.load_models",
                                    defaultValue: "Failed to load models: \(error)",
                                    comment: "Banner error message when listing OQ models fails. Placeholder is the underlying error")
        }
    }

    func loadSearchHelpers(client: OMLXClient) async {
        guard let resp = try? await client.listOQSearchHelpers() else { return }
        searchHelpers = resp.helpers
        searchHelperIds.removeAll { id in
            !resp.helpers.contains { $0.nodeId == id && $0.available }
        }
    }

    private func loadTasks() async {
        guard let client else { return }
        do {
            let resp = try await client.listOQTasks()
            // If a task just transitioned from active → completed, refresh
            // the model list (so the new quantized model shows up as a
            // sensitivity candidate) and the upload candidate list (so the
            // README picker can copy from it). No manual reload required.
            let hadActive = self.tasks.contains(where: { $0.isActive })
            let hasActiveNow = resp.tasks.contains(where: { $0.isActive })
            self.tasks = resp.tasks
            if resp.tasks.contains(where: { $0.isActive && $0.hadamard == true }),
               Date().timeIntervalSince(helperPollAt) >= 10 {
                helperPollAt = Date()
                await loadSearchHelpers(client: client)
            }
            if hadActive && !hasActiveNow {
                await loadModels()
                await loadUploadCandidates()
            }
        } catch {
            // Polling failure is expected during server restarts — don't
            // clobber the user-facing banner with transient errors.
        }
    }

    /// Loads local oQ models that can serve as a README source when the user
    /// picks "Copy from <model>" in the upload sheet. Filtered to oQ output
    /// (matching the HTML panel's `oq_models` slot) so the dropdown stays
    /// short.
    func loadUploadCandidates() async {
        guard let client else { return }
        do {
            let resp = try await client.listHFUploadModels()
            self.uploadCandidateModels = resp.oqModels
        } catch {
            // Soft-fail — the auto-generate path still works without
            // candidates, so we don't block the sheet on this.
        }
    }

    private func loadUploadTasks() async {
        guard let client else { return }
        do {
            let resp = try await client.listHFUploadTasks()
            self.uploadTasks = resp.tasks
        } catch {
            // Polling failure: stay quiet (same rationale as loadTasks).
        }
    }

    // MARK: Polling

    private func startPollingIfNeeded() {
        pollTask?.cancel()
        pollTask = Task { [weak self] in
            while !Task.isCancelled {
                guard let self else { return }
                let hasActive = await MainActor.run {
                    self.tasks.contains(where: { $0.isActive })
                    || self.uploadTasks.contains(where: { $0.isActive })
                }
                if hasActive {
                    try? await Task.sleep(for: .seconds(2))
                    if Task.isCancelled { return }
                    await self.loadTasks()
                    await self.loadUploadTasks()
                } else {
                    // Idle poll cadence — 6 s while no work is queued.
                    try? await Task.sleep(for: .seconds(6))
                    if Task.isCancelled { return }
                    await self.loadTasks()
                    await self.loadUploadTasks()
                }
            }
        }
    }

    // MARK: Estimate (debounced)

    /// Schedules a 300 ms debounced fetch — matches the JS dashboard. Each
    /// call cancels the previous timer so rapid changes (typing in a select,
    /// keyboard arrows) collapse to a single network round-trip.
    func scheduleEstimateRefresh(client: OMLXClient) {
        estimateDebounceTask?.cancel()
        estimate = nil
        guard !selectedModelPath.isEmpty else { return }
        let path = selectedModelPath
        let level = oqLevel
        let preserve = selectedHasMTP && preserveMtp
        let preserveTables = selectedHasEngram && preserveNgram
        let onlyText = textOnly
        let outputDtype = dtype
        estimateDebounceTask = Task { [weak self] in
            try? await Task.sleep(for: .milliseconds(300))
            if Task.isCancelled { return }
            do {
                let est = try await client.estimateOQ(
                    modelPath: path,
                    oqLevel: level,
                    preserveMtp: preserve,
                    preserveNgramTable: preserveTables,
                    textOnly: onlyText,
                    dtype: outputDtype
                )
                guard let self, !Task.isCancelled, self.selectedModelPath == path else {
                    return
                }
                self.estimate = est
            } catch {
                // Silent — the strip will read "Calculating…" which is fine
                // for a transient estimate failure.
            }
        }
    }

    // MARK: Actions

    func startQuantization(client: OMLXClient) {
        guard !selectedModelPath.isEmpty, !isStarting else { return }
        isStarting = true
        lastError = nil
        lastSuccess = nil
        let body = OQStartRequest(
            modelPath: selectedModelPath,
            oqLevel: oqLevel,
            groupSize: Self.groupSize,
            sensitivityModelPath: sensitivityModelPath,
            textOnly: textOnly,
            dtype: dtype,
            preserveMtp: selectedHasMTP && preserveMtp,
            preserveNgramTable: selectedHasEngram && preserveNgram,
            enhanced: precision != .oq,
            hadamard: precision == .oqh,
            imatrixCachePath: imatrixCachePath.trimmingCharacters(in: .whitespacesAndNewlines),
            imatrixReuseCache: imatrixReuseCache,
            imatrixStrict: imatrixStrict,
            searchHelpers: precision == .oqh ? searchHelperIds : nil
        )
        let displayName = models.first(where: { $0.path == selectedModelPath })?.name
            ?? selectedModelPath
        let levelLabel = ((oqLevel.rounded() == oqLevel)
            ? "oQ\(Int(oqLevel))" : "oQ\(oqLevel)")
            + variantSuffix
        Task { [weak self] in
            defer { Task { @MainActor [weak self] in self?.isStarting = false } }
            do {
                let resp = try await client.startOQQuantization(body)
                await MainActor.run {
                    guard let self else { return }
                    if resp.success {
                        self.lastSuccess = String(localized: "quant.success.started",
                                                  defaultValue: "Quantization started: \(displayName) → \(levelLabel)",
                                                  comment: "Success banner after a quant job starts. Placeholders: source model name, target oQ level")
                        self.scheduleSuccessClear()
                    } else {
                        self.lastError = String(localized: "quant.error.server_refused",
                                                defaultValue: "Server refused the request",
                                                comment: "Banner error when the server returned success=false for a quant start")
                    }
                }
                await self?.loadTasks()
            } catch {
                await MainActor.run {
                    self?.lastError = String(localized: "quant.error.start_failed",
                                             defaultValue: "Failed to start: \(error)",
                                             comment: "Banner error when starting a quant job throws. Placeholder is the underlying error")
                }
            }
        }
    }

    func cancelTask(taskId: String, client: OMLXClient) {
        Task { [weak self] in
            do {
                _ = try await client.cancelOQTask(taskId: taskId)
                await self?.loadTasks()
            } catch {
                await MainActor.run {
                    self?.lastError = String(localized: "quant.error.cancel_failed",
                                             defaultValue: "Cancel failed: \(error)",
                                             comment: "Banner error when cancelling a quant task throws. Placeholder is the underlying error")
                }
            }
        }
    }

    func removeTask(taskId: String, client: OMLXClient) {
        Task { [weak self] in
            do {
                _ = try await client.removeOQTask(taskId: taskId)
                await self?.loadTasks()
            } catch {
                await MainActor.run {
                    self?.lastError = String(localized: "quant.error.remove_failed",
                                             defaultValue: "Remove failed: \(error)",
                                             comment: "Banner error when removing a quant task throws. Placeholder is the underlying error")
                }
            }
        }
    }

    func searchHelperAction(taskId: String, nodeId: String, action: String, client: OMLXClient) {
        Task { [weak self] in
            do {
                switch action {
                case "pause":
                    _ = try await client.pauseOQSearchHelper(taskId: taskId, nodeId: nodeId)
                case "resume":
                    _ = try await client.resumeOQSearchHelper(taskId: taskId, nodeId: nodeId)
                case "reconnect":
                    _ = try await client.reconnectOQSearchHelper(taskId: taskId, nodeId: nodeId)
                case "remove":
                    _ = try await client.removeOQSearchHelper(taskId: taskId, nodeId: nodeId)
                default:
                    return
                }
                await self?.loadTasks()
                if action == "remove" {
                    await self?.loadSearchHelpers(client: client)
                }
            } catch {
                await MainActor.run {
                    self?.lastError = String(localized: "quant.error.helper_action",
                                             defaultValue: "Helper update failed: \(error)",
                                             comment: "Banner error when adding, pausing, resuming, reconnecting or removing a CUDA search helper fails. Placeholder is the underlying error")
                }
            }
        }
    }

    func addSearchHelper(taskId: String, nodeId: String, client: OMLXClient) {
        Task { [weak self] in
            do {
                _ = try await client.addOQSearchHelper(taskId: taskId, nodeId: nodeId)
                await self?.loadTasks()
                await self?.loadSearchHelpers(client: client)
            } catch {
                await MainActor.run {
                    self?.lastError = String(localized: "quant.error.helper_action",
                                             defaultValue: "Helper update failed: \(error)",
                                             comment: "Banner error when adding, pausing, resuming, reconnecting or removing a CUDA search helper fails. Placeholder is the underlying error")
                }
            }
        }
    }

    private func scheduleSuccessClear() {
        successClearTask?.cancel()
        successClearTask = Task { [weak self] in
            try? await Task.sleep(for: .seconds(5))
            if Task.isCancelled { return }
            await MainActor.run { self?.lastSuccess = nil }
        }
    }

    // MARK: Upload actions

    /// Validates the server's stored HF token against `/api/upload/validate-token`.
    /// On success the namespace defaults to the returned username (with orgs
    /// available via the Popup in the sheet).
    func validateUploadToken(client: OMLXClient) async {
        isValidatingToken = true
        lastUploadError = nil
        defer { isValidatingToken = false }
        do {
            let resp = try await client.validateHFUploadToken()
            self.uploadValidatedUsername = resp.username
            self.uploadOrgs = resp.orgs
            self.uploadNamespace = resp.username
        } catch {
            self.uploadValidatedUsername = nil
            self.uploadOrgs = []
            self.uploadNamespace = ""
            let failed = String(localized: "quant.upload.error.validate_failed",
                                defaultValue: "Validate failed: \(error.omlxDescription)",
                                comment: "Error message when HF token validation throws. Placeholder is the underlying error description")
            let hint = String(localized: "quant.upload.error.validate_hint",
                              defaultValue: "Set the Hugging Face token in Settings > Server.",
                              comment: "Appended to the validation error to point at the screen where the HF token is set")
            self.lastUploadError = "\(failed) \(hint)"
        }
    }

    /// Submits a configured upload job. The caller (the sheet) clears
    /// `uploadTarget` on success; on failure we surface the message via
    /// `lastUploadError` and leave the sheet open so the user can correct
    /// the body and retry without losing their inputs.
    func startUpload(body: HFUploadStartRequest, client: OMLXClient) async {
        lastUploadError = nil
        do {
            let resp = try await client.startHFUpload(body)
            if resp.success == false {
                lastUploadError = String(localized: "quant.upload.error.server_refused",
                                         defaultValue: "Server refused the request",
                                         comment: "Error when the server returned success=false for an upload start")
            }
            await loadUploadTasks()
            // Make sure the polling loop picks up the new active task even
            // if nothing else was running before this submission.
            startPollingIfNeeded()
        } catch {
            lastUploadError = String(localized: "quant.upload.error.start_failed",
                                     defaultValue: "Upload failed: \(error.omlxDescription)",
                                     comment: "Error when an upload start request throws. Placeholder is the underlying error description")
        }
    }

    func cancelUpload(taskId: String, client: OMLXClient) {
        Task { [weak self] in
            do {
                _ = try await client.cancelHFUploadTask(taskId: taskId)
                await self?.loadUploadTasks()
            } catch {
                await MainActor.run {
                    self?.lastUploadError = String(localized: "quant.upload.error.cancel_failed",
                                                   defaultValue: "Cancel failed: \(error)",
                                                   comment: "Error when cancelling an upload task throws. Placeholder is the underlying error")
                }
            }
        }
    }

    func removeUpload(taskId: String, client: OMLXClient) {
        Task { [weak self] in
            do {
                _ = try await client.removeHFUploadTask(taskId: taskId)
                await self?.loadUploadTasks()
            } catch {
                await MainActor.run {
                    self?.lastUploadError = String(localized: "quant.upload.error.remove_failed",
                                                   defaultValue: "Remove failed: \(error)",
                                                   comment: "Error when removing an upload task throws. Placeholder is the underlying error")
                }
            }
        }
    }

}
