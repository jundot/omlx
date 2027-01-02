// PR 8 (+ PR 14 advanced/experimental expansion) — GET /admin/api/models
// response + per-model settings shape, plus the patch body for
// PUT /admin/api/models/{id}/settings.
//
// All fields the HTML admin modal renders are now exposed here so the
// Swift Advanced tab can reach feature parity. Experimental flags
// (TurboQuant KV, IndexCache, SpecPrefill, DFlash, native MTP) decode
// alongside compatibility readouts (`dflash_compatible`,
// `mtp_compatible`, etc.) sourced from the server so the UI can disable
// switches the runtime won't accept.

import Foundation

struct ListModelsResponse: Codable, Sendable {
    let models: [ModelDTO]
}

struct ModelDTO: Codable, Equatable, Sendable, Identifiable {
    let id: String
    let displayName: String?
    let modelPath: String?
    let loaded: Bool
    let isLoading: Bool
    let estimatedSize: Int64
    let estimatedSizeFormatted: String?
    let actualSize: Int64?
    let actualSizeFormatted: String?
    /// Hot cache an unloaded model still holds.
    var keptHotCacheBytes: Int64? = nil
    let pinned: Bool?
    let isDefault: Bool?
    let isFavorite: Bool?
    let engineType: String?
    let modelType: String?
    /// Lower-level config-derived model class (e.g. `deepseek_v32`,
    /// `glm_moe_dsa`). Used to gate the IndexCache row to DSA models.
    let configModelType: String?
    /// Native context window from the model's config.json. The Context
    /// Bench target selector hides presets beyond it.
    let modelContextLength: Int?
    /// Server-side default for `enable_thinking` derived from the model
    /// (chat template, config). UI shows it as the inherited value when
    /// `enable_thinking` is unset and offers a one-click reset to it.
    let thinkingDefault: Bool?
    var thinkingForced: Bool? = nil
    var reasoningEffortOptions: [String]? = nil
    var reasoningEffortDefault: String? = nil
    var reasoningEffortCustom: Bool? = nil
    var anePrefillBackend: String? = nil
    var anePrefillDefaultFraction: Double? = nil
    var anePrefillMlpFractions: [Double]? = nil
    var anePrefillSharedFractions: [Double]? = nil
    var embeddingAudioSupported: Bool? = nil
    /// True when the model can hold a spoken conversation on /v1/realtime.
    var realtimeVoice: Bool? = nil
    /// External engines that could serve this model, with why not when they
    /// cannot. Empty for models only oMLX's own engines run.
    var externalEngines: [ExternalEngineOption]? = nil
    /// True when the model is structurally compatible with DFlash (block
    /// diffusion speculative decoding). The toggle stays disabled when false.
    let dflashCompatible: Bool?
    /// Human-readable explanation when `dflashCompatible` is false. Surfaced
    /// as a tooltip on the disabled DFlash toggle.
    let dflashCompatibilityReason: String?
    /// True when the model is structurally compatible with native MTP.
    let mtpCompatible: Bool?
    let mtpCompatibilityReason: String?
    var drafterError: String? = nil
    /// Qwen4-Exp PLE mmap capability and server-side forced residency decision.
    let qwen4PleSsdOffloadSupported: Bool?
    let qwen4PleSsdOffloadForced: Bool?
    let qwen4PleResidentBytes: Int64?
    let qwen4PleMmapBytes: Int64?
    /// DeepSeek V4.1 Engram counterpart of the Qwen4 PLE fields above.
    var deepseekV41EngramSsdOffloadSupported: Bool? = nil
    var deepseekV41EngramSsdOffloadForced: Bool? = nil
    var deepseekV41EngramResidentBytes: Int64? = nil
    var deepseekV41EngramMmapBytes: Int64? = nil
    var hy4EngramSsdOffloadSupported: Bool? = nil
    var visionEncoderBytes: Int64? = nil
    var moeExpertOffloadSupported: Bool? = nil
    /// True on M1/M2 for checkpoints that still carry bfloat16 leaves.
    var activationFp16Supported: Bool? = nil
    /// True for families whose MTP draft head stays resident while experts stream.
    var moeOffloadAllowsMtp: Bool? = nil
    /// True when this Mac can run the Qwen INT8 activation prefill kernels.
    var a8PrefillSupported: Bool? = nil
    /// True when this Mac's GPU accepts a power cap.
    var gpuPowerLimitSupported: Bool? = nil
    /// True for families another Mac can help prefill (Prefill Accelerator).
    var prefillHelperSupported: Bool? = nil
    /// The helper's state while the model is loaded; nil otherwise.
    var prefillHelper: PrefillHelperStatusDTO? = nil
    /// "hf_cache" for models found in the shared Hugging Face Hub cache.
    var sourceType: String? = nil
    var sourceRepoId: String? = nil
    /// "gguf" for a GGUF file, which only an external engine serves.
    var modelFormat: String? = nil
    var modelAlias: String? = nil
    /// True for builtin virtual entries (e.g. the MarkItDown document
    /// converter) that have no real load/unload lifecycle.
    let virtual: Bool?
    let settings: ModelSettingsDTO?
}

extension ModelDTO {
    /// Single size figure for compact UI: the observed footprint once the
    /// model has settled, the estimate while loading or before one exists.
    var sizeLabel: String {
        if isLoading {
            return estimatedSizeFormatted ?? ""
        }
        return actualSizeFormatted ?? estimatedSizeFormatted ?? ""
    }

    var isInHFCache: Bool { sourceType == "hf_cache" }
    var localRepoID: String? { sourceType == "local" ? sourceRepoId : nil }
    var isGGUF: Bool { modelFormat == "gguf" }
}

/// One entry of `external_engines` in GET /admin/api/models.
struct ExternalEngineOption: Codable, Equatable, Sendable, Identifiable {
    let id: String
    let label: String
    let compatible: Bool
    let reason: String?
    var note: String? = nil
    /// Hugging Face repo of the draft the engine lacks, when one provides it.
    var draftRepo: String? = nil
    var visionEncoderBytes: Int64? = nil
}

struct ModelSettingsDTO: Codable, Equatable, Sendable {
    let modelAlias: String?
    let modelTypeOverride: String?
    let maxContextWindow: Int?
    let maxTokens: Int?
    let temperature: Double?
    let topP: Double?
    let topK: Int?
    let minP: Double?
    let presencePenalty: Double?
    let repetitionPenalty: Double?
    let forceSampling: Bool?
    let maxToolResultTokens: Int?
    let enableThinking: Bool?
    let qwen4PleSsdOffload: Bool?
    var activationFp16Enabled: Bool? = nil
    var deepseekV41EngramSsdOffload: Bool? = nil
    var hy4EngramSsdOffload: Bool? = nil
    var deepseekV41CedPrefillEnabled: Bool? = nil
    var skipVisionEncoder: Bool? = nil
    var prefillHelperNodeId: String? = nil
    var prefillHelperLayers: Int? = nil
    let thinkingBudgetEnabled: Bool?
    let thinkingBudgetTokens: Int?
    var gpuPowerLimitW: Int? = nil
    let reasoningParser: String?
    let ttlSeconds: Int?
    var hotCacheMaxSize: String? = nil
    var keepHotCacheOnUnload: Bool? = nil
    var maxConcurrentRequests: Int? = nil
    let isPinned: Bool?
    let isDefault: Bool?
    let isFavorite: Bool?
    let displayName: String?
    let activeProfileName: String?
    // Security
    let trustRemoteCode: Bool?
    /// External engine serving the model ("splash"); nil runs it in-process.
    var externalEngine: String? = nil
    var embeddingAudioEnabled: Bool? = nil
    var embeddingAudioMaxSeconds: Double? = nil
    // Chat-template kwargs (free-form dict + a sibling list of keys the
    // user wants to *force* — those go to `forced_ct_kwargs` server-side
    // and override the request's `chat_template_kwargs`).
    let chatTemplateKwargs: [String: AnyCodable]?
    let forcedCtKwargs: [String]?
    var guidedGrammarEnabled: Bool? = nil
    var guidedGrammar: String? = nil
    var moeExpertOffloadEnabled: Bool? = nil
    var moeExpertOffloadResidentFraction: Double? = nil
    var loopcdEnabled: Bool? = nil
    var loopcdSkipThinking: Bool? = nil
    // Experimental: TurboQuant KV cache
    let turboquantKvEnabled: Bool?
    let turboquantKvScheme: String?
    let turboquantKvBits: Double?
    // Experimental: private Qwen3.5/3.6/3.8 ANE/GPU prefill
    var qwen35AnePrefillSharedFraction: Double? = nil
    let qwen35AnePrefillEnabled: Bool?
    let qwen35AnePrefillSequenceLength: Int?
    let qwen35AnePrefillTailPaddingMinTokens: Int?
    let qwen35AnePrefillFraction: Double?
    let qwen35AnePrefillFusedDown: Bool?
    var qwen35AnePrefillCausalPipeline: Bool? = nil
    var qwen35AnePrefillAttnMlpFraction: Double? = nil
    var qwen35AnePrefillAttnQGate: Bool? = nil
    let qwen35AnePrefillMaxLayers: Int?
    let qwen35AnePrefillDualAne: Bool?
    let qwen35AnePrefillGdn: Bool?
    let qwen35AnePrefillGdnFraction: Double?
    let qwen35AnePrefillGdnMaxLayers: Int?
    let qwen35AnePrefillCpuEnabled: Bool?
    let qwen35AnePrefillCpuFraction: Double?
    let qwen35AnePrefillCpuDownFraction: Double?
    let qwen35AnePrefillCpuGdnFraction: Double?
    let qwen35AnePrefillCpuThreads: Int?
    let qwen35AnePrefillCpuSharedResource: Bool?
    // Experimental: oQ mixed-bit INT8-activation prefill kernels
    let a8PrefillEnabled: Bool?
    let a8PrefillMinTokens: Int?
    // Experimental: IndexCache (DSA models only)
    let indexCacheFreq: Int?
    // Experimental: SpecPrefill
    let specprefillEnabled: Bool?
    let specprefillDraftModel: String?
    let specprefillKeepPct: Double?
    let specprefillThreshold: Int?
    // Experimental: DFlash (block diffusion speculative decoding)
    let dflashEnabled: Bool?
    let dflashDraftModel: String?
    let dflashDraftQuantEnabled: Bool?
    let dflashDraftQuantWeightBits: Int?
    let dflashDraftQuantGroupSize: Int?
    let dflashDraftWindowSize: Int?
    let dflashBlockSize: Int?
    let dflashVerifyMode: String?
    // Experimental: native MTP (mlx-lm PR 990 / PR 15 monkey-patch)
    let mtpEnabled: Bool?
    let mtpAdaptiveMaxDepth: Int?
    // Experimental: VLM MTP (mlx-vlm assistant-drafter speculative decoding)
    let vlmMtpEnabled: Bool?
    let vlmMtpDraftModel: String?
    let vlmMtpDraftBlockSize: Int?
    // LoRA adapter folder applied on top of the weights at load.
    let loraAdapter: String?
}

/// Patch body for PUT /admin/api/models/{id}/settings. Flat snake-cased
/// keys (Encoder converts via `.convertToSnakeCase`). `nil` fields are
/// omitted by `encodeIfPresent` so the server merges instead of resetting.
struct ModelSettingsPatch: Encodable, Equatable, Sendable {
    var modelAlias: String?? = nil
    var modelTypeOverride: String?? = nil
    var maxContextWindow: Int? = nil
    var maxTokens: Int? = nil
    var temperature: Double? = nil
    var topP: Double? = nil
    var topK: Int? = nil
    var minP: Double? = nil
    var presencePenalty: Double? = nil
    var repetitionPenalty: Double? = nil
    var ttlSeconds: Int? = nil
    var hotCacheMaxSize: String?? = nil // .some(nil) sends JSON null (global limit).
    var keepHotCacheOnUnload: Bool? = nil
    var maxConcurrentRequests: Int?? = nil
    var enableThinking: Bool?? = nil // nil omits the key. .some(nil) sends JSON null.
    var qwen4PleSsdOffload: Bool? = nil
    var activationFp16Enabled: Bool? = nil
    var deepseekV41EngramSsdOffload: Bool? = nil
    var hy4EngramSsdOffload: Bool? = nil
    var deepseekV41CedPrefillEnabled: Bool? = nil
    var skipVisionEncoder: Bool? = nil
    var prefillHelperNodeId: String?? = nil // .some(nil) sends JSON null (off).
    var prefillHelperLayers: Int?? = nil // .some(nil) sends JSON null (auto).
    var thinkingBudgetEnabled: Bool? = nil
    var thinkingBudgetTokens: Int? = nil
    var maxToolResultTokens: Int? = nil
    var gpuPowerLimitW: Int? = nil // 0 turns the limit off.
    var forceSampling: Bool? = nil
    var isPinned: Bool? = nil
    var isFavorite: Bool? = nil
    // Security
    var trustRemoteCode: Bool? = nil
    var externalEngine: String?? = nil // .some(nil) sends JSON null (in-process).
    var embeddingAudioEnabled: Bool? = nil
    var embeddingAudioMaxSeconds: Double?? = nil // .some(nil) sends JSON null (30 s default).
    var reasoningParser: String? = nil
    // Chat-template kwargs
    var chatTemplateKwargs: [String: AnyCodable]? = nil
    var forcedCtKwargs: [String]? = nil
    // Experimental: TurboQuant KV
    var turboquantKvEnabled: Bool? = nil
    var turboquantKvScheme: String? = nil
    var turboquantKvBits: Double? = nil
    // Experimental: private Qwen3.5/3.6/3.8 ANE/GPU prefill
    var qwen35AnePrefillSharedFraction: Double? = nil
    var qwen35AnePrefillEnabled: Bool? = nil
    var qwen35AnePrefillSequenceLength: Int? = nil
    var qwen35AnePrefillTailPaddingMinTokens: Int? = nil
    var qwen35AnePrefillFraction: Double? = nil
    var qwen35AnePrefillFusedDown: Bool? = nil
    var qwen35AnePrefillCausalPipeline: Bool? = nil
    var qwen35AnePrefillAttnMlpFraction: Double? = nil
    var qwen35AnePrefillAttnQGate: Bool? = nil
    var qwen35AnePrefillMaxLayers: Int? = nil
    var qwen35AnePrefillDualAne: Bool? = nil
    var qwen35AnePrefillGdn: Bool? = nil
    var qwen35AnePrefillGdnFraction: Double? = nil
    var qwen35AnePrefillGdnMaxLayers: Int? = nil
    var qwen35AnePrefillCpuEnabled: Bool? = nil
    var qwen35AnePrefillCpuFraction: Double? = nil
    var qwen35AnePrefillCpuDownFraction: Double? = nil
    var qwen35AnePrefillCpuGdnFraction: Double? = nil
    var qwen35AnePrefillCpuThreads: Int? = nil
    var qwen35AnePrefillCpuSharedResource: Bool? = nil
    // Experimental: oQ mixed-bit INT8-activation prefill kernels
    var a8PrefillEnabled: Bool? = nil
    var a8PrefillMinTokens: Int? = nil
    // Experimental: IndexCache
    var indexCacheFreq: Int? = nil
    // Experimental: SpecPrefill
    var specprefillEnabled: Bool? = nil
    var specprefillDraftModel: String? = nil
    var specprefillKeepPct: Double? = nil
    var specprefillThreshold: Int? = nil
    // Experimental: DFlash
    var dflashEnabled: Bool? = nil
    var dflashDraftModel: String? = nil
    var dflashDraftQuantEnabled: Bool? = nil
    var dflashDraftQuantWeightBits: Int? = nil
    var dflashDraftQuantGroupSize: Int? = nil
    var dflashDraftWindowSize: Int? = nil
    var dflashBlockSize: Int? = nil
    var dflashVerifyMode: String? = nil
    // Experimental: native MTP
    var mtpEnabled: Bool? = nil
    var mtpAdaptiveMaxDepth: Int?? = nil // .some(nil) sends JSON null (model default).
    var mtpFixedDepth: Int?? = nil // .some(nil) sends JSON null (adaptive).
    // Experimental: VLM MTP
    var vlmMtpEnabled: Bool? = nil
    var vlmMtpDraftModel: String? = nil
    var vlmMtpDraftBlockSize: Int? = nil
    var loraAdapter: String? = nil // "" clears the adapter.
}

/// GET /admin/api/models/{id}/generation_config: the sampling values a new
/// model starts with plus the native context window. Absent keys have no
/// recommendation.
struct GenerationConfigDTO: Decodable, Equatable, Sendable {
    var maxContextWindow: Int? = nil
    var temperature: Double? = nil
    var topP: Double? = nil
    var topK: Int? = nil
    var repetitionPenalty: Double? = nil
}

/// GET /admin/api/models/{id}/lora-adapters: adapters in the model folders.
/// `problem` says why one does not fit this model; nil when it does.
struct LoRAAdapterDTO: Decodable, Equatable, Sendable, Identifiable {
    let id: String
    let path: String
    let baseModel: String?
    let rank: Int
    let targets: [String]
    let sizeFormatted: String?
    let problem: String?
}

struct LoRAAdapterListResponse: Decodable, Sendable {
    let adapters: [LoRAAdapterDTO]
}

/// Body for POST /admin/api/models/{id}/settings/recipe.
struct ApplyRecipeRequest: Encodable, Sendable {
    let recipe: String
}

/// Body for POST /admin/api/models/{id}/settings/optimal.
struct ApplyOptimalRequest: Encodable, Sendable {
    let benchmarkId: String
}

struct SkippedFeatureDTO: Codable, Equatable, Sendable {
    let feature: String
    let reason: String
}

/// One omlx.ai benchmark row offered by GET /settings/optimal.
struct OptimalCandidateDTO: Decodable, Identifiable, Sendable {
    let benchmarkId: String
    let benchmarkUrl: String?
    let ppTps: Double?
    let tgTps: Double?
    let quantization: String?
    let omlxVersion: String?
    let createdAt: String?
    let contextProfile: String?
    let memoryGb: Int?

    var id: String { benchmarkId }
}

/// Response of GET /admin/api/models/{id}/settings/optimal: best rows by
/// prompt processing and by token generation for this device and model.
struct OptimalCandidatesDTO: Decodable, Sendable {
    let found: Bool
    let modelName: String?
    let contextLength: Int?
    let byPp: [OptimalCandidateDTO]
    let byTg: [OptimalCandidateDTO]
    let searchUrl: String?
}

/// Response of the settings snapshot endpoints (reset / recipe / optimal
/// apply). Carries the persisted `settings` plus the scoped `applied` values
/// and the features `skipped` on this machine; the optimal apply adds the
/// benchmark summary.
struct SettingsApplyResultDTO: Decodable, Sendable {
    let success: Bool?
    let benchmarkId: String?
    let benchmarkUrl: String?
    let ppTps: Double?
    let tgTps: Double?
    let quantization: String?
    let omlxVersion: String?
    let requiresReload: Bool?
    let autoUnloaded: Bool?
    let autoReloaded: Bool?
    let changed: Bool?
    let applied: [String: AnyCodable]?
    let skipped: [SkippedFeatureDTO]?
    let settings: ModelSettingsDTO?
}

/// Generic acknowledgment shape returned by non-streaming admin endpoints
/// that just need to signal completion (model load/unload, settings patch,
/// task cancel/remove, stats clear, sub-key CRUD, etc.). Server responses
/// vary in which subset of `status`/`message`/`success` they populate, so
/// all three are optional and callers typically only check that the call
/// did not throw.
struct SimpleStatusResponse: Codable, Sendable {
    let status: String?
    let message: String?
    let success: Bool?
}

// MARK: - Prefill Accelerator

/// GET /admin/api/prefill-helper/models/{id}, also `prefill_helper` in the
/// model list. `state` is off, connecting, needs_files, copying, starting,
/// ready, working, offline, stopped, error or unloaded.
struct PrefillHelperStatusDTO: Codable, Equatable, Sendable {
    struct LastPrompt: Codable, Equatable, Sendable {
        let tokens: Int
        let seconds: Double
    }

    let state: String
    var name: String? = nil
    var nodeId: String? = nil
    var link: String? = nil
    var held: Int? = nil
    var layers: Int? = nil
    var reason: String? = nil
    var path: String? = nil
    var bytes: Int64? = nil
    var free: Int64? = nil
    var done: Int64? = nil
    var secondsLeft: Int? = nil
    var onBattery: Bool? = nil
    var lastPrompt: LastPrompt? = nil
    /// ready/working: a prompt went past the helper's GPU memory and ran here.
    var outOfMemory: Bool? = nil
    /// needs_files only: make_room or low_space, the disk left after copying
    /// and the older copies make_room deletes first.
    var prompt: String? = nil
    var left: Int64? = nil
    var delete: [Copy]? = nil

    struct Copy: Codable, Equatable, Sendable {
        let name: String
        let bytes: Int64
    }
}

/// GET /admin/api/prefill-helper/candidates?model_id=: paired Macs and
/// whether each can help the model.
struct PrefillHelperCandidatesDTO: Codable, Equatable, Sendable {
    struct Device: Codable, Equatable, Sendable, Identifiable {
        let nodeId: String
        let name: String
        var chip: String? = nil
        var ramGb: Double? = nil
        let online: Bool
        var reason: String? = nil
        var link: String? = nil
        var version: String? = nil
        var versionOk: Bool? = nil
        var updateTo: String? = nil
        var layersFit: Int? = nil
        var onBattery: Bool? = nil
        /// What the Mac helps now, when it is another model.
        var lending: Lending? = nil
        var searching: Bool? = nil

        struct Lending: Codable, Equatable, Sendable {
            var host: String? = nil
            var model: String? = nil
        }

        var id: String { nodeId }
        var usable: Bool { online && versionOk == true && (layersFit ?? 0) > 0 }
    }

    let version: String
    let devices: [Device]
}

/// GET /admin/api/prefill-helper/lending: the helper this Mac runs for
/// another Mac, if any.
struct PrefillLendingDTO: Codable, Equatable, Sendable {
    let active: Bool
    var host: String? = nil
    var model: String? = nil
    var layers: Int? = nil
    var activeGib: Double? = nil
}
