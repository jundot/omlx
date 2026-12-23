// PR 7 — slice of GET /admin/api/global-settings used by ServerScreen.
// Fields the screens don't render are intentionally absent so adding new
// endpoints in PR 8/9 doesn't risk decoding regressions on changes to fields
// we don't care about.
//
// The patch shape is FLAT (the request body), not nested — that's how the
// server's `GlobalSettingsRequest` Pydantic model is defined (admin/routes.py).

import Foundation

/// Explicit-null wrapper for Int patch fields. The property stays
/// `PatchOptionalInt?`: `nil` = omit the key entirely, `.null` = send
/// JSON `null`, `.value(n)` = send the integer.
enum PatchOptionalInt: Equatable, Sendable {
    case null, value(Int)
}

extension PatchOptionalInt: Encodable {
    func encode(to encoder: any Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case .null:
            try container.encodeNil()
        case .value(let n):
            try container.encode(n)
        }
    }
}

struct GlobalSettingsDTO: Codable, Equatable, Sendable {
    let basePath: String?
    let server: ServerSettings
    let model: ModelSettings?
    let memory: MemorySettings?
    let scheduler: SchedulerSettings?
    let cache: CacheSettings?
    let idleTimeout: IdleTimeoutSettings?
    let auth: AuthSettings?
    let system: SystemInfo?
    /// Server-wide default sampling parameters. Patched through the flat
    /// `sampling_*` keys on `GlobalSettingsPatch` (the Python endpoint is
    /// non-nested for write but the read response is nested under
    /// `sampling`). Falls back per-model when a model profile leaves a
    /// field empty — this is the "server defaults" the design's profile
    /// fallback chain points to.
    let sampling: SamplingDTO?
    let huggingface: HuggingFaceDTO?
    let modelscope: ModelScopeDTO?
    let network: NetworkDTO?
    let claudeCode: ClaudeCodeSettings?
    let integrations: IntegrationsSettings?
    let externalEngines: ExternalEnginesStatus?
    let mcp: MCPSettings?
    let usage: UsageSettings?
    let otel: OtelSettings?
    let logging: LoggingSettings?

    struct ServerSettings: Codable, Equatable, Sendable {
        let host: String
        let port: Int
        let logLevel: String
        let serverAliases: [String]
        let sseKeepaliveMode: String?
        let autoStartOnLaunch: Bool?
        let maxAudioUploadSize: String?
    }

    struct ModelSettings: Codable, Equatable, Sendable {
        let modelDirs: [String]?
        let modelDir: String?
        let modelFallback: Bool?
        let singleModelMode: Bool?
    }

    struct SchedulerSettings: Codable, Equatable, Sendable {
        let maxConcurrentRequests: Int
        let embeddingBatchSize: Int?
        let chunkedPrefill: Bool?
        /// "context" (default) | "speed" — what the prefill memory guard
        /// optimizes under pressure.
        let prefillPriority: String?
        /// "prefill" | "balanced" (default) | "decode": how prefill shares the GPU.
        let concurrentPriority: String?
    }

    struct CacheSettings: Codable, Equatable, Sendable {
        let enabled: Bool
        let ssdCacheDir: String?
        let ssdCacheUnavailable: Bool?
        let ssdCacheMaxSize: String?
        let hotCacheOnly: Bool?
        let hotCacheMaxSize: String?
        let initialCacheBlocks: Int?
    }

    /// Mirrors the `memory.*` block of GET /admin/api/global-settings.
    /// The prefill guard and tier are runtime-applied. When enabled, the
    /// server preflights prefill memory before kicking the engine.
    struct MemorySettings: Codable, Equatable, Sendable {
        let prefillMemoryGuard: Bool?
        let memoryGuardTier: String?
        let memoryGuardCustomCeilingGb: Double?
    }

    /// Mirrors the `idle_timeout.*` block. `idle_timeout_seconds == nil`
    /// disables the global fallback; per-model overrides may still apply.
    /// Server enforces `>= 60` on patch.
    struct IdleTimeoutSettings: Codable, Equatable, Sendable {
        let idleTimeoutSeconds: Int?
    }

    struct AuthSettings: Codable, Equatable, Sendable {
        let apiKeySet: Bool
        let skipApiKeyVerification: Bool?
        let allowUnauthenticatedInference: Bool?
        let subKeys: [SubKeyDTO]?
    }

    /// Slice of the `system.*` block. The memory-layer fields feed the
    /// Performance screen's effective-ceiling preview (min(static, dynamic,
    /// metal cap)) so a clamped Custom ceiling is visible before the guard
    /// aborts anything — same data the web dashboard breakdown uses.
    struct SystemInfo: Codable, Equatable, Sendable {
        let totalMemoryBytes: Int64?
        let totalMemory: String?
        /// oMLX process phys_footprint at fetch time.
        let omlxPhysFootprintBytes: Int64?
        /// macOS vm_stat layers; zero on read failure.
        let freeMemoryBytes: Int64?
        let inactiveMemoryBytes: Int64?
        let activeMemoryBytes: Int64?
        /// Effective Metal cap: kernel iogpu.wired_limit_mb when set,
        /// else Apple's max_recommended_working_set_size.
        let iogpuWiredLimitBytes: Int64?
        /// What oMLX asked Metal to allow at start (static ceiling clamped
        /// below physical RAM). Kernel cap below this = red warning.
        let omlxWiredLimitRequestBytes: Int64?
        /// Ceiling each memory guard tier would set right now, keyed by tier.
        var memoryGuardPreview: [String: MemoryGuardTierPreview]? = nil
    }

    /// One tier of `system.memory_guard_preview` (server-side enforcer math).
    struct MemoryGuardTierPreview: Codable, Equatable, Sendable {
        let reserveBytes: Int64?
        let freeBytes: Int64?
        let inactiveBytes: Int64?
        let otherAppsBytes: Int64?
        let staticBytes: Int64?
        let dynamicBytes: Int64?
        let metalCapBytes: Int64?
        let ceilingBytes: Int64?
        let binding: String?
    }

    /// Mirrors `omlx.settings.HuggingFaceSettings`. Empty string means
    /// "use HF default" (huggingface.co). When set, the server applies
    /// the value via env var (HF_ENDPOINT) so the HF library picks it up.
    struct HuggingFaceDTO: Codable, Equatable, Sendable {
        let endpoint: String
        let hfCacheEnabled: Bool?
        let tokenSet: Bool?
    }

    /// Mirrors `omlx.settings.SamplingSettings`. The full server surface
    /// today is six fields; min_p / presence_penalty / TTL / behavior flags
    /// the design mocks at the server level don't exist server-side and
    /// stay per-model.
    struct SamplingDTO: Codable, Equatable, Sendable {
        let maxContextWindow: Int
        let maxTokens: Int
        let temperature: Double
        let topP: Double
        let topK: Int
        let repetitionPenalty: Double
    }

    struct ClaudeCodeSettings: Codable, Equatable, Sendable {
        let mode: String?
        let opusModel: String?
        let sonnetModel: String?
        let haikuModel: String?
        /// Annotates the configured tier models with Anthropic family
        /// metadata (anthropic_family_tier) for Claude Desktop. Optional so
        /// older servers that omit the key still decode (nil = disabled).
        let desktopEnabled: Bool?
    }

    struct IntegrationsSettings: Codable, Equatable, Sendable {
        let codexModel: String?
        let opencodeModel: String?
        let openclawModel: String?
        let piModel: String?
        let ompModel: String?
        let vibeModel: String?
        let openclawToolsProfile: String?
        let hermesModel: String?
        let copilotModel: String?
        let dshModel: String?
        let markitdownEnabled: Bool?
        let markitdownExposeModel: Bool?
        let markitdownMaxFileSizeMb: Int?
        let markitdownMaxFilesPerRequest: Int?
        let markitdownPdfProcessingEngine: String?
        let webSearchProvider: String?
        let webSearchBraveApiKey: String?
        let webSearchSearxngUrl: String?
        let webSearchDdgsBackends: String?
        let webSearchMaxResults: Int?
        let webSearchContentMode: String?
        let webSearchContentTruncate: Bool?
        let webSearchContentMaxChars: Int?
        /// Splash launcher path; nil means the server detects it.
        let splashPath: String?
        let splashKvFormat: String?
        let splashActivations: String?
        let splashMaxMemoryGb: Double?
        let splashSsdCacheGb: Double?
        let splashSparseKvMemoryGb: Double?
        let splashAnePrefill: Bool?
        let splashMaxConcurrentRequests: Int?
        let splashStrictThinking: Bool?
        let splashExactCachedStates: Bool?
        let transformersEngineEnabled: Bool?
        let latestTransformersEnabled: Bool?
    }

    /// Read-only `external_engines` block: the launcher each external engine
    /// would run on this Mac, and the models it serves now.
    struct ExternalEnginesStatus: Codable, Equatable, Sendable {
        let splash: SplashStatus?
        let transformers: TransformersStatus?
    }

    struct TransformersStatus: Codable, Equatable, Sendable {
        let torchVersion: String?
        let restartRequired: Bool
        let runtime: TorchRuntime
        let latest: LatestTransformers

        struct TorchRuntime: Codable, Equatable, Sendable {
            let state: String
            let version: String
            let downloadBytes: Int
            let downloadedBytes: Int
            let sizeBytes: Int?
            let error: String?
            let active: Bool
        }

        struct LatestTransformers: Codable, Equatable, Sendable {
            let state: String
            let version: String?
            let packages: [String]
            let downloadBytes: Int
            let downloadedBytes: Int
            let error: String
            let bundledVersion: String?
            let activeVersion: String?
            let failure: String
            let restartRequired: Bool
        }
    }

    struct LatestTransformersOnPyPI: Codable, Equatable, Sendable {
        let version: String
        let newer: Bool
    }

    struct SplashStatus: Codable, Equatable, Sendable {
        let available: Bool
        let path: String?
        let autoDetected: Bool?
        let version: String?
        let label: String?
        let reason: String?
        let models: [SplashModel]?

        struct SplashModel: Codable, Equatable, Sendable {
            let id: String
            let memoryBytes: Int?
            let memoryBudgetBytes: Int?
            let logPath: String?
        }
    }

    /// Mirrors `omlx.settings.MCPSettings`. The server stores a single path to
    /// an MCP config file consumed by every integration launcher (Claude
    /// Code, OpenClaw, Hermes, …). Empty / nil means no MCP server is wired.
    struct MCPSettings: Codable, Equatable, Sendable {
        let configPath: String?
    }

    /// Mirrors `omlx.settings.UsageSettings`. `usage_history` switches the
    /// local hourly serving history behind Status → Usage History. Patched
    /// via the flat `usage_history` key; the server applies it live and keeps
    /// the existing usage.sqlite3 when it is turned off.
    struct UsageSettings: Codable, Equatable, Sendable {
        let usageHistory: Bool?
    }

    /// Mirrors `omlx.settings.OtelSettings`, keyed after the OTEL_* exporter
    /// env vars. `exporterOtlpEndpoint` is the collector base URL; the exporter
    /// appends the traces signal path. Patched via the flat `otel_*` keys;
    /// toggling `enabled`, `exporterOtlpEndpoint`, `exporterOtlpProtocol`,
    /// `sampleRatio` or `endpointHeaders` re-initializes the provider live
    /// on save.
    struct OtelSettings: Codable, Equatable, Sendable {
        let enabled: Bool?
        let exporterOtlpEndpoint: String?
        let exporterOtlpProtocol: String?
        let sampleRatio: Double?
        let captureContent: Bool?
        let endpointHeaders: String?
    }

    /// Mirrors `omlx.settings.LoggingSettings`. Patched via the flat
    /// `save_logs_to_disk` key; the server reads it at start.
    struct LoggingSettings: Codable, Equatable, Sendable {
        let saveToDisk: Bool?
    }

    /// Mirrors `omlx.settings.ModelScopeSettings`. Empty string means
    /// "use the default" (modelscope.cn). Patched via `ms_endpoint`.
    struct ModelScopeDTO: Codable, Equatable, Sendable {
        let endpoint: String
    }

    /// Mirrors `omlx.settings.NetworkSettings`. All four fields are simple
    /// strings; empty string = unset. Patched via `network_*` flat keys.
    struct NetworkDTO: Codable, Equatable, Sendable {
        let httpProxy: String
        let httpsProxy: String
        let noProxy: String
        let caBundle: String
    }
}

/// Patch body for POST /admin/api/global-settings. Fields are flat (not
/// nested) — the server merges any non-nil field. PR 7 wires the server tab's
/// fields; PR 9 adds the Claude Code + integrations + auth fields needed by
/// IntegrationsScreen and SecurityScreen.
struct GlobalSettingsPatch: Encodable, Equatable, Sendable {
    // Server (PR 7)
    var host: String? = nil
    var port: Int? = nil
    var logLevel: String? = nil
    var maxConcurrentRequests: Int? = nil
    var embeddingBatchSize: Int? = nil

    // Server — Advanced (Phase 4).
    /// Extra host names the server identifies as for cookie/host-header
    /// purposes. Empty array clears. Encoded as a JSON array under
    /// `server_aliases`.
    var serverAliases: [String]? = nil
    /// SSE keep-alive line strategy: `"chunk"` (default), `"comment"`, or
    /// `"off"`. Server rejects anything else with a 400.
    var sseKeepaliveMode: String? = nil
    var autoStartOnLaunch: Bool? = nil
    /// Human-readable cap such as `100MB` or `1GB`. Applied immediately.
    var maxAudioUploadSize: String? = nil

    // Claude Code (PR 9)
    var claudeCodeMode: String? = nil
    var claudeCodeOpusModel: String? = nil
    var claudeCodeSonnetModel: String? = nil
    var claudeCodeHaikuModel: String? = nil
    /// This field (`claude_code_desktop_enabled` on the wire via
    /// `convertToSnakeCase`): Claude Desktop tier-alias toggle.
    var claudeCodeDesktopEnabled: Bool? = nil

    // Other integrations (PR 9)
    var integrationsCodexModel: String? = nil
    var integrationsOpencodeModel: String? = nil
    var integrationsOpenclawModel: String? = nil
    var integrationsPiModel: String? = nil
    var integrationsOmpModel: String? = nil
    var integrationsVibeModel: String? = nil
    var integrationsOpenclawToolsProfile: String? = nil
    var integrationsHermesModel: String? = nil
    var integrationsCopilotModel: String? = nil
    var integrationsDshModel: String? = nil

    // MarkItDown document conversion.
    var markitdownEnabled: Bool? = nil
    var markitdownExposeModel: Bool? = nil
    var markitdownMaxFileSizeMb: Int? = nil
    var markitdownMaxFilesPerRequest: Int? = nil
    var markitdownPdfProcessingEngine: String? = nil

    // Shared web search settings.
    var webSearchProvider: String? = nil
    var webSearchBraveApiKey: String? = nil
    var webSearchSearxngUrl: String? = nil
    var webSearchDdgsBackends: String? = nil
    var webSearchMaxResults: Int? = nil
    var webSearchContentMode: String? = nil
    var webSearchContentTruncate: Bool? = nil
    var webSearchContentMaxChars: Int? = nil

    // External engines: Splash. An empty path returns to automatic
    // detection; `.null` sizes return to automatic sizing.
    var splashPath: String? = nil
    var splashKvFormat: String? = nil
    var splashActivations: String? = nil
    var splashMaxMemoryGb: PatchOptionalInt? = nil
    var splashSsdCacheGb: PatchOptionalInt? = nil
    var splashSparseKvMemoryGb: PatchOptionalInt? = nil
    var splashAnePrefill: Bool? = nil
    var splashMaxConcurrentRequests: PatchOptionalInt? = nil
    var splashStrictThinking: Bool? = nil
    var splashExactCachedStates: Bool? = nil
    var transformersEngineEnabled: Bool? = nil
    var latestTransformersEnabled: Bool? = nil

    /// Path to an MCP server config file. Empty string clears the field on
    /// the server (`global_settings.mcp.config_path = None`). Shared across
    /// every integration launcher.
    var mcpConfig: String? = nil

    /// Record local usage history (Status → Usage History). Applied at
    /// runtime; turning it off keeps the existing usage.sqlite3 so turning
    /// it back on resumes the same history.
    var usageHistory: Bool? = nil

    /// OpenTelemetry, keyed after the OTEL_* exporter env vars. Flat `otel_*`
    /// keys. Changing enabled, endpoint, protocol, sampleRatio or headers
    /// re-initializes the provider live; captureContent toggles without a
    /// restart.
    var otelEnabled: Bool? = nil
    var otelExporterOtlpEndpoint: String? = nil
    var otelExporterOtlpProtocol: String? = nil
    var otelSampleRatio: Double? = nil
    var otelCaptureContent: Bool? = nil
    var otelEndpointHeaders: String? = nil

    /// Write server logs to disk. Takes effect after a server restart.
    var saveLogsToDisk: Bool? = nil

    // Auth (PR 9)
    var skipApiKeyVerification: Bool? = nil
    var allowUnauthenticatedInference: Bool? = nil
    /// Update the configured API key. Server applies and persists via
    /// /admin/api/global-settings (`api_key` field). Only valid when an
    /// admin session is already authenticated — first-time setup still
    /// goes through /admin/api/setup-api-key.
    var apiKey: String? = nil

    // Server-wide default sampling parameters. The Python `GlobalSettingsRequest`
    // accepts these as flat snake-cased fields (sampling_temperature, etc.) —
    // see `omlx/admin/routes.py:229-234`. They patch in-place; non-nil fields
    // overwrite the corresponding `GlobalSettings.sampling.*` value.
    var samplingMaxContextWindow: Int? = nil
    var samplingMaxTokens: Int? = nil
    var samplingTemperature: Double? = nil
    var samplingTopP: Double? = nil
    var samplingTopK: Int? = nil
    var samplingRepetitionPenalty: Double? = nil

    /// Hugging Face mirror endpoint. Empty string resets the server-side
    /// HF_ENDPOINT env var to the HF default (huggingface.co). Patches in-
    /// place via `omlx/admin/routes.py:2804`.
    var hfEndpoint: String? = nil
    /// Hugging Face access token. Empty string clears the stored token.
    /// The server never returns it; `huggingface.token_set` reports presence.
    var hfToken: String? = nil
    /// Discover MLX-compatible models from the standard Hugging Face Hub
    /// local cache. Server default is true.
    var hfCacheEnabled: Bool? = nil

    /// ModelScope mirror endpoint. Empty string = use modelscope.cn.
    /// Patched via `ms_endpoint` (encoder converts to snake_case).
    var msEndpoint: String? = nil

    /// Process-wide outbound HTTP proxy. Empty string = unset. The server
    /// applies via env vars (HTTP_PROXY / HTTPS_PROXY / NO_PROXY /
    /// SSL_CERT_FILE) so HF, MS, and Sparkle all pick them up.
    var networkHttpProxy: String? = nil
    var networkHttpsProxy: String? = nil
    var networkNoProxy: String? = nil
    var networkCaBundle: String? = nil

    // Phase 3 — Performance / Memory / Cache / Lifecycle.
    //
    // All flat (snake-cased on the wire by `convertToSnakeCase`). Server
    // applies live wherever possible — see `omlx/admin/routes.py` for the
    // per-field apply paths. `initial_cache_blocks` requires restart;
    // memory guard settings are hot-applied.

    var memoryPrefillMemoryGuard: Bool? = nil
    /// Memory guard tier: `"safe"`, `"balanced"`, `"aggressive"`, or
    /// `"custom"`. For custom, pair with `memoryGuardCustomCeilingGb`.
    var memoryGuardTier: String? = nil
    var memoryGuardCustomCeilingGb: Double? = nil

    /// When the requested model isn't loaded, fall back to any loaded
    /// model rather than 404.
    var modelFallback: Bool? = nil
    var singleModelMode: Bool? = nil
    /// Ordered model roots. The first directory is the primary download
    /// target; all entries are scanned for local models.
    var modelDirs: [String]? = nil

    /// Multi-block prefill — splits long prompts across scheduler ticks.
    var chunkedPrefill: Bool? = nil
    var prefillPriority: String? = nil
    var concurrentPriority: String? = nil

    var cacheEnabled: Bool? = nil
    var hotCacheOnly: Bool? = nil
    var hotCacheMaxSize: String? = nil
    var ssdCacheDir: String? = nil
    var ssdCacheMaxSize: String? = nil
    /// Starting cache block count. Requires server restart to take effect.
    var initialCacheBlocks: Int? = nil

    /// Server-wide model auto-unload after N seconds idle. Server enforces
    /// `>= 60`. `nil` (default) leaves it unchanged, `.null` disables
    /// auto-unload, `.value(n)` sets it.
    var idleTimeoutSeconds: PatchOptionalInt? = nil
}

struct UpdateGlobalSettingsResponse: Decodable, Sendable {
    let success: Bool
    let message: String?
    let runtimeApplied: [String]?
}

struct WebSearchTestRequest: Encodable, Equatable, Sendable {
    let provider: String
    let braveApiKey: String
    let searxngUrl: String
    let ddgsBackends: String
    let maxResults: Int
}

struct WebSearchTestResponse: Decodable, Sendable {
    struct Result: Decodable, Sendable {
        let title: String
        let url: String
        let snippet: String
    }

    struct Failure: Decodable, Sendable {
        let message: String
    }

    let ok: Bool
    let results: [Result]?
    let error: Failure?
}
