    // OCR model types that require temperature=0.0 (deterministic output)
    const OCR_CONFIG_MODEL_TYPES = new Set([
        'deepseekocr', 'deepseekocr_2', 'dots_ocr', 'glm_ocr',
    ]);
    const DSA_MODEL_TYPES = new Set([
        'deepseek_v32', 'glm_moe_dsa',
    ]);
    const DIFFUSION_CONFIG_MODEL_TYPES = new Set([
        'diffusion_gemma',
    ]);
    // The API accepts fractions outside the UI range.
    const MOE_EXPERT_OFFLOAD_MIN_PERCENT = 5;
    const MOE_EXPERT_OFFLOAD_MAX_PERCENT = 95;
    const DIFFUSION_UNSUPPORTED_PROFILE_FIELDS = new Set([
        'top_p',
        'top_k',
        'min_p',
        'repetition_penalty',
        'presence_penalty',
        'force_sampling',
        'enable_thinking',
        'preserve_thinking',
        'thinking_budget_enabled',
        'thinking_budget_tokens',
        'reasoning_parser',
        'guided_grammar_enabled',
        'guided_grammar',
        'max_tool_result_tokens',
        'index_cache_freq',
        'turboquant_kv_enabled',
        'turboquant_kv_scheme',
        'turboquant_kv_bits',
        'turboquant_skip_last',
        'qwen35_ane_prefill_enabled',
        'qwen35_ane_prefill_sequence_length',
        'qwen35_ane_prefill_tail_padding_min_tokens',
        'qwen35_ane_prefill_fraction',
        'qwen35_ane_prefill_fused_down',
        'qwen35_ane_prefill_causal_pipeline',
        'qwen35_ane_prefill_attn_mlp_fraction',
        'qwen35_ane_prefill_attn_q_gate',
        'qwen35_ane_prefill_max_layers',
        'qwen35_ane_prefill_dual_ane',
        'qwen35_ane_prefill_gdn',
        'qwen35_ane_prefill_gdn_fraction',
        'qwen35_ane_prefill_gdn_max_layers',
        'qwen35_ane_prefill_cpu_enabled',
        'qwen35_ane_prefill_cpu_fraction',
        'qwen35_ane_prefill_cpu_down_fraction',
        'qwen35_ane_prefill_cpu_gdn_fraction',
        'qwen35_ane_prefill_cpu_threads',
        'qwen35_ane_prefill_cpu_shared_resource',
        'moe_expert_offload_enabled',
        'moe_expert_offload_resident_fraction',
        'a8_prefill_enabled',
        'a8_prefill_min_tokens',
        'specprefill_enabled',
        'specprefill_draft_model',
        'specprefill_keep_pct',
        'specprefill_threshold',
        'dflash_enabled',
        'dflash_draft_model',
        'dflash_draft_quant_enabled',
        'dflash_draft_quant_weight_bits',
        'dflash_draft_quant_group_size',
        'dflash_draft_window_size',
        'dflash_block_size',
        'dflash_verify_mode',
        'mtp_enabled',
        'mtp_adaptive_max_depth',
        'mtp_fixed_depth',
        'qwen35_ane_prefill_shared_fraction',
        'vlm_mtp_enabled',
        'vlm_mtp_draft_model',
        'vlm_mtp_draft_block_size',
        'lora_adapter',
    ]);
    const DIFFUSION_UNSUPPORTED_CT_KWARGS = new Set([
        'enable_thinking',
        'reasoning_effort',
        'preserve_thinking',
    ]);
    const REASONING_EFFORT_PRESETS = new Set([
        'low', 'medium', 'high', 'xhigh', 'max',
    ]);
    const VLM_MTP_DRAFTER_CONFIG_MODEL_TYPES = new Set([
        'gemma4_assistant',
        'gemma4_unified_assistant',
        'qwen3_5_mtp',
    ]);
    // DFlash drafters that carry no "dflash" name token. Meta ships the Muse
    // Glimmer DFlash drafter as "-assistant", which oMLX's name heuristics
    // would otherwise route to the MTP/spec-prefill buckets.
    const DFLASH_DRAFTER_CONFIG_MODEL_TYPES = new Set([
        'muse_glimmer_assistant',
    ]);
    const DASHBOARD_MAIN_TABS = new Set(['status', 'cluster', 'settings', 'models', 'logs', 'bench']);
    const DASHBOARD_SETTINGS_TABS = new Set(['global', 'integrations', 'models', 'theme']);
    const DASHBOARD_MODELS_TABS = new Set(['manager', 'downloader', 'quantizer', 'uploader']);
    const DASHBOARD_BENCH_TABS = new Set(['throughput', 'accuracy', 'context']);
    const DASHBOARD_DOWNLOADER_SOURCES = new Set(['hf', 'ms', 'recommended']);
    const THEME_STORAGE_KEY = 'omlx-chat-theme';
    const ENHANCED_READABILITY_KEY = 'omlx-enhanced-readability';

    // Default sort for the settings and manager model tables. Also the target
    // state for the "reset sort" action.
    const MODELS_SORT_DEFAULT = { by: 'id', order: 'asc' };
    const MANAGER_SORT_DEFAULT = { by: 'name', order: 'asc' };
    // A global settings section anchor, e.g. `settings-server`.
    const SETTINGS_SECTION_ID = /^settings-[a-z][a-z-]*$/;
    // Log rows mounted above and below the visible ones.
    const LOG_OVERSCAN = 8;
    // Serving Stats tiles by id (see DashboardLayout.SERVING_TILE_IDS).
    const SERVING_STAT_TILES = {
        requests: { label: 'status.kpi.requests', field: 'total_requests' },
        prefill_tokens: { label: 'status.stat.total_tokens', field: 'total_prompt_tokens' },
        cached_tokens: { label: 'status.stat.cached_tokens', field: 'total_cached_tokens' },
        cache_efficiency: { label: 'status.stat.cache_efficiency', field: 'cache_efficiency', unit: '%' },
        generated_tokens: { label: 'status.stat.generated_tokens', field: 'total_completion_tokens' },
    };
    // Static class strings so Tailwind keeps them; indexed by tile count.
    // Phones pair the tiles two per row; wider screens step up to three or four.
    const SERVING_STAT_GRID_CLASSES = ['', 'grid-cols-1', 'grid-cols-2', 'grid-cols-2 lg:grid-cols-3', 'grid-cols-2 lg:grid-cols-4'];
    // Accuracy bench presets: benchmark -> samples, where 0 is the full
    // dataset. `standard` is the default selection; `full` is built from the
    // catalogue.
    const ACC_PRESETS = {
        quick: { mmlu: 100, arc_challenge: 100, gsm8k: 100 },
        standard: { mmlu: 1000, truthfulqa: 0, humaneval: 0 },
    };
    const ACC_PRESET_NAMES = ['quick', 'standard', 'full'];

    function dashboard() {
        // GridStack instance and helpers stay outside the reactive Alpine state.
        let dashGrid = null;
        let dashObserver = null;
        let dashRefitFrame = null;
        let dashRefitTimer = null;
        return {
            // Theme
            theme: localStorage.getItem(THEME_STORAGE_KEY) || 'auto',
            activeTheme: 'light', // Will be updated by applyTheme
            systemThemeListener: null,
            enhancedReadability: localStorage.getItem(ENHANCED_READABILITY_KEY) === 'on',
            // Script tests load this file without custom_theme.js, hence the fallbacks.
            customThemeGroups: window.OmlxCustomTheme?.GROUPS ?? [],
            customThemeStored: window.OmlxCustomTheme?.sanitize(window._customTheme) ?? { light: {}, dark: {} },
            customThemeDefaults: { light: {}, dark: {} },
            customThemeDraft: { light: {}, dark: {} },
            customThemeSaving: false,
            customThemeSaved: false,
            customThemeError: '',
            customThemeJson: '',
            customThemeJsonError: '',
            themeImageError: '',
            themeImageBusy: false,
            customThemeJsonCopied: false,
            customThemeJsonCopyBlocked: false,
            showCustomThemeRestoreConfirm: false,
            _customThemeSavedTimer: null,
            _customThemeJsonCopiedTimer: null,
            _customThemeReady: false,
            // Theme pack picker: the draft is the folder name, '' means stock.
            themePackDraft: '',
            themePackSaving: false,
            themePackError: '',

            // Global settings section rail
            settingsActiveSection: 'settings-language',
            settingsCopiedAnchor: null,
            _settingsSyncPausedUntil: 0,
            _settingsScrollWatched: false,
            // Model settings modal section rail
            modelSettingsActiveSection: 'ms-basic',
            _modelSettingsSyncPausedUntil: 0,
            _modelSettingsScrollFrame: 0,

            // Mobile menu
            mobileMenuOpen: false,

            // Main tab state (Status, Settings, or Logs)
            mainTab: 'status',

            activeTab: 'global',
            settingsDropdown: false,
            themeDropdown: false,

            // Global settings
            globalSettings: {
                base_path: '',
                server: { host: '127.0.0.1', port: 8000, log_level: 'info', sse_keepalive_mode: 'chunk', burst_decode_mode: 'balanced', preserve_mid_system_cache: true, gpu_keep_warm_idle_window: 300, distributed_inference_enabled: false, distributed_inference_active: false, max_audio_upload_size: '100MB' },
                tls: { enabled: false, port: 8443, cert_file: '', key_file: '' },
                model: { model_dirs: [''], model_fallback: false, hide_helper_models: false, single_model_mode: false },
                memory: { prefill_memory_guard: true, memory_guard_tier: 'balanced', memory_guard_custom_ceiling_gb: 0 },
                scheduler: { max_concurrent_requests: 8, embedding_batch_size: 32, chunked_prefill: false, prefill_priority: 'context', concurrent_priority: 'balanced' },
                cache: { enabled: true, ssd_cache_dir: '', ssd_cache_unavailable: false, ssd_cache_max_size: 'auto', hot_cache_max_size: '0', hot_cache_write_through: false, ane_compile_cache: false, initial_cache_blocks: 256, cache_compression: false, hot_cache_only: false, gdn_snapshot_storage: 'auto', gdn_ssd_split_enabled: true, gdn_ssd_pending_max_size: '512MB', gdn_sidecar_precision: 'fp32' },
                sampling: { max_context_window: 32768, max_context_window_policy: null, max_tokens: 32768, temperature: 1.0, top_p: 0.95, top_k: 0, repetition_penalty: 1.0 },
                mcp: { config_path: '', expose_tools: true },
                usage: { usage_history: true },
                logging: { save_to_disk: true },
                huggingface: { endpoint: '', hf_cache_enabled: true, hf_cache_path: '', token_set: false },
                network: { http_proxy: '', https_proxy: '', no_proxy: '', ca_bundle: '' },
                auth: { api_key_set: false, api_key: '', skip_api_key_verification: false, allow_unauthenticated_inference: false, sub_keys: [] },
                claude_code: { mode: 'cloud', opus_model: null, sonnet_model: null, haiku_model: null, desktop_enabled: false },
                integrations: {
                    copilot_model: null,
                    codex_model: null,
                    opencode_model: null,
                    openclaw_model: null,
                    hermes_model: null,
                    pi_model: null,
                    omp_model: null,
                    vibe_model: null,
                    dsh_model: null,
                    openclaw_tools_profile: 'full',
                    markitdown_enabled: true,
                    markitdown_expose_model: false,
                    markitdown_max_file_size_mb: 25,
                    markitdown_max_files_per_request: 5,
                    markitdown_pdf_processing_engine: 'markitdown',
                    macos_say_enabled: false,
                    web_search_provider: 'ddgs',
                    web_search_brave_api_key: '',
                    web_search_searxng_url: '',
                    web_search_ddgs_backends: '',
                    web_search_max_results: 3,
                    web_search_content_mode: 'snippet',
                    web_search_content_truncate: true,
                    web_search_content_max_chars: 20000,
                    splash_path: null,
                    splash_kv_format: 'int8',
                    splash_activations: 'bf16',
                    splash_max_memory_gb: null,
                    splash_ssd_cache_gb: null,
                    splash_sparse_kv_memory_gb: null,
                    splash_ane_prefill: true,
                    splash_max_concurrent_requests: null,
                    splash_strict_thinking: false,
                    splash_exact_cached_states: false,
                    transformers_engine_enabled: false,
                    latest_transformers_enabled: false,
                },
                external_engines: {
                    splash: { available: false, path: null, auto_detected: null, version: null, label: null, reason: '', install_hint: '', models: [] },
                    transformers: {
                        torch_version: null,
                        restart_required: false,
                        runtime: { state: 'not_installed', version: '', download_bytes: 0, downloaded_bytes: 0, size_bytes: null, error: '', active: false },
                        latest: { state: 'not_installed', version: null, packages: [], size_bytes: null, download_bytes: 0, downloaded_bytes: 0, error: '', bundled_version: null, active_version: null, failure: '', restart_required: false },
                    },
                },
                ui: { language: 'en', dashboard_layout: null },
                idle_timeout: { idle_timeout_seconds: null },
                system: { total_memory_bytes: 0, total_memory: '', auto_model_memory: '', ssd_total_bytes: 0, ssd_total: '' },
            },

            // Web search "Test search" button state
            webSearchTest: { running: false, ok: null, message: '' },
            // Splash launcher path row: manual entry when not detected or changed
            splashPath: { editing: false, draft: '', error: '', saving: false },
            splashOptionsError: '',
            transformersError: '',
            transformersPolling: false,
            latestTransformersPypi: null,
            // Claude Desktop gateway profile state (macOS auto-config)
            claudeDesktop: { configured: false, working: false, message: '' },
            // Engines selectable for the DDGS Custom provider (ddgs 9.14.1 text registry)
            ddgsBackendList: ['brave', 'duckduckgo', 'grokipedia', 'mojeek', 'wikipedia', 'yahoo', 'yandex'],

            // Cache slider (0-100%)
            cachePercent: 10,
            editingCache: false,
            // Hot cache slider (0-50%)
            hotCachePercent: 0,
            // Editing state for direct GB input
            editingHotCache: false,

            // Idle timeout string value for select binding (null ↔ '')
            idleTimeoutValue: '',

            // Models
            models: [],
            loadingModels: false,
            reloading: false,
            // Sort state persists across refreshes/restarts via localStorage.
            sortBy: localStorage.getItem('omlx_models_sort_by') || MODELS_SORT_DEFAULT.by,
            sortOrder: localStorage.getItem('omlx_models_sort_order') || MODELS_SORT_DEFAULT.order,
            modelSearch: '',
            // Manager tab (Browse Models > Local) sort + search state.
            managerSortBy: localStorage.getItem('omlx_manager_sort_by') || MANAGER_SORT_DEFAULT.by,
            managerSortOrder: localStorage.getItem('omlx_manager_sort_order') || MANAGER_SORT_DEFAULT.order,
            managerSearch: '',

            showApiKey: false,
            revealedStoredApiKey: '',
            // Sub key management
            newSubKeyValue: '',
            newSubKeyName: '',
            showNewSubKeyForm: false,
            showNewSubKey: false,
            subKeyError: '',
            showSubKeys: {},

            // Saving state
            saving: false,
            saveSuccess: false,
            saveMessage: '',
            saveError: '',

            // Model settings modal
            showModelSettingsModal: false,
            selectedModel: null,
            moeOffloadFit: null,
            moeOffloadFitUrl: null,
            modelSettings: {
                model_alias: '',
                additional_aliases: [],
                model_type_override: '',
                max_context_window: null,
                max_tokens: null,
                temperature: null,
                top_p: null,
                top_k: null,
                repetition_penalty: null,
                min_p: null,
                presence_penalty: null,
                force_sampling: false,
                enableToolResultLimit: false,
                max_tool_result_tokens: null,
                ctKwargEntries: [],
                is_diffusion_model: false,
                qwen35_ane_prefill_enabled: false,
                qwen35_ane_prefill_sequence_length: 2048,
                qwen35_ane_prefill_tail_padding_min_tokens: 0,
                qwen35_ane_prefill_fraction: 0.53,
                qwen35_ane_prefill_fused_down: false,
                qwen35_ane_prefill_causal_pipeline: false,
                qwen35_ane_prefill_attn_mlp_fraction: null,
                qwen35_ane_prefill_attn_q_gate: false,
                qwen35_ane_prefill_max_layers: 64,
                qwen35_ane_prefill_dual_ane: true,
                qwen35_ane_prefill_gdn: true,
                qwen35_ane_prefill_gdn_fraction: 0.5,
                qwen35_ane_prefill_gdn_max_layers: 48,
                qwen35_ane_prefill_cpu_enabled: false,
                qwen35_ane_prefill_cpu_fraction: 0.135,
                qwen35_ane_prefill_cpu_down_fraction: 0,
                qwen35_ane_prefill_cpu_gdn_fraction: 0,
                qwen35_ane_prefill_cpu_threads: 8,
                qwen35_ane_prefill_cpu_shared_resource: true,
                moe_expert_offload_enabled: false,
                moe_expert_offload_resident_fraction: 0.25,
                a8_prefill_enabled: false,
                a8_prefill_min_tokens: 128,
                external_engine: '',
                external_engines: [],
                model_format: null,
                trust_remote_code: false,
                embedding_audio_enabled: false,
                embedding_audio_max_seconds: null,
                max_concurrent_requests: null,
                embedding_query_prompt: '',
                embedding_document_prompt: '',
            },
            savingModelSettings: false,
            settingsApply: { open: false, mode: 'optimal', phase: 'input', recipeText: '', result: null, candidates: null, error: '' },
            importingMtplx: false,
            loadingGenDefaults: false,
            reasoningParsers: [],
            loraAdapters: [],
            aneTuning: {
                tuningId: null,
                modelId: null,
                running: false,
                cancelling: false,
                applying: false,
                applied: false,
                total: 0,
                status: null,
                error: '',
            },
            aneTuningOverrides: {
                allowCpu: true,
                allowCpuGate: true,
                allowCpuDown: true,
                allowAneGdn: true,
                allowCpuGdn: true,
                allowCpuSharedResource: true,
                allowCausalPipeline: true,
            },
            _aneTuningPollTimer: null,
            // Prefill Accelerator: paired Macs that can help the open model,
            // and its helper status (polled while the modal is open).
            prefillHelper: { modelId: null, candidates: [], loading: false, status: null, busy: false, original: null, applied: false },
            _prefillHelperPollTimer: null,
            // Set while this Mac runs another Mac's prefill helper.
            prefillLending: null,

            // Profile / template / preset state
            profiles: [],                // per-model profiles for selectedModel
            templates: [],               // global templates
            presets: [],                 // curated presets (bundled + remote refresh)
            profileFields: { universal: [], model_specific: [] },  // loaded from /api/profile-fields
            profileScope: 'model',       // 'preset' | 'global' | 'model'
            refreshingPresets: false,
            activeProfileName: null,     // currently-active profile for the form
            profilesDrift: false,        // true if form values differ from active profile
            profileDraft: null,
            _applySeq: 0,               // monotonic counter for apply race guard
            profileError: '',
            showNewProfileForm: false,
            newProfile: { display_name: '', api_name: '', api_name_touched: false, description: '', also_as_template: false },
            showNewTemplateForm: false,
            newTemplate: { name: '', display_name: '', description: '' },
            editingProfile: null,        // profile name being edited inline
            editingTemplate: null,       // template name being edited inline
            profileDeleteConfirm: null,
            templateDeleteConfirm: null,

            // Status tab state
            stats: {
                total_prompt_tokens: 0,
                total_completion_tokens: 0,
                total_cached_tokens: 0,
                cache_efficiency: 0.0,
                avg_prefill_tps: 0.0,
                avg_generation_tps: 0.0,
                total_requests: 0,
                scheme: 'http',
                host: '127.0.0.1',
                port: 8000,
                api_key_set: false,
                engines: {},
                active_models: {
                    models: [],
                    model_memory_used: 0,
                    model_memory_max: 0,
                    memory_pressure: {
                        enabled: false,
                        current_bytes: 0,
                        soft_bytes: 0,
                        hard_bytes: 0,
                        pressure_level: 'ok',
                    },
                    total_active_requests: 0,
                    total_waiting_requests: 0,
                },
                runtime_cache: {
                    base_path: '',
                    ssd_cache_dir: '',
                    ssd_cache_unavailable: false,
                    response_state_dir: '',
                    models: [],
                    total_num_files: 0,
                    total_size_bytes: 0,
                    effective_block_sizes: [],
                    hot_cache_size_bytes: 0,
                    hot_cache_entries: 0,
                    hot_cache_max_bytes: 0,
                    disk_max_bytes: 0,
                },
            },
            alltimeStats: {
                total_prompt_tokens: 0,
                total_completion_tokens: 0,
                total_cached_tokens: 0,
                cache_efficiency: 0.0,
                avg_prefill_tps: 0.0,
                avg_generation_tps: 0.0,
                total_requests: 0,
            },
            // Server connectivity info (from /admin/api/server-info)
            serverAliases: [],
            selectedAlias: '',
            installMethod: '',
            naxKernelsMissing: false,

            // Server-restart state machine (driven by Settings > Server > Restart).
            // status transitions: idle → restarting → waiting → idle (success)
            //                   |                   |
            //                   |                   └─→ error (timeout / non-200)
            //                   └─→ unsupported (no menubar supervisor)
            //                   └─→ error (POST failed)
            restartServer: {
                status: 'idle',
                message: '',
            },

            statsScope: 'session',
            statsNumberScale: window.omlxCount?.scale?.() || 'compact',
            // Dashboard block layout (see dashboard_layout.js)
            dashLayout: null,
            dashDraft: null,
            dashEditing: false,
            dashSaving: false,
            dashSaveError: '',
            dashPlacedIds: [],
            dashEditAvailable: true,
            dashTilePickerOpen: false,
            dashTileDragId: null,
            selectedStatsModel: '',
            showClearStatsConfirm: false,
            showClearAlltimeConfirm: false,
            showClearSsdCacheConfirm: false,
            showClearHotCacheConfirm: false,
            _statsRefreshTimer: null,

            // Log viewer state
            logContent: '',
            logView: 'table',        // 'table' (records) or 'raw' (the text as served)
            logRows: [],
            logSelectedKey: '',
            logScrollTop: 0,
            logViewportHeight: 600,
            logRowHeight: 30,
            _logRecords: [],
            logLines: 500,
            logRefreshInterval: 5,  // seconds, 0 = disabled
            logAutoRefresh: false,
            logAutoScroll: true,
            logLoading: false,
            logError: '',
            logFile: 'server.log',
            logAvailableFiles: ['server.log'],
            logTotalLines: 0,
            logLastUpdated: '',
            logMinLevel: 'TRACE',
            _logRefreshTimer: null,

            // Models sub-tab state
            modelsTab: 'manager',
            modelsDropdown: false,

            // HF Mirror settings modal
            showHfMirrorModal: false,
            hfMirrorEndpoint: '',
            hfMirrorSaving: false,
            hfTokenInput: '',

            // Update check state
            updateAvailable: false,
            latestVersion: null,
            releaseUrl: null,
            versionHover: false,
            _updateCheckTimer: null,

            // HF Downloader state
            hfRepoId: '',
            hfDownloading: false,
            hfTasks: [],
            hfModels: [],
            hfModelsLoaded: false,
            hfError: '',
            hfSuccess: '',
            hfTokenInvalid: false,
            _hfRefreshTimer: null,
            hfDeleteConfirm: null,
            // Lowercased repo ID -> {files, size} from the last update check.
            hfUpdates: {},
            hfUpdatesChecking: false,
            hfUpdatesStatus: '',

            // Recommended models state
            hfRecommended: { trending: [], popular: [] },
            hfRecommendedLoaded: false,
            hfRecommendedLoading: false,
            hfRecommendedTab: 'trending',
            // Downloader repo filter: 'mlx', 'gguf' or 'all'.
            hfModelFormat: ['mlx', 'gguf', 'oqh', 'all'].includes(localStorage.getItem('hfModelFormat'))
                ? localStorage.getItem('hfModelFormat') : 'mlx',

            // Pagination state
            hfPage: { trending: 1, popular: 1, search: 1 },
            hfPageSize: 10,

            // Search state
            hfSearchQuery: '',
            hfSearchSort: 'downloads',
            hfSearchResults: [],
            hfSearchLoading: false,
            hfSearchLoaded: false,
            hfSearchDebounceTimer: null,
            // Search filters
            hfSearchFiltersOpen: false,
            hfSearchMinParams: '',
            hfSearchMaxParams: '',
            hfSearchMaxSize: '',
            hfSearchMinSize: '',
            // Table sort state for Browse Models
            hfTableSort: 'downloads',
            hfTableSortDir: 'desc',

            // Computed: check if any filters are active
            get hfSearchFiltersActive() {
                return this.hfSearchMinParams || this.hfSearchMaxParams || this.hfSearchMaxSize || this.hfSearchMinSize;
            },

            // Search history
            hfSearchHistory: JSON.parse(localStorage.getItem('hfSearchHistory') || '[]'),
            hfSearchHistoryOpen: false,

            // Model detail modal
            hfModelDetail: null,
            hfModelDetailLoading: false,
            hfDetailTab: 'card',
            modelDetailController: null,
            // File name -> picked for download, for the detail modal's Files tab.
            hfSelectedFiles: {},

            // Recommended (hardware-aware oQ picks) state
            recommendations: null,
            recommendationsLoading: false,
            recommendationsError: '',
            recommendationsApplying: false,
            // null follows the default: open unless the Mac has 16 GB or less.
            recommendationsUnlockOpen: null,

            // First-run banner. Only shown when the first model list was empty;
            // dismissing hides it until the next page load.
            onboardingStartedEmpty: false,
            onboardingDismissed: false,
            onboardingReadyDismissed: false,

            // ModelScope Downloader state
            downloaderSource: 'hf',
            msAvailable: null,
            msRepoId: '',
            msToken: '',
            msDownloading: false,
            msTasks: [],
            msError: '',
            msSuccess: '',
            _msRefreshTimer: null,

            // MS Recommended models state
            msRecommended: { trending: [], popular: [] },
            msRecommendedLoaded: false,
            msRecommendedLoading: false,
            msRecommendedTab: 'trending',
            msMlxOnly: true,

            // MS Pagination state
            msPage: { trending: 1, popular: 1, search: 1 },
            msPageSize: 10,

            // MS Search state
            msSearchQuery: '',
            msSearchSort: 'trending',
            msSearchResults: [],
            msSearchLoading: false,
            msSearchLoaded: false,
            msSearchHistory: JSON.parse(localStorage.getItem('msSearchHistory') || '[]'),
            msSearchHistoryOpen: false,
            msSearchDebounceTimer: null,

            // MS Model detail modal
            msModelDetail: null,
            msModelDetailLoading: false,

            // oQ Quantizer state
            oqModels: [],
            oqAllModels: [],
            oqModelsLoaded: false,
            oqSelectedModelPath: '',
            oqLevel: 4,
            oqStarting: false,
            oqTasks: [],
            oqError: '',
            oqSuccess: '',
            _oqRefreshTimer: null,
            // oQ Advanced Settings
            oqAdvancedOpen: false,
            oqTextOnly: false,
            oqDtype: 'bfloat16',
            oqSensitivityModelPath: '',
            oqPreserveMtp: false,
            _oqMtpDefaultSource: '',
            oqPreserveNgram: false,
            oqMtpAssistantPath: '',
            oqPrecision: 'oqe',
            oqeReuseImatrixCache: true,
            oqeImatrixCachePath: '',
            oqeStrictImatrix: false,
            oqSearchHelpers: [],
            oqSearchHelperIds: [],

            // oQ Uploader state
            uploadHfUsername: '',
            uploadHfOrgs: [],
            uploadHfNamespace: '',
            uploadTokenValidated: false,
            uploadOqModels: [],
            uploadAllModels: [],
            uploadOqModelsLoaded: false,
            uploadTasks: [],
            uploadError: '',
            uploadSuccess: '',
            _uploadRefreshTimer: null,
            // Upload modal
            uploadModalOpen: false,
            uploadModalModelPath: '',
            uploadModalModelName: '',
            uploadModalRepoId: '',
            uploadReadmeSource: '',
            uploadAutoReadme: true,
            uploadPrivate: false,
            uploadStarting: false,

            // Benchmark state
            benchModelId: '',
            benchContextProfile: 'code_python',
            benchAlignPromptToAne: false,
            benchPromptLengths: { 1024: true, 4096: true, 8192: false, 16384: false, 32768: false, 65536: false, 131072: false, 200000: false },
            benchBatchSizes: { 2: true, 4: true, 8: false },
            benchForceLmEngine: false,
            benchAdvancedOptionsOpen: false,
            benchExternalEnabled: false,
            // Shared external endpoint settings (persisted in localStorage,
            // used by both the throughput and accuracy bench tabs)
            externalBaseUrl: localStorage.getItem('omlx_bench_external_base_url') || '',
            externalApiKey: localStorage.getItem('omlx_bench_external_api_key') || '',
            externalModel: localStorage.getItem('omlx_bench_external_model') || '',
            // { base_url, model } snapshot of the current run when external
            // (no API key — used for the text export header)
            benchRunExternal: null,
            benchRunning: false,
            benchBenchId: null,
            benchProgress: null,
            benchSingleResults: [],
            benchBatchResults: [],
            benchError: '',
            benchEventSource: null,
            benchShowMetrics: false,
            benchShowText: false,
            benchCopied: false,
            benchTip: null,
            benchDeviceInfo: null,
            benchUploadResults: [],
            benchUploadDone: null,
            benchUploading: false,
            benchUploadSkipped: null,  // { reason, features } from the upload_skipped event
            benchUploadFlags: [],      // [{key, label}] acceleration active during the run
            benchDrafter: null,
            benchUnattached: [],
            // { bench_id, model_id } when the server reports a running bench
            // that is NOT the one this tab is displaying. Drives the "another
            // bench is running" banner.
            benchOtherActive: null,
            benchQueue: [],
            // One follow loop at a time; a second would double-poll.
            benchFollowing: false,
            // Config of the run on screen; the form may already describe a queued one.
            benchRun: null,
            benchCompleted: [],
            throughputWindowMs: 5 * 60 * 1000,
            avgGenTps: 0,
            avgPrefillTps: 0,

            // Bench sub-tab & dropdown
            benchTab: 'throughput',
            benchDropdown: false,

            // Context benchmark state
            ctxBenchModelId: '',
            ctxBenchTarget: 131072,
            ctxBenchRunning: false,
            ctxBenchBenchId: null,
            ctxBenchProgress: null,   // { phase, progress, message }
            ctxBenchResult: null,
            ctxBenchError: '',
            ctxBenchEventSource: null,

            // Accuracy benchmark state
            accModelId: '',
            accBenchmarks: { mmlu: true, mmlu_pro: false, kmmlu: false, cmmlu: false, jmmlu: false, hellaswag: false, truthfulqa: true, arc_challenge: false, winogrande: false, gsm8k: false, mathqa: false, humaneval: true, mbpp: false, livecodebench: false, bbq: false, safetybench: false },
            accSampleSizes: { mmlu: 1000, mmlu_pro: 300, kmmlu: 300, cmmlu: 300, jmmlu: 300, hellaswag: 200, truthfulqa: 0, arc_challenge: 300, winogrande: 300, gsm8k: 100, mathqa: 300, humaneval: 0, mbpp: 200, livecodebench: 100, bbq: 300, safetybench: 300 },
            accBenchmarkGroups: [
                {
                    key: 'knowledge',
                    name: window.t('acc_bench.benchmarks.group_knowledge'),
                    desc: window.t('acc_bench.benchmarks.group_knowledge_desc'),
                    benchmarks: [
                        { key: 'mmlu', label: 'MMLU', desc: window.t('acc_bench.benchmarks.mmlu_desc'), fullSize: 14042, sizes: [30, 50, 100, 200, 300, 500, 1000, 2000] },
                        { key: 'mmlu_pro', label: 'MMLU-Pro', desc: window.t('acc_bench.benchmarks.mmlu_pro_desc'), fullSize: 12032, sizes: [30, 50, 100, 200, 300, 500, 1000, 2000] },
                        { key: 'kmmlu', label: 'KMMLU', desc: '한국어 지식 · 45 과목', fullSize: 35030, sizes: [30, 50, 100, 200, 300, 500, 1000, 2000] },
                        { key: 'cmmlu', label: 'CMMLU', desc: '中文知识 · 67 科目', fullSize: 11582, sizes: [30, 50, 100, 200, 300, 500, 1000, 2000] },
                        { key: 'jmmlu', label: 'JMMLU', desc: '日本語知識 · 112 科目', fullSize: 7536, sizes: [30, 50, 100, 200, 300, 500, 1000, 2000] },
                    ],
                },
                {
                    key: 'commonsense',
                    name: window.t('acc_bench.benchmarks.group_commonsense'),
                    desc: window.t('acc_bench.benchmarks.group_commonsense_desc'),
                    benchmarks: [
                        { key: 'hellaswag', label: 'HellaSwag', desc: window.t('acc_bench.benchmarks.hellaswag_desc'), fullSize: 10042, sizes: [30, 50, 100, 200, 300, 500, 1000, 2000] },
                        { key: 'arc_challenge', label: 'ARC-C', desc: window.t('acc_bench.benchmarks.arc_desc'), fullSize: 1172, sizes: [30, 50, 100, 200, 300] },
                        { key: 'winogrande', label: 'Winogrande', desc: window.t('acc_bench.benchmarks.winogrande_desc'), fullSize: 1267, sizes: [30, 50, 100, 200, 300] },
                        { key: 'truthfulqa', label: 'TruthfulQA', desc: window.t('acc_bench.benchmarks.truthfulqa_desc'), fullSize: 817, sizes: [30, 50, 100, 200, 300] },
                    ],
                },
                {
                    key: 'math',
                    name: window.t('acc_bench.benchmarks.group_math'),
                    desc: window.t('acc_bench.benchmarks.group_math_desc'),
                    benchmarks: [
                        { key: 'gsm8k', label: 'GSM8K', desc: window.t('acc_bench.benchmarks.gsm8k_desc'), fullSize: 1319, sizes: [30, 50, 100, 200, 300] },
                        { key: 'mathqa', label: 'MathQA', desc: window.t('acc_bench.benchmarks.mathqa_desc'), fullSize: 2985, sizes: [30, 50, 100, 200, 300, 500, 1000] },
                    ],
                },
                {
                    key: 'coding',
                    name: window.t('acc_bench.benchmarks.group_coding'),
                    desc: window.t('acc_bench.benchmarks.group_coding_desc'),
                    benchmarks: [
                        { key: 'humaneval', label: 'HumanEval', desc: window.t('acc_bench.benchmarks.humaneval_desc'), fullSize: 164, sizes: [30, 50, 100] },
                        { key: 'mbpp', label: 'MBPP', desc: window.t('acc_bench.benchmarks.mbpp_desc'), fullSize: 500, sizes: [30, 50, 100, 200, 300] },
                        { key: 'livecodebench', label: 'LiveCodeBench', desc: window.t('acc_bench.benchmarks.livecodebench_desc'), fullSize: 1055, sizes: [30, 50, 100, 200, 300] },
                    ],
                },
                {
                    key: 'safety',
                    name: window.t('acc_bench.benchmarks.group_safety'),
                    desc: window.t('acc_bench.benchmarks.group_safety_desc'),
                    benchmarks: [
                        { key: 'bbq', label: 'BBQ', desc: window.t('acc_bench.benchmarks.bbq_desc'), fullSize: 10864, sizes: [30, 50, 100, 200, 300, 500, 1000, 2000] },
                        { key: 'safetybench', label: 'SafetyBench', desc: window.t('acc_bench.benchmarks.safetybench_desc'), fullSize: 11435, sizes: [30, 50, 100, 200, 300, 500, 1000, 2000] },
                    ],
                },
            ],
            accBatchSize: 1,
            accEnableThinking: false,
            accSamplingProfile: 'deterministic',
            accAdvancedOptionsOpen: false,
            accExternalEnabled: false,
            // Provider-specific JSON is intentionally session-only.
            accExternalExtraBody: '',
            // Accuracy-only max_tokens floor; persisted like the shared
            // endpoint settings because it is a simple number the user sets
            // once per endpoint (thinking models need a larger budget).
            accExternalMaxTokens: localStorage.getItem('omlx_acc_external_max_tokens') || '',
            // Local runs: session-only, since a larger limit makes runs much longer.
            accMaxTokens: '',
            accRunning: false,
            _managerStatusTimer: null,
            benchConfirm: null,      // 'throughput' | 'accuracy' | 'context' while asking
            accCurrentModel: '',
            accCurrentBenchId: null,
            accProgress: null,
            accAllResults: [],   // accumulated across all models
            accQueue: [],        // server queue mirror
            accError: '',
            accEventSource: null,
            accShowText: false,
            accCopied: false,

            async init() {
                // Apply theme
                this.applyTheme();
                this.applyTabStateFromUrl();
                localStorage.removeItem('omlx-hf-upload-token');

                await Promise.all([
                    this.loadGlobalSettings(),
                    this.loadModels(),
                    this.loadServerInfo(),
                    this.loadProfileFields(),
                    this.loadPresets(),
                    this.checkForUpdate()
                ]);

                this.fetchClaudeDesktopStatus();

                this.startUpdateCheckTimer();
                this.pollPrefillLending();

                this.onboardingStartedEmpty = !this.hasUserModels;
                if (this.onboardingStartedEmpty
                    && !new URLSearchParams(window.location.search).has('source')) {
                    this.downloaderSource = 'recommended';
                }

                await this.handleMainTabChange(this.mainTab);
                this.settingsScrollToHash();

                // Watch for main tab changes to manage refresh timers
                this.$watch('mainTab', (value) => {
                    this.handleMainTabChange(value);
                });

                this.$watch('globalSettings.server.host', (value) => {
                    if (!this.isLoopbackBindHost(value)) {
                        this.globalSettings.auth.skip_api_key_verification = false;
                    }
                });

                // When the user returns to this browser tab after looking
                // elsewhere, re-check whether a different bench just started
                // in another tab. Fires the banner without requiring an
                // in-app tab switch.
                document.addEventListener('visibilitychange', () => {
                    if (document.visibilityState !== 'visible') return;
                    if (this.mainTab === 'bench' && this.benchTab === 'throughput') {
                        this.loadBenchState();
                    }
                });

                this.$watch('hfModelFormat', (value) => {
                    localStorage.setItem('hfModelFormat', value);
                    this.hfRecommended = { trending: [], popular: [] };
                    this.hfRecommendedLoaded = false;
                    this.hfSearchResults = [];
                    this.hfSearchLoaded = false;
                    this.loadRecommendedModels();
                    if (this.hfSearchQuery.trim()) {
                        this.searchHFModels();
                    }
                });

                this.$watch('msMlxOnly', () => {
                    this.msRecommended = { trending: [], popular: [] };
                    this.msRecommendedLoaded = false;
                    this.msSearchResults = [];
                    this.msSearchLoaded = false;
                    this.loadMsRecommendedModels();
                    if (this.msSearchQuery.trim()) {
                        this.searchMSModels();
                    }
                });

                window.addEventListener('popstate', () => {
                    this.applyTabStateFromUrl();
                    this.settingsScrollToHash();
                });

                window.addEventListener('focus', () => this.refreshOpenModelSettings());

                // Pause stats polling when tab is hidden to reduce server load
                document.addEventListener('visibilitychange', () => {
                    if (document.hidden) {
                        this.stopStatsRefresh();
                    } else if (this.mainTab === 'status') {
                        this.loadStats();
                        this.startStatsRefresh();
                    }
                });

                setInterval(() => {
                    if (!document.hidden && !this.oqStarting && this.oqSearchHelpersShown()) {
                        this.oqLoadSearchHelpers();
                    }
                }, 15000);
            },

            async handleMainTabChange(value) {
                if (value === 'status') {
                    await this.loadStats();
                    this.startStatsRefresh();
                    this.$nextTick(() => this.ensureDashboardGrid());
                } else {
                    this.stopStatsRefresh();
                }
                if (value === 'logs') {
                    await this.loadLogs();
                    this.startLogRefresh();
                } else {
                    this.stopLogRefresh();
                }
                if (value === 'models') {
                    const loads = [this.loadModels(), this.loadHFModels(), this.loadHFTasks(), this.loadOQTasks()];
                    this.startManagerStatusRefresh();
                    if (this.modelsTab === 'downloader' && !this.hfRecommendedLoaded) {
                        loads.push(this.loadRecommendedModels());
                    }
                    if (this.modelsTab === 'downloader' && this.downloaderSource === 'recommended') {
                        loads.push(this.loadRecommendations());
                    }
                    if (this.modelsTab === 'quantizer') {
                        loads.push(this.loadOQModels());
                    }
                    if (this.modelsTab === 'uploader' && !this.uploadTokenValidated) {
                        loads.push(this.validateUploadToken());
                    }
                    loads.push(this.msAvailable ? this.loadMSTasks() : this.initMsDownloader());
                    await Promise.all(loads);
                    const hasActive = this.hfTasks.some(t =>
                        t.status === 'pending' || t.status === 'downloading');
                    if (hasActive) this.startHFRefresh();
                    const hasMsActive = this.msTasks.some(t =>
                        t.status === 'pending' || t.status === 'downloading');
                    if (hasMsActive) this.startMSRefresh();
                    const hasOqActive = this.oqTasks.some(t =>
                        ['pending', 'loading', 'quantizing', 'saving'].includes(t.status));
                    if (hasOqActive) this.startOQRefresh();
                } else {
                    this.stopHFRefresh();
                    this.stopMSRefresh();
                    this.stopOQRefresh();
                    this.stopManagerStatusRefresh();
                }
                if (value === 'bench') {
                    if (!this.benchDeviceInfo) await this.loadBenchDeviceInfo();
                    await this.loadBenchState();
                    await this.loadAccState();
                    await this.loadCtxBenchState();
                }
                // The first-run banner shows download progress on the dashboard.
                if (value === 'status' && this.onboardingStartedEmpty) {
                    await this.loadHFTasks();
                    if (this.onboardingTask) this.startHFRefresh();
                }
            },

            applyTabStateFromUrl() {
                const params = new URLSearchParams(window.location.search);
                const mainTab = params.get('tab');
                const settingsTab = params.get('settingsTab');
                const modelsTab = params.get('modelsTab');

                const benchTab = params.get('benchTab');

                this.mainTab = DASHBOARD_MAIN_TABS.has(mainTab) ? mainTab : 'status';
                this.activeTab = DASHBOARD_SETTINGS_TABS.has(settingsTab) ? settingsTab : 'global';
                if (this.activeTab === 'theme') this.initCustomThemeEditor();
                this.modelsTab = DASHBOARD_MODELS_TABS.has(modelsTab) ? modelsTab : 'manager';
                this.benchTab = DASHBOARD_BENCH_TABS.has(benchTab) ? benchTab : 'throughput';
                const source = params.get('source');
                if (DASHBOARD_DOWNLOADER_SOURCES.has(source)) this.downloaderSource = source;

                // A section anchor opens global settings unless the URL names another tab.
                const section = window.location.hash.slice(1);
                if (SETTINGS_SECTION_ID.test(section) && (!mainTab || mainTab === 'settings')) {
                    this.mainTab = 'settings';
                    this.activeTab = 'global';
                    this.settingsActiveSection = section;
                }
            },

            syncTabStateToUrl() {
                const url = new URL(window.location.href);
                url.searchParams.set('tab', this.mainTab);

                if (this.mainTab === 'settings') {
                    url.searchParams.set('settingsTab', this.activeTab);
                } else {
                    url.searchParams.delete('settingsTab');
                }

                if (this.mainTab === 'models') {
                    url.searchParams.set('modelsTab', this.modelsTab);
                } else {
                    url.searchParams.delete('modelsTab');
                }

                if (this.mainTab === 'models' && this.modelsTab === 'downloader') {
                    url.searchParams.set('source', this.downloaderSource);
                } else {
                    url.searchParams.delete('source');
                }

                if (this.mainTab === 'bench') {
                    url.searchParams.set('benchTab', this.benchTab);
                } else {
                    url.searchParams.delete('benchTab');
                }

                // A section anchor outlives a tab change otherwise, and a reload
                // would then jump back to settings.
                if (!(this.mainTab === 'settings' && this.activeTab === 'global'
                    && SETTINGS_SECTION_ID.test(url.hash.slice(1)))) {
                    url.hash = '';
                }

                window.history.replaceState({}, '', url);
            },

            setMainTab(tab) {
                if (!DASHBOARD_MAIN_TABS.has(tab)) return;
                if (tab === 'cluster' && !this.globalSettings.server.distributed_inference_active) return;
                this.mainTab = tab;
                this.syncTabStateToUrl();
            },

            handleMainTabKeydown(event) {
                if (!event.target.matches('[role="tab"]')
                    || event.altKey || event.ctrlKey || event.metaKey) return;
                if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
                const tabs = Array.from(event.currentTarget.querySelectorAll('[role="tab"]'))
                    .filter(tab => !tab.disabled && tab.getClientRects().length);
                const index = tabs.indexOf(event.target);
                if (index < 0) return;
                event.preventDefault();
                let next;
                if (event.key === 'Home') next = 0;
                else if (event.key === 'End') next = tabs.length - 1;
                else next = (index + (event.key === 'ArrowRight' ? 1 : -1) + tabs.length) % tabs.length;
                this.modelsDropdown = this.settingsDropdown = this.benchDropdown = false;
                tabs[next].focus();
                tabs[next].click();
            },

            trapDialogFocus(event) {
                const dialog = event.currentTarget;
                const controls = Array.from(dialog.querySelectorAll(
                    'a[href], button, input, select, textarea, [tabindex]'
                )).filter(el => el.tabIndex >= 0 && !el.matches(':disabled')
                    && el.getClientRects().length && getComputedStyle(el).visibility !== 'hidden');
                const index = controls.indexOf(document.activeElement);
                if (!controls.length || (event.shiftKey ? index <= 0 : index === controls.length - 1)) {
                    event.preventDefault();
                    const target = event.shiftKey ? controls.at(-1) : controls[0];
                    (target || dialog.querySelector('[autofocus]')).focus();
                }
            },

            setSettingsTab(tab) {
                if (!DASHBOARD_SETTINGS_TABS.has(tab)) return;
                this.activeTab = tab;
                this.mainTab = 'settings';
                if (tab === 'theme') this.initCustomThemeEditor();
                this.syncTabStateToUrl();
            },

            settingsGoToSection(id) {
                this.settingsActiveSection = id;
                // Smooth scrolling passes other sections; keep the clicked one marked.
                this._settingsSyncPausedUntil = Date.now() + 1000;
                window.dispatchEvent(new CustomEvent('settings-open-section', { detail: id }));
                this.$nextTick(() => this.settingsScrollTo(id, true));
                const url = new URL(window.location.href);
                url.hash = id;
                window.history.replaceState({}, '', url);
            },

            settingsScrollTo(id, smooth) {
                const target = document.getElementById(id);
                if (!target || !target.getClientRects().length) return;
                const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
                target.scrollIntoView({ behavior: smooth && !reduce ? 'smooth' : 'auto', block: 'start' });
            },

            settingsScrollToHash() {
                const id = window.location.hash.slice(1);
                if (this.mainTab !== 'settings' || !SETTINGS_SECTION_ID.test(id)) return;
                this._settingsSyncPausedUntil = Date.now() + 1000;
                window.dispatchEvent(new CustomEvent('settings-open-section', { detail: id }));
                this.$nextTick(() => this.settingsScrollTo(id, false));
            },

            settingsSyncActiveSection() {
                if (this.mainTab !== 'settings' || this.activeTab !== 'global') return;
                if (Date.now() < this._settingsSyncPausedUntil) return;
                const sections = Array.from(document.querySelectorAll('#panel-settings .settings-section'))
                    .filter((el) => el.getClientRects().length);
                if (!sections.length) return;
                const doc = document.documentElement;
                const atBottom = window.scrollY > 0 && window.scrollY + window.innerHeight >= doc.scrollHeight - 2;
                this.settingsActiveSection = this._currentSectionId(
                    sections, atBottom, (el) => parseFloat(getComputedStyle(el).scrollMarginTop) || 0);
            },

            _currentSectionId(sections, atBottom, lineOf) {
                // At the bottom the last sections cannot reach the line.
                if (atBottom) return sections[sections.length - 1].id;
                // A section is current once its top passes the line it scrolls to.
                let current = sections[0].id;
                for (const el of sections) {
                    if (el.getBoundingClientRect().top > lineOf(el) + 1) break;
                    current = el.id;
                }
                return current;
            },

            settingsWatchScroll() {
                if (this._settingsScrollWatched) return;
                this._settingsScrollWatched = true;
                let frame = 0;
                const onScroll = () => {
                    if (frame) return;
                    frame = requestAnimationFrame(() => {
                        frame = 0;
                        this.settingsSyncActiveSection();
                    });
                };
                window.addEventListener('scroll', onScroll, { passive: true });
                window.addEventListener('resize', onScroll);
            },

            modelSettingsGoToSection(id) {
                this.modelSettingsActiveSection = id;
                // Smooth scrolling passes other sections; keep the clicked one marked.
                this._modelSettingsSyncPausedUntil = Date.now() + 1000;
                this.$nextTick(() => {
                    const body = this.$refs.modelSettingsBody;
                    const target = document.getElementById(id);
                    if (!body || !target || !target.getClientRects().length) return;
                    // scrollIntoView would also scroll the page behind the dialog.
                    const top = body.scrollTop + target.getBoundingClientRect().top
                        - body.getBoundingClientRect().top - parseFloat(getComputedStyle(body).paddingTop);
                    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
                    body.scrollTo({ top, behavior: reduce ? 'auto' : 'smooth' });
                });
            },

            modelSettingsSyncActiveSection(body) {
                if (Date.now() < this._modelSettingsSyncPausedUntil) return;
                const sections = Array.from(body.querySelectorAll('.model-settings-section'))
                    .filter((el) => el.getClientRects().length);
                if (!sections.length) return;
                const atBottom = body.scrollTop > 0 && body.scrollTop + body.clientHeight >= body.scrollHeight - 2;
                const line = body.getBoundingClientRect().top + parseFloat(getComputedStyle(body).paddingTop);
                this.modelSettingsActiveSection = this._currentSectionId(sections, atBottom, () => line);
            },

            modelSettingsOnScroll(body) {
                if (this._modelSettingsScrollFrame) return;
                this._modelSettingsScrollFrame = requestAnimationFrame(() => {
                    this._modelSettingsScrollFrame = 0;
                    this.modelSettingsSyncActiveSection(body);
                });
            },

            settingsCopyAnchor(id) {
                this.copyToClipboard(window.location.origin + window.location.pathname + '#' + id);
                this.settingsCopiedAnchor = id;
                setTimeout(() => {
                    if (this.settingsCopiedAnchor === id) this.settingsCopiedAnchor = null;
                }, 2000);
            },

            setModelsTab(tab) {
                if (!DASHBOARD_MODELS_TABS.has(tab)) return;
                this.modelsTab = tab;
                this.mainTab = 'models';
                this.syncTabStateToUrl();
                if (tab === 'quantizer') {
                    this.loadOQModels();
                }
                if (tab === 'uploader') {
                    if (!this.uploadTokenValidated) this.validateUploadToken();
                    if (!this.uploadOqModelsLoaded) this.loadUploadOqModels();
                    this.loadUploadTasks();
                }
                if (tab === 'downloader' && this.downloaderSource === 'recommended') {
                    this.loadRecommendations();
                }
            },

            setDownloaderSource(source) {
                if (!DASHBOARD_DOWNLOADER_SOURCES.has(source)) return;
                this.downloaderSource = source;
                this.syncTabStateToUrl();
                if (source === 'ms') this.initMsDownloader();
                if (source === 'recommended') this.loadRecommendations();
            },

            openRecommendations() {
                this.downloaderSource = 'recommended';
                this.setModelsTab('downloader');
            },

           async checkForUpdate() {
                try {
                    const resp = await fetch('/admin/api/update-check');
                    if (resp.ok) {
                        const data = await resp.json();
                        this.updateAvailable = data.update_available;
                        this.latestVersion = data.latest_version;
                        this.releaseUrl = data.release_url;
                    }
                } catch (e) {
                    // Silently ignore - not critical
                }
            },

            startUpdateCheckTimer() {
                this._updateCheckTimer = setInterval(() => this.checkForUpdate(), 3600000);
            },

            stopUpdateCheckTimer() {
                if (this._updateCheckTimer) {
                    clearInterval(this._updateCheckTimer);
                    this._updateCheckTimer = null;
                }
            },

            loadingGlobalSettings: false,
            resettingGlobalSettings: false,
            showGlobalResetNotice: false,
            globalResetSnapshot: null,
            globalDefaultsPending: false,

            async resetGlobalSettingsDefaults() {
                if (this.saving || this.loadingGlobalSettings || this.resettingGlobalSettings || this.showGlobalResetNotice) return;
                const previous = {
                    globalSettings: JSON.parse(JSON.stringify(this.globalSettings)),
                    globalDefaultsPending: this.globalDefaultsPending,
                    idleTimeoutValue: this.idleTimeoutValue,
                    cachePercent: this.cachePercent,
                    hotCachePercent: this.hotCachePercent,
                    saveSuccess: this.saveSuccess,
                    saveError: this.saveError,
                };
                this.resettingGlobalSettings = true;
                this.saveSuccess = false;
                this.saveError = '';
                try {
                    const response = await fetch('/admin/api/global-settings/defaults');
                    if (!response.ok) throw new Error('Failed to load defaults');
                    const defaults = await response.json();
                    this.globalResetSnapshot = previous;
                    const s = this.globalSettings;
                    for (const section of ['server', 'model', 'memory', 'scheduler', 'cache',
                        'sampling', 'mcp', 'usage', 'huggingface', 'network', 'auth', 'idle_timeout',
                        'logging']) {
                        for (const key of Object.keys(s[section])) {
                            if (['base_path', 'model_dirs', 'model_dir', 'effective_model_dirs',
                                'ssd_cache_dir', 'config_path', 'hf_cache_path', 'ca_bundle',
                                'api_key', 'api_key_set', 'sub_keys', 'endpoint',
                                'distributed_inference_active'].includes(key)) continue;
                            if (Object.hasOwn(defaults[section], key)) {
                                s[section][key] = defaults[section][key];
                            }
                        }
                    }
                    this.idleTimeoutValue = s.idle_timeout.idle_timeout_seconds == null
                        ? '' : String(s.idle_timeout.idle_timeout_seconds);
                    this.cachePercent = this.parseCacheToPercent(
                        s.cache.ssd_cache_max_size, s.system.ssd_total_bytes);
                    this.hotCachePercent = this.parseHotCacheToPercent(
                        s.cache.hot_cache_max_size, s.system.total_memory_bytes);
                    s.ui.language = defaults.ui.language;
                    this.globalDefaultsPending = true;
                    this.showGlobalResetNotice = true;
                } catch (err) {
                    this.saveError = window.t('settings.global.reset_failed');
                } finally {
                    this.resettingGlobalSettings = false;
                }
            },

            cancelGlobalSettingsReset() {
                if (this.globalResetSnapshot) Object.assign(this, this.globalResetSnapshot);
                this.confirmGlobalSettingsReset();
            },

            confirmGlobalSettingsReset() {
                this.globalResetSnapshot = null;
                this.showGlobalResetNotice = false;
            },

            async loadGlobalSettings() {
                this.loadingGlobalSettings = true;
                try {
                    const response = await fetch('/admin/api/global-settings');
                    if (response.ok) {
                        const data = await response.json();
                        // Keep an unsaved pack choice; only an untouched draft follows the server.
                        const previousPack = this.themePackSaved;
                        // Deep merge to preserve defaults for missing fields
                        // Handle model_dirs: prefer list, fallback to single model_dir
                        const modelDirs = data.model?.model_dirs?.length
                            ? data.model.model_dirs
                            : (data.model?.model_dir ? [data.model.model_dir] : ['']);
                        this.globalSettings = {
                            ...this.globalSettings,
                            ...data,
                            server: { ...this.globalSettings.server, ...data.server },
                            tls: { ...this.globalSettings.tls, ...data.tls },
                            model: { ...this.globalSettings.model, ...data.model, model_dirs: modelDirs },
                            memory: { ...this.globalSettings.memory, ...data.memory },
                            scheduler: { ...this.globalSettings.scheduler, ...data.scheduler },
                            cache: { ...this.globalSettings.cache, ...data.cache },
                            sampling: { ...this.globalSettings.sampling, ...data.sampling },
                            mcp: { ...this.globalSettings.mcp, ...data.mcp },
                            usage: { ...this.globalSettings.usage, ...data.usage },
                            logging: { ...this.globalSettings.logging, ...data.logging },
                            huggingface: { ...this.globalSettings.huggingface, ...data.huggingface },
                            network: { ...this.globalSettings.network, ...data.network },
                            auth: { ...this.globalSettings.auth, ...data.auth, api_key: '' },
                            claude_code: { ...this.globalSettings.claude_code, ...data.claude_code },
                            integrations: { ...this.globalSettings.integrations, ...data.integrations },
                            external_engines: { ...this.globalSettings.external_engines, ...data.external_engines },
                            idle_timeout: { ...this.globalSettings.idle_timeout, ...data.idle_timeout },
                            system: { ...this.globalSettings.system, ...data.system },
                        };
                        this.globalSettings.ui = { language: 'en', dashboard_layout: null, ...(data.ui || {}) };
                        if (this.themePackDraft === previousPack) this.themePackDraft = this.themePackSaved;
                        // The x-for options render after x-model has run; show the saved pack once they exist.
                        this.$nextTick(() => this.syncThemePackSelect());
                        this.showApiKey = false;
                        this.revealedStoredApiKey = '';
                        const layoutLib = this._dashLayoutLib();
                        this.dashLayout = layoutLib
                            ? layoutLib.normalizeLayout(this.globalSettings.ui.dashboard_layout)
                            : null;
                        if (dashGrid && !this.dashEditing) this.applyDashboardLayout(this.dashLayout);
                        if (
                            !this.globalSettings.server.distributed_inference_active
                            && this.mainTab === 'cluster'
                        ) {
                            this.mainTab = 'status';
                            this.syncTabStateToUrl();
                        }

                        // Sync idle timeout select value
                        this.idleTimeoutValue = this.globalSettings.idle_timeout?.idle_timeout_seconds != null
                            ? String(this.globalSettings.idle_timeout.idle_timeout_seconds)
                            : '';

                        // Normalize memory guard tier to one of the known values.
                        const validTiers = ['safe', 'balanced', 'aggressive', 'custom'];
                        if (!validTiers.includes(this.globalSettings.memory.memory_guard_tier)) {
                            this.globalSettings.memory.memory_guard_tier = 'balanced';
                        }

                        // Calculate cache percent from stored value (based on total capacity)
                        this.cachePercent = this.parseCacheToPercent(
                            this.globalSettings.cache.ssd_cache_max_size,
                            this.globalSettings.system.ssd_total_bytes
                        );

                        // Calculate hot cache percent from stored value
                        this.globalSettings.cache.hot_cache_max_size = this.normalizeHotCacheMaxSize(
                            this.globalSettings.cache.hot_cache_max_size
                        );
                        this.hotCachePercent = this.parseHotCacheToPercent(
                            this.globalSettings.cache.hot_cache_max_size,
                            this.globalSettings.system.total_memory_bytes
                        );
                    } else if (response.status === 401) {
                        window.location.href = '/admin';
                    }
                } catch (err) {
                    console.error('Failed to load global settings:', err);
                } finally {
                    this.loadingGlobalSettings = false;
                }
            },

            toggleUnauthenticatedInference() {
                const auth = this.globalSettings.auth;
                if (!auth.allow_unauthenticated_inference
                    && !window.confirm(window.t('settings.auth.keyless_inference_confirm'))) {
                    return;
                }
                auth.allow_unauthenticated_inference = !auth.allow_unauthenticated_inference;
            },

            isLoopbackBindHost(value) {
                const hosts = String(value || '')
                    .split(',')
                    .map(host => host.trim().toLowerCase())
                    .filter(Boolean);
                if (hosts.length === 0) return false;
                return hosts.every(host => {
                    if (host.replace(/\.+$/, '') === 'localhost') return true;
                    if (!host.includes(':')) {
                        const parts = host.split('.');
                        return parts.length === 4 && parts[0] === '127'
                            && parts.every(part => /^(0|[1-9]\d{0,2})$/.test(part)
                                && Number(part) <= 255);
                    }
                    // Normalize IPv6, including expanded and IPv4-mapped forms.
                    // A scope ID does not change whether an address is loopback.
                    const [address, scope, extra] = host.split('%');
                    if (extra !== undefined || scope === '') return false;
                    if (!/^[0-9a-f:.]+$/.test(address)) return false;
                    try {
                        const normalized = new URL(`http://[${address}]/`).hostname;
                        return normalized === '[::1]'
                            || /^\[::ffff:7f[0-9a-f]{2}:[0-9a-f]{1,4}\]$/.test(normalized);
                    } catch {
                        return false;
                    }
                });
            },

            async saveGlobalSettings() {
                if (this.saving || this.resettingGlobalSettings) return;
                this.saving = true;
                this.saveSuccess = false;
                this.saveError = '';

                // Validate required fields
                const errors = [];
                const s = this.globalSettings;
                if (!s.server.host) errors.push(window.t('settings.server.host'));
                if (!s.server.port) errors.push(window.t('settings.server.port'));
                if (!s.server.max_audio_upload_size) errors.push(window.t('settings.advanced.max_audio_upload_size'));
                if (!s.model.model_dirs || !s.model.model_dirs.some(d => d.trim())) errors.push(window.t('js.error.model_directory'));
                if (!s.scheduler.max_concurrent_requests) errors.push(window.t('settings.resource.max_concurrent_requests'));
                if (!s.scheduler.embedding_batch_size) errors.push(window.t('settings.resource.embedding_batch_size'));
                if (!s.cache.ssd_cache_max_size) errors.push(window.t('js.error.max_cache_size'));
                if (!s.sampling.max_context_window) errors.push(window.t('js.error.max_context_window'));
                if (!s.sampling.max_tokens) errors.push(window.t('settings.generation.max_tokens'));
                if (s.cache.gdn_snapshot_storage === 'ssd_sidecar' && s.cache.hot_cache_only) {
                    errors.push(window.t('js.error.gdn_sidecar_hot_cache_conflict'));
                }

                if (errors.length > 0) {
                    this.saveError = window.t('js.error.required_fields').replace('{fields}', errors.join(', '));
                    this.saving = false;
                    return;
                }

                if (!this.isLoopbackBindHost(s.server.host)) {
                    s.auth.skip_api_key_verification = false;
                    if (!s.auth.api_key && !s.auth.api_key_set) {
                        this.saveError = window.t('js.error.api_key_required_network');
                        this.saving = false;
                        return;
                    }
                }

                // Validate API key if provided
                if (s.auth.api_key) {
                    if (s.auth.api_key.length < 4) {
                        this.saveError = window.t('js.error.api_key_min_length');
                        this.saving = false;
                        return;
                    }
                    if (/\s/.test(s.auth.api_key)) {
                        this.saveError = window.t('js.error.api_key_no_whitespace');
                        this.saving = false;
                        return;
                    }
                }

                try {
                    const response = await fetch('/admin/api/global-settings', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({
                            ...(this.globalDefaultsPending ? { ui_language: s.ui.language } : {}),
                            host: this.globalSettings.server.host,
                            port: this.globalSettings.server.port,
                            log_level: this.globalSettings.server.log_level,
                            sse_keepalive_mode: this.globalSettings.server.sse_keepalive_mode,
                            burst_decode_mode: this.globalSettings.server.burst_decode_mode,
                            preserve_mid_system_cache: this.globalSettings.server.preserve_mid_system_cache,
                            gpu_keep_warm_idle_window: this.globalSettings.server.gpu_keep_warm_idle_window,
                            distributed_inference_enabled: this.globalSettings.server.distributed_inference_enabled,
                            max_audio_upload_size: this.globalSettings.server.max_audio_upload_size,
                            tls_enabled: this.globalSettings.tls.enabled,
                            tls_port: this.globalSettings.tls.port,
                            tls_cert_file: this.globalSettings.tls.cert_file,
                            tls_key_file: this.globalSettings.tls.key_file,
                            model_dirs: this.globalSettings.model.model_dirs.filter(d => d.trim()),
                            model_fallback: this.globalSettings.model.model_fallback,
                            hide_helper_models: this.globalSettings.model.hide_helper_models,
                            single_model_mode: this.globalSettings.model.single_model_mode,
                            memory_prefill_memory_guard: this.globalSettings.memory.prefill_memory_guard,
                            memory_guard_tier: this.globalSettings.memory.memory_guard_tier,
                            memory_guard_custom_ceiling_gb: this.globalSettings.memory.memory_guard_custom_ceiling_gb,
                            max_concurrent_requests: this.globalSettings.scheduler.max_concurrent_requests,
                            embedding_batch_size: this.globalSettings.scheduler.embedding_batch_size,
                            chunked_prefill: this.globalSettings.scheduler.chunked_prefill,
                            prefill_priority: this.globalSettings.scheduler.prefill_priority,
                            concurrent_priority: this.globalSettings.scheduler.concurrent_priority,
                            cache_enabled: this.globalSettings.cache.enabled,
                            ssd_cache_dir: this.globalSettings.cache.ssd_cache_dir,
                            ssd_cache_max_size: this.globalSettings.cache.ssd_cache_max_size,
                            hot_cache_max_size: this.normalizeHotCacheMaxSize(
                                this.globalSettings.cache.hot_cache_max_size
                            ),
                            initial_cache_blocks: this.globalSettings.cache.initial_cache_blocks,
                            cache_compression: this.globalSettings.cache.cache_compression,
                            hot_cache_only: this.globalSettings.cache.hot_cache_only,
                            hot_cache_write_through: this.globalSettings.cache.hot_cache_write_through,
                            ane_compile_cache: this.globalSettings.cache.ane_compile_cache,
                            gdn_snapshot_storage: this.globalSettings.cache.gdn_snapshot_storage,
                            gdn_ssd_pending_max_size: this.globalSettings.cache.gdn_ssd_pending_max_size,
                            gdn_sidecar_precision: this.globalSettings.cache.gdn_sidecar_precision,
                            sampling_max_context_window: this.globalSettings.sampling.max_context_window,
                            sampling_max_context_window_policy: this.globalSettings.sampling.max_context_window_policy || null,
                            sampling_max_tokens: this.globalSettings.sampling.max_tokens,
                            sampling_temperature: this.globalSettings.sampling.temperature,
                            sampling_top_p: this.globalSettings.sampling.top_p,
                            sampling_top_k: this.globalSettings.sampling.top_k,
                            sampling_repetition_penalty: this.globalSettings.sampling.repetition_penalty,
                            mcp_config: this.globalSettings.mcp.config_path,
                            mcp_expose_tools: this.globalSettings.mcp.expose_tools,
                            usage_history: this.globalSettings.usage.usage_history,
                            save_logs_to_disk: this.globalSettings.logging.save_to_disk,
                            hf_cache_enabled: this.globalSettings.huggingface.hf_cache_enabled,
                            network_http_proxy: this.globalSettings.network.http_proxy,
                            network_https_proxy: this.globalSettings.network.https_proxy,
                            network_no_proxy: this.globalSettings.network.no_proxy,
                            network_ca_bundle: this.globalSettings.network.ca_bundle,
                            ...(this.globalSettings.auth.api_key ? { api_key: this.globalSettings.auth.api_key } : {}),
                            skip_api_key_verification: this.globalSettings.auth.skip_api_key_verification,
                            allow_unauthenticated_inference: this.globalSettings.auth.allow_unauthenticated_inference,
                            idle_timeout_seconds: this.globalSettings.idle_timeout?.idle_timeout_seconds ?? null,
                        }),
                    });

                    if (response.ok) {
                        const data = await response.json();
                        this.saveSuccess = true;
                        this.saveMessage = data.message || window.t('js.success.settings_saved');
                        // Refresh stats and model list (cache changes unload models)
                        await this.loadStats();
                        await this.loadModels();
                        setTimeout(() => { this.saveSuccess = false; }, 5000);
                        if (this.globalDefaultsPending) {
                            this.globalDefaultsPending = false;
                            window.location.reload();
                        }
                    } else if (response.status === 401) {
                        window.location.href = '/admin';
                    } else {
                        const data = await response.json();
                        this.saveError = this.formatApiError(data.detail) || window.t('js.error.save_settings_failed');
                        // Reload settings to revert to server values
                        await this.loadGlobalSettings();
                    }
                } catch (err) {
                    console.error('Failed to save global settings:', err);
                    this.saveError = window.t('js.error.save_settings_failed');
                    // Reload settings to revert to server values
                    await this.loadGlobalSettings();
                } finally {
                    this.saving = false;
                }
            },

            // Sub key management
            generateSubKey() {
                const chars = 'abcdefghijklmnopqrstuvwxyz0123456789';
                const rand = Array.from(crypto.getRandomValues(new Uint8Array(16)))
                    .map(b => chars[b % chars.length]).join('');
                this.newSubKeyValue = 'omlx-' + rand;
                this.showNewSubKey = true;
            },

            async createSubKey() {
                this.subKeyError = '';
                if (!this.newSubKeyValue || this.newSubKeyValue.length < 4) {
                    this.subKeyError = window.t('js.error.api_key_min_length');
                    return;
                }
                if (/\s/.test(this.newSubKeyValue)) {
                    this.subKeyError = window.t('js.error.api_key_no_whitespace');
                    return;
                }
                try {
                    const response = await fetch('/admin/api/sub-keys', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ key: this.newSubKeyValue, name: this.newSubKeyName }),
                    });
                    if (response.ok) {
                        this.newSubKeyValue = '';
                        this.newSubKeyName = '';
                        this.showNewSubKeyForm = false;
                        this.showNewSubKey = false;
                        await this.loadGlobalSettings();
                    } else if (response.status === 401) {
                        window.location.href = '/admin';
                    } else {
                        const data = await response.json();
                        this.subKeyError = this.formatApiError(data.detail) || window.t('js.error.save_settings_failed');
                    }
                } catch (err) {
                    this.subKeyError = window.t('js.error.save_settings_failed');
                }
            },

            async deleteSubKey(key) {
                if (!confirm(window.t('settings.auth.sub_keys_delete_confirm'))) return;
                try {
                    const response = await fetch('/admin/api/sub-keys', {
                        method: 'DELETE',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ key }),
                    });
                    if (response.ok) {
                        await this.loadGlobalSettings();
                    } else if (response.status === 401) {
                        window.location.href = '/admin';
                    }
                } catch (err) {
                    console.error('Failed to delete sub key:', err);
                }
            },

            async loadModels() {
                this.loadingModels = true;
                try {
                    const response = await fetch('/admin/api/models');
                    if (response.ok) {
                        const data = await response.json();
                        this.models = data.models || [];
                    } else if (response.status === 401) {
                        window.location.href = '/admin';
                    }
                } catch (err) {
                    console.error('Failed to load models:', err);
                } finally {
                    this.loadingModels = false;
                }
            },

            async reloadModels() {
                if (this.reloading) return;
                this.reloading = true;
                try {
                    const response = await fetch('/admin/api/reload', { method: 'POST' });
                    if (response.ok) {
                        await Promise.all([this.loadModels(), this.loadHFModels()]);
                    } else if (response.status === 401) {
                        window.location.href = '/admin';
                    } else {
                        const data = await response.json();
                        alert(data.detail || window.t('js.error.reload_failed'));
                    }
                } catch (err) {
                    console.error('Failed to reload models:', err);
                    alert(window.t('js.error.reload_failed'));
                } finally {
                    this.reloading = false;
                }
            },

            async updateModelSetting(modelId, field, value) {
                try {
                    const response = await fetch(`/admin/api/models/${encodeURIComponent(modelId)}/settings`, {
                        method: 'PUT',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ [field]: value }),
                    });

                    if (response.ok) {
                        if (field === 'is_default') {
                            if (value === true) {
                                // Exactly this model is default now; every other
                                // model's flag clears.
                                this.models.forEach(m => { m.is_default = (m.id === modelId); });
                            } else {
                                const model = this.models.find(m => m.id === modelId);
                                if (model) model.is_default = false;
                            }
                        } else if (field === 'is_pinned') {
                            const model = this.models.find(m => m.id === modelId);
                            if (model) model.pinned = value;
                        } else if (field === 'is_hidden') {
                            const model = this.models.find(m => m.id === modelId);
                            if (model) model.is_hidden = value;
                        } else if (field === 'is_favorite') {
                            const model = this.models.find(m => m.id === modelId);
                            if (model) model.is_favorite = value;
                        }
                    } else if (response.status === 401) {
                        window.location.href = '/admin';
                    } else {
                        const data = await response.json();
                        alert(this.formatApiError(data.detail) || window.t('js.error.update_model_setting_failed'));
                        await this.loadModels();
                    }
                } catch (err) {
                    console.error('Failed to update model setting:', err);
                    alert(window.t('js.error.update_model_setting_failed'));
                    await this.loadModels();
                }
            },

            async loadModel(modelId) {
                const model = this.models.find(m => m.id === modelId);
                if (model) model.is_loading = true;
                try {
                    const response = await fetch(`/admin/api/models/${encodeURIComponent(modelId)}/load`, {
                        method: 'POST',
                    });
                    if (response.ok) {
                        await this.loadModels();
                    } else if (response.status === 401) {
                        window.location.href = '/admin';
                    } else {
                        const data = await response.json();
                        alert(data.detail || window.t('js.error.load_model_failed'));
                        await this.loadModels();
                    }
                } catch (err) {
                    console.error('Failed to load model:', err);
                    alert(window.t('js.error.load_model_failed'));
                    await this.loadModels();
                }
            },

            async unloadModel(modelId) {
                try {
                    const response = await fetch(`/admin/api/models/${encodeURIComponent(modelId)}/unload`, {
                        method: 'POST',
                    });
                    if (response.ok) {
                        const data = await response.json();
                        const model = this.models.find(m => m.id === modelId);
                        if (model && data.status === 'ok') model.loaded = false;
                    } else if (response.status === 401) {
                        window.location.href = '/admin';
                    } else {
                        const data = await response.json();
                        alert(data.detail || window.t('js.error.unload_model_failed'));
                    }
                    await this.loadModels();
                } catch (err) {
                    console.error('Failed to unload model:', err);
                    alert(window.t('js.error.unload_model_failed'));
                    await this.loadModels();
                }
            },

            async abortRequest(modelId, requestId) {
                try {
                    const response = await fetch(
                        `/admin/api/models/${encodeURIComponent(modelId)}/requests/${encodeURIComponent(requestId)}/abort`,
                        { method: 'POST' },
                    );
                    if (response.status === 401) {
                        window.location.href = '/admin';
                    } else if (!response.ok && response.status !== 404) {
                        // 404 means the request finished before the click landed.
                        const data = await response.json();
                        alert(data.detail || window.t('js.error.stop_request_failed'));
                    }
                } catch (err) {
                    console.error('Failed to stop request:', err);
                    alert(window.t('js.error.stop_request_failed'));
                }
            },

            // ===== Profiles / Templates =====
            formValuesForProfile() {
                const ms = this.modelSettings;
                const out = {};
                const isDiffusion = !!ms.is_diffusion_model;

                for (const k of this.profileFields.universal.concat(this.profileFields.model_specific)) {
                    if (k === 'enable_thinking' && this.selectedModel?.thinking_forced) continue;
                    if (k === 'chat_template_kwargs' || k === 'forced_ct_kwargs') continue;  // handle below
                    if (isDiffusion && this.isDiffusionUnsupportedProfileField(k)) continue;
                    if (k === 'lora_adapter') {
                        out.lora_adapter = ms.lora_adapter || null;
                        continue;
                    }
                    // A hidden A8 toggle stays unset rather than saved.
                    if (k.startsWith('a8_prefill_') && !this.showsA8Prefill(this.selectedModel)) continue;
                    if (k === 'thinking_budget_enabled') {
                        if (ms.enableThinkingBudget) out.thinking_budget_enabled = true;
                        continue;
                    }
                    if (k === 'thinking_budget_tokens') {
                        if (ms.enableThinkingBudget && ms.thinking_budget_tokens) {
                            out.thinking_budget_tokens = Number(ms.thinking_budget_tokens);
                        }
                        continue;
                    }
                    if (k === 'index_cache_freq') {
                        if (ms.enableIndexCache) out.index_cache_freq = ms.index_cache_freq || 4;
                        continue;
                    }
                    if (k === 'max_tool_result_tokens') {
                        if (ms.enableToolResultLimit && ms.max_tool_result_tokens) {
                            out.max_tool_result_tokens = Number(ms.max_tool_result_tokens);
                        }
                        continue;
                    }
                    if (k === 'gpu_power_limit_w') {
                        if (ms.enableGpuPowerLimit && ms.gpu_power_limit_w) {
                            out.gpu_power_limit_w = Number(ms.gpu_power_limit_w);
                        }
                        continue;
                    }
                    if (k === 'guided_grammar_enabled') {
                        out.guided_grammar_enabled = !!ms.guided_grammar_enabled;
                        continue;
                    }
                    if (k === 'guided_grammar') {
                        const g = ms.guided_grammar_enabled ? (ms.guided_grammar || '').trim() : '';
                        if (g) out.guided_grammar = g;
                        continue;
                    }
                    // Standard field: omit unset values entirely — the server
                    // treats absent universal keys as "reset to default" when
                    // the profile is applied (snapshot semantics).
                    let v = ms[k];
                    if (v === undefined || v === null || v === '') continue;
                    if (typeof v === 'string' && !isNaN(Number(v))) v = Number(v);
                    out[k] = v;
                }

                // Build chat_template_kwargs and forced_ct_kwargs from ctKwargEntries
                const ctk = {};
                const forced = [];
                for (const e of (ms.ctKwargEntries || [])) {
                    if (e.type === 'enable_thinking') {
                        if (isDiffusion) continue;
                        ctk.enable_thinking = e.value === 'true';
                        if (e.force) forced.push('enable_thinking');
                    } else if (e.type === 'reasoning_effort') {
                        if (isDiffusion) continue;
                        const rawEffort = e.custom ? e.customValue : e.value;
                        const effort = this.coerceKwargValue(rawEffort);
                        if (String(effort).trim() !== '') {
                            ctk.reasoning_effort = effort;
                            if (e.force) forced.push('reasoning_effort');
                        }
                    } else if (e.type === 'custom' && e.key && e.key.trim()) {
                        if (isDiffusion && this.isDiffusionUnsupportedCtKwarg(e.key.trim())) {
                            continue;
                        }
                        ctk[e.key.trim()] = this.coerceKwargValue(e.value);
                        if (e.force) forced.push(e.key.trim());
                    }
                }
                if (Object.keys(ctk).length > 0) out.chat_template_kwargs = ctk;
                if (forced.length > 0) out.forced_ct_kwargs = forced;

                return out;
            },
            formValuesForTemplate() {
                const full = this.formValuesForProfile();
                const out = {};
                for (const k of this.profileFields.universal) {
                    if (k in full) out[k] = full[k];
                }
                return out;
            },
            computeDrift() {
                if (!this.activeProfileName) { this.profilesDrift = false; return; }
                const active = this.profiles.find(p => p.name === this.activeProfileName);
                if (!active) { this.profilesDrift = false; return; }
                const form = this.formValuesForProfile();
                for (const [k, v] of Object.entries(active.settings || {})) {
                    if (JSON.stringify(form[k]) !== JSON.stringify(v)) {
                        this.profilesDrift = true;
                        return;
                    }
                }
                this.profilesDrift = false;
            },
            matchedPreset(settings) {
                // Return the preset whose universal-field settings match the current model
                // settings exactly, otherwise null. Used by the models list to show "which
                // preset was applied" as a pill without any server-side tracking.
                if (!settings || !this.presets || this.presets.length === 0) return null;
                const universal = this.profileFields.universal || [];
                if (universal.length === 0) return null;
                const canonical = v => {
                    if (v === undefined || v === null || v === false) return null;
                    if (typeof v === 'object') {
                        return JSON.stringify(v, Object.keys(v).sort());
                    }
                    return v;
                };
                for (const p of this.presets) {
                    const ps = p.settings || {};
                    let ok = true;
                    for (const k of universal) {
                        if (canonical(ps[k]) !== canonical(settings[k])) {
                            ok = false;
                            break;
                        }
                    }
                    if (ok) return p;
                }
                return null;
            },
            profileTooltip(profile) {
                const lines = [];
                if (profile?.expose_as_model && profile.model_id) {
                    lines.push(profile.model_id);
                }
                const description = (profile?.description || '').trim();
                if (description) lines.push(description);
                return lines.join('\n');
            },
            matchingProfileTemplate(profile) {
                if (!profile?.source_template) return null;
                const template = this.templates.find(t => t.name === profile.source_template);
                if (!template) return null;
                const canonical = value => {
                    if (Array.isArray(value)) return value.map(canonical);
                    if (value && typeof value === 'object') {
                        return Object.fromEntries(Object.keys(value).sort().map(k => [k, canonical(value[k])]));
                    }
                    return value;
                };
                return JSON.stringify(canonical(profile.settings || {})) === JSON.stringify(canonical(template.settings || {}))
                    ? template : null;
            },
            get visibleModelProfiles() {
                return this.profiles.filter(p => p.expose_as_model || !this.matchingProfileTemplate(p));
            },
            get activeTemplateName() {
                if (this.profileDraft?.fromTemplate) return this.profileDraft.name;
                const profile = this.profiles.find(p => p.name === this.activeProfileName);
                return this.matchingProfileTemplate(profile)?.name || null;
            },
            async loadLoraAdapters(modelId) {
                this.loraAdapters = [];
                try {
                    const r = await fetch(`/admin/api/models/${encodeURIComponent(modelId)}/lora-adapters`);
                    if (r.ok) this.loraAdapters = (await r.json()).adapters || [];
                    else if (r.status === 401) window.location.href = '/admin';
                } catch (_) { /* network error */ }
            },
            loraAdapterOptions() {
                const current = this.modelSettings.lora_adapter;
                // A saved path outside the model folders still shows as selected.
                if (current && !this.loraAdapters.some(a => a.path === current)) {
                    return [{ id: current, path: current, problem: null }, ...this.loraAdapters];
                }
                return this.loraAdapters;
            },
            loraAdapterDisabled(a) {
                return !!a.problem && a.path !== this.modelSettings.lora_adapter;
            },
            loraAdapterLabel(a) {
                if (this.loraAdapterDisabled(a)) {
                    return [a.id, window.t('modal.model_settings.lora_adapter_unsupported')].join(' · ');
                }
                const parts = [a.id];
                if (a.rank) parts.push('r' + a.rank);
                if (a.size_formatted) parts.push(a.size_formatted);
                return parts.join(' · ');
            },
            selectedLoraAdapter() {
                const current = this.modelSettings.lora_adapter;
                return current ? this.loraAdapters.find(a => a.path === current) || null : null;
            },
            loraAdapterProblem() {
                return this.selectedLoraAdapter()?.problem || '';
            },
            async loadProfilesForModel(modelId) {
                const seq = this._applySeq;
                this.profiles = [];
                try {
                    const r = await fetch(`/admin/api/models/${encodeURIComponent(modelId)}/profiles`);
                    if (r.ok) {
                        const data = await r.json();
                        if (seq === this._applySeq) this.profiles = data.profiles || [];
                    } else if (r.status === 401) {
                        window.location.href = '/admin';
                    }
                } catch (e) {
                    console.error('Failed to load profiles:', e);
                }
            },
            async loadTemplates() {
                try {
                    const r = await fetch('/admin/api/profile-templates');
                    if (r.ok) {
                        const data = await r.json();
                        this.templates = data.templates || [];
                    } else if (r.status === 401) {
                        window.location.href = '/admin';
                    }
                } catch (e) {
                    console.error('Failed to load templates:', e);
                }
            },
            async loadProfileFields() {
                try {
                    const r = await fetch('/admin/api/profile-fields');
                    if (r.ok) {
                        const data = await r.json();
                        this.profileFields = {
                            universal: data.universal || [],
                            model_specific: data.model_specific || [],
                        };
                    } else if (r.status === 401) {
                        window.location.href = '/admin';
                    }
                } catch (e) {
                    console.error('Failed to load profile field definitions:', e);
                }
            },

            async loadPresets() {
                // Use localStorage cache if present, otherwise fall back to the bundled file.
                const cached = localStorage.getItem('omlx_preset_cache');
                if (cached) {
                    try {
                        const parsed = JSON.parse(cached);
                        this.presets = parsed.presets || [];
                        return;
                    } catch (e) { /* corrupted, fall through */ }
                }
                try {
                    const r = await fetch('/admin/static/omlx_preset.json');
                    if (r.ok) {
                        const data = await r.json();
                        this.presets = data.presets || [];
                    }
                } catch (e) {
                    console.error('Failed to load bundled presets:', e);
                }
            },

            async refreshPresets() {
                if (this.refreshingPresets) return;
                this.refreshingPresets = true;
                try {
                    const r = await fetch('/admin/api/presets/refresh', { method: 'POST' });
                    if (r.ok) {
                        const data = await r.json();
                        this.presets = data.presets || [];
                        localStorage.setItem('omlx_preset_cache', JSON.stringify(data));
                    } else if (r.status === 401) {
                        window.location.href = '/admin';
                    }
                } catch (e) {
                    console.error('Preset refresh failed:', e);
                } finally {
                    this.refreshingPresets = false;
                }
            },

            // Floating tooltip shared by preset/profile pills (position:fixed escapes
            // the scroll container's overflow clipping, unlike absolute+group-hover).
            tip: { visible: false, text: '', x: 0, y: 0 },

            showTip(el, text) {
                if (!text) return;
                // A tooltip must share the dialog's top layer to remain visible.
                const tooltip = this.$refs.floatingTooltip;
                const container = el.closest('dialog') || this.$root;
                if (tooltip.parentElement !== container) {
                    Alpine.mutateDom(() => container.appendChild(tooltip));
                }
                const rect = el.getBoundingClientRect();
                this.tip = {
                    visible: true,
                    text: text,
                    x: rect.left + rect.width / 2,
                    y: rect.bottom + 6,
                };
            },
            hideTip() {
                this.tip.visible = false;
            },

            isDiffusionModel(model) {
                const modelType = String(model?.config_model_type || '')
                    .toLowerCase()
                    .replace(/-/g, '_');
                return DIFFUSION_CONFIG_MODEL_TYPES.has(modelType);
            },

            isDiffusionUnsupportedProfileField(field) {
                return DIFFUSION_UNSUPPORTED_PROFILE_FIELDS.has(field);
            },

            isDiffusionUnsupportedCtKwarg(key) {
                return DIFFUSION_UNSUPPORTED_CT_KWARGS.has(key);
            },

            draftModelSearchText(model) {
                return [
                    model?.id,
                    model?.name,
                    model?.model_path,
                    model?.source_repo_id,
                    model?.config_model_type,
                ].filter(Boolean).join(' ').toLowerCase();
            },

            isDraftModelBaseCandidate(model) {
                if (!model || model.virtual) return false;
                if (model.id === this.selectedModel?.id) return false;
                return model.model_type === 'llm' || model.model_type === 'vlm' || !model.model_type;
            },

            isDflashDraftModel(model) {
                if (model?.is_dflash_draft) {
                    return true;
                }
                const configType = String(model?.config_model_type || '').toLowerCase();
                if (DFLASH_DRAFTER_CONFIG_MODEL_TYPES.has(configType)) {
                    return true;
                }
                // DFlash 2 checkpoints are versioned ("-DFlash2"), so allow an
                // optional numeric suffix after the "dflash" token.
                return /(^|[-_/\s])dflash[0-9]*($|[-_/\s])/i.test(this.draftModelSearchText(model));
            },

            isVlmMtpDraftModel(model) {
                const configType = String(model?.config_model_type || '').toLowerCase();
                if (configType) {
                    return VLM_MTP_DRAFTER_CONFIG_MODEL_TYPES.has(configType);
                }
                return /assistant|(^|[-_/\s])mtp($|[-_/\s])/i.test(this.draftModelSearchText(model));
            },

            isSpecPrefillDraftModel(model) {
                return !this.isDflashDraftModel(model)
                    && !this.isVlmMtpDraftModel(model);
            },

            draftModelCandidates(filterFn, { fallbackToBase = true } = {}) {
                const base = (this.models || []).filter((model) => (
                    this.isDraftModelBaseCandidate(model)
                ));
                const filtered = base.filter(filterFn);
                return (filtered.length > 0 || !fallbackToBase) ? filtered : base;
            },

            specPrefillDraftModelCandidates() {
                return this.draftModelCandidates((model) => this.isSpecPrefillDraftModel(model));
            },

            dflashDraftModelCandidates() {
                return this.draftModelCandidates((model) => this.isDflashDraftModel(model));
            },

            aneFractionOptions(current, presets) {
                const options = (presets || []).map(value => ({value,
                    label: value.toLocaleString(undefined, {style: 'percent', maximumFractionDigits: 0})}));
                if (!options.some(option => option.value === current)) {
                    options.unshift({value: current, label: current.toLocaleString(undefined,
                        {style: 'percent', maximumFractionDigits: 2})});
                }
                return options;
            },



            vlmMtpDraftModelCandidates() {
                return this.draftModelCandidates(
                    (model) => this.isVlmMtpDraftModel(model),
                    { fallbackToBase: false },
                );
            },

            // Settings that materialize as per-request logits processors,
            // which the VLM MTP decode path cannot apply (#2399). Mirrors
            // vlm_mtp_processor_conflicts() in model_settings.py; neutral
            // values (repetition 1.0, presence 0.0) do not conflict.
            // Thinking budget is exempt: it is applied on the vlm_mtp path
            // at verify time (MTPProcessingSampler).
            vlmMtpProcessorConflict() {
                const ms = this.modelSettings;
                if (!ms) return false;
                const num = (v) => (v === null || v === undefined || v === '' ? null : Number(v));
                const rep = num(ms.repetition_penalty);
                const pres = num(ms.presence_penalty);
                return (rep !== null && rep !== 1.0)
                    || (pres !== null && pres !== 0.0)
                    || !!ms.guided_grammar_enabled;
            },

            // Coerce a raw kwarg string from the panel into its JSON type:
            // 'true'/'false' -> boolean, finite numeric strings -> number.
            coerceKwargValue(v) {
                if (v === 'true') return true;
                if (v === 'false') return false;
                if (String(v).trim() !== '') {
                    const numeric = Number(v);
                    if (Number.isFinite(numeric)) return numeric;
                }
                return v;
            },

            // The admin API answers a pydantic validation error with an array
            // of {loc, msg} objects. alert() on that array prints
            // "[object Object]" and hides which field the server refused, so
            // the settings endpoints that can return one render it here.
            formatApiError(detail) {
                if (!detail) return '';
                if (Array.isArray(detail)) {
                    return detail.map(item => {
                        if (!item || typeof item !== 'object') return String(item);
                        const loc = Array.isArray(item.loc) ? item.loc : [];
                        const fields = ['body', 'query', 'path', 'header'].includes(loc[0])
                            ? loc.slice(1) : loc;
                        const path = fields.join('.');
                        const message = String(item.msg || item.message || '')
                            .replace(/^Value error, /, '');
                        const text = message || JSON.stringify(item);
                        return path ? `${path}: ${text}` : text;
                    }).filter(Boolean).join('; ');
                }
                if (typeof detail === 'object') {
                    return String(detail.message || detail.msg || JSON.stringify(detail));
                }
                return String(detail);
            },

            buildCtKwargEntries(chatTemplateKwargs, forcedCtKwargs, isDiffusion = false) {
                const ctk = chatTemplateKwargs || {};
                const forced = new Set(forcedCtKwargs || []);
                const entries = [];
                for (const [key, value] of Object.entries(ctk)) {
                    if (isDiffusion && this.isDiffusionUnsupportedCtKwarg(key)) {
                        continue;
                    }
                    if (key === 'enable_thinking') {
                        entries.push({
                            type: 'enable_thinking',
                            value: String(value),
                            force: forced.has('enable_thinking'),
                        });
                    } else if (key === 'reasoning_effort') {
                        const isPreset = typeof value === 'string'
                            && REASONING_EFFORT_PRESETS.has(value);
                        entries.push({
                            type: 'reasoning_effort',
                            value: isPreset ? value : 'low',
                            custom: !isPreset,
                            customValue: isPreset ? '' : String(value),
                            force: forced.has('reasoning_effort'),
                        });
                    } else {
                        entries.push({
                            type: 'custom',
                            key,
                            value: String(value),
                            force: forced.has(key),
                        });
                    }
                }
                return entries;
            },

            buildModelSettingsState(model, settings) {
                const s = settings || {};
                const isDiffusion = this.isDiffusionModel(model);
                const ctKwargEntries = this.buildCtKwargEntries(
                    s.chat_template_kwargs,
                    s.forced_ct_kwargs,
                    isDiffusion,
                );
                const isOcr = OCR_CONFIG_MODEL_TYPES.has(model?.config_model_type || '');
                return {
                    model_alias: s.model_alias || '',
                    additional_aliases: [...(s.additional_aliases || [])],
                    model_type_override: s.model_type_override || '',
                    max_context_window: s.max_context_window || null,
                    max_tokens: s.max_tokens || null,
                    temperature: isOcr ? 0.0 : (s.temperature ?? null),
                    top_p: s.top_p ?? null,
                    top_k: s.top_k ?? null,
                    repetition_penalty: s.repetition_penalty ?? null,
                    min_p: s.min_p ?? null,
                    presence_penalty: s.presence_penalty ?? null,
                    force_sampling: s.force_sampling || false,
                    enable_thinking: s.enable_thinking ?? null,
                    thinking_default: model?.thinking_default ?? null,
                    qwen4_ple_ssd_offload: model?.qwen4_ple_ssd_offload_forced === true
                        || s.qwen4_ple_ssd_offload === true,
                    qwen4_ple_ssd_offload_requested:
                        s.qwen4_ple_ssd_offload === true,
                    qwen4_ple_ssd_offload_supported:
                        model?.qwen4_ple_ssd_offload_supported === true,
                    qwen4_ple_ssd_offload_forced:
                        model?.qwen4_ple_ssd_offload_forced === true,
                    prefill_helper_supported: model?.prefill_helper_supported === true,
                    prefill_helper_node_id: s.prefill_helper_node_id || '',
                    prefill_helper_layers: s.prefill_helper_layers ? String(s.prefill_helper_layers) : '',
                    // Unset means on; only a saved false is off.
                    deepseek_v41_ced_prefill_enabled:
                        s.deepseek_v41_ced_prefill_enabled !== false,
                    deepseek_v41_ced_prefill_supported:
                        String(model?.config_model_type || '').toLowerCase().replaceAll('-', '_') === 'deepseek_v41',
                    activation_fp16_enabled: s.activation_fp16_enabled === true,
                    activation_fp16_supported: model?.activation_fp16_supported === true,
                    deepseek_v41_engram_ssd_offload: model?.deepseek_v41_engram_ssd_offload_forced === true
                        || s.deepseek_v41_engram_ssd_offload === true,
                    deepseek_v41_engram_ssd_offload_requested:
                        s.deepseek_v41_engram_ssd_offload === true,
                    deepseek_v41_engram_ssd_offload_supported:
                        model?.deepseek_v41_engram_ssd_offload_supported === true,
                    deepseek_v41_engram_ssd_offload_forced:
                        model?.deepseek_v41_engram_ssd_offload_forced === true,
                    hy4_engram_ssd_offload: s.hy4_engram_ssd_offload === true,
                    hy4_engram_ssd_offload_supported: model?.hy4_engram_ssd_offload_supported === true,
                    skip_vision_encoder: s.skip_vision_encoder === true,
                    enableThinkingBudget: !!(s.thinking_budget_tokens),
                    thinking_budget_tokens: s.thinking_budget_tokens || null,
                    enableGpuPowerLimit: !!(s.gpu_power_limit_w),
                    gpu_power_limit_w: s.gpu_power_limit_w || null,
                    gpu_power_limit_supported: model?.gpu_power_limit_supported === true,
                    guided_grammar_enabled: s.guided_grammar_enabled || false,
                    guided_grammar: s.guided_grammar || '',
                    enableToolResultLimit: !!(s.max_tool_result_tokens),
                    max_tool_result_tokens: s.max_tool_result_tokens || null,
                    reasoning_parser: s.reasoning_parser || '',
                    ttl_seconds: s.ttl_seconds ?? null,
                    max_concurrent_requests: s.max_concurrent_requests ?? null,
                    enableIndexCache: !!(s.index_cache_freq),
                    index_cache_freq: s.index_cache_freq || null,
                    turboquant_kv_enabled: !isDiffusion && !model?.is_paroquant
                        && (s.turboquant_kv_enabled || false),
                    turboquant_kv_scheme: isDiffusion || model?.is_paroquant
                        ? 'turboquant' : (s.turboquant_kv_scheme || 'turboquant'),
                    turboquant_kv_bits: isDiffusion || model?.is_paroquant
                        ? 4 : (s.turboquant_kv_bits || 4),
                    moe_expert_offload_enabled: !isDiffusion && model?.moe_expert_offload_supported === true && !!s.moe_expert_offload_enabled,
                    moe_expert_offload_resident_fraction: s.moe_expert_offload_resident_fraction ?? 0.25,
                    moe_expert_offload_resident_percent: Number(((s.moe_expert_offload_resident_fraction ?? 0.25) * 100).toPrecision(15)),
                    moe_expert_offload_resident_touched: false,
                    moe_offload_allows_mtp: model?.moe_offload_allows_mtp === true,
                    a8_prefill_enabled: s.a8_prefill_enabled || false,
                    a8_prefill_min_tokens: s.a8_prefill_min_tokens ?? 128,
                    qwen35_ane_prefill_enabled: s.qwen35_ane_prefill_enabled || false,
                    qwen35_ane_prefill_sequence_length: s.qwen35_ane_prefill_sequence_length || 2048,
                    qwen35_ane_prefill_tail_padding_min_tokens: s.qwen35_ane_prefill_tail_padding_min_tokens ?? 0,
                    qwen35_ane_prefill_fraction: s.qwen35_ane_prefill_fraction ?? model?.ane_prefill_default_fraction ?? 0.53,
                    qwen35_ane_prefill_fused_down: s.qwen35_ane_prefill_fused_down || false,
                    qwen35_ane_prefill_causal_pipeline: s.qwen35_ane_prefill_causal_pipeline || false,
                    qwen35_ane_prefill_attn_mlp_fraction: s.qwen35_ane_prefill_attn_mlp_fraction ?? null,
                    qwen35_ane_prefill_attn_q_gate: s.qwen35_ane_prefill_attn_q_gate || false,
                    qwen35_ane_prefill_max_layers: s.qwen35_ane_prefill_max_layers || 64,
                    qwen35_ane_prefill_dual_ane: s.qwen35_ane_prefill_dual_ane !== false,
                    qwen35_ane_prefill_gdn: s.qwen35_ane_prefill_gdn !== false,
                    qwen35_ane_prefill_gdn_fraction: s.qwen35_ane_prefill_gdn_fraction ?? 0.5,
                    qwen35_ane_prefill_gdn_max_layers: s.qwen35_ane_prefill_gdn_max_layers ?? 48,
                    qwen35_ane_prefill_cpu_enabled: s.qwen35_ane_prefill_cpu_enabled || false,
                    qwen35_ane_prefill_cpu_fraction: s.qwen35_ane_prefill_cpu_fraction ?? 0.135,
                    qwen35_ane_prefill_cpu_down_fraction: s.qwen35_ane_prefill_cpu_down_fraction ?? 0,
                    qwen35_ane_prefill_cpu_gdn_fraction: s.qwen35_ane_prefill_cpu_gdn_fraction ?? 0,
                    qwen35_ane_prefill_cpu_threads: s.qwen35_ane_prefill_cpu_threads ?? 8,
                    qwen35_ane_prefill_cpu_shared_resource: s.qwen35_ane_prefill_cpu_shared_resource !== false,
                    specprefill_enabled: s.specprefill_enabled || false,
                    specprefill_draft_model: s.specprefill_draft_model || '',
                    specprefill_keep_pct: s.specprefill_keep_pct ? String(s.specprefill_keep_pct) : '0.2',
                    specprefill_threshold: s.specprefill_threshold || null,
                    dflash_enabled: s.dflash_enabled || false,
                    dflash_draft_model: s.dflash_draft_model || '',
                    dflash_draft_quant_enabled: s.dflash_draft_quant_enabled !== false,
                    dflash_draft_quant_weight_bits: s.dflash_draft_quant_weight_bits || 4,
                    dflash_draft_quant_group_size: s.dflash_draft_quant_group_size || 64,
                    dflash_draft_window_size: s.dflash_draft_window_size ?? null,
                    dflash_block_size: s.dflash_block_size ?? null,
                    dflash_verify_mode: s.dflash_verify_mode || 'adaptive',
                    dflash_compatible: model?.dflash_compatible !== false,
                    dflash_compatibility_reason: model?.dflash_compatibility_reason || '',
                    drafter_error: model?.drafter_error || '',
                    mtp_enabled: s.mtp_enabled || false,
                    mtp_adaptive_max_depth: [3, 4, 5, 6, 7, 8].includes(s.mtp_adaptive_max_depth)
                        ? String(s.mtp_adaptive_max_depth) : '',
                    mtp_compatible: model?.mtp_compatible === true,
                    mtp_compatibility_reason: model?.mtp_compatibility_reason || '',
                    is_paroquant: model?.is_paroquant === true,
                    paroquant_reason: model?.paroquant_reason || '',
                    qwen35_ane_prefill_shared_fraction: s.qwen35_ane_prefill_shared_fraction ?? 1,
                    vlm_mtp_enabled: s.vlm_mtp_enabled || false,
                    vlm_mtp_draft_model: s.vlm_mtp_draft_model || '',
                    vlm_mtp_draft_block_size: s.vlm_mtp_draft_block_size ?? null,
                    lora_adapter: isDiffusion ? '' : (s.lora_adapter || ''),
                    loopcd_enabled: s.loopcd_enabled === true,
                    loopcd_skip_thinking: s.loopcd_skip_thinking === true,
                    ctKwargEntries,
                    is_diffusion_model: isDiffusion,
                    external_engine: s.external_engine || '',
                    external_engines: model?.external_engines || [],
                    model_format: model?.model_format || null,
                    trust_remote_code: s.trust_remote_code || false,
                    embedding_audio_enabled: s.embedding_audio_enabled || false,
                    embedding_audio_max_seconds: s.embedding_audio_max_seconds ?? null,
                    embedding_query_prompt: s.embedding_query_prompt || '',
                    embedding_document_prompt: s.embedding_document_prompt || '',
                };
            },

            moeExpertOffloadResidentInvalid() {
                const percent = Number(this.modelSettings.moe_expert_offload_resident_percent);
                return (
                    !Number.isFinite(percent)
                    || percent < MOE_EXPERT_OFFLOAD_MIN_PERCENT
                    || percent > MOE_EXPERT_OFFLOAD_MAX_PERCENT
                );
            },

            onMoeExpertOffloadResidentBlur() {
                // Preserve untouched API values outside the UI range.
                if (!this.modelSettings.moe_expert_offload_resident_touched) return;
                if (this.moeExpertOffloadResidentInvalid()) {
                    const percent = Number(this.modelSettings.moe_expert_offload_resident_percent);
                    this.modelSettings.moe_expert_offload_resident_percent = Math.min(
                        MOE_EXPERT_OFFLOAD_MAX_PERCENT,
                        Math.max(
                            MOE_EXPERT_OFFLOAD_MIN_PERCENT,
                            Number.isFinite(percent) ? percent : MOE_EXPERT_OFFLOAD_MIN_PERCENT,
                        ),
                    );
                }
                this.onMoeExpertOffloadResidentPercent();
            },

            loadMoeOffloadFit() {
                // Sized from the unsaved edits that change the estimate; refetch only when they change.
                const model = this.selectedModel;
                if (model?.moe_expert_offload_supported !== true) return;
                const payload = this.buildModelSettingsPayload(this.modelSettings);
                const params = new URLSearchParams();
                for (const key of ['mtp_enabled', 'qwen4_ple_ssd_offload', 'deepseek_v41_engram_ssd_offload']) {
                    params.set(key, String(!!payload[key]));
                }
                const url = `/admin/api/models/${encodeURIComponent(model.id)}/moe-offload-fit?${params}`;
                if (url === this.moeOffloadFitUrl) return;
                this.moeOffloadFitUrl = url;
                this.moeOffloadFit = null;
                return fetch(url).then(async resp => {
                    if (!resp.ok) return;
                    const fit = await resp.json();
                    if (this.moeOffloadFitUrl === url) this.moeOffloadFit = fit;
                }).catch(() => { /* network error */ });
            },

            moeOffloadFitText() {
                const fit = this.moeOffloadFit;
                const key = fit?.status === 'fit' ? 'moe_expert_offload_fit' : 'moe_expert_offload_no_fit';
                return window.t(`modal.model_settings.${key}`)
                    .replace('{percent}', fit?.max_percent)
                    .replace('{size}', this.formatByteCount(fit?.bytes))
                    .replace('{reserve}', this.formatByteCount(fit?.reserve_bytes));
            },

            applyMoeOffloadFit() {
                if (this.moeOffloadFit?.status !== 'fit') return;
                this.modelSettings.moe_expert_offload_resident_percent = this.moeOffloadFit.max_percent;
                this.onMoeExpertOffloadResidentPercent();
            },

            onMoeExpertOffloadResidentPercent() {
                // Defer clamping until blur so partial input remains editable.
                this.modelSettings.moe_expert_offload_resident_touched = true;
                const percent = Number(this.modelSettings.moe_expert_offload_resident_percent);
                if (!this.moeExpertOffloadResidentInvalid()) {
                    this.modelSettings.moe_expert_offload_resident_fraction = Number((percent / 100).toPrecision(15));
                }
            },

            _resetPresetApplicableFields() {
                // Reset all fields a preset can touch so switching presets does not leave
                // stale values. Intentionally does NOT touch model_alias / model_type_override
                // / is_pinned / is_default / turboquant_* / dflash_* / specprefill_* / index_cache_*.
                const ms = this.modelSettings;
                ms.temperature = null;
                ms.top_p = null;
                ms.top_k = null;
                ms.min_p = null;
                ms.repetition_penalty = null;
                ms.presence_penalty = null;
                ms.force_sampling = false;
                ms.max_context_window = null;
                ms.max_tokens = null;
                ms.reasoning_parser = null;
                ms.guided_grammar_enabled = false;
                ms.guided_grammar = '';
                ms.ttl_seconds = null;
                ms.enable_thinking = null;
                ms.enableThinkingBudget = false;
                ms.thinking_budget_tokens = null;
                ms.enableGpuPowerLimit = false;
                ms.gpu_power_limit_w = null;
                ms.enableToolResultLimit = false;
                ms.max_tool_result_tokens = null;
                ms.ctKwargEntries = [];
            },

            applyPresetToForm(preset) {
                // Reset first so previous preset's fields (e.g. presence_penalty) do not stick.
                this._resetPresetApplicableFields();
                const s = preset.settings || {};
                const ms = this.modelSettings;
                const isDiffusion = !!ms.is_diffusion_model;
                for (const k of Object.keys(s)) {
                    if (isDiffusion
                        && k !== 'chat_template_kwargs'
                        && k !== 'forced_ct_kwargs'
                        && this.isDiffusionUnsupportedProfileField(k)) {
                        continue;
                    }
                    if (k === 'thinking_budget_enabled') {
                        ms.enableThinkingBudget = !!s[k];
                    } else if (k === 'max_tool_result_tokens') {
                        ms.enableToolResultLimit = s[k] != null;
                        ms.max_tool_result_tokens = s[k] ?? null;
                    } else if (k === 'gpu_power_limit_w') {
                        // Profiles may store 0 for "off".
                        ms.enableGpuPowerLimit = s[k] > 0;
                        ms.gpu_power_limit_w = s[k] > 0 ? s[k] : null;
                    } else if (k === 'guided_grammar_enabled') {
                        ms.guided_grammar_enabled = !!s[k];
                    } else if (k === 'guided_grammar') {
                        ms.guided_grammar = s[k] || '';
                    } else if (k === 'chat_template_kwargs' || k === 'forced_ct_kwargs') {
                        ms.ctKwargEntries = this.buildCtKwargEntries(
                            s.chat_template_kwargs,
                            s.forced_ct_kwargs,
                            isDiffusion,
                        );
                    } else {
                        ms[k] = s[k];
                    }
                }
                this.activeProfileName = null;
                this.profilesDrift = false;
                this.profileDraft = null;
            },

            setScope(scope) {
                this.profileScope = scope;
                try { localStorage.setItem('omlx_profile_scope', scope); } catch (e) {}
            },

            isValidProfileName(name) {
                // Mirror of the backend rule (validate_profile_name) and the
                // Mac app's isValidSlug. api_name is the exposed model ID
                // suffix (<model>:<api_name>), so it must be a clean slug.
                return /^[a-z0-9][a-z0-9_-]{0,31}$/.test((name || '').trim());
            },
            slugifyProfileApiName(value) {
                let slug = (value || '')
                    .normalize('NFKD')
                    .replace(/[\u0300-\u036f]/g, '')
                    .toLowerCase()
                    .replace(/[^a-z0-9_-]+/g, '-')
                    .replace(/-+/g, '-')
                    .replace(/^[-_]+|[-_]+$/g, '')
                    .slice(0, 32)
                    .replace(/[-_]+$/g, '');
                return slug || 'profile';
            },
            async createProfile() {
                const modelId = this.selectedModel?.id;
                const seq = this._applySeq;
                if (!this.selectedModel) return;
                this.profileError = '';
                const displayName = (this.newProfile.display_name || '').trim();
                if (!displayName) {
                    this.profileError = window.t('js.error.name_required');
                    return;
                }
                const apiName = (this.newProfile.api_name || this.slugifyProfileApiName(displayName)).trim();
                if (!this.isValidProfileName(apiName)) {
                    this.profileError = window.t('modal.model_settings.profiles.invalid_name');
                    return;
                }
                const autoId = 'p-' + Date.now().toString(36) + '-' +
                               Math.random().toString(36).slice(2, 6);
                const body = {
                    name: autoId,
                    display_name: displayName,
                    api_name: apiName,
                    description: (this.newProfile.description || '').trim() || null,
                    settings: this.formValuesForProfile(),
                    also_save_as_template: false,
                    expose_as_model: !!this.newProfile.expose_as_model,
                };
                try {
                    const r = await fetch(
                        `/admin/api/models/${encodeURIComponent(this.selectedModel.id)}/profiles`,
                        { method: 'POST', headers: {'Content-Type': 'application/json'},
                          body: JSON.stringify(body) }
                    );
                    if (r.ok) {
                        const data = await r.json();
                        if (this.selectedModel?.id !== modelId || seq !== this._applySeq) return;
                        await this.applyProfileToForm(data.profile);
                        await this.loadProfilesForModel(this.selectedModel.id);
                        if (body.also_save_as_template) await this.loadTemplates();
                        this.showNewProfileForm = false;
                        this.newProfile = { display_name: '', api_name: '', api_name_touched: false, description: '', also_as_template: false };
                    } else if (r.status === 401) {
                        window.location.href = '/admin';
                    } else {
                        const data = await r.json().catch(() => ({}));
                        this.profileError = this.formatApiError(data.detail) || window.t('js.error.save_profile_failed');
                    }
                } catch (e) {
                    this.profileError = String(e);
                }
            },
            loadProfileToForm(profile, fromTemplate = false) {
                const settings = { ...this.selectedModel.settings };
                for (const key of this.profileFields.universal) delete settings[key];
                if ('mtp_enabled' in profile.settings) delete settings.mtp_adaptive_max_depth;
                this.modelSettings = this.buildModelSettingsState(this.selectedModel, { ...settings, ...profile.settings });
                this.activeProfileName = fromTemplate ? null : profile.name;
                this.profilesDrift = false;
                this.profileError = '';
                this.profileDraft = { name: profile.name, fromTemplate, form: JSON.stringify(this.modelSettings) };
            },
            async applyProfileToForm(profile, fromTemplate = false) {
                const modelId = this.selectedModel?.id;
                if (!modelId) return;
                const seq = ++this._applySeq;
                this.profileError = '';
                try {
                    const r = await fetch(
                        `/admin/api/models/${encodeURIComponent(modelId)}/${fromTemplate ? "profile-templates" : "profiles"}/${encodeURIComponent(profile.name)}/apply`,
                        { method: 'POST' }
                    );
                    if (seq !== this._applySeq || this.selectedModel?.id !== modelId) return;  // superseded by a newer click
                    if (r.ok) {
                        const data = await r.json();
                        if (seq !== this._applySeq || this.selectedModel?.id !== modelId) return;
                        const activeName = data.settings?.active_profile_name || profile.name;
                        const settings = {
                            ...(data.settings || {}),
                            active_profile_name: activeName,
                        };
                        this.modelSettings = this.buildModelSettingsState(
                            this.selectedModel,
                            settings,
                        );
                        if (this.selectedModel) {
                            this.selectedModel.settings = { ...settings };
                        }
                        this.activeProfileName = activeName;
                        this.profileDraft = null;
                        this.profilesDrift = false;
                        this._modelSettingsBaseline = JSON.stringify(this.modelSettings);
                        // Update the models list so the profile badge reflects the change
                        const m = this.models.find(m => m.id === modelId);
                        if (m) m.settings = { ...settings };
                        await this.loadProfilesForModel(modelId);
                        return seq === this._applySeq;
                    } else if (r.status === 401) {
                        window.location.href = '/admin';
                    } else {
                        const data = await r.json().catch(() => ({}));
                        this.profileError = data.detail || window.t('js.error.apply_profile_failed');
                    }
                } catch (e) {
                    this.profileError = String(e);
                    console.error('Failed to apply profile:', e);
                }
            },
            async applyTemplateToForm(template) {
                await this.applyProfileToForm(template, true);
            },
            async deleteProfile(name) {
                if (!this.selectedModel) return;
                try {
                    const r = await fetch(
                        `/admin/api/models/${encodeURIComponent(this.selectedModel.id)}/profiles/${encodeURIComponent(name)}`,
                        { method: 'DELETE' }
                    );
                    if (r.ok) {
                        if (this.activeProfileName === name) {
                            this.activeProfileName = null;
                            this.profileDraft = null;
                        }
                        await this.loadProfilesForModel(this.selectedModel.id);
                    } else if (r.status === 401) {
                        window.location.href = '/admin';
                    }
                } catch (e) {
                    console.error('Delete profile failed:', e);
                } finally {
                    this.profileDeleteConfirm = null;
                }
            },
            updateProfileFromEdit(p) {
                // Edit-dialog save. Internal profile name stays stable; api_name
                // is the API-visible suffix used by exposed model IDs.
                this.profileError = '';
                const displayName = (p._editDisplayName ?? p.display_name ?? p.name).trim();
                const apiName = (p._editApiName ?? p.api_name ?? p.name).trim();
                const description = (p._editDescription ?? p.description ?? '').trim();
                const exposeAsModel = !!(p._editExposeAsModel ?? p.expose_as_model);
                if (!displayName) {
                    this.profileError = window.t('js.error.name_required');
                    return;
                }
                if (!this.isValidProfileName(apiName)) {
                    this.profileError = window.t('modal.model_settings.profiles.invalid_name');
                    return;
                }
                const patch = {
                    display_name: displayName,
                    api_name: apiName,
                    description: description,
                    expose_as_model: exposeAsModel,
                };
                return this.updateProfile(p.name, patch);
            },
            async updateProfileSettingsFromForm(p) {
                const updated = await this.updateProfile(p.name, {
                    settings: this.formValuesForProfile(),
                });
                if (updated && this.activeProfileName === p.name) {
                    if (this.profileDraft) this.loadProfileToForm(updated);
                    else await this.applyProfileToForm(updated);
                }
            },
            async updateProfile(name, patch) {
                // patch: { new_name?, display_name?, api_name?, description?, expose_as_model?, settings?, also_save_as_template? }
                if (!this.selectedModel) return;
                this.profileError = '';
                try {
                    const r = await fetch(
                        `/admin/api/models/${encodeURIComponent(this.selectedModel.id)}/profiles/${encodeURIComponent(name)}`,
                        { method: 'PUT', headers: {'Content-Type':'application/json'},
                          body: JSON.stringify(patch) }
                    );
                    if (r.ok) {
                        const data = await r.json();
                        if (this.activeProfileName === name && patch.new_name) {
                            this.activeProfileName = patch.new_name;
                        }
                        await this.loadProfilesForModel(this.selectedModel.id);
                        if (patch.also_save_as_template) await this.loadTemplates();
                        this.editingProfile = null;
                        return data.profile;
                    } else if (r.status === 401) {
                        window.location.href = '/admin';
                    } else {
                        const data = await r.json().catch(() => ({}));
                        this.profileError = this.formatApiError(data.detail) || window.t('js.error.update_profile_failed');
                    }
                } catch (e) {
                    this.profileError = String(e);
                }
            },
            async createTemplate() {
                const modelId = this.selectedModel?.id;
                const seq = this._applySeq;
                this.profileError = '';
                const displayName = this.newTemplate.display_name.trim();
                if (!displayName) {
                    this.profileError = window.t('js.error.name_required');
                    return;
                }
                const autoId = 't-' + Date.now().toString(36) + '-' +
                               Math.random().toString(36).slice(2, 6);
                const body = {
                    name: autoId,
                    display_name: displayName,
                    description: this.newTemplate.description.trim() || null,
                    // Only universal fields — server will filter again defensively.
                    settings: this.formValuesForTemplate(),
                };
                try {
                    const r = await fetch('/admin/api/profile-templates', {
                        method: 'POST',
                        headers: {'Content-Type': 'application/json'},
                        body: JSON.stringify(body),
                    });
                    if (r.ok) {
                        const data = await r.json();
                        if (this.selectedModel?.id !== modelId || seq !== this._applySeq) return;
                        await this.loadTemplates();
                        await this.applyTemplateToForm(data.template);
                        this.showNewTemplateForm = false;
                        this.newTemplate = { name: '', display_name: '', description: '' };
                    } else if (r.status === 401) {
                        window.location.href = '/admin';
                    } else {
                        const data = await r.json().catch(() => ({}));
                        this.profileError = this.formatApiError(data.detail) || window.t('js.error.save_template_failed');
                    }
                } catch (e) {
                    this.profileError = String(e);
                }
            },
            async updateTemplate(name, patch) {
                this.profileError = '';
                try {
                    const r = await fetch(
                        `/admin/api/profile-templates/${encodeURIComponent(name)}`,
                        { method: 'PUT', headers: {'Content-Type':'application/json'},
                          body: JSON.stringify(patch) }
                    );
                    if (r.ok) {
                        await this.loadTemplates();
                        const active = this.profiles.find(p => p.name === this.activeProfileName);
                        if (patch.settings && active?.source_template === name) {
                            const template = this.templates.find(t => t.name === name);
                            if (template && this.profileDraft) this.loadProfileToForm(template, true);
                            else if (template) await this.applyTemplateToForm(template);
                        }
                        this.editingTemplate = null;
                    } else if (r.status === 401) {
                        window.location.href = '/admin';
                    } else {
                        const data = await r.json().catch(() => ({}));
                        this.profileError = this.formatApiError(data.detail) || window.t('js.error.update_template_failed');
                    }
                } catch (e) {
                    this.profileError = String(e);
                }
            },
            async deleteTemplate(name) {
                try {
                    const r = await fetch(
                        `/admin/api/profile-templates/${encodeURIComponent(name)}`,
                        { method: 'DELETE' }
                    );
                    if (r.ok) {
                        if (this.profileDraft?.fromTemplate && this.profileDraft.name === name) this.profileDraft = null;
                        await this.loadTemplates();
                        if (this.selectedModel) await this.loadProfilesForModel(this.selectedModel.id);
                    } else if (r.status === 401) {
                        window.location.href = '/admin';
                    }
                } catch (e) {
                    console.error('Delete template failed:', e);
                } finally {
                    this.templateDeleteConfirm = null;
                }
            },

            aneTuningForSelectedModel() {
                return !!this.selectedModel
                    && this.aneTuning.modelId === this.selectedModel.id;
            },

            aneTuningProgressPercent() {
                const current = Number(this.aneTuning.status?.current || 0);
                const total = Number(
                    this.aneTuning.status?.total || this.aneTuning.total || 0
                );
                if (total <= 0) return 0;
                return Math.max(0, Math.min(100, current / total * 100));
            },

            aneTuningRecommendationText() {
                const { applied, status } = this.aneTuning;
                const result = status?.recommendation;
                if (this.aneTuningForSelectedModel() && applied
                    && result.enabled === this.modelSettings.qwen35_ane_prefill_enabled) {
                    return result.enabled
                        ? window.t('js.ane_tune.gain').replace('{pct}', Math.round(result.speedup_percent))
                        : window.t('js.ane_tune.gpu');
                }
                return window.t(this.modelSettings.qwen35_ane_prefill_enabled
                    ? 'modal.model_settings.qwen_ane_tune_hint'
                    : 'modal.model_settings.qwen_ane_hint');
            },

            _scheduleANETuningPoll() {
                if (this._aneTuningPollTimer) {
                    clearTimeout(this._aneTuningPollTimer);
                }
                if (!this.aneTuning.running) return;
                this._aneTuningPollTimer = setTimeout(
                    () => this.pollANETuning(),
                    1000,
                );
            },

            async startANETuning() {
                if (!this.selectedModel || this.aneTuning.running || this.aneTuning.applying) return;
                const modelId = this.selectedModel.id;
                if (this._aneTuningPollTimer) {
                    clearTimeout(this._aneTuningPollTimer);
                    this._aneTuningPollTimer = null;
                }
                this.aneTuning = {
                    tuningId: null,
                    modelId,
                    running: true,
                    cancelling: false,
                    applying: false,
                    applied: false,
                    total: 0,
                    status: null,
                    error: '',
                };
                try {
                    const response = await fetch('/admin/api/bench/ane-tune/start', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({
                            model_id: modelId,
                            sequence_length: parseInt(
                                this.modelSettings.qwen35_ane_prefill_sequence_length
                            ) || 2048,
                            repeats: 2,
                            allow_cpu: this.aneTuningOverrides.allowCpu,
                            allow_cpu_gate: this.aneTuningOverrides.allowCpu
                                && this.aneTuningOverrides.allowCpuGate,
                            allow_cpu_down: this.aneTuningOverrides.allowCpu
                                && this.aneTuningOverrides.allowCpuDown,
                            allow_ane_gdn: this.aneTuningOverrides.allowAneGdn,
                            allow_cpu_gdn: this.aneTuningOverrides.allowCpu
                                && this.aneTuningOverrides.allowAneGdn
                                && this.aneTuningOverrides.allowCpuGdn,
                            allow_cpu_shared_resource: this.aneTuningOverrides.allowCpu
                                && this.aneTuningOverrides.allowCpuSharedResource,
                            allow_causal_pipeline: this.aneTuningOverrides.allowCausalPipeline
                                && this.aneTuningOverrides.allowAneGdn,
                        }),
                    });
                    const data = await response.json().catch(() => ({}));
                    if (response.status === 401) {
                        window.location.href = '/admin';
                        return;
                    }
                    if (!response.ok) {
                        throw new Error(data.detail || window.t('js.error.start_ane_tuning_failed'));
                    }
                    this.aneTuning.tuningId = data.tuning_id;
                    this.aneTuning.total = Number(data.total || 0);
                    await this.pollANETuning();
                } catch (error) {
                    this.aneTuning.running = false;
                    this.aneTuning.error = error.message || String(error);
                }
            },

            async pollANETuning() {
                const tuningId = this.aneTuning.tuningId;
                if (!tuningId || !this.aneTuning.running) return;
                try {
                    const response = await fetch(
                        `/admin/api/bench/ane-tune/${encodeURIComponent(tuningId)}/results`
                    );
                    const data = await response.json().catch(() => ({}));
                    if (response.status === 401) {
                        window.location.href = '/admin';
                        return;
                    }
                    if (!response.ok) {
                        throw new Error(data.detail || window.t('js.error.read_ane_tuning_progress_failed'));
                    }
                    if (this.aneTuning.tuningId !== tuningId || !this.aneTuning.running) return;
                    if (!data.termination_reason && data.status === 'error') {
                        data.termination_reason = data.error || data.message || window.t('js.error.ane_tuning_failed');
                    }
                    this.aneTuning.status = data;
                    this.aneTuning.total = Number(data.total || this.aneTuning.total || 0);
                    this.aneTuning.running = data.status === 'running';
                    this.aneTuning.cancelling = false;
                    if (data.status === 'completed' && data.model_id === this.aneTuning.modelId) {
                        if (data.recommendation?.processing_tps > 0) {
                            await this.applyANETuningRecommendation();
                        } else if (!data.termination_reason) {
                            this.aneTuning.error = data.message;
                        }
                    }
                    this._scheduleANETuningPoll();
                } catch (error) {
                    this.aneTuning.running = false;
                    this.aneTuning.cancelling = false;
                    this.aneTuning.error = error.message || String(error);
                }
            },

            async cancelANETuning() {
                const tuningId = this.aneTuning.tuningId;
                if (!tuningId || !this.aneTuning.running || this.aneTuning.cancelling) return;
                this.aneTuning.cancelling = true;
                try {
                    const response = await fetch(
                        `/admin/api/bench/ane-tune/${encodeURIComponent(tuningId)}/cancel`,
                        { method: 'POST' },
                    );
                    const data = await response.json().catch(() => ({}));
                    if (response.status === 401) {
                        window.location.href = '/admin';
                        return;
                    }
                    if (!response.ok) {
                        throw new Error(data.detail || window.t('js.error.cancel_ane_tuning_failed'));
                    }
                    await this.pollANETuning();
                } catch (error) {
                    this.aneTuning.cancelling = false;
                    this.aneTuning.error = error.message || String(error);
                }
            },

            async applyANETuningRecommendation() {
                const { modelId, status } = this.aneTuning;
                const recommendation = status.recommendation;
                const patch = { qwen35_ane_prefill_enabled: recommendation.enabled };
                if (recommendation.enabled) {
                    patch.a8_prefill_enabled = false;
                    patch.qwen35_ane_prefill_sequence_length = recommendation.sequence_length;
                    patch.qwen35_ane_prefill_fraction = Number(recommendation.mlp_fraction);
                    if (recommendation.backend === 'k2') {
                        patch.qwen35_ane_prefill_shared_fraction = recommendation.shared_fraction;
                    } else {
                        patch.qwen35_ane_prefill_dual_ane = recommendation.dual_ane;
                        patch.qwen35_ane_prefill_tail_padding_min_tokens = recommendation.tail_padding_min_tokens;
                        patch.qwen35_ane_prefill_fused_down = !!recommendation.fused_down;
                        patch.qwen35_ane_prefill_causal_pipeline = !!recommendation.causal_pipeline;
                        patch.qwen35_ane_prefill_attn_mlp_fraction = (
                            recommendation.causal_pipeline
                            && recommendation.attn_mlp_fraction !== null
                            && recommendation.attn_mlp_fraction !== undefined
                        )
                            ? Number(recommendation.attn_mlp_fraction)
                            : null;
                        patch.qwen35_ane_prefill_attn_q_gate = !!(
                            recommendation.causal_pipeline && recommendation.attn_q_gate
                        );
                        patch.qwen35_ane_prefill_gdn = !!recommendation.gdn_enabled;
                        if (recommendation.gdn_enabled) {
                            patch.qwen35_ane_prefill_gdn_fraction = Number(
                                recommendation.gdn_fraction
                            );
                        }
                        patch.qwen35_ane_prefill_cpu_enabled = !!recommendation.cpu_enabled;
                        patch.qwen35_ane_prefill_cpu_fraction = Number(
                            recommendation.cpu_fraction || 0
                        );
                        patch.qwen35_ane_prefill_cpu_down_fraction = Number(
                            recommendation.cpu_down_fraction || 0
                        );
                        patch.qwen35_ane_prefill_cpu_gdn_fraction = Number(
                            recommendation.cpu_gdn_fraction || 0
                        );
                        if (recommendation.cpu_threads !== null
                            && recommendation.cpu_threads !== undefined) {
                            patch.qwen35_ane_prefill_cpu_threads = Number(
                                recommendation.cpu_threads
                            );
                        }
                        if (recommendation.cpu_shared_resource !== null
                            && recommendation.cpu_shared_resource !== undefined) {
                            patch.qwen35_ane_prefill_cpu_shared_resource =
                                !!recommendation.cpu_shared_resource;
                        }
                    }
                }
                this.aneTuning.applying = true;
                this.aneTuning.error = '';
                try {
                    const response = await fetch(
                        `/admin/api/models/${encodeURIComponent(modelId)}/settings`,
                        {
                            method: 'PUT',
                            headers: { 'Content-Type': 'application/json' },
                            body: JSON.stringify(patch),
                        },
                    );
                    const data = await response.json().catch(() => ({}));
                    if (response.status === 401) {
                        window.location.href = '/admin';
                        return;
                    }
                    if (!response.ok) {
                        throw new Error(this.formatApiError(data.detail) || window.t('js.error.apply_ane_tuning_result_failed'));
                    }
                    if (this.aneTuningForSelectedModel()) {
                        Object.assign(this.modelSettings, patch);
                    }
                    const model = this.models.find(item => item.id === modelId);
                    if (model && data.settings) {
                        model.settings = { ...data.settings };
                    }
                    this.aneTuning.applied = true;
                } catch (error) {
                    this.aneTuning.error = error.message || String(error);
                } finally {
                    this.aneTuning.applying = false;
                }
            },

            async refreshOpenModelSettings() {
                if (!this.showModelSettingsModal || !this.selectedModel) return;
                const modelId = this.selectedModel.id;
                const baseline = this._modelSettingsBaseline;
                if (JSON.stringify(this.modelSettings) !== baseline) return;
                if (this.showNewProfileForm || this.showNewTemplateForm || this.editingProfile || this.editingTemplate) return;
                await this.loadModels();
                if (!this.showModelSettingsModal || this.selectedModel?.id !== modelId || this.profileDraft
                    || JSON.stringify(this.modelSettings) !== baseline) return;
                const model = this.models.find(m => m.id === modelId);
                if (model) await this.openModelSettings(model, true);
            },
            async openModelSettings(model, preservingEdits = false) {
                const baseline = JSON.stringify(this.modelSettings);
                const seq = ++this._applySeq;
                this.profileError = '';
                this.showNewProfileForm = false;
                this.showNewTemplateForm = false;
                this.editingProfile = null;
                this.editingTemplate = null;
                this.profileDeleteConfirm = null;
                this.templateDeleteConfirm = null;
                this.profileDraft = null;
                const isDiffusion = this.isDiffusionModel(model);
                this.activeProfileName = isDiffusion
                    ? null
                    : ((model.settings && model.settings.active_profile_name) || null);
                if (isDiffusion) {
                    this.profiles = [];
                    this.templates = [];
                    this.profilesDrift = false;
                } else {
                    try {
                        const saved = localStorage.getItem('omlx_profile_scope');
                        if (saved === 'preset' || saved === 'global' || saved === 'model') {
                            this.profileScope = saved;
                        }
                    } catch (e) {}
                    await Promise.all([
                        this.loadProfilesForModel(model.id),
                        this.loadTemplates(),
                        this.loadLoraAdapters(model.id),
                    ]);
                    if (this.reasoningParsers.length === 0) {
                        try {
                            const resp = await fetch('/admin/api/grammar/parsers');
                            if (resp.ok) this.reasoningParsers = await resp.json();
                            else if (resp.status === 401) window.location.href = '/admin';
                        } catch (_) { /* network error */ }
                    }
                }
                if (seq !== this._applySeq) return;
                if (preservingEdits && (!this.showModelSettingsModal
                    || this.selectedModel?.id !== model.id
                    || JSON.stringify(this.modelSettings) !== baseline)) return;
                this.selectedModel = model;
                // A fresh open re-sizes; a focus refresh keeps the current hint.
                if (!preservingEdits) this.moeOffloadFitUrl = null;
                this.modelSettings = this.buildModelSettingsState(
                    model,
                    model.settings || {},
                );
                if (isDiffusion) {
                    this.profilesDrift = false;
                } else {
                    this.computeDrift();
                }
                this._modelSettingsBaseline = JSON.stringify(this.modelSettings);
                this.showModelSettingsModal = true;
                if (!preservingEdits) this.openPrefillHelper(model);
                // Sync on the next frame: sections have no layout until the dialog opens.
                this.$nextTick(() => {
                    if (this.$refs.modelSettingsBody) this.modelSettingsOnScroll(this.$refs.modelSettingsBody);
                });
            },

            async pollPrefillLending() {
                if (this.globalSettings.server.distributed_inference_active && !document.hidden) {
                    try {
                        const resp = await fetch('/admin/api/prefill-helper/lending');
                        if (resp.ok) {
                            const data = await resp.json();
                            this.prefillLending = data.active ? data : null;
                        }
                    } catch (_) { /* network error */ }
                } else if (!this.globalSettings.server.distributed_inference_active) {
                    this.prefillLending = null;
                }
                setTimeout(() => this.pollPrefillLending(), 5000);
            },

            async stopPrefillLending() {
                try {
                    await fetch('/admin/api/prefill-helper/lending/stop', { method: 'POST' });
                } catch (_) { /* network error */ }
                this.prefillLending = null;
            },

            prefillLendingText() {
                const lending = this.prefillLending;
                if (!lending) return '';
                return window.t('dashboard.prefill_lending')
                    .replaceAll('{host}', lending.host || '?')
                    .replace('{n}', lending.layers ?? '')
                    .replace('{model}', String(lending.model || '').split('/').pop());
            },

            openPrefillHelper(model) {
                if (this._prefillHelperPollTimer) {
                    clearTimeout(this._prefillHelperPollTimer);
                    this._prefillHelperPollTimer = null;
                }
                this.prefillHelper = {
                    modelId: model.id,
                    candidates: [],
                    loading: false,
                    status: model.prefill_helper || null,
                    busy: false,
                    original: {
                        prefill_helper_node_id: model.settings?.prefill_helper_node_id || null,
                        prefill_helper_layers: model.settings?.prefill_helper_layers ?? null,
                    },
                    applied: false,
                    checked: false,
                };
                if (!model.prefill_helper_supported
                    || !this.globalSettings.server.distributed_inference_active) return;
                this.loadPrefillHelperCandidates();
                this.pollPrefillHelper();
            },

            async loadPrefillHelperCandidates() {
                const modelId = this.prefillHelper.modelId;
                this.prefillHelper.loading = true;
                try {
                    const resp = await fetch(
                        '/admin/api/prefill-helper/candidates?model_id=' + encodeURIComponent(modelId)
                    );
                    if (resp.ok && this.prefillHelper.modelId === modelId) {
                        const data = await resp.json();
                        this.prefillHelper.candidates = data.devices || [];
                    }
                } catch (_) { /* network error */ }
                if (this.prefillHelper.modelId === modelId) this.prefillHelper.loading = false;
            },

            async pollPrefillHelper() {
                const modelId = this.prefillHelper.modelId;
                if (!this.showModelSettingsModal || this.selectedModel?.id !== modelId) {
                    this._prefillHelperPollTimer = null;
                    return;
                }
                try {
                    const resp = await fetch(
                        '/admin/api/prefill-helper/models/' + encodeURIComponent(modelId)
                    );
                    if (resp.ok && this.prefillHelper.modelId === modelId) {
                        this.prefillHelper.status = await resp.json();
                        // A saved helper of an unloaded model: see whether its
                        // files are already there (nothing is copied).
                        if (this.prefillHelper.status.state === 'unloaded'
                            && this.selectedModel?.settings?.prefill_helper_node_id
                            && !this.prefillHelper.checked) {
                            this.prefillHelper.checked = true;
                            this.prefillHelperAction('check');
                        }
                    }
                } catch (_) { /* network error */ }
                this._prefillHelperPollTimer = setTimeout(() => this.pollPrefillHelper(), 2000);
            },

            async prefillHelperAction(action) {
                const modelId = this.prefillHelper.modelId;
                this.prefillHelper.busy = true;
                try {
                    const resp = await fetch(
                        '/admin/api/prefill-helper/models/' + encodeURIComponent(modelId) + '/' + action,
                        { method: 'POST' }
                    );
                    if (resp.ok && this.prefillHelper.modelId === modelId) {
                        this.prefillHelper.status = await resp.json();
                    }
                } catch (_) { /* network error */ }
                this.prefillHelper.busy = false;
            },

            prefillHelperCandidate(nodeId) {
                return this.prefillHelper.candidates.find((d) => d.node_id === nodeId) || null;
            },

            prefillHelperUsable(device) {
                return device.online && device.version_ok && device.layers_fit > 0;
            },

            prefillHelperOption(device) {
                const parts = [device.name];
                if (device.chip) parts.push(device.chip + (device.ram_gb ? ` ${device.ram_gb} GB` : ''));
                if (!device.online) {
                    parts.push(window.t('modal.model_settings.prefill_helper_offline'));
                } else if (!device.version_ok) {
                    parts.push(window.t('modal.model_settings.prefill_helper_update'));
                } else if (device.layers_fit > 0) {
                    parts.push(window.t('modal.model_settings.prefill_helper_fits')
                        .replace('{n}', device.layers_fit));
                    if (device.update_to) parts.push(window.t('modal.model_settings.prefill_helper_update'));
                } else {
                    parts.push(window.t('modal.model_settings.prefill_helper_no_memory'));
                }
                return parts.join(' · ');
            },

            prefillHelperPending() {
                const saved = this.selectedModel?.settings || {};
                const ms = this.modelSettings;
                return (saved.prefill_helper_node_id || '') !== (ms.prefill_helper_node_id || '')
                    || String(saved.prefill_helper_layers || '') !== String(ms.prefill_helper_layers || '');
            },

            // Applies the helper choice without closing the dialog, so its
            // progress and the Copy files step show here.
            async applyPrefillHelper() {
                const model = this.selectedModel;
                const ms = this.modelSettings;
                if (!model) return;
                const body = {
                    prefill_helper_node_id: ms.prefill_helper_node_id || null,
                    prefill_helper_layers: ms.prefill_helper_node_id && ms.prefill_helper_layers
                        ? parseInt(ms.prefill_helper_layers, 10)
                        : null,
                };
                this.prefillHelper.busy = true;
                try {
                    const resp = await fetch(`/admin/api/models/${encodeURIComponent(model.id)}/settings`, {
                        method: 'PUT',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify(body),
                    });
                    if (resp.ok) {
                        model.settings = { ...(model.settings || {}), ...body };
                        this.prefillHelper.applied = true;
                    } else if (resp.status === 401) {
                        window.location.href = '/admin';
                    } else {
                        const data = await resp.json().catch(() => ({}));
                        alert(typeof data.detail === 'string' ? data.detail : window.t('js.error.save_model_settings_failed'));
                    }
                } catch (_) {
                    alert(window.t('js.error.save_model_settings_failed'));
                }
                this.prefillHelper.busy = false;
            },

            // Cancel undoes an applied helper choice; Save keeps it.
            closeModelSettings() {
                this.showModelSettingsModal = false;
                const model = this.selectedModel;
                const body = this.prefillHelper.original;
                if (!this.prefillHelper.applied || !model || !body) return;
                this.prefillHelper.applied = false;
                fetch(`/admin/api/models/${encodeURIComponent(model.id)}/settings`, {
                    method: 'PUT',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(body),
                }).then((resp) => {
                    if (resp.ok) model.settings = { ...(model.settings || {}), ...body };
                }).catch(() => { /* network error */ });
            },

            prefillHelperUpdateText(device) {
                if (!device?.update_to) return '';
                return window.t('modal.model_settings.prefill_helper_update_required')
                    .replace('{version}', device.version || '?')
                    .replace('{needed}', device.update_to);
            },

            prefillHelperTakeoverText(device) {
                if (!device?.lending) return '';
                return window.t(device.searching
                    ? 'modal.model_settings.prefill_helper_waits_for_search'
                    : 'modal.model_settings.prefill_helper_takes_over')
                    .replaceAll('{name}', device.name || '')
                    .replaceAll('{host}', device.lending.host || '?')
                    .replaceAll('{model}', device.lending.model || '?');
            },

            prefillHelperLayerChoices() {
                const device = this.prefillHelperCandidate(this.modelSettings.prefill_helper_node_id);
                const most = Math.max(
                    device?.layers_fit || 0,
                    parseInt(this.modelSettings.prefill_helper_layers, 10) || 0,
                );
                return Array.from({ length: most }, (_, i) => i + 1);
            },

            prefillHelperStatusText() {
                const s = this.prefillHelper.status;
                const t = (key) => window.t('modal.model_settings.prefill_helper_state_' + key);
                if (!s) return t('unloaded');
                const name = s.name || this.prefillHelperCandidate(s.node_id)?.name || '';
                const size = (n) => this.formatSizeBytes(Number(n || 0));
                switch (s.state) {
                    case 'connecting':
                        return t('connecting').replace('{name}', name);
                    case 'starting':
                        return t('starting').replace('{name}', name).replace('{n}', s.layers ?? '');
                    case 'needs_files':
                        return t(s.prompt).replace('{name}', name).replace('{size}', size(s.bytes))
                            .replace('{left}', size(s.left))
                            .replace('{copies}', (s.delete || []).map((c) => c.name + ' (' + size(c.bytes) + ')').join(', '));
                    case 'copying': {
                        const text = t('copying').replace('{name}', name).replace('{done}', size(s.done))
                            .replace('{size}', size(s.bytes));
                        if (s.seconds_left == null) return text;
                        const left = s.seconds_left < 90
                            ? t('seconds_left').replace('{n}', s.seconds_left)
                            : t('minutes_left').replace('{n}', Math.ceil(s.seconds_left / 60));
                        return text + ' · ' + left;
                    }
                    case 'files_ready':
                        return t('files_ready').replace('{name}', name).replace('{n}', s.held ?? '')
                            + (this.prefillHelper.applied ? ' ' + t('save_keeps') : '');
                    case 'files_missing':
                        return t('files_missing').replace('{name}', name).replace('{n}', s.held ?? '')
                            .replace('{size}', size(s.bytes));
                    case 'ready':
                    case 'working': {
                        // No split beats this Mac alone over the measured link.
                        if (s.layers === 0) return t('slow_link').replace('{name}', name);
                        let text = t(s.state).replace('{name}', name).replace('{n}', s.held ?? '');
                        if (s.last_prompt) {
                            text += ' · ' + t('last_prompt')
                                .replace('{tokens}', Number(s.last_prompt.tokens).toLocaleString())
                                .replace('{seconds}', Number(s.last_prompt.seconds).toFixed(1));
                        }
                        if (s.out_of_memory) text += ' · ' + t('out_of_memory');
                        return text;
                    }
                    case 'offline':
                        return t('offline').replace('{name}', name).replace('{reason}', s.reason || '');
                    case 'stopped':
                        return s.reason ? s.reason + '.' : t('stopped');
                    case 'error':
                        return s.reason || t('error');
                    case 'unloaded':
                        return t('unloaded');
                    default:
                        return '';
                }
            },

            async importMtplxSidecar() {
                if (!this.selectedModel || this.importingMtplx) return;
                this.importingMtplx = true;
                try {
                    const response = await fetch(`/admin/api/models/${encodeURIComponent(this.selectedModel.id)}/import-mtplx`, {
                        method: 'POST',
                    });
                    const data = await response.json().catch(() => ({}));
                    if (!response.ok) {
                        alert(data.detail || window.t('js.error.mtplx_import_failed'));
                        return;
                    }
                    if (data.message) alert(data.message);
                    // Refresh so mtp_compatible flips and the toggle unlocks.
                    await this.loadModels();
                    const model = this.models.find(m => m.id === this.selectedModel.id);
                    if (model) await this.openModelSettings(model);
                } catch (e) {
                    alert(window.t('js.error.mtplx_import_failed'));
                } finally {
                    this.importingMtplx = false;
                }
            },

            // Qwen4 PLE and DeepSeek V4.1 Engram share one row; a model supports at most one.
            ssdNgramOffloadKey() {
                if (this.modelSettings.qwen4_ple_ssd_offload_supported) return 'qwen4_ple_ssd_offload';
                if (this.modelSettings.deepseek_v41_engram_ssd_offload_supported) {
                    return 'deepseek_v41_engram_ssd_offload';
                }
                if (this.modelSettings.hy4_engram_ssd_offload_supported) return 'hy4_engram_ssd_offload';
                return null;
            },

            isA8PrefillModel(model) {
                const type = String(model?.config_model_type || '').toLowerCase().replaceAll('-', '_');
                // Exact matches: only these validated families have routed-expert A8.
                return ['qwen4_exp', 'qwen4_moe', 'deepseek_v41', 'minimax_m3', 'minimax_m3_vl', 'muse_glimmer', 'mistral_large5'].includes(type)
                    || ['qwen3_5', 'qwen3_6', 'qwen3_8'].some(prefix => type.startsWith(prefix));
            },

            // The kernels need native INT8 tensor ops (M5-series or newer),
            // here or on the Prefill Accelerator Mac. A saved "on" keeps the
            // toggle so it can be turned off.
            showsA8Prefill(model) {
                return this.isA8PrefillModel(model)
                    && (model?.a8_prefill_supported === true
                        || model?.settings?.a8_prefill_enabled === true
                        || !!this.modelSettings?.prefill_helper_node_id);
            },

            validateGpuPowerLimit() {
                if (!this.modelSettings.enableGpuPowerLimit) return null;
                const watts = Number(this.modelSettings.gpu_power_limit_w);
                if (!Number.isInteger(watts) || watts < 2 || watts > 1000) {
                    return window.t('js.error.gpu_power_limit_range');
                }
                return null;
            },

            validateA8PrefillSettings() {
                if (!this.modelSettings.a8_prefill_enabled
                    || !this.showsA8Prefill(this.selectedModel)) return null;
                // Both wrap the same MLP call, so the combination silently
                // disables one of them. Caught here so the modal explains it
                // instead of surfacing the server's 400.
                if (this.modelSettings.qwen35_ane_prefill_enabled) {
                    return window.t('js.error.ane_oq_a8_conflict');
                }
                const minTokens = Number(this.modelSettings.a8_prefill_min_tokens);
                if (!Number.isInteger(minTokens) || minTokens < 1) {
                    return window.t('js.error.oq_a8_min_tokens_positive');
                }
                return null;
            },

            validateQwenAneSettings() {
                if (!this.modelSettings.qwen35_ane_prefill_enabled
                    || this.selectedModel?.ane_prefill_backend !== 'qwen') return null;

                const integer = (value, label, minimum) => {
                    if (value === '' || value === null || value === undefined) {
                        return window.t('js.error.field_required').replace('{field}', label);
                    }
                    const number = Number(value);
                    if (!Number.isInteger(number)) return window.t('js.error.field_integer').replace('{field}', label);
                    if (number < minimum) return window.t('js.error.field_min').replace('{field}', label).replace('{min}', minimum);
                    return null;
                };
                const fraction = (value, label, minimum, maximum) => {
                    if (value === '' || value === null || value === undefined) {
                        return window.t('js.error.field_required').replace('{field}', label);
                    }
                    const number = Number(value);
                    if (!Number.isFinite(number)) return window.t('js.error.field_number').replace('{field}', label);
                    if (number < minimum || number > maximum) {
                        return window.t('js.error.field_range').replace('{field}', label).replace('{min}', minimum).replace('{max}', maximum);
                    }
                    return null;
                };

                const sequenceLength = Number(this.modelSettings.qwen35_ane_prefill_sequence_length);
                let error = integer(sequenceLength, window.t('js.error.field.ane_prompt_block'), 1024);
                if (!error && sequenceLength % 64 !== 0) {
                    error = window.t('js.error.ane_prompt_block_multiple');
                }
                if (error) return error;
                error = integer(
                    this.modelSettings.qwen35_ane_prefill_tail_padding_min_tokens,
                    window.t('js.error.field.ane_tail_padding'),
                    0,
                );
                if (error) return error;
                if (Number(this.modelSettings.qwen35_ane_prefill_tail_padding_min_tokens) >= sequenceLength) {
                    return window.t('js.error.ane_tail_padding_lt_prompt_block');
                }
                const maxMlpFraction = this.modelSettings.qwen35_ane_prefill_causal_pipeline ? 1.0 : 0.90;
                error = fraction(this.modelSettings.qwen35_ane_prefill_fraction, window.t('js.error.field.mlp_ane_fraction'), 0.05, maxMlpFraction);
                if (error) return error;
                error = integer(this.modelSettings.qwen35_ane_prefill_max_layers, window.t('js.error.field.ane_mlp_layers'), 1);
                if (error) return error;

                if (this.modelSettings.qwen35_ane_prefill_cpu_enabled) {
                    error = fraction(this.modelSettings.qwen35_ane_prefill_cpu_fraction, window.t('js.error.field.cpu_mlp_fraction'), 0, 0.25);
                    if (error) return error;
                    error = fraction(this.modelSettings.qwen35_ane_prefill_cpu_down_fraction, window.t('js.error.field.cpu_mlp_down_fraction'), 0, 0.50);
                    if (error) return error;
                    error = fraction(this.modelSettings.qwen35_ane_prefill_cpu_gdn_fraction, window.t('js.error.field.cpu_gdn_fraction'), 0, 0.50);
                    if (error) return error;
                    error = integer(this.modelSettings.qwen35_ane_prefill_cpu_threads, window.t('js.error.field.cpu_workers'), 0);
                    if (error) return error;
                    if (Number(this.modelSettings.qwen35_ane_prefill_cpu_threads) > 64) {
                        return window.t('js.error.cpu_workers_range');
                    }
                    if (Number(this.modelSettings.qwen35_ane_prefill_fraction)
                        + Number(this.modelSettings.qwen35_ane_prefill_cpu_fraction) >= 1) {
                        return window.t('js.error.mlp_ane_cpu_total');
                    }
                }

                if (this.modelSettings.qwen35_ane_prefill_gdn) {
                    error = fraction(this.modelSettings.qwen35_ane_prefill_gdn_fraction, window.t('js.error.field.gdn_ane_fraction'), 0.05, 0.90);
                    if (error) return error;
                    if (this.modelSettings.qwen35_ane_prefill_cpu_enabled
                        && Number(this.modelSettings.qwen35_ane_prefill_gdn_fraction)
                        + Number(this.modelSettings.qwen35_ane_prefill_cpu_gdn_fraction) >= 1) {
                        return window.t('js.error.gdn_ane_cpu_total');
                    }
                    error = integer(this.modelSettings.qwen35_ane_prefill_gdn_max_layers, window.t('js.error.field.ane_gdn_layers'), 0);
                    if (error) return error;
                }
                return null;
            },

            buildModelSettingsPayload(ms) {
                const isDiffusion = !!ms.is_diffusion_model;
                // Build chat_template_kwargs and forced_ct_kwargs from ctKwargEntries
                const chatTemplateKwargs = {};
                const forcedCtKwargs = [];
                for (const entry of ms.ctKwargEntries) {
                    if (entry.type === 'enable_thinking') {
                        if (isDiffusion) continue;
                        chatTemplateKwargs.enable_thinking = entry.value === 'true';
                        if (entry.force) forcedCtKwargs.push('enable_thinking');
                    } else if (entry.type === 'reasoning_effort') {
                        if (isDiffusion) continue;
                        const rawEffort = entry.custom
                            ? entry.customValue
                            : entry.value;
                        const effort = this.coerceKwargValue(rawEffort);
                        if (String(effort).trim() !== '') {
                            chatTemplateKwargs.reasoning_effort = effort;
                            if (entry.force) forcedCtKwargs.push('reasoning_effort');
                        }
                    } else if (entry.type === 'custom' && entry.key && entry.key.trim()) {
                        const val = this.coerceKwargValue(entry.value);
                        const key = entry.key.trim();
                        if (isDiffusion && this.isDiffusionUnsupportedCtKwarg(key)) {
                            continue;
                        }
                        chatTemplateKwargs[key] = val;
                        if (entry.force) forcedCtKwargs.push(key);
                    }
                }
                const payload = {
                    model_alias: ms.model_alias?.trim() || null,
                    additional_aliases: ms.additional_aliases.map(alias => alias.trim()).filter(Boolean),
                    model_type_override: ms.model_type_override || null,
                    max_context_window: ms.max_context_window || null,
                    max_tokens: ms.max_tokens || null,
                    temperature: Number.isFinite(ms.temperature) ? ms.temperature : null,
                    top_p: Number.isFinite(ms.top_p) ? ms.top_p : null,
                    top_k: Number.isFinite(ms.top_k) ? ms.top_k : null,
                    repetition_penalty: Number.isFinite(ms.repetition_penalty) ? ms.repetition_penalty : null,
                    min_p: Number.isFinite(ms.min_p) ? ms.min_p : null,
                    presence_penalty: Number.isFinite(ms.presence_penalty) ? ms.presence_penalty : null,
                    force_sampling: ms.force_sampling,
                    reasoning_parser: ms.reasoning_parser || null,
                    ttl_seconds: ms.ttl_seconds || null,
                    max_concurrent_requests: ms.max_concurrent_requests || null,
                    index_cache_freq: ms.enableIndexCache
                        ? (ms.index_cache_freq || 4)
                        : 0,
                    enable_thinking: this.selectedModel?.thinking_forced ? null : ms.enable_thinking,
                    qwen4_ple_ssd_offload:
                        ms.qwen4_ple_ssd_offload_forced
                            ? !!ms.qwen4_ple_ssd_offload_requested
                            : !!ms.qwen4_ple_ssd_offload,
                    prefill_helper_node_id: ms.prefill_helper_node_id || null,
                    prefill_helper_layers: ms.prefill_helper_node_id && ms.prefill_helper_layers
                        ? parseInt(ms.prefill_helper_layers, 10)
                        : null,
                    activation_fp16_enabled: !!ms.activation_fp16_enabled,
                    deepseek_v41_engram_ssd_offload:
                        ms.deepseek_v41_engram_ssd_offload_forced
                            ? !!ms.deepseek_v41_engram_ssd_offload_requested
                            : !!ms.deepseek_v41_engram_ssd_offload,
                    hy4_engram_ssd_offload: !!ms.hy4_engram_ssd_offload,
                    thinking_budget_enabled: ms.enableThinkingBudget,
                    thinking_budget_tokens: ms.enableThinkingBudget
                        ? (ms.thinking_budget_tokens || null)
                        : 0,
                    gpu_power_limit_w: ms.enableGpuPowerLimit
                        ? (Number(ms.gpu_power_limit_w) || 0)
                        : 0,
                    guided_grammar_enabled: ms.guided_grammar_enabled,
                    guided_grammar: ms.guided_grammar_enabled
                        ? (ms.guided_grammar || null)
                        : null,
                    max_tool_result_tokens: ms.enableToolResultLimit
                        ? (ms.max_tool_result_tokens || null)
                        : 0,
                    chat_template_kwargs: Object.keys(chatTemplateKwargs).length > 0
                        ? chatTemplateKwargs : null,
                    forced_ct_kwargs: forcedCtKwargs.length > 0
                        ? forcedCtKwargs : null,
                    turboquant_kv_enabled: ms.turboquant_kv_enabled,
                    turboquant_kv_scheme: ms.turboquant_kv_scheme,
                    // Affine formats have fixed widths, also while compression is off.
                    turboquant_kv_bits: ms.turboquant_kv_scheme === 'affine8' ? 8
                        : ms.turboquant_kv_scheme === 'affine4' ? 4
                        : ms.turboquant_kv_enabled ? (parseFloat(ms.turboquant_kv_bits) || 4)
                        : 4,
                    moe_expert_offload_enabled: !isDiffusion && this.selectedModel?.moe_expert_offload_supported === true && !!ms.moe_expert_offload_enabled,
                    moe_expert_offload_resident_fraction: ms.moe_expert_offload_resident_fraction ?? 0.25,
                    qwen35_ane_prefill_enabled: !!ms.qwen35_ane_prefill_enabled,
                    // Validation only runs when the feature is enabled, so a
                    // blank numeric input must fall back to the server default
                    // instead of coercing to 0 and failing an unrelated save.
                    qwen35_ane_prefill_sequence_length: Number(ms.qwen35_ane_prefill_sequence_length) || 2048,
                    qwen35_ane_prefill_tail_padding_min_tokens: Number.isFinite(Number(ms.qwen35_ane_prefill_tail_padding_min_tokens))
                        ? Number(ms.qwen35_ane_prefill_tail_padding_min_tokens)
                        : 0,
                    qwen35_ane_prefill_fraction: Number(ms.qwen35_ane_prefill_fraction),
                    qwen35_ane_prefill_fused_down: !!ms.qwen35_ane_prefill_fused_down,
                    qwen35_ane_prefill_causal_pipeline: !!ms.qwen35_ane_prefill_causal_pipeline,
                    qwen35_ane_prefill_attn_mlp_fraction: (
                        ms.qwen35_ane_prefill_causal_pipeline
                        && ms.qwen35_ane_prefill_attn_mlp_fraction !== null
                        && ms.qwen35_ane_prefill_attn_mlp_fraction !== undefined
                    )
                        ? Number(ms.qwen35_ane_prefill_attn_mlp_fraction)
                        : null,
                    qwen35_ane_prefill_attn_q_gate: !!(
                        ms.qwen35_ane_prefill_causal_pipeline && ms.qwen35_ane_prefill_attn_q_gate
                    ),
                    qwen35_ane_prefill_max_layers: Number(ms.qwen35_ane_prefill_max_layers) || 64,
                    qwen35_ane_prefill_dual_ane: !!ms.qwen35_ane_prefill_dual_ane,
                    qwen35_ane_prefill_gdn: !!ms.qwen35_ane_prefill_gdn,
                    qwen35_ane_prefill_gdn_fraction: Number(ms.qwen35_ane_prefill_gdn_fraction) || 0.5,
                    qwen35_ane_prefill_gdn_max_layers: Number.isFinite(Number(ms.qwen35_ane_prefill_gdn_max_layers))
                        ? Number(ms.qwen35_ane_prefill_gdn_max_layers)
                        : 48,
                    qwen35_ane_prefill_cpu_enabled: !!ms.qwen35_ane_prefill_cpu_enabled,
                    qwen35_ane_prefill_cpu_fraction: Number(ms.qwen35_ane_prefill_cpu_fraction),
                    qwen35_ane_prefill_cpu_down_fraction: Number.isFinite(Number(ms.qwen35_ane_prefill_cpu_down_fraction))
                        ? Number(ms.qwen35_ane_prefill_cpu_down_fraction)
                        : 0,
                    qwen35_ane_prefill_cpu_gdn_fraction: Number.isFinite(Number(ms.qwen35_ane_prefill_cpu_gdn_fraction))
                        ? Number(ms.qwen35_ane_prefill_cpu_gdn_fraction)
                        : 0,
                    qwen35_ane_prefill_cpu_threads: Number.isFinite(Number(ms.qwen35_ane_prefill_cpu_threads))
                        ? Number(ms.qwen35_ane_prefill_cpu_threads)
                        : 8,
                    qwen35_ane_prefill_cpu_shared_resource: !!ms.qwen35_ane_prefill_cpu_shared_resource,
                    specprefill_enabled: ms.specprefill_enabled,
                    specprefill_draft_model: ms.specprefill_draft_model || null,
                    specprefill_keep_pct: ms.specprefill_enabled
                        ? parseFloat(ms.specprefill_keep_pct) || 0.2
                        : null,
                    specprefill_threshold: ms.specprefill_enabled
                        ? (ms.specprefill_threshold || null)
                        : null,
                    dflash_enabled: ms.dflash_enabled,
                    dflash_draft_model: ms.dflash_draft_model || null,
                    dflash_draft_quant_enabled: ms.dflash_enabled ? !!ms.dflash_draft_quant_enabled : null,
                    dflash_draft_quant_weight_bits: ms.dflash_enabled && ms.dflash_draft_quant_enabled
                        ? parseInt(ms.dflash_draft_quant_weight_bits)
                        : null,
                    dflash_draft_quant_group_size: ms.dflash_enabled && ms.dflash_draft_quant_enabled
                        ? parseInt(ms.dflash_draft_quant_group_size)
                        : null,
                    // Long-context tuning. Empty → oMLX default.
                    dflash_draft_window_size: ms.dflash_enabled
                        && ms.dflash_draft_window_size
                        ? parseInt(ms.dflash_draft_window_size)
                        : null,
                    dflash_block_size: ms.dflash_enabled
                        && ms.dflash_block_size
                        ? parseInt(ms.dflash_block_size)
                        : null,
                    dflash_verify_mode: ms.dflash_enabled
                        ? (ms.dflash_verify_mode || 'adaptive')
                        : null,
                    mtp_enabled: !!ms.mtp_enabled,
                    // Empty -> the model's own default ceiling.
                    mtp_adaptive_max_depth: ms.mtp_enabled && ms.mtp_adaptive_max_depth
                        ? parseInt(ms.mtp_adaptive_max_depth)
                        : null,
                    mtp_fixed_depth: null,
                    qwen35_ane_prefill_shared_fraction: Number(ms.qwen35_ane_prefill_shared_fraction),
                    vlm_mtp_enabled: !!ms.vlm_mtp_enabled,
                    vlm_mtp_draft_model: ms.vlm_mtp_enabled
                        ? (ms.vlm_mtp_draft_model || null)
                        : null,
                    vlm_mtp_draft_block_size: ms.vlm_mtp_enabled
                        && ms.vlm_mtp_draft_block_size
                        ? parseInt(ms.vlm_mtp_draft_block_size)
                        : null,
                    lora_adapter: ms.lora_adapter || null,
                    loopcd_enabled: !!ms.loopcd_enabled,
                    loopcd_skip_thinking: !!ms.loopcd_skip_thinking,
                    trust_remote_code: ms.trust_remote_code,
                    external_engine: ms.external_engine || null,
                };
                // Sent only where the toggle shows, so a hidden setting stays unset.
                if (ms.deepseek_v41_ced_prefill_supported) {
                    payload.deepseek_v41_ced_prefill_enabled = !!ms.deepseek_v41_ced_prefill_enabled;
                }
                if (this.showsA8Prefill(this.selectedModel)) {
                    payload.a8_prefill_enabled = !!ms.a8_prefill_enabled;
                    payload.a8_prefill_min_tokens = Number(ms.a8_prefill_min_tokens) || 128;
                }
                if (this.selectedModel?.skip_vision_encoder_supported) {
                    payload.skip_vision_encoder = !!ms.skip_vision_encoder;
                }
                if (isDiffusion) {
                    Object.assign(payload, {
                        top_p: null,
                        top_k: null,
                        repetition_penalty: null,
                        min_p: null,
                        presence_penalty: null,
                        force_sampling: false,
                        reasoning_parser: null,
                        index_cache_freq: 0,
                        enable_thinking: null,
                        thinking_budget_enabled: false,
                        thinking_budget_tokens: 0,
                        guided_grammar_enabled: false,
                        guided_grammar: null,
                        max_tool_result_tokens: 0,
                        turboquant_kv_enabled: false,
                        turboquant_kv_scheme: 'turboquant',
                        turboquant_kv_bits: 4,
                        qwen35_ane_prefill_enabled: false,
                        qwen35_ane_prefill_sequence_length: 2048,
                        qwen35_ane_prefill_tail_padding_min_tokens: 0,
                        qwen35_ane_prefill_fraction: 0.53,
                        qwen35_ane_prefill_fused_down: false,
                        qwen35_ane_prefill_causal_pipeline: false,
                        qwen35_ane_prefill_attn_mlp_fraction: null,
                        qwen35_ane_prefill_attn_q_gate: false,
                        qwen35_ane_prefill_max_layers: 64,
                        qwen35_ane_prefill_dual_ane: true,
                        qwen35_ane_prefill_gdn: true,
                        qwen35_ane_prefill_gdn_fraction: 0.5,
                        qwen35_ane_prefill_gdn_max_layers: 48,
                        qwen35_ane_prefill_cpu_enabled: false,
                        qwen35_ane_prefill_cpu_fraction: 0.135,
                        qwen35_ane_prefill_cpu_down_fraction: 0,
                        qwen35_ane_prefill_cpu_gdn_fraction: 0,
                        qwen35_ane_prefill_cpu_threads: 8,
                        qwen35_ane_prefill_cpu_shared_resource: true,
                        specprefill_enabled: false,
                        specprefill_draft_model: null,
                        specprefill_keep_pct: null,
                        specprefill_threshold: null,
                        external_engine: null,
                        dflash_enabled: false,
                        dflash_draft_model: null,
                        dflash_draft_quant_enabled: null,
                        dflash_draft_quant_weight_bits: null,
                        dflash_draft_quant_group_size: null,
                        dflash_draft_window_size: null,
                        dflash_block_size: null,
                        dflash_verify_mode: null,
                        mtp_enabled: false,
                        mtp_adaptive_max_depth: null,
                        mtp_fixed_depth: null,
                        vlm_mtp_enabled: false,
                        vlm_mtp_draft_model: null,
                        vlm_mtp_draft_block_size: null,
                        lora_adapter: null,
                    });
                }
                if (this.selectedModel?.embedding_audio_supported) {
                    const audioSeconds = Number(ms.embedding_audio_max_seconds);
                    Object.assign(payload, {
                        embedding_audio_enabled: !!ms.embedding_audio_enabled,
                        // Empty keeps the 30 s processor default.
                        embedding_audio_max_seconds: audioSeconds > 0 ? audioSeconds : null,
                    });
                }
                if (this.selectedModel?.model_type === 'embedding') {
                    payload.embedding_query_prompt = ms.embedding_query_prompt || null;
                    payload.embedding_document_prompt = ms.embedding_document_prompt || null;
                }
                return payload;
            },

            async saveModelSettings() {
                if (this.savingModelSettings || !this.selectedModel) return;
                if (this.aneTuningForSelectedModel()
                    && (this.aneTuning.running || this.aneTuning.applying)) return;

                const a8PrefillValidationError = this.validateA8PrefillSettings();
                if (a8PrefillValidationError) {
                    alert(a8PrefillValidationError);
                    return;
                }

                const qwenAneValidationError = this.validateQwenAneSettings();
                if (qwenAneValidationError) {
                    alert(qwenAneValidationError);
                    return;
                }

                const gpuPowerLimitError = this.validateGpuPowerLimit();
                if (gpuPowerLimitError) {
                    alert(gpuPowerLimitError);
                    return;
                }

                this.savingModelSettings = true;
                try {
                    if (this.profileDraft) {
                        const { name, fromTemplate, form } = this.profileDraft;
                        const edited = this.modelSettings;
                        if (!await this.applyProfileToForm({ name }, fromTemplate)) {
                            if (this.profileError) {
                                this.profileDraft = null;
                                alert(this.profileError);
                            }
                            return;
                        }
                        if (JSON.stringify(edited) === form) {
                            this.showModelSettingsModal = false;
                            return;
                        }
                        this.modelSettings = edited;
                        this._modelSettingsBaseline = form;
                    }
                    const payload = this.buildModelSettingsPayload(this.modelSettings);
                    if (this._modelSettingsBaseline) {
                        // Send only edited fields so a stale form does not overwrite other changes.
                        // Always send mtp_fixed_depth: null to clear a legacy fixed depth.
                        const initial = this.buildModelSettingsPayload(
                            JSON.parse(this._modelSettingsBaseline),
                        );
                        for (const key of Object.keys(payload)) {
                            if (key !== 'mtp_fixed_depth'
                                && JSON.stringify(payload[key]) === JSON.stringify(initial[key])) {
                                delete payload[key];
                            }
                        }
                    }
                    const response = await fetch(`/admin/api/models/${encodeURIComponent(this.selectedModel.id)}/settings`, {
                        method: 'PUT',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify(payload),
                    });

                    if (response.ok) {
                        // Refresh the model list to update badges
                        await this.loadModels();
                        const data = await response.json();
                        this.prefillHelper.applied = false;
                        this.showModelSettingsModal = false;
                        if (data.requires_reload) {
                            if (data.auto_reloaded) {
                                alert(window.t('js.info.model_settings_auto_reloaded'));
                            } else if (data.auto_unloaded) {
                                alert(window.t('js.info.model_settings_auto_unloaded'));
                            } else if (data.reload_deferred) {
                                alert(window.t('js.info.model_settings_reload_deferred'));
                            } else {
                                alert(window.t('js.info.model_type_reload_required'));
                            }
                        }
                    } else if (response.status === 401) {
                        window.location.href = '/admin';
                    } else {
                        const data = await response.json();
                        alert(this.formatApiError(data.detail) || window.t('js.error.save_model_settings_failed'));
                    }
                } catch (err) {
                    console.error('Failed to save model settings:', err);
                    alert(window.t('js.error.save_model_settings_failed'));
                } finally {
                    this.savingModelSettings = false;
                }
            },

            // Snapshot actions in the settings modal header. All three go
            // through server endpoints that decode, validate and persist, so
            // the form is rebuilt from the returned settings.
            openSettingsApply(mode) {
                this.settingsApply = {
                    open: true,
                    mode,
                    phase: mode === 'recipe' ? 'input' : (mode === 'reset' ? 'confirm' : 'loading'),
                    recipeText: '',
                    result: null,
                    candidates: null,
                    error: '',
                };
                if (mode === 'optimal') this.loadOptimalCandidates();
            },

            closeSettingsApply() {
                if (this.settingsApply.phase === 'loading') return;
                this.settingsApply.open = false;
            },

            async _settingsActionRequest(method, path, body) {
                if (!this.selectedModel) return null;
                const url = `/admin/api/models/${encodeURIComponent(this.selectedModel.id)}/settings/${path}`;
                const init = { method };
                if (body !== undefined) {
                    init.headers = { 'Content-Type': 'application/json' };
                    init.body = JSON.stringify(body);
                }
                this.settingsApply.phase = 'loading';
                this.settingsApply.error = '';
                try {
                    const response = await fetch(url, init);
                    if (response.status === 401) {
                        window.location.href = '/admin';
                        return null;
                    }
                    const data = await response.json().catch(() => ({}));
                    if (!response.ok) {
                        this.settingsApply.error = this.formatApiError(data.detail) || window.t('js.error.settings_apply_failed');
                        this.settingsApply.phase = 'error';
                        return null;
                    }
                    return data;
                } catch (err) {
                    console.error('Settings snapshot request failed:', err);
                    this.settingsApply.error = window.t('js.error.settings_apply_failed');
                    this.settingsApply.phase = 'error';
                    return null;
                }
            },

            async loadOptimalCandidates() {
                const data = await this._settingsActionRequest('GET', 'optimal');
                if (!data) return;
                this.settingsApply.result = data;
                if (!data.found) {
                    this.settingsApply.phase = 'none';
                    return;
                }
                this.settingsApply.candidates = data;
                this.settingsApply.phase = 'choose';
            },

            async applyOptimalCandidate(benchmarkId) {
                const data = await this._settingsActionRequest('POST', 'optimal', { benchmark_id: benchmarkId });
                if (!data) return;
                this.settingsApply.result = data;
                await this._applySettingsResponse(data);
                this.settingsApply.phase = 'done';
            },

            async runSettingsApply() {
                const mode = this.settingsApply.mode;
                const data = mode === 'recipe'
                    ? await this._settingsActionRequest('POST', 'recipe', { recipe: this.settingsApply.recipeText.trim() })
                    : await this._settingsActionRequest('POST', 'reset');
                if (!data) return;
                this.settingsApply.result = data;
                await this._applySettingsResponse(data);
                this.settingsApply.phase = 'done';
            },

            settingsApplyTitle() {
                const mode = this.settingsApply.mode;
                if (mode === 'reset') return window.t('modal.model_settings.actions.reset');
                if (mode === 'recipe') return window.t('modal.model_settings.actions.apply_title_recipe');
                return window.t('modal.model_settings.actions.apply_title_optimal');
            },

            settingsApplyLoadingText() {
                const mode = this.settingsApply.mode;
                if (mode === 'reset') return window.t('modal.model_settings.actions.loading_reset');
                if (mode === 'recipe') return window.t('modal.model_settings.actions.loading_recipe');
                return this.settingsApply.candidates
                    ? window.t('modal.model_settings.actions.loading_apply')
                    : window.t('modal.model_settings.actions.loading_optimal');
            },

            settingsApplyDoneText() {
                const mode = this.settingsApply.mode;
                const result = this.settingsApply.result;
                if (mode === 'reset') return window.t('modal.model_settings.actions.done_reset');
                if (result && result.changed === false) return window.t('modal.model_settings.actions.no_change');
                return mode === 'recipe'
                    ? window.t('modal.model_settings.actions.done_recipe')
                    : window.t('modal.model_settings.actions.done_optimal');
            },

            settingsApplyGroups() {
                const c = this.settingsApply.candidates;
                if (!c) return [];
                return [
                    { key: 'pp', label: window.t('modal.model_settings.actions.group_pp'), items: c.by_pp || [] },
                    { key: 'tg', label: window.t('modal.model_settings.actions.group_tg'), items: c.by_tg || [] },
                ].filter(g => g.items.length);
            },

            settingsApplyJson() {
                const result = this.settingsApply.result;
                return result && result.applied ? JSON.stringify(result.applied, null, 2) : '';
            },

            settingsApplyStats(item) {
                if (!item || item.pp_tps == null) return '';
                const parts = [`PP ${Number(item.pp_tps).toFixed(1)} tok/s`];
                if (item.tg_tps != null) parts.push(`TG ${Number(item.tg_tps).toFixed(1)} tok/s`);
                if (item.memory_gb != null) parts.push(`${item.memory_gb} GB`);
                if (item.quantization) parts.push(item.quantization);
                if (item.omlx_version) parts.push(`oMLX ${item.omlx_version}`);
                if (item.created_at) parts.push(String(item.created_at).slice(0, 10));
                return parts.join(' · ');
            },

            async _applySettingsResponse(data) {
                if (data.settings && this.selectedModel) {
                    this.profileDraft = null;
                    this.modelSettings = this.buildModelSettingsState(this.selectedModel, data.settings);
                    this.activeProfileName = data.settings.active_profile_name || null;
                    if (!this.modelSettings.is_diffusion_model) this.computeDrift();
                }
                await this.loadModels();
                if (this.selectedModel) {
                    const fresh = (this.models || []).find(m => m.id === this.selectedModel.id);
                    if (fresh) this.selectedModel = fresh;
                }
                if (data.requires_reload) {
                    if (data.auto_reloaded) {
                        alert(window.t('js.info.model_settings_auto_reloaded'));
                    } else if (data.auto_unloaded) {
                        alert(window.t('js.info.model_settings_auto_unloaded'));
                    } else if (data.reload_deferred) {
                        alert(window.t('js.info.model_settings_reload_deferred'));
                    } else {
                        alert(window.t('js.info.model_type_reload_required'));
                    }
                }
            },

            async loadGenerationDefaults() {
                if (!this.selectedModel) return;
                this.loadingGenDefaults = true;
                try {
                    const response = await fetch(`/admin/api/models/${encodeURIComponent(this.selectedModel.id)}/generation_config`);
                    if (response.ok) {
                        const data = await response.json();
                        // Set values from config, clear everything else to Default (null)
                        this.modelSettings.max_context_window = data.max_context_window ?? null;
                        this.modelSettings.temperature = data.temperature ?? null;
                        this.modelSettings.top_p = data.top_p ?? null;
                        this.modelSettings.top_k = data.top_k ?? null;
                        this.modelSettings.repetition_penalty = data.repetition_penalty ?? null;
                        this.modelSettings.max_tokens = null;
                        this.modelSettings.min_p = null;
                        this.modelSettings.presence_penalty = null;
                        this.modelSettings.force_sampling = false;
                        this.modelSettings.reasoning_parser = null;
                        this.modelSettings.guided_grammar_enabled = false;
                        this.modelSettings.guided_grammar = '';
                        this.modelSettings.ttl_seconds = null;
                        this.modelSettings.enableIndexCache = false;
                        this.modelSettings.index_cache_freq = 0;
                        this.modelSettings.enable_thinking = false;
                        this.modelSettings.enableThinkingBudget = false;
                        this.modelSettings.thinking_budget_tokens = 0;
                        this.modelSettings.enableGpuPowerLimit = false;
                        this.modelSettings.gpu_power_limit_w = null;
                        this.modelSettings.enableToolResultLimit = false;
                        this.modelSettings.max_tool_result_tokens = 0;
                        this.modelSettings.ctKwargEntries = [];
                        this.modelSettings.turboquant_kv_enabled = false;
                        this.modelSettings.turboquant_kv_scheme = 'turboquant';
                        this.modelSettings.turboquant_kv_bits = 4;
                        this.modelSettings.qwen35_ane_prefill_enabled = false;
                        this.modelSettings.qwen35_ane_prefill_sequence_length = 2048;
                        this.modelSettings.qwen35_ane_prefill_tail_padding_min_tokens = 0;
                        this.modelSettings.qwen35_ane_prefill_fraction = this.selectedModel?.ane_prefill_default_fraction ?? 0.53;
                        this.modelSettings.qwen35_ane_prefill_fused_down = false;
                        this.modelSettings.qwen35_ane_prefill_causal_pipeline = false;
                        this.modelSettings.qwen35_ane_prefill_attn_mlp_fraction = null;
                        this.modelSettings.qwen35_ane_prefill_attn_q_gate = false;
                        this.modelSettings.qwen35_ane_prefill_max_layers = 64;
                        this.modelSettings.qwen35_ane_prefill_dual_ane = true;
                        this.modelSettings.qwen35_ane_prefill_gdn = true;
                        this.modelSettings.qwen35_ane_prefill_gdn_fraction = 0.5;
                        this.modelSettings.qwen35_ane_prefill_gdn_max_layers = 48;
                        this.modelSettings.qwen35_ane_prefill_cpu_enabled = false;
                        this.modelSettings.qwen35_ane_prefill_cpu_fraction = 0.135;
                        this.modelSettings.qwen35_ane_prefill_cpu_down_fraction = 0;
                        this.modelSettings.qwen35_ane_prefill_cpu_gdn_fraction = 0;
                        this.modelSettings.qwen35_ane_prefill_cpu_threads = 8;
                        this.modelSettings.qwen35_ane_prefill_cpu_shared_resource = true;
                        this.modelSettings.specprefill_enabled = false;
                        this.modelSettings.specprefill_draft_model = null;
                        this.modelSettings.specprefill_keep_pct = 0.2;
                        this.modelSettings.specprefill_threshold = null;
                        this.modelSettings.dflash_enabled = false;
                        this.modelSettings.dflash_draft_model = null;
                        this.modelSettings.dflash_draft_quant_enabled = true;
                        this.modelSettings.dflash_draft_quant_weight_bits = 4;
                        this.modelSettings.dflash_draft_quant_group_size = 64;
                        this.modelSettings.dflash_draft_window_size = null;
                        this.modelSettings.dflash_block_size = null;
                        this.modelSettings.dflash_verify_mode = 'adaptive';
                        this.modelSettings.mtp_enabled = false;
                        this.modelSettings.mtp_adaptive_max_depth = '';
                        this.modelSettings.trust_remote_code = false;
                    } else if (response.status === 404) {
                        alert(window.t('js.error.no_config_defaults'));
                    } else if (response.status === 401) {
                        window.location.href = '/admin';
                    } else {
                        const data = await response.json();
                        alert(data.detail || window.t('js.error.load_generation_config_failed'));
                    }
                } catch (err) {
                    console.error('Failed to load generation config:', err);
                    alert(window.t('js.error.load_generation_config_failed'));
                } finally {
                    this.loadingGenDefaults = false;
                }
                this.activeProfileName = null;
                this.profilesDrift = false;
                this.profileDraft = null;
            },

            // Status tab functions
            // Normalizes a host string for safe URL embedding:
            //  - unwraps existing IPv6 brackets so we can re-bracket consistently
            //  - maps unspecified bind addresses (0.0.0.0, ::) to a placeholder
            //    since they are not routable from a client
            //  - maps `localhost` to 127.0.0.1 for consistency with other URLs
            //  - bracket-wraps IPv6 addresses per RFC 3986 (`http://[::1]:8000/v1`)
            formatDisplayHost(host) {
                const value = (host || '').trim();
                if (!value) return '127.0.0.1';

                const unwrapped = value.startsWith('[') && value.endsWith(']')
                    ? value.slice(1, -1)
                    : value;

                if (unwrapped === '0.0.0.0' || unwrapped === '::') return 'your-ip-address';
                if (unwrapped === 'localhost') return '127.0.0.1';
                if (unwrapped.includes(':')) return `[${unwrapped}]`;
                return unwrapped;
            },

            get displayHost() {
                const host = this.selectedAlias || this.stats.host || '127.0.0.1';
                return this.formatDisplayHost(host);
            },

            get ttlPlaceholder() {
                if (this.selectedModel?.pinned) return window.t('modal.model_settings.ttl_pinned');
                const globalTtl = this.globalSettings.idle_timeout?.idle_timeout_seconds;
                if (globalTtl) {
                    return window.t('modal.model_settings.ttl_global_fallback').replace('{seconds}', globalTtl);
                }
                return window.t('modal.model_settings.ttl_no_ttl');
            },

            async loadServerInfo() {
                try {
                    const response = await fetch('/admin/api/server-info');
                    if (response.ok) {
                        const data = await response.json();
                        const aliases = Array.isArray(data.aliases) ? data.aliases : [];
                        this.serverAliases = aliases;
                        this.installMethod = data.install_method;
                        this.naxKernelsMissing = data.nax_kernels_missing;
                        // Preserve user selection across reloads if still valid;
                        // otherwise default to the first alias when available.
                        if (this.selectedAlias && !aliases.includes(this.selectedAlias)) {
                            this.selectedAlias = '';
                        }
                        if (!this.selectedAlias && aliases.length > 0) {
                            this.selectedAlias = aliases[0];
                        }
                    } else if (response.status === 401) {
                        window.location.href = '/admin';
                    }
                } catch (err) {
                    console.error('Failed to load server info:', err);
                }
            },

            async restartServerStart() {
                if (this.restartServer.status === 'restarting'
                    || this.restartServer.status === 'waiting') {
                    return;
                }
                if (!window.confirm(window.t('settings.server.restart_confirm'))) {
                    return;
                }

                this.restartServer = {
                    status: 'restarting',
                    message: window.t('settings.server.restart_status_sending'),
                };

                let response;
                try {
                    response = await fetch('/admin/api/server/restart', { method: 'POST' });
                } catch (err) {
                    // Network errors mid-restart are expected if the server
                    // dies before sending the 202; fall through to polling.
                    this.restartServer = {
                        status: 'waiting',
                        message: window.t('settings.server.restart_status_waiting'),
                    };
                    this._restartServerPoll();
                    return;
                }

                if (response.status === 503) {
                    let msg = window.t('settings.server.restart_status_unavailable');
                    try {
                        const data = await response.json();
                        if (data && data.detail) msg = data.detail;
                    } catch (e) { /* ignore */ }
                    this.restartServer = { status: 'unsupported', message: msg };
                    return;
                }

                if (response.status === 401) {
                    window.location.href = '/admin';
                    return;
                }

                if (response.status !== 202) {
                    this.restartServer = {
                        status: 'error',
                        message: window.t('settings.server.restart_status_unexpected')
                            .replace('{status}', String(response.status)),
                    };
                    return;
                }

                this.restartServer = {
                    status: 'waiting',
                    message: window.t('settings.server.restart_status_waiting'),
                };
                this._restartServerPoll();
            },

            _restartServerPoll() {
                const deadline = Date.now() + 60000;  // 60s max wait
                let sawDownAt = 0;
                const tick = async () => {
                    if (Date.now() > deadline) {
                        this.restartServer = {
                            status: 'error',
                            message: window.t('settings.server.restart_status_timeout'),
                        };
                        return;
                    }
                    let alive = false;
                    try {
                        const r = await fetch('/health', { cache: 'no-store' });
                        alive = r.ok;
                    } catch (e) {
                        alive = false;
                    }
                    if (!alive) {
                        // First time we see it down — record it. We require a
                        // down-then-up transition before declaring success, so
                        // a fast supervisor that hasn't killed the old process
                        // yet doesn't trick us into "instant success".
                        if (!sawDownAt) sawDownAt = Date.now();
                        setTimeout(tick, 1000);
                        return;
                    }
                    // Alive again. If we never observed the down state, the
                    // restart hasn't actually fired yet — keep polling.
                    if (!sawDownAt) {
                        setTimeout(tick, 1000);
                        return;
                    }
                    this.restartServer = {
                        status: 'idle',
                        message: window.t('settings.server.restart_status_back'),
                    };
                    // Small delay so the user sees the success state, then
                    // reload to ensure all caches/sessions re-sync.
                    setTimeout(() => window.location.reload(), 500);
                };
                tick();
            },

            get llmModels() {
                return this.models.filter(m => m.model_type === 'llm' || m.model_type === 'vlm' || !m.model_type);
            },

            shellQuote(value) {
                const s = String(value ?? '');
                if (!s) return "''";
                return `'${s.replace(/'/g, `'"'"'`)}'`;
            },

            shellEnvAssign(name, value) {
                return `${name}=${this.shellQuote(value)}`;
            },

            async claudeCodeCommand() {
                const authToken = this.stats.api_key_set ? await this.fetchStoredApiKey() : '';
                return this._claudeCodeCommand(authToken);
            },

            get claudeCodeCommandDisplay() {
                return this._claudeCodeCommand(this.stats.api_key_set ? '••••••••' : '');
            },

            _claudeCodeCommand(authToken) {
                const mode = this.globalSettings.claude_code.mode;
                if (mode === 'cloud') {
                    return 'env -u ANTHROPIC_BASE_URL -u ANTHROPIC_AUTH_TOKEN -u ANTHROPIC_DEFAULT_OPUS_MODEL -u ANTHROPIC_DEFAULT_SONNET_MODEL -u ANTHROPIC_DEFAULT_HAIKU_MODEL -u API_TIMEOUT_MS -u CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC claude';
                }
                // Local mode
                const port = this.stats.port || 8000;
                const opusModel = this.globalSettings.claude_code.opus_model || 'select-a-model';
                const sonnetModel = this.globalSettings.claude_code.sonnet_model || 'select-a-model';
                const haikuModel = this.globalSettings.claude_code.haiku_model || 'select-a-model';
                const parts = [];
                parts.push(this.shellEnvAssign('ANTHROPIC_BASE_URL', `${this.stats.scheme}://${this.displayHost}:${port}`));
                if (authToken) {
                    parts.push(this.shellEnvAssign('ANTHROPIC_AUTH_TOKEN', authToken));
                }
                parts.push(this.shellEnvAssign('ANTHROPIC_DEFAULT_OPUS_MODEL', opusModel));
                parts.push(this.shellEnvAssign('ANTHROPIC_DEFAULT_SONNET_MODEL', sonnetModel));
                parts.push(this.shellEnvAssign('ANTHROPIC_DEFAULT_HAIKU_MODEL', haikuModel));
                parts.push('API_TIMEOUT_MS=3000000');
                parts.push('CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1');
                // Deny LSP: its schema joins the tools array mid-session and
                // re-prefills the whole conversation on a caching server (#2349).
                parts.push('claude --disallowedTools LSP');
                return parts.join(' ');
            },

            async fetchStoredApiKey() {
                const response = await fetch('/admin/api/auth/api-key', { method: 'POST' });
                if (response.status === 401) {
                    window.location.href = '/admin';
                    return '';
                }
                if (!response.ok) {
                    throw new Error('Failed to fetch API key');
                }
                const data = await response.json();
                return data.api_key;
            },

            async toggleShowApiKey() {
                if (this.showApiKey) {
                    this.showApiKey = false;
                    this.revealedStoredApiKey = '';
                    return;
                }
                if (!this.globalSettings.auth.api_key && this.globalSettings.auth.api_key_set) {
                    this.revealedStoredApiKey = await this.fetchStoredApiKey();
                }
                this.showApiKey = true;
            },

            get apiKeyInputDisplay() {
                return this.globalSettings.auth.api_key || (this.showApiKey ? this.revealedStoredApiKey : '');
            },

            async saveClaudeCodeSettings() {
                try {
                    const response = await fetch('/admin/api/global-settings', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({
                            claude_code_mode: this.globalSettings.claude_code.mode,
                            claude_code_opus_model: this.globalSettings.claude_code.opus_model,
                            claude_code_sonnet_model: this.globalSettings.claude_code.sonnet_model,
                            claude_code_haiku_model: this.globalSettings.claude_code.haiku_model,
                            claude_code_desktop_enabled: this.globalSettings.claude_code.desktop_enabled,
                        }),
                    });
                    if (!response.ok) {
                        console.error('Failed to save Claude Code settings');
                    }
                    // The toggle writes/restores the Claude Desktop gateway
                    // profile server-side; refresh the shown state.
                    this.fetchClaudeDesktopStatus();
                } catch (err) {
                    console.error('Failed to save Claude Code settings:', err);
                }
            },

            // ---- Dashboard block layout ----
            _dashLayoutLib() {
                return typeof DashboardLayout !== 'undefined' ? DashboardLayout : null;
            },
            get dashboardWidthClass() {
                const lib = this._dashLayoutLib();
                const width = this.dashEditing && this.dashDraft ? this.dashDraft.width : this.dashLayout?.width;
                return lib ? lib.widthClass(width) : 'max-w-7xl';
            },
            get dashWidthOptions() {
                const lib = this._dashLayoutLib();
                if (!lib) return [];
                return lib.WIDTH_IDS.map(id => ({ id, label: window.t(`status.layout.width_${id}`) }));
            },
            get dashTrayEmpty() {
                const lib = this._dashLayoutLib();
                return !!lib && this.dashPlacedIds.length >= lib.BLOCK_IDS.length;
            },
            dashPlaced(id) {
                return this.dashPlacedIds.includes(id);
            },
            get servingStatTiles() {
                const lib = this._dashLayoutLib();
                const draft = this.dashEditing ? this.dashDraft : null;
                const ids = draft
                    ? draft.servingTileOrder.filter(id => draft.servingTiles.includes(id))
                    : this.dashLayout?.serving_stats_tiles || lib?.DEFAULT_SERVING_TILES || [];
                const source = this.statsScope === 'alltime' ? this.alltimeStats : this.stats;
                return ids.map(id => {
                    const tile = SERVING_STAT_TILES[id];
                    const raw = source[tile.field] ?? 0;
                    return {
                        id,
                        label: window.t(tile.label),
                        value: tile.unit === '%' ? raw.toFixed(1) : this.formatServingCount(raw),
                        unit: tile.unit || '',
                    };
                });
            },
            get servingStatGridClass() {
                return SERVING_STAT_GRID_CLASSES[this.servingStatTiles.length] || '';
            },
            // Every tile in picker order, selected ones first.
            _dashServingTileDraft(tiles) {
                const lib = this._dashLayoutLib();
                const rest = lib.SERVING_TILE_IDS.filter(id => !tiles.includes(id));
                return { servingTileOrder: [...tiles, ...rest], servingTiles: [...tiles] };
            },
            dashTileLabel(id) {
                return window.t(SERVING_STAT_TILES[id]?.label || id);
            },
            dashTileChecked(id) {
                return !!this.dashDraft?.servingTiles.includes(id);
            },
            // At least one tile stays selected and at most SERVING_TILE_MAX.
            dashTileLocked(id) {
                const lib = this._dashLayoutLib();
                const count = this.dashDraft?.servingTiles.length || 0;
                return this.dashTileChecked(id) ? count <= 1 : count >= lib.SERVING_TILE_MAX;
            },
            toggleDashTile(id) {
                if (!this.dashEditing || !this.dashDraft || this.dashTileLocked(id)) return;
                const tiles = this.dashDraft.servingTiles;
                this.dashDraft.servingTiles = tiles.includes(id)
                    ? tiles.filter(t => t !== id)
                    : [...tiles, id];
            },
            dashTileDragStart(id, event) {
                this.dashTileDragId = id;
                const transfer = event.dataTransfer;
                if (!transfer) return;
                transfer.effectAllowed = 'move';
                transfer.setData('text/plain', id);  // Firefox starts no drag without data.
                const row = event.target.closest('li');
                if (row) transfer.setDragImage(row, 12, row.offsetHeight / 2);
            },
            // Reorders live while the pointer passes rows, like SortableJS.
            dashTileDragOver(id) {
                const dragId = this.dashTileDragId;
                const order = this.dashDraft?.servingTileOrder;
                if (!dragId || dragId === id || !order) return;
                const next = order.filter(t => t !== dragId);
                next.splice(order.indexOf(id), 0, dragId);
                this.dashDraft.servingTileOrder = next;
            },
            dashTileDragEnd() {
                this.dashTileDragId = null;
            },
            _dashBlockEl(id) {
                return this.$refs.dashGrid?.querySelector(`.dash-block[data-block="${id}"]`) || null;
            },
            // Creates the grid the first time the status tab is visible; GridStack
            // needs a measurable width. Later calls only refit block heights.
            ensureDashboardGrid() {
                const lib = this._dashLayoutLib();
                if (!lib || typeof GridStack === 'undefined' || this.mainTab !== 'status') return;
                if (dashGrid) {
                    this.refitDashboardBlocks();
                    return;
                }
                const el = this.$refs.dashGrid;
                if (!el || !el.offsetWidth) return;
                dashGrid = GridStack.init({
                    column: lib.COLUMNS,
                    cellHeight: 8,
                    margin: 12,
                    sizeToContent: true,
                    float: false,
                    animate: true,
                    minRow: 1,
                    disableDrag: true,
                    disableResize: true,
                    acceptWidgets: '.dash-tray-pill',
                    draggable: { handle: '.dash-block-handle', appendTo: 'body' },
                    resizable: { handles: 'e, w, se' },
                    columnOpts: {
                        columnMax: lib.COLUMNS,
                        breakpointForWindow: true,
                        breakpoints: [{ w: 752, c: 1, layout: 'list' }],
                    },
                }, el);
                dashGrid.on('dropped', (event, previous, node) => this._onDashTrayDrop(node));
                dashGrid.on('dragstop resizestop', () => this.refitDashboardBlocks());
                GridStack.setupDragIn('.dash-tray-pill', { appendTo: 'body', helper: 'clone' });
                if (typeof ResizeObserver !== 'undefined') {
                    dashObserver = new ResizeObserver(() => this.refitDashboardBlocks());
                    el.querySelectorAll('.dash-block-body').forEach(body => dashObserver.observe(body));
                }
                const narrow = window.matchMedia('(max-width: 751.98px)');
                const syncNarrow = () => {
                    this.dashEditAvailable = !narrow.matches;
                    if (narrow.matches && this.dashEditing) this.cancelDashboardEdit();
                };
                narrow.addEventListener('change', syncNarrow);
                syncNarrow();
                this.applyDashboardLayout(this.dashLayout || lib.defaultLayout());
            },
            // Block heights follow their content (stats polling, x-show toggles).
            // GridStack measures the item's current box, which is still mid-transition
            // right after a move or resize, so run a second pass once it settles.
            refitDashboardBlocks() {
                if (!dashGrid || this.mainTab !== 'status') return;
                const run = () => {
                    if (!dashGrid || !this.$refs.dashGrid?.offsetWidth) return;
                    dashGrid.getGridItems().forEach(item => dashGrid.resizeToContent(item));
                };
                if (!dashRefitFrame) {
                    dashRefitFrame = requestAnimationFrame(() => {
                        dashRefitFrame = null;
                        run();
                    });
                }
                clearTimeout(dashRefitTimer);
                dashRefitTimer = setTimeout(run, 400);
            },
            _dashPark(el) {
                dashGrid.removeWidget(el, false, false);
                el.classList.add('dash-block-parked');
            },
            _dashPlace(id, pos) {
                const lib = this._dashLayoutLib();
                const el = this._dashBlockEl(id);
                if (!el || el.gridstackNode) return null;
                el.classList.remove('dash-block-parked');
                dashGrid.makeWidget(el, { id, x: pos.x, y: pos.y, w: pos.w, h: 1, minW: lib.MIN_W });
                dashGrid.resizeToContent(el);
                if (!this.dashPlacedIds.includes(id)) this.dashPlacedIds = [...this.dashPlacedIds, id];
                return el;
            },
            applyDashboardLayout(layout) {
                const lib = this._dashLayoutLib();
                if (!dashGrid || !lib) return;
                layout = lib.normalizeLayout(layout);
                // No transition while rebuilding: the first content measurement of a
                // freshly placed item must see its final box, not an animating one.
                dashGrid.setAnimation(false);
                dashGrid.getGridItems().forEach(item => this._dashPark(item));
                this.dashPlacedIds = [];
                // Heights come from content, so saved y values only encode order. Pack
                // each block under the tallest block already occupying its columns;
                // a later block inserted at an occupied row would push earlier ones down.
                const bottoms = new Array(lib.COLUMNS).fill(0);
                [...layout.blocks]
                    .sort((a, b) => a.y - b.y || a.x - b.x)
                    .forEach(block => {
                        const y = Math.max(...bottoms.slice(block.x, block.x + block.w));
                        const el = this._dashPlace(block.id, { x: block.x, y, w: block.w });
                        const h = el?.gridstackNode?.h || 1;
                        for (let c = block.x; c < block.x + block.w; c++) bottoms[c] = y + h;
                    });
                dashGrid.setAnimation(true);
                this.refitDashboardBlocks();
            },
            collectDashboardLayout() {
                const lib = this._dashLayoutLib();
                const blocks = dashGrid.save(false).map(n => ({ id: n.id, x: n.x, y: n.y, w: n.w }));
                const draft = this.dashDraft;
                const serving_stats_tiles = draft?.servingTileOrder.filter(id => draft.servingTiles.includes(id));
                return lib.normalizeLayout({ version: 1, width: draft?.width, blocks, serving_stats_tiles });
            },
            _onDashTrayDrop(node) {
                const lib = this._dashLayoutLib();
                if (!dashGrid || !lib || !node?.el) return;
                const id = node.el.dataset.block;
                const pos = { x: node.x, y: node.y, w: node.w };
                // The dropped element is GridStack's clone of the tray pill.
                dashGrid.removeWidget(node.el, true, false);
                if (!lib.BLOCK_IDS.includes(id) || !this.dashEditing) return;
                this._dashPlace(id, pos);
                this.refitDashboardBlocks();
            },
            dashRemoveBlock(id) {
                const el = this._dashBlockEl(id);
                if (!dashGrid || !this.dashEditing || !el?.gridstackNode) return;
                this._dashPark(el);
                this.dashPlacedIds = this.dashPlacedIds.filter(placed => placed !== id);
                dashGrid.compact();
            },
            _dashAfterLayoutChange() {
                this.$nextTick(() => {
                    dashGrid?.onResize();
                    this.refitDashboardBlocks();
                });
            },
            startDashboardEdit() {
                if (!dashGrid || !this.dashLayout || !this.dashEditAvailable || this.dashEditing) return;
                this.dashDraft = {
                    width: this.dashLayout.width,
                    ...this._dashServingTileDraft(this.dashLayout.serving_stats_tiles),
                };
                this.dashSaveError = '';
                this.dashTilePickerOpen = false;
                this.dashEditing = true;
                dashGrid.enable();
                this._dashAfterLayoutChange();
            },
            cancelDashboardEdit() {
                if (!this.dashEditing) return;
                this.dashEditing = false;
                this.dashDraft = null;
                this.dashSaveError = '';
                this.dashTilePickerOpen = false;
                if (dashGrid) {
                    dashGrid.disable();
                    this.applyDashboardLayout(this.dashLayout);
                }
                this._dashAfterLayoutChange();
            },
            resetDashboardLayout() {
                const lib = this._dashLayoutLib();
                if (!this.dashEditing || !lib) return;
                this.dashDraft.width = 'default';
                Object.assign(this.dashDraft, this._dashServingTileDraft(lib.DEFAULT_SERVING_TILES));
                this.applyDashboardLayout(lib.defaultLayout());
                this._dashAfterLayoutChange();
            },
            setDashboardWidth(width) {
                const lib = this._dashLayoutLib();
                if (!this.dashEditing || !lib || !lib.WIDTH_IDS.includes(width)) return;
                this.dashDraft.width = width;
                this._dashAfterLayoutChange();
            },
            async saveDashboardLayout() {
                if (!dashGrid || !this.dashEditing || this.dashSaving) return;
                const layout = this.collectDashboardLayout();
                this.dashSaving = true;
                this.dashSaveError = '';
                try {
                    const response = await fetch('/admin/api/global-settings', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ ui_dashboard_layout: layout }),
                    });
                    if (!response.ok) throw new Error(`HTTP ${response.status}`);
                    this.dashLayout = layout;
                    this.globalSettings.ui.dashboard_layout = layout;
                    this.dashEditing = false;
                    this.dashDraft = null;
                    this.dashTilePickerOpen = false;
                    dashGrid.disable();
                    this._dashAfterLayoutChange();
                } catch (err) {
                    console.error('Failed to save dashboard layout:', err);
                    this.dashSaveError = window.t('status.layout.save_failed');
                } finally {
                    this.dashSaving = false;
                }
            },

            async fetchClaudeDesktopStatus() {
                try {
                    const response = await fetch('/admin/api/claude-desktop/status');
                    if (!response.ok) return;
                    const data = await response.json();
                    this.claudeDesktop.configured = !!data.configured;
                } catch (err) {
                    console.error('Failed to fetch Claude Desktop status:', err);
                }
            },

            async reapplyClaudeDesktopConfig() {
                this.claudeDesktop.working = true;
                this.claudeDesktop.message = '';
                try {
                    const enabled = !!this.globalSettings.claude_code.desktop_enabled;
                    const endpoint = enabled
                        ? '/admin/api/claude-desktop/configure'
                        : '/admin/api/claude-desktop/restore';
                    const response = await fetch(endpoint, {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({}),
                    });
                    if (!response.ok) {
                        console.error('Failed to apply Claude Desktop configuration');
                        return;
                    }
                    const data = await response.json();
                    this.claudeDesktop.configured = !!data.configured;
                } catch (err) {
                    console.error('Failed to apply Claude Desktop configuration:', err);
                } finally {
                    this.claudeDesktop.working = false;
                }
            },

            async restoreClaudeDesktopConfig() {
                if (this.claudeDesktop.working) return;
                this.claudeDesktop.working = true;
                this.claudeDesktop.message = '';
                try {
                    const response = await fetch('/admin/api/claude-desktop/restore', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({}),
                    });
                    if (!response.ok) {
                        this.claudeDesktop.message = window.t('status.claude_code.desktop_restore_error');
                        return;
                    }
                    const data = await response.json();
                    this.claudeDesktop.configured = !!data.configured;
                    this.globalSettings.claude_code.desktop_enabled = false;
                    await this.saveClaudeCodeSettings();
                    this.claudeDesktop.configured = !!data.configured;
                    this.claudeDesktop.message = window.t('status.claude_code.desktop_restore_success');
                } catch (err) {
                    console.error('Failed to restore Claude Desktop configuration:', err);
                    this.claudeDesktop.message = window.t('status.claude_code.desktop_restore_error');
                } finally {
                    this.claudeDesktop.working = false;
                }
            },

            _launchCmd(tool) {
                const raw = this.stats.cli_prefix || 'omlx';
                const cli = raw === 'omlx' ? raw : this.shellQuote(raw);
                return `${cli} launch ${tool}`;
            },

            get claudeCommand() {
                return this._launchCmd('claude');
            },

            get claudeDesktopCommand() {
                return this._launchCmd('claude_desktop');
            },

            get codexCommand() {
                return this._launchCmd('codex');
            },

            get codexAppCommand() {
                return this._launchCmd('codex_app');
            },

            get copilotCommand() {
                return this._launchCmd('copilot');
            },

            get opencodeCommand() {
                return this._launchCmd('opencode');
            },

            get openclawCommand() {
                const profile = this.globalSettings.integrations.openclaw_tools_profile || 'coding';
                return `${this._launchCmd('openclaw')} --tools-profile ${profile}`;
            },

            get hermesCommand() {
                return this._launchCmd('hermes');
            },

            get piCommand() {
                return this._launchCmd('pi');
            },

            get ompCommand() {
                return this._launchCmd('omp');
            },

            get vibeCommand() {
                const model = this.globalSettings.integrations.vibe_model;
                const command = this._launchCmd('vibe');
                return model ? `${command} --model ${this.shellQuote(model)}` : command;
            },

            get dshCommand() {
                return this._launchCmd('dsh');
            },

            get markitdownOcrModelMissing() {
                const id = this.globalSettings.integrations.markitdown_pdf_processing_engine;
                return id !== 'markitdown' && !(this.models || []).some(model => model.id === id);
            },

            get markitdownOcrModels() {
                return (this.models || []).filter((model) => {
                    const configType = String(model.config_model_type || '').toLowerCase();
                    return configType.includes('ocr');
                });
            },

            async saveIntegrationSettings() {
                try {
                    const response = await fetch('/admin/api/global-settings', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({
                            integrations_copilot_model: this.globalSettings.integrations.copilot_model,
                            integrations_codex_model: this.globalSettings.integrations.codex_model,
                            integrations_opencode_model: this.globalSettings.integrations.opencode_model,
                            integrations_openclaw_model: this.globalSettings.integrations.openclaw_model,
                            integrations_hermes_model: this.globalSettings.integrations.hermes_model,
                            integrations_pi_model: this.globalSettings.integrations.pi_model,
                            integrations_omp_model: this.globalSettings.integrations.omp_model,
                            integrations_vibe_model: this.globalSettings.integrations.vibe_model,
                            integrations_dsh_model: this.globalSettings.integrations.dsh_model,
                            integrations_openclaw_tools_profile: this.globalSettings.integrations.openclaw_tools_profile,
                            markitdown_enabled: this.globalSettings.integrations.markitdown_enabled,
                            markitdown_expose_model: this.globalSettings.integrations.markitdown_expose_model,
                            markitdown_max_file_size_mb: this.globalSettings.integrations.markitdown_max_file_size_mb,
                            markitdown_max_files_per_request: this.globalSettings.integrations.markitdown_max_files_per_request,
                            markitdown_pdf_processing_engine: this.globalSettings.integrations.markitdown_pdf_processing_engine,
                            macos_say_enabled: this.globalSettings.integrations.macos_say_enabled,
                            web_search_provider: this.globalSettings.integrations.web_search_provider,
                            web_search_brave_api_key: this.globalSettings.integrations.web_search_brave_api_key,
                            web_search_searxng_url: this.globalSettings.integrations.web_search_searxng_url,
                            web_search_ddgs_backends: this.globalSettings.integrations.web_search_ddgs_backends,
                            web_search_max_results: this.globalSettings.integrations.web_search_max_results,
                            web_search_content_mode: this.globalSettings.integrations.web_search_content_mode,
                            web_search_content_truncate: this.globalSettings.integrations.web_search_content_truncate,
                            web_search_content_max_chars: this.globalSettings.integrations.web_search_content_max_chars,
                            splash_path: this.globalSettings.integrations.splash_path,
                            splash_kv_format: this.globalSettings.integrations.splash_kv_format,
                            splash_activations: this.globalSettings.integrations.splash_activations,
                            splash_max_memory_gb: this.globalSettings.integrations.splash_max_memory_gb,
                            splash_ssd_cache_gb: this.globalSettings.integrations.splash_ssd_cache_gb,
                            splash_sparse_kv_memory_gb: this.globalSettings.integrations.splash_sparse_kv_memory_gb,
                            splash_ane_prefill: this.globalSettings.integrations.splash_ane_prefill,
                            splash_max_concurrent_requests: this.globalSettings.integrations.splash_max_concurrent_requests,
                            splash_strict_thinking: this.globalSettings.integrations.splash_strict_thinking,
                            splash_exact_cached_states: this.globalSettings.integrations.splash_exact_cached_states,
                        }),
                    });
                    if (!response.ok) {
                        const data = await response.json().catch(() => ({}));
                        console.error('Failed to save integration settings');
                        return data.detail || window.t('settings.integrations.save_failed');
                    }
                } catch (err) {
                    console.error('Failed to save integration settings:', err);
                    return String(err);
                }
                return '';
            },

            // Number inputs where an empty field means "automatic".
            optionalNumber(value) {
                return value === '' || value === null || value === undefined ? null : Number(value);
            },

            // The first external engine that can serve the model, or ''.
            firstUsableExternalEngine() {
                const usable = (this.modelSettings.external_engines || []).find(e => e.compatible);
                return usable ? usable.id : '';
            },

            isGgufModel() {
                return this.modelSettings.model_format === 'gguf';
            },

            // A GGUF runs on an external engine even when its settings pick none.
            effectiveExternalEngine() {
                if (this.modelSettings.external_engine) return this.modelSettings.external_engine;
                if (!this.isGgufModel()) return '';
                return this.firstUsableExternalEngine() || this.modelSettings.external_engines?.[0]?.id || '';
            },

            externalEngineDraftRepo() {
                const engines = this.modelSettings.external_engines || [];
                const engine = engines.find(e => e.id === this.effectiveExternalEngine()) || engines[0];
                return engine && !engine.compatible ? engine.draft_repo || '' : '';
            },

            async downloadEngineDraft() {
                const repoId = this.externalEngineDraftRepo();
                if (!repoId) return;
                try {
                    const response = await fetch('/admin/api/hf/download', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ repo_id: repoId }),
                    });
                    const data = await response.json().catch(() => ({}));
                    if (!response.ok) {
                        alert(data.detail || window.t('js.error.start_download_failed'));
                        return;
                    }
                    alert(window.t('js.success.download_started').replace('{repo_id}', repoId));
                    await this.loadHFTasks();
                    this.startHFRefresh();
                } catch (err) {
                    alert(window.t('js.error.hf_connect_failed'));
                }
            },

            externalEngineReason() {
                const engines = this.modelSettings.external_engines || [];
                const selected = engines.find(e => e.id === this.effectiveExternalEngine());
                if (selected) return selected.compatible ? '' : selected.reason;
                if (engines.some(e => e.compatible)) return '';
                return engines.map(e => engines.length > 1 ? `${e.label}: ${e.reason}` : e.reason).join('\n');
            },

            externalEngineNote() {
                const engines = this.modelSettings.external_engines || [];
                const selected = engines.find(e => e.id === this.effectiveExternalEngine());
                return selected?.compatible ? (selected.note || '') : '';
            },

            // Saves a Splash size in GB; empty means automatic. A value the
            // server would reject is put back so later saves keep working.
            async saveSplashSize(field, input, minimum) {
                const previous = this.globalSettings.integrations[field];
                const value = this.optionalNumber(input.value);
                let error = '';
                if (value !== null && !(value >= minimum)) {
                    error = window.t('settings.integrations.splash.invalid_size');
                } else {
                    this.globalSettings.integrations[field] = value;
                    error = await this.saveIntegrationSettings();
                }
                if (error) {
                    this.globalSettings.integrations[field] = previous;
                    input.value = previous ?? '';
                }
                this.splashOptionsError = error;
            },

            editSplashPath() {
                const splash = this.globalSettings.external_engines.splash;
                this.splashPath.draft = this.globalSettings.integrations.splash_path || splash.path || '';
                this.splashPath.error = '';
                this.splashPath.editing = true;
            },

            async applySplashPath(path) {
                this.splashPath.saving = true;
                this.splashPath.error = '';
                const previous = this.globalSettings.integrations.splash_path;
                this.globalSettings.integrations.splash_path = (path || '').trim() || null;
                const error = await this.saveIntegrationSettings();
                if (error) {
                    this.globalSettings.integrations.splash_path = previous;
                    this.splashPath.error = error;
                } else {
                    this.splashPath.editing = false;
                    await this.loadGlobalSettings();
                    this.loadModels();
                }
                this.splashPath.saving = false;
            },

            get transformersStatus() {
                return this.globalSettings.external_engines.transformers;
            },

            torchRuntimeText() {
                const engine = this.transformersStatus;
                const runtime = engine.runtime;
                const size = (bytes) => this.formatSizeBytes(bytes);
                if (engine.torch_version && !runtime.active) {
                    return window.t('settings.integrations.transformers.runtime_system').replace('{version}', engine.torch_version);
                }
                if (runtime.state === 'installing') {
                    return window.t('settings.integrations.transformers.runtime_downloading')
                        .replace('{done}', size(runtime.downloaded_bytes)).replace('{total}', size(runtime.download_bytes));
                }
                if (runtime.state === 'installed') {
                    return window.t('settings.integrations.transformers.runtime_installed')
                        .replace('{version}', runtime.version).replace('{size}', size(runtime.size_bytes));
                }
                return window.t('settings.integrations.transformers.runtime_hint')
                    .replace('{version}', runtime.version).replace('{size}', size(runtime.download_bytes));
            },

            async transformersRuntimeRequest(method, path) {
                this.transformersError = '';
                try {
                    const response = await fetch('/admin/api/transformers-runtime' + path, { method });
                    const data = await response.json().catch(() => ({}));
                    if (!response.ok) {
                        this.transformersError = data.detail || window.t('settings.integrations.save_failed');
                        return;
                    }
                    this.globalSettings.external_engines.transformers = data;
                } catch (err) {
                    this.transformersError = String(err);
                }
            },

            get latestTransformers() {
                return this.transformersStatus.latest;
            },

            latestTransformersText() {
                const latest = this.latestTransformers;
                const key = (name) => window.t('settings.integrations.transformers.' + name);
                if (latest.state === 'installing') {
                    if (latest.download_bytes && latest.downloaded_bytes >= latest.download_bytes) return key('latest_checking');
                    return key('runtime_downloading')
                        .replace('{done}', this.formatSizeBytes(latest.downloaded_bytes)).replace('{total}', this.formatSizeBytes(latest.download_bytes));
                }
                const parts = [key('latest_bundled').replace('{version}', latest.bundled_version)];
                if (latest.version) parts.push(key('latest_downloaded').replace('{version}', latest.version));
                if (this.latestTransformersPypi?.version) parts.push(key('latest_pypi').replace('{version}', this.latestTransformersPypi.version));
                return parts.join(' · ');
            },

            async loadLatestTransformersPypi() {
                if (this.latestTransformersPypi) return;
                this.latestTransformersPypi = { version: '', newer: false, error: '' };
                try {
                    const response = await fetch('/admin/api/transformers-runtime/latest/pypi');
                    const data = await response.json().catch(() => ({}));
                    this.latestTransformersPypi = response.ok ? data : { version: '', newer: false, error: data.detail || window.t('settings.integrations.save_failed') };
                } catch (err) {
                    this.latestTransformersPypi = { version: '', newer: false, error: String(err) };
                }
            },

            async removeLatestTransformers() {
                const latest = this.latestTransformers;
                const message = window.t('settings.integrations.transformers.latest_remove_confirm')
                    .replace('{version}', latest.version).replace('{size}', this.formatSizeBytes(latest.size_bytes));
                if (!window.confirm(message)) return;
                await this.transformersRuntimeRequest('DELETE', '/latest');
                await this.loadGlobalSettings();
            },

            async pollTransformersStatus() {
                if (this.transformersPolling) return;
                this.transformersPolling = true;
                while (this.transformersStatus.runtime.state === 'installing' || this.latestTransformers.state === 'installing') {
                    await new Promise(resolve => setTimeout(resolve, 1000));
                    await this.transformersRuntimeRequest('GET', '');
                }
                this.transformersPolling = false;
            },

            async removeTorchRuntime() {
                const size = this.formatSizeBytes(this.transformersStatus.runtime.size_bytes);
                if (!window.confirm(window.t('settings.integrations.transformers.remove_confirm').replace('{size}', size))) return;
                await this.transformersRuntimeRequest('DELETE', '');
                await this.loadGlobalSettings();
                this.loadModels();
            },

            async toggleTransformersSetting(key) {
                const enabled = !this.globalSettings.integrations[key];
                let error = '';
                try {
                    const response = await fetch('/admin/api/global-settings', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ [key]: enabled }),
                    });
                    if (response.ok) {
                        this.globalSettings.integrations[key] = enabled;
                    } else {
                        error = (await response.json().catch(() => ({}))).detail || window.t('settings.integrations.save_failed');
                    }
                } catch (err) {
                    error = String(err);
                }
                await this.transformersRuntimeRequest('GET', '');
                this.transformersError = error;
                this.loadModels();
            },

            ddgsBackendChecked(name) {
                return (this.globalSettings.integrations.web_search_ddgs_backends || '')
                    .split(',').map(s => s.trim()).filter(Boolean).includes(name);
            },

            toggleDdgsBackend(name) {
                const current = (this.globalSettings.integrations.web_search_ddgs_backends || '')
                    .split(',').map(s => s.trim()).filter(Boolean);
                const next = current.includes(name)
                    ? current.filter(b => b !== name)
                    : [...current, name];
                this.globalSettings.integrations.web_search_ddgs_backends = next.join(',');
                this.saveIntegrationSettings();
            },

            async testWebSearch() {
                if (this.webSearchTest.running) return;
                this.webSearchTest = { running: true, ok: null, message: '' };
                try {
                    const response = await fetch('/admin/api/web-search/test', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({
                            provider: this.globalSettings.integrations.web_search_provider,
                            brave_api_key: this.globalSettings.integrations.web_search_brave_api_key || '',
                            searxng_url: this.globalSettings.integrations.web_search_searxng_url || '',
                            ddgs_backends: this.globalSettings.integrations.web_search_ddgs_backends || '',
                            max_results: this.globalSettings.integrations.web_search_max_results,
                        }),
                    });
                    const payload = await response.json();
                    if (payload.ok) {
                        this.webSearchTest = {
                            running: false,
                            ok: true,
                            message: window.t('settings.integrations.websearch.test_success')
                                .replace('{count}', (payload.results || []).length),
                        };
                    } else {
                        const message = payload.error?.message
                            || window.t('settings.integrations.websearch.test_failed');
                        this.webSearchTest = { running: false, ok: false, message };
                    }
                } catch (err) {
                    this.webSearchTest = {
                        running: false,
                        ok: false,
                        message: window.t('settings.integrations.websearch.test_failed'),
                    };
                }
            },

            async saveLanguage(lang) {
                try {
                    const response = await fetch('/admin/api/global-settings', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ ui_language: lang })
                    });
                    if (response.ok) {
                        location.reload();
                    } else {
                        console.error('Failed to save language');
                    }
                } catch (e) {
                    console.error('Failed to save language:', e);
                }
            },

            async loadStats(includeAlltime = true) {
                try {
                    const params = new URLSearchParams();
                    if (this.selectedStatsModel) {
                        params.set('model', this.selectedStatsModel);
                    }
                    const url = '/admin/api/stats' + (params.toString() ? '?' + params : '');
                    const response = await fetch(url);
                    if (response.ok) {
                        const data = await response.json();
                        this.stats = { ...this.stats, ...data };
                        this.recordThroughputSample();
                    } else if (response.status === 401) {
                        window.location.href = '/admin';
                    }

                    if (!includeAlltime) {
                        return;
                    }

                    // Load all-time stats
                    const alltimeParams = new URLSearchParams({ scope: 'alltime' });
                    if (this.selectedStatsModel) {
                        alltimeParams.set('model', this.selectedStatsModel);
                    }
                    const alltimeUrl = '/admin/api/stats?' + alltimeParams;
                    const alltimeResponse = await fetch(alltimeUrl);
                    if (alltimeResponse.ok) {
                        const alltimeData = await alltimeResponse.json();
                        this.alltimeStats = { ...this.alltimeStats, ...alltimeData };
                    }
                } catch (err) {
                    console.error('Failed to load stats:', err);
                }
            },

            recordThroughputSample() {
                const now = Date.now();
                let gen = 0;
                let prefill = 0;
                for (const m of (this.stats.active_models?.models || [])) {
                    for (const g of (m.generating || [])) gen += g.tokens_per_second || 0;
                    for (const p of (m.prefilling || [])) prefill += p.speed || 0;
                }
                const buf = this._throughputSamples || (this._throughputSamples = []);
                if (gen > 0 || prefill > 0) buf.push({ t: now, gen, prefill });
                const cutoff = now - this.throughputWindowMs;
                while (buf.length && buf[0].t < cutoff) buf.shift();
                const avg = (key) => {
                    const xs = buf.filter(x => x[key] > 0);
                    return xs.length ? xs.reduce((a, x) => a + x[key], 0) / xs.length : 0;
                };
                this.avgGenTps = avg('gen');
                this.avgPrefillTps = avg('prefill');
            },

            async clearStats() {
                try {
                    await fetch('/admin/api/stats/clear', { method: 'POST' });
                    this.showClearStatsConfirm = false;
                    await this.loadStats();
                } catch (err) {
                    console.error('Failed to clear stats:', err);
                    this.showClearStatsConfirm = false;
                }
            },

            async clearAlltimeStats() {
                try {
                    await fetch('/admin/api/stats/clear-alltime', { method: 'POST' });
                    this.showClearAlltimeConfirm = false;
                    await this.loadStats();
                } catch (err) {
                    console.error('Failed to clear all-time stats:', err);
                    this.showClearAlltimeConfirm = false;
                }
            },

            async clearSsdCache() {
                try {
                    const resp = await fetch('/admin/api/ssd-cache/clear', { method: 'POST' });
                    if (!resp.ok) {
                        const data = await resp.json();
                        throw new Error(data.detail || window.t('js.error.clear_ssd_cache_failed'));
                    }
                    this.showClearSsdCacheConfirm = false;
                    await this.loadStats();
                } catch (err) {
                    console.error('Failed to clear SSD cache:', err);
                    alert(err.message || window.t('js.error.clear_ssd_cache_failed'));
                    this.showClearSsdCacheConfirm = false;
                }
            },

            async clearHotCache() {
                try {
                    const resp = await fetch('/admin/api/hot-cache/clear', { method: 'POST' });
                    if (!resp.ok) console.error('Hot cache clear failed:', resp.status);
                    this.showClearHotCacheConfirm = false;
                    await this.loadStats();
                } catch (err) {
                    console.error('Failed to clear hot cache:', err);
                    this.showClearHotCacheConfirm = false;
                }
            },

            startStatsRefresh() {
                this.stopStatsRefresh();
                this.loadStats();
                this._statsRefreshTimer = setInterval(() => {
                    this.loadStats(false);
                }, 500);
            },

            stopStatsRefresh() {
                if (this._statsRefreshTimer) {
                    clearInterval(this._statsRefreshTimer);
                    this._statsRefreshTimer = null;
                }
            },

            formatNumber(num) {
                const compact = window.omlxCount?.eastAsian?.(num);
                if (compact != null) return compact;
                if (num >= 1000000000) return (num / 1000000000).toFixed(1) + 'B';
                if (num >= 10000000) return (num / 1000000).toFixed(1) + 'M';
                return num.toLocaleString();
            },

            setStatsNumberScale(value) {
                this.statsNumberScale = value;
                window.omlxCount?.setScale?.(value);
            },

            formatServingCount(value) {
                if (this.statsNumberScale === 'exact') {
                    return window.omlxCount.exact(value);
                }
                return this.formatNumber(value);
            },

            cacheObsCumulative(stats, selectedModel) {
                const entries = stats.runtime_cache?.models || [];
                if (entries.length === 0) return {};

                if (selectedModel) {
                    const entry = entries.find(m => m.id === selectedModel);
                    return entry?.cache_rates?.cumulative || {};
                }

                const sumKeys = ['prefix_hits', 'prefix_misses', 'evictions', 'ssd_hot_hits', 'ssd_disk_loads', 'ssd_saves', 'hot_cache_evictions', 'hot_cache_promotions'];
                let agg = {};

                for (const m of entries) {
                    const c = m.cache_rates?.cumulative;
                    if (!c || Object.keys(c).length === 0) continue;
                    for (const k of sumKeys) {
                        agg[k] = (agg[k] || 0) + (c[k] || 0);
                    }
                }

                const ph = agg.prefix_hits || 0;
                const pm = agg.prefix_misses || 0;
                const sh = agg.ssd_hot_hits || 0;
                const sd = agg.ssd_disk_loads || 0;
                agg.prefix_hit_rate = (ph + pm) > 0 ? ph / (ph + pm) : 0;
                agg.ssd_hot_rate = (sh + sd) > 0 ? sh / (sh + sd) : 0;

                return agg;
            },

            formatSizeBytes(bytes) {
                if (bytes >= 1024 * 1024 * 1024) return (bytes / (1024 * 1024 * 1024)).toFixed(1) + ' GB';
                if (bytes >= 1024 * 1024) return (bytes / (1024 * 1024)).toFixed(0) + ' MB';
                return '0';
            },

            formatByteCount(bytes) {
                if (bytes == null || !Number.isFinite(bytes)) return '';
                if (bytes >= 1024 * 1024 * 1024) return (bytes / (1024 * 1024 * 1024)).toFixed(1) + ' GB';
                if (bytes >= 1024 * 1024) return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
                if (bytes >= 1024) return (bytes / 1024).toFixed(1) + ' KB';
                return Math.max(0, Math.round(bytes)) + ' B';
            },

            formatTokenCount(n) {
                const compact = window.omlxCount?.eastAsian?.(n);
                if (compact != null) return compact;
                if (n >= 1000000) return (n / 1000000).toFixed(1) + 'M';
                if (n >= 1000) return (n / 1000).toFixed(1) + 'k';
                return String(n);
            },

            formatDurationShort(seconds) {
                if (seconds == null || !Number.isFinite(seconds)) return '—';
                if (seconds < 1) return seconds.toFixed(1) + 's';
                const rounded = Math.round(seconds);
                if (rounded < 60) return rounded + 's';
                const minutes = Math.floor(rounded / 60);
                const rem = rounded % 60;
                if (minutes < 60) return minutes + 'm ' + rem + 's';
                const hours = Math.floor(minutes / 60);
                return hours + 'h ' + (minutes % 60) + 'm';
            },

            formatActivityAge(seconds) {
                if (seconds == null || !Number.isFinite(seconds)) return '';
                return window.t('status.active_models.last_token_ago').replace('{age}', this.formatDurationShort(seconds));
            },

            formatActivityMetadata(activity) {
                const parts = [];
                if (activity.input_count != null) parts.push(activity.input_count + ' inputs');
                if (activity.document_count != null) parts.push(activity.document_count + ' docs');
                if (activity.token_count != null) parts.push(this.formatTokenCount(activity.token_count) + ' tok');
                if (activity.text_length != null) parts.push(activity.text_length + ' chars');
                if (activity.chunk_count != null) parts.push(activity.chunk_count + ' chunks');
                if (activity.output_bytes != null) parts.push(this.formatByteCount(activity.output_bytes));
                if (activity.file_size_bytes != null && activity.file_size_bytes > 0) parts.push(this.formatByteCount(activity.file_size_bytes));
                return parts.join(' · ');
            },

            activityDotClass(seconds) {
                if (seconds == null || !Number.isFinite(seconds)) return 'bg-green-400 animate-pulse';
                if (seconds < 15) return 'bg-green-400 animate-pulse';
                if (seconds < 30) return 'bg-amber-400 animate-pulse';
                return 'bg-red-400';
            },

            get runtimeHotCachePercent() {
                const rc = this.stats.runtime_cache;
                if (!rc || !rc.hot_cache_max_bytes) return 0;
                return Math.min(100, (rc.hot_cache_size_bytes / rc.hot_cache_max_bytes) * 100);
            },

            get runtimeSsdCachePercent() {
                const rc = this.stats.runtime_cache;
                if (!rc || !rc.disk_max_bytes) return 0;
                return Math.min(100, (rc.total_size_bytes / rc.disk_max_bytes) * 100);
            },

            get activeModelsPressurePercent() {
                const mp = this.stats.active_models?.memory_pressure;
                if (!mp || !mp.hard_bytes) return 0;
                return Math.min(100, (mp.current_bytes / mp.hard_bytes) * 100);
            },

            get activeModelsSoftPercent() {
                const mp = this.stats.active_models?.memory_pressure;
                if (!mp || !mp.hard_bytes || !mp.soft_bytes) return 0;
                return Math.min(100, (mp.soft_bytes / mp.hard_bytes) * 100);
            },

            get activeModelsPressureBarColor() {
                const pct = this.activeModelsPressurePercent;
                if (pct >= 90) return 'var(--danger)';
                // custom_theme.js sets --meter-high/--meter-mid only for custom status roles.
                if (pct >= 80) return 'var(--meter-high, rgb(var(--palette-orange-500)))';
                if (pct >= 70) return 'var(--warning)';
                if (pct >= 60) return 'var(--meter-mid, rgb(var(--palette-yellow-400)))';
                return 'var(--success)';
            },

            get activeModelsPressureBarStyle() {
                return `width: ${this.activeModelsPressurePercent}%; height: 100%; display: block; background-color: ${this.activeModelsPressureBarColor};`;
            },

            get activeModelsSoftMarkerStyle() {
                return `left: ${this.activeModelsSoftPercent}%; width: 1px; background-color: rgb(var(--palette-neutral-700) / 0.6);`;
            },

            formatUptime(seconds) {
                if (seconds == null || !Number.isFinite(seconds)) return '';
                const total = Math.floor(seconds);
                const days = Math.floor(total / 86400);
                const hours = Math.floor((total % 86400) / 3600);
                const minutes = Math.floor((total % 3600) / 60);
                if (days > 0) return `${days}d ${hours}h`;
                if (hours > 0) return `${hours}h ${minutes}m`;
                return `${minutes}m`;
            },

            async unloadAllModels() {
                const loaded = (this.stats.active_models?.models || []).filter(m => !m.is_loading);
                if (!loaded.length) return;
                if (!window.confirm(window.t('status.header.unload_all_confirm').replace('{count}', String(loaded.length)))) {
                    return;
                }
                for (const model of loaded) {
                    await this.unloadModel(model.id);
                }
                await this.loadStats();
            },

            activeModelsPressureLabel() {
                const mp = this.stats.active_models?.memory_pressure;
                if (!mp || !mp.enabled || !mp.hard_bytes) {
                    return window.t('status.active_models.enforcer_disabled');
                }
                return window.t('status.active_models.pressure_label')
                    .replace('{current}', this.formatSizeBytes(mp.current_bytes))
                    .replace('{soft}', this.formatSizeBytes(mp.soft_bytes))
                    .replace('{hard}', this.formatSizeBytes(mp.hard_bytes));
            },

            modelSizeLabel(model) {
                if (!model) return '-';
                const estimated = model.estimated_size_formatted || '-';
                if (model.is_loading) {
                    return estimated;
                }
                // actual_size is a rough phys_footprint delta captured at load
                // time and can include neighboring KV growth — mark with ~obs
                // so it doesn't read as exact.
                const actual = model.actual_size_formatted;
                if (!actual) {
                    return estimated;
                }
                if (!estimated || estimated === actual) {
                    return window.t('status.active_models.size_observed')
                        .replace('{size}', actual);
                }
                return window.t('status.active_models.size_observed_estimated')
                    .replace('{size}', actual)
                    .replace('{estimated}', estimated);
            },

            clusterBadgeLabel(cluster) {
                if (!cluster) return '';
                const tensor = window.t('cluster.badge.tensor') + '×' + (cluster.tensor_parallel_size || 1);
                const pipeline = window.t('cluster.badge.pipeline') + '×' + (cluster.pipeline_stages || 1);
                let strategy = tensor;
                if (cluster.strategy === 'pipeline') {
                    strategy = pipeline;
                } else if (cluster.strategy === 'hybrid') {
                    strategy = tensor + '+' + pipeline;
                }
                return window.t('cluster.badge.label') + ' · ' + strategy;
            },

            copyToClipboard(text) {
                if (navigator.clipboard && window.isSecureContext) {
                    navigator.clipboard.writeText(text).catch(() => {
                        this._copyFallback(text);
                    });
                } else {
                    this._copyFallback(text);
                }
            },

            // Name clients send for a model: its alias when set, as /v1/models lists it.
            apiModelName(id) {
                return this.managerModelInfo(id)?.settings?.model_alias || id;
            },

            _copyFallback(text) {
                const textarea = document.createElement('textarea');
                textarea.value = text;
                textarea.style.position = 'fixed';
                textarea.style.opacity = '0';
                document.body.appendChild(textarea);
                textarea.select();
                try {
                    document.execCommand('copy');
                } catch (err) {
                    console.error('Failed to copy:', err);
                }
                document.body.removeChild(textarea);
            },

            async logout() {
                try {
                    await fetch('/admin/api/logout', { method: 'POST' });
                } catch (err) {
                    console.error('Logout error:', err);
                } finally {
                    window.location.href = '/admin';
                }
            },

            // Shared external endpoint settings (both bench tabs)
            saveExternalEndpoint() {
                localStorage.setItem('omlx_bench_external_base_url', this.externalBaseUrl.trim());
                localStorage.setItem('omlx_bench_external_api_key', this.externalApiKey);
                localStorage.setItem('omlx_bench_external_model', this.externalModel.trim());
            },

            externalConfigValid() {
                return !!(this.externalBaseUrl.trim() && this.externalModel.trim());
            },

            externalRequestBody() {
                return {
                    base_url: this.externalBaseUrl.trim(),
                    api_key: this.externalApiKey,
                    model: this.externalModel.trim(),
                };
            },

            parseAccuracyExtraBody() {
                const raw = this.accExternalExtraBody.trim();
                if (!raw) return {};

                let value;
                try {
                    value = JSON.parse(raw);
                } catch (_) {
                    throw new Error(window.t('js.error.external_extra_body_invalid_json'));
                }
                if (value === null || Array.isArray(value) || typeof value !== 'object') {
                    throw new Error(window.t('js.error.external_extra_body_object_required'));
                }

                const protectedFields = new Set([
                    'model', 'messages', 'stream', 'stream_options',
                    'max_tokens', 'temperature', 'api_key', 'authorization',
                ]);
                const blocked = Object.keys(value).filter(
                    key => protectedFields.has(key.toLowerCase())
                );
                if (blocked.length > 0) {
                    throw new Error(
                        window.t('js.error.external_extra_body_protected')
                            .replace('{fields}', blocked.sort().join(', '))
                    );
                }
                return value;
            },

            saveAccExternalMaxTokens() {
                localStorage.setItem('omlx_acc_external_max_tokens', this.accExternalMaxTokens.trim());
            },

            // Optional accuracy-only floor for per-question max_tokens.
            // Returns null when unset; throws on invalid input.
            parseAccuracyMaxTokens(input) {
                const raw = input.trim();
                if (!raw) return null;
                const value = Number(raw);
                if (!Number.isInteger(value) || value < 1 || value > 1000000) {
                    throw new Error(window.t('js.error.external_max_tokens_invalid'));
                }
                return value;
            },

            accuracyExternalRequestBody() {
                const body = this.externalRequestBody();
                const extraBody = this.parseAccuracyExtraBody();
                if (Object.keys(extraBody).length > 0) body.extra_body = extraBody;
                const maxTokens = this.parseAccuracyMaxTokens(this.accExternalMaxTokens);
                if (maxTokens !== null) body.max_tokens_override = maxTokens;
                return body;
            },

            // Benchmark functions
            async startBenchmark() {
                if (this.benchExternalEnabled) {
                    if (!this.externalConfigValid()) {
                        this.benchError = window.t('js.error.external_endpoint_required');
                        return;
                    }
                } else if (!this.benchModelId) {
                    return;
                }

                // Collect selected prompt lengths
                const promptLengths = Object.entries(this.benchPromptLengths)
                    .filter(([_, v]) => v)
                    .map(([k, _]) => parseInt(k));

                if (promptLengths.length === 0) {
                    this.benchError = window.t('js.error.select_prompt_length');
                    return;
                }

                // Collect selected batch sizes
                const batchSizes = Object.entries(this.benchBatchSizes)
                    .filter(([_, v]) => v)
                    .map(([k, _]) => parseInt(k));

                // Load device info if not loaded yet
                if (!this.benchDeviceInfo) {
                    this.loadBenchDeviceInfo();
                }

                const body = JSON.stringify({
                    model_id: this.benchExternalEnabled ? this.externalModel.trim() : this.benchModelId,
                    context_profile: this.benchContextProfile,
                    align_prompt_to_ane: this.benchAlignPromptToAne,
                    prompt_lengths: promptLengths,
                    generation_length: 128,
                    batch_sizes: batchSizes,
                    force_lm_engine: this.benchExternalEnabled ? false : this.benchForceLmEngine,
                    external: this.benchExternalEnabled ? this.externalRequestBody() : null,
                });

                if (this.benchRunning) {
                    try {
                        const response = await fetch('/admin/api/bench/start', {
                            method: 'POST',
                            headers: { 'Content-Type': 'application/json' },
                            body,
                        });
                        if (response.status === 401) {
                            window.location.href = '/admin';
                            return;
                        }
                        const data = await response.json();
                        if (!response.ok) throw new Error(data.detail || window.t('js.error.start_benchmark_failed'));
                        if (data.status === 'queued') {
                            this.benchQueue = data.queue || [];
                        } else {
                            // Nothing was running any more, so the server started this one.
                            this.benchOtherActive = {
                                bench_id: data.bench_id,
                                model_id: this.benchExternalEnabled ? this.externalModel.trim() : this.benchModelId,
                                context_profile: this.benchContextProfile,
                                force_lm_engine: this.benchExternalEnabled ? false : this.benchForceLmEngine,
                                external: this.benchExternalEnabled,
                            };
                            this.acceptOtherBench(true);
                        }
                    } catch (err) {
                        this.benchError = err.message;
                    }
                    return;
                }

                this._benchArchive();
                // Reset state
                this.benchRunning = true;
                this.benchProgress = null;
                this.benchSingleResults = [];
                this.benchBatchResults = [];
                this.benchError = '';
                this.benchBenchId = null;
                this.benchUploadResults = [];
                this.benchUploadDone = null;
                this.benchUploading = false;
                this.benchUploadSkipped = null;
                this.benchUploadFlags = [];
                this.benchDrafter = null;
                this.benchUnattached = [];
                this.benchRunExternal = this.benchExternalEnabled
                    ? { base_url: this.externalBaseUrl.trim(), model: this.externalModel.trim() }
                    : null;
                this.benchRun = {
                    model_id: this.benchModelId,
                    force_lm_engine: this.benchForceLmEngine,
                    context_profile: this.benchContextProfile,
                };

                try {
                    const response = await fetch('/admin/api/bench/start', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body,
                    });

                    if (response.status === 401) {
                        window.location.href = '/admin';
                        return;
                    }

                    if (!response.ok) {
                        const data = await response.json();
                        this.benchError = data.detail || window.t('js.error.start_benchmark_failed');
                        this.benchRunning = false;
                        return;
                    }

                    const data = await response.json();
                    if (data.status === 'queued') {
                        // Another tab started a run first; attach to it.
                        this.benchRunning = false;
                        this.benchQueue = data.queue || [];
                        await this.loadBenchState();
                        // The previous run may still be uploading, so the
                        // queued run has no SSE stream yet; follow it here.
                        if (!this.benchRunning) this._benchFollowQueue();
                        return;
                    }
                    this.benchBenchId = data.bench_id;
                    this.connectBenchSSE(data.bench_id);
                } catch (err) {
                    console.error('Failed to start benchmark:', err);
                    this.benchError = window.t('js.error.start_benchmark_error').replace('{message}', err.message);
                    this.benchRunning = false;
                }
            },

            _benchArchive() {
                if (!this.benchSingleResults.length && !this.benchBatchResults.length) return;
                let text;
                try {
                    text = this.benchBuildText();
                } catch (e) {
                    console.error('Failed to archive benchmark results:', e);
                    return;
                }
                const model = this.benchRunExternal?.model || this.benchRun?.model_id || this.benchModelId;
                this.benchCompleted = [{ model_id: model, text }, ...this.benchCompleted].slice(0, 10);
            },

            async _benchFollowQueue() {
                if (this.benchFollowing) return;
                this.benchFollowing = true;
                try {
                    for (let i = 0; i < 240; i++) {
                        await new Promise(r => setTimeout(r, 500));
                        let data;
                        try {
                            const resp = await fetch('/admin/api/bench/active');
                            if (!resp.ok) return;
                            data = await resp.json();
                        } catch (err) {
                            return;
                        }
                        this.benchQueue = data.queue || [];
                        if (data.running && data.bench_id && data.bench_id !== this.benchBenchId) {
                            this.benchOtherActive = data;
                            // Keep the form: the user may be editing the next request.
                            this.acceptOtherBench(true);
                            return;
                        }
                        if (!data.running && this.benchQueue.length === 0) return;
                    }
                } finally {
                    this.benchFollowing = false;
                }
            },

            async removeFromBenchQueue(queueId) {
                try {
                    const resp = await fetch(
                        `/admin/api/bench/queue/${encodeURIComponent(queueId)}`,
                        { method: 'DELETE' }
                    );
                    if (resp.ok) this.benchQueue = (await resp.json()).queue || [];
                } catch (err) {
                    this.benchError = err.message;
                }
            },

            connectBenchSSE(benchId) {
                if (this.benchEventSource) {
                    this.benchEventSource.close();
                }

                const es = new EventSource(`/admin/api/bench/${benchId}/stream`);
                this.benchEventSource = es;

                es.onmessage = (event) => {
                    try {
                        const data = JSON.parse(event.data);

                        if (data.type === 'progress') {
                            this.benchProgress = {
                                phase: data.phase,
                                message: data.message,
                                current: data.current,
                                total: data.total,
                            };
                        } else if (data.type === 'features') {
                            this.benchUploadFlags = data.features || [];
                            this.benchDrafter = data.drafter || null;
                            this.benchUnattached = data.unattached || [];
                        } else if (data.type === 'result') {
                            // SSE replay-on-subscribe re-delivers every event on
                            // every reconnect (incl. page refresh), so append-only
                            // arrays must dedupe. Single rows are keyed by
                            // (pp, tg); batch rows by batch_size.
                            if (data.data.test_type === 'single') {
                                const exists = this.benchSingleResults.some(
                                    r => this.benchRequestedPp(r) === this.benchRequestedPp(data.data)
                                        && r.tg === data.data.tg
                                );
                                if (!exists) {
                                    this.benchSingleResults = [...this.benchSingleResults, data.data];
                                }
                            } else if (data.data.test_type === 'batch') {
                                const exists = this.benchBatchResults.some(
                                    r => r.batch_size === data.data.batch_size
                                );
                                if (!exists) {
                                    this.benchBatchResults = [...this.benchBatchResults, data.data];
                                }
                            }
                        } else if (data.type === 'done') {
                            // Benchmark tests done, uploading starts
                            this.benchUploading = true;
                            this.benchProgress = {
                                phase: 'upload',
                                message: window.t('bench.uploading_community'),
                                current: 0,
                                total: 0,
                            };
                            this.loadModels();
                        } else if (data.type === 'upload') {
                            // Dedupe on replay: upload entries are unique by context_length.
                            const exists = this.benchUploadResults.some(
                                r => r.context_length === data.data.context_length
                            );
                            if (!exists) {
                                this.benchUploadResults = [...this.benchUploadResults, data.data];
                            }
                        } else if (data.type === 'upload_done') {
                            this.benchUploadDone = data.data;
                            this.benchUploading = false;
                            this.benchRunning = false;
                            this.benchProgress = null;
                            es.close();
                            this.benchEventSource = null;
                            this._benchFollowQueue();
                        } else if (data.type === 'upload_skipped') {
                            this.benchUploadSkipped = {
                                reason: data.reason || 'external_endpoint',
                                features: data.features || [],
                            };
                            this.benchUploading = false;
                            this.benchRunning = false;
                            this.benchProgress = null;
                            es.close();
                            this.benchEventSource = null;
                            this.loadModels();
                            this._benchFollowQueue();
                        } else if (data.type === 'error') {
                            this.benchError = data.message;
                            this.benchRunning = false;
                            this.benchProgress = null;
                            es.close();
                            this.benchEventSource = null;
                            this.loadModels();
                            this._benchFollowQueue();
                        }

                    } catch (err) {
                        console.error('Failed to parse SSE event:', err);
                    }
                };

                es.onerror = () => {
                    if (this.benchRunning) {
                        this.benchError = window.t('js.error.benchmark_connection_lost');
                        this.benchRunning = false;
                        this.benchProgress = null;
                    }
                    es.close();
                    this.benchEventSource = null;
                };
            },

            async cancelBenchmark() {
                if (!this.benchBenchId) return;
                try {
                    await fetch(`/admin/api/bench/${this.benchBenchId}/cancel`, { method: 'POST' });
                    this.benchQueue = [];
                } catch (err) {
                    console.error('Failed to cancel benchmark:', err);
                }
                // SSE handler will update state when error/done event arrives
            },

            // Context benchmark functions
            async startContextBenchmark() {
                if (!this.ctxBenchModelId || this.ctxBenchRunning) return;

                this.ctxBenchRunning = true;
                this.ctxBenchProgress = null;
                this.ctxBenchResult = null;
                this.ctxBenchError = '';
                this.ctxBenchBenchId = null;

                try {
                    const response = await fetch('/admin/api/bench/context/start', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({
                            model_id: this.ctxBenchModelId,
                            target_tokens: this.ctxBenchTarget,
                        }),
                    });

                    if (response.status === 401) {
                        window.location.href = '/admin';
                        return;
                    }

                    if (!response.ok) {
                        const data = await response.json();
                        this.ctxBenchError = data.detail || window.t('js.error.start_context_bench_failed');
                        this.ctxBenchRunning = false;
                        return;
                    }

                    const data = await response.json();
                    this.ctxBenchBenchId = data.bench_id;
                    this.connectContextBenchSSE(data.bench_id);
                } catch (err) {
                    console.error('Failed to start context benchmark:', err);
                    this.ctxBenchError = window.t('js.error.start_context_bench_failed');
                    this.ctxBenchRunning = false;
                }
            },

            connectContextBenchSSE(benchId) {
                if (this.ctxBenchEventSource) {
                    this.ctxBenchEventSource.close();
                }

                const es = new EventSource(`/admin/api/bench/context/${benchId}/stream`);
                this.ctxBenchEventSource = es;

                es.onmessage = (event) => {
                    try {
                        const data = JSON.parse(event.data);

                        if (data.type === 'progress') {
                            this.ctxBenchProgress = {
                                phase: data.phase,
                                progress: data.progress,
                                message: data.message,
                            };
                        } else if (data.type === 'result') {
                            this.ctxBenchResult = data.data;
                        } else if (data.type === 'done') {
                            this.ctxBenchRunning = false;
                            this.ctxBenchProgress = null;
                            es.close();
                            this.ctxBenchEventSource = null;
                            // The applied setting changed the model row.
                            this.loadModels();
                        } else if (data.type === 'error') {
                            this.ctxBenchError = data.message;
                            this.ctxBenchRunning = false;
                            this.ctxBenchProgress = null;
                            es.close();
                            this.ctxBenchEventSource = null;
                            this.loadModels();
                        }
                    } catch (err) {
                        console.error('Failed to parse SSE event:', err);
                    }
                };

                es.onerror = () => {
                    if (this.ctxBenchRunning) {
                        this.ctxBenchError = window.t('js.error.benchmark_connection_lost');
                        this.ctxBenchRunning = false;
                        this.ctxBenchProgress = null;
                    }
                    es.close();
                    this.ctxBenchEventSource = null;
                };
            },

            async cancelContextBenchmark() {
                if (!this.ctxBenchBenchId) return;
                try {
                    await fetch(`/admin/api/bench/context/${this.ctxBenchBenchId}/cancel`, { method: 'POST' });
                } catch (err) {
                    console.error('Failed to cancel context benchmark:', err);
                }
                // SSE handler will update state when the error event arrives
            },

            async loadCtxBenchState() {
                // Attach to an in-flight context bench (page refresh, other tab).
                try {
                    const resp = await fetch('/admin/api/bench/context/active');
                    if (!resp.ok) return;
                    const data = await resp.json();
                    if (!data.running || !data.bench_id) return;
                    if (this.ctxBenchBenchId === data.bench_id && this.ctxBenchEventSource) {
                        return;
                    }
                    this.ctxBenchBenchId = data.bench_id;
                    this.ctxBenchModelId = data.model_id;
                    if (data.target_tokens) this.ctxBenchTarget = data.target_tokens;
                    this.ctxBenchRunning = true;
                    this.ctxBenchResult = null;
                    this.ctxBenchError = '';
                    this.connectContextBenchSSE(data.bench_id);
                } catch (err) {
                    console.error('Failed to load context bench state:', err);
                }
            },

            ctxBenchCappedByLabel() {
                const capped = this.ctxBenchResult?.capped_by;
                if (capped === 'target') return window.t('ctx_bench.capped.target');
                if (capped === 'native') return window.t('ctx_bench.capped.native');
                return window.t('ctx_bench.capped.memory');
            },

            // A model's GPU power limit; benchmarks always run without it.
            benchGpuPowerLimit(modelId) {
                const m = this.models.find(m => m.id === modelId);
                return m?.settings?.gpu_power_limit_w || 0;
            },

            // Native context length of the selected bench model (0 = unknown).
            ctxBenchNativeLimit() {
                const m = this.models.find(m => m.id === this.ctxBenchModelId);
                return (m && m.model_context_length) || 0;
            },

            // Target presets the selected model can actually reach. Unknown
            // native -> full list; native below the smallest preset -> keep
            // the smallest (the server caps the search at native anyway).
            ctxBenchTargetOptions() {
                const all = [16384, 32768, 65536, 131072, 262144, 524288];
                const native = this.ctxBenchNativeLimit();
                if (!native) return all;
                const filtered = all.filter(t => t <= native);
                return filtered.length ? filtered : [all[0]];
            },

            // Keep the selected target inside the model's reachable presets.
            ctxBenchClampTarget() {
                const options = this.ctxBenchTargetOptions();
                if (!options.includes(this.ctxBenchTarget)) {
                    this.ctxBenchTarget = options[options.length - 1];
                }
            },

            // Narrow-patch save of the global Prefill Priority setting from
            // the bench tab (mirrors the Settings row; applied live server-side).
            async saveCtxBenchPriority(value) {
                if (this.ctxBenchRunning) return;
                const prev = this.globalSettings.scheduler.prefill_priority;
                if (prev === value) return;
                this.globalSettings.scheduler.prefill_priority = value;
                try {
                    const resp = await fetch('/admin/api/global-settings', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ prefill_priority: value }),
                    });
                    if (!resp.ok) throw new Error('HTTP ' + resp.status);
                } catch (err) {
                    console.error('Failed to save prefill priority:', err);
                    this.globalSettings.scheduler.prefill_priority = prev;
                    this.ctxBenchError = window.t('js.error.save_prefill_priority_failed');
                }
            },

            benchGetSpeedup(batchResult) {
                const baseline = this.benchFindSingle(1024);
                if (!baseline || !baseline.gen_tps || baseline.gen_tps <= 0) return null;
                if (batchResult.tg_tps === null || batchResult.tg_tps === undefined) return null;
                return batchResult.tg_tps / baseline.gen_tps;
            },

            benchRequestedPp(result) {
                return result?.requested_pp ?? result?.pp;
            },

            benchFindSingle(requestedPp) {
                return this.benchSingleResults.find(
                    r => this.benchRequestedPp(r) === requestedPp
                );
            },

            benchSingleTestLabel(result) {
                const requested = this.benchRequestedPp(result);
                const actual = result?.pp;
                if (requested !== actual) {
                    return window.t('bench.results.test.requested')
                        .replace('{actual}', actual)
                        .replace('{requested}', requested)
                        .replace('{tg}', result.tg);
                }
                return window.t('bench.results.test.plain')
                    .replace('{actual}', actual)
                    .replace('{tg}', result.tg);
            },

            benchBatchPromptSummary() {
                const result = this.benchBatchResults[0];
                if (!result || result.requested_pp === undefined) {
                    return window.t('bench.results.batch.subtitle');
                }
                const requested = result.requested_pp;
                const minimum = result.prompt_tokens_min ?? result.pp;
                const maximum = result.prompt_tokens_max ?? result.pp;
                const actual = minimum === maximum
                    ? window.t('bench.results.batch.actual_pp').replace('{pp}', minimum)
                    : window.t('bench.results.batch.actual_pp_range')
                        .replace('{min}', minimum)
                        .replace('{max}', maximum);
                return window.t('bench.results.batch.requested_summary')
                    .replace('{requested}', requested)
                    .replace('{actual}', actual)
                    .replace('{tg}', result.tg);
            },

            // Unmeasured metrics (tpot_ms/gen_tps/tg_tps, plus ttft/pp when
            // no content delta was ever observed) come through as null
            // rather than a misleading 0.0 — render them as N/A.
            benchFmtNum(value, decimals, suffix = '') {
                if (value === null || value === undefined) return 'N/A';
                return value.toFixed(decimals) + suffix;
            },

            // Per-request pp TPS, null when the aggregate itself is unmeasured.
            benchPpPerReq(batchResult) {
                const pp = batchResult.pp_tps;
                if (pp === null || pp === undefined) return null;
                return pp / batchResult.batch_size;
            },

            benchFormatMemory(bytes) {
                if (!bytes || bytes === 0) return '-';
                const gb = bytes / (1024 * 1024 * 1024);
                if (gb >= 1) return gb.toFixed(2) + ' GB';
                const mb = bytes / (1024 * 1024);
                return mb.toFixed(0) + ' MB';
            },

            benchBuildText() {
                const run = this.benchRun || {
                    model_id: this.benchModelId,
                    force_lm_engine: this.benchForceLmEngine,
                    context_profile: this.benchContextProfile,
                };
                const pad = (s, w) => s.toString().padStart(w);
                const rpad = (s, w) => s.toString().padEnd(w);
                let lines = [];

                lines.push(
                    window.t('bench.results.text_export.title')
                        .replace('{tagline}', window.t('app.tagline'))
                );
                lines.push('https://github.com/jundot/omlx');
                if (this.benchRunExternal) {
                    lines.push(
                        window.t('bench.results.text_export.benchmark_model_endpoint')
                            .replace('{model}', () => this.benchRunExternal.model)
                            .replace('{url}', () => this.benchRunExternal.base_url)
                    );
                    lines.push(window.t('bench.results.text_export.engine_external'));
                } else {
                    lines.push(
                        window.t('bench.results.text_export.benchmark_model')
                            .replace('{model}', () => run.model_id)
                    );
                    lines.push(run.force_lm_engine
                        ? window.t('bench.results.text_export.engine_force_lm')
                        : window.t('bench.results.text_export.engine_auto'));
                }
                lines.push(
                    window.t('bench.results.text_export.context')
                        .replace('{context}', this.benchContextLabel(run.context_profile))
                );
                lines.push('='.repeat(80));

                // Single Request Results
                if (this.benchSingleResults.length > 0) {
                    lines.push('');
                    lines.push(window.t('bench.results.single.section_label'));
                    lines.push('-'.repeat(80));
                    const hdr = [rpad(window.t('bench.results.single.test'), 32), pad('TTFT(ms)', 10), pad('TPOT(ms)', 10), pad('PP TPS', 12), pad('TG TPS', 12), pad('E2E(s)', 10), pad(window.t('bench.results.single.throughput'), 12), pad(window.t('bench.results.single.peak_mem'), 10)];
                    lines.push(hdr.join('  '));
                    for (const r of this.benchSingleResults) {
                        const row = [
                            rpad(this.benchSingleTestLabel(r), 32),
                            pad(this.benchFmtNum(r.ttft_ms, 1), 10),
                            pad(this.benchFmtNum(r.tpot_ms, 2), 10),
                            pad(this.benchFmtNum(r.processing_tps, 1, ' tok/s'), 12),
                            pad(this.benchFmtNum(r.gen_tps, 1, ' tok/s'), 12),
                            pad(r.e2e_latency_s.toFixed(3), 10),
                            pad(r.total_throughput.toFixed(1) + ' tok/s', 12),
                            pad(this.benchFormatMemory(r.peak_memory_bytes), 10),
                        ];
                        lines.push(row.join('  '));
                    }
                }

                // Helper for batch table text
                const buildBatchText = (title, subtitle, results) => {
                    if (results.length === 0) return;
                    const baseline = this.benchFindSingle(1024);
                    lines.push('');
                    lines.push(`${title}`);
                    lines.push(subtitle);
                    lines.push('-'.repeat(80));
                    const hdr = [rpad(window.t('bench.results.text_export.batch'), 8), pad('TG TPS', 12), pad(window.t('bench.results.batch.speedup'), 8), pad('PP TPS', 12), pad('PP TPS/req', 12), pad('TTFT(ms)', 10), pad('E2E(s)', 10)];
                    lines.push(hdr.join('  '));
                    if (baseline) {
                        const row = [
                            rpad('1x', 8),
                            pad(this.benchFmtNum(baseline.gen_tps, 1, ' tok/s'), 12),
                            pad('1.00x', 8),
                            pad(this.benchFmtNum(baseline.processing_tps, 1, ' tok/s'), 12),
                            pad(this.benchFmtNum(baseline.processing_tps, 1, ' tok/s'), 12),
                            pad(this.benchFmtNum(baseline.ttft_ms, 1), 10),
                            pad(baseline.e2e_latency_s.toFixed(3), 10),
                        ];
                        lines.push(row.join('  '));
                    }
                    for (const r of results) {
                        const speedup = this.benchGetSpeedup(r);
                        const row = [
                            rpad(r.batch_size + 'x', 8),
                            pad(this.benchFmtNum(r.tg_tps, 1, ' tok/s'), 12),
                            pad(speedup !== null ? speedup.toFixed(2) + 'x' : window.t('bench.results.text_export.not_available'), 8),
                            pad(this.benchFmtNum(r.pp_tps, 1, ' tok/s'), 12),
                            pad(this.benchFmtNum(this.benchPpPerReq(r), 1, ' tok/s'), 12),
                            pad(this.benchFmtNum(r.avg_ttft_ms, 1), 10),
                            pad(r.e2e_latency_s.toFixed(3), 10),
                        ];
                        lines.push(row.join('  '));
                    }
                };

                buildBatchText(
                    window.t('bench.results.batch.title'),
                    this.benchBatchPromptSummary(),
                    this.benchBatchResults
                );

                return lines.join('\n');
            },

            benchCopyText(text = this.benchBuildText(), key = true) {
                const onSuccess = () => {
                    this.benchCopied = key;
                    setTimeout(() => { this.benchCopied = false; }, 2000);
                };
                if (navigator.clipboard && window.isSecureContext) {
                    navigator.clipboard.writeText(text).then(onSuccess).catch(() => {
                        this._copyFallback(text);
                        onSuccess();
                    });
                } else {
                    this._copyFallback(text);
                    onSuccess();
                }
            },

            async loadBenchDeviceInfo() {
                try {
                    const resp = await fetch('/admin/api/device-info');
                    if (resp.ok) {
                        this.benchDeviceInfo = await resp.json();
                    }
                } catch (err) {
                    console.error('Failed to load device info:', err);
                }
            },

            async loadBenchState() {
                // Discover an in-progress throughput run on tab/page load so
                // a second tab (or a refresh) can attach to its SSE stream
                // and replay the run's full event history.
                //
                // Three cases:
                //   1. No active run → clear any stale banner state.
                //   2. Active run, this tab is already attached → no-op.
                //   3. Active run, this tab is fresh → auto-attach.
                //   4. Active run, this tab is displaying a *different*
                //      completed bench → show banner; let the user decide
                //      whether to clobber their result view.
                try {
                    const resp = await fetch('/admin/api/bench/active');
                    if (!resp.ok) return;
                    const data = await resp.json();
                    this.benchQueue = data.queue || [];

                    if (!data.running || !data.bench_id) {
                        this.benchOtherActive = null;
                        return;
                    }

                    // Already attached to this bench — nothing to do.
                    if (this.benchBenchId === data.bench_id && this.benchEventSource) {
                        return;
                    }

                    // We have completed results from a DIFFERENT bench on
                    // screen — don't silently swap them out. Show a banner
                    // so the user can explicitly accept the new bench.
                    const hasStaleResults = !this.benchRunning
                        && this.benchBenchId
                        && this.benchBenchId !== data.bench_id
                        && (this.benchSingleResults.length > 0
                            || this.benchBatchResults.length > 0);
                    if (hasStaleResults) {
                        this.benchOtherActive = {
                            bench_id: data.bench_id,
                            model_id: data.model_id,
                            context_profile: data.context_profile || 'code_python',
                            force_lm_engine: !!data.force_lm_engine,
                            external: !!data.external,
                        };
                        return;
                    }

                    // Fresh slate: attach.
                    this.benchBenchId = data.bench_id;
                    this._restoreBenchRunSource(data);
                    this.benchRunning = true;
                    this.benchOtherActive = null;
                    this.connectBenchSSE(data.bench_id);
                } catch (err) {
                    console.error('Failed to load bench state:', err);
                }
            },

            // Restore the config UI from an active run discovered via
            // /api/bench/active. External model ids aren't in the local
            // dropdown, so the external flag drives which controls light up.
            _restoreBenchRunSource(data, keepForm = false) {
                const profile = data.context_profile || 'code_python';
                this.benchRun = {
                    model_id: data.model_id,
                    force_lm_engine: !!data.force_lm_engine,
                    context_profile: profile,
                };
                this.benchRunExternal = data.external
                    ? {
                        // base_url is intentionally not exposed by the API;
                        // fall back to this browser's stored setting.
                        base_url: this.externalBaseUrl.trim(),
                        model: data.model_id,
                    }
                    : null;
                if (keepForm) return;
                this.benchContextProfile = profile;
                if (data.external) {
                    this.benchExternalEnabled = true;
                } else {
                    this.benchModelId = data.model_id;
                    this.benchForceLmEngine = !!data.force_lm_engine;
                    this.benchExternalEnabled = false;
                }
            },

            benchContextLabel(profile) {
                const keys = {
                    code_python: 'bench.config.context.code_python',
                    code_mixed: 'bench.config.context.code_mixed',
                    novel_ko: 'bench.config.context.novel_ko',
                    novel_en: 'bench.config.context.novel_en',
                    novel_ja: 'bench.config.context.novel_ja',
                };
                return window.t(keys[profile] || keys.code_python);
            },

            benchUploadSkippedLabel(reason) {
                const keys = {
                    external_endpoint: 'bench.upload_skipped.reason_external',
                    splash: 'bench.upload_skipped.reason_splash',
                    ane_aligned_prompt: 'bench.upload_skipped.reason_ane_aligned_prompt',
                    custom_generation_length: 'bench.upload_skipped.reason_custom_generation_length',
                    lora_adapter: 'bench.upload_skipped.reason_lora_adapter',
                };
                return window.t(keys[reason] || 'bench.upload_skipped.reason_default');
            },

            // User clicked "View live" on the banner — clear the stale
            // result display, attach to the active run. The replay-on-
            // subscribe stream re-delivers every event so the new bench
            // populates its table from the start.
            acceptOtherBench(keepForm = false) {
                if (!this.benchOtherActive) return;
                const other = this.benchOtherActive;
                this.benchOtherActive = null;
                this._benchArchive();
                this.benchBenchId = other.bench_id;
                this._restoreBenchRunSource(other, keepForm);
                this.benchRunning = true;
                this.benchSingleResults = [];
                this.benchBatchResults = [];
                this.benchUploadResults = [];
                this.benchUploadDone = null;
                this.benchUploadSkipped = null;
                this.benchUploadFlags = [];
                this.benchDrafter = null;
                this.benchUnattached = [];
                this.benchProgress = null;
                this.benchError = '';
                this.connectBenchSSE(other.bench_id);
            },

            dismissOtherBench() {
                // Hide for now; the banner reappears next loadBenchState if
                // the run is still active. Use case: user wants to keep
                // reviewing their previous result for a moment.
                this.benchOtherActive = null;
            },

            // Bench sub-tab
            setBenchTab(tab) {
                if (!DASHBOARD_BENCH_TABS.has(tab)) return;
                this.benchTab = tab;
                this.mainTab = 'bench';
                this.syncTabStateToUrl();
                if (tab === 'throughput') {
                    this.loadBenchDeviceInfo();
                    this.loadBenchState();
                }
                if (tab === 'context') {
                    this.loadCtxBenchState();
                    // The priority segment mirrors the global setting —
                    // refresh in case it changed on the Settings tab or in
                    // another window.
                    this.loadGlobalSettings();
                }
            },

            // Accuracy benchmark functions

            async loadAccState() {
                // Load accumulated results + queue status from server (page load / tab switch)
                try {
                    const resp = await fetch('/admin/api/bench/accuracy/results');
                    if (resp.ok) {
                        const data = await resp.json();
                        this.accAllResults = (data.results || []).map(r => ({ ...r, _showCategories: false }));
                        this.accRunning = data.running || false;
                        this.accCurrentModel = data.current_model || '';
                        if (data.current_bench_id && data.running) {
                            this.accCurrentBenchId = data.current_bench_id;
                            this.connectAccSSE(data.current_bench_id);
                        }
                    }
                } catch (err) {
                    console.error('Failed to load accuracy state:', err);
                }
                await this.loadAccQueueStatus();
            },

            async loadAccQueueStatus() {
                try {
                    const resp = await fetch('/admin/api/bench/accuracy/queue/status');
                    if (resp.ok) {
                        const data = await resp.json();
                        this.accQueue = data.queue || [];
                        this.accRunning = data.running || false;
                        this.accCurrentModel = data.current_model || '';
                        if (data.current_bench_id) {
                            this.accCurrentBenchId = data.current_bench_id;
                        }
                        // Restore last progress for reconnect
                        if (data.last_progress && data.running) {
                            this.accProgress = data.last_progress;
                        }
                    }
                } catch (err) {
                    console.error('Failed to load queue status:', err);
                }
            },

            // The selection a preset stands for, over the whole catalogue.
            // Benchmarks the preset does not name keep their sample size.
            accPresetSelection(preset) {
                const wanted = preset === 'full'
                    ? Object.fromEntries(this.accBenchmarkGroups.flatMap(
                        group => group.benchmarks.map(b => [b.key, 0])))
                    : (ACC_PRESETS[preset] || ACC_PRESETS.standard);
                const benchmarks = {};
                const sampleSizes = {};
                for (const group of this.accBenchmarkGroups) {
                    for (const b of group.benchmarks) {
                        benchmarks[b.key] = b.key in wanted;
                        sampleSizes[b.key] = b.key in wanted
                            ? wanted[b.key]
                            : (this.accSampleSizes[b.key] ?? b.sizes[0]);
                    }
                }
                return { benchmarks, sampleSizes };
            },

            applyAccPreset(preset) {
                const { benchmarks, sampleSizes } = this.accPresetSelection(preset);
                this.accBenchmarks = benchmarks;
                this.accSampleSizes = sampleSizes;
                this.accError = '';
            },

            // The preset the current selection matches, or 'custom'.
            get accActivePreset() {
                for (const name of ACC_PRESET_NAMES) {
                    const { benchmarks, sampleSizes } = this.accPresetSelection(name);
                    const matches = Object.keys(benchmarks).every(key => (
                        !!this.accBenchmarks[key] === benchmarks[key]
                        && Number(this.accSampleSizes[key]) === Number(sampleSizes[key])
                    ));
                    if (matches) return name;
                }
                return 'custom';
            },

            accGroupSelected(group) {
                return group.benchmarks.filter(b => this.accBenchmarks[b.key]);
            },

            accGroupSamples(group) {
                return this.accGroupSelected(group).reduce(
                    (total, b) => total + (Number(this.accSampleSizes[b.key]) || b.fullSize), 0
                );
            },

            applyGroupFull(group) {
                const benchmarks = { ...this.accBenchmarks };
                const sampleSizes = { ...this.accSampleSizes };
                for (const b of group.benchmarks) {
                    benchmarks[b.key] = true;
                    sampleSizes[b.key] = 0;
                }
                this.accBenchmarks = benchmarks;
                this.accSampleSizes = sampleSizes;
                this.accError = '';
            },

            // Local runs unload the resident models, so they ask first. External
            // endpoints and additions to a running accuracy queue do not.
            requestBenchConfirm(kind) {
                if (kind === 'throughput' && (this.benchExternalEnabled || this.benchRunning)) return this.startBenchmark();
                if (kind === 'accuracy' && (this.accExternalEnabled || this.accRunning)) return this.addToAccQueue();
                this.benchConfirm = kind;
            },

            confirmBenchRun() {
                const kind = this.benchConfirm;
                this.benchConfirm = null;
                if (kind === 'throughput') this.startBenchmark();
                else if (kind === 'accuracy') this.addToAccQueue();
                else if (kind === 'context') this.startContextBenchmark();
            },

            async addToAccQueue() {
                let externalRequest = null;
                let maxTokensOverride = null;
                if (this.accExternalEnabled) {
                    if (!this.externalConfigValid()) {
                        this.accError = window.t('js.error.external_endpoint_required');
                        return;
                    }
                    try {
                        externalRequest = this.accuracyExternalRequestBody();
                    } catch (err) {
                        this.accError = err.message;
                        return;
                    }
                } else if (!this.accModelId) {
                    return;
                } else {
                    try {
                        maxTokensOverride = this.parseAccuracyMaxTokens(this.accMaxTokens);
                    } catch (err) {
                        this.accAdvancedOptionsOpen = true;
                        this.accError = err.message;
                        return;
                    }
                }
                const selected = Object.entries(this.accBenchmarks)
                    .filter(([_, v]) => v)
                    .map(([k]) => k);
                if (selected.length === 0) return;

                this.accError = '';

                try {
                    const resp = await fetch('/admin/api/bench/accuracy/queue/add', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({
                            model_id: this.accExternalEnabled ? this.externalModel.trim() : this.accModelId,
                            benchmarks: Object.fromEntries(
                                selected.map(k => [k, this.accSampleSizes[k]])
                            ),
                            batch_size: this.accBatchSize,
                            enable_thinking: this.accExternalEnabled ? false : this.accEnableThinking,
                            sampling_profile: this.accSamplingProfile,
                            max_tokens_override: maxTokensOverride,
                            external: externalRequest,
                        }),
                    });
                    if (!resp.ok) {
                        const err = await resp.json();
                        throw new Error(err.detail || window.t('js.error.add_to_queue_failed'));
                    }
                    const data = await resp.json();
                    this.accQueue = data.queue || [];
                    this.accRunning = data.running || false;
                    this.accCurrentModel = data.current_model || '';
                    if (data.last_progress) this.accProgress = data.last_progress;

                    // Connect SSE to current run
                    if (data.current_bench_id) {
                        this.accCurrentBenchId = data.current_bench_id;
                        this.connectAccSSE(data.current_bench_id);
                    }
                } catch (err) {
                    this.accError = err.message;
                }
            },

            async removeFromAccQueue(idx) {
                try {
                    await fetch(`/admin/api/bench/accuracy/queue/${idx}`, { method: 'DELETE' });
                    await this.loadAccQueueStatus();
                } catch (err) {
                    console.error('Failed to remove from queue:', err);
                }
            },

            connectAccSSE(benchId) {
                if (this.accEventSource) {
                    this.accEventSource.close();
                }
                this._stopAccPolling();

                const es = new EventSource(`/admin/api/bench/accuracy/${benchId}/stream`);
                this.accEventSource = es;

                es.onmessage = (event) => {
                    try {
                        const data = JSON.parse(event.data);
                        switch (data.type) {
                            case 'progress':
                                this.accProgress = data;
                                this.accCurrentModel = data.model_id || this.accCurrentModel;
                                break;
                            case 'result':
                                // Dedupe on replay: accuracy results are unique by
                                // (model_id, benchmark).
                                {
                                    const exists = this.accAllResults.some(
                                        r => r.model_id === data.data.model_id
                                          && r.benchmark === data.data.benchmark
                                    );
                                    if (!exists) {
                                        data.data._showCategories = false;
                                        this.accAllResults.push(data.data);
                                    }
                                }
                                break;
                            case 'upload':
                                // Community upload outcome for one suite. Idempotent
                                // on replay: keyed to the same (model_id, benchmark)
                                // as its result card. Array reassign for reactivity.
                                {
                                    const idx = this.accAllResults.findIndex(
                                        r => r.model_id === data.data.model_id
                                          && r.benchmark === data.data.benchmark
                                    );
                                    if (idx >= 0) {
                                        const updated = { ...this.accAllResults[idx], upload: data.data };
                                        this.accAllResults.splice(idx, 1, updated);
                                        this.accAllResults = [...this.accAllResults];
                                    }
                                }
                                break;
                            case 'done':
                                this.accProgress = null;
                                es.close();
                                this.accEventSource = null;
                                // Check for next in queue
                                this._pollForNextRun();
                                break;
                            case 'error':
                                this.accError = data.message;
                                this.accProgress = null;
                                es.close();
                                this.accEventSource = null;
                                this.loadAccQueueStatus();
                                break;
                        }
                    } catch (err) {
                        console.error('SSE parse error:', err);
                    }
                };

                es.onerror = () => {
                    es.close();
                    this.accEventSource = null;
                    // SSE disconnected — fall back to polling
                    this._startAccPolling();
                };
            },

            _startAccPolling() {
                this._stopAccPolling();
                this._accPollTimer = setInterval(async () => {
                    await this.loadAccQueueStatus();
                    // Load latest results too
                    try {
                        const resp = await fetch('/admin/api/bench/accuracy/results');
                        if (resp.ok) {
                            const data = await resp.json();
                            this.accAllResults = (data.results || []).map(r => ({ ...r, _showCategories: false }));
                        }
                    } catch (e) {}
                    // Try to reconnect SSE if running
                    if (this.accRunning && this.accCurrentBenchId && !this.accEventSource) {
                        this._stopAccPolling();
                        this.connectAccSSE(this.accCurrentBenchId);
                    }
                    if (!this.accRunning) {
                        this._stopAccPolling();
                    }
                }, 3000);
            },

            _stopAccPolling() {
                if (this._accPollTimer) {
                    clearInterval(this._accPollTimer);
                    this._accPollTimer = null;
                }
            },

            _pollForNextRun() {
                // After a run completes, poll briefly for the next run to start
                let attempts = 0;
                const poll = setInterval(async () => {
                    attempts++;
                    await this.loadAccQueueStatus();
                    if (this.accCurrentBenchId && this.accRunning) {
                        clearInterval(poll);
                        this.connectAccSSE(this.accCurrentBenchId);
                    } else if (!this.accRunning || attempts > 10) {
                        clearInterval(poll);
                    }
                }, 1000);
            },

            async cancelAccuracyBenchmark() {
                try {
                    await fetch('/admin/api/bench/accuracy/cancel', { method: 'POST' });
                } catch (err) {
                    console.error('Cancel error:', err);
                }
                this.accRunning = false;
                this.accProgress = null;
                this.accQueue = [];
                this.accCurrentModel = '';
                if (this.accEventSource) {
                    this.accEventSource.close();
                    this.accEventSource = null;
                }
            },

            async resetAccResults() {
                try {
                    await fetch('/admin/api/bench/accuracy/results/reset', { method: 'POST' });
                    this.accAllResults = [];
                } catch (err) {
                    console.error('Reset error:', err);
                }
            },

            accLocalTruncationLine(r) {
                return window.t('acc_bench.results.text_export.local_truncation_line')
                    .replace('{truncated}', r.truncated_count)
                    .replace('{total}', r.total)
                    .replace('{truncated_correct}', r.truncated_correct_count)
                    .replace('{accuracy}', r.finished_accuracy == null
                        ? '—' : (r.finished_accuracy * 100).toFixed(1) + '%')
                    .replace('{finished}', r.finished_count);
            },

            accBuildText() {
                if (this.accAllResults.length === 0) return '';
                const pad = (s, w) => s.toString().padStart(w);
                const rpad = (s, w) => s.toString().padEnd(w);

                // Group by model
                const models = [...new Set(this.accAllResults.map(r => r.model_id))];
                const benchmarks = [...new Set(this.accAllResults.map(r => r.benchmark))];

                // Build lookup: model -> benchmark -> accuracy
                const lookup = {};
                for (const r of this.accAllResults) {
                    if (!lookup[r.model_id]) lookup[r.model_id] = {};
                    lookup[r.model_id][r.benchmark] = r;
                }

                // Full sizes lookup
                const fullSizes = {};
                for (const grp of this.accBenchmarkGroups) {
                    for (const bl of grp.benchmarks) fullSizes[bl.key] = bl.fullSize;
                }

                // Determine column widths
                const modelWidth = Math.max(12, ...models.map(m => m.length + 2));
                const modeW = 8;
                const sampledW = 14;
                const benchWidth = Math.max(14, ...benchmarks.map(b => b.length + 2));

                let lines = [];
                lines.push(window.t('acc_bench.results.comparison_title'));
                lines.push('');

                // Header row
                let header = rpad('', benchWidth) + rpad(window.t('acc_bench.results.text_export.mode'), modeW) + rpad(window.t('acc_bench.results.text_export.sampled'), sampledW);
                for (const m of models) header += pad(m, modelWidth);
                lines.push(header);
                lines.push('-'.repeat(benchWidth + modeW + sampledW + models.length * modelWidth));

                // Data rows
                for (const b of benchmarks) {
                    // Get sample info from first available result for this benchmark
                    const sample = models.map(m => lookup[m]?.[b]).find(r => r);
                    const total = sample?.total || 0;
                    const full = fullSizes[b] || 0;
                    const isFull = total >= full;
                    const mode = isFull
                        ? window.t('acc_bench.results.text_export.full')
                        : window.t('acc_bench.results.text_export.sample');
                    const sampledStr = isFull ? String(full) : (total + '/' + full);

                    let row = rpad(b.toUpperCase(), benchWidth) + rpad(mode, modeW) + rpad(sampledStr, sampledW);
                    for (const m of models) {
                        const r = lookup[m]?.[b];
                        row += pad(r ? (r.accuracy * 100).toFixed(1) + '%' : '-', modelWidth);
                    }
                    lines.push(row);
                }

                // Detail section per model
                lines.push('');
                lines.push(window.t('acc_bench.results.text_export.detail'));
                for (const m of models) {
                    lines.push('');
                    lines.push(
                        window.t('acc_bench.results.text_export.model')
                            .replace('{model}', () => m)
                    );
                    lines.push(rpad(window.t('acc_bench.results.text_export.benchmark'), 16) + pad(window.t('acc_bench.results.text_export.accuracy'), 10) + pad(window.t('acc_bench.results.text_export.correct'), 10) + pad(window.t('acc_bench.results.text_export.total'), 8) + pad('Time(s)', 10) + pad(window.t('acc_bench.results.text_export.think'), 8) + pad('MaxTok', 9));
                    lines.push('-'.repeat(71));
                    for (const r of this.accAllResults.filter(r => r.model_id === m)) {
                        lines.push(
                            rpad(r.benchmark.toUpperCase(), 16) +
                            pad((r.accuracy * 100).toFixed(1) + '%', 10) +
                            pad(r.correct, 10) +
                            pad(r.total, 8) +
                            pad(r.time_s, 10) +
                            pad(r.thinking_used
                                ? window.t('acc_bench.results.text_export.yes')
                                : window.t('acc_bench.results.text_export.no'), 8) +
                            pad(r.external ? '-' : (r.max_tokens || '-'), 9)
                        );
                        if (r.external) {
                            lines.push(
                                window.t('acc_bench.results.text_export.external_detail')
                                    .replace('{valid}', r.valid_response_count)
                                    .replace('{total}', r.total)
                                    .replace('{rate}', (r.valid_response_rate * 100).toFixed(1))
                                    .replace('{accuracy}', (r.valid_answer_accuracy * 100).toFixed(1))
                                    .replace('{empty}', r.empty_content_count)
                                    .replace('{truncated}', r.truncated_count)
                                    .replace('{timeout}', r.timeout_count)
                                    .replace('{http}', r.http_error_count)
                                    .replace('{connection}', r.connection_error_count)
                                    .replace('{invalid}', r.invalid_response_count)
                                    .replace('{parse}', r.parse_error_count)
                            );
                        } else if (r.truncated_count > 0) {
                            lines.push('  ' + this.accLocalTruncationLine(r));
                        }
                    }
                }

                return lines.join('\n');
            },

            accCopyText() {
                const text = this.accBuildText();
                const onSuccess = () => {
                    this.accCopied = true;
                    setTimeout(() => { this.accCopied = false; }, 2000);
                };
                if (navigator.clipboard && navigator.clipboard.writeText) {
                    navigator.clipboard.writeText(text).then(onSuccess).catch(() => {
                        const ta = document.getElementById('accTextarea');
                        if (ta) { ta.select(); document.execCommand('copy'); onSuccess(); }
                    });
                } else {
                    const ta = document.getElementById('accTextarea');
                    if (ta) { ta.select(); document.execCommand('copy'); onSuccess(); }
                }
            },

            accDownloadResult(r, format) {
                const filename = `${r.model_id}_${r.benchmark}.${format}`;
                let content, mime;
                const qr = r.question_results || [];

                if (format === 'json') {
                    const exportData = {
                        model_id: r.model_id,
                        benchmark: r.benchmark,
                        accuracy: r.accuracy,
                        correct: r.correct,
                        total: r.total,
                        time_s: r.time_s,
                        thinking_used: r.thinking_used || false,
                        max_tokens: r.max_tokens,
                        category_scores: r.category_scores || null,
                        questions: qr,
                    };
                    if (r.external) {
                        Object.assign(exportData, {
                            valid_response_count: r.valid_response_count,
                            empty_content_count: r.empty_content_count,
                            truncated_count: r.truncated_count,
                            timeout_count: r.timeout_count,
                            http_error_count: r.http_error_count,
                            connection_error_count: r.connection_error_count,
                            invalid_response_count: r.invalid_response_count,
                            parse_error_count: r.parse_error_count,
                            wrong_count: r.wrong_count,
                            valid_response_rate: r.valid_response_rate,
                            valid_answer_accuracy: r.valid_answer_accuracy,
                            reliability_warning: r.reliability_warning,
                        });
                    } else if (r.truncated_count !== undefined) {
                        Object.assign(exportData, {
                            truncated_count: r.truncated_count,
                            truncated_correct_count: r.truncated_correct_count,
                            finished_count: r.finished_count,
                            finished_accuracy: r.finished_accuracy,
                        });
                    }
                    content = JSON.stringify(exportData, null, 2);
                    mime = 'application/json';
                } else if (format === 'csv') {
                    const esc = s => '"' + (s || '').replace(/"/g, '""') + '"';
                    const lines = [r.external
                        ? 'id,category,status,correct,expected,predicted,finish_reason,reasoning_fields,prompt_tokens,completion_tokens,error_message,question,raw_response,time_s'
                        : 'id,category,correct,expected,predicted,question,raw_response,time_s,finish_reason,completion_tokens'];
                    for (const q of qr) {
                        if (r.external) {
                            lines.push([
                                q.id, esc(q.category || ''), esc(q.status || ''), q.correct,
                                esc(q.expected), esc(q.predicted), esc(q.finish_reason || ''),
                                esc((q.reasoning_fields_nonempty || []).join('|')),
                                q.prompt_tokens || 0, q.completion_tokens || 0,
                                esc(q.error_message || ''), esc(q.question),
                                esc(q.raw_response), q.time_s,
                            ].join(','));
                        } else {
                            lines.push([q.id, esc(q.category || ''), q.correct, esc(q.expected), esc(q.predicted), esc(q.question), esc(q.raw_response), q.time_s, esc(q.finish_reason || ''), q.completion_tokens ?? ''].join(','));
                        }
                    }
                    content = lines.join('\n');
                    mime = 'text/csv';
                } else {
                    const lines = [
                        window.t('acc_bench.results.text_export.model')
                            .replace('{model}', () => r.model_id),
                        window.t('acc_bench.results.text_export.benchmark_line')
                            .replace('{benchmark}', () => r.benchmark.toUpperCase()),
                        window.t('acc_bench.results.text_export.accuracy_line')
                            .replace('{accuracy}', (r.accuracy * 100).toFixed(1))
                            .replace('{correct}', r.correct)
                            .replace('{total}', r.total),
                        window.t('acc_bench.results.text_export.time_line')
                            .replace('{seconds}', r.time_s),
                        '',
                    ];
                    if (r.external) {
                        lines.splice(4, 0,
                            window.t('acc_bench.results.text_export.valid_responses_line')
                                .replace('{valid}', r.valid_response_count)
                                .replace('{total}', r.total)
                                .replace('{rate}', (r.valid_response_rate * 100).toFixed(1)),
                            window.t('acc_bench.results.text_export.valid_answer_accuracy_line')
                                .replace('{accuracy}', (r.valid_answer_accuracy * 100).toFixed(1)),
                            window.t('acc_bench.results.text_export.external_summary')
                                .replace('{empty}', r.empty_content_count)
                                .replace('{truncated}', r.truncated_count)
                                .replace('{timeout}', r.timeout_count)
                                .replace('{http}', r.http_error_count)
                                .replace('{connection}', r.connection_error_count)
                                .replace('{invalid}', r.invalid_response_count)
                                .replace('{parse}', r.parse_error_count)
                        );
                    } else if (r.truncated_count > 0) {
                        lines.splice(4, 0, this.accLocalTruncationLine(r));
                    }
                    for (const q of qr) {
                        const label = r.external ? (q.status || 'invalid_response').toUpperCase() : (q.correct ? 'CORRECT' : 'WRONG');
                        lines.push(
                            window.t('acc_bench.results.text_export.question_header')
                                .replace('{id}', q.id)
                                .replace('{label}', () => label)
                        );
                        if (q.category) {
                            lines.push(
                                window.t('acc_bench.results.text_export.category_line')
                                    .replace('{category}', () => q.category)
                            );
                        }
                        if (q.finish_reason && (r.external || q.finish_reason !== 'stop')) {
                            lines.push(
                                window.t('acc_bench.results.text_export.finish_reason_line')
                                    .replace('{reason}', () => q.finish_reason)
                            );
                        }
                        if (r.external && (q.reasoning_fields_nonempty || []).length) {
                            lines.push(
                                window.t('acc_bench.results.text_export.reasoning_fields_line')
                                    .replace('{fields}', () => q.reasoning_fields_nonempty.join(', '))
                            );
                        }
                        if (r.external && q.error_message) {
                            lines.push(
                                window.t('acc_bench.results.text_export.error_line')
                                    .replace('{error}', () => q.error_message)
                            );
                        }
                        lines.push(
                            window.t('acc_bench.results.text_export.question_line')
                                .replace('{question}', () => q.question || '')
                        );
                        lines.push(
                            window.t('acc_bench.results.text_export.expected_line')
                                .replace('{expected}', () => q.expected)
                        );
                        lines.push(
                            window.t('acc_bench.results.text_export.predicted_line')
                                .replace('{predicted}', () => q.predicted)
                        );
                        lines.push(
                            window.t('acc_bench.results.text_export.raw_response_line')
                                .replace('{response}', () => q.raw_response
                                    || window.t('acc_bench.results.text_export.empty_value'))
                        );
                        lines.push(
                            window.t('acc_bench.results.text_export.time_line')
                                .replace('{seconds}', q.time_s)
                        );
                        lines.push('');
                    }
                    content = lines.join('\n');
                    mime = 'text/plain';
                }

                const blob = new Blob([content], { type: mime });
                const url = URL.createObjectURL(blob);
                const a = document.createElement('a');
                a.href = url;
                a.download = filename;
                a.click();
                URL.revokeObjectURL(url);
            },

            // Log viewer functions
            filteredLogContent() {
                const LEVELS = ['TRACE', 'DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'];
                const minIdx = LEVELS.indexOf(this.logMinLevel);
                if (minIdx <= 0) return this.logContent;
                const levelRe = /^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3} - \S+ - (TRACE|DEBUG|INFO|WARNING|ERROR|CRITICAL) - /;
                let visible = true;
                return this.logContent.split('\n').filter(line => {
                    const m = line.match(levelRe);
                    if (m) visible = LEVELS.indexOf(m[1]) >= minIdx;
                    return visible;
                }).join('\n');
            },

            get logWindow() {
                return window.OmlxLogs.visibleRange(
                    this.logRows.length, this.logScrollTop, this.logViewportHeight,
                    this.logRowHeight, LOG_OVERSCAN
                );
            },

            get visibleLogRows() {
                const frame = this.logWindow;
                return this.logRows.slice(frame.start, frame.end);
            },

            get logSelectedRow() {
                if (!this.logSelectedKey) return null;
                return this.logRows.find(row => row.key === this.logSelectedKey) || null;
            },

            get logOccurrences() {
                return window.OmlxLogs.occurrenceWindow(
                    this.logSelectedRow ? this.logSelectedRow.occurrences : []
                );
            },

            logLevelTone(level) {
                const rank = window.OmlxLogs.levelRank(level);
                if (rank >= 5) return 'log-level--critical';
                if (rank === 4) return 'log-level--error';
                if (rank === 3) return 'log-level--warning';
                if (rank === 2) return 'log-level--info';
                if (rank === 1) return 'log-level--debug';
                return '';
            },

            logMemoryChips(row) {
                if (!row || !row.memory) return [];
                return window.OmlxLogs.memoryGuardChips(row.memory, {
                    usage: window.t('logs.memory.usage'),
                    watermark: window.t('logs.memory.watermark'),
                    ceiling: window.t('logs.memory.ceiling'),
                    peak: window.t('logs.memory.peak'),
                });
            },

            // The two levers the guard suggests, as jumps to their settings sections.
            get logMemoryActions() {
                return [
                    { section: 'settings-resource', label: window.t('logs.action.raise_tier') },
                    { section: 'settings-generation', label: window.t('logs.action.reduce_context') },
                ];
            },

            openLogAction(section) {
                this.setSettingsTab('global');
                this.$nextTick(() => this.settingsGoToSection(section));
            },

            ingestLogText(text, totalLines) {
                if (!window.OmlxLogs) return;
                const anchor = this.logAnchor();
                this._logRecords = window.OmlxLogs.parseLogText(text, totalLines);
                this.rebuildLogRows();
                this.restoreLogAnchor(anchor);
            },

            rebuildLogRows() {
                this.logRows = window.OmlxLogs.aggregateLogRows(this._logRecords, this.logMinLevel, this.logRows);
                if (this.logSelectedKey && !this.logRows.some(row => row.key === this.logSelectedKey)) {
                    this.logSelectedKey = '';
                }
            },

            // The row at the top of the window, so a poll that drops lines off the
            // front does not move what the reader is looking at.
            logAnchor() {
                const row = this.logRows[this.logWindow.start];
                return row ? { key: row.key, index: this.logWindow.start } : null;
            },

            restoreLogAnchor(anchor) {
                if (!anchor || this.logAutoScroll) return;
                const index = this.logRows.findIndex(row => row.key === anchor.key);
                const viewport = this.$refs.logViewport;
                if (index < 0 || index === anchor.index || !viewport) return;
                viewport.scrollTop = Math.max(0, viewport.scrollTop + (index - anchor.index) * this.logRowHeight);
                this.logScrollTop = viewport.scrollTop;
            },

            setLogMinLevel(level) {
                this.logMinLevel = level;
                this.logSelectedKey = '';
                this.rebuildLogRows();
                this.$nextTick(() => this.scrollLogToEdge());
            },

            setLogView(view) {
                this.logView = view;
                this.$nextTick(() => {
                    this.measureLogViewport();
                    this.measureLogRowHeight();
                    this.scrollLogToEdge();
                });
            },

            changeLogFile() {
                this.logSelectedKey = '';
                this.logRows = [];
                this.loadLogs();
            },

            selectLogRow(row) {
                this.logSelectedKey = row && this.logSelectedKey !== row.key ? row.key : '';
            },

            measureLogViewport() {
                const viewport = this.$refs.logViewport;
                if (!viewport || !viewport.clientHeight) return;
                this.logViewportHeight = viewport.clientHeight;
                this.logScrollTop = viewport.scrollTop;
            },

            // Rows have one fixed height; take it from a real row so a font
            // size change cannot desynchronise the window.
            measureLogRowHeight() {
                const row = this.$refs.logViewport?.querySelector('.log-row');
                if (row && row.offsetHeight) this.logRowHeight = row.offsetHeight;
            },

            onLogScroll(event) {
                this.logScrollTop = event.target.scrollTop;
                if (event.target.clientHeight) this.logViewportHeight = event.target.clientHeight;
            },

            // Bottom while auto-scroll is on, otherwise the top.
            scrollLogToEdge() {
                for (const el of [this.$refs.logViewport, this.$refs.logTextarea]) {
                    if (el) el.scrollTop = this.logAutoScroll ? el.scrollHeight : 0;
                }
                if (this.$refs.logViewport) this.logScrollTop = this.$refs.logViewport.scrollTop;
            },

            async loadLogs() {
                this.logLoading = true;
                this.logError = '';

                try {
                    const params = new URLSearchParams({
                        lines: this.logLines.toString(),
                    });
                    if (this.logFile && this.logFile !== 'server.log') {
                        params.append('file', this.logFile);
                    }

                    const response = await fetch(`/admin/api/logs?${params}`);

                    if (response.ok) {
                        const data = await response.json();
                        this.logContent = data.logs || '';
                        this.logTotalLines = data.total_lines;
                        this.logAvailableFiles = data.available_files || ['server.log'];
                        this.logLastUpdated = new Date().toLocaleTimeString();
                        this.ingestLogText(this.logContent, data.total_lines);

                        this.$nextTick(() => {
                            this.measureLogViewport();
                            this.measureLogRowHeight();
                            if (this.logAutoScroll) this.scrollLogToEdge();
                        });
                    } else if (response.status === 401) {
                        window.location.href = '/admin';
                    } else {
                        const data = await response.json();
                        this.logError = data.detail || window.t('js.error.load_logs_failed');
                    }
                } catch (err) {
                    console.error('Failed to load logs:', err);
                    this.logError = window.t('js.error.load_logs_failed');
                } finally {
                    this.logLoading = false;
                }
            },

            startLogRefresh() {
                this.stopLogRefresh();  // Clear existing timer

                if (this.logRefreshInterval > 0) {
                    this.logAutoRefresh = true;
                    this._logRefreshTimer = setInterval(() => {
                        this.loadLogs();
                    }, this.logRefreshInterval * 1000);
                }
            },

            stopLogRefresh() {
                if (this._logRefreshTimer) {
                    clearInterval(this._logRefreshTimer);
                    this._logRefreshTimer = null;
                }
                this.logAutoRefresh = false;
            },

            restartLogRefresh() {
                if (this.mainTab === 'logs') {
                    this.startLogRefresh();
                }
            },

            // Parse cache size string (e.g., "10GB") to percent of SSD total capacity
            parseCacheToPercent(cacheStr, totalBytes) {
                if (!cacheStr || cacheStr === 'auto' || !totalBytes || totalBytes === 0) {
                    return 10; // Default 10%
                }

                const match = cacheStr.match(/^(\d+(?:\.\d+)?)\s*(GB|MB|TB)?$/i);
                if (!match) return 10;

                let bytes = parseFloat(match[1]);
                const unit = (match[2] || 'GB').toUpperCase();

                if (unit === 'TB') bytes *= 1024 * 1024 * 1024 * 1024;
                else if (unit === 'GB') bytes *= 1024 * 1024 * 1024;
                else if (unit === 'MB') bytes *= 1024 * 1024;

                const percent = Math.round((bytes / totalBytes) * 100);
                return Math.min(100, percent);
            },

            // Convert percent to cache size string
            percentToCacheString(percent, totalBytes) {
                if (!totalBytes || totalBytes === 0) return 'auto';
                const bytes = Math.floor((percent / 100) * totalBytes);
                const gb = Math.floor(bytes / (1024 * 1024 * 1024));
                return `${gb}GB`;
            },

            // Helper: parse GB from a settings string like "68GB", "1TB", "512MB"
            _parseSettingsGB(val) {
                if (!val) return null;
                const match = val.match(/^(\d+(?:\.\d+)?)\s*(GB|MB|TB)?$/i);
                if (!match) return null;
                let num = parseFloat(match[1]);
                const unit = (match[2] || 'GB').toUpperCase();
                if (unit === 'TB') return Math.round(num * 1024);
                if (unit === 'MB') return Math.round(num / 1024);
                return Math.round(num);
            },

            // Memory guard tier → live hard ceiling (GB) for the selected tier.
            // Mirrors ProcessMemoryEnforcer._get_hard_limit_bytes:
            //   static_ceiling  = total - tier.static_reserve
            //   dynamic_ceiling = omlx_phys + free + inactive + active * ratio
            //   final = min(static, dynamic, metal_cap)
            // The static / dynamic inputs come from the global-settings
            // response and reflect the moment that response was fetched.
            // Warning shown below the breakdown when the kernel
            // iogpu.wired_limit_mb is lower than what oMLX asked Metal
            // to allow at start. Returns an HTML string with the exact
            // sysctl command the user can paste into Terminal, or "" when
            // the kernel cap is fine.
            // True when the kernel iogpu.wired_limit_mb (or Apple default
            // working set) caps oMLX below its desired static ceiling.
            get memoryGuardShowWiredLimitWarning() {
                const sys = this.globalSettings.system || {};
                const kernelBytes = sys.iogpu_wired_limit_bytes || 0;
                const requestedBytes = sys.omlx_wired_limit_request_bytes || 0;
                if (kernelBytes <= 0 || requestedBytes <= 0) return false;
                return kernelBytes < requestedBytes;
            },

            // Red bold warning text (no copy button). The button is a
            // separate sibling in the template so Alpine can wire @click.
            get memoryGuardWiredLimitWarningHTML() {
                if (!this.memoryGuardShowWiredLimitWarning) return '';
                const sys = this.globalSettings.system;
                const kernelGB = (sys.iogpu_wired_limit_bytes / (1024 ** 3)).toFixed(1);
                const template = window.t('settings.resource.guard_tier.wired_limit_warning');
                return template.replaceAll(
                    '{kernel}',
                    `<strong>${kernelGB} GB</strong>`,
                );
            },

            // The sysctl command rendered in the dark bold <code> chip.
            get memoryGuardWiredLimitCommand() {
                if (!this.memoryGuardShowWiredLimitWarning) return '';
                const requested = this.globalSettings.system.omlx_wired_limit_request_bytes;
                const requestedMB = Math.ceil(requested / (1024 ** 2));
                return `sudo sysctl iogpu.wired_limit_mb=${requestedMB}`;
            },

            // 2-second "Copied!" affordance after the clipboard button is
            // pressed. Reset by the same setTimeout so it's harmless if
            // the user clicks rapidly.
            wiredLimitCopied: false,

            copyWiredLimitCommand(text = this.memoryGuardWiredLimitCommand) {
                if (!text) return;
                const onSuccess = () => {
                    this.wiredLimitCopied = true;
                    setTimeout(() => { this.wiredLimitCopied = false; }, 2000);
                };
                if (navigator.clipboard && navigator.clipboard.writeText) {
                    navigator.clipboard.writeText(text).then(onSuccess).catch(() => {
                        onSuccess();
                    });
                } else {
                    onSuccess();
                }
            },

            // Description text shown next to the Memory guard tier dropdown.
            // Each tier says how much memory it leaves for other apps; the
            // server computes it (ProcessMemoryEnforcer) for this Mac.
            get memoryGuardTierDescription() {
                const tier = this.globalSettings.memory?.memory_guard_tier || 'balanced';
                if (tier === 'custom') {
                    const gb = Number(
                        this.globalSettings.memory?.memory_guard_custom_ceiling_gb || 0
                    ).toFixed(1);
                    return window
                        .t('settings.resource.guard_tier.description_custom')
                        .replace('{custom_gb}', gb);
                }
                const preview = this.globalSettings.system?.memory_guard_preview?.[tier];
                const reserveGB = Number((preview?.reserve_bytes || 0) / 1024 ** 3).toFixed(1);
                return window
                    .t('settings.resource.guard_tier.description.' + tier)
                    .replace('{reserve}', `${reserveGB} GB`);
            },

            // Breakdown line from the server preview. For reserve tiers:
            // `Free X + inactive Y (+ Z of other apps' memory) - reserve R ->
            // ceiling C`. For custom: `Custom ceiling X GB -> effective
            // ceiling C` after the server's static / Metal clamp.
            get memoryGuardBreakdownHTML() {
                const sys = this.globalSettings.system || {};
                const GB = 1024 ** 3;
                const tier = this.globalSettings.memory?.memory_guard_tier || 'balanced';
                const preview = sys.memory_guard_preview?.[tier];
                if (!preview) return '';
                const bold = (bytes) => `<strong>${Number(bytes / GB).toFixed(1)} GB</strong>`;

                if (tier === 'custom') {
                    const custom =
                        Number(this.globalSettings.memory?.memory_guard_custom_ceiling_gb || 0) * GB;
                    const limits = [preview.static_bytes, preview.metal_cap_bytes].filter((v) => v > 0);
                    const ceiling = Math.max(0, Math.min(custom, ...limits));
                    const kernelBinds =
                        preview.metal_cap_bytes > 0 &&
                        ceiling === preview.metal_cap_bytes &&
                        ceiling < custom;
                    return window
                        .t(
                            kernelBinds
                                ? 'settings.resource.guard_tier.breakdown_custom_kernel_limit'
                                : 'settings.resource.guard_tier.breakdown_custom'
                        )
                        .replace('{custom_gb}', bold(custom))
                        .replace('{ceiling}', bold(ceiling));
                }

                const key = preview.binding === 'metal_cap'
                    ? 'settings.resource.guard_tier.breakdown_kernel_limit'
                    : 'settings.resource.guard_tier.breakdown';
                return window
                    .t(key)
                    .replace('{free}', bold(preview.free_bytes))
                    .replace('{inactive}', bold(preview.inactive_bytes))
                    .replace('{other}', bold(preview.other_apps_bytes))
                    .replace('{reserve}', bold(preview.reserve_bytes))
                    .replace('{ceiling}', bold(preview.ceiling_bytes));
            },

            // Computed hot cache size in GB (for manual input)
            get hotCacheSizeGB() {
                const val = this.globalSettings.cache?.hot_cache_max_size;
                if (val && val !== '0') {
                    const parsed = this._parseSettingsGB(val);
                    if (parsed !== null) return parsed;
                }
                if (this.hotCachePercent === 0) return 0;
                const totalBytes = this.globalSettings.system?.total_memory_bytes || 0;
                const bytes = Math.floor((this.hotCachePercent / 100) * totalBytes);
                return Math.floor(bytes / (1024 * 1024 * 1024));
            },

            // Update hot cache from manual GB input
            updateHotCacheFromInput(gbValue) {
                const gb = parseInt(gbValue) || 0;
                if (gb === 0) {
                    this.hotCachePercent = 0;
                    this.globalSettings.cache.hot_cache_max_size = '0';
                } else {
                    const totalBytes = this.globalSettings.system?.total_memory_bytes || 0;
                    if (totalBytes > 0) {
                        const bytes = gb * 1024 * 1024 * 1024;
                        this.hotCachePercent = Math.min(50, Math.max(1, Math.round((bytes / totalBytes) * 100)));
                    }
                    this.globalSettings.cache.hot_cache_max_size = `${gb}GB`;
                }
            },

            // Computed cache size in GB (for manual input)
            get cacheSizeGB() {
                const val = this.globalSettings.cache?.ssd_cache_max_size;
                if (val === 'auto') {
                    return Math.round((this.globalSettings.cache.ssd_cache_auto_size_bytes || 0) / 1024 ** 3);
                }
                if (val) {
                    const parsed = this._parseSettingsGB(val);
                    if (parsed !== null) return parsed;
                }
                const totalBytes = this.globalSettings.system?.ssd_total_bytes || 0;
                if (!totalBytes) return 0;
                const bytes = Math.floor((this.cachePercent / 100) * totalBytes);
                return Math.round(bytes / (1024 * 1024 * 1024));
            },

            // Update cache from slider
            updateCacheFromSlider() {
                const totalBytes = this.globalSettings.system?.ssd_total_bytes || 0;
                this.globalSettings.cache.ssd_cache_max_size = this.percentToCacheString(this.cachePercent, totalBytes);
            },

            // Update cache from manual GB input
            updateCacheFromInput(gbValue) {
                const gb = parseInt(gbValue) || 0;
                this.globalSettings.cache.ssd_cache_max_size = `${gb}GB`;

                // Update percent slider
                const totalBytes = this.globalSettings.system?.ssd_total_bytes || 0;
                if (totalBytes > 0) {
                    const bytes = gb * 1024 * 1024 * 1024;
                    this.cachePercent = Math.min(100, Math.round((bytes / totalBytes) * 100));
                }
            },

            // Parse hot cache size string to percent of total memory
            normalizeHotCacheMaxSize(value) {
                const normalized = String(value ?? '').trim();
                if (!normalized || normalized.toLowerCase() === 'auto') return '0';
                return normalized;
            },

            parseHotCacheToPercent(hotCacheStr, totalBytes) {
                if (!hotCacheStr || hotCacheStr === '0' || !totalBytes || totalBytes === 0) {
                    return 0;
                }
                const match = hotCacheStr.match(/^(\d+(?:\.\d+)?)\s*(GB|MB|TB)?$/i);
                if (!match) return 0;

                let bytes = parseFloat(match[1]);
                const unit = (match[2] || 'GB').toUpperCase();
                if (unit === 'TB') bytes *= 1024 * 1024 * 1024 * 1024;
                else if (unit === 'GB') bytes *= 1024 * 1024 * 1024;
                else if (unit === 'MB') bytes *= 1024 * 1024;

                const percent = Math.round((bytes / totalBytes) * 100);
                return Math.min(50, Math.max(0, percent));
            },

            // Update hot cache setting from slider
            updateHotCacheFromSlider() {
                if (this.hotCachePercent === 0) {
                    this.globalSettings.cache.hot_cache_max_size = '0';
                } else {
                    const totalBytes = this.globalSettings.system?.total_memory_bytes || 0;
                    const bytes = Math.floor((this.hotCachePercent / 100) * totalBytes);
                    const gb = Math.floor(bytes / (1024 * 1024 * 1024));
                    this.globalSettings.cache.hot_cache_max_size = gb > 0 ? `${gb}GB` : '0';
                }
            },

            // Get formatted hot cache size for display
            getHotCacheDisplay() {
                if (this.hotCachePercent === 0) return '0GB';
                const totalBytes = this.globalSettings.system?.total_memory_bytes || 0;
                const bytes = Math.floor((this.hotCachePercent / 100) * totalBytes);
                const gb = Math.floor(bytes / (1024 * 1024 * 1024));
                return `${gb}GB`;
            },

            // Filter + sort models
            get sortedModels() {
                return [...this.filterModelsByName(this.models, this.modelSearch)].sort((a, b) => {
                    // Favorites always sort first, regardless of the active column.
                    const favDiff = (b.is_favorite ? 1 : 0) - (a.is_favorite ? 1 : 0);
                    if (favDiff !== 0) return favDiff;

                    let aVal, bVal;

                    switch (this.sortBy) {
                        case 'id':
                            aVal = (a.display_name || a.id || '').toLowerCase();
                            bVal = (b.display_name || b.id || '').toLowerCase();
                            break;
                        case 'type':
                            aVal = (a.model_type || 'llm').toLowerCase();
                            bVal = (b.model_type || 'llm').toLowerCase();
                            break;
                        case 'size':
                            aVal = a.estimated_size || 0;
                            bVal = b.estimated_size || 0;
                            break;
                        case 'loaded':
                            aVal = a.loaded ? 1 : 0;
                            bVal = b.loaded ? 1 : 0;
                            break;
                        case 'pinned':
                            aVal = a.pinned ? 1 : 0;
                            bVal = b.pinned ? 1 : 0;
                            break;
                        case 'is_default':
                            aVal = a.is_default ? 1 : 0;
                            bVal = b.is_default ? 1 : 0;
                            break;
                        case 'is_hidden':
                            aVal = a.is_hidden ? 1 : 0;
                            bVal = b.is_hidden ? 1 : 0;
                            break;
                        default:
                            return 0;
                    }

                    if (aVal < bVal) return this.sortOrder === 'asc' ? -1 : 1;
                    if (aVal > bVal) return this.sortOrder === 'asc' ? 1 : -1;
                    return 0;
                });
            },

            toggleSort(column) {
                if (this.sortBy === column) {
                    this.sortOrder = this.sortOrder === 'asc' ? 'desc' : 'asc';
                } else {
                    this.sortBy = column;
                    this.sortOrder = 'asc';
                }
                this.persistSort('omlx_models_sort_by', this.sortBy, 'omlx_models_sort_order', this.sortOrder);
            },

            resetSort() {
                this.sortBy = MODELS_SORT_DEFAULT.by;
                this.sortOrder = MODELS_SORT_DEFAULT.order;
                try {
                    localStorage.removeItem('omlx_models_sort_by');
                    localStorage.removeItem('omlx_models_sort_order');
                } catch (e) { /* storage disabled */ }
            },

            get isModelsSortDefault() {
                return this.sortBy === MODELS_SORT_DEFAULT.by
                    && this.sortOrder === MODELS_SORT_DEFAULT.order;
            },

            // ---- Manager (Browse Models > Local) filter + sort ----

            startManagerStatusRefresh() {
                this.stopManagerStatusRefresh();
                this._managerStatusTimer = setInterval(() => {
                    if (this.mainTab === 'models' && this.modelsTab === 'manager' && !document.hidden) {
                        this.loadModels();
                    }
                }, 5000);
            },

            stopManagerStatusRefresh() {
                if (this._managerStatusTimer) {
                    clearInterval(this._managerStatusTimer);
                    this._managerStatusTimer = null;
                }
            },

            managerModelInfo(name) {
                return this.models.find(m => m.id === name);
            },

            filterModelsByName(list, query) {
                const q = (query || '').trim().toLowerCase();
                if (!q) return list;
                return list.filter(m => {
                    const id = (m.id || m.name || '').toLowerCase();
                    const display = (m.display_name || '').toLowerCase();
                    const alias = (
                        (m.settings && m.settings.model_alias)
                        || (this.managerModelInfo(m.name) && this.managerModelInfo(m.name).settings
                            && this.managerModelInfo(m.name).settings.model_alias)
                        || ''
                    ).toLowerCase();
                    return id.includes(q) || display.includes(q) || alias.includes(q);
                });
            },

            get sortedManagerModels() {
                const list = this.filterModelsByName(this.hfModels, this.managerSearch);
                return [...list].sort((a, b) => {
                    // Favorites always sort first, regardless of the active column.
                    const aFav = this.managerModelInfo(a.name)?.is_favorite ? 1 : 0;
                    const bFav = this.managerModelInfo(b.name)?.is_favorite ? 1 : 0;
                    if (aFav !== bFav) return bFav - aFav;

                    let aVal, bVal;
                    switch (this.managerSortBy) {
                        case 'name':
                            aVal = (a.display_name || a.name || '').toLowerCase();
                            bVal = (b.display_name || b.name || '').toLowerCase();
                            break;
                        case 'type':
                            aVal = (this.managerModelInfo(a.name)?.model_type || 'llm').toLowerCase();
                            bVal = (this.managerModelInfo(b.name)?.model_type || 'llm').toLowerCase();
                            break;
                        case 'size':
                            aVal = a.size || 0;
                            bVal = b.size || 0;
                            break;
                        case 'loaded':
                            aVal = this.managerModelInfo(a.name)?.loaded ? 1 : 0;
                            bVal = this.managerModelInfo(b.name)?.loaded ? 1 : 0;
                            break;
                        default:
                            return 0;
                    }
                    if (aVal < bVal) return this.managerSortOrder === 'asc' ? -1 : 1;
                    if (aVal > bVal) return this.managerSortOrder === 'asc' ? 1 : -1;
                    return 0;
                });
            },

            toggleManagerSort(column) {
                if (this.managerSortBy === column) {
                    this.managerSortOrder = this.managerSortOrder === 'asc' ? 'desc' : 'asc';
                } else {
                    this.managerSortBy = column;
                    this.managerSortOrder = 'asc';
                }
                this.persistSort('omlx_manager_sort_by', this.managerSortBy, 'omlx_manager_sort_order', this.managerSortOrder);
            },

            resetManagerSort() {
                this.managerSortBy = MANAGER_SORT_DEFAULT.by;
                this.managerSortOrder = MANAGER_SORT_DEFAULT.order;
                try {
                    localStorage.removeItem('omlx_manager_sort_by');
                    localStorage.removeItem('omlx_manager_sort_order');
                } catch (e) { /* storage disabled */ }
            },

            get isManagerSortDefault() {
                return this.managerSortBy === MANAGER_SORT_DEFAULT.by
                    && this.managerSortOrder === MANAGER_SORT_DEFAULT.order;
            },

            persistSort(byKey, byVal, orderKey, orderVal) {
                try {
                    localStorage.setItem(byKey, byVal);
                    localStorage.setItem(orderKey, orderVal);
                } catch (e) { /* storage disabled */ }
            },

            // Deeplink from a manager row to that model's settings card (modal).
            openModelSettingsFromManager(name) {
                const model = this.managerModelInfo(name);
                if (model) this.openModelSettings(model);
            },

            // Theme select
            setTheme(theme) {
                this.theme = theme;
                localStorage.setItem(THEME_STORAGE_KEY, this.theme);
                this.applyTheme();
            },

            setEnhancedReadability(enabled) {
                this.enhancedReadability = enabled;
                localStorage.setItem(ENHANCED_READABILITY_KEY, enabled ? 'on' : 'off');
                if (enabled) {
                    document.documentElement.setAttribute('data-enhanced-readability', '');
                } else {
                    document.documentElement.removeAttribute('data-enhanced-readability');
                }
            },

            // =================================================================
            // Custom theme
            // =================================================================
            initCustomThemeEditor() {
                if (this._customThemeReady) return;
                this._customThemeReady = true;
                this.customThemeDefaults = window.OmlxCustomTheme.defaults();
                this.fillCustomThemeDraft();
            },

            fillCustomThemeDraft(theme = this.customThemeStored) {
                const draft = { light: {}, dark: {} };
                for (const mode of ['light', 'dark']) {
                    for (const token of window.OmlxCustomTheme.TOKENS) {
                        draft[mode][token] = theme[mode]?.[token]
                            || this.customThemeDefaults[mode][token] || '';
                    }
                }
                this.customThemeDraft = draft;
            },

            get customThemeActive() {
                return ['light', 'dark'].some(mode => Object.keys(this.customThemeStored[mode]).length > 0);
            },

            themeTokenValid(mode, token) {
                return window.OmlxCustomTheme.normalizeHex(this.customThemeDraft[mode]?.[token]) !== null;
            },

            themeTokenColor(mode, token) {
                return window.OmlxCustomTheme.normalizeHex(this.customThemeDraft[mode]?.[token])
                    || this.customThemeDefaults[mode][token] || '#000000';
            },

            themeTokenChanged(mode, token) {
                return this.themeTokenColor(mode, token) !== this.customThemeDefaults[mode][token];
            },

            customThemeOverrides() {
                const overrides = { light: {}, dark: {} };
                for (const mode of ['light', 'dark']) {
                    for (const token of window.OmlxCustomTheme.TOKENS) {
                        const color = this.themeTokenColor(mode, token);
                        if (color !== this.customThemeDefaults[mode][token]) overrides[mode][token] = color;
                    }
                }
                return overrides;
            },

            get customThemeDirty() {
                return JSON.stringify(this.customThemeOverrides()) !== JSON.stringify(this.customThemeStored);
            },

            get customThemeInputsValid() {
                return ['light', 'dark'].every(mode =>
                    window.OmlxCustomTheme.TOKENS.every(token => this.themeTokenValid(mode, token)))
                    && this.themeContrastFailures.length === 0;
            },

            // Column chrome uses stock colors so editing a surface never flips a column.
            themeModeColor(mode, token) {
                const stock = this.customThemeDefaults[mode] && this.customThemeDefaults[mode][token];
                return stock || this.themeTokenColor(mode, token);
            },

            themeModeHeadStyle(mode) {
                const color = token => this.themeModeColor(mode, token);
                return `background:${color('bg-primary')}; border-color:${color('border-normal')}; color:${color('text-secondary')};`;
            },

            themeModeCellStyle(mode, surface = 'bg-primary') {
                const color = token => this.themeModeColor(mode, token);
                return `--theme-cell-bg:${color('bg-primary')}; --theme-cell-fg:${color('text-primary')};`
                    + ` --theme-cell-border:${color('border-normal')}; --theme-cell-placeholder:${color('text-muted')};`
                    + ` --theme-cell-surface:${color(surface)}; --theme-cell-line:${color('border-faint')};`
                    + ` --theme-cell-icon:${color('text-tertiary')}; --theme-cell-icon-hover:${color('text-primary')};`
                    + ` --theme-cell-hover:${color('bg-tertiary')}; --theme-cell-ring:${color('focus-ring-color')};`;
            },

            // Tokens plus badge parts as opaque hex; read by the preview and the contrast checks.
            themeDrawColors(mode) {
                const api = window.OmlxCustomTheme;
                const stock = this.customThemeDefaults[mode];
                const colors = Object.fromEntries(api.TOKENS.map(token => [token, this.themeTokenColor(mode, token)]));
                const page = colors['bg-primary'];
                for (const status of api.STATUS) {
                    const badge = colors[status] === stock[status]
                        ? Object.fromEntries(['soft', 'line', 'text'].map(part => [part, api.flatten(stock[`${status}-${part}`], page)]))
                        : api.badgeColors(mode, colors[status], page);
                    for (const [part, color] of Object.entries(badge)) colors[`${status}-${part}`] = color;
                }
                return colors;
            },

            // The only contrast check: the server stores any #rrggbb it gets.
            themeContrastChecks(mode) {
                return window.OmlxCustomTheme.contrastChecks(this.themeDrawColors(mode));
            },

            // The lowest failing pair per foreground, in both modes, with the token to fix.
            get themeContrastFailures() {
                return ['light', 'dark'].flatMap(mode => {
                    const lowest = {};
                    for (const check of this.themeContrastChecks(mode)) {
                        if (!check.ok && !(lowest[check.foreground]?.ratio <= check.ratio)) lowest[check.foreground] = check;
                    }
                    // A status badge's text is derived; its status color is the field to change.
                    const field = token => window.OmlxCustomTheme.STATUS.find(status => token === `${status}-text`) || token;
                    return Object.values(lowest).map(check => ({ ...check, mode, token: field(check.foreground) }));
                });
            },

            themeContrastLabel(token) {
                const status = token.match(/^(\w+)-(soft|text)$/);
                if (status && window.OmlxCustomTheme.STATUS.includes(status[1])) {
                    return window.t(`settings.theme.contrast.badge_${status[2]}`)
                        .replace('{status}', window.t(`settings.theme.token.${status[1]}`));
                }
                return window.t(`settings.theme.token.${token}`);
            },

            themeContrastMessage(failure) {
                return window.t('settings.theme.contrast.pair')
                    .replace('{mode}', window.t(`settings.theme.${failure.mode}`))
                    .replace('{foreground}', this.themeContrastLabel(failure.foreground))
                    .replace('{background}', this.themeContrastLabel(failure.background))
                    .replace('{ratio}', failure.ratio.toFixed(2))
                    .replace('{floor}', String(failure.floor));
            },

            themeTokenFlagged(mode, token) {
                return !this.themeTokenValid(mode, token) || this.themeContrastFailures
                    .some(failure => failure.mode === mode && failure.token === token);
            },

            normalizeThemeInput(mode, token) {
                const text = String(this.customThemeDraft[mode][token] ?? '').trim();
                if (!text) {
                    this.customThemeDraft[mode][token] = this.customThemeDefaults[mode][token];
                    return;
                }
                const hex = window.OmlxCustomTheme.normalizeHex(text);
                if (hex) this.customThemeDraft[mode][token] = hex;
            },

            resetThemeToken(mode, token) {
                this.customThemeDraft[mode][token] = this.customThemeDefaults[mode][token];
            },

            // Redrawn by x-effect whenever a color it reads changes, and on resize.
            drawThemePreview(canvas, mode) {
                const preview = window.OmlxThemePreview;
                if (!canvas._resize) {
                    canvas._resize = new ResizeObserver(() => this.drawThemePreview(canvas, mode));
                    canvas._resize.observe(canvas);
                }
                const status = Object.fromEntries(window.OmlxCustomTheme.STATUS.map(name => [name, window.t(`settings.theme.token.${name}`)]));
                canvas._regions = preview.drawPreview(canvas, this.themeDrawColors(mode), {
                    mode,
                    sans: getComputedStyle(document.body).fontFamily,
                    hover: canvas._hover,
                    labels: {
                        ...preview.LABELS,
                        version: canvas.dataset.version,
                        heading: window.t('settings.theme.heading'),
                        subtitle: window.t('settings.theme.preview_subtitle'),
                        port: window.t('settings.theme.preview_port'),
                        link: window.t('settings.theme.preview_link'),
                        danger: window.t('settings.theme.preview_danger'),
                        hover: window.t('settings.theme.preview_hover'),
                        save: window.t('settings.save.button'),
                        tabStatus: window.t('navbar.tab.status'),
                        tabSettings: window.t('navbar.tab.settings'),
                        status,
                    },
                });
            },

            themePreviewRegion(canvas, event) {
                const scale = window.OmlxThemePreview.CARD_W / canvas.clientWidth;
                return window.OmlxThemePreview.regionAt(canvas._regions || [], event.offsetX * scale, event.offsetY * scale);
            },

            hoverThemePreview(canvas, mode, event) {
                const region = event && this.themePreviewRegion(canvas, event);
                if (region === canvas._hover) return;
                canvas._hover = region;
                canvas.style.cursor = region ? 'pointer' : '';
                this.drawThemePreview(canvas, mode);
            },

            focusThemeToken(mode, event) {
                const token = this.themePreviewRegion(event.currentTarget, event)?.[4];
                const field = token && document.getElementById(`theme-token-${mode}-${token}`);
                if (!field) return;
                field.focus();
                field.select();
            },

            async saveCustomTheme(overrides) {
                const api = window.OmlxCustomTheme;
                const theme = api.sanitize(overrides);
                this.customThemeSaving = true;
                this.customThemeError = '';
                this.customThemeSaved = false;
                try {
                    const response = await fetch('/admin/api/global-settings', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ ui_custom_theme: api.isEmpty(theme) ? null : theme }),
                    });
                    if (!response.ok) throw new Error(await response.text() || response.statusText);
                    const clean = api.apply(theme);
                    this.customThemeStored = clean;
                    window._customTheme = api.isEmpty(clean) ? null : clean;
                    this.fillCustomThemeDraft();
                    return true;
                } catch (error) {
                    this.customThemeError = window.t('settings.theme.save_failed');
                    console.error('Failed to save custom theme:', error);
                    return false;
                } finally {
                    this.customThemeSaving = false;
                }
            },

            async applyCustomTheme() {
                if (!this.customThemeInputsValid) return;
                if (!(await this.saveCustomTheme(this.customThemeOverrides()))) return;
                this.customThemeSaved = true;
                clearTimeout(this._customThemeSavedTimer);
                this._customThemeSavedTimer = setTimeout(() => { this.customThemeSaved = false; }, 2500);
            },

            discardCustomThemeDraft() {
                this.customThemeError = '';
                this.fillCustomThemeDraft();
            },

            // Fills the dark fields only; Apply still runs the contrast check.
            generateDarkCustomTheme() {
                const api = window.OmlxCustomTheme;
                const light = Object.fromEntries(api.TOKENS.map(token => [token, this.themeTokenColor('light', token)]));
                this.customThemeDraft.dark = api.darkFromLight(light);
            },

            // The full palette, so an agent sees every token, not only the overrides.
            async copyCustomThemeJson() {
                const theme = { light: {}, dark: {} };
                for (const mode of ['light', 'dark']) {
                    for (const token of window.OmlxCustomTheme.TOKENS) {
                        theme[mode][token] = this.themeTokenColor(mode, token);
                    }
                }
                this.customThemeJson = JSON.stringify(theme, null, 2);
                this.customThemeJsonError = '';
                this.customThemeJsonCopied = false;
                this.customThemeJsonCopyBlocked = false;
                try {
                    await navigator.clipboard.writeText(this.customThemeJson);
                    this.customThemeJsonCopied = true;
                    clearTimeout(this._customThemeJsonCopiedTimer);
                    this._customThemeJsonCopiedTimer = setTimeout(() => { this.customThemeJsonCopied = false; }, 2000);
                } catch (error) {
                    // Plain-http LAN access has no clipboard; leave the JSON selected instead.
                    console.debug('Clipboard unavailable:', error);
                    this.customThemeJsonCopyBlocked = true;
                    this.$nextTick(() => {
                        this.$refs.customThemeJsonField.focus();
                        this.$refs.customThemeJsonField.select();
                    });
                }
            },

            // Fills the fields only; Apply still runs the contrast check.
            async loadThemeImage(event) {
                const file = event.target.files?.[0];
                event.target.value = '';
                if (!file) return;
                const preview = window.OmlxThemePreview;
                const api = window.OmlxCustomTheme;
                this.themeImageError = '';
                let theme = null;
                try {
                    theme = api.sanitize(JSON.parse(preview.readTextChunk(new Uint8Array(await file.arrayBuffer()), preview.KEYWORD)));
                } catch (error) {
                    console.debug('No theme in the image:', error);
                }
                if (!theme || api.isEmpty(theme)) {
                    this.themeImageError = window.t('settings.theme.image_no_theme');
                    return;
                }
                this.fillCustomThemeDraft(theme);
            },

            async saveThemePreviewImage(version) {
                if (this.themeImageBusy) return;
                this.themeImageError = '';
                this.themeImageBusy = true;
                try {
                    // The image uses Inter in every UI language, so load it before drawing.
                    if (document.fonts?.load) {
                        await Promise.all([300, 400, 500, 600, 700, 800].map(weight =>
                            document.fonts.load(`${weight} 11px Inter`).catch(() => {})));
                    }
                    if (document.fonts?.ready) await document.fonts.ready;
                    const blob = await window.OmlxThemePreview.png({
                        theme: { light: this.themeDrawColors('light'), dark: this.themeDrawColors('dark') },
                        groups: window.OmlxCustomTheme.GROUPS,
                        version,
                    });
                    const link = document.createElement('a');
                    const now = new Date();
                    const pad = value => String(value).padStart(2, '0');
                    const stamp = `${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}${pad(now.getHours())}${pad(now.getMinutes())}`;
                    link.href = URL.createObjectURL(blob);
                    link.download = `omlx-theme-${stamp}.png`;
                    document.body.appendChild(link);
                    link.click();
                    link.remove();
                    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
                } catch (error) {
                    console.error('Failed to save the theme image:', error);
                    this.themeImageError = window.t('settings.theme.image_failed');
                } finally {
                    this.themeImageBusy = false;
                }
            },

            // Overwrites only the tokens in the JSON; Apply still runs the contrast check.
            importCustomThemeJson() {
                const api = window.OmlxCustomTheme;
                let clean;
                try {
                    clean = api.sanitize(JSON.parse(this.customThemeJson));
                } catch (error) {
                    clean = { light: {}, dark: {} };
                }
                if (api.isEmpty(clean)) {
                    this.customThemeJsonError = window.t('settings.theme.json.invalid');
                    return;
                }
                this.customThemeJsonError = '';
                this.customThemeJsonCopyBlocked = false;
                for (const mode of ['light', 'dark']) Object.assign(this.customThemeDraft[mode], clean[mode]);
            },

            resetCustomTheme() {
                this.showCustomThemeRestoreConfirm = true;
            },

            cancelCustomThemeRestore() {
                this.showCustomThemeRestoreConfirm = false;
            },

            async confirmCustomThemeRestore() {
                this.showCustomThemeRestoreConfirm = false;
                await this.saveCustomTheme(null);
            },

            // =================================================================
            // Theme pack
            // =================================================================
            get installedThemePacks() {
                const packs = this.globalSettings.ui.installed_theme_packs;
                return Array.isArray(packs) ? packs.filter(pack => typeof pack === 'string' && pack) : [];
            },

            get themePackSaved() {
                const pack = this.globalSettings.ui.theme_pack;
                return typeof pack === 'string' ? pack : '';
            },

            get themePackDirty() {
                return this.themePackDraft !== this.themePackSaved;
            },

            syncThemePackSelect() {
                const select = this.$refs?.themePackSelect;
                if (select && select.value !== this.themePackDraft) select.value = this.themePackDraft;
            },

            themePackEmptyHint() {
                const base = this.globalSettings.base_path || '~/.omlx';
                return window.t('settings.theme.pack.empty')
                    .replace('{path}', `${base}/themes/<name>/theme.css`);
            },

            // Every page links the pack before first paint, so a save reloads the page.
            async applyThemePack() {
                if (this.themePackSaving || !this.themePackDirty) return;
                this.themePackSaving = true;
                this.themePackError = '';
                const pack = this.themePackDraft || null;
                try {
                    const response = await fetch('/admin/api/global-settings', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ ui_theme_pack: pack }),
                    });
                    if (!response.ok) throw new Error(await response.text() || response.statusText);
                    this.globalSettings.ui.theme_pack = pack;
                    window.location.reload();
                } catch (error) {
                    this.themePackDraft = this.themePackSaved;
                    this.$nextTick(() => this.syncThemePackSelect());
                    this.themePackError = window.t('settings.theme.pack.save_failed');
                    console.error('Failed to save theme pack:', error);
                } finally {
                    this.themePackSaving = false;
                }
            },

            openCustomThemeSettings() {
                this.setSettingsTab('theme');
                window.scrollTo({ top: 0 });
            },

            applyTheme() {
                // Clean up existing listener
                if (this.systemThemeListener) {
                    window.matchMedia('(prefers-color-scheme: dark)').removeEventListener('change', this.systemThemeListener);
                    this.systemThemeListener = null;
                }

                if (this.theme === 'auto') {
                    // Detect system theme
                    const prefersDark = window.matchMedia('(prefers-color-scheme: dark)').matches;
                    this.activeTheme = prefersDark ? 'dark' : 'light';
                    document.documentElement.setAttribute('data-theme', this.activeTheme);

                    // Add listener for system theme changes
                    this.systemThemeListener = (e) => {
                        this.activeTheme = e.matches ? 'dark' : 'light';
                        document.documentElement.setAttribute('data-theme', this.activeTheme);
                    };
                    window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', this.systemThemeListener);
                } else {
                    // Use explicit theme
                    this.activeTheme = this.theme;
                    document.documentElement.setAttribute('data-theme', this.activeTheme);
                }
            },

            // =================================================================
            // HuggingFace Mirror Settings
            // =================================================================

            openHfMirrorModal() {
                this.hfMirrorEndpoint = this.globalSettings.huggingface.endpoint || '';
                this.showHfMirrorModal = true;
            },

            async saveHfToken(token) {
                try {
                    const response = await fetch('/admin/api/global-settings', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ hf_token: token }),
                    });
                    if (response.ok) {
                        this.globalSettings.huggingface.token_set = !!token;
                        this.hfTokenInput = '';
                        this.uploadTokenValidated = false;
                    } else if (response.status === 401) {
                        window.location.href = '/admin';
                    } else {
                        const data = await response.json();
                        alert(this.formatApiError(data.detail) || window.t('js.error.save_failed'));
                    }
                } catch (err) {
                    console.error('Failed to save HF token:', err);
                }
            },

            async saveHfMirrorEndpoint() {
                this.hfMirrorSaving = true;
                try {
                    const response = await fetch('/admin/api/global-settings', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ hf_endpoint: this.hfMirrorEndpoint }),
                    });
                    if (response.ok) {
                        this.globalSettings.huggingface.endpoint = this.hfMirrorEndpoint;
                        this.showHfMirrorModal = false;
                    } else if (response.status === 401) {
                        window.location.href = '/admin';
                    } else {
                        const data = await response.json();
                        alert(this.formatApiError(data.detail) || window.t('js.error.save_failed'));
                    }
                } catch (err) {
                    console.error('Failed to save HF mirror endpoint:', err);
                } finally {
                    this.hfMirrorSaving = false;
                }
            },

            // =================================================================
            // HuggingFace Downloader Functions
            // =================================================================

            // Convert Hugging Face and configured mirror model URLs to owner/repo ids.
            // Leave plain repository IDs and other input unchanged for model lookup.
            hfRepoIdFromInput(value) {
                const raw = String(value ?? '').trim();
                const officialLink = /^(?:(?:https?:)?\/\/)?(?:www\.)?(?:huggingface\.co|hf\.co)\/([^/?#\s]+\/[^/?#\s]+)/i;
                const officialMatch = raw.match(officialLink);
                if (officialMatch) return officialMatch[1];

                const endpoint = String(this.globalSettings?.huggingface?.endpoint ?? '').trim();
                if (endpoint) {
                    try {
                        const mirror = new URL(/^[a-z][a-z0-9+.-]*:\/\//i.test(endpoint)
                            ? endpoint : `https://${endpoint}`);
                        const escape = text => text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
                        const prefix = mirror.pathname.split('/').filter(Boolean).map(escape).join('/');
                        const pathPrefix = prefix ? `(?:${prefix}/)?` : '';
                        const mirrorLink = new RegExp(
                            `^(?:(?:https?:)?//)?(?:www\\.)?${escape(mirror.host)}/${pathPrefix}([^/?#\\s]+/[^/?#\\s]+)`,
                            'i',
                        );
                        const mirrorMatch = raw.match(mirrorLink);
                        if (mirrorMatch) return mirrorMatch[1];
                    } catch {
                        // Ignore invalid mirror settings and keep the official hosts.
                    }
                }
                return raw;
            },

            startHFDownload() {
                const repoId = this.hfRepoIdFromInput(this.hfRepoId);
                if (!repoId) return;
                this.hfRepoId = repoId;
                this.openModelDetail(repoId, 'files');
            },

            async submitHFDownload(files) {
                const repoId = this.hfModelDetail?.repo_id;
                if (!repoId) return;

                this.hfError = '';
                this.hfSuccess = '';
                this.hfDownloading = true;
                const controller = new AbortController();
                const timeoutId = setTimeout(() => controller.abort(), 15000);

                try {
                    const response = await fetch('/admin/api/hf/download', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({
                            repo_id: repoId,
                            files,
                        }),
                        signal: controller.signal,
                    });

                    if (response.ok) {
                        const { [repoId.toLowerCase()]: _done, ...updates } = this.hfUpdates;
                        this.hfUpdates = updates;
                        this.hfSuccess = window.t('js.success.download_started').replace('{repo_id}', repoId);
                        if (this.hfRepoId.trim().toLowerCase() === repoId.toLowerCase()) this.hfRepoId = '';
                        if (this.hfModelDetail?.repo_id === repoId) this.closeModelDetail();
                        await this.loadHFTasks();
                        this.startHFRefresh();
                        setTimeout(() => { this.hfSuccess = ''; }, 5000);
                    } else if (response.status === 401) {
                        window.location.href = '/admin';
                    } else {
                        const data = await response.json().catch(() => ({}));
                        this.hfError = data.detail || window.t('js.error.start_download_failed');
                    }
                } catch (err) {
                    if (err.name === 'AbortError') {
                        this.hfError = window.t('js.error.hf_timeout');
                    } else {
                        this.hfError = window.t('js.error.start_download_connection');
                    }
                    console.error('Failed to start download:', err);
                } finally {
                    clearTimeout(timeoutId);
                    this.hfDownloading = false;
                }
            },

            async loadHFTasks() {
                try {
                    const response = await fetch('/admin/api/hf/tasks');
                    if (response.ok) {
                        const data = await response.json();
                        this.hfTasks = data.tasks || [];

                        // Stop refresh if no active downloads
                        const hasActive = this.hfTasks.some(t =>
                            t.status === 'pending' || t.status === 'downloading');
                        if (!hasActive) {
                            this.stopHFRefresh();
                            // Refresh model lists when all downloads finish
                            if (this.hfTasks.some(t => t.status === 'completed')) {
                                await this.loadHFModels();
                                await this.loadModels();
                            }
                        }

                    } else if (response.status === 401) {
                        window.location.href = '/admin';
                    }
                } catch (err) {
                    console.error('Failed to load HF tasks:', err);
                }
            },

            async loadHFModels() {
                try {
                    const response = await fetch('/admin/api/hf/models');
                    if (response.ok) {
                        const data = await response.json();
                        this.hfModels = data.models || [];
                        this.hfModelsLoaded = true;
                    } else if (response.status === 401) {
                        window.location.href = '/admin';
                    }
                } catch (err) {
                    console.error('Failed to load HF models:', err);
                }
            },

            // Folders the downloader writes, which an update check can compare.
            get hfUpdateRepoIds() {
                return this.hfModels
                    .filter(m => m.repo_id && m.source_type === 'local')
                    .map(m => m.repo_id);
            },

            hfUpdateFor(model) {
                if (!model.repo_id || !this.isModelDownloaded(model.repo_id)) return null;
                return this.hfUpdates[model.repo_id.toLowerCase()];
            },

            async checkHFUpdates() {
                this.hfUpdatesChecking = true;
                this.hfUpdatesStatus = '';
                try {
                    const response = await fetch('/admin/api/hf/updates', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ repo_ids: this.hfUpdateRepoIds }),
                    });
                    if (response.status === 401) {
                        window.location.href = '/admin';
                        return;
                    }
                    const data = response.ok ? await response.json() : null;
                    if (!data || (data.checked && data.failed.length === data.checked)) {
                        this.hfUpdatesStatus = window.t('models.manager.update_check_failed');
                        return;
                    }
                    if (!data.checked) {
                        this.hfUpdatesStatus = window.t('models.manager.nothing_to_check');
                        return;
                    }
                    const updates = {};
                    for (const [repoId, info] of Object.entries(data.updates)) {
                        updates[repoId.toLowerCase()] = info;
                    }
                    this.hfUpdates = updates;
                    const count = Object.keys(updates).length;
                    const status = [count
                        ? window.t('models.manager.updates_found').replace('{count}', count)
                        : window.t('models.manager.no_updates')];
                    if (data.failed.length) {
                        status.push(window.t('models.manager.update_check_partial').replace('{count}', data.failed.length));
                    }
                    this.hfUpdatesStatus = status.join(' · ');
                } catch (err) {
                    this.hfUpdatesStatus = window.t('models.manager.update_check_failed');
                    console.error('Failed to check for model updates:', err);
                } finally {
                    this.hfUpdatesChecking = false;
                }
            },

            async cancelHFDownload(taskId) {
                try {
                    const response = await fetch(`/admin/api/hf/cancel/${taskId}`, {
                        method: 'POST',
                    });
                    if (response.ok) {
                        await this.loadHFTasks();
                    }
                } catch (err) {
                    console.error('Failed to cancel download:', err);
                }
            },

            async retryHFDownload(taskId) {
                try {
                    const response = await fetch(`/admin/api/hf/retry/${taskId}`, {
                        method: 'POST',
                    });
                    if (response.ok) {
                        await this.loadHFTasks();
                        this.startHFRefresh();
                    } else {
                        const data = await response.json().catch(() => ({}));
                        this.hfError = data.detail || window.t('js.error.retry_failed');
                        setTimeout(() => { this.hfError = ''; }, 5000);
                    }
                } catch (err) {
                    console.error('Failed to retry download:', err);
                }
            },

            async removeHFTask(taskId) {
                try {
                    const response = await fetch(`/admin/api/hf/task/${taskId}`, {
                        method: 'DELETE',
                    });
                    if (response.ok) {
                        await this.loadHFTasks();
                    }
                } catch (err) {
                    console.error('Failed to remove task:', err);
                }
            },

            async deleteHFModel(modelName) {
                this.hfDeleteConfirm = null;
                try {
                    const response = await fetch(`/admin/api/hf/models/${encodeURIComponent(modelName)}`, {
                        method: 'DELETE',
                    });
                    if (response.ok) {
                        await this.loadHFModels();
                        await this.loadModels();
                    } else {
                        const data = await response.json();
                        this.hfError = data.detail || window.t('js.error.delete_model_failed');
                        setTimeout(() => { this.hfError = ''; }, 5000);
                    }
                } catch (err) {
                    console.error('Failed to delete model:', err);
                    this.hfError = window.t('js.error.delete_model_connection');
                    setTimeout(() => { this.hfError = ''; }, 5000);
                }
            },

            startHFRefresh() {
                this.stopHFRefresh();
                this._hfRefreshTimer = setInterval(() => {
                    this.loadHFTasks();
                }, 500);
            },

            stopHFRefresh() {
                if (this._hfRefreshTimer) {
                    clearInterval(this._hfRefreshTimer);
                    this._hfRefreshTimer = null;
                }
            },

            formatProgress(task) {
                const pct = Math.round(task.progress || 0);
                const dlGB = (task.downloaded_size / (1024 ** 3)).toFixed(1);
                const totalGB = (task.total_size / (1024 ** 3)).toFixed(1);
                const base = `${pct}% \u00b7 ${dlGB} GB / ${totalGB} GB \u00b7 ${this.formatSpeed(task)}`;
                const eta = this.formatEta(task.eta_seconds);
                return eta ? `${base} \u00b7 ${eta}` : base;
            },

            formatEta(seconds) {
                if (seconds == null) return '';
                const h = Math.floor(seconds / 3600);
                const m = Math.floor((seconds % 3600) / 60);
                const s = seconds % 60;
                const time = h > 0 ? `${h}h ${m}m` : m > 0 ? `${m}m ${s}s` : `${s}s`;
                return window.t('models.queue.eta').replace('{time}', time);
            },

            formatSpeed(task) {
                const bps = task.speed_bps || 0;
                const units = ['B/s', 'KB/s', 'MB/s', 'GB/s', 'TB/s'];
                let value = bps;
                let unit = 0;
                while (value >= 1024 && unit < units.length - 1) {
                    value /= 1024;
                    unit += 1;
                }
                const digits = unit === 0 || value >= 100 ? 0 : 1;
                return `${value.toFixed(digits)} ${units[unit]}`;
            },

            // =================================================================
            // oQ Quantization Functions
            // =================================================================

            async loadOQModels() {
                try {
                    const response = await fetch('/admin/api/oq/models');
                    if (response.ok) {
                        const data = await response.json();
                        this.oqModels = data.models || [];
                        this.oqAllModels = data.all_models || [];
                        this.oqModelsLoaded = true;
                    }
                } catch (err) {
                    console.error('Failed to load quantizable models:', err);
                }
            },

            oqOutputOptions() {
                return {
                    model_path: this.oqSelectedModelPath,
                    oq_level: this.oqLevel,
                    group_size: 64,
                    text_only: this.oqTextOnly,
                    dtype: this.oqDtype,
                    preserve_mtp: this.oqSelectedModelHasMtp() && this.oqPreserveMtp,
                    mtp_assistant_model_path: this.oqMtpAssistantCandidates().some(m => m.path === this.oqMtpAssistantPath)
                        ? this.oqMtpAssistantPath : '',
                    preserve_ngram_table: this.oqPreservesNgram(),
                };
            },

            async startOQQuantization() {
                if (!this.oqSelectedModelPath || this.oqStarting) return;
                this.oqError = '';
                this.oqSuccess = '';
                this.oqStarting = true;
                try {
                    const payload = {
                        ...this.oqOutputOptions(),
                        sensitivity_model_path: this.oqSensitivityModelPath,
                    };
                    if (this.oqPrecision !== 'oq') {
                        payload.enhanced = true;
                        payload.hadamard = this.oqPrecision === 'oqh';
                        payload.imatrix_reuse_cache = this.oqeReuseImatrixCache;
                        payload.imatrix_cache_path = this.oqeImatrixCachePath.trim();
                        payload.imatrix_strict = this.oqeStrictImatrix;
                    }
                    if (this.oqPrecision === 'oqh') payload.search_helpers = this.oqSearchHelperIds;
                    const response = await fetch('/admin/api/oq/start', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify(payload),
                    });
                    const data = await response.json().catch(() => ({}));
                    if (response.ok) {
                        const model = this.oqModels.find(m => m.path === this.oqSelectedModelPath);
                        const name = model ? model.name : this.oqSelectedModelPath;
                        this.oqSuccess = window.t('models.oq.quantization_started').replace('{name}', name).replace('{model}', this.oqLevelLabel(this.oqLevel));
                        await this.loadOQTasks();
                        this.startOQRefresh();
                        setTimeout(() => { this.oqSuccess = ''; }, 5000);
                    } else {
                        this.oqError = data.detail || window.t('js.error.start_quantization_failed');
                    }
                } catch (err) {
                    this.oqError = window.t('js.error.connection_error');
                } finally {
                    this.oqStarting = false;
                }
            },

            async loadOQTasks() {
                try {
                    const response = await fetch('/admin/api/oq/tasks');
                    if (response.ok) {
                        const data = await response.json();
                        this.oqTasks = data.tasks || [];
                        const hasActive = this.oqTasks.some(t =>
                            ['pending', 'loading', 'quantizing', 'saving'].includes(t.status));
                        if (!hasActive) {
                            this.stopOQRefresh();
                            if (this.oqTasks.some(t => t.status === 'completed')) {
                                await this.loadHFModels();
                                await this.loadModels();
                                await this.loadOQModels();
                            }
                        }
                    }
                } catch (err) {
                    console.error('Failed to load oQ tasks:', err);
                }
            },

            async cancelOQTask(taskId) {
                try {
                    await fetch(`/admin/api/oq/cancel/${taskId}`, { method: 'POST' });
                    await this.loadOQTasks();
                } catch (err) {
                    console.error('Failed to cancel oQ task:', err);
                }
            },

            async removeOQTask(taskId) {
                try {
                    await fetch(`/admin/api/oq/task/${taskId}`, { method: 'DELETE' });
                    await this.loadOQTasks();
                } catch (err) {
                    console.error('Failed to remove oQ task:', err);
                }
            },

            startOQRefresh() {
                this.stopOQRefresh();
                this._oqRefreshTimer = setInterval(() => {
                    this.loadOQTasks();
                }, 2000);
            },

            stopOQRefresh() {
                if (this._oqRefreshTimer) {
                    clearInterval(this._oqRefreshTimer);
                    this._oqRefreshTimer = null;
                }
            },

            formatOQProgress(task) {
                const pct = Math.round(task.progress || 0);
                const label = task.progress_detail || task.phase || task.status;
                return `${pct}% · ${label}`;
            },

            formatOQElapsed(task) {
                if (!task.started_at) return '';
                const now = task.completed_at || (Date.now() / 1000);
                const elapsed = now - task.started_at;
                const mins = Math.floor(elapsed / 60);
                const secs = Math.floor(elapsed % 60);
                return `${mins}:${String(secs).padStart(2, '0')}`;
            },

            oqSensitivityModelCandidates() {
                if (!this.oqSelectedModelPath) return [];
                const source = this.oqModels.find(m => m.path === this.oqSelectedModelPath);
                if (!source) return [];
                return this.oqAllModels.filter(m =>
                    m.path !== this.oqSelectedModelPath &&
                    m.is_quantized &&
                    m.model_type === source.model_type
                );
            },

            oqMtpAssistantCandidates() {
                // Gemma 4 ships its MTP head as a separate gemma4_assistant
                // checkpoint; offer to merge it into the quantized output.
                // Qwen3.5/3.6 recipients can instead graft the native mtp.*
                // head out of a same-geometry donor checkpoint (e.g. the
                // base model of a fine-tune). Loose filter here; strict
                // tokenizer/geometry validation happens server-side at
                // submit.
                if (!this.oqSelectedModelPath) return [];
                const source = this.oqModels.find(m => m.path === this.oqSelectedModelPath);
                if (!source) return [];
                if (source.model_type === 'gemma4') {
                    return this.oqAllModels.filter(m => m.model_type === 'gemma4_assistant');
                }
                const family = this.oqMtpFamily(source.model_type);
                if (!family) return [];
                if (this.oqSelectedModelHasMtp() && this.oqPreserveMtp) return [];
                return this.oqAllModels.filter(m =>
                    m.path !== source.path &&
                    m.has_mtp_heads &&
                    this.oqMtpFamily(m.model_type) === family &&
                    (!m.hidden_size || !source.hidden_size || m.hidden_size === source.hidden_size)
                );
            },

            oqMtpFamily(modelType) {
                if (!modelType) return null;
                if (modelType.startsWith('qwen3_6')) return 'qwen3_6';
                if (modelType.startsWith('qwen3_5')) return 'qwen3_5';
                return null;
            },

            oqSelectedModelType() {
                const model = this.oqModels.find(m => m.path === this.oqSelectedModelPath);
                return model?.model_type || '';
            },

            oqSelectedModelHasNgramTable() {
                const type = (this.oqSelectedModelType() || '')
                    .toLowerCase().replace(/-/g, '_').replace(/_text$/, '');
                return type === 'deepseek_v41' || type === 'qwen4_exp' || type === 'qwen4_moe';
            },

            oqPreservesNgram() {
                return this.oqSelectedModelHasNgramTable() && this.oqPreserveNgram;
            },

            oqAvailableLevels() {
                return this.oqSelectedModelType() === 'deepseek_v41'
                    ? [2, 2.5, 2.7, 3, 4] : [2, 2.5, 2.7, 3, 3.5, 4, 5, 6, 8];
            },

            oqApplyModelPolicy() {
                if (this.oqSelectedModelType() !== 'deepseek_v41') return;
                if (!this.oqAvailableLevels().includes(this.oqLevel)) this.oqLevel = 4;
                this.oqDtype = 'bfloat16';
                this.oqTextOnly = false;
                if (this.oqLevel === 4) this.oqSensitivityModelPath = '';
            },

            oqLevelLabel(level) {
                return `oQ${level}${{oq: '', oqe: 'e', oqh: 'h'}[this.oqPrecision]}`;
            },

            oqSelectedModelSupportsOqh() {
                const model = this.oqModels.find(m => m.path === this.oqSelectedModelPath);
                if (!model?.oqh_supported) return false;
                return model.oqh_max_level == null || this.oqLevel < model.oqh_max_level;
            },

            oqApplyPrecisionSupport() {
                if (this.oqPrecision === 'oqh' && !this.oqSelectedModelSupportsOqh()) this.oqPrecision = 'oqe';
            },

            oqSearchHelpersShown() {
                return this.mainTab === 'models' && this.modelsTab === 'quantizer'
                    && this.oqPrecision === 'oqh';
            },

            async oqLoadSearchHelpers() {
                try {
                    const response = await fetch('/admin/api/oq/search-helpers');
                    if (!response.ok) return;
                    const helpers = (await response.json()).helpers;
                    this.oqSearchHelpers = helpers;
                    this.oqSearchHelperIds = this.oqSearchHelperIds.filter(id =>
                        helpers.some(h => h.node_id === id && h.available));
                } catch (err) {
                    console.error('Failed to load oQh search helpers:', err);
                }
            },

            oqSelectedModelIsVLM() {
                const model = this.oqModels.find(m => m.path === this.oqSelectedModelPath);
                return model?.is_vlm || false;
            },

            oqSelectedModelHasMtp() {
                const model = this.oqModels.find(m => m.path === this.oqSelectedModelPath);
                return model?.has_mtp_heads || false;
            },

            oqApplyMtpDefault() {
                if (this._oqMtpDefaultSource === this.oqSelectedModelPath) return;
                this._oqMtpDefaultSource = this.oqSelectedModelPath;
                this.oqPreserveMtp = this.oqSelectedModelHasMtp();
            },

            oqSelectedModelHasBundledDspark() {
                const model = this.oqModels.find(m => m.path === this.oqSelectedModelPath);
                return model?.has_bundled_dspark || false;
            },

            oqEstimatedMemory() {
                // Use precise estimate from API if available
                if (this.oqEstimate) {
                    // If sensitivity model selected, memory ≈ sensitivity model size × 1.5
                    if (this.oqSensitivityModelPath) {
                        const sensModel = this.oqAllModels.find(m => m.path === this.oqSensitivityModelPath);
                        if (sensModel) {
                            const bytes = Math.round(sensModel.size * 1.5) + 5 * 1024 * 1024 * 1024;
                            if (bytes > 1024 * 1024 * 1024) return (bytes / (1024 * 1024 * 1024)).toFixed(1) + ' GB';
                            return (bytes / (1024 * 1024)).toFixed(0) + ' MB';
                        }
                    }
                    return this.oqEstimate.memory_streaming_formatted || '';
                }
                // Fallback to rough model-level estimate
                const model = this.oqModels.find(m => m.path === this.oqSelectedModelPath);
                if (!model) return '';
                return model.memory_streaming?.peak_formatted || '';
            },

            oqEstimate: null,
            oqEstimateError: '',
            _oqEstimateTimer: null,

            oqEstimatedBpw() {
                return this.oqEstimate?.effective_bpw?.toFixed(1) || '';
            },

            oqEstimatedOutputSize() {
                return this.oqEstimate?.output_size_formatted || '';
            },

            oqRefreshEstimate(options = this.oqOutputOptions()) {
                // Debounce: wait 300ms after last change
                if (this._oqEstimateTimer) clearTimeout(this._oqEstimateTimer);
                const revision = (this._oqEstimateRevision || 0) + 1;
                this._oqEstimateRevision = revision;
                this.oqEstimate = null;
                this.oqEstimateError = '';
                if (!options.model_path) return;
                const params = new URLSearchParams(options);
                this._oqEstimateTimer = setTimeout(async () => {
                    try {
                        const resp = await fetch(`/admin/api/oq/estimate?${params}`);
                        const result = await resp.json();
                        if (this._oqEstimateRevision !== revision) return;
                        if (resp.ok) {
                            this.oqEstimate = result;
                        } else {
                            this.oqEstimateError = result.detail || resp.statusText
                                || window.t('js.error.connection_error');
                        }
                    } catch (e) {
                        if (this._oqEstimateRevision === revision) {
                            this.oqEstimateError = window.t('js.error.connection_error');
                        }
                    }
                }, 300);
            },

            // =================================================================
            // oQ Uploader Functions
            // =================================================================

            async validateUploadToken() {
                this.uploadError = '';
                try {
                    const response = await fetch('/admin/api/upload/validate-token', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: '{}',
                    });
                    const data = await response.json().catch(() => ({}));
                    if (response.ok) {
                        this.uploadHfUsername = data.username || '';
                        this.uploadHfOrgs = data.orgs || [];
                        this.uploadHfNamespace = this.uploadHfUsername;
                        this.uploadTokenValidated = true;
                        this.loadUploadOqModels();
                    } else {
                        this.uploadError = data.detail || window.t('models.uploader.invalid_token');
                        this.uploadTokenValidated = false;
                    }
                } catch (err) {
                    this.uploadError = window.t('js.error.connection_error');
                }
            },

            async loadUploadOqModels() {
                try {
                    const response = await fetch('/admin/api/upload/oq-models');
                    if (response.ok) {
                        const data = await response.json();
                        this.uploadOqModels = data.oq_models || [];
                        this.uploadAllModels = data.all_models || [];
                        this.uploadOqModelsLoaded = true;
                    }
                } catch (err) {
                    console.error('Failed to load oQ models for upload:', err);
                }
            },

            openUploadModal(model) {
                this.uploadModalModelPath = model.path;
                this.uploadModalModelName = model.name;
                this.uploadModalRepoId = (this.uploadHfNamespace || this.uploadHfUsername) + '/' + model.name;
                this.uploadReadmeSource = '';
                this.uploadAutoReadme = true;
                this.uploadRedownloadNotice = false;
                this.uploadPrivate = false;
                this.uploadStarting = false;
                this.uploadModalOpen = true;
            },

            async startUpload() {
                if (!this.uploadModalRepoId || this.uploadStarting) return;
                this.uploadStarting = true;
                this.uploadError = '';
                try {
                    const response = await fetch('/admin/api/upload/start', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({
                            model_path: this.uploadModalModelPath,
                            repo_id: this.uploadModalRepoId,
                            readme_source_path: this.uploadReadmeSource,
                            auto_readme: this.uploadAutoReadme,
                            redownload_notice: this.uploadRedownloadNotice && this.uploadReadmeSource === '',
                            private: this.uploadPrivate,
                        }),
                    });
                    const data = await response.json().catch(() => ({}));
                    if (response.ok) {
                        this.uploadModalOpen = false;
                        this.uploadSuccess = window.t('models.uploader.upload_queued').replace('{name}', this.uploadModalModelName);
                        await this.loadUploadTasks();
                        this.startUploadRefresh();
                        setTimeout(() => { this.uploadSuccess = ''; }, 5000);
                    } else {
                        this.uploadError = data.detail || window.t('js.error.start_upload_failed');
                    }
                } catch (err) {
                    this.uploadError = window.t('js.error.connection_error');
                } finally {
                    this.uploadStarting = false;
                }
            },

            async loadUploadTasks() {
                try {
                    const response = await fetch('/admin/api/upload/tasks');
                    if (response.ok) {
                        const data = await response.json();
                        this.uploadTasks = data.tasks || [];
                        const hasActive = this.uploadTasks.some(t =>
                            ['pending', 'uploading'].includes(t.status));
                        if (!hasActive) {
                            this.stopUploadRefresh();
                        }
                    }
                } catch (err) {
                    console.error('Failed to load upload tasks:', err);
                }
            },

            async cancelUploadTask(taskId) {
                try {
                    await fetch(`/admin/api/upload/cancel/${taskId}`, { method: 'POST' });
                    await this.loadUploadTasks();
                } catch (err) {
                    console.error('Failed to cancel upload task:', err);
                }
            },

            async removeUploadTask(taskId) {
                try {
                    await fetch(`/admin/api/upload/task/${taskId}`, { method: 'DELETE' });
                    await this.loadUploadTasks();
                } catch (err) {
                    console.error('Failed to remove upload task:', err);
                }
            },

            startUploadRefresh() {
                this.stopUploadRefresh();
                this._uploadRefreshTimer = setInterval(() => {
                    this.loadUploadTasks();
                }, 2000);
            },

            stopUploadRefresh() {
                if (this._uploadRefreshTimer) {
                    clearInterval(this._uploadRefreshTimer);
                    this._uploadRefreshTimer = null;
                }
            },

            formatUploadElapsed(task) {
                if (!task.started_at) return '';
                const now = task.completed_at || (Date.now() / 1000);
                const elapsed = now - task.started_at;
                const mins = Math.floor(elapsed / 60);
                const secs = Math.floor(elapsed % 60);
                return `${mins}:${String(secs).padStart(2, '0')}`;
            },

            // =================================================================
            // Recommended Models Functions
            // =================================================================

            async loadRecommendedModels() {
                this.hfRecommendedLoading = true;
                const controller = new AbortController();
                const timeoutId = setTimeout(() => controller.abort(), 15000);
                try {
                    const response = await fetch(`/admin/api/hf/recommended?model_format=${this.hfModelFormat}`, { signal: controller.signal });
                    if (response.ok) {
                        const data = await response.json();
                        this.hfTokenInvalid = !!data.hf_token_invalid;
                        // Attach original rank so the # column survives column-header re-sorts
                        this.hfRecommended = {
                            trending: (data.trending || []).map((m, i) => ({ ...m, rank: i + 1 })),
                            popular: (data.popular || []).map((m, i) => ({ ...m, rank: i + 1 })),
                        };
                        this.hfRecommendedLoaded = true;
                        this.hfPage.trending = 1;
                        this.hfPage.popular = 1;
                        // Default sort for trending/popular is original rank
                        this.hfTableSort = 'rank';
                        this.hfTableSortDir = 'asc';
                    } else if (response.status === 401) {
                        window.location.href = '/admin';
                    } else {
                        const data = await response.json().catch(() => ({}));
                        this.hfError = data.detail || window.t('js.error.load_recommended_failed');
                        setTimeout(() => { this.hfError = ''; }, 5000);
                    }
                } catch (err) {
                    if (err.name === 'AbortError') {
                        this.hfError = window.t('js.error.hf_timeout');
                    } else {
                        this.hfError = window.t('js.error.hf_connect_failed');
                    }
                    setTimeout(() => { this.hfError = ''; }, 5000);
                    console.error('Failed to load recommended models:', err);
                } finally {
                    clearTimeout(timeoutId);
                    this.hfRecommendedLoading = false;
                }
            },

            // The GGUF model files a task fetches, shown beside its repo.
            taskGgufFiles(task) {
                return (task.gguf_files || []).join(', ');
            },

            // The model ID a finished download serves under.
            taskModelId(task) {
                return task.gguf_model_id || task.repo_id.split('/').pop();
            },

            // Every download picks its files in the detail modal first.
            downloadRecommended(repoId) {
                this.openModelDetail(repoId, 'files');
            },

            isModelDownloaded(repoId) {
                if (!repoId) return false;
                const wanted = repoId.toLowerCase();
                const matches = item => item.repo_id?.toLowerCase() === wanted;
                // A cancelled or failed download keeps its finished files for resume.
                const unfinished = [this.hfTasks, this.msTasks].some(tasks => {
                    const latest = tasks.findLast(matches);
                    return latest && latest.status !== 'completed';
                });
                return !unfinished && this.hfModels.some(matches);
            },

            // =================================================================
            // First-run banner
            // =================================================================

            get hasUserModels() {
                return this.models.some(m => !m.virtual && !m.is_helper);
            },

            get onboardingTask() {
                return this.hfTasks.find(t => t.status === 'pending' || t.status === 'downloading') || null;
            },

            get onboardingState() {
                if (!this.onboardingStartedEmpty) return null;
                if (this.onboardingTask) return 'downloading';
                if (this.hasUserModels) return this.onboardingReadyDismissed ? null : 'ready';
                return this.onboardingDismissed ? null : 'first';
            },

            get onboardingReadyName() {
                const model = this.models.find(m => !m.virtual && !m.is_helper);
                return model ? (model.display_name || model.id) : '';
            },

            // =================================================================
            // Recommended models (hardware-aware oQ picks)
            // =================================================================

            async loadRecommendations(force = false) {
                if (this.recommendationsLoading || (this.recommendations && !force)) return;
                this.recommendationsLoading = true;
                this.recommendationsError = '';
                try {
                    const response = await fetch('/admin/api/hf/recommendations');
                    if (response.ok) {
                        this.recommendations = await response.json();
                    } else if (response.status === 401) {
                        window.location.href = '/admin';
                    } else {
                        const data = await response.json().catch(() => ({}));
                        this.recommendationsError = data.detail || window.t('models.recommend.error');
                    }
                } catch (err) {
                    this.recommendationsError = window.t('models.recommend.error');
                    console.error('Failed to load recommendations:', err);
                } finally {
                    this.recommendationsLoading = false;
                }
            },

            recGB(bytes) {
                const gb = (bytes || 0) / 1024 ** 3;
                return (gb >= 100 ? Math.round(gb) : gb.toFixed(1)) + ' GB';
            },

            recContext(tokens) {
                if (tokens >= 1024 * 1024) return Math.round(tokens / (1024 * 1024)) + 'M';
                return Math.round(tokens / 1024) + 'K';
            },

            recParams(count) {
                const b = count / 1e9;
                return (b >= 10 ? Math.round(b) : b.toFixed(1)) + 'B';
            },

            recArch(item) {
                if (!item.moe) {
                    return window.t('models.recommend.arch.dense').replace('{total}', this.recParams(item.total_params));
                }
                return window.t('models.recommend.arch.moe')
                    .replace('{total}', this.recParams(item.total_params))
                    .replace('{active}', this.recParams(item.active_params));
            },

            recDownloadsText(item) {
                return window.t('models.recommend.meta.downloads').replace('{count}', this.formatDownloads(item.downloads));
            },

            recDots(level) {
                return [1, 2, 3, 4, 5].map(i => (i <= level ? 'full' : (i - 0.5 === level ? 'half' : 'empty')));
            },

            // Share of the budget a row's weights take. Unlock rows use the raised budget.
            recMemoryShare(item) {
                const scenarios = this.recommendations.memory.scenarios;
                const usable = (item.kind ? scenarios.both : scenarios.now).usable_bytes;
                return usable > 0 ? Math.min(100, Math.round(item.resident_bytes / usable * 100)) : 100;
            },

            // Roomy, getting full, tight.
            recMemoryBarClass(item) {
                const share = this.recMemoryShare(item);
                if (share >= 85) return 'bg-red-400';
                if (share >= 60) return 'bg-orange-300';
                return 'bg-emerald-400';
            },

            recSpeedVs(item) {
                const ratio = item.relative_speed;
                const fmt = r => (r >= 10 ? r.toFixed(0) : r.toFixed(1));
                if (ratio > 1.1) {
                    return window.t('models.recommend.relative.faster')
                        .replace('{ratio}', fmt(ratio)).replace('{name}', item.base_name);
                }
                if (ratio < 0.9) {
                    return window.t('models.recommend.relative.slower')
                        .replace('{ratio}', fmt(1 / ratio)).replace('{name}', item.base_name);
                }
                return window.t('models.recommend.relative.similar').replace('{name}', item.base_name);
            },

            recNote(group, item) {
                if (group === 'bigger') {
                    return window.t('models.recommend.note.bigger')
                        .replace('{total}', this.recParams(item.total_params)).replace('{speed}', this.recSpeedVs(item));
                }
                if (group === 'precise') {
                    return window.t('models.recommend.note.precise').replace('{speed}', this.recSpeedVs(item));
                }
                if (group === 'faster') {
                    return window.t('models.recommend.note.faster').replace('{speed}', this.recSpeedVs(item));
                }
                if (item.kind === 'table_in_memory') {
                    return window.t('models.recommend.note.table_in_memory').replace('{speed}', this.recSpeedVs(item));
                }
                const best = this.recommendations.sections.best;
                const smartest = Math.max(...best.map(b => b.smarts), -Infinity);
                return window.t(item.smarts > smartest
                    ? 'models.recommend.note.smarter_than_best'
                    : 'models.recommend.note.larger_build');
            },

            recBiggerEmptyText() {
                const best = this.recommendations.sections.best;
                const smartest = Math.max(...best.map(b => b.smarts), -Infinity);
                const names = this.recommendations.sections.unlock
                    .filter(u => u.kind === 'fits' && u.smarts > smartest && !best.some(b => b.name === u.name))
                    .map(u => `${u.name} oQ${u.level}e`);
                if (!names.length) return window.t('models.recommend.bigger.empty');
                return window.t('models.recommend.bigger.empty_unlock').replace('{models}', names.join(', '));
            },

            recTask(repoId) {
                const wanted = repoId.toLowerCase();
                return this.hfTasks.findLast(t => t.repo_id?.toLowerCase() === wanted);
            },

            recState(repoId) {
                const task = this.recTask(repoId);
                if (task && (task.status === 'pending' || task.status === 'downloading')) return 'downloading';
                return this.isModelDownloaded(repoId) ? 'downloaded' : 'idle';
            },

            recDiskShort(item) {
                const free = this.recommendations?.disk?.free_bytes || 0;
                return free > 0 && item.download_bytes > free;
            },

            recChipLine() {
                const device = this.recommendations.device;
                if (!device.gpu_cores) return device.chip;
                return device.chip + ' · ' + window.t('models.recommend.gpu_cores').replace('{cores}', device.gpu_cores);
            },

            recMemoryLine() {
                return window.t('models.recommend.memory_line')
                    .replace('{memory}', this.recGB(this.recommendations.memory.total_bytes))
                    .replace('{bandwidth}', this.recommendations.device.bandwidth_gbps);
            },

            recGpuLimitText() {
                const memory = this.recommendations.memory;
                const key = memory.wired_limit_set ? 'models.recommend.chip.gpu_limit_set' : 'models.recommend.chip.gpu_limit_default';
                return window.t(key).replace('{size}', this.recGB(memory.scenarios.now.metal_cap_bytes));
            },

            // Total RAM split into what models get and what holds them back.
            recMemorySegments() {
                const memory = this.recommendations.memory;
                const now = memory.scenarios.now;
                return [
                    { key: 'usable', bytes: now.usable_bytes, cls: 'bg-emerald-500', label: 'models.recommend.bar.usable' },
                    { key: 'headroom', bytes: now.ceiling_bytes - now.usable_bytes, cls: 'bg-emerald-500/30', label: 'models.recommend.bar.headroom' },
                    { key: 'gpu', bytes: memory.static_ceiling_bytes - now.ceiling_bytes, cls: 'bg-amber-500/40', label: 'models.recommend.bar.gpu_limit' },
                    // A custom memory guard ceiling below what the tier reserve allows.
                    { key: 'custom', bytes: memory.total_bytes - memory.reserve_bytes - memory.static_ceiling_bytes, cls: 'bg-neutral-200', label: 'models.recommend.bar.custom_limit' },
                    { key: 'reserve', bytes: memory.reserve_bytes, cls: 'bg-neutral-300', label: 'models.recommend.bar.reserve' },
                ]
                    .filter(segment => segment.bytes > 64 * 1024 ** 2)
                    .map(segment => ({ ...segment, percent: segment.bytes / memory.total_bytes * 100 }));
            },

            recUnlockOpen() {
                if (this.recommendationsUnlockOpen !== null) return this.recommendationsUnlockOpen;
                return (this.recommendations?.memory?.total_bytes || 0) > 16 * 1024 ** 3;
            },

            recUnlockGain(key) {
                const scenarios = this.recommendations.memory.scenarios;
                const gain = scenarios[key].usable_bytes - scenarios.now.usable_bytes;
                return gain > 256 * 1024 ** 2 ? gain : 0;
            },

            recAggressiveReserve() {
                return this.recommendations.memory.aggressive_reserve_bytes;
            },

            recMetalPercent() {
                const memory = this.recommendations.memory;
                return Math.round(memory.scenarios.now.metal_cap_bytes / memory.total_bytes * 100);
            },

            recWiredCommand() {
                const memory = this.recommendations.memory;
                const mb = memory.suggested_wired_limit_mb;
                if (!memory.guard_enabled || mb * 1024 ** 2 <= memory.scenarios.now.metal_cap_bytes) return '';
                return `sudo sysctl iogpu.wired_limit_mb=${mb}`;
            },

            recUnlockSummary() {
                const memory = this.recommendations.memory;
                const both = memory.scenarios.both;
                return window.t('models.recommend.unlock.summary')
                    .replace('{usable}', this.recGB(both.usable_bytes))
                    .replace('{now}', this.recGB(memory.scenarios.now.usable_bytes))
                    .replace('{free}', this.recGB(memory.total_bytes - both.ceiling_bytes));
            },

            async recSetAggressive() {
                this.recommendationsApplying = true;
                try {
                    const response = await fetch('/admin/api/global-settings', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ memory_guard_tier: 'aggressive' }),
                    });
                    if (response.ok) {
                        this.globalSettings.memory.memory_guard_tier = 'aggressive';
                        await this.loadRecommendations(true);
                    } else {
                        const data = await response.json().catch(() => ({}));
                        this.hfError = data.detail || window.t('models.recommend.error');
                    }
                } catch (err) {
                    console.error('Failed to switch the memory guard tier:', err);
                } finally {
                    this.recommendationsApplying = false;
                }
            },

            getMemoryFitStatus(sizeBytes) {
                const totalBytes = this.globalSettings.system?.total_memory_bytes || 0;
                if (!totalBytes || !sizeBytes) return 'safe';
                const ratio = sizeBytes / totalBytes;
                if (ratio > 0.95) return 'danger';
                if (ratio > 0.80) return 'warning';
                return 'safe';
            },

            formatDownloads(count) {
                const compact = window.omlxCount?.eastAsian?.(count);
                if (compact != null) return compact;
                if (count >= 1000000) return (count / 1000000).toFixed(1) + 'M';
                if (count >= 1000) return (count / 1000).toFixed(1) + 'K';
                return count.toString();
            },

            // Table sort helpers for Browse Models
            sortModels(list) {
                const sortBy = this.hfTableSort;
                const dir = this.hfTableSortDir === 'asc' ? 1 : -1;
                return [...list].sort((a, b) => {
                    if (sortBy === 'rank') {
                        return dir * ((a.rank || 0) - (b.rank || 0));
                    } else if (sortBy === 'name') {
                        return dir * (a.name || '').localeCompare(b.name || '');
                    } else if (sortBy === 'downloads') {
                        return dir * ((a.downloads || 0) - (b.downloads || 0));
                    } else if (sortBy === 'likes') {
                        return dir * ((a.likes || 0) - (b.likes || 0));
                    } else if (sortBy === 'size') {
                        return dir * ((a.size || 0) - (b.size || 0));
                    } else if (sortBy === 'params') {
                        return dir * ((a.params || 0) - (b.params || 0));
                    }
                    return 0;
                });
            },

            toggleTableSort(column) {
                if (this.hfTableSort === column) {
                    this.hfTableSortDir = this.hfTableSortDir === 'asc' ? 'desc' : 'asc';
                } else {
                    this.hfTableSort = column;
                    // Name and rank read more naturally as ascending by default
                    this.hfTableSortDir = (column === 'name' || column === 'rank') ? 'asc' : 'desc';
                }
            },

            syncTableSortToDropdown() {
                const map = {
                    largest:      { col: 'size',      dir: 'desc' },
                    smallest:     { col: 'size',      dir: 'asc'  },
                    most_params:  { col: 'params',    dir: 'desc' },
                    least_params: { col: 'params',    dir: 'asc'  },
                    downloads:    { col: 'downloads', dir: 'desc' },
                    trending:     { col: 'downloads', dir: 'desc' },
                    created:      { col: 'downloads', dir: 'desc' },
                    updated:      { col: 'downloads', dir: 'desc' },
                };
                const m = map[this.hfSearchSort];
                if (m) {
                    this.hfTableSort = m.col;
                    this.hfTableSortDir = m.dir;
                }
            },

            // Pagination helpers
            getPagedModels(tab) {
                const page = this.hfPage[tab] || 1;
                const size = this.hfPageSize;
                let list;
                if (tab === 'trending') list = this.hfRecommended.trending || [];
                else if (tab === 'popular') list = this.hfRecommended.popular || [];
                else list = this.hfSearchResults || [];
                // Apply table sorting
                const sorted = this.sortModels(list);
                return sorted.slice((page - 1) * size, page * size);
            },

            getTotalPages(tab) {
                let total;
                if (tab === 'trending') total = (this.hfRecommended.trending || []).length;
                else if (tab === 'popular') total = (this.hfRecommended.popular || []).length;
                else total = (this.hfSearchResults || []).length;
                const maxPages = tab === 'search' ? 10 : 5;
                return Math.min(Math.ceil(total / this.hfPageSize), maxPages);
            },

            setPage(tab, page) {
                this.hfPage[tab] = page;
            },

            // Search
            async searchHFModels() {
                if (!this.hfSearchQuery.trim()) return;
                this.hfSearchLoading = true;
                this.hfRecommendedTab = 'search';
                this.hfPage.search = 1;
                // Sync table sort with dropdown choice so the frontend re-sort
                // does not override what the backend returned
                this.syncTableSortToDropdown();
                const controller = new AbortController();
                const timeoutId = setTimeout(() => controller.abort(), 15000);
                try {
                    const params = new URLSearchParams({
                        q: this.hfSearchQuery,
                        sort: this.hfSearchSort,
                        limit: '100',
                        model_format: this.hfModelFormat,
                    });
                    // Add filter parameters if set. Sizes use binary GiB to match
                    // _format_model_size on the backend.
                    const GIB = 1024 * 1024 * 1024;
                    if (this.hfSearchMinParams) params.set('min_params', (parseFloat(this.hfSearchMinParams) * 1e9).toString());
                    if (this.hfSearchMaxParams) params.set('max_params', (parseFloat(this.hfSearchMaxParams) * 1e9).toString());
                    if (this.hfSearchMaxSize) params.set('max_size', (parseFloat(this.hfSearchMaxSize) * GIB).toString());
                    if (this.hfSearchMinSize) params.set('min_size', (parseFloat(this.hfSearchMinSize) * GIB).toString());
                    // Wire largest/smallest sort params to backend
                    if (this.hfSearchSort === 'largest') {
                        params.set('sort_by_size', 'true');
                        params.set('sort_ascending', 'false');
                    } else if (this.hfSearchSort === 'smallest') {
                        params.set('sort_by_size', 'true');
                        params.set('sort_ascending', 'true');
                    }


                    const response = await fetch(`/admin/api/hf/search?${params}`, { signal: controller.signal });
                    if (response.ok) {
                        const data = await response.json();
                        this.hfTokenInvalid = !!data.hf_token_invalid;
                        this.hfSearchResults = data.models || [];
                        this.hfSearchLoaded = true;
                        // Save to search history
                        this.addSearchHistory(this.hfSearchQuery.trim());
                    } else if (response.status === 401) {
                        window.location.href = '/admin';
                    } else {
                        const data = await response.json().catch(() => ({}));
                        this.hfError = data.detail || window.t('js.error.search_failed');
                        setTimeout(() => { this.hfError = ''; }, 5000);
                    }
                } catch (err) {
                    if (err.name === 'AbortError') {
                        this.hfError = window.t('js.error.hf_timeout');
                    } else {
                        this.hfError = window.t('js.error.hf_connect_failed');
                    }
                    setTimeout(() => { this.hfError = ''; }, 5000);
                    console.error('Search failed:', err);
                } finally {
                    clearTimeout(timeoutId);
                    this.hfSearchLoading = false;
                }
            },

            clearHFSearchFilters() {
                this.hfSearchMinParams = '';
                this.hfSearchMaxParams = '';
                this.hfSearchMaxSize = '';
                this.hfSearchMinSize = '';
                if (this.hfSearchQuery.trim()) this.immediateSearch();
            },

            debounceSearch() {
                clearTimeout(this.hfSearchDebounceTimer);
                if (!this.hfSearchQuery.trim()) return;
                this.hfSearchDebounceTimer = setTimeout(() => this.searchHFModels(), 500);
            },

            immediateSearch() {
                clearTimeout(this.hfSearchDebounceTimer);
                this.searchHFModels();
            },

            formatParamCount(params) {
                if (!params) return null;
                if (params >= 1e12) return (params / 1e12).toFixed(1) + 'T';
                if (params >= 1e9) return (params / 1e9).toFixed(1) + 'B';
                if (params >= 1e6) return (params / 1e6).toFixed(1) + 'M';
                return params.toString();
            },

            // Search history
            addSearchHistory(query) {
                let history = this.hfSearchHistory.filter(h => h !== query);
                history.unshift(query);
                history = history.slice(0, 5);
                this.hfSearchHistory = history;
                localStorage.setItem('hfSearchHistory', JSON.stringify(history));
            },

            selectSearchHistory(query) {
                this.hfSearchQuery = query;
                this.hfSearchHistoryOpen = false;
                this.searchHFModels();
            },

            closeSearchHistory() {
                setTimeout(() => { this.hfSearchHistoryOpen = false; }, 150);
            },

            // Model detail modal
            async openModelDetail(repoId, tab = 'card') {
                this.closeModelDetail();
                const controller = new AbortController();
                this.modelDetailController = controller;
                this.hfModelDetailLoading = true;
                this.hfDetailTab = tab;
                this.hfSelectedFiles = {};
                const timeoutId = setTimeout(() => controller.abort(), 15000);
                // A download still starts when the file list does not load.
                const unavailable = (message) => {
                    if (tab !== 'files') {
                        this.hfError = message;
                        setTimeout(() => { this.hfError = ''; }, 5000);
                        return;
                    }
                    this.hfModelDetail = { repo_id: repoId, files: [], tags: [], layout: 'other',
                                           downloads: 0, likes: 0, download_all_size: 0,
                                           unavailable: message };
                };
                try {
                    const params = new URLSearchParams({ repo_id: repoId });
                    const response = await fetch(`/admin/api/hf/model-info?${params}`, { signal: controller.signal });
                    if (response.ok) {
                        const detail = await response.json();
                        if (this.modelDetailController !== controller) return;
                        this.hfModelDetail = detail;
                        this.resetHfSelection();
                    } else if (response.status === 401) {
                        window.location.href = '/admin';
                    } else {
                        const data = await response.json().catch(() => ({}));
                        if (this.modelDetailController !== controller) return;
                        unavailable(data.detail || window.t('js.error.fetch_model_info_failed'));
                    }
                } catch (err) {
                    if (this.modelDetailController !== controller) return;
                    unavailable(err.name === 'AbortError'
                        ? window.t('js.error.hf_timeout') : window.t('js.error.hf_connect_failed'));
                    console.error('Failed to fetch model info:', err);
                } finally {
                    clearTimeout(timeoutId);
                    if (this.modelDetailController === controller) {
                        this.modelDetailController = null;
                        this.hfModelDetailLoading = false;
                    }
                }
            },

            closeModelDetail() {
                this.modelDetailController?.abort();
                this.modelDetailController = null;
                this.hfModelDetail = null;
                this.hfModelDetailLoading = false;
                this.msModelDetail = null;
                this.msModelDetailLoading = false;
            },

            // A selection starts from what "download all" fetches (nothing for GGUF repos) and changed local files.
            resetHfSelection() {
                const picked = {};
                for (const file of this.hfModelDetail?.files || []) {
                    if ((file.preselected || file.outdated) && !file.local) picked[file.name] = true;
                }
                this.hfSelectedFiles = picked;
            },

            isHfFileLocked(file) {
                return file.local || (file.required && file.kind !== 'weights');
            },

            isHfFileSelected(file) {
                return !file.local && (this.isHfFileLocked(file) || !!this.hfSelectedFiles[file.name]);
            },

            hfSkipsRequired() {
                return (this.hfModelDetail?.files || [])
                    .some(file => file.required && !file.local && !this.isHfFileSelected(file));
            },

            hfLacksWeights() {
                return (this.hfModelDetail?.files || [])
                    .some(file => file.required && file.kind === 'weights' && !file.local && !file.outdated);
            },

            // A split GGUF's parts toggle together; a GGUF brings its vision projector.
            toggleHfFile(file) {
                if (this.isHfFileLocked(file)) return;
                const files = this.hfModelDetail.files;
                const on = !this.hfSelectedFiles[file.name];
                const picked = { ...this.hfSelectedFiles };
                const members = file.group ? files.filter(f => f.group === file.group) : [file];
                for (const member of members) {
                    if (!member.local) picked[member.name] = on;
                }
                const projector = on && file.mmproj && files.find(f => f.name === file.mmproj);
                if (projector && !projector.local) picked[projector.name] = true;
                this.hfSelectedFiles = picked;
            },

            hfSelectedNames() {
                return (this.hfModelDetail?.files || [])
                    .filter(file => this.isHfFileSelected(file))
                    .map(file => file.name);
            },

            // A downloaded checkpoint with Hub changes offers Update instead of the download buttons.
            hfShowsUpdate() {
                const detail = this.hfModelDetail;
                return !!(detail && !detail.unsupported_reason && detail.layout !== 'gguf'
                    && detail.update_files?.length && this.isModelDownloaded(detail.repo_id));
            },

            hfUpdateNames() {
                const names = new Set(this.hfModelDetail?.update_files || []);
                return this.hfSelectedNames().filter(name => names.has(name));
            },

            hfUpdateSize() {
                const names = new Set(this.hfUpdateNames());
                return (this.hfModelDetail?.files || [])
                    .filter(file => names.has(file.name))
                    .reduce((total, file) => total + (file.size || 0), 0);
            },

            hfSelectionSize() {
                return (this.hfModelDetail?.files || [])
                    .filter(file => this.isHfFileSelected(file))
                    .reduce((total, file) => total + (file.size || 0), 0);
            },

            // A split GGUF loads as one model: size the whole set.
            hfFileSize(file) {
                if (!file.group) return file.size || 0;
                return this.hfModelDetail.files
                    .filter(f => f.group === file.group)
                    .reduce((total, f) => total + (f.size || 0), 0);
            },

            // What "download all" still has to fetch: its files not downloaded yet.
            hfDownloadAllSize() {
                return this.hfModelDetail?.download_all_size || 0;
            },

            hfFitsDisk(bytes) {
                const free = this.hfModelDetail?.disk_free;
                return !free || bytes <= free;
            },

            formatFileSize(bytes) {
                if (!bytes) return '';
                if (bytes < 1024) return bytes + ' B';
                if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
                if (bytes < 1024 * 1024 * 1024) return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
                return (bytes / (1024 * 1024 * 1024)).toFixed(1) + ' GB';
            },

            // =================================================================
            // ModelScope Downloader Functions
            // =================================================================

            async initMsDownloader() {
                if (this.msAvailable !== null) return;
                try {
                    const response = await fetch('/admin/api/ms/status');
                    if (response.ok) {
                        const data = await response.json();
                        if (typeof data.available === 'boolean') this.msAvailable = data.available;
                    }
                } catch (err) {
                    console.error('Failed to check MS status:', err);
                }
                if (this.msAvailable !== false) {
                    await this.loadMSTasks();
                }
            },

            async startMSDownload() {
                let repoId = this.msRepoId.trim();
                if (!repoId) return;

                // Default owner to mlx-community if not specified
                if (!repoId.includes('/')) {
                    repoId = 'mlx-community/' + repoId;
                }

                this.msError = '';
                this.msSuccess = '';
                this.msDownloading = true;
                const controller = new AbortController();
                const timeoutId = setTimeout(() => controller.abort(), 20000);

                try {
                    const response = await fetch('/admin/api/ms/download', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({
                            model_id: repoId,
                            ms_token: this.msToken || '',
                        }),
                        signal: controller.signal,
                    });

                    if (response.ok) {
                        this.msSuccess = window.t('js.success.download_started').replace('{repo_id}', repoId);
                        this.msRepoId = '';
                        await this.loadMSTasks();
                        this.startMSRefresh();
                        setTimeout(() => { this.msSuccess = ''; }, 5000);
                    } else if (response.status === 401) {
                        window.location.href = '/admin';
                    } else {
                        const data = await response.json().catch(() => ({}));
                        this.msError = data.detail || window.t('js.error.start_download_failed');
                    }
                } catch (err) {
                    if (err.name === 'AbortError') {
                        this.msError = window.t('js.error.ms_timeout');
                    } else {
                        this.msError = window.t('js.error.start_download_connection');
                    }
                    console.error('Failed to start MS download:', err);
                } finally {
                    clearTimeout(timeoutId);
                    this.msDownloading = false;
                }
            },

            async loadMSTasks() {
                try {
                    const response = await fetch('/admin/api/ms/tasks');
                    if (response.ok) {
                        const data = await response.json();
                        this.msTasks = data.tasks || [];

                        const hasActive = this.msTasks.some(t =>
                            t.status === 'pending' || t.status === 'downloading');
                        if (!hasActive) {
                            this.stopMSRefresh();
                            if (this.msTasks.some(t => t.status === 'completed')) {
                                await this.loadHFModels();
                                await this.loadModels();
                            }
                        }

                    } else if (response.status === 401) {
                        window.location.href = '/admin';
                    }
                } catch (err) {
                    console.error('Failed to load MS tasks:', err);
                }
            },

            async cancelMSDownload(taskId) {
                try {
                    const response = await fetch(`/admin/api/ms/cancel/${taskId}`, {
                        method: 'POST',
                    });
                    if (response.ok) {
                        await this.loadMSTasks();
                    }
                } catch (err) {
                    console.error('Failed to cancel MS download:', err);
                }
            },

            async retryMSDownload(taskId) {
                try {
                    const response = await fetch(`/admin/api/ms/retry/${taskId}`, {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ ms_token: this.msToken || null }),
                    });
                    if (response.ok) {
                        await this.loadMSTasks();
                        this.startMSRefresh();
                    } else {
                        const data = await response.json().catch(() => ({}));
                        this.msError = data.detail || window.t('js.error.retry_failed');
                        setTimeout(() => { this.msError = ''; }, 5000);
                    }
                } catch (err) {
                    console.error('Failed to retry MS download:', err);
                }
            },

            async removeMSTask(taskId) {
                try {
                    const response = await fetch(`/admin/api/ms/task/${taskId}`, {
                        method: 'DELETE',
                    });
                    if (response.ok) {
                        await this.loadMSTasks();
                    }
                } catch (err) {
                    console.error('Failed to remove MS task:', err);
                }
            },

            startMSRefresh() {
                this.stopMSRefresh();
                this._msRefreshTimer = setInterval(() => {
                    this.loadMSTasks();
                }, 500);
            },

            stopMSRefresh() {
                if (this._msRefreshTimer) {
                    clearInterval(this._msRefreshTimer);
                    this._msRefreshTimer = null;
                }
            },

            downloadMsModel(repoId) {
                this.msRepoId = repoId;
                this.startMSDownload();
            },

            // MS Recommended models
            async loadMsRecommendedModels() {
                this.msRecommendedLoading = true;
                const controller = new AbortController();
                const timeoutId = setTimeout(() => controller.abort(), 20000);
                try {
                    const response = await fetch(`/admin/api/ms/recommended?mlx_only=${this.msMlxOnly}`, { signal: controller.signal });
                    if (response.ok) {
                        const data = await response.json();
                        this.msRecommended = data;
                        this.msRecommendedLoaded = true;
                        this.msPage.trending = 1;
                        this.msPage.popular = 1;
                    } else if (response.status === 401) {
                        window.location.href = '/admin';
                    } else {
                        const data = await response.json().catch(() => ({}));
                        this.msError = data.detail || window.t('js.error.load_recommended_failed');
                        setTimeout(() => { this.msError = ''; }, 5000);
                    }
                } catch (err) {
                    if (err.name === 'AbortError') {
                        this.msError = window.t('js.error.ms_timeout');
                    } else {
                        this.msError = window.t('js.error.ms_connect_failed');
                    }
                    setTimeout(() => { this.msError = ''; }, 5000);
                    console.error('Failed to load MS recommended models:', err);
                } finally {
                    clearTimeout(timeoutId);
                    this.msRecommendedLoading = false;
                }
            },

            // MS Pagination helpers
            getMsPagedModels(tab) {
                const page = this.msPage[tab] || 1;
                const size = this.msPageSize;
                let list;
                if (tab === 'trending') list = (this.msRecommended.trending || []);
                else if (tab === 'popular') list = (this.msRecommended.popular || []);
                else list = this.msSearchResults || [];
                return list.slice((page - 1) * size, page * size);
            },

            getMsTotalPages(tab) {
                let total;
                if (tab === 'trending') total = (this.msRecommended.trending || []).length;
                else if (tab === 'popular') total = (this.msRecommended.popular || []).length;
                else total = (this.msSearchResults || []).length;
                const maxPages = tab === 'search' ? 10 : 5;
                return Math.min(Math.ceil(total / this.msPageSize), maxPages);
            },

            setMsPage(tab, page) {
                this.msPage[tab] = page;
            },

            // MS Search
            async searchMSModels() {
                if (!this.msSearchQuery.trim()) return;
                this.msSearchLoading = true;
                this.msRecommendedTab = 'search';
                this.msPage.search = 1;
                const controller = new AbortController();
                const timeoutId = setTimeout(() => controller.abort(), 20000);
                try {
                    const params = new URLSearchParams({
                        q: this.msSearchQuery,
                        sort: this.msSearchSort,
                        limit: '50',
                        mlx_only: this.msMlxOnly,
                    });
                    const response = await fetch(`/admin/api/ms/search?${params}`, { signal: controller.signal });
                    if (response.ok) {
                        const data = await response.json();
                        this.msSearchResults = data.models || [];
                        this.msSearchLoaded = true;
                    } else if (response.status === 401) {
                        window.location.href = '/admin';
                    } else {
                        const data = await response.json().catch(() => ({}));
                        this.msError = data.detail || window.t('js.error.search_failed');
                        setTimeout(() => { this.msError = ''; }, 5000);
                    }
                } catch (err) {
                    if (err.name === 'AbortError') {
                        this.msError = window.t('js.error.ms_timeout');
                    } else {
                        this.msError = window.t('js.error.ms_connect_failed');
                    }
                    setTimeout(() => { this.msError = ''; }, 5000);
                    console.error('MS search failed:', err);
                } finally {
                    clearTimeout(timeoutId);
                    this.msSearchLoading = false;
                }
            },

            mImmediateSearch() {
                const query = this.msSearchQuery.trim();
                if (query) {
                    // Save to search history
                    this.msSearchHistory = [query, ...this.msSearchHistory.filter(h => h !== query)].slice(0, 10);
                    localStorage.setItem('msSearchHistory', JSON.stringify(this.msSearchHistory));
                }
                this.msSearchHistoryOpen = false;
                this.searchMSModels();
            },

            msDebounceSearch() {
                clearTimeout(this.msSearchDebounceTimer);
                this.msSearchDebounceTimer = setTimeout(() => {
                    if (this.msSearchQuery.trim()) {
                        this.searchMSModels();
                    }
                }, 500);
            },

            closeMsSearchHistory() {
                setTimeout(() => { this.msSearchHistoryOpen = false; }, 200);
            },

            selectMsSearchHistory(item) {
                this.msSearchQuery = item;
                this.msSearchHistoryOpen = false;
                this.mImmediateSearch();
            },

            // MS Model detail modal
            async openMsModelDetail(repoId) {
                this.closeModelDetail();
                const controller = new AbortController();
                this.modelDetailController = controller;
                this.msModelDetailLoading = true;
                const timeoutId = setTimeout(() => controller.abort(), 20000);
                try {
                    const params = new URLSearchParams({ model_id: repoId });
                    const response = await fetch(`/admin/api/ms/model-info?${params}`, { signal: controller.signal });
                    if (response.ok) {
                        const detail = await response.json();
                        if (this.modelDetailController !== controller) return;
                        this.msModelDetail = detail;
                    } else if (response.status === 401) {
                        window.location.href = '/admin';
                    } else {
                        const data = await response.json().catch(() => ({}));
                        if (this.modelDetailController !== controller) return;
                        this.msError = data.detail || window.t('js.error.fetch_model_info_failed');
                        setTimeout(() => { this.msError = ''; }, 5000);
                    }
                } catch (err) {
                    if (this.modelDetailController !== controller) return;
                    if (err.name === 'AbortError') {
                        this.msError = window.t('js.error.ms_timeout');
                    } else {
                        this.msError = window.t('js.error.ms_connect_failed');
                    }
                    setTimeout(() => { this.msError = ''; }, 5000);
                    console.error('Failed to fetch MS model info:', err);
                } finally {
                    clearTimeout(timeoutId);
                    if (this.modelDetailController === controller) {
                        this.modelDetailController = null;
                        this.msModelDetailLoading = false;
                    }
                }
            },
        }
    }
