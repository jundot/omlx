// Round-trip JSON fixtures captured from a live oMLX server through each
// DTO's Codable decoder. The signal we want is "server JSON changed shape
// in a way the Swift app can't decode" — the fixture lives in git, so a
// passing test means the wire contract is unchanged.
//
// Fixtures were captured via curl against the running server (see
// docs/Fixtures/README inline note below) and sanitized: API keys
// redacted, real paths replaced with `/Users/test/...`, LAN IPs swapped
// for the RFC 5737 documentation range (192.0.2.x).
//
// To re-capture (e.g., after intentional server-side wire changes):
//   PORT=<port> KEY=<api-key> COOKIES=$(mktemp)
//   curl -s -c "$COOKIES" -X POST "http://127.0.0.1:$PORT/admin/api/login" \
//        -H "Content-Type: application/json" \
//        -d "{\"api_key\":\"$KEY\",\"remember\":true}"
//   curl -s -b "$COOKIES" "http://127.0.0.1:$PORT/admin/api/<endpoint>" \
//        | python3 -m json.tool > Fixtures/<name>.json
// Then re-sanitize before committing.

import XCTest
@testable import oMLX

final class DTOFixtureTests: XCTestCase {

    // Matches the JSONDecoder config in OMLXClient: snake_case keys → camelCase
    // Codable members. Any DTO that the real client decodes must round-trip
    // here too.
    private static func makeDecoder() -> JSONDecoder {
        let dec = JSONDecoder()
        dec.keyDecodingStrategy = .convertFromSnakeCase
        return dec
    }

    private func fixture(_ name: String) throws -> Data {
        let dir = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("Fixtures")
        let url = dir.appendingPathComponent("\(name).json")
        return try Data(contentsOf: url)
    }

    func testUsageHistoryDecodesCanonicalModelAndUnknownSpeed() throws {
        let json = """
        {"available": true, "dropped_requests": 0,
         "totals": {"requests": 2, "total_tokens": 120, "prompt_tokens": 100,
                    "completion_tokens": 20, "cached_tokens": 60,
                    "generation_tps": 10.0, "cache_efficiency": 0.6},
         "models": [{"model_id": "canonical-model", "requests": 2,
                     "total_tokens": 120, "prompt_tokens": 100,
                     "completion_tokens": 20, "cached_tokens": 60,
                     "generation_tps": null, "cache_efficiency": 0.6}],
         "heatmap": [{"date": "2026-09-08", "tokens": [0, 120]}]}
        """
        let usage = try Self.makeDecoder().decode(UsageHistoryDTO.self, from: Data(json.utf8))
        XCTAssertEqual(usage.totals.totalTokens, 120)
        XCTAssertEqual(usage.models.first?.modelId, "canonical-model")
        XCTAssertNil(usage.models.first?.generationTps)
        XCTAssertEqual(usage.heatmap.first?.tokens.reduce(0, +), 120)
        XCTAssertNil(usage.enabled)
    }

    func testUsageHistoryDecodesDisabledState() throws {
        let json = """
        {"enabled": false, "available": true, "dropped_requests": 0,
         "totals": {"requests": 0, "total_tokens": 0, "prompt_tokens": 0,
                    "completion_tokens": 0, "cached_tokens": 0,
                    "generation_tps": null, "cache_efficiency": 0.0},
         "models": [], "heatmap": []}
        """
        let usage = try Self.makeDecoder().decode(UsageHistoryDTO.self, from: Data(json.utf8))
        XCTAssertEqual(usage.enabled, false)
        XCTAssertTrue(usage.models.isEmpty)
        XCTAssertEqual(usage.totals.requests, 0)
    }

    func testUsageHistoryDecodesClientViewsAndToleratesOlderServers() throws {
        let metrics = """
        "requests": 2, "total_tokens": 120, "prompt_tokens": 100,
        "completion_tokens": 20, "cached_tokens": 60, "generation_tps": null,
        "cache_efficiency": 0.6
        """
        let json = """
        {"available": true, "dropped_requests": 0, "by_client": false,
         "totals": {\(metrics)}, "models": [], "heatmap": [],
         "clients": [{"key_kind": "sub_key", "key_id": "Editor",
                      "client_ip": "192.168.1.20", \(metrics)}],
         "clients_by_key": [{"key_kind": "sub_key", "key_id": "Editor", \(metrics)},
                            {"key_kind": "none", "key_id": "", \(metrics)}],
         "clients_by_ip": [{"client_ip": "192.168.1.20", \(metrics)}]}
        """
        let usage = try Self.makeDecoder().decode(UsageHistoryDTO.self, from: Data(json.utf8))
        XCTAssertEqual(usage.byClient, false)
        XCTAssertEqual(usage.clients?.map(\.id), ["sub_key:Editor@192.168.1.20"])
        XCTAssertEqual(usage.clientsByKey?.map(\.id), ["sub_key:Editor@", "none:@"])
        XCTAssertEqual(usage.clientsByIp?.first?.clientIp, "192.168.1.20")
        XCTAssertNil(usage.clientsByIp?.first?.keyKind)
        XCTAssertNil(usage.clients?.first?.generationTps)

        let legacy = """
        {"available": true, "dropped_requests": 0,
         "totals": {\(metrics)}, "models": [], "heatmap": []}
        """
        let old = try Self.makeDecoder().decode(UsageHistoryDTO.self, from: Data(legacy.utf8))
        XCTAssertNil(old.byClient)
        XCTAssertNil(old.clients)
        XCTAssertNil(old.clientsByKey)
        XCTAssertNil(old.clientsByIp)
    }

    // MARK: - oQ quantization

    func testOQStartRequestEncodesEnhancedOptions() throws {
        let request = OQStartRequest(
            modelPath: "/Users/test/models/model",
            oqLevel: 4,
            groupSize: 64,
            sensitivityModelPath: "",
            textOnly: false,
            dtype: "bfloat16",
            preserveMtp: false,
            preserveNgramTable: true,
            enhanced: true,
            hadamard: false,
            imatrixCachePath: "/Users/test/cache/imatrix.npz",
            imatrixReuseCache: true,
            imatrixStrict: true
        )
        let encoder = JSONEncoder()
        encoder.keyEncodingStrategy = .convertToSnakeCase
        let body = try JSONSerialization.jsonObject(with: encoder.encode(request)) as? [String: Any]

        XCTAssertEqual(body?["preserve_ngram_table"] as? Bool, true)
        XCTAssertEqual(body?["enhanced"] as? Bool, true)
        XCTAssertEqual(body?["imatrix_cache_path"] as? String, "/Users/test/cache/imatrix.npz")
        XCTAssertEqual(body?["imatrix_reuse_cache"] as? Bool, true)
        XCTAssertEqual(body?["imatrix_strict"] as? Bool, true)
    }

    func testOQModelInfoDecodesBundledDspark() throws {
        let json = """
        {"path": "/Users/test/models/Inkling-2-Mini", "name": "Inkling-2-Mini",
         "size": 20161820584, "size_formatted": "18.8 GB",
         "model_type": "inkling2_loop", "is_quantized": false, "is_vlm": true,
         "has_mtp_heads": false, "has_bundled_dspark": true, "oqh_supported": true}
        """
        let info = try Self.makeDecoder().decode(OQModelInfo.self, from: Data(json.utf8))
        XCTAssertEqual(info.hasBundledDspark, true)
        XCTAssertFalse(info.hasMtpHeads)

        let legacy = json.replacingOccurrences(of: ", \"has_bundled_dspark\": true", with: "")
        let old = try Self.makeDecoder().decode(OQModelInfo.self, from: Data(legacy.utf8))
        XCTAssertNil(old.hasBundledDspark)
    }

    // MARK: - Stats

    func testStatsSessionFixtureDecodes() throws {
        let data = try fixture("stats-session")
        let stats = try Self.makeDecoder().decode(StatsDTO.self, from: data)

        // The four-field tuple we surface across the menubar + Status screen.
        XCTAssertNotNil(stats.host)
        XCTAssertNotNil(stats.port)
        XCTAssertNotNil(stats.cliPrefix,
                        "Stats must carry cli_prefix so Integrations can render `omlx launch …` commands.")
        XCTAssertNotNil(stats.apiKeySet,
                        "Stats must surface api_key_set so Integrations can mask the Claude env recipe.")

        // active_models is the structure Status renders; nested fields can
        // be nil but the wrapper must always decode.
        XCTAssertNotNil(stats.activeModels)
    }

    // MARK: - Server info

    func testServerInfoFixtureDecodes() throws {
        let data = try fixture("server-info")
        let info = try Self.makeDecoder().decode(ServerInfoDTO.self, from: data)

        XCTAssertFalse(info.host.isEmpty,
                       "ServerInfo.host must be present — drives Settings → Listen Address.")
        XCTAssertGreaterThan(info.port, 0)
    }

    // MARK: - Global settings

    func testGlobalSettingsFixtureDecodes() throws {
        let data = try fixture("global-settings")
        let settings = try Self.makeDecoder().decode(GlobalSettingsDTO.self, from: data)

        // Sub-structures Server / Status / Integrations screens depend on.
        XCTAssertNotNil(settings.server,        "server block missing")
        XCTAssertNotNil(settings.model,         "model block missing")
        XCTAssertNotNil(settings.auth,          "auth block missing")
        XCTAssertNotNil(settings.claudeCode,    "claude_code block missing")
        XCTAssertNotNil(settings.integrations,  "integrations block missing")
        XCTAssertEqual(settings.scheduler?.embeddingBatchSize, 32)
        XCTAssertEqual(settings.huggingface?.hfCacheEnabled, true)
        XCTAssertEqual(settings.huggingface?.tokenSet, true)
        XCTAssertEqual(settings.integrations?.markitdownEnabled, true)
        XCTAssertEqual(settings.integrations?.markitdownExposeModel, false)
        XCTAssertEqual(settings.integrations?.markitdownMaxFileSizeMb, 25)
        XCTAssertEqual(settings.integrations?.markitdownMaxFilesPerRequest, 5)
        XCTAssertEqual(settings.integrations?.markitdownPdfProcessingEngine, "markitdown")
        XCTAssertEqual(settings.integrations?.webSearchProvider, "ddgs")
        XCTAssertEqual(settings.integrations?.webSearchBraveApiKey, "")
        XCTAssertEqual(settings.integrations?.webSearchSearxngUrl, "")
        XCTAssertEqual(settings.integrations?.webSearchDdgsBackends, "")
        XCTAssertEqual(settings.integrations?.webSearchMaxResults, 3)
        XCTAssertEqual(settings.integrations?.webSearchContentMode, "snippet")
        XCTAssertEqual(settings.integrations?.webSearchContentTruncate, true)
        XCTAssertEqual(settings.integrations?.webSearchContentMaxChars, 20000)
    }

    // MARK: - Models list

    func testModelsListFixtureDecodes() throws {
        let data = try fixture("models")
        let list = try Self.makeDecoder().decode(ListModelsResponse.self, from: data)

        // The fixture was captured with at least one model in the library.
        // Future re-captures could be empty, so just assert the array
        // structure decoded — not that it has entries.
        XCTAssertNotNil(list.models)
        // Sanity-check the first entry's shape if present.
        if let first = list.models.first {
            XCTAssertFalse(first.id.isEmpty, "ModelDTO.id must be non-empty.")
            XCTAssertEqual(first.displayName, "deepsweet/Qwen3.6-27B-UD-MLX-4bit")
        }
    }

    // MARK: - Profile list (per-model)

    func testModelProfilesFixtureDecodes() throws {
        let data = try fixture("model-profiles")
        let resp = try Self.makeDecoder().decode(ProfileListResponse.self, from: data)
        XCTAssertNotNil(resp.profiles,
                        "Profiles array must be present even when empty.")
    }

    // MARK: - Profile templates

    func testProfileTemplatesFixtureDecodes() throws {
        let data = try fixture("profile-templates")
        let resp = try Self.makeDecoder().decode(TemplateListResponse.self, from: data)
        // Templates array is empty in the captured fixture (no templates
        // configured on the dev server). Just exercise the decoder so a
        // server-side rename of `templates` → `items` would fail loudly.
        XCTAssertNotNil(resp.templates)
    }

    // MARK: - Download tasks (live transfer speed)

    func testHFTaskDecodesSpeedAndFormatsIt() throws {
        let json = """
        {"task_id": "t1", "repo_id": "mlx-community/model", "status": "downloading",
         "progress": 45.5, "total_size": 1073741824, "downloaded_size": 536870912,
         "speed_bps": 45298483.2, "eta_seconds": 9000, "error": "", "created_at": 1.0,
         "started_at": 1.0, "completed_at": 0.0, "retry_count": 0}
        """
        let task = try Self.makeDecoder().decode(HFTaskDTO.self, from: Data(json.utf8))
        XCTAssertEqual(task.speedBps, 45298483.2)
        XCTAssertEqual(task.speedText, "43.2 MB/s")
        XCTAssertEqual(task.etaText, "2h 30m")
    }

    func testHFTaskWithoutSpeedKeepsOldServerCompatible() throws {
        // A server that predates the speed field must still decode, and
        // must not render a rate at all.
        let json = """
        {"task_id": "t1", "repo_id": "mlx-community/model", "status": "completed",
         "progress": 100.0, "total_size": 100, "downloaded_size": 100,
         "error": "", "created_at": 1.0, "started_at": 1.0,
         "completed_at": 2.0, "retry_count": 0}
        """
        let task = try Self.makeDecoder().decode(HFTaskDTO.self, from: Data(json.utf8))
        XCTAssertNil(task.speedBps)
        XCTAssertNil(task.speedText)
        XCTAssertNil(task.etaText)
    }

    func testHFTaskZeroSpeedReadsExplicitZero() throws {
        // A stopped row shows "0 B/s"; only a missing field hides it.
        let stopped = HFTaskDTO(
            taskId: "t1", repoId: "mlx-community/model", status: "downloading",
            progress: 45.5, totalSize: 100, downloadedSize: 50,
            speedBps: 0, etaSeconds: nil, error: "", createdAt: 1.0, startedAt: 1.0,
            completedAt: 0.0, retryCount: 0, files: nil, ggufFiles: nil
        )
        XCTAssertEqual(stopped.speedText, "0 B/s")
        XCTAssertNil(stopped.etaText)

        let active = HFTaskDTO(
            taskId: "t2", repoId: "mlx-community/model", status: "downloading",
            progress: 45.5, totalSize: 100, downloadedSize: 50,
            speedBps: 512, etaSeconds: 125, error: "", createdAt: 1.0, startedAt: 1.0,
            completedAt: 0.0, retryCount: 0, files: nil, ggufFiles: nil
        )
        XCTAssertEqual(active.speedText, "512 B/s")
        XCTAssertEqual(active.etaText, "2m 5s")
    }
}
