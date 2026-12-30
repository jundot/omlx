import XCTest
@testable import oMLX

@MainActor
final class ModelsScreenSortingTests: XCTestCase {

    func testSortModelsByNameIgnoresCase() throws {
        let models = try [
            makeModel("Qwen"),
            makeModel("gpt"),
            makeModel("Llama"),
            makeModel("mistral"),
        ]

        let ids = sortModelsByName(models).map(\.id)

        XCTAssertEqual(ids, ["gpt", "Llama", "mistral", "Qwen"])
    }

    func testSortModelsByNamePreservesInputOrderForCaseOnlyTies() throws {
        let models = try [
            makeModel("qwen"),
            makeModel("Qwen"),
            makeModel("QWEN"),
        ]

        let ids = sortModelsByName(models).map(\.id)

        XCTAssertEqual(ids, ["qwen", "Qwen", "QWEN"])
    }

    func testSortModelsByNameUsesDisplayNameWhenPresent() throws {
        let models = try [
            makeModel("llama", displayName: "Meta/llama"),
            makeModel("Qwen", displayName: "deepsweet/Qwen"),
            makeModel("gemma", displayName: "Google/gemma"),
        ]

        let ids = sortModelsByName(models).map(\.id)

        XCTAssertEqual(ids, ["Qwen", "gemma", "llama"])
    }

    func testAliasIsDisplayedAndCopiedWithoutChangingIdentity() throws {
        let id = "Qwen3.8-27B-oQ6e-mtp"
        let model = try makeModel(
            id, displayName: "Jundot/\(id)", settings: ["model_alias": "test"]
        )

        XCTAssertEqual(model.displayAlias, "test")
        XCTAssertEqual(model.apiModelName, "test")
        XCTAssertEqual(model.id, id)
        XCTAssertEqual(model.displayTitle, "Jundot/\(id)")
    }

    func testAbsentAliasesHideBadgeAndCopyModelID() throws {
        let settingsCases: [Any?] = [
            nil, NSNull(), [String: String](),
            ["model_alias": NSNull()], ["model_alias": ""],
        ]
        for settings in settingsCases {
            let model = try makeModel("model-id", displayName: "Display name", settings: settings)

            XCTAssertNil(model.displayAlias)
            XCTAssertEqual(model.apiModelName, "model-id")
            XCTAssertEqual(model.displayTitle, "Display name")
        }
    }

    func testSortModelsByNameDoesNotUseAliases() throws {
        let models = try [
            makeModel("first", displayName: "Alpha", settings: ["model_alias": "zulu"]),
            makeModel("second", displayName: "Zulu", settings: ["model_alias": "alpha"]),
        ]

        XCTAssertEqual(sortModelsByName(Array(models.reversed())).map(\.id), ["first", "second"])
    }

    func testFilterModelsByNameMatchesIDDisplayNameAndAliasInInputOrder() throws {
        let models = try [
            makeModel("alias-match", displayName: "Zulu", settings: ["model_alias": "My-QWEN"]),
            makeModel("unrelated"),
            makeModel("qwen-id", displayName: "Alpha"),
            makeModel("display-match", displayName: "Vendor/Qwen"),
        ]

        XCTAssertEqual(
            filterModelsByName(models, query: " \nQwEn \t").map(\.id),
            ["alias-match", "qwen-id", "display-match"]
        )
    }

    func testFilterModelsByNameHandlesEmptyAndUnmatchedQueries() throws {
        let models = try [makeModel("Qwen"), makeModel("Llama")]

        XCTAssertEqual(filterModelsByName(models, query: ""), models)
        XCTAssertEqual(filterModelsByName(models, query: " \n\t"), models)
        XCTAssertTrue(filterModelsByName(models, query: "missing").isEmpty)
    }

    func testReloadRefreshesModelsAndKeepsReloadError() async {
        let (client, session) = makeMockClient()
        let vm = ModelsScreenVM()
        defer {
            vm.stop()
            session.invalidateAndCancel()
            ModelsReloadURLProtocol.reset()
        }

        await vm.reload(client: client)

        XCTAssertEqual(vm.allModels.map(\.id), ["after"])
        XCTAssertNil(vm.lastError)
        XCTAssertFalse(vm.isReloading)
        XCTAssertEqual(ModelsReloadURLProtocol.reloadRequestCount, 1)
        XCTAssertEqual(ModelsReloadURLProtocol.modelListRequestCount, 1)
        XCTAssertEqual(ModelsReloadURLProtocol.reloadTimeout, 600.0)

        ModelsReloadURLProtocol.reloadStatus = 500
        ModelsReloadURLProtocol.modelsJSON = #"{"models":[]}"#

        await vm.reload(client: client)

        let reloadError = #"HTTP 500: {"detail":"Engine pool not initialized"}"#
        XCTAssertEqual(vm.lastError, reloadError)
        XCTAssertFalse(vm.isReloading)
        XCTAssertEqual(ModelsReloadURLProtocol.reloadRequestCount, 2)
        XCTAssertEqual(ModelsReloadURLProtocol.modelListRequestCount, 1)

        let polling = XCTestExpectation(description: "polling model list requests")
        polling.expectedFulfillmentCount = 2
        polling.assertForOverFulfill = false
        ModelsReloadURLProtocol.modelListExpectation = polling
        await vm.start(client: client)
        let result = await XCTWaiter.fulfillment(of: [polling], timeout: 5)
        XCTAssertEqual(result, .completed)
        vm.stop()

        XCTAssertEqual(vm.lastError, reloadError)
        XCTAssertGreaterThanOrEqual(ModelsReloadURLProtocol.modelListRequestCount, 3)

        _ = try? await client.loadModel(id: "after")
        XCTAssertEqual(ModelsReloadURLProtocol.loadTimeout, 600.0)
    }

    func testFilesActionOnlyForLocalModelsWithARepo() async {
        let modelsJSON = #"""
        {"models":[
          {"id":"hf-local","loaded":false,"is_loading":false,"estimated_size":0,"source_type":"local","source_repo_id":"org/repo"},
          {"id":"hf-cached","loaded":false,"is_loading":false,"estimated_size":0,"source_type":"hf_cache","source_repo_id":"org/repo"},
          {"id":"flat","loaded":false,"is_loading":false,"estimated_size":0}
        ]}
        """#
        let (client, session) = makeMockClient(modelsJSON)
        let vm = ModelsScreenVM()
        defer {
            vm.stop()
            session.invalidateAndCancel()
            ModelsReloadURLProtocol.reset()
        }

        await vm.reload(client: client)

        XCTAssertEqual(vm.filesRepoID(id: "hf-local"), "org/repo")
        XCTAssertNil(vm.filesRepoID(id: "hf-cached"))
        XCTAssertNil(vm.filesRepoID(id: "flat"))
        XCTAssertNil(vm.filesRepoID(id: "missing"))

        vm.showFiles(id: "hf-local")
        XCTAssertEqual(vm.cardTarget?.repoId, "org/repo")
        XCTAssertEqual(vm.cardTarget?.startTab, .files)

        vm.showFiles(id: "flat")
        XCTAssertEqual(vm.cardTarget?.repoId, "org/repo")
    }

    /// Mock server client serving `modelsJSON` from /admin/api/models and
    /// a successful /admin/api/reload; resets the protocol state first.
    private func makeMockClient(_ modelsJSON: String? = nil) -> (OMLXClient, URLSession) {
        ModelsReloadURLProtocol.reset()
        if let modelsJSON { ModelsReloadURLProtocol.modelsJSON = modelsJSON }
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [ModelsReloadURLProtocol.self]
        let session = URLSession(configuration: configuration)
        return (OMLXClient(host: "127.0.0.1", port: 18162, session: session), session)
    }

    private func makeModel(
        _ id: String, displayName: String? = nil, settings: Any? = nil
    ) throws -> ModelDTO {
        var json: [String: Any] = [
            "id": id, "loaded": false, "is_loading": false, "estimated_size": 0,
        ]
        json["display_name"] = displayName
        json["settings"] = settings
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        return try decoder.decode(ModelDTO.self, from: JSONSerialization.data(withJSONObject: json))
    }
}

private final class ModelsReloadURLProtocol: URLProtocol, @unchecked Sendable {
    nonisolated(unsafe) static var reloadStatus = 200
    nonisolated(unsafe) static var modelsJSON = ""
    nonisolated(unsafe) static var reloadRequestCount = 0
    nonisolated(unsafe) static var modelListRequestCount = 0
    nonisolated(unsafe) static var reloadTimeout: TimeInterval?
    nonisolated(unsafe) static var loadTimeout: TimeInterval?
    nonisolated(unsafe) static var modelListExpectation: XCTestExpectation?

    static func reset() {
        reloadStatus = 200
        modelsJSON = #"{"models":[{"id":"after","loaded":false,"is_loading":false,"estimated_size":0}]}"#
        reloadRequestCount = 0
        modelListRequestCount = 0
        reloadTimeout = nil
        loadTimeout = nil
        modelListExpectation = nil
    }

    override class func canInit(with request: URLRequest) -> Bool { true }

    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        let path = request.url?.path ?? ""
        var status = 200
        let body: Data
        switch path {
        case "/admin/api/reload":
            Self.reloadRequestCount += 1
            Self.reloadTimeout = request.timeoutInterval
            status = Self.reloadStatus
            body = status == 200
                ? Data(#"{"status":"ok"}"#.utf8)
                : Data(#"{"detail":"Engine pool not initialized"}"#.utf8)
        case "/admin/api/models/after/load":
            Self.loadTimeout = request.timeoutInterval
            body = Data(#"{"status":"ok"}"#.utf8)
        case "/admin/api/models":
            Self.modelListRequestCount += 1
            Self.modelListExpectation?.fulfill()
            body = Data(Self.modelsJSON.utf8)
        default:
            status = 404
            body = Data()
        }
        let response = HTTPURLResponse(url: request.url!, statusCode: status,
                                       httpVersion: nil, headerFields: nil)!
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: body)
        client?.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() {}
}
