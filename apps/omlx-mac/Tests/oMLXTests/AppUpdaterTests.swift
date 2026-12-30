import XCTest
@testable import oMLX

@MainActor
final class AppUpdaterTests: XCTestCase {
    private enum TestError: Error, Equatable {
        case detachFailed
        case removalFailed
    }

    func testReadyIsNotifiedOnlyAfterMountedResourcesAreReleased() throws {
        var events: [String] = []

        try AppUpdater.finishStagedUpdate(
            detach: { events.append("detach") },
            removeTemporaryFiles: { events.append("remove temporary files") },
            notifyReady: { events.append("ready") }
        )

        XCTAssertEqual(events, [
            "detach",
            "remove temporary files",
            "ready",
        ])
    }

    func testDetachFailurePreventsTemporaryRemovalAndReadyNotification() {
        var events: [String] = []

        XCTAssertThrowsError(
            try AppUpdater.finishStagedUpdate(
                detach: {
                    events.append("detach")
                    throw TestError.detachFailed
                },
                removeTemporaryFiles: { events.append("remove temporary files") },
                notifyReady: { events.append("ready") }
            )
        ) { error in
            XCTAssertEqual(error as? TestError, .detachFailed)
        }

        XCTAssertEqual(events, ["detach"])
    }

    func testTemporaryRemovalFailurePreventsReadyNotification() {
        var events: [String] = []

        XCTAssertThrowsError(
            try AppUpdater.finishStagedUpdate(
                detach: { events.append("detach") },
                removeTemporaryFiles: {
                    events.append("remove temporary files")
                    throw TestError.removalFailed
                },
                notifyReady: { events.append("ready") }
            )
        ) { error in
            XCTAssertEqual(error as? TestError, .removalFailed)
        }

        XCTAssertEqual(events, ["detach", "remove temporary files"])
    }

    func testStalledDownloadResumesFromTheBytesOnDisk() async throws {
        let payload = Data((0..<600_000).map { UInt8(truncatingIfNeeded: $0 &* 31) })
        RangeStubProtocol.payload = payload
        RangeStubProtocol.ranges = []
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [RangeStubProtocol.self]
        let dest = FileManager.default.temporaryDirectory
            .appendingPathComponent("omlx-update-test-\(UUID().uuidString).dmg")
        defer { try? FileManager.default.removeItem(at: dest) }
        let updater = AppUpdater(
            dmgURL: URL(string: "https://stub.test/oMLX.dmg")!,
            version: "9.9.9",
            allowsMeteredNetwork: true,
            onProgress: { _ in },
            onError: { _ in },
            onReady: {}
        )

        try await updater.downloadDMG(to: dest, configuration: config)

        XCTAssertEqual(RangeStubProtocol.ranges, [nil, "bytes=250000-"])
        XCTAssertEqual(try Data(contentsOf: dest), payload)
    }

    func testProgressIsReportedWhenContentLengthIsMissing() async throws {
        let payload = Data((0..<400_000).map { UInt8(truncatingIfNeeded: $0 &* 17) })
        UnknownLengthStubProtocol.payload = payload
        UnknownLengthStubProtocol.requests = []
        UnknownLengthStubProtocol.chunkSize = 100_000
        UnknownLengthStubProtocol.truncatesFirstResponseAt = nil
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [UnknownLengthStubProtocol.self]
        let dest = FileManager.default.temporaryDirectory
            .appendingPathComponent("omlx-update-test-\(UUID().uuidString).dmg")
        defer { try? FileManager.default.removeItem(at: dest) }

        let recorder = ProgressRecorder()
        let updater = AppUpdater(
            dmgURL: URL(string: "https://stub.test/oMLX.dmg")!,
            version: "9.9.9",
            expectedSize: Int64(payload.count),
            allowsMeteredNetwork: true,
            onProgress: { step in
                if case .downloading(let pct, let received, let total) = step {
                    recorder.record((pct, received, total))
                }
            },
            onError: { error in XCTFail("unexpected error: \(error)") },
            onReady: {}
        )

        try await updater.downloadDMG(to: dest, configuration: config)
        let progress = await recorder.waitForCount(4)

        XCTAssertEqual(UnknownLengthStubProtocol.requests.count, 1)
        XCTAssertEqual(progress.map(\.0), [25, 50, 75, 100])
        XCTAssertEqual(progress.last?.1, Int64(payload.count))
        XCTAssertEqual(progress.last?.2, Int64(payload.count))
        XCTAssertEqual(try Data(contentsOf: dest), payload)
    }

    func testProgressIsReportedOnResumedResponseWithContentRange() async throws {
        let payload = Data((0..<600_000).map { UInt8(truncatingIfNeeded: $0 &* 31) })
        UnknownLengthStubProtocol.payload = payload
        UnknownLengthStubProtocol.requests = []
        UnknownLengthStubProtocol.chunkSize = 100_000
        UnknownLengthStubProtocol.truncatesFirstResponseAt = 250_000
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [UnknownLengthStubProtocol.self]
        let dest = FileManager.default.temporaryDirectory
            .appendingPathComponent("omlx-update-test-\(UUID().uuidString).dmg")
        defer { try? FileManager.default.removeItem(at: dest) }

        let recorder = ProgressRecorder()
        let updater = AppUpdater(
            dmgURL: URL(string: "https://stub.test/oMLX.dmg")!,
            version: "9.9.9",
            allowsMeteredNetwork: true,
            onProgress: { step in
                if case .downloading(let pct, let received, let total) = step {
                    recorder.record((pct, received, total))
                }
            },
            onError: { error in XCTFail("unexpected error: \(error)") },
            onReady: {}
        )

        try await updater.downloadDMG(to: dest, configuration: config)
        let progress = await recorder.waitForCount(4)

        XCTAssertEqual(UnknownLengthStubProtocol.requests, [nil, "bytes=250000-"])
        XCTAssertEqual(progress.map(\.0), [58, 75, 91, 100])
        XCTAssertEqual(progress.last?.2, Int64(payload.count))
        XCTAssertEqual(try Data(contentsOf: dest), payload)
    }

    // MARK: - Staged-app signature verification

    /// Builds a minimal .app bundle (plist + tiny executable) at path.
    private func makeAppBundle(at appURL: URL) throws {
        let macOS = appURL.appendingPathComponent("Contents/MacOS", isDirectory: true)
        try FileManager.default.createDirectory(at: macOS, withIntermediateDirectories: true)
        let infoPlist = """
        <?xml version="1.0" encoding="UTF-8"?>
        <!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
        <plist version="1.0"><dict>
            <key>CFBundleExecutable</key><string>oMLX</string>
            <key>CFBundleIdentifier</key><string>ai.omlx.update-test</string>
            <key>CFBundlePackageType</key><string>APPL</string>
        </dict></plist>
        """
        try infoPlist.write(
            to: appURL.appendingPathComponent("Contents/Info.plist"),
            atomically: true,
            encoding: .utf8
        )
        let shell = "#!/bin/sh\nexit 0\n"
        let executable = macOS.appendingPathComponent("oMLX")
        try shell.write(to: executable, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes(
            [.posixPermissions: 0o755], ofItemAtPath: executable.path
        )
    }

    private func codesign(_ arguments: [String]) -> Int32 {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/codesign")
        process.arguments = arguments
        process.standardOutput = Pipe()
        process.standardError = Pipe()
        do {
            try process.run()
        } catch {
            return -1
        }
        process.waitUntilExit()
        return process.terminationStatus
    }

    func testVerifyAppSignatureRejectsAdHocSignedBundle() throws {
        let appURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("omlx-update-test-signed-\(UUID().uuidString).app")
        try makeAppBundle(at: appURL)
        defer { try? FileManager.default.removeItem(at: appURL) }

        XCTAssertEqual(codesign(["-f", "-s", "-", appURL.path]), 0, "test setup: ad-hoc sign failed")

        XCTAssertThrowsError(
            try AppUpdater.verifyAppSignature(at: appURL.path)
        ) { error in
            guard case AppUpdater.UpdateError.signatureInvalid = error else {
                return XCTFail("expected signatureInvalid, got \(error)")
            }
        }
    }

    func testMountDMGMountsIntoTheDMGFolder() throws {
        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("omlx-update-test-mount-\(UUID().uuidString)")
        let source = tmpDir.appendingPathComponent("source")
        try FileManager.default.createDirectory(at: source, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }
        try Data("payload".utf8).write(to: source.appendingPathComponent("marker.txt"))
        let dmg = tmpDir.appendingPathComponent("test.dmg")
        let create = try UpdateInstaller.runProcess(
            "/usr/bin/hdiutil",
            arguments: ["create", "-quiet", "-srcfolder", source.path, "-format", "UDZO", dmg.path]
        )
        XCTAssertEqual(create.status, 0, "test setup: hdiutil create failed: \(create.stderr)")

        let mountPoint = try AppUpdater.mountDMG(at: dmg)
        defer { try? AppUpdater.unmountDMG(at: mountPoint) }

        XCTAssertEqual(mountPoint, tmpDir.appendingPathComponent("mount", isDirectory: true))
        XCTAssertEqual(
            try String(contentsOf: mountPoint.appendingPathComponent("marker.txt"), encoding: .utf8),
            "payload"
        )
    }

    func testVerifyAppSignatureRejectsUnsignedBundle() throws {
        let appURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("omlx-update-test-unsigned-\(UUID().uuidString).app")
        try makeAppBundle(at: appURL)
        defer { try? FileManager.default.removeItem(at: appURL) }

        XCTAssertThrowsError(
            try AppUpdater.verifyAppSignature(at: appURL.path)
        ) { error in
            guard case AppUpdater.UpdateError.signatureInvalid = error else {
                return XCTFail("expected signatureInvalid, got \(error)")
            }
        }
    }
}

/// Serves `payload` with `Range` support and ends the first response after 250,000 bytes.
private final class RangeStubProtocol: URLProtocol, @unchecked Sendable {
    nonisolated(unsafe) static var payload = Data()
    nonisolated(unsafe) static var ranges: [String?] = []

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
    override func stopLoading() {}

    override func startLoading() {
        let range = request.value(forHTTPHeaderField: "Range")
        Self.ranges.append(range)
        let start = range.flatMap { Int($0.dropFirst(6).dropLast()) } ?? 0
        let body = Self.payload[start...]
        let response = HTTPURLResponse(
            url: request.url!,
            statusCode: start > 0 ? 206 : 200,
            httpVersion: "HTTP/1.1",
            headerFields: ["ETag": "\"v1\"", "Content-Length": "\(body.count)"]
        )!
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: Self.ranges.count == 1 ? body.prefix(250_000) : body)
        client?.urlProtocolDidFinishLoading(self)
    }
}

@MainActor
private final class ProgressRecorder {
    private var entries: [(Int, Int64, Int64)] = []

    func record(_ entry: (Int, Int64, Int64)) {
        entries.append(entry)
    }

    func waitForCount(_ count: Int) async -> [(Int, Int64, Int64)] {
        for _ in 0..<200 where entries.count < count {
            try? await Task.sleep(for: .milliseconds(1))
        }
        return entries
    }
}

/// Serves a chunked body with no `Content-Length` header, so
/// `URLResponse.expectedContentLength` is `NSURLResponseUnknownLength` (-1).
private final class UnknownLengthStubProtocol: URLProtocol, @unchecked Sendable {
    nonisolated(unsafe) static var payload = Data()
    nonisolated(unsafe) static var requests: [String?] = []
    nonisolated(unsafe) static var chunkSize = 100_000
    nonisolated(unsafe) static var truncatesFirstResponseAt: Int?

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
    override func stopLoading() {}

    override func startLoading() {
        let range = request.value(forHTTPHeaderField: "Range")
        Self.requests.append(range)
        let isFirst = Self.requests.count == 1
        let start = range.flatMap { Int($0.dropFirst(6).dropLast()) } ?? 0
        let body = Self.payload[start...]
        let limit = isFirst ? (Self.truncatesFirstResponseAt ?? body.count) : body.count
        let delivered = Data(body.prefix(limit))
        let statusCode = start > 0 ? 206 : 200
        var headers = ["ETag": "\"v1\""]
        if statusCode == 206 {
            headers["Content-Range"] = "bytes \(start)-\(start + delivered.count - 1)/\(Self.payload.count)"
        }
        let response = HTTPURLResponse(
            url: request.url!,
            statusCode: statusCode,
            httpVersion: "HTTP/1.1",
            headerFields: headers
        )!
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        DispatchQueue.global().async {
            var offset = 0
            while offset < delivered.count {
                let end = min(offset + Self.chunkSize, delivered.count)
                self.client?.urlProtocol(self, didLoad: delivered[offset..<end])
                offset = end
                usleep(2000)
            }
            if isFirst, Self.truncatesFirstResponseAt != nil {
                self.client?.urlProtocol(self, didFailWithError: URLError(.networkConnectionLost))
            } else {
                self.client?.urlProtocolDidFinishLoading(self)
            }
        }
    }
}
