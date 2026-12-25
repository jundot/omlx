import Darwin
import XCTest
@testable import oMLX

final class AppControlServerTests: XCTestCase {
    @MainActor
    func testReplyToClosedClientKeepsServing() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let socketURL = dir.appendingPathComponent("c.sock")
        let handler = StatusHandler()
        let server = AppControlServer(socketURL: socketURL)
        server.handler = handler
        try server.start()
        defer {
            server.stop()
            try? FileManager.default.removeItem(at: dir)
        }

        // The handler needs the main actor, so this client closes before its reply.
        close(try sendStatus(to: socketURL))

        let reply = try await Task.detached {
            let client = FileHandle(fileDescriptor: try sendStatus(to: socketURL), closeOnDealloc: true)
            return try JSONDecoder().decode(Reply.self, from: client.availableData)
        }.value
        XCTAssertEqual(reply, Reply(ok: true, state: "running"))
    }
}

private struct Reply: Decodable, Equatable {
    let ok: Bool
    let state: String
}

@MainActor
private final class StatusHandler: AppControlHandling {
    func handleAppControl(_ command: AppControlServer.Command) async -> AppControlServer.Response {
        .success(status: "ok", state: .running(pid: 1), server: nil)
    }
}

/// Sends a `status` command and returns the connected socket.
private func sendStatus(to socketURL: URL) throws -> Int32 {
    let fd = socket(AF_UNIX, SOCK_STREAM, 0)
    var addr = sockaddr_un()
    addr.sun_family = sa_family_t(AF_UNIX)
    withUnsafeMutableBytes(of: &addr.sun_path) { path in
        path.copyBytes(from: socketURL.path.utf8.prefix(path.count - 1))
    }
    let connected = withUnsafePointer(to: &addr) {
        $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
            connect(fd, $0, socklen_t(MemoryLayout<sockaddr_un>.size))
        }
    }
    let request = Array(#"{"command":"status"}"#.utf8) + [10]
    guard connected == 0, write(fd, request, request.count) == request.count else {
        let err = errno
        close(fd)
        throw POSIXError(.init(rawValue: err) ?? .EIO)
    }
    return fd
}
