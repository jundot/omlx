// Unit coverage for the menubar metric items' data path: rate aggregation
// from poller payloads, the history ring buffer, and the glyph formatting /
// signature logic that gates status-item re-rasters.

import Foundation
import SwiftUI
import XCTest
@testable import oMLX

@MainActor
final class MenubarMetricTests: XCTestCase {

    private func decodeStats(_ json: String) throws -> MenubarStatsPoller.Stats {
        try JSONDecoder().decode(
            MenubarStatsPoller.Stats.self,
            from: XCTUnwrap(json.data(using: .utf8))
        )
    }

    // MARK: - Live rate aggregation

    func testLiveRatesSumAcrossModelsAndRequests() throws {
        let stats = try decodeStats(
            """
            {
              "active_models": {
                "models": [
                  {
                    "id": "model-a",
                    "prefilling": [
                      {"processed": 10, "total": 100, "speed": 300.0},
                      {"processed": 20, "total": 100, "speed": 200.5}
                    ],
                    "generating": [
                      {"generated_tokens": 5, "tokens_per_second": 40.0}
                    ]
                  },
                  {
                    "id": "model-b",
                    "generating": [
                      {"generated_tokens": 9, "tokens_per_second": 2.5}
                    ]
                  }
                ]
              }
            }
            """
        )

        let rates = try XCTUnwrap(MenubarMetricsStore.liveRates(from: stats))
        XCTAssertEqual(rates.promptTps, 500.5)
        XCTAssertEqual(rates.generationTps, 42.5)
    }

    func testLiveRatesAreZeroWhenDecodedButIdle() throws {
        let stats = try decodeStats(#"{"active_models": {"models": []}}"#)

        let rates = try XCTUnwrap(MenubarMetricsStore.liveRates(from: stats))
        XCTAssertEqual(rates.promptTps, 0)
        XCTAssertEqual(rates.generationTps, 0)
    }

    func testLiveRatesAreNilWithoutAnActivityPayload() throws {
        XCTAssertNil(MenubarMetricsStore.liveRates(from: nil))

        let statsWithoutActivity = try decodeStats(#"{"total_prompt_tokens": 3}"#)
        XCTAssertNil(MenubarMetricsStore.liveRates(from: statsWithoutActivity))
    }

    func testAverageRatesPassThroughSnapshotFields() throws {
        XCTAssertNil(MenubarMetricsStore.averageRates(from: nil))

        let stats = try decodeStats(
            #"{"avg_prefill_tps": 512.3, "avg_generation_tps": 48.7}"#
        )
        let rates = try XCTUnwrap(MenubarMetricsStore.averageRates(from: stats))
        XCTAssertEqual(rates.promptTps, 512.3)
        XCTAssertEqual(rates.generationTps, 48.7)
    }

    // MARK: - History ring buffer

    func testHistoryAppendCapsAtCapacityDroppingOldest() {
        var series: [Double] = []
        for value in 0..<(MenubarMetricsStore.historyCapacity + 5) {
            MenubarMetricsStore.append(&series, Double(value))
        }

        XCTAssertEqual(series.count, MenubarMetricsStore.historyCapacity)
        XCTAssertEqual(series.first, 5)
        XCTAssertEqual(series.last, Double(MenubarMetricsStore.historyCapacity + 4))
    }

    func testApplyTickRecordsRatesAndRollsHistory() {
        let store = MenubarMetricsStore()
        store.applyTick(
            live: MetricRates(promptTps: 100, generationTps: 10),
            average: MetricRates(promptTps: 200, generationTps: 20),
            alltime: nil,
            serverRunning: true,
            modelsLoaded: nil
        )

        XCTAssertTrue(store.serverIsRunning)
        XCTAssertEqual(store.rates[.live]?.promptTps, 100)
        XCTAssertEqual(store.rates[.average]?.generationTps, 20)
        XCTAssertNil(store.rates[.alltime])
        // Unknown readings still roll a 0 so the graph timeline stays contiguous.
        XCTAssertEqual(store.history[.alltime]?.promptTps, [0])
        XCTAssertEqual(store.history[.live]?.promptTps, [100])
        XCTAssertEqual(store.history[.live]?.generationTps, [10])
    }

    func testMarkServerStoppedBlanksRatesButFreezesHistory() {
        let store = MenubarMetricsStore()
        store.applyTick(
            live: MetricRates(promptTps: 100, generationTps: 10),
            average: MetricRates(promptTps: 200, generationTps: 20),
            alltime: MetricRates(promptTps: 300, generationTps: 30),
            serverRunning: true,
            modelsLoaded: nil
        )

        store.markServerStopped()

        XCTAssertFalse(store.serverIsRunning)
        XCTAssertNil(store.rates[.live])
        XCTAssertNil(store.rates[.average])
        XCTAssertNil(store.rates[.alltime])
        XCTAssertEqual(store.history[.live]?.promptTps, [100])
        XCTAssertEqual(store.history[.alltime]?.generationTps, [30])
    }

    func testModelIsLoadedSurvivesAFailedTickUntilCleared() {
        let store = MenubarMetricsStore()
        func tick(_ modelsLoaded: Int?) {
            store.applyTick(
                live: nil, average: nil, alltime: nil,
                serverRunning: modelsLoaded != nil, modelsLoaded: modelsLoaded
            )
        }
        XCTAssertFalse(store.modelIsLoaded)

        tick(1)
        XCTAssertTrue(store.modelIsLoaded)
        tick(nil)
        XCTAssertTrue(store.modelIsLoaded)
        tick(0)
        XCTAssertFalse(store.modelIsLoaded)

        tick(1)
        store.clearModelIsLoaded()
        XCTAssertFalse(store.modelIsLoaded)
    }

    // MARK: - Model library scope pref

    func testModelLibraryScopeParsesAndFallsBackToAll() {
        let defaults = UserDefaults.standard
        defer { defaults.removeObject(forKey: MenubarMetricPrefs.modelLibraryScopeKey) }

        defaults.removeObject(forKey: MenubarMetricPrefs.modelLibraryScopeKey)
        XCTAssertEqual(MenubarMetricPrefs.modelLibraryScope, .all, "absent → all (legacy behavior)")

        defaults.set("favorites", forKey: MenubarMetricPrefs.modelLibraryScopeKey)
        XCTAssertEqual(MenubarMetricPrefs.modelLibraryScope, .favoritesOnly)

        defaults.set("all", forKey: MenubarMetricPrefs.modelLibraryScopeKey)
        XCTAssertEqual(MenubarMetricPrefs.modelLibraryScope, .all)

        defaults.set("garbage", forKey: MenubarMetricPrefs.modelLibraryScopeKey)
        XCTAssertEqual(MenubarMetricPrefs.modelLibraryScope, .all, "unknown raw values fall back to all")
    }

    // MARK: - Item visibility

    func testItemVisibilityRule() {
        let states = [(false, false), (true, false), (true, true), (false, true)]
        func shown(_ rule: MenuBarItemVisibility) -> [Bool] {
            states.map { rule.isShown(serverRunning: $0.0, modelLoaded: $0.1) }
        }

        XCTAssertEqual(shown(.always), [true, true, true, true])
        XCTAssertEqual(shown(.serverRunning), [false, true, true, false])
        XCTAssertEqual(shown(.modelLoaded), [false, false, true, false])
    }

    func testItemVisibilityPreferenceFallsBackToAlways() {
        let defaults = UserDefaults.standard
        let key = "test.itemVisibility.\(UUID().uuidString)"
        defer { defaults.removeObject(forKey: key) }

        defaults.removeObject(forKey: key)
        XCTAssertEqual(MenubarMetricPrefs.visibility(forKey: key), .always)

        defaults.set("model", forKey: key)
        XCTAssertEqual(MenubarMetricPrefs.visibility(forKey: key), .modelLoaded)

        defaults.set("garbage", forKey: key)
        XCTAssertEqual(MenubarMetricPrefs.visibility(forKey: key), .always)
    }

    func testItemMenuCombinesSwitchAndRule() {
        var isOn = true
        var rule = MenuBarItemVisibility.modelLoaded
        let menu = Binding<MenuBarItemVisibility?>(
            isOn: Binding(get: { isOn }, set: { isOn = $0 }),
            visibility: Binding(get: { rule }, set: { rule = $0 })
        )
        XCTAssertEqual(menu.wrappedValue, .modelLoaded)

        menu.wrappedValue = nil
        XCTAssertFalse(isOn)
        XCTAssertEqual(rule, .modelLoaded)
        XCTAssertNil(menu.wrappedValue)

        menu.wrappedValue = .serverRunning
        XCTAssertTrue(isOn)
        XCTAssertEqual(rule, .serverRunning)
    }

    // MARK: - Glyph formatting

    func testFormatTpsCoversUnknownWholeAndCompactRanges() {
        XCTAssertEqual(MenubarMetricGlyph.formatTps(nil), "–")
        XCTAssertEqual(MenubarMetricGlyph.formatTps(.infinity), "–")
        XCTAssertEqual(MenubarMetricGlyph.formatTps(-3), "0tk/s")
        XCTAssertEqual(MenubarMetricGlyph.formatTps(0), "0tk/s")
        XCTAssertEqual(MenubarMetricGlyph.formatTps(24.4), "24tk/s")
        XCTAssertEqual(MenubarMetricGlyph.formatTps(999.6), "1000tk/s")
        XCTAssertEqual(MenubarMetricGlyph.formatTps(12_345), "12.3ktk/s")
    }

    func testSignatureIsStableForIdenticalReadingsAndTracksEveryInput() {
        let base = MenubarMetricGlyph.signature(
            tag: "LIV", promptValue: "500t/s", generationValue: "24t/s",
            darkMenubar: false
        )

        XCTAssertEqual(
            base,
            MenubarMetricGlyph.signature(
                tag: "LIV", promptValue: "500t/s", generationValue: "24t/s",
                darkMenubar: false
            ),
            "identical readings must not trigger a re-raster"
        )

        XCTAssertNotEqual(base, MenubarMetricGlyph.signature(
            tag: "AVG", promptValue: "500t/s", generationValue: "24t/s",
            darkMenubar: false
        ))
        XCTAssertNotEqual(base, MenubarMetricGlyph.signature(
            tag: "LIV", promptValue: "501t/s", generationValue: "24t/s",
            darkMenubar: false
        ))
        XCTAssertNotEqual(base, MenubarMetricGlyph.signature(
            tag: "LIV", promptValue: "500t/s", generationValue: "25t/s",
            darkMenubar: false
        ))
        XCTAssertNotEqual(base, MenubarMetricGlyph.signature(
            tag: "LIV", promptValue: "500t/s", generationValue: "24t/s",
            darkMenubar: true
        ))
    }
}

/// Coverage for the menubar diagnostic log the hidden-icon alert's View Log
/// button and `omlx diagnose menubar` both read. Every case redirects
/// `MenubarLog.url` at a temp file so the user's real log is never touched.
@MainActor
final class MenubarLogTests: XCTestCase {

    private var tempDirectory: URL!
    private var originalURL: URL!

    override func setUp() {
        super.setUp()
        originalURL = MenubarLog.url
        tempDirectory = FileManager.default.temporaryDirectory
            .appendingPathComponent("MenubarLogTests-\(UUID().uuidString)", isDirectory: true)
        MenubarLog.url = tempDirectory.appendingPathComponent("menubar.log")
    }

    override func tearDown() {
        MenubarLog.url = originalURL
        try? FileManager.default.removeItem(at: tempDirectory)
        super.tearDown()
    }

    private func contents() throws -> String {
        try String(contentsOf: MenubarLog.url, encoding: .utf8)
    }

    func testWriteCreatesTheFileAndAppends() throws {
        MenubarLog.write("first")
        MenubarLog.write("second")

        let lines = try contents().split(separator: "\n").map(String.init)
        XCTAssertEqual(lines.count, 2)
        XCTAssertTrue(lines[0].hasSuffix(" first"), "unexpected line: \(lines[0])")
        XCTAssertTrue(lines[1].hasSuffix(" second"), "unexpected line: \(lines[1])")
        // Timestamp prefix is what makes a shared log readable — assert the
        // shape rather than a literal date.
        XCTAssertNotNil(
            lines[0].range(of: #"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} "#, options: .regularExpression)
        )
    }

    func testWriteTrimsRunawayFileAndKeepsWholeLines() throws {
        try FileManager.default.createDirectory(
            at: tempDirectory,
            withIntermediateDirectories: true
        )
        // One long line, then filler past the trim threshold: the tail cut
        // lands mid-line, so the partial fragment has to be dropped.
        let filler = String(repeating: "x", count: 511) + "\n"
        var seed = "STALE-HEAD " + filler
        while seed.utf8.count < MenubarLog.maxBytes + 4096 {
            seed += filler
        }
        try seed.write(to: MenubarLog.url, atomically: true, encoding: .utf8)

        MenubarLog.write("after trim")

        let text = try contents()
        let size = text.utf8.count
        XCTAssertLessThanOrEqual(size, MenubarLog.keepBytes + 256)
        XCTAssertFalse(text.contains("STALE-HEAD"), "trim kept the head instead of the tail")
        XCTAssertTrue(text.hasSuffix("after trim\n"))
        for line in text.split(separator: "\n").dropLast() {
            XCTAssertEqual(line.count, 511, "trim left a partial line: \(line.prefix(32))…")
        }
    }

    func testOpenSeedsTheFileWhenMissing() throws {
        XCTAssertFalse(FileManager.default.fileExists(atPath: MenubarLog.url.path))
        // Only the seeding half is asserted; `open` also hands the URL to
        // NSWorkspace, which is a no-op worth nothing in a test run.
        MenubarLog.write("log opened before any probe ran")
        XCTAssertTrue(FileManager.default.fileExists(atPath: MenubarLog.url.path))
        XCTAssertTrue(try contents().hasSuffix("log opened before any probe ran\n"))
    }
}

final class MenubarVisibilityWatcherTests: XCTestCase {
    func testOcclusionWhileTheWholeMenuBarIsHidden() {
        XCTAssertFalse(MenubarVisibilityWatcher.occlusionIndicatesHiddenItem(
            menuBarVisible: false, onScreen: true, underNotch: false
        ))
        XCTAssertTrue(MenubarVisibilityWatcher.occlusionIndicatesHiddenItem(
            menuBarVisible: true, onScreen: true, underNotch: false
        ))
        XCTAssertTrue(MenubarVisibilityWatcher.occlusionIndicatesHiddenItem(
            menuBarVisible: false, onScreen: false, underNotch: false
        ))
        XCTAssertTrue(MenubarVisibilityWatcher.occlusionIndicatesHiddenItem(
            menuBarVisible: false, onScreen: true, underNotch: true
        ))
    }

    @MainActor
    func testAlertStaysOpenWithoutAModalSessionUntilAButtonIsClicked() {
        let item = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)
        defer { NSStatusBar.system.removeStatusItem(item) }
        let watcher = MenubarVisibilityWatcher(initial: item) { item }
        let alert = NSAlert()
        for title in ["First", "Second", "Third", "Fourth"] {
            alert.addButton(withTitle: title)
        }

        var responses: [Int] = []
        for button in alert.buttons {
            watcher.present(alert) { responses.append($0.rawValue) }
            XCTAssertTrue(alert.window.isVisible)
            XCTAssertNil(NSApp.modalWindow)
            button.performClick(nil)
            XCTAssertFalse(alert.window.isVisible)
        }
        XCTAssertEqual(responses, [1000, 1001, 1002, 1003])
    }
}

/// Item frame and window bounds come from three 1504x846 displays side by side.
final class MenubarFullScreenTests: XCTestCase {
    private let item = CGRect(x: 811, y: 816, width: 38, height: 30)

    private func covers(_ bounds: CGRect, layer: Int = 0) -> Bool {
        MenubarFullScreen.covers(
            itemFrame: item,
            primaryScreenHeight: 846,
            windows: [[
                kCGWindowLayer as String: layer,
                kCGWindowBounds as String: bounds.dictionaryRepresentation
            ]]
        )
    }

    func testFullScreenWindowOnTheItemsDisplayCoversTheItem() {
        XCTAssertTrue(covers(CGRect(x: 0, y: 0, width: 1504, height: 846)))
        XCTAssertFalse(covers(CGRect(x: -1504, y: 0, width: 1504, height: 846)))
    }

    func testWindowBelowTheMenuBarDoesNotCoverTheItem() {
        XCTAssertFalse(covers(CGRect(x: 0, y: 30, width: 1504, height: 816)))
    }

    func testDesktopAndMenuBarWindowsDoNotCoverTheItem() {
        XCTAssertFalse(covers(CGRect(x: 0, y: 0, width: 1504, height: 846), layer: -2_147_483_622))
        XCTAssertFalse(covers(CGRect(x: 0, y: 0, width: 1504, height: 30), layer: 24))
    }
}

/// 14-inch MacBook Pro at 1512x982: the notch spans x 663...848. Item x
/// values come from a real menubar.log on that screen.
final class MenubarNotchTests: XCTestCase {
    private let builtIn = CGRect(x: 0, y: 0, width: 1512, height: 982)

    private func covers(x: CGFloat, screen: CGRect? = nil, notch: Bool = true) -> Bool {
        let screen = screen ?? builtIn
        return MenubarNotch.covers(
            itemFrame: CGRect(x: screen.minX + x, y: 949, width: 38, height: 33),
            screenFrame: screen,
            leftAreaWidth: notch ? 663 : nil,
            rightAreaWidth: notch ? 664 : nil
        )
    }

    func testLoggedHiddenItemsSitBehindTheNotch() {
        XCTAssertTrue(covers(x: 773))
        XCTAssertTrue(covers(x: 822))
        XCTAssertFalse(covers(x: 886))
        XCTAssertFalse(covers(x: 971))
    }

    func testNotchFollowsTheScreenOrigin() {
        let rightOfExternal = CGRect(x: 1920, y: -98, width: 1512, height: 982)
        XCTAssertTrue(covers(x: 800, screen: rightOfExternal))
        XCTAssertFalse(covers(x: 900, screen: rightOfExternal))
    }

    func testScreenWithoutANotchNeverCovers() {
        XCTAssertFalse(covers(x: 800, notch: false))
    }
}
