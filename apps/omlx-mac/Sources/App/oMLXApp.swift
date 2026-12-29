// SwiftUI shell. The main AppView is a `Window` scene managed by SwiftUI
// (state restoration, autosave, opt-in lifecycle). AppDelegate stays in
// charge of the menubar + server bootstrap + Welcome wizard.
//
// Window lifecycle
//   • `.defaultLaunchBehavior(.suppressed)` keeps the window from appearing
//     at launch — we're a menubar-first app and the user opens it via the
//     status-item's "Admin Panel" command (or the Welcome wizard on first
//     run, which lives in its own manual NSWindow controller).
//   • `.handlesExternalEvents(matching: ["main"])` lets AppDelegate trigger
//     the window the FIRST time by sending `omlxapp://main` to this exact app
//     bundle when no NSWindow instance has been created yet. Subsequent shows
//     just `makeKeyAndOrderFront` the cached window.
//   • Dock-icon toggle (regular when visible, accessory when closed) is
//     handled by AppDelegate via NSWindow notification observers — not in
//     this file — so the welcome flow shares the same dock-icon logic.

import Darwin
import SwiftUI

@main
enum OMLXEntryPoint {
    static func main() {
        do {
            if let request = try UpdateInstaller.workerRequest(
                from: CommandLine.arguments
            ) {
                exit(UpdateInstaller.runWorker(request))
            }
        } catch {
            NSLog("oMLX: invalid updater worker invocation: %@", error.localizedDescription)
            exit(EXIT_FAILURE)
        }

        OMLXApp.main()
    }
}

struct OMLXApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var appDelegate

    var body: some Scene {
        // Empty title string keeps the toolbar zone free of "oMLX" text
        // (SwiftUI macOS 26 renders the Window title in the unified toolbar
        // regardless of NSWindow.titleVisibility). The Window menu / Dock
        // right-click menu show the bundle display name ("oMLX") as a
        // fallback when title is empty, so we don't lose the in-menu name.
        Window("", id: "main") {
            AppView()
                .environment(appDelegate.services)
        }
        .defaultLaunchBehavior(.suppressed)
        .handlesExternalEvents(matching: ["main"])
        // A normal window: AppView's minimum size, otherwise freely
        // resizable, zoomable and full-screen capable.
        .defaultSize(width: 1100, height: 760)
        .windowResizability(.contentMinSize)
        .commands {
            CommandGroup(replacing: .appTermination) {
                Button(String(localized: "app.command.close_window",
                              defaultValue: "Close Window",
                              comment: "App menu command that hides all windows and drops the Dock icon")) {
                    appDelegate.hideWindowsAndDropDockIcon()
                }
                .keyboardShortcut("q", modifiers: .command)
                Button(String(localized: "menubar.item.quit",
                              defaultValue: "Quit oMLX",
                              comment: "Menubar item that terminates the app (Cmd-Q)")) {
                    NSApp.terminate(nil)
                }
                .keyboardShortcut("q", modifiers: [.command, .option])
            }
        }
    }
}
