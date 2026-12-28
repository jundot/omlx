// Appearance pane: menubar refresh cadence, the Dock-icon override, and the
// per-metric menubar item controls. Everything here is app-local UserDefaults
// (settings.json is server-owned); the menubar controller and AppDelegate
// pick changes up through the UserDefaults change notification, so the
// screen needs no view model and no onChange plumbing.

import SwiftUI

struct AppearanceScreen: View {
    @AppStorage(MenubarMetricPrefs.refreshIntervalKey)
    private var refreshInterval = 1.0
    @AppStorage(MenubarMetricPrefs.showDockIconKey)
    private var showDockIcon = false
    @AppStorage(MenubarMetricPrefs.liveKey)
    private var showLiveActivity = false
    @AppStorage(MenubarMetricPrefs.liveVisibilityKey)
    private var liveVisibility = MenuBarItemVisibility.always
    @AppStorage(MenubarMetricPrefs.averageKey)
    private var showAverageActivity = false
    @AppStorage(MenubarMetricPrefs.averageVisibilityKey)
    private var averageVisibility = MenuBarItemVisibility.always
    @AppStorage(MenubarMetricPrefs.alltimeKey)
    private var showAlltimeActivity = false
    @AppStorage(MenubarMetricPrefs.alltimeVisibilityKey)
    private var alltimeVisibility = MenuBarItemVisibility.always
    @AppStorage(MenubarMetricPrefs.cpuItemKey)
    private var showCPUItem = false
    @AppStorage(MenubarMetricPrefs.gpuItemKey)
    private var showGPUItem = false
    @AppStorage(MenubarMetricPrefs.memoryItemKey)
    private var showMemoryItem = false
    @AppStorage(MenubarMetricPrefs.modelLibraryScopeKey)
    private var modelLibraryScope = MenuBarModelScope.all.rawValue
    @AppStorage(EnhancedReadability.enabledKey)
    private var enhancedReadability = false
    @AppStorage(NumberScale.storageKey)
    private var numberScale = NumberScale.compact.rawValue

    private let itemOptions: [(MenuBarItemVisibility?, String)] = [
        (
            nil,
            String(
                localized: "appearance.item_visibility.off",
                defaultValue: "Off",
                comment: "Menu bar item option that turns the item off"
            )
        ),
        (
            .always,
            String(
                localized: "appearance.item_visibility.always",
                defaultValue: "Always",
                comment: "Menu bar item option that always shows the item"
            )
        ),
        (
            .serverRunning,
            String(
                localized: "appearance.item_visibility.server",
                defaultValue: "While the Server Is Running",
                comment: "Menu bar item option that shows the item only while the server is running"
            )
        ),
    ]

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            SectionHeader(String(
                localized: "appearance.section.general",
                defaultValue: "General",
                comment: "Appearance screen section header for the basic options"
            ))
            ListGroup {
                Row(
                    label: String(
                        localized: "appearance.row.refresh_interval",
                        defaultValue: "Refresh Interval",
                        comment: "Appearance row label for the menubar refresh cadence picker"
                    ),
                    sublabel: String(
                        localized: "appearance.row.refresh_interval.sub",
                        defaultValue: "How often menu bar items and their graphs update.",
                        comment: "Appearance row sublabel for the menubar refresh cadence picker"
                    )
                ) {
                    Popup(selection: $refreshInterval, width: .controlCompact, options: [
                        (0.5, "0.5 s"),
                        (1.0, "1 s"),
                        (2.0, "2 s"),
                        (3.0, "3 s"),
                    ])
                }
                Row(
                    label: String(
                        localized: "appearance.row.show_dock_icon",
                        defaultValue: "Show Dock Icon",
                        comment: "Appearance row label for the permanent Dock icon toggle"
                    ),
                    sublabel: String(
                        localized: "appearance.row.show_dock_icon.sub",
                        defaultValue: "Keep the Dock icon visible even when no window is open.",
                        comment: "Appearance row sublabel for the permanent Dock icon toggle"
                    )
                ) {
                    RowSwitch(isOn: $showDockIcon)
                }
                // Sits right under the Dock toggle because that's where people
                // look for it — the Dock icon and the menu bar icon read as one
                // pair, and "Show Dock Icon" was being clicked in the hope it
                // would bring the menu bar icon back (#2368).
                Row(
                    label: String(
                        localized: "appearance.row.menubar_icon",
                        defaultValue: "Menu Bar Icon",
                        comment: "Appearance row label for the menu bar icon restore action"
                    ),
                    sublabel: String(
                        localized: "appearance.row.menubar_icon.sub",
                        defaultValue: "Bring the oMLX icon back if it was removed from the menu bar. Separate from the Dock icon.",
                        comment: "Appearance row sublabel for the menu bar icon restore action"
                    )
                ) {
                    Button {
                        NotificationCenter.default.post(
                            name: MenubarController.restoreIconRequestNotification,
                            object: nil
                        )
                    } label: {
                        Text(String(
                            localized: "appearance.row.menubar_icon.restore",
                            defaultValue: "Restore",
                            comment: "Appearance button title that restores the menu bar icon"
                        ))
                    }
                    .buttonStyle(.omlx(.normal, size: .small))
                }
                // Mirrors the web console's Number scale selector (#4633), so
                // the two surfaces can be set to read the same way.
                Row(
                    label: String(
                        localized: "appearance.row.number_scale",
                        defaultValue: "Number Scale",
                        comment: "Appearance row label for the number scale picker"
                    ),
                    sublabel: String(
                        localized: "appearance.row.number_scale.sub",
                        defaultValue: "Applies to counts in the window; the menu bar stays compact.",
                        comment: "Appearance row sublabel explaining where the number scale applies"
                    ),
                    isLast: true
                ) {
                    Segmented(selection: $numberScale, options: [
                        (
                            NumberScale.compact.rawValue,
                            String(
                                localized: "appearance.number_scale.compact",
                                defaultValue: "Higher Units",
                                comment: "Number scale option that shows large counts in 万 or M and similar units"
                            )
                        ),
                        (
                            NumberScale.exact.rawValue,
                            String(
                                localized: "appearance.number_scale.exact",
                                defaultValue: "Exact Digits",
                                comment: "Number scale option that shows every digit of a count"
                            )
                        ),
                    ])
                }
            }

            SectionHeader(String(
                localized: "appearance.section.model_library",
                defaultValue: "Menu Bar Model Library",
                comment: "Appearance screen section header for the Models submenu scope"
            ))
            .padding(.top, 18)
            ListGroup {
                Row(
                    label: String(
                        localized: "appearance.row.visible_models",
                        defaultValue: "Visible Models",
                        comment: "Appearance row label for the Models submenu scope picker"
                    ),
                    sublabel: String(
                        localized: "appearance.row.visible_models.sub",
                        defaultValue: "Which models the menu bar Models menu lists. Loaded models always show.",
                        comment: "Appearance row sublabel for the Models submenu scope picker"
                    ),
                    isLast: true
                ) {
                    Segmented(selection: $modelLibraryScope, options: [
                        (
                            MenuBarModelScope.favoritesOnly.rawValue,
                            String(
                                localized: "appearance.model_scope.favorites",
                                defaultValue: "Favorites Only",
                                comment: "Models submenu scope option that lists only favorite models"
                            )
                        ),
                        (
                            MenuBarModelScope.all.rawValue,
                            String(
                                localized: "appearance.model_scope.all",
                                defaultValue: "All Models",
                                comment: "Models submenu scope option that lists the whole library"
                            )
                        ),
                    ])
                }
            }

            SectionHeader(
                String(
                    localized: "appearance.section.menubar_items",
                    defaultValue: "Menu Bar Items",
                    comment: "Appearance screen section header for the metric item toggles"
                ),
                subtitle: String(
                    localized: "appearance.section.menubar_items.sub",
                    defaultValue: "Each item shows prompt-processing and token-generation speed in the menu bar. Click one for details and a live graph.",
                    comment: "Appearance screen section subtitle explaining the metric items"
                )
            )
            .padding(.top, 18)
            ListGroup {
                Row(
                    label: String(
                        localized: "appearance.row.live_activity",
                        defaultValue: "Live Activity",
                        comment: "Appearance row label for the LIV menubar item toggle"
                    ),
                    sublabel: String(
                        localized: "appearance.row.live_activity.sub",
                        defaultValue: "Current speeds across running requests (LIV).",
                        comment: "Appearance row sublabel for the LIV menubar item toggle"
                    )
                ) {
                    Popup(
                        selection: Binding(isOn: $showLiveActivity, visibility: $liveVisibility),
                        width: .controlMedium,
                        options: itemOptions + [
                            (
                                .modelLoaded,
                                String(
                                    localized: "appearance.item_visibility.model",
                                    defaultValue: "While a Model Is Loaded",
                                    comment: "Menu bar item option that shows the item only while a model is loaded"
                                )
                            ),
                        ]
                    )
                }
                Row(
                    label: String(
                        localized: "appearance.row.average_activity",
                        defaultValue: "Average Session Activity",
                        comment: "Appearance row label for the AVG menubar item toggle"
                    ),
                    sublabel: String(
                        localized: "appearance.row.average_activity.sub",
                        defaultValue: "Average speeds since the server started (AVG).",
                        comment: "Appearance row sublabel for the AVG menubar item toggle"
                    )
                ) {
                    Popup(
                        selection: Binding(isOn: $showAverageActivity, visibility: $averageVisibility),
                        width: .controlMedium,
                        options: itemOptions
                    )
                }
                Row(
                    label: String(
                        localized: "appearance.row.alltime_activity",
                        defaultValue: "All Time Activity",
                        comment: "Appearance row label for the ALL menubar item toggle"
                    ),
                    sublabel: String(
                        localized: "appearance.row.alltime_activity.sub",
                        defaultValue: "Average speeds across all sessions (ALL).",
                        comment: "Appearance row sublabel for the ALL menubar item toggle"
                    )
                ) {
                    Popup(
                        selection: Binding(isOn: $showAlltimeActivity, visibility: $alltimeVisibility),
                        width: .controlMedium,
                        options: itemOptions
                    )
                }
                Row(
                    label: String(
                        localized: "appearance.row.cpu_item",
                        defaultValue: "CPU",
                        comment: "Appearance row label for the CPU usage bar menubar item toggle"
                    ),
                    sublabel: String(
                        localized: "appearance.row.cpu_item.sub",
                        defaultValue: "CPU usage as a vertical bar.",
                        comment: "Appearance row sublabel for the CPU usage bar menubar item toggle"
                    )
                ) {
                    RowSwitch(isOn: $showCPUItem)
                }
                Row(
                    label: String(
                        localized: "appearance.row.gpu_item",
                        defaultValue: "GPU",
                        comment: "Appearance row label for the GPU usage bar menubar item toggle"
                    ),
                    sublabel: String(
                        localized: "appearance.row.gpu_item.sub",
                        defaultValue: "GPU usage as a vertical bar.",
                        comment: "Appearance row sublabel for the GPU usage bar menubar item toggle"
                    )
                ) {
                    RowSwitch(isOn: $showGPUItem)
                }
                Row(
                    label: String(
                        localized: "appearance.row.memory_item",
                        defaultValue: "Memory",
                        comment: "Appearance row label for the memory usage bar menubar item toggle"
                    ),
                    sublabel: String(
                        localized: "appearance.row.memory_item.sub",
                        defaultValue: "Memory usage as a vertical bar (MEM).",
                        comment: "Appearance row sublabel for the memory usage bar menubar item toggle"
                    ),
                    isLast: true
                ) {
                    RowSwitch(isOn: $showMemoryItem)
                }
            }

            SectionHeader(String(
                localized: "appearance.section.readability",
                defaultValue: "Enhanced Readability",
                comment: "Appearance section header for the Enhanced Readability preference"
            ))
            ListGroup {
                Row(
                    label: String(
                        localized: "appearance.row.enhanced_readability",
                        defaultValue: "Enhanced Readability",
                        comment: "Appearance row label for the Enhanced Readability toggle"
                    ),
                    sublabel: String(
                        localized: "appearance.row.enhanced_readability.sub",
                        defaultValue: "Raise low-contrast text to the primary color for higher readability.",
                        comment: "Appearance row sublabel describing Enhanced Readability"
                    ),
                    isLast: true
                ) {
                    RowSwitch(isOn: $enhancedReadability)
                }
            }
        }
    }
}

#Preview("AppearanceScreen") {
    ScrollView {
        AppearanceScreen()
            .padding(24)
    }
    .frame(width: 640, height: 520)
    .omlxThemed()
}
