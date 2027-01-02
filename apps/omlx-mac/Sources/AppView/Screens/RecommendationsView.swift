import SwiftUI

enum RecommendationState: Equatable {
    case idle
    case downloading(percent: Double)
    case downloaded
}

struct RecommendationsView: View {
    let recommendations: HFRecommendationsResponse?
    let error: String?
    let isStarting: Bool
    let state: (String) -> RecommendationState
    let onDownload: (String) -> Void
    let onRetry: () -> Void

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        if let recommendations {
            content(recommendations)
        } else {
            ListGroup {
                FreeRow(isLast: true, verticalPadding: 24) {
                    VStack(spacing: 10) {
                        if let error {
                            Text(error)
                            Button(String(localized: "downloads.recommendations.retry",
                                          defaultValue: "Try again",
                                          comment: "Button that reloads the recommended models after an error"),
                                   action: onRetry)
                                .buttonStyle(.omlx(.normal, size: .small))
                        } else {
                            ProgressView().controlSize(.small)
                            Text(String(localized: "downloads.recommendations.loading",
                                        defaultValue: "Checking which models fit this Mac…",
                                        comment: "Placeholder while the recommended models load"))
                        }
                    }
                    .font(.omlxText(DesignTokens.FontSize.callout))
                    .foregroundStyle(theme.textSecondary)
                    .frame(maxWidth: .infinity)
                }
            }
        }
    }

    @ViewBuilder
    private func content(_ rec: HFRecommendationsResponse) -> some View {
        let sections = rec.sections

        if rec.stale {
            HintLine(text: String(localized: "downloads.recommendations.stale",
                                  defaultValue: "Showing the last list. Hugging Face could not be reached.",
                                  comment: "Note above the recommended models when the list could not be refreshed"),
                     icon: "exclamationmark.triangle")
                .padding(.horizontal, 28)
                .padding(.bottom, 8)
        }

        MacSummaryCard(rec: rec)

        SectionHeader(String(localized: "downloads.recommendations.best.title",
                             defaultValue: "Best for your Mac",
                             comment: "Section heading for the best recommended models"),
                      subtitle: String(localized: "downloads.recommendations.best.subtitle",
                                       defaultValue: "Builds that load with your current settings and leave room for at least 32K tokens of chat. Models of similar smarts are ordered by downloads.",
                                       comment: "Subtitle of the best recommended models"))
        if sections.best.isEmpty {
            ListGroup {
                emptyRow(String(localized: "downloads.recommendations.best.empty",
                                defaultValue: "Nothing fits with the current settings. You can raise the memory limits under Performance.",
                                comment: "Shown when no recommended model fits in memory"),
                         isLast: true)
            }
        } else {
            HStack(alignment: .top, spacing: 10) {
                ForEach(sections.best) { item in
                    BestCard(item: item,
                             usableBytes: rec.memory.scenarios.now.usableBytes,
                             isBestMatch: item.id == sections.best.first?.id,
                             action: action(item, rec, kind: .primary))
                }
            }
            .fixedSize(horizontal: false, vertical: true)
            .padding(.horizontal, 14)
            .padding(.top, 8)
            .padding(.bottom, 6)

            SectionHeader(String(localized: "downloads.recommendations.smarter.title",
                                 defaultValue: "Smarter, but slower",
                                 comment: "Section heading for smarter, slower models"),
                          subtitle: String(localized: "downloads.recommendations.smarter.subtitle",
                                           defaultValue: "When answer quality matters more than speed.",
                                           comment: "Subtitle of the smarter, slower models"))
            ListGroup {
                groupTitle(String(localized: "downloads.recommendations.bigger.title",
                                  defaultValue: "Bigger model, fewer bits",
                                  comment: "Group heading for larger models at lower precision"),
                           subtitle: String(localized: "downloads.recommendations.bigger.subtitle",
                                            defaultValue: "More parameters usually means more knowledge and better reasoning, even at lower precision.",
                                            comment: "Explains why a larger model at lower precision can be better"))
                rows(sections.bigger, rec, isLastGroup: false) { item in
                    let params = item.totalParams.paramsText
                    let speed = item.speedComparison
                    return String(localized: "downloads.recommendations.note.bigger",
                                  defaultValue: "\(params) parameters packed into fewer bits · \(speed)",
                                  comment: "Note on a larger model. Placeholders: parameter count, speed comparison")
                }
                if sections.bigger.isEmpty {
                    emptyRow(biggerEmptyText(sections), isLast: false)
                }
                groupTitle(String(localized: "downloads.recommendations.precise.title",
                                  defaultValue: "Same model, more bits",
                                  comment: "Group heading for higher-precision builds of the best models"),
                           subtitle: String(localized: "downloads.recommendations.precise.subtitle",
                                            defaultValue: "Closer to the original weights. Slower because each token reads more memory.",
                                            comment: "Explains the trade-off of higher-precision builds"))
                rows(sections.precise, rec, isLastGroup: true) { item in
                    let speed = item.speedComparison
                    return String(localized: "downloads.recommendations.note.precise",
                                  defaultValue: "same model with more bits · \(speed) · usually a small quality gain",
                                  comment: "Note on a higher-precision build. Placeholder: speed comparison")
                }
                if sections.precise.isEmpty {
                    emptyRow(String(localized: "downloads.recommendations.precise.empty",
                                    defaultValue: "No higher-precision build of the recommended models fits right now.",
                                    comment: "Shown when no higher-precision build fits in memory"),
                             isLast: true)
                }
            }

            SectionHeader(String(localized: "downloads.recommendations.faster.title",
                                 defaultValue: "Faster, but less capable",
                                 comment: "Section heading for faster, less capable models"),
                          subtitle: String(localized: "downloads.recommendations.faster.subtitle",
                                           defaultValue: "Quick replies, very long chats, or running alongside other apps.",
                                           comment: "Subtitle of the faster, less capable models"))
            ListGroup {
                rows(sections.faster, rec, isLastGroup: true) { item in
                    let speed = item.speedComparison
                    return String(localized: "downloads.recommendations.note.faster",
                                  defaultValue: "\(speed) · more room for long chats and other apps",
                                  comment: "Note on a faster model. Placeholder: speed comparison")
                }
                if sections.faster.isEmpty {
                    emptyRow(String(localized: "downloads.recommendations.faster.empty",
                                    defaultValue: "No clearly faster alternative.",
                                    comment: "Shown when there is no clearly faster model"),
                             isLast: true)
                }
            }
        }

        let sources = rec.authors.map { "huggingface.co/\($0)" }.joined(separator: ", ")
        HintLine(text: String(localized: "downloads.recommendations.footer",
                              defaultValue: "Models from \(sources). oQ is oMLX quantization; higher numbers are more precise and larger.",
                              comment: "Footnote below the recommended models. Placeholder: list of Hugging Face pages"))
            .padding(.horizontal, 28)
            .padding(.vertical, 8)
    }

    private func action(
        _ item: HFRecommendedBuild,
        _ rec: HFRecommendationsResponse,
        kind: OMLXButtonStyle.Kind
    ) -> DownloadAction {
        DownloadAction(
            kind: kind,
            state: state(item.repoId),
            isStarting: isStarting,
            isDiskShort: rec.disk.freeBytes > 0 && item.downloadBytes > rec.disk.freeBytes,
            onDownload: { onDownload(item.repoId) }
        )
    }

    private func rows(
        _ items: [HFRecommendedBuild],
        _ rec: HFRecommendationsResponse,
        isLastGroup: Bool,
        note: @escaping (HFRecommendedBuild) -> String
    ) -> some View {
        ForEach(items) { item in
            FreeRow(isLast: isLastGroup && item.id == items.last?.id) {
                BuildRow(item: item,
                         usableBytes: rec.memory.scenarios.now.usableBytes,
                         note: note(item),
                         action: action(item, rec, kind: .normal))
            }
        }
    }

    private func groupTitle(_ title: String, subtitle: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title)
                .font(.omlxText(DesignTokens.FontSize.callout, weight: .semibold))
                .foregroundStyle(theme.text)
            Text(subtitle)
                .font(.omlxText(DesignTokens.FontSize.subheadline))
                .foregroundStyle(theme.textSecondary)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.horizontal, 14)
        .padding(.top, 12)
    }

    private func emptyRow(_ text: String, isLast: Bool) -> some View {
        FreeRow(isLast: isLast) {
            Text(text)
                .font(.omlxText(DesignTokens.FontSize.callout))
                .foregroundStyle(theme.textTertiary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    private func biggerEmptyText(_ sections: HFRecommendationsResponse.Sections) -> String {
        let bestNames = Set(sections.best.map(\.name))
        let smartest = sections.best.map(\.smarts).max() ?? 0
        let models = sections.unlock
            .filter { $0.kind == "fits" && $0.smarts > smartest && !bestNames.contains($0.name) }
            .map { "\($0.name) \($0.quantLabel)" }
            .formatted(.list(type: .and))
        guard !models.isEmpty else {
            return String(localized: "downloads.recommendations.bigger.empty",
                          defaultValue: "No bigger model fits right now.",
                          comment: "Shown when no larger model fits in memory")
        }
        return String(localized: "downloads.recommendations.bigger.empty_unlock",
                      defaultValue: "No bigger model fits right now. With higher memory limits, \(models) would fit. See Performance.",
                      comment: "Shown when larger models need higher memory limits. Placeholder: model names")
    }
}

// MARK: - Your Mac

private struct MacSummaryCard: View {
    let rec: HFRecommendationsResponse

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        ListGroup {
            FreeRow(isLast: true, verticalPadding: 14) {
                VStack(alignment: .leading, spacing: 12) {
                    HStack(alignment: .top, spacing: 12) {
                        ModelIconTile(systemSymbol: "cpu")
                        VStack(alignment: .leading, spacing: 2) {
                            caption(String(localized: "downloads.recommendations.your_mac",
                                           defaultValue: "Your Mac",
                                           comment: "Label above this Mac's chip name"))
                            Text(chipLine)
                                .font(.omlxText(DesignTokens.FontSize.title3, weight: .semibold))
                                .foregroundStyle(theme.text)
                            caption(memoryLine)
                        }
                        Spacer(minLength: 12)
                        VStack(alignment: .trailing, spacing: 2) {
                            caption(String(localized: "downloads.recommendations.usable",
                                           defaultValue: "Memory for models and chat",
                                           comment: "Label above the memory available to models"))
                            Text(rec.memory.scenarios.now.usableBytes.gbText)
                                .font(.omlxText(DesignTokens.FontSize.title1, weight: .bold))
                                .foregroundStyle(theme.text)
                        }
                    }
                    memoryBar
                    FlowLayout(spacing: 12) {
                        ForEach(rec.memory.segments) { segment in
                            HStack(spacing: 5) {
                                RoundedRectangle(cornerRadius: 2)
                                    .fill(color(segment.kind))
                                    .frame(width: 9, height: 9)
                                caption(label(segment.kind))
                                Text(segment.bytes.gbText)
                                    .font(.omlxText(DesignTokens.FontSize.subheadline, weight: .medium))
                                    .foregroundStyle(theme.text)
                            }
                        }
                    }
                    Divider()
                    FlowLayout(spacing: 6) {
                        Badge(text: guardText, color: theme.textSecondary)
                        Badge(text: gpuLimitText,
                              color: rec.memory.binding == "metal" ? theme.amberDot : theme.textSecondary)
                        Badge(text: freeSpaceText, color: theme.textSecondary)
                    }
                    caption(String(localized: "downloads.recommendations.estimates",
                                   defaultValue: "Estimates. Real speed depends on chat length and concurrent requests.",
                                   comment: "Note that the recommendation numbers are estimates"))
                }
            }
        }
    }

    private func caption(_ text: String) -> some View {
        Text(text)
            .font(.omlxText(DesignTokens.FontSize.subheadline))
            .foregroundStyle(theme.textSecondary)
    }

    private var memoryBar: some View {
        GeometryReader { geo in
            HStack(spacing: 0) {
                ForEach(rec.memory.segments) { segment in
                    Rectangle()
                        .fill(color(segment.kind))
                        .frame(width: geo.size.width * Double(segment.bytes) / Double(rec.memory.totalBytes))
                }
            }
        }
        .frame(height: 10)
        .background(theme.codeBg)
        .clipShape(Capsule())
        .accessibilityHidden(true)
    }

    private var chipLine: String {
        guard let cores = rec.device.gpuCores, cores > 0 else { return rec.device.chip }
        let gpu = String(localized: "downloads.recommendations.gpu_cores",
                         defaultValue: "\(cores)-core GPU",
                         comment: "GPU core count after the chip name")
        return "\(rec.device.chip) · \(gpu)"
    }

    private var memoryLine: String {
        let memory = rec.memory.totalBytes.gbText
        let bandwidth = rec.device.bandwidthGbps.formatted()
        return String(localized: "downloads.recommendations.memory_line",
                      defaultValue: "\(memory) unified memory · \(bandwidth) GB/s memory bandwidth",
                      comment: "This Mac's memory. Placeholders: memory size, bandwidth number")
    }

    private var guardText: String {
        let tier = switch rec.memory.tier {
        case "safe": String(localized: "performance.memory.guard_tier.safe",
                            defaultValue: "Safe",
                            comment: "Memory guard tier option: safe")
        case "aggressive": String(localized: "performance.memory.guard_tier.aggressive",
                                  defaultValue: "Aggressive",
                                  comment: "Memory guard tier option: aggressive")
        case "custom": String(localized: "performance.memory.guard_tier.custom",
                              defaultValue: "Custom",
                              comment: "Memory guard tier option: custom")
        default: String(localized: "performance.memory.guard_tier.balanced",
                        defaultValue: "Balanced",
                        comment: "Memory guard tier option: balanced")
        }
        return String(localized: "downloads.recommendations.chip.memory_guard",
                      defaultValue: "Memory guard: \(tier)",
                      comment: "Chip showing the memory guard tier. Placeholder: tier name")
    }

    private var gpuLimitText: String {
        let size = rec.memory.scenarios.now.metalCapBytes.gbText
        return rec.memory.wiredLimitSet
            ? String(localized: "downloads.recommendations.chip.gpu_limit_set",
                     defaultValue: "GPU memory limit: \(size)",
                     comment: "Chip showing a GPU memory limit the user raised. Placeholder: size")
            : String(localized: "downloads.recommendations.chip.gpu_limit_default",
                     defaultValue: "GPU memory limit: macOS default \(size)",
                     comment: "Chip showing the default GPU memory limit. Placeholder: size")
    }

    private var freeSpaceText: String {
        let size = rec.disk.freeBytes.gbText
        return String(localized: "downloads.recommendations.chip.free_space",
                      defaultValue: "Free space in model folder: \(size)",
                      comment: "Chip showing free disk space. Placeholder: size")
    }

    private func color(_ kind: HFRecommendationsResponse.MemorySegment.Kind) -> Color {
        switch kind {
        case .usable: theme.greenDot
        case .headroom: theme.greenDot.opacity(0.35)
        case .gpuLimit: theme.amberDot.opacity(0.5)
        case .customLimit: theme.textTertiary.opacity(0.35)
        case .reserve: theme.textTertiary
        }
    }

    private func label(_ kind: HFRecommendationsResponse.MemorySegment.Kind) -> String {
        switch kind {
        case .usable: String(localized: "downloads.recommendations.bar.usable",
                             defaultValue: "Models + chat (KV)",
                             comment: "Memory bar legend: memory for models and the KV cache")
        case .headroom: String(localized: "downloads.recommendations.bar.headroom",
                               defaultValue: "Safety headroom",
                               comment: "Memory bar legend: memory kept free as a safety margin")
        case .gpuLimit: String(localized: "downloads.recommendations.bar.gpu_limit",
                               defaultValue: "Above GPU limit",
                               comment: "Memory bar legend: memory the GPU limit rules out")
        case .customLimit: String(localized: "downloads.recommendations.bar.custom_limit",
                                  defaultValue: "Above your custom limit",
                                  comment: "Memory bar legend: memory the custom memory guard ceiling rules out")
        case .reserve: String(localized: "downloads.recommendations.bar.reserve",
                              defaultValue: "macOS + other apps",
                              comment: "Memory bar legend: memory kept for the system and other apps")
        }
    }
}

// MARK: - Builds

private struct BestCard: View {
    let item: HFRecommendedBuild
    let usableBytes: Int64
    let isBestMatch: Bool
    let action: DownloadAction

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            VStack(alignment: .leading, spacing: 4) {
                Text(item.name)
                    .font(.omlxText(DesignTokens.FontSize.body, weight: .semibold))
                    .foregroundStyle(theme.text)
                caption(details)
            }
            BuildBadges(item: item)
            HStack(alignment: .top, spacing: 8) {
                SmartsMeter(item: item)
                    .frame(width: 72, alignment: .leading)
                SpeedMeter(item: item)
            }
            VStack(alignment: .leading, spacing: 5) {
                caption(memoryText)
                MemoryUseBar(item: item, usableBytes: usableBytes)
                caption(chatText)
                if item.tableOnSsd {
                    Text(tableText)
                        .font(.omlxText(DesignTokens.FontSize.subheadline))
                        .foregroundStyle(theme.warningText)
                }
            }
            Spacer(minLength: 0)
            Divider()
            HStack(spacing: 8) {
                caption(downloadText)
                Spacer(minLength: 0)
                action
            }
            .frame(minHeight: 28)
        }
        .padding(12)
        .padding(.top, 4)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .background(theme.groupBg, in: RoundedRectangle(cornerRadius: theme.cornerRadius, style: .continuous))
        .overlay {
            RoundedRectangle(cornerRadius: theme.cornerRadius, style: .continuous)
                .strokeBorder(isBestMatch ? theme.accent : theme.groupBorder, lineWidth: isBestMatch ? 1 : 0.5)
        }
        .overlay(alignment: .topLeading) {
            if isBestMatch {
                Label(String(localized: "downloads.recommendations.best.badge",
                             defaultValue: "Best match",
                             comment: "Badge on the top recommended model"),
                      systemImage: "star.fill")
                    .font(.omlxText(DesignTokens.FontSize.caption, weight: .medium))
                    .foregroundStyle(.white)
                    .padding(.horizontal, 7)
                    .padding(.vertical, 2)
                    .background(theme.accent, in: Capsule())
                    .offset(x: 12, y: -8)
            }
        }
    }

    private func caption(_ text: String) -> some View {
        Text(text)
            .font(.omlxText(DesignTokens.FontSize.subheadline))
            .foregroundStyle(theme.textSecondary)
            .fixedSize(horizontal: false, vertical: true)
    }

    private var details: String {
        let context = item.modelMaxContext.tokensText
        let contextText = String(localized: "downloads.recommendations.context",
                                 defaultValue: "up to \(context) context",
                                 comment: "Longest context a model supports. Placeholder: token count such as 256K")
        return [item.architectureText, contextText, item.downloadsText].joined(separator: " · ")
    }

    private var memoryText: String {
        let size = item.residentBytes.gbText
        let usable = usableBytes.gbText
        return String(localized: "downloads.recommendations.memory_use",
                      defaultValue: "Memory \(size) of \(usable)",
                      comment: "Memory a model takes. Placeholders: model size, available memory")
    }

    private var chatText: String {
        let tokens = item.maxContext.tokensText
        return String(localized: "downloads.recommendations.chat_tokens",
                      defaultValue: "~\(tokens) tokens of chat",
                      comment: "Chat length that fits in the remaining memory. Placeholder: token count such as 256K")
    }

    private var tableText: String {
        let size = item.tableBytes.gbText
        return String(localized: "downloads.recommendations.table_on_ssd",
                      defaultValue: "Reads its \(size) n-gram table from SSD to save memory.",
                      comment: "Note on a model that keeps a lookup table on SSD. Placeholder: size")
    }

    private var downloadText: String {
        let size = item.downloadBytes.gbText
        return String(localized: "downloads.recommendations.download_size",
                      defaultValue: "\(size) download",
                      comment: "Download size of a model. Placeholder: size")
    }
}

private struct BuildRow: View {
    let item: HFRecommendedBuild
    let usableBytes: Int64
    let note: String
    let action: DownloadAction

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                Text(item.name)
                    .font(.omlxText(DesignTokens.FontSize.body, weight: .semibold))
                    .foregroundStyle(theme.text)
                    .lineLimit(1)
                BuildBadges(item: item)
                Spacer(minLength: 8)
                action
            }
            Text([item.architectureText, item.downloadsText, note].joined(separator: " · "))
                .font(.omlxText(DesignTokens.FontSize.subheadline))
                .foregroundStyle(theme.textSecondary)
                .fixedSize(horizontal: false, vertical: true)
            HStack(alignment: .top, spacing: 24) {
                SmartsMeter(item: item)
                SpeedMeter(item: item)
                Spacer(minLength: 0)
                VStack(spacing: 5) {
                    HStack {
                        Text(item.residentBytes.gbText)
                        Spacer()
                        Text(verbatim: "~\(item.maxContext.tokensText)")
                    }
                    .font(.omlxText(DesignTokens.FontSize.subheadline))
                    .foregroundStyle(theme.textSecondary)
                    MemoryUseBar(item: item, usableBytes: usableBytes)
                }
                .frame(width: 200)
            }
        }
    }
}

private struct DownloadAction: View {
    let kind: OMLXButtonStyle.Kind
    let state: RecommendationState
    let isStarting: Bool
    let isDiskShort: Bool
    let onDownload: () -> Void

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        switch state {
        case .downloaded:
            Badge(text: String(localized: "downloads.recommendations.downloaded",
                               defaultValue: "Downloaded",
                               comment: "Badge on a recommended model that is already on this Mac"),
                  color: theme.greenDot)
        case .downloading(let percent):
            HStack(spacing: 6) {
                ProgressBar(progress: percent / 100)
                    .frame(width: 50)
                Text(verbatim: "\(Int(percent))%")
                    .font(.omlxMono(DesignTokens.FontSize.subheadline))
                    .foregroundStyle(theme.textSecondary)
            }
        case .idle:
            Button(String(localized: "downloads.button.download",
                          defaultValue: "Download",
                          comment: "Primary button that starts downloading the entered repo"),
                   action: onDownload)
                .buttonStyle(.omlx(kind, size: .small))
                .fixedSize()
                .disabled(isStarting || isDiskShort)
                .help(isDiskShort
                    ? String(localized: "downloads.recommendations.disk_short",
                             defaultValue: "Not enough free space in the model folder",
                             comment: "Tooltip on a disabled download button")
                    : "")
        }
    }
}

private struct Badge: View {
    let text: String
    let color: Color

    var body: some View {
        Text(text)
            .font(.omlxText(DesignTokens.FontSize.caption, weight: .medium))
            .foregroundStyle(color)
            .lineLimit(1)
            .fixedSize()
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .background(color.opacity(0.14), in: Capsule())
    }
}

private struct BuildBadges: View {
    let item: HFRecommendedBuild

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        FlowLayout(spacing: 4) {
            Badge(text: item.quantLabel, color: theme.textSecondary)
            if item.vision {
                Badge(text: String(localized: "downloads.recommendations.badge.vision",
                                   defaultValue: "Vision",
                                   comment: "Badge on a model that reads images"),
                      color: theme.blueDot)
            }
            if item.audio {
                Badge(text: String(localized: "downloads.recommendations.badge.audio",
                                   defaultValue: "Audio",
                                   comment: "Badge on a model that hears audio"),
                      color: theme.blueDot)
            }
            if item.mtp {
                Badge(text: "Lightning MTP", color: .purple)
            }
            if item.tableOnSsd {
                Badge(text: String(localized: "downloads.recommendations.badge.table_on_ssd",
                                   defaultValue: "N-gram on SSD",
                                   comment: "Badge on a model that keeps its n-gram table on SSD"),
                      color: theme.amberDot)
            }
        }
    }
}

private struct SmartsMeter: View {
    let item: HFRecommendedBuild

    var body: some View {
        Meter(title: String(localized: "downloads.recommendations.smarts",
                            defaultValue: "Smarts",
                            comment: "Label above the dots that rate a model's capability"),
              level: item.smartsLevel)
    }
}

private struct SpeedMeter: View {
    let item: HFRecommendedBuild

    var body: some View {
        let speed = speedText
        Meter(title: String(localized: "downloads.recommendations.speed",
                            defaultValue: "Speed · \(speed)",
                            comment: "Label above the dots that rate a model's speed. Placeholder: a rating such as Fast"),
              level: Double(item.speedLevel))
    }

    private var speedText: String {
        switch item.speedLevel {
        case 5: String(localized: "downloads.recommendations.speed.very_fast",
                       defaultValue: "Very fast",
                       comment: "Speed rating, 5 of 5")
        case 4: String(localized: "downloads.recommendations.speed.fast",
                       defaultValue: "Fast",
                       comment: "Speed rating, 4 of 5")
        case 3: String(localized: "downloads.recommendations.speed.moderate",
                       defaultValue: "Moderate",
                       comment: "Speed rating, 3 of 5")
        case 2: String(localized: "downloads.recommendations.speed.slow",
                       defaultValue: "Slow",
                       comment: "Speed rating, 2 of 5")
        default: String(localized: "downloads.recommendations.speed.very_slow",
                        defaultValue: "Very slow",
                        comment: "Speed rating, 1 of 5")
        }
    }
}

private struct Meter: View {
    let title: String
    let level: Double

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        VStack(alignment: .leading, spacing: 5) {
            Text(title)
                .font(.omlxText(DesignTokens.FontSize.subheadline))
                .foregroundStyle(theme.textSecondary)
                .lineLimit(1)
                .minimumScaleFactor(0.8)
                .fixedSize(horizontal: false, vertical: true)
            HStack(spacing: 4) {
                ForEach(0..<5, id: \.self) { index in
                    Circle()
                        .fill(theme.textTertiary.opacity(0.3))
                        .overlay {
                            Circle()
                                .fill(theme.textSecondary)
                                .mask(alignment: .leading) {
                                    Rectangle().frame(width: 7 * min(1, max(0, level - Double(index))))
                                }
                        }
                        .frame(width: 7, height: 7)
                }
            }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(title)
        .accessibilityValue(Text(verbatim: "\(level.formatted())/5"))
    }
}

private struct MemoryUseBar: View {
    let item: HFRecommendedBuild
    let usableBytes: Int64

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        let share = usableBytes > 0 ? Double(item.residentBytes) / Double(usableBytes) : 1
        ProgressBar(progress: min(1, share),
                    tint: share >= 0.85 ? theme.redDot : share >= 0.6 ? theme.amberDot : theme.greenDot)
            .accessibilityHidden(true)
    }
}

// MARK: - Display values

extension HFRecommendationsResponse {
    struct MemorySegment: Identifiable, Equatable {
        enum Kind { case usable, headroom, gpuLimit, customLimit, reserve }

        let kind: Kind
        let bytes: Int64

        var id: Kind { kind }
    }
}

extension HFRecommendationsResponse.Memory {
    /// Total RAM split into what models get and what holds them back.
    var segments: [HFRecommendationsResponse.MemorySegment] {
        let now = scenarios.now
        return [
            .init(kind: .usable, bytes: now.usableBytes),
            .init(kind: .headroom, bytes: now.ceilingBytes - now.usableBytes),
            .init(kind: .gpuLimit, bytes: staticCeilingBytes - now.ceilingBytes),
            .init(kind: .customLimit, bytes: totalBytes - reserveBytes - staticCeilingBytes),
            .init(kind: .reserve, bytes: reserveBytes),
        ].filter { $0.bytes > 64 << 20 }
    }
}

extension HFRecommendedBuild {
    var quantLabel: String {
        "oQ\(level.formatted(.number.locale(Locale(identifier: "en_US_POSIX"))))e"
    }

    fileprivate var architectureText: String {
        let total = totalParams.paramsText
        guard moe else {
            return String(localized: "downloads.recommendations.arch.dense",
                          defaultValue: "Dense \(total)",
                          comment: "Dense model. Placeholder: parameter count such as 28B")
        }
        let active = activeParams.paramsText
        return String(localized: "downloads.recommendations.arch.moe",
                      defaultValue: "MoE \(total) · \(active) active",
                      comment: "Mixture-of-experts model. Placeholders: total and active parameter counts")
    }

    fileprivate var downloadsText: String {
        let count = CountFormat.count(downloads)
        return String(localized: "downloads.recommendations.downloads",
                      defaultValue: "\(count) downloads",
                      comment: "How often a model was downloaded. Placeholder: count such as 71.1K")
    }

    fileprivate var speedComparison: String {
        let name = baseName
        if relativeSpeed > 1.1 {
            let ratio = Self.ratioText(relativeSpeed)
            return String(localized: "downloads.recommendations.relative.faster",
                          defaultValue: "\(ratio)x faster than \(name)",
                          comment: "Speed comparison. Placeholders: ratio, model name")
        }
        if relativeSpeed < 0.9 {
            let ratio = Self.ratioText(1 / max(relativeSpeed, 0.01))
            return String(localized: "downloads.recommendations.relative.slower",
                          defaultValue: "\(ratio)x slower than \(name)",
                          comment: "Speed comparison. Placeholders: ratio, model name")
        }
        return String(localized: "downloads.recommendations.relative.similar",
                      defaultValue: "about as fast as \(name)",
                      comment: "Speed comparison. Placeholder: model name")
    }

    private static func ratioText(_ ratio: Double) -> String {
        String(format: ratio >= 10 ? "%.0f" : "%.1f", ratio)
    }
}

private extension Int64 {
    var gbText: String {
        let gb = Double(self) / 1_073_741_824
        return String(format: gb >= 100 ? "%.0f GB" : "%.1f GB", gb)
    }

    var paramsText: String {
        let billions = Double(self) / 1e9
        return String(format: billions >= 10 ? "%.0fB" : "%.1fB", billions)
    }
}

private extension Int {
    var tokensText: String {
        self >= 1 << 20
            ? String(format: "%.0fM", Double(self) / 1_048_576)
            : String(format: "%.0fK", Double(self) / 1024)
    }
}
