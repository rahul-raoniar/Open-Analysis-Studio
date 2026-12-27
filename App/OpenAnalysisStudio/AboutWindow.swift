import SwiftUI

/// What the app is for, who made it and under which license.
struct AboutWindow: View {
    static let id = "about"

    var body: some View {
        VStack(spacing: 16) {
            VStack(spacing: 6) {
                Image(nsImage: NSApp.applicationIconImage).resizable().frame(width: 96, height: 96)
                    .accessibilityHidden(true)
                Text("Open Analysis Studio").font(.title.weight(.semibold))
                Text("Version \(Self.version) (build \(Self.info("CFBundleVersion")))")
                    .foregroundStyle(.secondary)
            }
            VStack(alignment: .leading, spacing: 10) {
                Text("A free, open-source app that brings statistical models together in one place, for any field of research.")
                Text("I am a transportation researcher. The models used in transportation engineering are spread over many packages, and each wants the data in its own format. The app started from curiosity about whether they could all work in one place, and the fast development of AI tools made it possible. Here you open one Excel or CSV file and fit any of them, with results checked against independent calculations.")
            }
            .lineSpacing(2)
            .fixedSize(horizontal: false, vertical: true)
            Grid(alignment: .leadingFirstTextBaseline, horizontalSpacing: 14, verticalSpacing: 8) {
                AboutRow(title: "Developer") { Text("Rahul Raoniar") }
                AboutRow(title: "License") {
                    Text("MIT License. Free to use, change and share, as long as the copyright notice is kept.")
                }
                AboutRow(title: "Citation") {
                    Text("Raoniar, R. (2026). *Open Analysis Studio* (version \(Self.version)) [Computer software]. \(Self.sourceCode.absoluteString)")
                }
                AboutRow(title: "Links") {
                    HStack(spacing: 14) {
                        Link("Website", destination: URL(string: "https://www.rahulraoniar.com/software/open-analysis-studio/")!)
                        Link("Source code", destination: Self.sourceCode)
                    }
                }
            }
            .fixedSize(horizontal: false, vertical: true)
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(16)
            .background(.background.secondary, in: .rect(cornerRadius: 12))
            Text("© 2026 Rahul Raoniar. Provided without warranty of any kind.").font(.subheadline).foregroundStyle(.secondary)
        }
        .textSelection(.enabled)
        .padding(28)
        .frame(width: 480)
    }

    private static let sourceCode = URL(string: "https://github.com/rahul-raoniar/Open-Analysis-Studio")!
    private static var version: String { info("CFBundleShortVersionString") }
    private static func info(_ key: String) -> String { Bundle.main.object(forInfoDictionaryKey: key) as? String ?? "–" }
}

private struct AboutRow<Content: View>: View {
    let title: LocalizedStringKey
    @ViewBuilder let content: Content

    var body: some View {
        GridRow {
            Text(title).foregroundStyle(.secondary)
            content.frame(maxWidth: .infinity, alignment: .leading)
        }
    }
}

/// Takes the place of the standard item in the app menu.
struct AboutCommand: View {
    @Environment(\.openWindow) private var openWindow

    var body: some View {
        Button("About Open Analysis Studio") { openWindow(id: AboutWindow.id) }
    }
}
