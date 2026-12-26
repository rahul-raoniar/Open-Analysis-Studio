import SwiftUI
import UniformTypeIdentifiers

enum Step: String, CaseIterable, Identifiable {
    case data, types, statistics, model, results

    var id: Self { self }

    var title: LocalizedStringResource {
        switch self {
        case .data: "Data"
        case .types: "Data Types"
        case .statistics: "Descriptive Statistics"
        case .model: "Model"
        case .results: "Results"
        }
    }

    var symbol: String {
        switch self {
        case .data: "tablecells"
        case .types: "slider.horizontal.3"
        case .statistics: "sum"
        case .model: "function"
        case .results: "chart.bar.xaxis"
        }
    }

    /// The Help page that fits this screen.
    var helpTopic: HelpTopic {
        switch self {
        case .data: .start
        case .types, .statistics: .data
        case .model: .models
        case .results: .results
        }
    }
}

/// The app's icon and name, at the top of the sidebar.
struct AppHeader: View {
    var body: some View {
        HStack(spacing: 10) {
            Image(nsImage: NSApplication.shared.applicationIconImage)
                .resizable().scaledToFit().frame(width: 38, height: 38)
                .accessibilityHidden(true)
            Text("Open Analysis Studio").font(.headline).lineLimit(2)
            Spacer(minLength: 0)
        }
        .padding(.horizontal, 14)
        .padding(.bottom, 10)
    }
}

/// Opens the About window from the bottom of the sidebar.
struct AboutButton: View {
    @Environment(\.openWindow) private var openWindow

    var body: some View {
        Button { openWindow(id: AboutWindow.id) } label: {
            Label("About", systemImage: "info.circle").contentShape(.rect)
        }
        .buttonStyle(.plain)
        .foregroundStyle(.secondary)
        .help("Version, developer, license and citation")
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.horizontal, 18)
        .padding(.vertical, 12)
    }
}

struct ContentView: View {
    @Bindable var model: AppModel
    @Binding var help: HelpState
    @Environment(\.openWindow) private var openWindow

    var body: some View {
        NavigationSplitView {
            List(Step.allCases, selection: $model.step) { step in
                Label { Text(step.title) } icon: { Image(systemName: step.symbol) }
            }
            .safeAreaInset(edge: .top, spacing: 0) { AppHeader() }
            .safeAreaInset(edge: .bottom, spacing: 0) { AboutButton() }
            .navigationSplitViewColumnWidth(min: 200, ideal: 210, max: 260)
        } detail: {
            switch model.step ?? .data {
            case .data: DataScreen(model: model)
            case .types: DataTypesScreen(model: model)
            case .statistics: StatisticsScreen(model: model)
            case .model: ModelScreen(model: model)
            case .results: ResultsScreen(model: model)
            }
        }
        .toolbar {
            ToolbarItem(placement: .primaryAction) {
                Button("Help", systemImage: "questionmark.circle") {
                    help.show((model.step ?? .data).helpTopic)
                    openWindow(id: HelpWindow.id)
                }
                .help("Open Help for this screen")
            }
        }
        .fileImporter(isPresented: $model.isChoosingFile, allowedContentTypes: [.xlsx, .commaSeparatedText, .tabSeparatedText, .plainText]) { result in
            switch result {
            case .success(let url): model.open(url)
            case .failure(let error): model.errorMessage = error.localizedDescription
            }
        }
        .confirmationDialog("Remove the data?", isPresented: $model.isConfirmingRemoval) {
            Button("Remove Data", role: .destructive, action: model.removeData)
        } message: {
            Text("The model and its results are cleared too. The file on your Mac is not changed.")
        }
        .alert("The file could not be opened", isPresented: Binding($model.errorMessage)) {
        } message: {
            Text(model.errorMessage ?? "")
        }
    }
}

extension UTType {
    static let xlsx = UTType("org.openxmlformats.spreadsheetml.sheet") ?? .spreadsheet
}

extension Binding where Value == Bool {
    /// True while the optional has a value; setting false clears it.
    init<Wrapped: Sendable>(_ optional: Binding<Wrapped?>) {
        self.init(get: { optional.wrappedValue != nil },
                  set: { if !$0 { optional.wrappedValue = nil } })
    }
}
