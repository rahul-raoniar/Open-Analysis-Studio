import SwiftUI
import UniformTypeIdentifiers

enum Step: String, CaseIterable, Identifiable {
    case data, model, results

    var id: Self { self }

    var title: LocalizedStringResource {
        switch self {
        case .data: "Data"
        case .model: "Model"
        case .results: "Results"
        }
    }

    var symbol: String {
        switch self {
        case .data: "tablecells"
        case .model: "function"
        case .results: "chart.bar.xaxis"
        }
    }
}

struct ContentView: View {
    @Bindable var model: AppModel

    var body: some View {
        NavigationSplitView {
            List(Step.allCases, selection: $model.step) { step in
                Label { Text(step.title) } icon: { Image(systemName: step.symbol) }
            }
            .navigationSplitViewColumnWidth(min: 170, ideal: 190, max: 240)
        } detail: {
            switch model.step ?? .data {
            case .data: DataScreen(model: model)
            case .model: ModelScreen(model: model)
            case .results: ResultsScreen(model: model)
            }
        }
        .fileImporter(isPresented: $model.isChoosingFile, allowedContentTypes: [.xlsx]) { result in
            switch result {
            case .success(let url): model.open(url)
            case .failure(let error): model.errorMessage = error.localizedDescription
            }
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
