import OASData
import OASModels
import SwiftUI

/// A time series model on the Results screen.
struct SeriesResultView: View {
    let model: AppModel
    let report: SeriesReport
    @State private var isNear = true

    var body: some View {
        let fit = report.fit, data = fit.data
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                VStack(alignment: .leading, spacing: 5) {
                    Text(verbatim: report.name).font(.title.weight(.semibold))
                    (fit.system.map { Text("Series: \($0.names.formatted(.list(type: .and)))") } ?? Text("Outcome: \(data.name)")).font(.title3).foregroundStyle(.secondary)
                    Label("\(data.count.formatted()) values, from \(data.labels[0]) to \(data.labels[data.count - 1]).", systemImage: "info.circle").foregroundStyle(.secondary)
                }
                .textSelection(.enabled)
                if fit.holdoutAccuracy != nil { ahead }
                if fit.forecasts.isEmpty {
                    PlotCard(title: "Observed and fitted", fileName: "Fitted values of \(data.name)", plot: ForecastPlot(data: data, fit: fit)) {
                        if fit.model.isInterrupted { Text("The vertical line is the first time with the change. Orange: what was expected without it\(data.comparison == nil ? ", with its 95% interval" : "").").font(.note).foregroundStyle(.secondary) }
                    }
                } else {
                    PlotCard(title: "Forecast", fileName: "Forecast of \(data.name)", plot: ForecastPlot(data: data, fit: fit, isNear: isNear)) {
                        Toggle("Show only the last part of the series", isOn: $isNear)
                        Text("The darker band is the 80% interval and the lighter one the 95% interval.").font(.note).foregroundStyle(.secondary)
                    }
                }
                ForEach(report.shownPaths) { path in
                    PlotCard(title: "\(SeriesReport.title(path))", fileName: "\(SeriesReport.title(path)) of \(data.name)", plot: SeriesPathPlot(fit: fit, path: path, isNear: isNear)) {
                        if let note = SeriesPathPlot.note(path) { Text(note).font(.note).foregroundStyle(.secondary) }
                    }
                }
                if let system = fit.system { SystemCards(fit: fit, system: system) }
                Card(title: "In plain words") {
                    ForEach(report.sentences, id: \.self) { Text(verbatim: $0).fixedSize(horizontal: false, vertical: true) }
                    ForEach(report.warnings, id: \.self) { text in
                        Label { Text(verbatim: text).fixedSize(horizontal: false, vertical: true) } icon: { Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.orange) }
                    }
                }
                .textSelection(.enabled)
                if !fit.forecasts.isEmpty { card(report.forecasts) }
                ForEach(report.shownTables, id: \.title) { card($0) }
                PlotCard(title: "Residuals over time", fileName: "Residuals of \(data.name)", plot: SeriesResidualPlot(fit: fit)) {
                    Text("They should vary around zero by about the same amount everywhere, without a pattern.").font(.note).foregroundStyle(.secondary)
                }
                PlotCard(title: "Autocorrelations of the residuals", fileName: "Residual autocorrelations of \(data.name)", plot: CorrelationPlot(values: report.residualCorrelations, count: fit.observations, y: "Autocorrelation")) {
                    Text("About 19 in 20 should stay between the dashed lines.").font(.note).foregroundStyle(.secondary)
                }
            }
            .largeText()
            .frame(maxWidth: 1000)
            .padding(24)
            .frame(maxWidth: .infinity)
        }
    }

    /// A model that was checked on the last values does not use them, and says nothing about the time after them.
    private var ahead: some View {
        HStack(spacing: 12) {
            if model.isFitting {
                ProgressView().controlSize(.small)
                Text("Fitting the model…")
                Button("Stop", action: model.stopFitting)
            } else {
                Button("Forecast Ahead", systemImage: "arrow.forward") { model.forecastAhead(report) }
                if let error = model.fitError { Label(error, systemImage: "exclamationmark.triangle").foregroundStyle(.orange) } else {
                    Text("Fits the same model to all values and forecasts \(report.fit.specification.horizon) steps after the last one.").foregroundStyle(.secondary)
                }
            }
        }
    }

    private func card(_ table: ExportTable) -> some View {
        Card(title: "\(table.title)") {
            ViewThatFits(in: .horizontal) {
                ExportTableView(table: table)
                ScrollView(.horizontal) { ExportTableView(table: table) }
            }
            ForEach(table.notes, id: \.self) { Text(verbatim: $0).font(.note).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true) }
        }
    }
}

/// The automatic models of both families, each fitted without the last values.
struct SeriesComparison: Identifiable, Sendable {
    struct Entry: Identifiable, Sendable {
        let kind: SeriesKind
        let outcome: Result<SeriesReport, ComparisonResult.Problem>
        var id: SeriesKind { kind }
        var report: SeriesReport? { try? outcome.get() }
    }

    let id = UUID()
    let entries: [Entry]
    var reports: [SeriesReport] { entries.compactMap(\.report) }
}

struct SeriesComparisonView: View {
    let comparison: SeriesComparison
    let open: (SeriesReport) -> Void

    var body: some View {
        let reports = comparison.reports
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                VStack(alignment: .leading, spacing: 5) {
                    Text("Model comparison").font(.title.weight(.semibold))
                    if let fit = reports.first?.fit {
                        Text("Outcome: \(fit.data.name)").font(.title3).foregroundStyle(.secondary)
                        Label("The models were fitted to \(fit.data.count) values, without the last \(fit.forecasts.count).", systemImage: "info.circle").foregroundStyle(.secondary)
                    }
                }
                Card(title: "Ranking") {
                    SeriesRanking(items: reports.map { ($0.name, $0) }, open: open)
                    Text("Open a model and click **Forecast Ahead** to fit it to all values and forecast what comes next.").foregroundStyle(.secondary)
                }
                ForEach(comparison.entries) { entry in
                    if case .failure(let problem) = entry.outcome {
                        Card(title: "Not ranked") { Text(entry.kind.title).fontWeight(.medium); Text(verbatim: problem.message).foregroundStyle(.secondary) }
                    }
                }
            }
            .largeText()
            .frame(maxWidth: 1000)
            .padding(24)
            .frame(maxWidth: .infinity)
        }
    }
}

/// How well models forecast the same values that none of them has seen. AICc does not serve here, because it cannot compare models of different kinds.
struct SeriesRanking: View {
    private struct Line: Identifiable {
        let id: Int
        let name: String
        let report: SeriesReport
        let accuracy: SeriesAccuracy
    }

    private let lines: [Line]
    private let steps: Int
    private let open: ((SeriesReport) -> Void)?

    init(items: [(String, SeriesReport)], open: ((SeriesReport) -> Void)? = nil) {
        lines = items.enumerated().compactMap { i, item in item.1.fit.holdoutAccuracy.map { Line(id: i, name: item.0, report: item.1, accuracy: $0) } }
            .sorted { $0.accuracy.meanAbsolute < $1.accuracy.meanAbsolute }
        steps = items.first?.1.fit.forecasts.count ?? 0
        self.open = open
    }

    /// Why the forecasts of these models cannot be compared, if so.
    static func problem(_ reports: [SeriesReport]) -> LocalizedStringKey? {
        guard let first = reports.first?.fit else { return nil }
        if reports.contains(where: { $0.fit.data.name != first.data.name }) { return "The models have different outcomes, so their forecasts cannot be compared." }
        if reports.contains(where: { $0.fit.model.isExplanation }) { return "Interrupted time series and regressions with Newey–West errors forecast nothing, so they cannot be compared with other time series models here." }
        if reports.contains(where: { $0.fit.holdoutAccuracy == nil }) {
            return "Time series models are compared by how well they forecast values they have not seen. Fit each of them with the same number of last values kept aside, in the Forecast card of the Model screen."
        }
        if reports.contains(where: { $0.fit.forecasts.map(\.label) != first.forecasts.map(\.label) || $0.fit.forecasts.map(\.observed) != first.forecasts.map(\.observed) }) {
            return "The models were checked on different values. Keep the same number of last values aside in each of them."
        }
        return nil
    }

    var body: some View {
        let headers = [String(localized: "Rank"), String(localized: "Model"), "MAE", "RMSE", "MAPE", "MASE"]
        Grid(alignment: .trailing, horizontalSpacing: 20, verticalSpacing: 0) {
            GridRow {
                Text(headers[0])
                Text(headers[1]).gridColumnAlignment(.leading)
                ForEach(headers.dropFirst(2), id: \.self) { Text($0) }
                if open != nil { Color.clear.frame(width: 1, height: 1) }
            }
            .font(.note.weight(.semibold)).foregroundStyle(.secondary)
            .padding(.bottom, 8)
            ForEach(Array(lines.enumerated()), id: \.element.id) { place, line in
                Divider().gridCellUnsizedAxes(.horizontal)
                GridRow {
                    Text(place + 1, format: .number)
                    HStack(spacing: 8) {
                        Text(verbatim: line.name)
                        if place == 0, lines.count > 1 {
                            Text("Best").font(.note.weight(.semibold)).foregroundStyle(.green)
                                .padding(.horizontal, 7).padding(.vertical, 2)
                                .background(.green.opacity(0.15), in: .capsule)
                        }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    ForEach(Array(Self.values(line.accuracy).enumerated()), id: \.offset) { Text($0.element).fixedSize() }
                    if let open { Button("Open") { open(line.report) }.controlSize(.small).accessibilityLabel("Open \(line.name)") }
                }
                .monospacedDigit()
                .fontWeight(place == 0 ? .medium : .regular)
                .padding(.vertical, 7)
            }
        }
        .preference(key: CopyableTables.self, value: [TableText(headers: headers, rows: lines.enumerated().map { ["\($0 + 1)", $1.name] + Self.values($1.accuracy) })])
        Text("Lower is better. These are the errors of the forecasts for the last \(steps) values, which the models have not seen. The list is in the order of MAE, the average error. MASE below 1 is better than repeating the last value, or the last season.\(steps < 8 ? " With so few values the order can be chance." : "")")
            .font(.note).foregroundStyle(.secondary)
    }

    private static func values(_ a: SeriesAccuracy) -> [String] {
        [Format.number(a.meanAbsolute), Format.number(a.rootMeanSquare), a.meanAbsolutePercent.map(Format.percent) ?? "–", a.scaled.map(Format.number) ?? "–"]
    }
}
