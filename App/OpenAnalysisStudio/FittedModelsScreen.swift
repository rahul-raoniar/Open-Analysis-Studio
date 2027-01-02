import OASData
import OASModels
import SwiftUI

/// A result of either kind of model.
enum KeptResult: Identifiable, Sendable {
    case model(ModelResult), series(SeriesReport)

    var id: UUID { switch self { case .model(let r): r.id; case .series(let r): r.id } }
    var title: String { switch self { case .model(let r): String(localized: r.fit.family.title); case .series(let r): r.name } }
    var columns: [DataColumn] { switch self { case .model(let r): r.columns; case .series(let r): r.columns } }
    var saved: SavedModels.Model.Result { switch self { case .model(let r): .model(r.fit); case .series(let r): .series(r.fit) } }
    var fit: FittedModel? { if case .model(let r) = self { r.fit } else { nil } }
    var report: SeriesReport? { if case .series(let r) = self { r } else { nil } }
}

/// A model that was fitted since the data were opened.
struct FittedEntry: Identifiable {
    let id: Int
    var name: String
    let result: KeptResult
}

/// Every model fitted to the open data, to look at again, rename or put side by side.
struct FittedModelsScreen: View {
    @Bindable var model: AppModel
    @State private var chosen: Set<FittedEntry.ID> = []
    static let mostSideBySide = 5

    var body: some View {
        if model.fitted.isEmpty {
            ContentUnavailableView {
                Label("No fitted models yet", systemImage: "square.stack")
            } description: {
                Text("Every model you fit is kept here until you open other data or quit. You can save them to open again later.")
            } actions: {
                Button("Go to Model") { model.step = .model }
            }
            .navigationTitle("Fitted Models")
        } else {
            let selected = model.fitted.filter { chosen.contains($0.id) }
            ScrollView {
                VStack(alignment: .leading, spacing: 18) {
                    Card(title: "Fitted models") {
                        Text("Tick two to \(Self.mostSideBySide) models to see them side by side. The list is kept until you open other data or quit. Save the models to open them again later without fitting them.").foregroundStyle(.secondary)
                        VStack(spacing: 0) {
                            ForEach($model.fitted) { $entry in
                                if entry.id != model.fitted.first?.id { Divider() }
                                FittedRow(entry: $entry, isChosen: chosen.contains(entry.id), canChoose: selected.count < Self.mostSideBySide,
                                          toggle: { chosen.formSymmetricDifference([entry.id]) },
                                          open: { model.show(entry.result) }, remove: { model.removeFitted(entry.id) })
                            }
                        }
                    }
                    Button(selected.isEmpty || selected.count == model.fitted.count ? "Save All Models…" : "Save \(selected.count) Ticked Models…", systemImage: "square.and.arrow.down") {
                        model.save(selected.isEmpty ? model.fitted : selected)
                    }
                    if selected.count > 1 {
                        let fits = selected.compactMap(\.result.fit), reports = selected.compactMap(\.result.report)
                        if fits.count == selected.count { SideBySide(entries: selected, fits: fits) } else {
                            Card(title: "Side by side") {
                                if !fits.isEmpty {
                                    problem("Time series models can be compared only with each other. Tick only models of one kind.")
                                } else if let text = SeriesRanking.problem(reports) { problem(text) } else {
                                    SeriesRanking(items: zip(selected.map(\.name), reports).map { ($0, $1) })
                                }
                            }
                        }
                    }
                }
                .largeText()
                .frame(maxWidth: 1000)
                .padding(24)
                .frame(maxWidth: .infinity)
            }
            .navigationTitle("Fitted Models")
        }
    }

    private func problem(_ text: LocalizedStringKey) -> some View {
        Label { Text(text).fixedSize(horizontal: false, vertical: true) } icon: { Image(systemName: "exclamationmark.triangle").foregroundStyle(.orange) }
    }
}

private struct FittedRow: View {
    @Binding var entry: FittedEntry
    let isChosen: Bool
    let canChoose: Bool
    let toggle: () -> Void
    let open: () -> Void
    let remove: () -> Void

    var body: some View {
        HStack(spacing: 12) {
            Toggle("Show \(entry.name) side by side", isOn: Binding(get: { isChosen }, set: { _ in toggle() }))
                .toggleStyle(.checkbox).labelsHidden()
                .disabled(!isChosen && !canChoose)
            VStack(alignment: .leading, spacing: 2) {
                TextField("Name", text: $entry.name).textFieldStyle(.plain).fontWeight(.medium)
                    .help("Click to rename")
                Text(description).font(.note).foregroundStyle(.secondary).lineLimit(2)
            }
            Spacer(minLength: 12)
            if let measure { Text(measure).monospacedDigit().foregroundStyle(.secondary).fixedSize() }
            Button("Open", action: open).controlSize(.small)
                .accessibilityLabel("Open \(entry.name)")
            Button("Remove from the list", systemImage: "xmark", action: remove)
                .labelStyle(.iconOnly).buttonStyle(.borderless)
                .help("Remove from the list")
        }
        .padding(.vertical, 8)
    }

    /// Time series models of different kinds cannot be compared by AIC, so their forecasts are judged, if they were checked.
    private var measure: String? {
        switch entry.result {
        case .model(let result): "AIC \(Format.number(result.fit.aic))"
        case .series(let report): report.fit.holdoutAccuracy.map { String(localized: "Average error \(Format.number($0.meanAbsolute))") }
        }
    }

    private var description: String {
        switch entry.result {
        case .model(let result): description(result.fit)
        case .series(let report): description(report.fit)
        }
    }

    private func description(_ fit: SeriesFit) -> String {
        let data = fit.data, predictors = data.predictorNames.isEmpty ? "" : String(localized: " on \(data.predictorNames.formatted(.list(type: .and)))")
        let ahead = fit.forecasts.isEmpty ? "" : fit.holdoutAccuracy == nil ? String(localized: ", \(fit.forecasts.count) forecasts") : String(localized: ", checked on the last \(fit.forecasts.count)")
        return String(localized: "\(data.name)\(predictors). \(data.count.formatted()) values\(ahead)")
    }

    private func description(_ fit: FittedModel) -> String {
        let variables = (fit.design.terms.map(\.name) + fit.design.products.map(\.name)).formatted(.list(type: .and))
        let effects = switch fit.specification.effects {
        case .none where fit.family != .mixed: ""
        case .none, .mixed: String(localized: ", random effects by \(fit.design.groupVariable ?? "")")
        case .randomParameters: String(localized: ", random parameters, \(fit.specification.draws) draws")
        }
        return String(localized: "\(fit.outcomeName) on \(variables)\(effects). \(fit.observations.formatted()) rows")
    }
}

/// The coefficients and fit of several models in one table, as in a paper.
private struct SideBySide: View {
    let entries: [FittedEntry]
    /// Of the same entries.
    let fits: [FittedModel]

    private struct Line: Identifiable {
        let id: String
        let name: String
        var values: [String]
    }

    var body: some View {
        let problem = Self.problem(fits), measures = measures(fits)
        let lines = coefficients(fits) + measures
        let best = problem == nil ? fits.map(\.aic).min() : nil
        Card(title: "Side by side") {
            ScrollView(.horizontal) {
                Grid(alignment: .trailing, horizontalSpacing: 26, verticalSpacing: 0) {
                    GridRow {
                        Text("Coefficient (std. error)").gridColumnAlignment(.leading)
                        ForEach(entries) { Text($0.name).lineLimit(2).frame(maxWidth: 170, alignment: .trailing) }
                    }
                    .font(.note.weight(.semibold)).foregroundStyle(.secondary)
                    .padding(.bottom, 8)
                    ForEach(lines) { line in
                        // A stronger line above the measures of the whole model.
                        if line.id == measures.first?.id { Rectangle().fill(.secondary).frame(height: 1).gridCellUnsizedAxes(.horizontal) } else { Divider().gridCellUnsizedAxes(.horizontal) }
                        GridRow {
                            Text(line.name).frame(maxWidth: 420, alignment: .leading)
                            ForEach(line.values.indices, id: \.self) { i in
                                Text(line.values[i]).monospacedDigit().fixedSize()
                                    .fontWeight(line.id == "AIC" && fits[i].aic == best ? .semibold : .regular)
                            }
                        }
                        .padding(.vertical, 6)
                    }
                }
                .textSelection(.enabled)
                .preference(key: CopyableTables.self, value: [TableText(headers: [String(localized: "Coefficient (std. error)")] + entries.map(\.name),
                                                                       rows: lines.map { [$0.name] + $0.values })])
            }
            .scrollBounceBehavior(.basedOnSize, axes: .horizontal)
            if let problem {
                Label(problem, systemImage: "exclamationmark.triangle").foregroundStyle(.orange)
            } else {
                Text("The models use the same outcome and the same rows, so their AIC and BIC can be compared. The lowest AIC is in heavier type; a difference below about 2 is too small to prefer one model.")
                    .font(.note).foregroundStyle(.secondary)
                if fits.contains(where: { $0.specification.effects == .randomParameters }) {
                    Text("Log-likelihoods with random parameters are simulated, so a difference of 1 or 2 means little.").font(.note).foregroundStyle(.secondary)
                }
            }
            if Set(fits.map(\.family)).count > 1 {
                Text("Coefficients of different kinds of models can be on different scales. Compare their signs and significance rather than their size.")
                    .font(.note).foregroundStyle(.secondary)
            }
        }
    }

    /// Why the likelihoods of these models cannot be compared, if so.
    private static func problem(_ fits: [FittedModel]) -> LocalizedStringKey? {
        let first = fits[0]
        func type(_ fit: FittedModel) -> OutcomeType? { OutcomeType(fit.family) }
        if fits.contains(where: { $0.specification.outcome != first.specification.outcome || type($0) != type(first) }) {
            return "The models have different outcomes or treat the outcome differently, so do not compare their AIC, BIC or log-likelihood."
        }
        if fits.contains(where: { $0.design.rows != first.design.rows }) {
            return "The models use different rows, because of missing values. Do not compare their AIC, BIC or log-likelihood. To compare models on the same rows, select several on the Model screen."
        }
        if fits.contains(where: { $0.specification.status != first.specification.status || $0.family.isSurvival && $0.specification.event != first.specification.event }) {
            return "The models count different durations as ended, so do not compare their AIC, BIC or log-likelihood."
        }
        if fits.contains(where: { !ModelComparison.canRank($0.family) }), Set(fits.map(\.family)).count > 1 {
            return "The likelihood of Cox is on a different scale, so do not compare its AIC, BIC or log-likelihood with the others."
        }
        return nil
    }

    private func coefficients(_ fits: [FittedModel]) -> [Line] {
        var lines: [Line] = [], places: [String: Int] = [:]
        func set(_ name: String, _ model: Int, _ value: Double, _ error: Double) {
            let place = places[name] ?? {
                lines.append(Line(id: "c:" + name, name: name, values: Array(repeating: "", count: fits.count)))
                places[name] = lines.count - 1
                return lines.count - 1
            }()
            lines[place].values[model] = error.isFinite ? "\(Format.number(value)) (\(Format.number(error)))" : Format.number(value)
        }
        func name(_ e: Estimate) -> String {
            (e.category.map { "\($0): " } ?? "") + e.variable + (e.level.map { " = \($0)" } ?? "") + (e.reference.map { String(localized: " (compared with \($0))") } ?? "")
        }
        for (i, fit) in fits.enumerated() { for e in fit.shownCoefficients { set(name(e), i, e.value, e.standardError) } }
        for (i, fit) in fits.enumerated() {
            let part = fit.family.isZeroInflated ? String(localized: "Extra zeros") : String(localized: "Dispersion")
            for e in fit.secondCoefficients { set("\(part): \(name(e))", i, e.value, e.standardError) }
        }
        for (i, fit) in fits.enumerated() { for e in fit.extraParameters { set(fit.title(e), i, e.value, e.standardError) } }
        return lines
    }

    private func measures(_ fits: [FittedModel]) -> [Line] {
        func text(_ value: Double) -> String { value.formatted(.number.precision(.fractionLength(2))) }
        return [
            Line(id: "rows", name: String(localized: "Rows used"), values: fits.map { $0.observations.formatted() }),
            Line(id: "parameters", name: String(localized: "Parameters"), values: fits.map { $0.parameterCount.formatted() }),
            Line(id: "loglik", name: String(localized: "Log-likelihood"), values: fits.map { text($0.logLikelihood) }),
            Line(id: "AIC", name: "AIC", values: fits.map { text($0.aic) }),
            Line(id: "BIC", name: "BIC", values: fits.map { text($0.bic) }),
        ]
    }
}

/// Offers to fit a model with random parameters again when its draws are too few.
struct MoreDrawsRow: View {
    let model: AppModel
    let result: ModelResult

    static func isNeeded(_ fit: FittedModel) -> Bool {
        fit.warnings.contains {
            switch $0 {
            case .fewDraws, .severalPeaks, .severalCorrelations, .uncertainErrors: true
            default: false
            }
        }
    }

    /// Halton draws: at least 2,000, or twice as many, within the limit. Placed draws: the next larger number.
    static func next(after draws: Int, _ kind: DrawKind) -> Int? {
        if kind == .placed { return ModelSpecification.placedDraws.first { $0 > draws } }
        let most = ModelSpecification.drawRange.upperBound
        return draws >= most ? nil : min(most, max(2000, 2 * draws))
    }

    var body: some View {
        let old = result.fit.specification, draws = Self.next(after: old.draws, old.drawKind)
        if model.isFitting { FittingView(model: model) }
        if draws != nil || old.drawKind == .halton {
            HStack(spacing: 10) {
                if model.isFitting {
                    Button("Stop", action: model.stopFitting)
                } else {
                    if old.drawKind == .halton {
                        Button("Fit with 1,024 Placed Draws") { model.refit(result, draws: 1024, .placed) }
                            .help("Places most of the draws where they fit the data of each \(old.panel == nil ? "row" : "unit"), so far fewer are needed.")
                    }
                    if let draws {
                        Button(old.drawKind == .halton ? "Fit with \(draws) Halton Draws" : "Fit with \(draws) Draws") { model.refit(result, draws: draws, old.drawKind) }
                    }
                    if let error = model.fitError { Label(error, systemImage: "exclamationmark.triangle").foregroundStyle(.orange) }
                }
            }
        }
    }
}
