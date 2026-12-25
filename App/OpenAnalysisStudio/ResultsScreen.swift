import OASModels
import SwiftUI

struct ResultsScreen: View {
    let model: AppModel

    var body: some View {
        if let result = model.result {
            ResultView(result: result).id(result.id).navigationTitle("Results")
        } else {
            ContentUnavailableView {
                Label("No results yet", systemImage: "chart.bar.xaxis")
            } description: {
                Text("Fit a model and its results appear here.")
            } actions: {
                Button("Go to Model") { model.step = .model }
            }
            .navigationTitle("Results")
        }
    }
}

enum ResultSection: CaseIterable {
    case coefficients, tests, effects, plots, prediction

    var title: LocalizedStringKey {
        switch self {
        case .coefficients: "Coefficients"
        case .tests: "Tests and VIF"
        case .effects: "Marginal effects"
        case .plots: "Plots"
        case .prediction: "Predict"
        }
    }
}

struct ResultView: View {
    let result: ModelResult
    @State private var section = ResultSection.coefficients

    var body: some View {
        let fit = result.fit
        let sections = ResultSection.allCases.filter { $0 != .effects || fit.family.isBinary }
        let shown = sections.contains(section) ? section : .coefficients
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                ResultHeader(fit: fit)
                FitStatistics(fit: fit)
                Picker("Section", selection: $section) {
                    ForEach(sections, id: \.self) { Text($0.title).tag($0) }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                switch shown {
                case .coefficients: CoefficientTable(fit: fit)
                case .tests: TestTable(fit: fit)
                case .effects: MarginalEffectTable(fit: fit)
                case .plots: PlotGrid(result: result)
                case .prediction: PredictionForm(fit: fit)
                }
            }
            .frame(maxWidth: 940)
            .padding(24)
            .frame(maxWidth: .infinity)
        }
    }
}

struct ResultHeader: View {
    let fit: FittedModel

    var body: some View {
        VStack(alignment: .leading, spacing: 5) {
            Text(fit.family.title).font(.title.weight(.semibold))
            Group {
                if let event = fit.specification.event {
                    Text("Probability that \(fit.outcomeName) = \(event)")
                } else {
                    Text("Outcome: \(fit.outcomeName)")
                }
            }
            .font(.title3).foregroundStyle(.secondary)
            if fit.design.droppedRows > 0 {
                Label("\(fit.design.droppedRows) rows with missing values were left out.", systemImage: "info.circle")
                    .foregroundStyle(.secondary)
            }
            ForEach(fit.design.notes, id: \.self) {
                Label($0, systemImage: "info.circle").foregroundStyle(.secondary)
            }
        }
        .textSelection(.enabled)
    }
}

struct FitStatistics: View {
    let fit: FittedModel

    private struct Item: Identifiable {
        let id: String
        let value: String
        var help = ""
    }

    private var items: [Item] {
        var items = [Item(id: "Rows used", value: fit.observations.formatted())]
        if let r = fit.rSquared, let adjusted = fit.adjustedRSquared, let sigma = fit.residualStandardError {
            items += [Item(id: "R²", value: Format.number(r)), Item(id: "Adjusted R²", value: Format.number(adjusted)),
                      Item(id: "Residual SE", value: Format.number(sigma))]
        }
        if let r = fit.pseudoRSquared, let area = fit.areaUnderROC {
            items += [Item(id: "McFadden R²", value: Format.number(r)),
                      Item(id: "ROC area", value: Format.number(area))]
        }
        let note = fit.family.isBinary ? "" : String(localized: "Counts the error variance as a parameter, as R does. Stata and statsmodels do not, so their AIC is 2 lower.")
        items += [Item(id: "Log-likelihood", value: Format.number(fit.logLikelihood)),
                  Item(id: "AIC", value: Format.number(fit.aic), help: note),
                  Item(id: "BIC", value: Format.number(fit.bic), help: note)]
        return items
    }

    var body: some View {
        LazyVGrid(columns: [GridItem(.adaptive(minimum: 116), spacing: 10)], spacing: 10) {
            ForEach(items) { item in
                VStack(alignment: .leading, spacing: 3) {
                    Text(item.value).font(.title3.weight(.semibold)).monospacedDigit()
                    Text(LocalizedStringKey(item.id)).font(.caption).foregroundStyle(.secondary)
                }
                .padding(12)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(.background.secondary, in: .rect(cornerRadius: 12))
                .help(item.help)
                .accessibilityElement(children: .combine)
            }
        }
        .textSelection(.enabled)
    }
}

/// A plain results table: names on the left, numbers right-aligned.
struct NumberTable: View {
    struct Row: Identifiable {
        let id: Int
        let name: String
        var detail: String?
        let values: [String]
        var isSignificant = false
    }

    let headers: [LocalizedStringKey]
    let rows: [Row]

    var body: some View {
        Grid(alignment: .trailing, horizontalSpacing: 22, verticalSpacing: 0) {
            GridRow {
                Text("Variable").gridColumnAlignment(.leading)
                ForEach(headers.indices, id: \.self) { Text(headers[$0]) }
            }
            .font(.caption.weight(.semibold)).foregroundStyle(.secondary)
            .padding(.bottom, 8)
            ForEach(rows) { row in
                Divider().gridCellUnsizedAxes(.horizontal)
                GridRow {
                    VStack(alignment: .leading, spacing: 1) {
                        Text(row.name)
                        if let detail = row.detail {
                            Text(detail).font(.caption).foregroundStyle(.secondary)
                        }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    ForEach(row.values.indices, id: \.self) { Text(row.values[$0]).monospacedDigit().fixedSize() }
                }
                .fontWeight(row.isSignificant ? .medium : .regular)
                .padding(.vertical, 7)
            }
        }
        .textSelection(.enabled)
    }
}

extension NumberTable.Row {
    init(_ e: Estimate, values: [String]) {
        self.init(id: e.id, name: e.level.map { "\(e.variable): \($0)" } ?? e.variable,
                  detail: e.reference.map { String(localized: "compared with \($0)") },
                  values: values, isSignificant: e.pValue < 0.05)
    }
}

struct CoefficientTable: View {
    let fit: FittedModel

    var body: some View {
        let hasOdds = fit.family == .logit
        Card(title: "Coefficients") {
            NumberTable(
                headers: ["Coefficient", "Std. error", fit.family.isBinary ? "z" : "t", "p-value", "95% low", "95% high"]
                    + (hasOdds ? ["Odds ratio"] : []),
                rows: fit.coefficients.map { e in
                    .init(e, values: [Format.number(e.value), Format.number(e.standardError),
                                      Format.statistic(e.statistic), Format.p(e.pValue),
                                      Format.number(e.lower), Format.number(e.upper)]
                          + (hasOdds ? [e.id == 0 ? "" : Format.ratio(exp(e.value))] : []))
                })
            Text("Rows with p below 0.05 are in heavier type.").font(.caption).foregroundStyle(.secondary)
        }
    }
}

struct TestTable: View {
    let fit: FittedModel

    var body: some View {
        let isF = !fit.family.isBinary
        if let test = fit.overallTest {
            Card(title: "Whole model") {
                Text(isF
                     ? "F(\(test.df), \(test.residualDF ?? 0)) = \(Format.statistic(test.statistic)), p \(pText(test.pValue))"
                     : "Likelihood ratio χ²(\(test.df)) = \(Format.statistic(test.statistic)), p \(pText(test.pValue))")
                    .monospacedDigit().textSelection(.enabled)
                Text("Compared with a model that has only a constant.").font(.caption).foregroundStyle(.secondary)
            }
        }
        Card(title: "Each variable") {
            NumberTable(
                headers: [isF ? "F" : "LR χ²", "df", "p-value", "VIF"],
                rows: fit.diagnostics.map { d in
                    .init(id: d.id, name: d.name, values: [
                        Format.statistic(d.test.statistic), "\(d.test.df)", Format.p(d.test.pValue),
                        d.vif.map(Format.number) ?? "–",
                    ], isSignificant: d.test.pValue < 0.05)
                })
            Text("Each test compares the model with and without that variable, all its categories together. VIF shows overlap with the other variables: 1 means none, and above 5 to 10 is usually a concern. For variables with several categories it is GVIF^(1/df).")
                .font(.caption).foregroundStyle(.secondary)
        }
    }

    private func pText(_ p: Double) -> String { p < 0.001 ? Format.p(p) : "= " + Format.p(p) }
}

struct MarginalEffectTable: View {
    let fit: FittedModel

    var body: some View {
        Card(title: "Average marginal effects") {
            NumberTable(
                headers: ["Effect", "Std. error", "z", "p-value", "95% low", "95% high"],
                rows: fit.marginalEffects.map { e in
                    .init(e, values: [Format.number(e.value), Format.number(e.standardError),
                                      Format.statistic(e.statistic), Format.p(e.pValue),
                                      Format.number(e.lower), Format.number(e.upper)])
                })
            Text("The average change in probability: per one-unit increase for a numeric variable, or from the reference category to the one shown. 0.05 means 5 percentage points.")
                .font(.caption).foregroundStyle(.secondary)
        }
    }
}
