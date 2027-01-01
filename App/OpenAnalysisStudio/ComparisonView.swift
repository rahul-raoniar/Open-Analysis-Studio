import Foundation
import OASModels
import SwiftUI

/// Every model of a group, fitted to the same rows.
struct ComparisonResult: Identifiable, Sendable {
    struct Problem: Error { let message: String }

    struct Entry: Identifiable, Sendable {
        let family: ModelFamily
        let outcome: Result<ModelResult, Problem>
        var id: ModelFamily { family }
        var result: ModelResult? { try? outcome.get() }
    }

    let id = UUID()
    let outcomeName: String
    let entries: [Entry]

    var fits: [ModelResult] { entries.compactMap(\.result) }

    /// The reason every model failed, if it is the same one.
    var commonProblem: String? {
        let messages = Set(entries.compactMap { if case .failure(let problem) = $0.outcome { problem.message } else { nil } })
        return messages.count == 1 ? messages.first : nil
    }
}

extension ModelComparison.Criterion {
    var title: LocalizedStringResource {
        switch self {
        case .aic: "AIC"
        case .bic: "BIC"
        case .logLikelihood: "Log-likelihood"
        case .areaUnderROC: "ROC area"
        case .shareCorrect: "Correct"
        }
    }

    var note: LocalizedStringKey {
        switch self {
        case .aic: "Lower is better. AIC rewards fit and penalises extra parameters. A difference below about 2 is too small to prefer one model."
        case .bic: "Lower is better. BIC penalises extra parameters more strongly than AIC, so it favours simpler models."
        case .logLikelihood: "Higher is better. There is no penalty for extra parameters, so this favours larger models."
        case .areaUnderROC: "Higher is better. It is the chance that a row with the event gets a higher probability than a row without it."
        case .shareCorrect: "Higher is better. It is the share of rows whose most likely category is the one observed."
        }
    }

    func text(_ value: Double) -> String {
        switch self {
        case .aic, .bic, .logLikelihood: value.formatted(.number.precision(.fractionLength(2)))
        case .areaUnderROC: Format.number(value)
        case .shareCorrect: Format.percent(value)
        }
    }
}

struct ComparisonView: View {
    let comparison: ComparisonResult
    let open: (ModelResult) -> Void
    @Binding var criterion: ModelComparison.Criterion

    var body: some View {
        let results = comparison.fits, fits = results.map(\.fit)
        let criteria = ModelComparison.Criterion.allCases.filter { c in fits.contains { c.value($0) != nil } }
        let ranked = ModelComparison.ranking(fits, by: criterion).map { results[$0] }
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                VStack(alignment: .leading, spacing: 5) {
                    Text("Model comparison").font(.title.weight(.semibold))
                    Text("Outcome: \(comparison.outcomeName)").font(.title3).foregroundStyle(.secondary)
                    if let fit = fits.first {
                        RandomEffectsNote(fit: fit)
                        if fit.specification.effects == .randomParameters {
                            Label("Every model has the same random parameters and the same \(fit.specification.draws.formatted()) draws. Their log-likelihoods are simulated, so a difference of 1 or 2 means little. Open a model to see its warnings.",
                                  systemImage: "shuffle").foregroundStyle(.secondary)
                        }
                        Label("Every model uses the same \(fit.observations.formatted()) rows.", systemImage: "info.circle")
                            .foregroundStyle(.secondary)
                        if fit.design.droppedRows > 0 {
                            Label("\(fit.design.droppedRows.formatted()) rows with missing values were left out.", systemImage: "info.circle")
                                .foregroundStyle(.secondary)
                        }
                    }
                }
                Card(title: "Ranking") {
                    Picker("Sort by", selection: $criterion) {
                        ForEach(criteria, id: \.self) { Text($0.title).tag($0) }
                    }
                    .pickerStyle(.segmented)
                    .fixedSize()
                    RankingTable(ranked: ranked, criteria: criteria, criterion: criterion, open: open)
                    Text(criterion.note).font(.note).foregroundStyle(.secondary)
                }
                NotRanked(entries: comparison.entries.filter { $0.result == nil || !ModelComparison.canRank($0.family) }, open: open)
            }
            .largeText()
            .frame(maxWidth: 1000)
            .padding(24)
            .frame(maxWidth: .infinity)
        }
    }
}

struct RankingTable: View {
    let ranked: [ModelResult]
    let criteria: [ModelComparison.Criterion]
    let criterion: ModelComparison.Criterion
    let open: (ModelResult) -> Void

    var body: some View {
        let best = ranked.first.flatMap { criterion.value($0.fit) }
        Grid(alignment: .trailing, horizontalSpacing: 20, verticalSpacing: 0) {
            GridRow {
                Text("Rank")
                Text("Model").gridColumnAlignment(.leading)
                Text("Parameters")
                ForEach(criteria, id: \.self) { c in
                    Text(c.title).foregroundStyle(c == criterion ? .primary : .secondary)
                }
                Text("From best")
                Color.clear.frame(width: 1, height: 1)
            }
            .font(.note.weight(.semibold)).foregroundStyle(.secondary)
            .padding(.bottom, 8)
            ForEach(Array(ranked.enumerated()), id: \.element.id) { place, result in
                let fit = result.fit
                Divider().gridCellUnsizedAxes(.horizontal)
                GridRow {
                    Text(place + 1, format: .number)
                    HStack(spacing: 8) {
                        Text(fit.family.title)
                        if place == 0 {
                            Text("Best").font(.note.weight(.semibold)).foregroundStyle(.green)
                                .padding(.horizontal, 7).padding(.vertical, 2)
                                .background(.green.opacity(0.15), in: .capsule)
                        }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    Text(fit.parameterCount, format: .number)
                    ForEach(criteria, id: \.self) { c in
                        Text(c.value(fit).map(c.text) ?? "–").fixedSize()
                            .foregroundStyle(c == criterion ? .primary : .secondary)
                    }
                    Text(best.flatMap { b in criterion.value(fit).map { criterion.text(abs($0 - b)) } } ?? "–").fixedSize()
                    Button("Open") { open(result) }.controlSize(.small)
                        .accessibilityLabel("Open \(Text(fit.family.title))")
                }
                .monospacedDigit()
                .fontWeight(place == 0 ? .medium : .regular)
                .padding(.vertical, 7)
            }
        }
        .animation(.snappy, value: criterion)
        .preference(key: CopyableTables.self, value: [TableText(
            headers: [String(localized: "Rank"), String(localized: "Model"), String(localized: "Parameters")] + criteria.map { String(localized: $0.title) } + [String(localized: "From best")],
            rows: ranked.enumerated().map { place, result in
                ["\(place + 1)", String(localized: result.fit.family.title), result.fit.parameterCount.formatted()]
                    + criteria.map { c in c.value(result.fit).map(c.text) ?? "–" }
                    + [best.flatMap { b in criterion.value(result.fit).map { criterion.text(abs($0 - b)) } } ?? "–"]
            })])
    }
}

/// Models that failed, with the reason, and models on another scale.
struct NotRanked: View {
    let entries: [ComparisonResult.Entry]
    let open: (ModelResult) -> Void

    var body: some View {
        if !entries.isEmpty {
            Card(title: "Not ranked") {
                ForEach(entries) { entry in
                    HStack(alignment: .firstTextBaseline, spacing: 12) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(entry.family.title).fontWeight(.medium)
                            switch entry.outcome {
                            case .success:
                                Text("Its likelihood leaves the shape over time open, so it is on a different scale and cannot be ranked with the others.")
                                    .foregroundStyle(.secondary)
                            case .failure(let problem):
                                Text(problem.message).foregroundStyle(.secondary)
                            }
                        }
                        .fixedSize(horizontal: false, vertical: true)
                        Spacer()
                        if let result = entry.result { Button("Open") { open(result) }.controlSize(.small) }
                    }
                    if entry.id != entries.last?.id { Divider() }
                }
            }
        }
    }
}
