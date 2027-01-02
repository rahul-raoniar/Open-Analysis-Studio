import OASModels
import SwiftUI

/// The clearest results of a model in sentences. They say what goes together, never what causes what.
struct PlainSummary: View {
    let fit: FittedModel
    private static let most = 6

    /// For a variable in an interaction the average effect over all rows, because its coefficient holds only where the other variable is 0.
    private var tested: [Estimate] {
        fit.coefficients.filter { !$0.isConstant && $0.isInteraction != true && !fit.isComparisonPart($0) }.compactMap { e in isAverage(e) ? fit.marginalEffects.first { $0.id == e.id } : e }
            .filter(\.pValue.isFinite)
    }
    private func isAverage(_ e: Estimate) -> Bool { fit.design.products.contains { $0.first.name == e.variable || $0.second.name == e.variable } }

    private var interactions: [String] {
        fit.design.products.compactMap { product in
            guard let p = fit.diagnostics.first(where: { $0.id == product.id })?.test.pValue, p.isFinite else { return nil }
            return p < 0.05 ? String(localized: "How \(fit.outcomeName) goes with \(product.first.name) depends on \(product.second.name) (p \(p < 0.001 ? "< 0.001" : "= \(Format.p(p))")).")
                : String(localized: "It is not clear from these data whether the association with \(product.first.name) depends on \(product.second.name) (p \(p < 0.001 ? "< 0.001" : "= \(Format.p(p))")).")
        }
    }
    private var clear: [Estimate] { tested.filter { $0.pValue < 0.05 }.sorted { abs($0.statistic) > abs($1.statistic) } }

    /// What the card says, for a report.
    var lines: [String] {
        guard !tested.isEmpty else { return [] }
        let unclear = tested.filter { $0.pValue >= 0.05 }
        return clear.map(sentence) + interactions + (unclear.isEmpty ? [] : [unclearText(unclear)]) + [note]
    }

    private func unclearText(_ unclear: [Estimate]) -> String {
        clear.isEmpty ? String(localized: "No coefficient is clearly different from 0 (p below 0.05). That does not show that the variables have no effect.")
            : unclear.count == 1 ? String(localized: "Not clear from these data (p of 0.05 or more): \(name(unclear[0])). That does not show that it has no effect.")
            : String(localized: "Not clear from these data (p of 0.05 or more): \(unclear.map(name).formatted(.list(type: .and))). That does not show that they have no effect.")
    }

    var body: some View {
        let tested = tested, clear = clear, unclear = tested.filter { $0.pValue >= 0.05 }
        if !tested.isEmpty {
            Card(title: "In plain words") {
                VStack(alignment: .leading, spacing: 7) {
                    ForEach(clear.prefix(Self.most)) { e in
                        HStack(alignment: .firstTextBaseline, spacing: 8) {
                            Image(systemName: e.value > 0 ? "arrow.up.right" : "arrow.down.right").foregroundStyle(.secondary).accessibilityHidden(true)
                            Text(sentence(e)).fixedSize(horizontal: false, vertical: true)
                        }
                    }
                    if clear.count > Self.most { Text("\(clear.count - Self.most) more are in the table below.").foregroundStyle(.secondary) }
                    ForEach(interactions, id: \.self) { Text($0).fixedSize(horizontal: false, vertical: true) }
                    if !unclear.isEmpty {
                        Text(verbatim: unclearText(unclear))
                            .foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                    }
                }
                .textSelection(.enabled)
                Text(note).font(.note).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    private var note: String {
        var parts = [String(localized: "Each sentence holds with the other variables unchanged. These are associations in the data, not proof that one thing causes another.")]
        if fit.specification.effects == .mixed, fit.family.isBinary || fit.family.isOrdered || fit.family.isMultinomial { parts.append(String(localized: "They compare rows of the same group.")) }
        if !fit.randomSlopes.isEmpty || !fit.zeroRandomSlopes.isEmpty || fit.categoryEffects.contains(where: { $0.variable != nil }) { parts.append(String(localized: "Where the effect differs between groups, they describe the average group.")) }
        if !fit.design.clusterWarnings.isEmpty { parts.append(String(localized: "There are few groups of related rows, so the p-values may be too small.")) }
        // The ids of ordered models start at the first variable, because they have no constant.
        let random = fit.randomCoefficients.filter { c in fit.coefficients.contains { !$0.isConstant && $0.id == (fit.family.isOrdered ? c.id - 1 : c.id) } }
        if !random.isEmpty { parts.append(String(localized: "Where a coefficient is random, they describe its mean.")) }
        if random.contains(where: { $0.sharePositive > 0 && $0.sharePositive < 1 }) { parts.append(String(localized: "For some rows or units the association can be the opposite.")) }
        if fit.family.isZeroInflated { parts.append(String(localized: "They describe rows that are not extra zeros.")) }
        return parts.joined(separator: " ")
    }

    private func name(_ e: Estimate) -> String {
        (e.category.map { "\($0): " } ?? "") + e.variable + (e.level.map { " = \($0)" } ?? "")
    }

    private func sentence(_ e: Estimate) -> String {
        let subject = if let level = e.level, let reference = e.reference {
            String(localized: "\(e.variable) = \(level), compared with \(reference),")
        } else {
            String(localized: "One unit more of \(e.variable)")
        }
        return String(localized: "\(subject) goes with \(change(e)).")
    }

    private func change(_ e: Estimate) -> String {
        let isUp = e.value > 0, outcome = fit.outcomeName, size = size(e.value)
        let event = "\(outcome) = \(fit.specification.event ?? "")"
        if isAverage(e), fit.family != .linear {
            let value = fit.family.isBinary ? Format.number(100 * abs(e.value)) : Format.number(abs(e.value))
            if fit.family.isBinary {
                return isUp ? String(localized: "a probability of \(event) that is \(value) percentage points higher on average")
                    : String(localized: "a probability of \(event) that is \(value) percentage points lower on average")
            }
            return isUp ? String(localized: "an expected value of \(outcome) that is \(value) higher on average") : String(localized: "an expected value of \(outcome) that is \(value) lower on average")
        }
        switch fit.family {
        case .linear, .mixed:
            let value = Format.number(abs(e.value))
            return isUp ? String(localized: "\(outcome) being \(value) higher on average") : String(localized: "\(outcome) being \(value) lower on average")
        case .logit: return String(localized: "odds of \(event) that are \(size)")
        case .probit: return isUp ? String(localized: "a higher probability of \(event)") : String(localized: "a lower probability of \(event)")
        case .orderedLogit: return String(localized: "odds of a higher category of \(outcome) that are \(size)")
        case .orderedProbit: return isUp ? String(localized: "higher categories of \(outcome)") : String(localized: "lower categories of \(outcome)")
        case .multinomial: return String(localized: "odds of \(e.category ?? "") rather than \(fit.design.categories[0]) that are \(size)")
        case .multinomialProbit:
            let category = e.category ?? "", base = fit.design.categories[0]
            return isUp ? String(localized: "\(category) being more likely, compared with \(base)") : String(localized: "\(category) being less likely, compared with \(base)")
        case .cox: return String(localized: "a rate of ending at any moment that is \(size)")
        case _ where fit.family.isAcceleratedTime: return String(localized: "a duration that is \(size)")
        default: return String(localized: "an expected value of \(outcome) that is \(size)")
        }
    }

    /// The ratio exp(coefficient) in words.
    private func size(_ coefficient: Double) -> String {
        let ratio = exp(coefficient), isTime = fit.family.isAcceleratedTime
        if ratio >= 2 {
            let times = ratio.formatted(.number.precision(.significantDigits(1...3)))
            return isTime ? String(localized: "\(times) times as long") : String(localized: "\(times) times as high")
        }
        let share = abs(ratio - 1).formatted(.percent.precision(.significantDigits(1...2)))
        return switch (coefficient > 0, isTime) {
        case (true, false): String(localized: "\(share) higher")
        case (false, false): String(localized: "\(share) lower")
        case (true, true): String(localized: "\(share) longer")
        case (false, true): String(localized: "\(share) shorter")
        }
    }
}
