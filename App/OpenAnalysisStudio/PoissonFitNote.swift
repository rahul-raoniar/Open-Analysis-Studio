import OASModels
import SwiftUI

/// An ordinary Poisson model whose counts vary clearly more, or less, than Poisson allows.
struct PoissonFit {
    let ratio: Double
    let alternative: ModelFamily
    /// Clustered standard errors do not rely on the variance of the Poisson distribution.
    let hasClusters: Bool

    /// Nil when the variation is close to Poisson, or when so few rows could show the difference by chance.
    init?(_ fit: FittedModel) {
        guard let ratio = fit.pearsonDispersion, ratio.isFinite else { return nil }
        let freedom = Double(max(1, fit.observations - fit.coefficients.count))
        guard abs(ratio - 1) * (freedom / 2).squareRoot() > 3, ratio > 1.5 || ratio < 0.67 else { return nil }
        self.ratio = ratio
        alternative = ratio > 1 ? .negativeBinomial : .cmp
        hasClusters = fit.design.clusterCount != nil
    }

    var title: String { hasClusters ? String(localized: "Another model may describe these data better") : String(localized: "Poisson may not suit these data") }

    var text: String {
        if hasClusters {
            return ratio > 1 ? String(localized: "The counts vary more than a Poisson model allows: Pearson χ²/df is \(Format.number(ratio)), and about 1 is expected. The standard errors for related rows already allow for this. A negative binomial model may still give more precise results.")
                : String(localized: "The counts vary less than a Poisson model expects: Pearson χ²/df is \(Format.number(ratio)), and about 1 is expected. The standard errors for related rows already allow for this.")
        }
        return ratio > 1 ? String(localized: "The counts vary more than a Poisson model allows: Pearson χ²/df is \(Format.number(ratio)), and about 1 is expected. The standard errors are then too small, and the p-values look better than they are.")
            : String(localized: "The counts vary less than a Poisson model expects: Pearson χ²/df is \(Format.number(ratio)), and about 1 is expected. The standard errors are then too large, and real effects can be missed.")
    }
}

struct PoissonFitNote: View {
    let model: AppModel
    let result: ModelResult
    let problem: PoissonFit

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 10) {
            Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.orange).accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 10) {
                Text(verbatim: problem.title).fontWeight(.semibold)
                Text(verbatim: problem.text).fixedSize(horizontal: false, vertical: true).textSelection(.enabled)
                if model.isFitting {
                    FittingView(model: model)
                    Button("Stop", action: model.stopFitting)
                } else {
                    Button(problem.ratio > 1 ? "Fit Negative Binomial Instead" : "Fit CMP Instead") { model.refit(result, as: problem.alternative) }
                        .help("Fits the same variables to the same rows. This model stays in Fitted Models, so you can compare the two.")
                    if let error = model.fitError { Text(error).foregroundStyle(.orange) }
                }
            }
        }
        .padding(16)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(.orange.opacity(0.1), in: .rect(cornerRadius: 14))
        .overlay { RoundedRectangle(cornerRadius: 14).strokeBorder(.orange.opacity(0.45)) }
    }
}
