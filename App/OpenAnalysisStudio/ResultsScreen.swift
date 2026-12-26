import OASModels
import SwiftUI

struct ResultsScreen: View {
    @Bindable var model: AppModel

    var body: some View {
        if let result = model.result {
            ResultView(result: result).id(result.id).navigationTitle("Results")
                .toolbar {
                    if model.comparison != nil {
                        ToolbarItem(placement: .navigation) {
                            Button("Back to Comparison", systemImage: "chevron.left") { model.open(nil) }
                                .labelStyle(.titleAndIcon)
                        }
                    }
                }
        } else if let comparison = model.comparison {
            ComparisonView(comparison: comparison, open: model.open, criterion: $model.criterion).navigationTitle("Results")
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
        let sections = ResultSection.allCases.filter { $0 != .effects || !fit.marginalEffects.isEmpty }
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
                if fit.family.isBinary, let event = fit.specification.event {
                    Text("Probability that \(fit.outcomeName) = \(event)")
                } else {
                    Text("Outcome: \(fit.outcomeName)")
                }
            }
            .font(.title3).foregroundStyle(.secondary)
            RandomInterceptNote(fit: fit)
            if let exposure = fit.design.exposureName {
                Label("Counts per unit of \(exposure).", systemImage: "info.circle").foregroundStyle(.secondary)
            }
            if let events = fit.design.events {
                Label("\(events.count { $0 == 1 }) durations ended and \(events.count { $0 == 0 }) were censored.",
                      systemImage: "info.circle").foregroundStyle(.secondary)
            }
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
        if let r = fit.pseudoRSquared { items.append(Item(id: "McFadden R²", value: Format.number(r))) }
        if let area = fit.areaUnderROC { items.append(Item(id: "ROC area", value: Format.number(area))) }
        if let share = fit.shareCorrect {
            items.append(Item(id: "Correct", value: Format.percent(share),
                              help: String(localized: "Rows whose most likely category is the one observed.")))
        }
        if let ratio = fit.pearsonDispersion {
            items.append(Item(id: "Pearson χ²/df", value: Format.number(ratio),
                              help: String(localized: "Well above 1 means the counts vary more than Poisson allows. Try negative binomial.")))
        }
        if let share = fit.extraZeroShare {
            items.append(Item(id: "Extra zeros", value: Format.percent(share),
                              help: String(localized: "The average fitted chance that a row is zero for the separate reason.")))
        }
        if !fit.groupEffects.isEmpty { items.append(Item(id: "Groups", value: fit.groupEffects.count.formatted())) }
        if let share = fit.intraclassCorrelation {
            let meaning = if fit.specification.effects != .mixed {
                String(localized: "The share of the unexplained variance that lies between groups.")
            } else if fit.family.isSurvival {
                String(localized: "The share of the unexplained variance of the log durations that lies between groups.")
            } else {
                String(localized: "The share of the unexplained variance that lies between groups, for the unobserved variable behind the outcome.")
            }
            let limits = fit.intraclassLimits.map { String(localized: " 95% interval: \(Format.number($0.lower)) to \(Format.number($0.upper)).") }
            items.append(Item(id: "Intraclass corr.", value: Format.number(share), help: meaning + (limits ?? "")))
        }
        let note = !fit.family.isLeastSquares ? "" : String(localized: "Counts the error variance as a parameter, as R does. Programs that leave it out show an AIC that is 2 lower.")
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
        let ratio = fit.family.ratioName, hasIntercepts = fit.specification.effects == .mixed
        // Counts and durations have the same ratio within a group and over all groups.
        let isOnlyWithin = hasIntercepts && (fit.family.isBinary || fit.family.isOrdered)
        ForEach(EstimateGroup.split(fit.coefficients)) { group in
            Card(title: group.category.map { "\($0), compared with \(fit.design.categories[0])" } ?? "Coefficients") {
                NumberTable(
                    headers: ["Coefficient", "Std. error", fit.family.isLeastSquares ? "t" : "z", "p-value", "95% low", "95% high"]
                        + (ratio.map { [isOnlyWithin ? "Odds ratio within group" : "\($0)"] } ?? []),
                    rows: group.estimates.map { e in
                        .init(e, values: [Format.number(e.value), Format.number(e.standardError),
                                          Format.statistic(e.statistic), Format.p(e.pValue),
                                          Format.number(e.lower), Format.number(e.upper)]
                              + (ratio == nil ? [] : [e.isConstant ? "" : Format.ratio(exp(e.value))]))
                    })
                Text("Rows with p below 0.05 are in heavier type.").font(.caption).foregroundStyle(.secondary)
                if hasIntercepts {
                    Text(isOnlyWithin
                         ? "These compare rows of the same group. Over all groups together the effects are smaller; the marginal effects show those."
                         : "The ratios hold for rows of the same group and for all groups together.")
                        .font(.caption).foregroundStyle(.secondary)
                }
                if let note = fit.family.coefficientNote {
                    Text(note).font(.caption).foregroundStyle(.secondary)
                }
            }
        }
        if !fit.secondCoefficients.isEmpty { SecondPartTable(fit: fit) }
        if !fit.extraParameters.isEmpty { ExtraParameterTable(fit: fit) }
    }
}

/// Estimates that belong to the same outcome category; one group in most models.
struct EstimateGroup: Identifiable {
    let category: String?
    let estimates: [Estimate]
    var id: String { category ?? "" }

    static func split(_ estimates: [Estimate]) -> [EstimateGroup] {
        var order: [String?] = []
        for e in estimates where !order.contains(e.category) { order.append(e.category) }
        return order.map { c in EstimateGroup(category: c, estimates: estimates.filter { $0.category == c }) }
    }
}

extension ModelFamily {
    var coefficientNote: LocalizedStringResource? {
        switch self {
        case .linear, .logit, .probit, .poisson, .negativeBinomial: nil
        case .poissonLindley: "The variance lies between mean + mean²/2 and mean + mean², and is not estimated. Compare the AIC with negative binomial, which estimates it."
        case .negativeBinomialLindley: "Fitted by maximum likelihood with the mean of the Lindley part held at 1 (θ = √2), so these describe the expected count. Published studies usually use Bayesian estimation, so their results can differ."
        case .zeroInflatedPoisson, .zeroInflatedNegativeBinomial: "These describe the expected count of rows that are not extra zeros."
        case .cmp, .heterogeneousCMP: "These describe the expected count, so they compare directly with Poisson. Some software models λ instead, and its coefficients differ."
        case .mixed: "Estimated by maximum likelihood. R's lme4 uses REML unless told otherwise."
        case .orderedLogit, .orderedProbit: "A positive coefficient makes higher categories more likely."
        case .multinomial: "Each table compares one outcome category with the base."
        case .exponential, .weibull, .logNormal, .logLogistic: "Accelerated failure time form: a positive coefficient, or a time ratio above 1, means longer durations."
        case .cox: "A hazard ratio above 1 means durations end sooner. Tied durations use Efron's method, as in R. Some programs use Breslow's by default."
        }
    }
}

/// Coefficients of the chance of an extra zero, or of the dispersion.
struct SecondPartTable: View {
    let fit: FittedModel

    var body: some View {
        Card(title: fit.family.isZeroInflated ? "Chance of an extra zero" : "Dispersion (log ν)") {
            NumberTable(
                headers: ["Coefficient", "Std. error", "z", "p-value", "95% low", "95% high",
                          fit.family.isZeroInflated ? "Odds ratio" : "Ratio of ν"],
                rows: fit.secondCoefficients.map { e in
                    .init(e, values: [Format.number(e.value), Format.number(e.standardError),
                                      Format.statistic(e.statistic), Format.p(e.pValue),
                                      Format.number(e.lower), Format.number(e.upper),
                                      e.isConstant ? "" : Format.ratio(exp(e.value))])
                })
            Text(fit.family.isZeroInflated
                 ? "A positive coefficient makes an extra zero more likely, which lowers the expected count."
                 : "A positive coefficient means counts vary less around their expected value. Software that reports 1/ν, such as R's glmmTMB, shows the opposite signs.")
                .font(.caption).foregroundStyle(.secondary)
        }
    }
}

struct ExtraParameterTable: View {
    let fit: FittedModel

    var body: some View {
        Card(title: fit.family.isOrdered && fit.specification.effects == .none ? "Cut-points" : "Other parameters") {
            NumberTable(
                headers: ["Estimate", "Std. error", "95% low", "95% high"],
                rows: fit.extraParameters.enumerated().map { i, e in
                    .init(id: i, name: e.kind.title, values: [e.value, e.standardError, e.lower, e.upper].map(Format.number))
                })
            if let note { Text(note).font(.caption).foregroundStyle(.secondary) }
            if fit.specification.effects == .mixed { Text(groupNote).font(.caption).foregroundStyle(.secondary) }
        }
    }

    private var groupNote: LocalizedStringKey {
        if fit.family.isSurvival {
            return "The standard deviation between groups is on the log-time scale: every duration of a group is longer or shorter by the same factor, known as a shared frailty. The interval never includes 0. The Tests section shows whether the groups differ at all."
        }
        return "The standard deviation between groups shows how much their intercepts differ, on the scale of the coefficients. The interval never includes 0. The Tests section shows whether the groups differ at all."
    }

    private var note: LocalizedStringKey? {
        // With a random intercept, these describe the rows of one group.
        switch fit.family {
        case .negativeBinomial, .zeroInflatedNegativeBinomial: "The variance is mean + α × mean². R's glm.nb reports theta, which is 1/α."
        case .negativeBinomialLindley: "α belongs to the negative binomial part. The Lindley part adds variation of its own, so the variance is about mean + (1.83α + 0.83) × mean²."
        case .cmp: "ν = 1 is Poisson. Above 1 the counts vary less than Poisson, and below 1 they vary more."
        case .logNormal, .logLogistic:
            fit.specification.effects == .mixed ? "The scale σ is the spread of the log durations within a group. Larger means they differ more."
                : "The spread of the log durations. Larger means durations differ more."
        case .weibull: "A shape above 1 means a duration becomes more likely to end the longer it has lasted."
        default: nil
        }
    }
}

extension ExtraParameter.Kind {
    var title: String {
        switch self {
        case .cutpoint(let below, let above): "\(below) | \(above)"
        case .overdispersion: String(localized: "Overdispersion (α)")
        case .cmpDispersion: String(localized: "Dispersion (ν)")
        case .durationScale: String(localized: "Scale (σ)")
        case .weibullShape: String(localized: "Shape (p)")
        case .groupDeviation: String(localized: "Std. deviation between groups")
        case .residualDeviation: String(localized: "Std. deviation within groups")
        }
    }
}

struct TestTable: View {
    let fit: FittedModel

    var body: some View {
        let isF = fit.family.isLeastSquares
        if let test = fit.overallTest {
            Card(title: "Whole model") {
                Text(isF
                     ? "F(\(test.df), \(test.residualDF ?? 0)) = \(Format.statistic(test.statistic)), p \(pText(test.pValue))"
                     : "Likelihood ratio χ²(\(test.df)) = \(Format.statistic(test.statistic)), p \(pText(test.pValue))")
                    .monospacedDigit().textSelection(.enabled)
                Text("Compared with the same model without explanatory variables.").font(.caption).foregroundStyle(.secondary)
            }
        }
        if let test = fit.extraTest {
            let words = extraWords
            Card(title: words.title) {
                Text("Likelihood ratio χ² = \(Format.statistic(test.statistic)), p \(pText(test.pValue))")
                    .monospacedDigit().textSelection(.enabled)
                Text(words.note)
                    .font(.caption).foregroundStyle(.secondary)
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
            if !fit.secondDiagnostics.isEmpty {
                Text(fit.family.isZeroInflated ? "For the extra zeros" : "For the dispersion").font(.headline).padding(.top, 8)
                NumberTable(
                    headers: ["LR χ²", "df", "p-value"],
                    rows: fit.secondDiagnostics.map { d in
                        .init(id: d.id, name: d.name, values: [
                            Format.statistic(d.test.statistic), "\(d.test.df)", Format.p(d.test.pValue),
                        ], isSignificant: d.test.pValue < 0.05)
                    })
            }
            Text("Each test compares the model with and without that variable, all its categories together. VIF shows overlap with the other variables: 1 means none, and above 5 to 10 is usually a concern. For variables with several categories it is GVIF^(1/df).")
                .font(.caption).foregroundStyle(.secondary)
        }
    }

    private var extraWords: (title: LocalizedStringKey, note: LocalizedStringKey) {
        if fit.specification.effects == .mixed {
            return ("Do the groups differ?", "Compared with the same model without a random intercept. A small p-value favours the random intercept.")
        }
        return switch fit.family {
        case .mixed: ("Do the groups differ?", "Compared with linear regression. A small p-value favours the mixed-effects model.")
        case .zeroInflatedPoisson: ("Are there extra zeros?", "Compared with Poisson. A small p-value favours the zero-inflated model.")
        case .zeroInflatedNegativeBinomial:
            ("Is there overdispersion?", "Compared with zero-inflated Poisson. A small p-value favours the zero-inflated negative binomial.")
        case .cmp: ("Does the variation differ from Poisson?", "Compared with Poisson. A small p-value favours CMP.")
        case .heterogeneousCMP:
            ("Does the dispersion vary?", "Compared with CMP, which has the same dispersion in every row. A small p-value favours the heterogeneous model.")
        default: ("Is there overdispersion?", "Compared with Poisson. A small p-value favours negative binomial.")
        }
    }

    private func pText(_ p: Double) -> String { p < 0.001 ? Format.p(p) : "= " + Format.p(p) }
}

struct MarginalEffectTable: View {
    let fit: FittedModel

    var body: some View {
        ForEach(EstimateGroup.split(fit.marginalEffects)) { group in
            Card(title: group.category.map { "Average marginal effects on the probability of \($0)" } ?? "Average marginal effects") {
                NumberTable(
                    headers: ["Effect", "Std. error", "z", "p-value", "95% low", "95% high"],
                    rows: group.estimates.map { e in
                        .init(e, values: [Format.number(e.value), Format.number(e.standardError),
                                          Format.statistic(e.statistic), Format.p(e.pValue),
                                          Format.number(e.lower), Format.number(e.upper)])
                    })
            }
        }
        if fit.specification.effects == .mixed {
            Text("Averaged over the random intercept, so they describe all groups together.").font(.caption).foregroundStyle(.secondary)
        }
        Text(fit.family.isCount
             ? "The average change in the expected count, at each row's own exposure: per one-unit increase for a numeric variable, or from the reference category to the one shown."
             : "The average change in probability: per one-unit increase for a numeric variable, or from the reference category to the one shown. 0.05 means 5 percentage points.")
            .font(.caption).foregroundStyle(.secondary)
    }
}

/// Says how the rows are grouped, and warns when there are few groups.
struct RandomInterceptNote: View {
    let fit: FittedModel

    var body: some View {
        if fit.specification.effects == .mixed, let name = fit.design.groupVariable {
            let sizes = fit.design.groupSizes
            Label("Random intercept for each of the \(sizes.count) groups of \(name), which have \(sizes.min() ?? 0) to \(sizes.max() ?? 0) rows.",
                  systemImage: "square.stack.3d.up").foregroundStyle(.secondary)
            // The simulation study in Validation covers 8 groups.
            if sizes.count < 20 {
                Label("With this few groups, the difference between them tends to be underestimated, and the standard errors of variables that are constant within a group are too small.",
                      systemImage: "exclamationmark.triangle").foregroundStyle(.orange)
            }
        }
    }
}
