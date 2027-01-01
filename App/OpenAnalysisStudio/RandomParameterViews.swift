import OASData
import OASModels
import SwiftUI

// Everything on screen about models with random parameters: the choices, and what the results add to those of an ordinary model.

extension CoefficientDistribution {
    var title: LocalizedStringResource {
        switch self {
        case .normal: "Normal"
        case .uniform: "Uniform"
        case .triangular: "Triangular"
        case .lognormal: "Lognormal, above 0"
        case .negativeLognormal: "Lognormal, below 0"
        }
    }
}

/// Which coefficients differ between rows, with which distribution, and how they are simulated.
struct RandomParameterChooser: View {
    @Binding var draft: ModelDraft
    let variables: [Variable]

    var body: some View {
        let most = draft.mostRandomParameters, count = draft.randomParameterCount(variables), hasPanel = draft.panel != nil
        let correlated = draft.correlatedParameterCount(variables)
        let isCorrelated = draft.correlatesRandomParameters && correlated > 1
        let spreads = count + (isCorrelated ? correlated * (correlated - 1) / 2 : 0), units = RandomParameterWarning.unitsPerSpread * spreads
        RolePicker(title: "Panel variable (optional)", none: "None: every row has its own coefficients", variables: variables.filter {
            [.numeric, .binary, .categorical].contains($0.column.kind) && $0.id != draft.outcome
        }, selection: draft.panel) { draft.setPanel($0) }
        caption("If the same person, site or household appears in several rows, choose the variable that names it. Those rows then share their coefficients.")
        if draft.family.isMultinomial {
            CategoryCoefficientChooser(draft: $draft, variables: variables)
        } else {
            coefficients(most, count, hasPanel)
        }
        if draft.families.contains(where: \.isZeroInflated) {
            caption("In a zero-inflated model these are the coefficients of the expected count. Those of the extra zeros are the same for everyone. If groups may differ there too, choose **Random intercept and slopes** above.")
        }
        if draft.predictors.isEmpty { caption("Choose explanatory variables to see them here.") }
        caption(hasPanel ? "Up to \(most) random parameters: \(count) chosen."
                : "Up to \(most) random parameters, or \(ModelSpecification.mostRandomParameters) with a panel variable: \(count) chosen.")
        if count > ModelSpecification.mostWithHaltonDraws {
            warning(isCorrelated
                    ? "A model with \(count) correlated random parameters has \(spreads) numbers to estimate for their spread. It needs about \(units.formatted()) units or more, and can take many minutes."
                    : "A model with \(count) random parameters needs about \(units.formatted()) units or more, and can take several minutes. Leave coefficients fixed if you have no reason to expect a difference.")
        }
        caption("A categorical variable uses one for each category except the reference. A lognormal coefficient has the same sign for everyone; the others can be positive for some and negative for others.")
        Picker("Random parameters are", selection: Binding(get: { isCorrelated }, set: { draft.correlatesRandomParameters = $0 })) {
            Text("Independent").tag(false)
            Text("Correlated").tag(true)
        }
        .pickerStyle(.segmented)
        .fixedSize()
        .disabled(correlated < 2)
        caption(correlated < 2 ? "Correlation needs at least two normal or lognormal coefficients."
                : isCorrelated
                ? "Those on whom one variable has a strong effect may also react more, or less, to another. The correlations to estimate (\(correlated * (correlated - 1) / 2) here) need a lot of data: with 100 units each can easily be off by 0.2. Only normal and lognormal coefficients are correlated."
                : draft.family.isMultinomial ? "The coefficients vary separately. The results then depend on which category is the base."
                : "The coefficients vary separately. With a random constant, the results then depend on where each variable has its zero.")
        if isCorrelated, !hasPanel {
            warning("Without a panel variable, correlations are hard to estimate. The result may be very uncertain.")
        }
        if draft.hasConstantWithoutPanel(variables) {
            warning("Without a panel variable, random constants of a multinomial model cannot be estimated reliably, even from thousands of rows. Choose a panel variable, or leave the constants fixed.")
        } else if draft.family.isMultinomial, !hasPanel, count > 0 {
            warning("Without a panel variable, the spread of a coefficient is hard to estimate in a multinomial model and needs a large sample. Check the results with more draws.")
        }
        if draft.isRandomConstantBlocked {
            warning(draft.families.contains(.negativeBinomialLindley)
                    ? "Without a panel variable, a random constant cannot be told apart from the two terms for extra variation that a negative binomial–Lindley model already has. Choose Fixed, or a panel variable."
                    : "Without a panel variable, a normal constant cannot be told apart from the error of a linear, probit, ordered probit or log-normal model. Choose Fixed, or a panel variable.")
        } else if draft.randomConstant != nil, !hasPanel, draft.families.contains(where: \.absorbsRandomConstant) {
            warning("Without a panel variable, a random constant is hard to tell apart from the variation these models already have. The result may be very uncertain.")
        }
        if draft.families.contains(.linear), !hasPanel, draft.randomCoefficients.keys.contains(where: { variables[$0].column.levels.count > 2 }) {
            warning("Without a panel variable, a random coefficient in linear regression shows only in an error that grows with the variable. Other causes of such an error look the same, so choose a panel variable if you have one.")
        }
        let chosenIDs = draft.family.isMultinomial ? Set(draft.randomCategoryCoefficients(variables).keys.compactMap(\.variable)) : Set(draft.randomCoefficients.keys)
        let twoValued = variables.filter { chosenIDs.contains($0.id) && $0.column.levels.count <= 2 }.map(\.column.name)
        if !twoValued.isEmpty, !hasPanel {
            warning("Without a panel variable, the random coefficient of a variable with two values is hard to estimate: \(twoValued.formatted(.list(type: .and))).")
        }
        DrawsField(hasPanel: hasPanel, needsPlaced: draft.needsPlacedDraws(variables), isLinear: draft.families.contains(.linear), kind: draft.drawKind(variables), placed: draft.placedDraws(variables), draft: $draft)
        caption(draft.drawKind(variables) == .placed
                ? "Placed draws lie mostly where they fit the data of each \(hasPanel ? "unit" : "row"), so far fewer are needed. \(draft.startsPlaced && count <= ModelSpecification.mostWithHaltonDraws ? "512" : "1,024") is usually enough. The same choices always give the same results."
                : "More draws are more precise and take longer. 500 is often enough, but counts, durations and units with many rows can need 2,000 or more, or placed draws. The results say so if too few draws fit the data. The same choices always give the same results, but sorting the file differently changes them slightly.")
    }

    private func coefficients(_ most: Int, _ count: Int, _ hasPanel: Bool) -> some View {
        Grid(alignment: .leading, horizontalSpacing: 14, verticalSpacing: 8) {
            GridRow {
                Text("Coefficient of")
                Text("Differs between \(hasPanel ? "units" : "rows")")
            }
            .font(.note.weight(.semibold)).foregroundStyle(.secondary)
            GridRow {
                Text("Constant")
                DistributionPicker(name: "Constant", choices: [.normal, .uniform, .triangular], selection: $draft.randomConstant)
            }
            ForEach(variables.filter { draft.predictors.contains($0.id) }) { variable in
                let needed = ModelDraft.randomEffects(of: variable), chosen = draft.randomCoefficients[variable.id]
                GridRow {
                    Text(variable.column.name)
                    HStack(spacing: 8) {
                        DistributionPicker(name: variable.column.name, choices: CoefficientDistribution.allCases, selection: Binding(
                            get: { chosen }, set: { draft.setRandomCoefficient($0, of: variable) }))
                            .disabled(chosen == nil && count + needed > most)
                        if needed > 1 { caption("uses \(needed)") }
                        if chosen != nil, let panel = draft.panel {
                            VariationWarning(variable: variable, group: variables[panel], isPanel: true)
                        }
                    }
                }
            }
        }
    }

    private func caption(_ text: LocalizedStringKey) -> some View {
        Text(text).font(.note).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
    }
    private func warning(_ text: LocalizedStringKey) -> some View {
        Label(text, systemImage: "exclamationmark.triangle").foregroundStyle(.orange).font(.note)
    }
}

/// A multinomial model has a coefficient of every variable for each outcome category but the base, and each can be random.
private struct CategoryCoefficientChooser: View {
    @Binding var draft: ModelDraft
    let variables: [Variable]

    var body: some View {
        let categories = draft.comparedCategories(variables), base = draft.baseOutcome(variables) ?? ""
        let chosen = draft.randomCategoryCoefficients(variables)
        if categories.isEmpty {
            caption("Choose an outcome to see its categories here.")
        } else {
            VStack(alignment: .leading, spacing: 10) {
                row(nil, name: String(localized: "Constant"), categories, chosen)
                ForEach(variables.filter { draft.predictors.contains($0.id) }) { row($0, name: $0.column.name, categories, chosen) }
            }
            caption("Each choice is for one outcome category compared with \(base). Its coefficients are learned mostly from the rows with that outcome, so a rare one needs more data.")
            if draft.panel == nil { caption("Random constants need a panel variable. Without one, even thousands of rows cannot tell how much they differ.") }
            if !chosen.isEmpty, !isFreeOfBase(chosen, categories) {
                Label("With these choices, the results depend on \(base) being the base. Normal coefficients in every category, correlated with each other, give the same model with any base.",
                      systemImage: "info.circle").foregroundStyle(.secondary).font(.note)
                if categories.count > 1, let changed = proposal(chosen, categories) {
                    Button("Make Them Normal in Every Category and Correlated") { draft = changed }
                }
            }
        }
    }

    private func row(_ variable: Variable?, name: String, _ categories: [String], _ chosen: [CategoryCoefficient: CoefficientDistribution]) -> some View {
        let needed = variable.map(ModelDraft.randomEffects) ?? 1, most = draft.mostRandomParameters, count = draft.randomParameterCount(variables)
        let isAnyRandom = categories.contains { chosen[.init(variable: variable?.id, category: $0)] != nil }
        return VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 8) {
                Text(name).fontWeight(.medium)
                if needed > 1 { caption("each uses \(needed)") }
                if isAnyRandom, let variable, let panel = draft.panel { VariationWarning(variable: variable, group: variables[panel], isPanel: true) }
            }
            FlowRow(spacing: 14) {
                ForEach(categories, id: \.self) { category in
                    let key = CategoryCoefficient(variable: variable?.id, category: category)
                    HStack(spacing: 6) {
                        Text(category).foregroundStyle(.secondary)
                        DistributionPicker(name: "\(name), \(category)", choices: variable == nil ? [.normal, .uniform, .triangular] : CoefficientDistribution.allCases,
                                           selection: Binding(get: { chosen[key] }, set: { draft.setRandomCoefficient($0, of: key) }))
                            .disabled(chosen[key] == nil && (count + needed > most || variable == nil && draft.panel == nil))
                    }
                }
            }
        }
    }

    /// Whether another base gives the same model. Docs/Maths.md, (114).
    private func isFreeOfBase(_ chosen: [CategoryCoefficient: CoefficientDistribution], _ categories: [String]) -> Bool {
        categories.count == 1 || chosen.values.allSatisfy { $0 == .normal }
            && CategoryCoefficient.areFreeOfBase(chosen.keys, categories: categories, areCorrelated: draft.correlatesRandomParameters)
    }

    /// The same random variables in a model that does not depend on the base, if the limit allows it.
    private func proposal(_ chosen: [CategoryCoefficient: CoefficientDistribution], _ categories: [String]) -> ModelDraft? {
        var new = draft
        for variable in Set(chosen.keys.map(\.variable)) {
            for category in categories { new.setRandomCoefficient(.normal, of: .init(variable: variable, category: category)) }
        }
        new.correlatesRandomParameters = true
        return new.randomParameterCount(variables) <= new.mostRandomParameters ? new : nil
    }

    private func caption(_ text: LocalizedStringKey) -> some View {
        Text(text).font(.note).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
    }
}

private struct DistributionPicker: View {
    let name: String
    let choices: [CoefficientDistribution]
    @Binding var selection: CoefficientDistribution?

    var body: some View {
        Picker(name, selection: $selection) {
            Text("Fixed").tag(CoefficientDistribution?.none)
            Divider()
            ForEach(choices, id: \.self) { Text($0.title).tag(Optional($0)) }
        }
        .labelsHidden()
        .fixedSize()
    }
}

// MARK: Results

/// Says which coefficients are random and how they were simulated, with the warnings of the fit.
struct RandomParametersNote: View {
    let fit: FittedModel

    var body: some View {
        if fit.specification.effects == .randomParameters {
            let names = fit.randomCoefficients.map(\.name).formatted(.list(type: .and)), draws = fit.specification.draws
            Label(fit.design.panelVariable.map { "Random parameters for \(names), shared by the rows of each of the \(fit.design.unitCount.formatted()) values of \($0)." }
                  ?? "Random parameters for \(names), different in every row.", systemImage: "shuffle").foregroundStyle(.secondary)
            if fit.specification.correlatesRandomParameters, fit.correlationTest != nil {
                Label("The random parameters are correlated with each other\(fit.randomCoefficients.allSatisfy(\.distribution.canBeCorrelated) ? "" : ", except the uniform and triangular ones").",
                      systemImage: "link").foregroundStyle(.secondary)
            }
            Label(fit.specification.drawKind == .placed
                  ? "Simulated with \(draws.formatted()) placed draws for each \(fit.design.panelVariable == nil ? "row" : "unit"): scrambled Sobol numbers, most of them moved to where they fit its data."
                  : "Simulated with \(draws.formatted()) Halton draws for each \(fit.design.panelVariable == nil ? "row" : "unit"), leaving out the first 100 of each sequence.",
                  systemImage: "info.circle").foregroundStyle(.secondary)
            ForEach(fit.warnings, id: \.self) { Label($0.text(fit), systemImage: "exclamationmark.triangle").foregroundStyle(.orange) }
        }
    }
}

private extension FittedModel {
    /// Whether a model with random intercept and slopes describes the same, so that no draws are needed.
    var couldUseRandomEffects: Bool {
        !family.isMultinomial && design.panelVariable != nil && randomCoefficients.count <= ModelSpecification.mostRandomEffects
            && randomCoefficients.allSatisfy { $0.distribution == .normal }
    }
}

private extension RandomParameterWarning {
    func text(_ fit: FittedModel) -> LocalizedStringKey {
        switch self {
        case .weakConstant:
            "Without a panel variable, the random constant is hard to tell apart from the variation this model already has. Treat its standard deviation with care."
        case .weakSpreads:
            "Without a panel variable, the spread of a coefficient is hard to estimate in a multinomial model. Treat the standard deviations with care, and check the results with more draws."
        case .twoValues(let name):
            "\(name) has two values and there is no panel variable, so its random coefficient rests only on one group of rows varying more than the other."
        case .rarelyVaries(let name, let units):
            units == 0 ? "\(name) never varies within a unit of the panel, so its random coefficient is poorly identified."
                : "\(name) varies within only \(units.formatted()) units of the panel, so its random coefficient is uncertain."
        case .tinySpread(let name): "The coefficient of \(name) hardly differs. A simpler model in which it is fixed would do."
        case .severalMaxima: "The search found more than one solution, and this is the one that fits best."
        case .severalPeaks:
            "The results depend on where the search starts, because very few draws fit some of the rows. This is the best of several searches, but do not rely on it. It often means that the model does not suit the data: for counts, try negative binomial. Otherwise use more draws."
        case .fewDraws(let units, let fewest):
            fit.couldUseRandomEffects
                ? "The estimates for \(units.formatted()) of \(fit.design.unitCount.formatted()) units rest on too few draws, as few as \(fewest). The standard errors may be too small. Fit the model again with more draws to be sure, or choose Random intercept and slopes: it fits the same kind of model without draws."
                : "The estimates for \(units.formatted()) of \(fit.design.unitCount.formatted()) \(fit.design.panelVariable == nil ? "rows" : "units") rest on too few draws, as few as \(fewest). The standard errors may be too small. Fit the model again with more draws to be sure."
        case .looseSpread(let name): "The data hardly determine the standard deviation of \(name): its 95% limits differ by a factor of 50 or more."
        case .weakCorrelations:
            "Without a panel variable, the correlations rest only on how the spread of the outcome changes with the variables. Treat them with care."
        case .severalCorrelations(let a, let b, let low, let high):
            "Several solutions fit almost equally well, with correlations of \(a) and \(b) from \(low, format: .number.precision(.fractionLength(2))) to \(high, format: .number.precision(.fractionLength(2))). The data say little about this correlation, so do not rely on its value. More draws can help."
        case .nearlyPerfect(let a, let b):
            "The correlation of \(a) and \(b) is close to 1 or −1, so the data can hardly tell these random parameters apart. Try independent random parameters, or leave one fixed."
        case .noStandardErrors(let name):
            name.isEmpty ? "The data cannot tell some of the parameters apart, so no standard errors, p-values or intervals are shown. Try fewer random parameters."
                : "The data cannot tell some of the parameters apart, most likely because of \(name). No standard errors, p-values or intervals are shown. Try fewer random parameters."
        case .fewUnits(let units, let spreads):
            "There are \(units.formatted()) units for \(spreads.formatted()) numbers that describe the spread of the random parameters. With fewer than about \((Self.unitsPerSpread * spreads).formatted()) units, some of them can be far off. Try fewer random parameters\(spreads > fit.randomCoefficients.count ? ", or independent ones" : "")."
        case .uncertainErrors(let names):
            "The standard errors of \(names.prefix(3).formatted(.list(type: .and)))\(names.count > 3 ? " and \(names.count - 3) more" : "") change by more than a quarter with four times the draws, so take their p-values and intervals as approximate. For more exact ones, fit the model again with more draws, or try fewer random parameters."
        case .likeUnequalErrors(let name):
            "Without a panel variable, the random coefficient of \(name) shows only in how the spread of the outcome changes with \(name). An error that grows with \(name) for another reason would look the same."
        case .fewPanelUnits(let units):
            "There are only \(units.formatted()) units, so the standard deviations of the random parameters tend to come out too small, and so do the standard errors. 20 or more units are better."
        case .noExpectedCount(let name):
            "The expected count is infinite for some rows, because the lognormal coefficient of \(name) has no upper limit. Marginal effects and predictions are therefore left out. The coefficients are not affected."
        }
    }
}

/// How the coefficients spread over the rows or the units of the panel.
struct RandomParameterTable: View {
    let fit: FittedModel

    var body: some View {
        let isPanel = fit.design.panelVariable != nil
        Card(title: isPanel ? "Coefficients that differ between units" : "Coefficients that differ between rows") {
            NumberTable(
                headers: ["Mean", "Std. deviation", "Above 0", "Below 0"],
                rows: fit.randomCoefficients.map { c in
                    .init(id: c.id, name: c.name, detail: String(localized: c.distribution.title), values: [
                        Format.number(c.mean), Format.number(c.deviation), Format.percent(c.sharePositive), Format.percent(1 - c.sharePositive),
                    ])
                })
            Text("“Above 0” is the share of \(isPanel ? "units" : "rows") whose coefficient is positive, according to the chosen distribution. The standard deviations have their intervals under Other parameters.")
                .font(.note).foregroundStyle(.secondary)
            if fit.family.isMultinomial {
                Text("A positive coefficient makes that category more likely compared with \(fit.design.categories[0]). It can still become less likely overall, if another category gains more; the marginal effects show this.")
                    .font(.note).foregroundStyle(.secondary)
            }
            if fit.family.isOrdered, fit.randomCoefficients.contains(where: { $0.id == 0 }) {
                Text("An ordered model has cut-points instead of a constant, so the random constant varies around 0.").font(.note).foregroundStyle(.secondary)
            }
        }
        if fit.family.isMultinomial {
            Card(title: "Rows in each outcome category") {
                NumberTable(name: "Category", headers: isPanel ? ["Rows", "Units"] : ["Rows"], rows: fit.design.categoryCounts.enumerated().map { i, c in
                    .init(id: i, name: c.category, values: [c.rows.formatted()] + (isPanel ? [c.units.formatted()] : []))
                })
                Text(isPanel ? "Units counts those that have the category at least once. The coefficients of a category are learned mostly from its own rows, so be careful with a rare one."
                     : "The coefficients of a category are learned mostly from its own rows, so be careful with a rare one.")
                    .font(.note).foregroundStyle(.secondary)
            }
        }
    }
}

/// The kind of draws and their number, typed or taken from a list.
private struct DrawsField: View {
    let hasPanel: Bool, needsPlaced: Bool, isLinear: Bool
    let kind: DrawKind
    let placed: Int
    @Binding var draft: ModelDraft

    var body: some View {
        Picker("Draws are", selection: Binding(get: { kind }, set: { draft.prefersPlacedDraws = $0 == .placed })) {
            Text("Halton").tag(DrawKind.halton)
            Text("Placed").tag(DrawKind.placed)
        }
        .pickerStyle(.segmented)
        .fixedSize()
        .disabled(needsPlaced)
        if needsPlaced {
            Text(isLinear ? "Linear regression always uses placed draws. Halton draws are not precise enough for it."
                 : "More than \(ModelSpecification.mostWithHaltonDraws) random parameters need placed draws.").font(.note).foregroundStyle(.secondary)
        }
        if kind == .placed {
            Picker("Placed draws for each \(hasPanel ? "unit" : "row")", selection: Binding(get: { placed }, set: { draft.chosenPlacedDraws = $0 })) {
                ForEach(ModelSpecification.placedDraws, id: \.self) { Text($0, format: .number).tag($0) }
            }
            .fixedSize()
        } else {
            HaltonDrawsField(hasPanel: hasPanel, draws: $draft.haltonDraws)
        }
    }
}

private struct HaltonDrawsField: View {
    let hasPanel: Bool
    @Binding var draws: Int

    var body: some View {
        let range = ModelSpecification.drawRange
        HStack(spacing: 8) {
            Text("Halton draws for each \(hasPanel ? "unit" : "row")")
            // Follows every key, so that Fit never uses an older number than the one on screen. Empty counts as 0.
            TextField("Halton draws", text: Binding(get: { draws == 0 ? "" : String(draws) },
                                                    set: { draws = Int($0.filter(\.isWholeNumber).prefix(6)) ?? 0 }))
                .labelsHidden()
                .multilineTextAlignment(.trailing)
                .monospacedDigit()
                .textFieldStyle(.roundedBorder)
                .frame(width: 70)
            Menu("Common numbers") {
                ForEach([200, 500, 1000, 2000, 3000, 5000], id: \.self) { number in
                    Button { draws = number } label: { Text(number, format: .number) }
                }
            }
            .fixedSize()
        }
        if !range.contains(draws) {
            Label("Enter a whole number from \(range.lowerBound) to \(range.upperBound).", systemImage: "exclamationmark.triangle")
                .font(.note).foregroundStyle(.orange)
        }
    }
}

/// Fits the model again with twice the draws, on request.
struct StabilityCard: View {
    enum Status {
        case notAsked, running(StopSignal), done(StabilityCheck), failed(String)
    }

    let fit: FittedModel
    @Binding var status: Status

    var body: some View {
        let draws = fit.specification.draws
        Card(title: "Are \(draws.formatted()) draws enough?") {
            switch status {
            case .notAsked, .failed:
                Text("This fits the model again with \(2 * draws) draws and shows how much the results change.").foregroundStyle(.secondary)
                if case .failed(let message) = status { Label(message, systemImage: "exclamationmark.triangle").foregroundStyle(.orange) }
                Button("Check with \(2 * draws) Draws", action: start)
            case .running(let signal):
                HStack(spacing: 10) {
                    ProgressView().controlSize(.small)
                    Text("Fitting with \(2 * draws) draws…").foregroundStyle(.secondary)
                    Button("Stop") {
                        signal.set()
                        status = .notAsked
                    }
                }
            case .done(let check):
                Label(check.isStable ? "The results hardly change: no estimate moved by more than a quarter of its standard error."
                      : check.largest.isNaN ? "The changes cannot be judged, because this model has no standard errors."
                      : "Some results change by more than a quarter of their standard error. Fit the model with more draws.",
                      systemImage: check.isStable && !check.largest.isNaN ? "checkmark.circle" : "exclamationmark.triangle")
                    .foregroundStyle(check.isStable ? .green : .orange)
                NumberTable(
                    headers: ["\(check.draws.before) draws", "\(check.draws.after) draws", "Change / std. error"],
                    rows: check.changes.map { c in
                        .init(id: c.id, name: c.name, values: [Format.number(c.before), Format.number(c.after), Format.statistic(c.inErrors)],
                              isSignificant: abs(c.inErrors) > StabilityCheck.limit)
                    } + [.init(id: -1, name: String(localized: "Simulated log-likelihood"),
                               values: [Format.number(check.logLikelihood.before), Format.number(check.logLikelihood.after), "–"])])
            }
        }
    }

    private func start() {
        let signal = StopSignal(), fit = fit
        status = .running(signal)
        Task {
            let outcome = await Task.detached(priority: .userInitiated) { Result { try StabilityCheck(fit, isCancelled: { signal.isSet }) } }.value
            guard !signal.isSet else { return }
            status = switch outcome {
            case .success(let check): .done(check)
            case .failure(let error): .failed(error.localizedDescription)
            }
        }
    }
}
