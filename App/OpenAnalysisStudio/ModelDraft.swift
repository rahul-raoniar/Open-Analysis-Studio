import Foundation
import OASData
import OASModels
import SwiftUI

/// The choices on the Model screen, kept while the user moves between screens.
struct ModelDraft: Equatable {
    /// The selected models, all from one group. One is fitted; several are compared.
    private(set) var families: Set<ModelFamily> = []
    /// The selected model that needs the most choices. The screen asks for what it needs.
    private(set) var family = ModelFamily.linear
    private(set) var outcome: Variable.ID?
    /// Binary models: the outcome value to predict. Survival models: the status that means "ended".
    var event: String?
    /// Ordered models: the categories the user has placed so far, from lowest to highest.
    var order: [String] = []
    var chosenBase: String?
    private(set) var status: Variable.ID?
    /// Random effects added to the selected models.
    private(set) var effects = RandomEffects.none
    private(set) var group: Variable.ID?
    private(set) var exposure: Variable.ID?
    private(set) var predictors: Set<Variable.ID> = []
    /// Variables of the second part: for the chance of an extra zero, or for the dispersion.
    private(set) var secondPredictors: Set<Variable.ID> = []
    var references: [Variable.ID: String] = [:]

    static func canBeOutcome(_ variable: Variable, for family: ModelFamily) -> Bool {
        variable.column.kind == (family.isBinary ? .binary : family.isCategorical ? .categorical : .numeric)
    }

    static func canBePredictor(_ variable: Variable) -> Bool {
        [.numeric, .binary, .categorical].contains(variable.column.kind)
    }

    /// Columns with a role of their own, which cannot also be explanatory variables.
    private var special: Set<Variable.ID> { Set([outcome, status, group, exposure].compactMap { $0 }) }

    func isAvailable(_ variable: Variable) -> Bool {
        Self.canBePredictor(variable) && !special.contains(variable.id)
    }

    /// Whether every selected model can have these effects.
    func supports(_ effects: RandomEffects) -> Bool { families.allSatisfy { $0.supports(effects) } }

    /// The models need a variable that says which group each row belongs to.
    var usesGroups: Bool { family == .mixed || effects == .mixed }

    /// The group of the selected models.
    var type: OutcomeType? { OutcomeType.allCases.first { !families.isDisjoint(with: $0.families) } }

    var isComparison: Bool { families.count > 1 }

    /// Does nothing if a model of another group is selected.
    mutating func toggle(_ model: ModelFamily, _ variables: [Variable]) {
        if families.remove(model) == nil {
            guard type?.families.contains(model) ?? true else { return }
            families.insert(model)
        }
        updateFamily(variables)
    }

    mutating func selectAll(_ type: OutcomeType, _ variables: [Variable]) {
        families = Set(type.families)
        updateFamily(variables)
    }

    mutating func clearModels() { families = [] }

    private mutating func updateFamily(_ variables: [Variable]) {
        let demanding = [ModelFamily.heterogeneousCMP, .zeroInflatedNegativeBinomial, .zeroInflatedPoisson, .mixed]
        guard let new = (demanding + (type?.families ?? [])).first(where: families.contains) else { return }
        family = new
        if !new.isSurvival { status = nil }
        if !supports(effects) { effects = .none }
        if !usesGroups { group = nil }
        if !new.isCount { exposure = nil }
        if !new.isBinary, status == nil { event = nil }
        removeUnsuitable(variables)
        if new.isBinary, event == nil, let outcome { event = Self.obviousEvent(variables[outcome]) }
    }

    /// The models to compare with the current choices. Nil until everything needed has been chosen.
    func comparison(_ variables: [Variable]) -> [ModelSpecification]? {
        guard isComparison, let type, let base = specification(variables) else { return nil }
        return ModelComparison.specifications(base, families: type.families.filter(families.contains))
    }

    mutating func setOutcome(_ variable: Variable?) {
        outcome = variable?.id
        order = []
        chosenBase = nil
        // Suggest the event only where the coding makes it obvious.
        if !family.isSurvival { event = family.isBinary ? variable.flatMap(Self.obviousEvent) : nil }
        if let id = outcome {
            if status == id { setStatus(nil) }
            if group == id { group = nil }
            if exposure == id { exposure = nil }
        }
        removeSpecial()
    }

    mutating func setStatus(_ variable: Variable?) {
        status = variable?.id
        event = variable.flatMap(Self.obviousEvent)
        removeSpecial()
    }

    mutating func setEffects(_ new: RandomEffects) {
        effects = new
        if !usesGroups { group = nil }
    }

    mutating func setGroup(_ variable: Variable?) {
        group = variable?.id
        removeSpecial()
    }

    mutating func setExposure(_ variable: Variable?) {
        exposure = variable?.id
        removeSpecial()
    }

    private mutating func removeSpecial() {
        predictors.subtract(special)
        secondPredictors.subtract(special)
    }

    private static func obviousEvent(_ variable: Variable) -> String? {
        variable.column.levels.first { ["1", "yes", "true"].contains($0.lowercased()) }
    }

    mutating func toggle(_ variable: Variable) {
        if predictors.remove(variable.id) == nil { predictors.insert(variable.id) }
    }

    mutating func toggleSecond(_ variable: Variable) {
        if secondPredictors.remove(variable.id) == nil { secondPredictors.insert(variable.id) }
    }

    /// Drops choices that no longer fit after a type or model change.
    mutating func removeUnsuitable(_ variables: [Variable]) {
        if let id = outcome, !Self.canBeOutcome(variables[id], for: family) { setOutcome(nil) }
        if let id = status, variables[id].column.kind != .binary { setStatus(nil) }
        if let id = exposure, variables[id].column.kind != .numeric { exposure = nil }
        predictors = predictors.filter { Self.canBePredictor(variables[$0]) }
        secondPredictors = secondPredictors.filter { Self.canBePredictor(variables[$0]) }
    }

    /// The first category unless the user picked another. It is always shown on screen.
    func reference(of variable: Variable) -> String? {
        guard variable.column.kind != .numeric else { return nil }
        return references[variable.id] ?? variable.column.levels.first
    }

    func baseOutcome(_ variables: [Variable]) -> String? {
        guard family == .multinomial, let outcome else { return nil }
        return chosenBase ?? variables[outcome].column.levels.first
    }

    /// What is still missing, or nil when the model can be fitted.
    func missingChoice(_ variables: [Variable]) -> LocalizedStringResource? {
        if families.isEmpty { return "Choose a model." }
        guard let outcome else { return "Choose an outcome." }
        if family.isBinary, event == nil { return "Choose which outcome value to predict." }
        if family.isOrdered, order.count < variables[outcome].column.levels.count {
            return "Put the outcome categories in order."
        }
        if family.isSurvival, status != nil, event == nil { return "Choose the value that means the duration ended." }
        if usesGroups, group == nil { return "Choose the variable that groups the rows." }
        if predictors.isEmpty { return "Choose at least one explanatory variable." }
        if family == .heterogeneousCMP, secondPredictors.isEmpty { return "Choose at least one variable for the dispersion." }
        return nil
    }

    /// Nil until everything needed has been chosen.
    func specification(_ variables: [Variable]) -> ModelSpecification? {
        guard let outcome, missingChoice(variables) == nil else { return nil }
        func chosen(_ ids: Set<Variable.ID>) -> [ModelSpecification.Predictor] {
            variables.filter { ids.contains($0.id) }.map { .init(column: $0.id, reference: reference(of: $0)) }
        }
        var specification = ModelSpecification(
            family: family, outcome: outcome, event: event, order: order, baseOutcome: baseOutcome(variables),
            status: status, group: group, exposure: exposure,
            predictors: chosen(predictors), secondPredictors: family.hasSecondPart ? chosen(secondPredictors) : [])
        specification.effects = effects
        return specification
    }
}

/// Models grouped by the kind of outcome they explain.
enum OutcomeType: CaseIterable {
    case continuous, yesNo, count, ordered, unordered, duration

    var title: LocalizedStringResource {
        switch self {
        case .continuous: "Continuous"
        case .yesNo: "Yes or no"
        case .count: "Counts"
        case .ordered: "Ordered categories"
        case .unordered: "Unordered categories"
        case .duration: "Durations"
        }
    }

    /// Matches the colour of the variable type where there is one, such as purple for binary.
    var color: Color {
        switch self {
        case .continuous: .blue
        case .yesNo: .purple
        case .count: .green
        case .ordered: .orange
        case .unordered: .teal
        case .duration: .pink
        }
    }

    var families: [ModelFamily] {
        switch self {
        case .continuous: [.linear, .mixed]
        case .yesNo: [.logit, .probit]
        case .count: [.poisson, .negativeBinomial, .poissonLindley, .negativeBinomialLindley, .cmp, .heterogeneousCMP, .zeroInflatedPoisson, .zeroInflatedNegativeBinomial]
        case .ordered: [.orderedLogit, .orderedProbit]
        case .unordered: [.multinomial]
        case .duration: [.exponential, .weibull, .logNormal, .logLogistic, .cox]
        }
    }
}

extension ModelFamily {
    var title: LocalizedStringResource {
        switch self {
        case .linear: "Linear regression"
        case .mixed: "Mixed effects"
        case .logit: "Binary logit"
        case .probit: "Binary probit"
        case .poisson: "Poisson"
        case .negativeBinomial: "Negative binomial"
        case .poissonLindley: "Poisson–Lindley"
        case .negativeBinomialLindley: "NB–Lindley"
        case .zeroInflatedPoisson: "Zero-inflated Poisson"
        case .zeroInflatedNegativeBinomial: "Zero-inflated neg. binomial"
        case .cmp: "CMP"
        case .heterogeneousCMP: "Heterogeneous CMP"
        case .orderedLogit: "Ordered logit"
        case .orderedProbit: "Ordered probit"
        case .multinomial: "Multinomial logit"
        case .exponential: "Exponential"
        case .weibull: "Weibull"
        case .logNormal: "Log-normal"
        case .logLogistic: "Log-logistic"
        case .cox: "Cox"
        }
    }

    var explanation: LocalizedStringResource {
        switch self {
        case .linear: "Speed, travel time and other measurements"
        case .mixed: "Measurements repeated within sites, drivers or other groups"
        case .logit: "Injury or no injury, with odds ratios"
        case .probit: "The same, with normally distributed errors"
        case .poisson: "Crash counts whose variance is close to their mean"
        case .negativeBinomial: "Crash counts that vary more than Poisson allows"
        case .poissonLindley: "Many zeros and a long tail, with no extra parameter"
        case .negativeBinomialLindley: "Very many zeros and a very long tail"
        case .zeroInflatedPoisson: "More zeros than Poisson expects"
        case .zeroInflatedNegativeBinomial: "Extra zeros and extra variation"
        case .cmp: "Counts that vary less, or a little more, than Poisson"
        case .heterogeneousCMP: "The variation itself depends on variables you choose"
        case .orderedLogit: "Injury severity from low to high, with odds ratios"
        case .orderedProbit: "The same, with normally distributed errors"
        case .multinomial: "Choices or types with no order, such as travel mode"
        case .exponential: "The chance of ending stays constant"
        case .weibull: "The chance of ending steadily rises or falls"
        case .logNormal: "The chance of ending rises, then falls"
        case .logLogistic: "Like log-normal, with more very long durations"
        case .cox: "Hazard ratios, with no assumed shape over time"
        }
    }

    var symbol: String {
        switch self {
        case .linear: "chart.line.uptrend.xyaxis"
        case .mixed: "square.stack.3d.up"
        case .logit: "point.topleft.down.to.point.bottomright.curvepath"
        case .probit: "bell"
        case .poisson: "number"
        case .negativeBinomial: "chart.bar"
        case .poissonLindley: "chart.line.downtrend.xyaxis"
        case .negativeBinomialLindley: "chart.bar.xaxis"
        case .zeroInflatedPoisson: "0.circle"
        case .zeroInflatedNegativeBinomial: "0.square"
        case .cmp: "arrow.left.and.right"
        case .heterogeneousCMP: "slider.horizontal.3"
        case .orderedLogit: "chart.bar.fill"
        case .orderedProbit: "stairs"
        case .multinomial: "arrow.triangle.branch"
        case .exponential: "arrow.right"
        case .weibull: "clock"
        case .logNormal: "timer"
        case .logLogistic: "stopwatch"
        case .cox: "hourglass"
        }
    }

    /// The name of exp(coefficient), where it has a useful meaning.
    var ratioName: LocalizedStringResource? {
        switch self {
        case .logit, .orderedLogit: "Odds ratio"
        case .multinomial: "Relative risk ratio"
        case _ where isCount: "Rate ratio"
        case _ where isAcceleratedTime: "Time ratio"
        case .cox: "Hazard ratio"
        default: nil
        }
    }
}
