import Foundation
import OASCore
import OASData

public enum ModelFamily: String, CaseIterable, Sendable, Codable {
    case linear, mixed, logit, probit
    case poisson, negativeBinomial, poissonLindley, negativeBinomialLindley, zeroInflatedPoisson, zeroInflatedNegativeBinomial
    /// Conway–Maxwell–Poisson, with one dispersion or with dispersion that varies between rows.
    case cmp, heterogeneousCMP
    case orderedLogit, orderedProbit, multinomial, multinomialProbit
    case exponential, weibull, logNormal, logLogistic, cox

    public var isBinary: Bool { self == .logit || self == .probit }
    public var isCount: Bool { self == .poisson || self == .negativeBinomial || isLindley || isZeroInflated || isCMP }
    public var isLindley: Bool { self == .poissonLindley || self == .negativeBinomialLindley }
    public var isZeroInflated: Bool { self == .zeroInflatedPoisson || self == .zeroInflatedNegativeBinomial }
    public var isCMP: Bool { self == .cmp || self == .heterogeneousCMP }
    var computesRowsInParallel: Bool { isCount || isOrdered || isAcceleratedTime }
    /// The model has a second set of explanatory variables: for the chance of an extra
    /// zero, or for the dispersion.
    public var hasSecondPart: Bool { isZeroInflated || self == .heterogeneousCMP }
    public var isOrdered: Bool { self == .orderedLogit || self == .orderedProbit }
    /// Categories without an order.
    public var isMultinomial: Bool { self == .multinomial || self == .multinomialProbit }
    /// The outcome is one of several categories.
    public var isCategorical: Bool { isOrdered || isMultinomial }
    /// The outcome is a duration, possibly censored.
    public var isSurvival: Bool { isAcceleratedTime || self == .cox }
    /// A duration model with a set shape over time, in which predictors stretch or shrink time.
    public var isAcceleratedTime: Bool { DurationDistribution(self) != nil }
}

/// Effects that vary between groups, added to a model that has none of its own.
public enum RandomEffects: String, CaseIterable, Sendable, Codable {
    case none
    /// A random intercept, random slopes or both for each group.
    case mixed
    /// Coefficients that vary between rows or between the members of a panel.
    case randomParameters
}

extension ModelFamily {
    /// Whether the effects of variables can differ between groups too. Only models that have passed validation.
    public var supportsRandomSlopes: Bool { supports(.mixed) && self != .cox || self == .mixed }

    /// Whether two variables can have an interaction, in a model without random effects. Only models that have passed validation.
    public var supportsInteractions: Bool { self == .linear || isBinary || self == .poisson || self == .negativeBinomial }

    /// Whether the standard errors can allow for related rows, in a model without random effects. Only models that have passed validation.
    public var supportsClusters: Bool { supportsInteractions }

    /// Only combinations that have passed validation.
    public func supports(_ effects: RandomEffects) -> Bool {
        switch effects {
        case .none: true
        case .mixed: isBinary || self == .poisson || self == .negativeBinomial || isLindley || isOrdered || isMultinomial || isSurvival || isZeroInflated || isCMP
        // The partial likelihood of a Cox model ties all rows together, so it cannot be averaged unit by unit.
        case .randomParameters: supports(.mixed) && self != .cox || self == .linear
        }
    }
}

/// Two explanatory variables whose product is in the model too, so that the effect of each depends on the other.
public struct Interaction: Hashable, Sendable, Codable {
    public let first: DataColumn.ID, second: DataColumn.ID

    public init(_ first: DataColumn.ID, _ second: DataColumn.ID) {
        self.first = first
        self.second = second
    }

    public func contains(_ variable: DataColumn.ID) -> Bool { first == variable || second == variable }
}

/// One coefficient of a multinomial model: that of a variable, or of the constant, for one outcome category.
public struct CategoryCoefficient: Hashable, Sendable, Codable {
    /// Nil for the constant.
    public let variable: DataColumn.ID?
    public let category: String

    public init(variable: DataColumn.ID?, category: String) {
        self.variable = variable
        self.category = category
    }
}

/// Everything the user chose, by column id.
public struct ModelSpecification: Equatable, Sendable, Codable {
    public struct Predictor: Equatable, Sendable, Codable {
        public var column: DataColumn.ID
        /// The category others are compared with. Required for binary and
        /// categorical columns; the engine never picks one.
        public var reference: String?

        public init(column: DataColumn.ID, reference: String? = nil) {
            self.column = column
            self.reference = reference
        }
    }

    public var family: ModelFamily
    public var outcome: DataColumn.ID
    /// For binary models, the outcome level whose probability is modelled. For survival
    /// models, the level of `status` that means the duration was observed to its end.
    public var event: String?
    /// For ordered models, every category of the outcome from lowest to highest. Set by the user.
    public var order: [String]
    /// For the multinomial model, the outcome category the others are compared with.
    public var baseOutcome: String?
    /// For survival models, the binary column telling ended durations from censored ones.
    /// Without it every duration counts as ended.
    public var status: DataColumn.ID?
    /// Adds random effects to a family that has none of its own, so not to the linear mixed-effects model.
    public var effects: RandomEffects = .none
    /// For the models with groups: whether each group has its own intercept. In a zero-inflated model it is that of the counts.
    public var hasRandomIntercept = true
    /// Missing in models saved by earlier versions.
    private var savedZeroIntercept: Bool?
    /// For the zero-inflated models with groups: whether each group has its own intercept for the extra zeros.
    public var hasRandomZeroIntercept: Bool {
        get { savedZeroIntercept ?? false }
        set { savedZeroIntercept = newValue ? true : nil }
    }
    /// For the models with groups: the explanatory variables whose effect differs between groups.
    public var randomSlopes: Set<DataColumn.ID> = []
    /// Missing in models saved by earlier versions.
    private var savedZeroSlopes: Set<DataColumn.ID>?
    /// For the zero-inflated models with groups: the variables whose effect on the extra zeros differs between groups.
    public var randomZeroSlopes: Set<DataColumn.ID> {
        get { savedZeroSlopes ?? [] }
        set { savedZeroSlopes = newValue.isEmpty ? nil : newValue }
    }
    /// Missing in models saved by earlier versions.
    private var savedCategoryEffects: Set<CategoryCoefficient>?
    /// For the multinomial model with groups, in place of the two above: the intercepts and effects that differ between groups. Never one
    /// of the base category.
    public var randomCategoryEffects: Set<CategoryCoefficient> {
        get { savedCategoryEffects ?? [] }
        set { savedCategoryEffects = newValue.isEmpty ? nil : newValue }
    }
    /// Whether the random effects of a group may be correlated with each other. Makes no difference to a single one.
    public var correlatesRandomEffects = true
    /// For models with random effects, the column that says which group each row belongs to.
    public var group: DataColumn.ID?
    /// For models with random parameters: the variables whose coefficient differs between rows, each with its distribution.
    /// All categories of a variable have the same one.
    public var randomCoefficients: [DataColumn.ID: CoefficientDistribution] = [:]
    /// For models with random parameters: the distribution of the constant, if it differs between rows. Not lognormal.
    public var randomConstant: CoefficientDistribution?
    /// For the multinomial model with random parameters, in place of the two above: the coefficients that differ between rows. Never one
    /// of the base category. The constants are not lognormal.
    public var randomCategoryCoefficients: [CategoryCoefficient: CoefficientDistribution] = [:]
    /// For models with random parameters: whether the normal and lognormal coefficients may be correlated with each other.
    public var correlatesRandomParameters = false
    /// For models with random parameters: the column that says which rows share their coefficients. Without it every row has its own.
    public var panel: DataColumn.ID?
    /// Draws for each row or panel unit.
    public var draws = 500
    /// Missing in models saved by earlier versions.
    private var savedDrawKind: DrawKind?
    public var drawKind: DrawKind {
        get { savedDrawKind ?? .halton }
        set { savedDrawKind = newValue == .halton ? nil : newValue }
    }
    /// For count models, an optional measure of exposure such as length or traffic.
    /// The expected count is proportional to it.
    public var exposure: DataColumn.ID?
    public var predictors: [Predictor]
    /// Explanatory variables of the second part, for models that have one.
    public var secondPredictors: [Predictor]
    /// Missing in models without interactions and in those saved by earlier versions.
    private var savedInteractions: [Interaction]?
    /// Both variables of each must be explanatory variables too. Docs/Maths.md, section 31.
    public var interactions: [Interaction] {
        get { savedInteractions ?? [] }
        set { savedInteractions = newValue.isEmpty ? nil : newValue }
    }
    /// The column that says which rows are related, for standard errors that allow for it. Missing in models saved by earlier versions.
    /// The coefficients do not change. Docs/Maths.md, section 32.
    public var cluster: DataColumn.ID?
    /// Compares two groups before and after an intervention. Its variables are not among the predictors. Missing in all other models and in
    /// those saved by earlier versions. Docs/Maths.md, section 34.
    public var beforeAfter: BeforeAfterForm?
    /// In the ordinary model behind such a comparison: the columns made for it, its group, and the levels of units among them.
    var comparisonParts: Set<DataColumn.ID>?
    var comparisonGroup: DataColumn.ID?
    var unitEffects: DataColumn.ID?
    /// Other columns that must have a value in every row used, so that models can be compared.
    public var alsoComplete: Set<DataColumn.ID> = []

    /// For simulation studies, which need only the estimates: the tests of the variables are not calculated, and D is 0 for them.
    package var skipsVariableTests = false
    /// Leaves out the tests of each random coefficient too, for simulation studies. Missing in models saved by earlier versions.
    package var skipsSpreadTests: Bool?

    public init(family: ModelFamily, outcome: DataColumn.ID, event: String? = nil,
                order: [String] = [], baseOutcome: String? = nil,
                status: DataColumn.ID? = nil,
                group: DataColumn.ID? = nil, exposure: DataColumn.ID? = nil, predictors: [Predictor],
                secondPredictors: [Predictor] = []) {
        self.family = family
        self.outcome = outcome
        self.event = event
        self.order = order
        self.baseOutcome = baseOutcome
        self.status = status
        self.group = group
        self.exposure = exposure
        self.predictors = predictors
        self.secondPredictors = secondPredictors
    }

    /// The most random effects a model can have. Each further one multiplies the work by ten or more.
    public static let mostRandomEffects = 3

    /// The most random coefficients, and the most with Halton draws: those for the prime numbers of further ones fill the space poorly.
    /// More than that need placed draws and a panel variable.
    public static let mostRandomParameters = 10, mostWithHaltonDraws = 5
    public static let drawRange = 200...5000
    /// Placed draws are only even if their number is a power of two.
    public static let placedDraws = [512, 1024, 2048, 4096]
    var hasValidDraws: Bool { drawKind == .halton ? Self.drawRange.contains(draws) : Self.placedDraws.contains(draws) }

    /// The model has an effect for each group of rows.
    public var usesGroups: Bool { family == .mixed || effects == .mixed }
    /// Estimated by least squares, with t and F tests.
    public var isLeastSquares: Bool { family == .linear && effects == .none }
}

public enum ModelError: LocalizedError, Equatable {
    case unsuitableOutcome(String)
    case needsEvent(String)
    case needsReference(String)
    case unsuitablePredictor(String)
    case outcomeIsPredictor(String)
    case tooFewRows(complete: Int, coefficients: Int)
    case constantOutcome(String)
    case constantPredictor(String)
    case emptyReference(variable: String, level: String)
    case collinear([String])
    case unsupportedInteractions
    case unsupportedClusters
    case unsuitableClusters(String)
    case beforeAfter(BeforeAfterProblem)
    case unsuitableInteraction
    /// Two categories that never occur together, as "lighting = Dark".
    case emptyCombination(String, String)
    case constantWithin(variable: String, category: String)
    case separation([String])
    case needsOrder(String)
    case needsBaseOutcome(String)
    case tooFewCategories(String)
    case notCounts(String)
    case needsGroup
    case unsuitableGroup(String)
    case noGroupVariation(String, useInstead: ModelFamily)
    /// All rows of each group have the same outcome.
    case noVariationWithinGroups(group: String, outcome: String)
    /// The ended durations of each group are all equal, so there is no spread within groups to estimate.
    case sameDurationsWithinGroups(group: String, outcome: String)
    /// The random intercept explains all the overdispersion.
    case noOverdispersionWithinGroups
    /// The same for the extra zeros of a zero-inflated model: every group is all zeros or has none.
    case zerosDoNotVaryWithinGroups(group: String, outcome: String)
    /// Zero-inflated models with random intercepts.
    case noOverdispersionBesidesGroups
    case noExcessZerosWithinGroups
    case unsupportedEffects
    case needsRandomEffect
    case tooManyRandomEffects(Int)
    /// The same for a multinomial model, where random parameters can take their place.
    case tooManyCategoryEffects(Int)
    /// Different answers for these random effects of a multinomial model fit exactly equally well.
    case inseparableGroupEffects([String], areCorrelated: Bool)
    /// These outcome categories share no group with any other, and their random intercepts can take up all of that.
    case categoriesNeverMeet(group: String, outcome: String, [String])
    /// A two-valued variable that is constant within groups, with a random slope correlated with other effects.
    case inseparableSlope(String)
    /// These random effects have an estimated variance of zero.
    case randomEffectsAreZero([String])
    /// The random effects are perfectly correlated, or one is a combination of the others.
    case randomEffectsOverlap
    case needsRandomParameter
    case tooManyRandomParameters(Int)
    /// More random parameters than Halton draws allow, without placed draws or without a panel.
    case manyRandomParametersNeedPlacedDraws(Int)
    case manyRandomParametersNeedPanel(Int)
    /// The sum over draws cannot tell these from the error of the row.
    case inseparableRandomParameters([String])
    /// The best fit has a standard deviation of zero for these. If it is so for all of them, names the ordinary model.
    case randomParametersAreFixed([String], useInstead: ModelFamily?)
    case randomParametersAreEndless([String])
    /// These random coefficients are perfectly correlated, or one is a combination of the others.
    case randomParametersOverlap
    /// Different covariances of these coefficients give exactly the same likelihood.
    case inseparableCorrelations([String])
    /// Different standard deviations of these coefficients give exactly the same likelihood.
    case inseparableSpreads([String])
    /// A multinomial model has random constants but no panel variable.
    case randomConstantsNeedPanel
    /// Negative binomial–Lindley counts of single rows. Docs/Maths.md, section 19.
    case randomConstantNeedsPanel
    /// Without a panel variable, the data hold fewer different shares of the outcome categories than the model has parameters.
    case moreParametersThanShares(parameters: Int, shares: Int)
    /// The constant of this category is random, but no panel unit has rows both in it and in another one.
    case categoryNeverChanges(panel: String, outcome: String, category: String)
    case lognormalSignDoesNotFit([String])
    case noOverdispersionLeft
    /// Zero-inflated models with random parameters.
    case noOverdispersionLeftBesidesZeros
    case noExcessZerosLeft
    case noExpectedCount(String)
    case notDurations(String)
    case unsuitableStatus(String)
    case noEvents
    case unsuitableExposure(String)
    case usedTwice(String)
    /// Some coefficient runs to infinity. Lists the categories responsible, if known.
    case noFiniteEstimate([String])
    case noOverdispersion(useInstead: ModelFamily)
    case noExcessZeros(useInstead: ModelFamily)
    case tooDispersed
    case tooDispersedInPart
    case noExcessZerosInPart
    case noVariationBeyondLindley
    /// The same with random effects, or with random parameters.
    case noVariationBeyondLindleyWithinGroups
    case noVariationBeyondLindleyLeft
    case needsDispersionPredictors
    case perfectFit
    /// Linear mixed-effects models: no group has more different rows than random effects.
    case noRowsWithinGroups(String)
    /// Linear regression with random parameters: the same for the units of a panel.
    case noRowsWithinUnits(String)
    /// The random parameters reproduce the outcome exactly.
    case noErrorLeft
    case linearNeedsPlacedDraws
    case didNotConverge
    /// The same for a model with random parameters, with this number of draws.
    case drawsDidNotConverge(Int)
    case unknownValue(String)

    public var errorDescription: String? {
        switch self {
        case .unsuitableOutcome(let name):
            "“\(name)” is not the right type of outcome for this model."
        case .needsEvent(let name):
            "Choose which value of “\(name)” the model should predict."
        case .needsReference(let name):
            "Choose a reference category for “\(name)”."
        case .unsuitablePredictor(let name):
            "“\(name)” cannot be used as an explanatory variable. Dates and empty columns are not supported."
        case .outcomeIsPredictor(let name):
            "“\(name)” is both the outcome and an explanatory variable."
        case .tooFewRows(let complete, let coefficients):
            "Only \(complete) rows have a value for every chosen variable. That is too few to estimate \(coefficients) coefficients."
        case .constantOutcome(let name):
            "“\(name)” has the same value in every row used, so there is nothing to explain."
        case .constantPredictor(let name):
            "“\(name)” has the same value in every row used. Remove it from the model."
        case .emptyReference(let variable, let level):
            "No complete row has “\(level)”, the reference category of “\(variable)”. Choose another reference."
        case .unsupportedInteractions:
            "Interactions are not available for this model yet, or together with random effects."
        case .unsupportedClusters:
            "Standard errors for related rows are not available for this model yet, or together with random effects."
        case .unsuitableClusters(let name):
            "“\(name)” has the same value in every row used, so there is only one group of related rows. At least two are needed."
        case .beforeAfter(let problem): problem.message
        case .unsuitableInteraction:
            "An interaction needs two different explanatory variables that are both in the model, and each pair only once."
        case .emptyCombination(let first, let second):
            "No complete row has both \(first) and \(second), so this interaction cannot be estimated. Merge categories, or remove the interaction."
        case .constantWithin(let variable, let category):
            "“\(variable)” has the same value in every row with \(category), so its effect there cannot be estimated. Remove the interaction."
        case .collinear(let names):
            "Some variables carry exactly the same information, so their effects cannot be separated. Remove or change: \(names.joined(separator: ", "))."
        case .separation(let names):
            "The explanatory variables predict the outcome perfectly for some rows (separation), so no finite estimate exists."
                + (names.isEmpty ? "" : " The outcome never varies when \(names.joined(separator: "; ")). Merge or remove such categories.")
        case .needsOrder(let name):
            "Put the categories of “\(name)” in order, from lowest to highest."
        case .needsBaseOutcome(let name):
            "Choose the category of “\(name)” that the others are compared with."
        case .tooFewCategories(let name):
            "Fewer than three categories of “\(name)” occur in the rows used. Use a binary model instead."
        case .notCounts(let name):
            "“\(name)” must hold counts: whole numbers of zero or more."
        case .needsGroup:
            "Choose the variable that says which group each row belongs to."
        case .unsuitableGroup(let name):
            "“\(name)” does not form usable groups. There must be at least two groups, and some must have several rows."
        case .noGroupVariation(let name, .linear):
            "The groups of “\(name)” differ no more than chance would produce, so a mixed-effects model has nothing to add. Use linear regression."
        case .noVariationWithinGroups(let group, let outcome):
            "“\(outcome)” is the same in all rows of each group of “\(group)”, so the difference between groups has no finite estimate. Choose larger groups, or use the model without random effects."
        case .zerosDoNotVaryWithinGroups(let group, let outcome):
            "In every group of “\(group)” either all rows of “\(outcome)” are zero or none is, so the difference between groups in the chance of an extra zero has no finite estimate. Leave out the random intercept of the extra zeros, or choose larger groups."
        case .noOverdispersionBesidesGroups:
            "Apart from the extra zeros and the differences between groups, the counts vary no more than a Poisson model expects. Use zero-inflated Poisson with the same random intercepts."
        case .noExcessZerosWithinGroups:
            "Once the groups can differ, there are no more zeros than the counts alone explain, so a zero-inflated model has nothing to add. Use the same count model with a random intercept but without extra zeros."
        case .unsupportedEffects:
            "Random effects are not available for this model yet."
        case .needsRandomEffect:
            "Choose a random intercept, or at least one variable whose effect differs between groups."
        case .tooManyRandomEffects(let count):
            "This model would have \(count) random effects in each group, and the most is \(ModelSpecification.mostRandomEffects). A category variable uses one for each category but the reference."
        case .tooManyCategoryEffects(let count):
            "This model would have \(count) random effects in each group, and the most is \(ModelSpecification.mostRandomEffects). In a multinomial logit each outcome category counts separately. To have more, choose random parameters with the group as the panel variable."
        case .inseparableGroupEffects(let names, let areCorrelated):
            "These data cannot tell the random effects of \(names.joined(separator: ", ")) apart: different answers fit exactly equally well. "
                + (areCorrelated ? "Choose independent random effects, or leave one out." : "Leave one of them out.")
        case .categoriesNeverMeet(let group, let outcome, let categories):
            "No group of “\(group)” has rows both with \(outcome) = \(categories.joined(separator: " or ")) and with another category, so the spread of the random intercept has no finite estimate. Leave out the random intercept for \(categories.joined(separator: " or ")), or choose larger groups."
        case .inseparableSlope(let name):
            "“\(name)” has only two values and never varies within a group, so its random slope cannot be told apart from the other random effects. Leave out this random slope, or choose independent random effects."
        case .randomEffectsAreZero(let names):
            "These random effects vary between groups no more than chance would produce, so their variance is estimated as zero: \(names.joined(separator: ", ")). Leave them out."
        case .randomEffectsOverlap:
            "The random effects are perfectly correlated, so the data cannot tell them apart. Choose independent random effects, or leave one out."
        case .needsRandomParameter:
            "Choose at least one coefficient that differs between rows."
        case .tooManyRandomParameters(let count):
            "This model would have \(count) random parameters, and the most is \(ModelSpecification.mostRandomParameters). A category variable uses one for each category but the reference. In a multinomial logit each outcome category counts separately."
        case .manyRandomParametersNeedPlacedDraws(let count):
            "This model would have \(count) random parameters. More than \(ModelSpecification.mostWithHaltonDraws) need placed draws."
        case .manyRandomParametersNeedPanel(let count):
            "This model would have \(count) random parameters. More than \(ModelSpecification.mostWithHaltonDraws) need a panel variable, because single rows say too little about so many. Choose a panel variable, or leave some coefficients fixed."
        case .inseparableRandomParameters(let names):
            "Without a panel variable, the spread of these coefficients cannot be told apart from the error of the model: \(names.joined(separator: ", ")). Leave them fixed, or choose a panel variable."
        case .randomParametersAreFixed(let names, let family):
            "These coefficients differ no more than chance would produce, so their standard deviation is estimated as zero: \(names.joined(separator: ", ")). "
                + (family == nil ? "Leave them fixed." : "Use the same model without random parameters.")
        case .randomParametersAreEndless(let names):
            "The spread of these coefficients has no finite estimate: \(names.joined(separator: ", ")). The data cannot tell it apart from the error of the model. Leave them fixed, or choose a panel variable."
        case .randomParametersOverlap:
            "The random parameters are perfectly correlated, so the data cannot tell them apart. Choose independent random parameters, or leave one fixed."
        case .inseparableCorrelations(let names):
            "These data cannot show how the coefficients of \(names.joined(separator: ", ")) are correlated: different answers fit exactly equally well. Choose independent random parameters, leave one of them fixed, or choose a panel variable in which they vary."
        case .inseparableSpreads(let names):
            "These data cannot tell the spreads of \(names.joined(separator: ", ")) apart: different answers fit exactly equally well. Leave one of them fixed, or choose a panel variable in which they vary."
        case .randomConstantNeedsPanel:
            "A negative binomial–Lindley model already has two terms for extra variation. Without a panel variable, a random constant would be a third that the data cannot tell apart from them. Choose a panel variable, or leave the constant fixed."
        case .randomConstantsNeedPanel:
            "In a multinomial logit, random constants need a panel variable. With a single row for each person or site the data say almost nothing about their spread, and the estimates can be far off. Choose a panel variable, or leave the constants fixed."
        case .moreParametersThanShares(let parameters, let shares):
            "The rows have so few different combinations of values that they can determine only \(shares) numbers, but this model has \(parameters) parameters. Leave some coefficients fixed, or choose a panel variable."
        case .categoryNeverChanges(let panel, let outcome, let category):
            "No unit of “\(panel)” has rows both with \(outcome) = \(category) and with another category, so the spread of that constant has no finite estimate. Leave the constant of \(category) fixed, or choose another panel variable."
        case .lognormalSignDoesNotFit(let names):
            "The data do not support a coefficient with the chosen sign for \(names.joined(separator: ", ")). Choose the other sign or another distribution."
        case .noOverdispersionLeft:
            "With these random parameters the counts vary no more than a Poisson model expects, so the negative binomial has nothing to add. Use Poisson with the same random parameters."
        case .noOverdispersionLeftBesidesZeros:
            "Apart from the extra zeros and with these random parameters, the counts vary no more than a Poisson model expects. Use zero-inflated Poisson with the same random parameters."
        case .noExcessZerosLeft:
            "With these random parameters there are no more zeros than the counts alone explain, so a zero-inflated model has nothing to add. Use the same count model with the same random parameters but without extra zeros."
        case .noExpectedCount(let name):
            "The expected count is infinite, because the lognormal coefficient of “\(name)” has no upper limit. Use another distribution to get predictions."
        case .sameDurationsWithinGroups(let group, let outcome):
            "Each group of “\(group)” has a single value of “\(outcome)”, so the spread within groups cannot be estimated. Choose larger groups, or use the model without random effects."
        case .noOverdispersionWithinGroups:
            "Within the groups the counts vary no more than a Poisson model expects, so the negative binomial has nothing to add. Use Poisson with the same random intercept."
        case .noGroupVariation(let name, _):
            "The groups of “\(name)” differ no more than chance would produce, so random effects have nothing to add. Use the same model without random effects."
        case .notDurations(let name):
            "“\(name)” must hold durations above zero."
        case .unsuitableStatus(let name):
            "“\(name)” must be a binary variable to show which durations ended."
        case .noEvents:
            "Every duration in the rows used is censored, so there is nothing to estimate."
        case .unsuitableExposure(let name):
            "The exposure “\(name)” must be a numeric variable that is above zero in every row used."
        case .usedTwice(let name):
            "“\(name)” is used in two roles. Choose a different variable for one of them."
        case .noFiniteEstimate(let names):
            "Some effects have no finite estimate, because an outcome never occurs in part of the data."
                + (names.isEmpty ? "" : " Check \(names.joined(separator: "; ")). Merge or remove such categories.")
        case .noOverdispersion(.zeroInflatedPoisson):
            "Apart from the extra zeros, the counts vary no more than a Poisson model expects. Use zero-inflated Poisson."
        case .noOverdispersion:
            "The counts vary no more than a Poisson model expects, so the negative binomial model has nothing to add. Use Poisson."
        case .noExcessZeros(let family):
            family == .poisson
                ? "There are no more zeros than a Poisson model expects, so a zero-inflated model has nothing to add. Use Poisson."
                : "There are no more zeros than a negative binomial model expects, so a zero-inflated model has nothing to add. Use negative binomial."
        case .noVariationBeyondLindley:
            "The Lindley part alone already describes more variation than these counts have, so the negative binomial part has nothing to add. Use negative binomial or Poisson–Lindley."
        case .noVariationBeyondLindleyWithinGroups:
            "Within the groups the Lindley part alone already describes more variation than these counts have, so the negative binomial part has nothing to add. Use negative binomial or Poisson–Lindley with the same random effects."
        case .noVariationBeyondLindleyLeft:
            "With these random parameters the Lindley part alone already describes more variation than these counts have, so the negative binomial part has nothing to add. Use negative binomial or Poisson–Lindley with the same random parameters."
        case .tooDispersed:
            "The counts vary more than a CMP model can describe: its dispersion ν falls to zero, the lowest it can go, so it has no estimate. This comes from the data. Use negative binomial."
        case .tooDispersedInPart:
            "In some of the rows the counts vary more than a CMP model can describe: the dispersion ν falls to zero there, the lowest it can go, so it has no estimate. This comes from the data. Try other variables for the dispersion, or use negative binomial."
        case .noExcessZerosInPart:
            "In some of the rows there are no extra zeros, so the effects of the variables chosen for them have no finite estimate. This comes from the data. Choose other variables for the extra zeros, or none."
        case .needsDispersionPredictors:
            "Choose at least one variable for the dispersion, or use CMP, which has the same dispersion in every row."
        case .perfectFit:
            "The variables reproduce the outcome exactly. One of them is probably a copy of it."
        case .noRowsWithinGroups(let name):
            "No group of “\(name)” has more rows with different values than it has random effects, so the spread within groups cannot be told apart from the differences between them. Leave out a random effect, or choose larger groups."
        case .noRowsWithinUnits(let name):
            "No value of “\(name)” has more rows with different values than there are random parameters, so the error cannot be told apart from the differences between units. Leave some coefficients fixed, or choose another panel variable."
        case .noErrorLeft:
            "The random parameters reproduce the outcome exactly, so nothing is left for the error of the model. Leave some coefficients fixed."
        case .linearNeedsPlacedDraws:
            "Linear regression with random parameters needs placed draws. Halton draws are not precise enough for it."
        case .didNotConverge:
            "The estimation did not converge, so no results are shown."
        case .drawsDidNotConverge(let draws):
            "The estimation did not converge with \(draws.formatted()) draws, so no results are shown. Fit the model again with more draws, or try fewer random parameters."
        case .unknownValue(let name):
            "Enter a valid value for “\(name)”."
        }
    }
}
