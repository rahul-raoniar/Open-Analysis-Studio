import Foundation
import OASCore
import OASData

public enum ModelFamily: String, CaseIterable, Sendable {
    case linear, mixed, logit, probit
    case poisson, negativeBinomial, poissonLindley, negativeBinomialLindley, zeroInflatedPoisson, zeroInflatedNegativeBinomial
    /// Conway–Maxwell–Poisson, with one dispersion or with dispersion that varies between rows.
    case cmp, heterogeneousCMP
    case orderedLogit, orderedProbit, multinomial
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
    /// The outcome is one of several categories.
    public var isCategorical: Bool { isOrdered || self == .multinomial }
    /// The outcome is a duration, possibly censored.
    public var isSurvival: Bool { isAcceleratedTime || self == .cox }
    /// A duration model with a set shape over time, in which predictors stretch or shrink time.
    public var isAcceleratedTime: Bool { DurationDistribution(self) != nil }
    /// Estimated by least squares, with t and F tests.
    public var isLeastSquares: Bool { self == .linear }
}

/// Everything the user chose, by column id.
public struct ModelSpecification: Equatable, Sendable {
    public struct Predictor: Equatable, Sendable {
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
    /// For the mixed-effects model, the column that says which group each row belongs to.
    public var group: DataColumn.ID?
    /// For count models, an optional measure of exposure such as length or traffic.
    /// The expected count is proportional to it.
    public var exposure: DataColumn.ID?
    public var predictors: [Predictor]
    /// Explanatory variables of the second part, for models that have one.
    public var secondPredictors: [Predictor]
    /// Other columns that must have a value in every row used, so that models can be compared.
    public var alsoComplete: Set<DataColumn.ID> = []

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
    case separation([String])
    case needsOrder(String)
    case needsBaseOutcome(String)
    case tooFewCategories(String)
    case notCounts(String)
    case needsGroup
    case unsuitableGroup(String)
    case noGroupVariation(String)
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
    case needsDispersionPredictors
    case perfectFit
    case didNotConverge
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
        case .noGroupVariation(let name):
            "The groups of “\(name)” differ no more than chance would produce, so a mixed-effects model has nothing to add. Use linear regression."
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
        case .didNotConverge:
            "The estimation did not converge, so no results are shown."
        case .unknownValue(let name):
            "Enter a valid value for “\(name)”."
        }
    }
}
