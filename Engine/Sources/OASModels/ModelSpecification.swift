import Foundation
import OASCore
import OASData

public enum ModelFamily: String, CaseIterable, Sendable {
    case linear, logit, probit

    public var isBinary: Bool { self != .linear }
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
    /// For binary models, the outcome level whose probability is modelled.
    public var event: String?
    public var predictors: [Predictor]

    public init(family: ModelFamily, outcome: DataColumn.ID, event: String? = nil, predictors: [Predictor]) {
        self.family = family
        self.outcome = outcome
        self.event = event
        self.predictors = predictors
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
        case .perfectFit:
            "The variables reproduce the outcome exactly. One of them is probably a copy of it."
        case .didNotConverge:
            "The estimation did not converge, so no results are shown."
        case .unknownValue(let name):
            "Enter a valid value for “\(name)”."
        }
    }
}
