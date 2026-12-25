import Foundation
import OASData
import OASModels

/// The choices on the Model screen, kept while the user moves between screens.
struct ModelDraft: Equatable {
    var family = ModelFamily.linear
    private(set) var outcome: Variable.ID?
    var event: String?
    private(set) var predictors: Set<Variable.ID> = []
    var references: [Variable.ID: String] = [:]

    static func canBeOutcome(_ variable: Variable, for family: ModelFamily) -> Bool {
        variable.column.kind == (family.isBinary ? .binary : .numeric)
    }

    static func canBePredictor(_ variable: Variable) -> Bool {
        [.numeric, .binary, .categorical].contains(variable.column.kind)
    }

    mutating func setFamily(_ new: ModelFamily, _ variables: [Variable]) {
        family = new
        removeUnsuitable(variables)
    }

    mutating func setOutcome(_ variable: Variable?) {
        outcome = variable?.id
        if let id = variable?.id { predictors.remove(id) }
        // Suggest the event only where the coding makes it obvious.
        let levels = variable?.column.levels ?? []
        event = family.isBinary
            ? levels.first { ["1", "yes", "true"].contains($0.lowercased()) } : nil
    }

    mutating func toggle(_ variable: Variable) {
        if predictors.remove(variable.id) == nil { predictors.insert(variable.id) }
    }

    /// Drops choices that no longer fit after a type or model change.
    mutating func removeUnsuitable(_ variables: [Variable]) {
        if let id = outcome, !Self.canBeOutcome(variables[id], for: family) { setOutcome(nil) }
        predictors = predictors.filter { Self.canBePredictor(variables[$0]) }
    }

    /// The first category unless the user picked another. It is always shown on screen.
    func reference(of variable: Variable) -> String? {
        guard variable.column.kind != .numeric else { return nil }
        return references[variable.id] ?? variable.column.levels.first
    }

    /// Nil until everything needed has been chosen.
    func specification(_ variables: [Variable]) -> ModelSpecification? {
        guard let outcome, !predictors.isEmpty, !family.isBinary || event != nil else { return nil }
        return ModelSpecification(
            family: family, outcome: outcome, event: event,
            predictors: variables.filter { predictors.contains($0.id) }
                .map { .init(column: $0.id, reference: reference(of: $0)) })
    }
}

extension ModelFamily {
    var title: LocalizedStringResource {
        switch self {
        case .linear: "Linear regression"
        case .logit: "Binary logit"
        case .probit: "Binary probit"
        }
    }

    var explanation: LocalizedStringResource {
        switch self {
        case .linear: "A continuous outcome, such as speed or travel time"
        case .logit: "A yes/no outcome, with odds ratios"
        case .probit: "A yes/no outcome, with normally distributed errors"
        }
    }

    var symbol: String {
        switch self {
        case .linear: "chart.line.uptrend.xyaxis"
        case .logit: "point.topleft.down.to.point.bottomright.curvepath"
        case .probit: "bell"
        }
    }
}
