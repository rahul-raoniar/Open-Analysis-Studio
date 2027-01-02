import OASData

/// Ranks different models of the same outcome that were fitted to the same rows.
public enum ModelComparison {
    public enum Criterion: CaseIterable, Sendable {
        case aic, bic, logLikelihood, areaUnderROC, shareCorrect

        public var lowerIsBetter: Bool { self == .aic || self == .bic }

        /// Nil if the model has no such measure.
        public func value(_ fit: FittedModel) -> Double? {
            switch self {
            case .aic: fit.aic
            case .bic: fit.bic
            case .logLikelihood: fit.logLikelihood
            case .areaUnderROC: fit.areaUnderROC
            case .shareCorrect: fit.shareCorrect
            }
        }
    }

    /// One specification for each family with the same choices. Every model uses only rows that
    /// are complete for all of them, because likelihoods of different rows cannot be compared.
    public static func specifications(_ base: ModelSpecification, families: [ModelFamily]) -> [ModelSpecification] {
        var needed = base.predictors.map(\.column)
        if families.contains(where: \.hasSecondPart) { needed += base.secondPredictors.map(\.column) }
        if families.contains(where: \.isCount), let id = base.exposure { needed.append(id) }
        if families.contains(where: \.isSurvival), let id = base.status { needed.append(id) }
        if let id = base.cluster { needed.append(id) }
        let hasGroups = families.contains(.mixed) || base.effects == .mixed && families.contains { $0.supports(.mixed) }
        if hasGroups, let id = base.group { needed.append(id) }
        if base.effects == .randomParameters, families.contains(where: { $0.supports(.randomParameters) }), let id = base.panel { needed.append(id) }
        return families.map {
            var specification = base
            specification.family = $0
            if !$0.supports(base.effects) { specification.effects = .none }
            if !$0.supportsClusters || specification.effects != .none { specification.cluster = nil }
            if !$0.supportsInteractions || specification.effects != .none { specification.interactions = [] }
            if !$0.hasSecondPart { specification.secondPredictors = [] }
            if !$0.isZeroInflated { (specification.hasRandomZeroIntercept, specification.randomZeroSlopes) = (false, []) }
            specification.alsoComplete = Set(needed)
            return specification
        }
    }

    /// Cox has a partial likelihood, which is not on the scale of the other models' likelihoods.
    public static func canRank(_ family: ModelFamily) -> Bool { family != .cox }

    /// Positions in `fits` from best to worst, without models that cannot be ranked.
    /// Equal models keep their order.
    public static func ranking(_ fits: [FittedModel], by criterion: Criterion) -> [Int] {
        let values = fits.map { canRank($0.family) ? criterion.value($0) : nil }
        return fits.indices.filter { values[$0]?.isFinite == true }.sorted {
            let a = values[$0]!, b = values[$1]!
            return a == b ? $0 < $1 : criterion.lowerIsBetter ? a < b : a > b
        }
    }
}
