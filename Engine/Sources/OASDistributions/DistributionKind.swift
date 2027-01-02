import Foundation

/// The distributions that can be fitted to one variable. Their densities are in Docs/Maths.md, section 37.
public enum DistributionKind: String, CaseIterable, Identifiable, Sendable, Codable {
    // Any value
    case normal, studentT, logistic, laplace, cauchy, gumbelMaximum, gumbelMinimum, generalizedExtremeValue, skewNormal, uniform
    case johnsonSU, hyperbolicSecant, asymmetricLaplace, exponentiallyModifiedNormal, generalizedLogistic
    // Positive values
    case exponential, gamma, weibull, lognormal, logLogistic, inverseGaussian, rayleigh, pareto, burr, halfNormal, maxwell, dagum
    case generalizedGamma, inverseGamma, frechet, nakagami, birnbaumSaunders, gompertz, exponentiatedWeibull, levy, chiSquared
    case generalizedPareto, foldedNormal, halfCauchy, halfLogistic, pearsonVI
    // Between 0 and 1
    case beta, kumaraswamy, logitNormal
    // Counts
    case poisson, negativeBinomial, geometric, binomial, zeroInflatedPoisson, zeroInflatedNegativeBinomial
    case logarithmic, zeta, yuleSimon, zeroTruncatedPoisson, discreteUniform

    public var id: Self { self }

    /// The values that a distribution can describe.
    public enum Support: CaseIterable, Sendable {
        case real, positive, unit, counts
    }

    public var support: Support {
        switch self {
        case .normal, .studentT, .logistic, .laplace, .cauchy, .gumbelMaximum, .gumbelMinimum, .generalizedExtremeValue, .skewNormal, .uniform,
             .johnsonSU, .hyperbolicSecant, .asymmetricLaplace, .exponentiallyModifiedNormal, .generalizedLogistic: .real
        case .beta, .kumaraswamy, .logitNormal: .unit
        case .poisson, .negativeBinomial, .geometric, .binomial, .zeroInflatedPoisson, .zeroInflatedNegativeBinomial,
             .logarithmic, .zeta, .yuleSimon, .zeroTruncatedPoisson, .discreteUniform: .counts
        default: .positive
        }
    }

    public var isCount: Bool { support == .counts }

    /// Whether the smallest possible value, 0, has a finite density that is not 0, so that zeros in the data are no obstacle.
    var allowsZero: Bool {
        switch self {
        case .exponential, .halfNormal, .gompertz, .generalizedPareto, .foldedNormal, .halfCauchy, .halfLogistic: true
        case .logarithmic, .zeta, .yuleSimon, .zeroTruncatedPoisson: false
        default: support == .real || support == .counts
        }
    }

    /// The ones that most people know, for a first look.
    public var isPopular: Bool {
        switch self {
        case .normal, .studentT, .logistic, .laplace, .cauchy, .gumbelMaximum, .uniform, .skewNormal, .generalizedExtremeValue,
             .exponential, .gamma, .weibull, .lognormal, .logLogistic, .inverseGaussian, .rayleigh, .pareto,
             .beta, .poisson, .negativeBinomial, .geometric, .binomial, .zeroInflatedPoisson: true
        default: false
        }
    }

    /// What a parameter does, for its name in every language.
    public enum Role: String, Sendable {
        case mean, standardDeviation, location, scale, shape, secondShape, degreesOfFreedom, minimum, maximum, median
        case logMean, logDeviation, logitMean, logitDeviation, rate, size, probability, extraZeros, trials, tailMean, asymmetry
    }

    /// The set a parameter lies in, and with it the scale on which it is estimated.
    enum Domain: Sendable { case any, positive, unit, aboveOne }

    struct Parameter: Sendable {
        let role: Role
        let symbol: String
        let domain: Domain
        init(_ role: Role, _ symbol: String, _ domain: Domain = .positive) { (self.role, self.symbol, self.domain) = (role, symbol, domain) }
    }

    var parameters: [Parameter] {
        let location = Parameter(.location, "μ", .any), scale = Parameter(.scale, "s")
        return switch self {
        case .normal: [.init(.mean, "μ", .any), .init(.standardDeviation, "σ")]
        case .studentT: [location, scale, .init(.degreesOfFreedom, "ν")]
        case .logistic, .cauchy, .gumbelMaximum, .gumbelMinimum, .hyperbolicSecant: [location, scale]
        case .laplace: [.init(.median, "μ", .any), scale]
        case .generalizedExtremeValue: [location, scale, .init(.shape, "ξ", .any)]
        case .skewNormal: [location, scale, .init(.shape, "α", .any)]
        case .uniform, .discreteUniform: [.init(.minimum, "a", .any), .init(.maximum, "b", .any)]
        case .johnsonSU: [location, scale, .init(.shape, "γ", .any), .init(.secondShape, "δ")]
        case .asymmetricLaplace: [location, scale, .init(.asymmetry, "κ")]
        case .exponentiallyModifiedNormal: [location, .init(.standardDeviation, "σ"), .init(.tailMean, "τ")]
        case .generalizedLogistic: [location, scale, .init(.shape, "c")]
        case .exponential: [.init(.mean, "s")]
        case .gamma, .weibull, .logLogistic, .inverseGamma, .frechet: [.init(.shape, "k"), scale]
        case .lognormal: [.init(.logMean, "μ", .any), .init(.logDeviation, "σ")]
        case .logitNormal: [.init(.logitMean, "μ", .any), .init(.logitDeviation, "σ")]
        case .inverseGaussian: [.init(.mean, "μ"), .init(.shape, "λ")]
        case .rayleigh, .halfNormal, .maxwell, .levy, .halfCauchy, .halfLogistic: [scale]
        case .pareto: [.init(.minimum, "m"), .init(.shape, "α")]
        case .burr, .dagum, .pearsonVI: [.init(.shape, "a"), .init(.secondShape, "b"), scale]
        case .generalizedGamma, .exponentiatedWeibull: [.init(.shape, "a"), .init(.secondShape, "k"), scale]
        case .nakagami: [.init(.shape, "m"), scale]
        case .birnbaumSaunders: [.init(.shape, "α"), scale]
        case .gompertz: [.init(.shape, "c"), scale]
        case .chiSquared: [.init(.degreesOfFreedom, "ν")]
        case .generalizedPareto: [.init(.shape, "ξ", .any), scale]
        case .foldedNormal: [location.positive, scale]
        case .beta, .kumaraswamy: [.init(.shape, "a"), .init(.secondShape, "b")]
        case .poisson: [.init(.mean, "λ")]
        case .zeroTruncatedPoisson: [.init(.rate, "λ")]
        case .negativeBinomial: [.init(.size, "r"), .init(.mean, "μ")]
        case .geometric, .logarithmic: [.init(.probability, "p", .unit)]
        case .binomial: [.init(.trials, "N"), .init(.probability, "p", .unit)]
        case .zeroInflatedPoisson: [.init(.rate, "λ"), .init(.extraZeros, "π", .unit)]
        case .zeroInflatedNegativeBinomial: [.init(.size, "r"), .init(.rate, "μ"), .init(.extraZeros, "π", .unit)]
        case .zeta: [.init(.shape, "s", .aboveOne)]
        case .yuleSimon: [.init(.shape, "ρ")]
        }
    }

    public var parameterCount: Int { parameters.count }

    /// Whether the usual theory of standard errors does not apply, because the ends of the distribution or a kink are estimated.
    var isIrregular: Bool { [.uniform, .discreteUniform, .pareto, .asymmetricLaplace, .laplace, .binomial].contains(self) }
}

private extension DistributionKind.Parameter {
    var positive: Self { .init(role, symbol, .positive) }
}

extension DistributionKind.Domain {
    /// From the scale of the search, which has no ends.
    func value<N: Smooth>(_ t: N) -> N {
        switch self {
        case .any: t
        case .positive: t.exponential
        case .unit: 1 / (1 + (-t).exponential)
        case .aboveOne: 1 + t.exponential
        }
    }
    func search(_ x: Double) -> Double {
        switch self {
        case .any: x
        case .positive: log(x)
        case .unit: log(x / (1 - x))
        case .aboveOne: log(x - 1)
        }
    }
    /// The slope of `value`.
    func slope(_ x: Double) -> Double {
        switch self {
        case .any: 1
        case .positive: x
        case .unit: x * (1 - x)
        case .aboveOne: x - 1
        }
    }
}
