import Foundation
import OASCore
import OASData

/// How a coefficient differs between rows or panel units: β = b + σw, or β = ±exp(m + σw) for the
/// lognormal ones. w has mean 0 and variance 1, so σ is the standard deviation of β in the first three and that of
/// log|β| in the last two. Docs/Maths.md, section 5.
public enum CoefficientDistribution: String, CaseIterable, Sendable, Codable {
    case normal, uniform, triangular
    /// Above zero for everyone, and below zero for everyone.
    case lognormal, negativeLognormal

    public var isLognormal: Bool { self == .lognormal || self == .negativeLognormal }
    var sign: Double { self == .negativeLognormal ? -1 : 1 }
    /// A sum of normal terms is normal, which is not so for the others. Docs/Maths.md, section 6.
    public var canBeCorrelated: Bool { self == .normal || isLognormal }

    /// w for a number between 0 and 1.
    func draw(_ u: Double) -> Double {
        switch self {
        case .normal, .lognormal, .negativeLognormal: Distributions.fastNormalQuantile(u)
        case .uniform: 3.0.squareRoot() * (2 * u - 1)
        case .triangular: 6.0.squareRoot() * (u < 0.5 ? (2 * u).squareRoot() - 1 : 1 - (2 * (1 - u)).squareRoot())
        }
    }

    /// P(β > 0) from the mean and standard deviation; (94) and (95).
    func sharePositive(mean: Double, deviation: Double) -> Double {
        switch self {
        case .normal: return Distributions.normalCDF(mean / deviation)
        case .uniform: return min(1, max(0, 0.5 + mean / (2 * 3.0.squareRoot() * deviation)))
        case .triangular:
            let a = mean / (6.0.squareRoot() * deviation)
            return a >= 1 ? 1 : a <= -1 ? 0 : a >= 0 ? 1 - (1 - a) * (1 - a) / 2 : (1 + a) * (1 + a) / 2
        case .lognormal: return 1
        case .negativeLognormal: return 0
        }
    }
}

/// The coefficients of a model that differ between units.
struct RandomParameterStructure: Sendable {
    struct Entry: Sendable {
        /// The column of the design matrix; 0 is the constant. In the multinomial model the place among the coefficients of all
        /// categories, as in `Design.places`.
        let column: Int
        let distribution: CoefficientDistribution
        /// The place among all random coefficients of the full model, which sets the prime number and so the draws.
        let position: Int
    }
    var entries: [Entry]
    var draws: Int
    /// Most of the way of a climb is made with the first of the draws. Placed ones have to stay a power of two.
    var roughDraws: Int { kind == .placed ? draws / 4 : draws / 5 }
    var kind = DrawKind.halton
    /// Whether the normal and lognormal coefficients are correlated with each other. Makes no difference to a single one.
    var allowsCorrelation = false

    var columns: Set<Int> { Set(entries.map(\.column)) }
    var isCorrelated: Bool { allowsCorrelation && entries.count { $0.distribution.canBeCorrelated } > 1 }
    /// The covariance matrix of a in (104).
    var covariance: RandomCovariance { RandomCovariance(entries.map { isCorrelated && $0.distribution.canBeCorrelated }) }
    var independent: Self {
        var other = self
        other.allowsCorrelation = false
        return other
    }
    func without(_ columns: some Sequence<Int>) -> Self {
        let dropped = Set(columns)
        var kept = self
        kept.entries.removeAll { dropped.contains($0.column) }
        return kept
    }
}

/// Halton draws of w for every unit; (85) and (86). Nothing in them is random.
final class HaltonDraws: Sendable {
    static let primes = [2, 3, 5, 7, 11]
    /// Elements left out at the start of each sequence.
    static let skipped = 100

    let count: Int, units: Int
    private let distributions: [CoefficientDistribution]
    /// All draws by random coefficient, or nothing if they would take more than 200 MB.
    private let stored: [[Double]]

    init(_ structure: RandomParameterStructure, units: Int) {
        count = structure.draws
        self.units = units
        distributions = structure.entries.map(\.distribution)
        let count = count, isSmall = count * units * structure.entries.count <= 25_000_000
        stored = isSmall ? structure.entries.map { e in
            let blocks = Parallel.map(units, cost: 20 * count) { unit in
                (1...count).map { e.distribution.draw(Self.element(e.position, Self.skipped + unit * count + $0)) }
            }
            return blocks.flatMap { $0 }
        } : []
    }

    /// Element t of the sequence for the prime number at `position`.
    static func element(_ position: Int, _ t: Int) -> Double {
        let prime = primes[position], step = 1 / Double(prime)
        var t = t, place = step, value = 0.0
        while t > 0 {
            value += Double(t % prime) * place
            t /= prime
            place *= step
        }
        return value
    }

    /// The first `buffer.count` draws of one coefficient in one unit.
    func fill(_ buffer: UnsafeMutableBufferPointer<Double>, position: Int, unit: Int) {
        if stored.isEmpty {
            for r in buffer.indices { buffer[r] = distributions[position].draw(Self.element(position, Self.skipped + unit * count + r + 1)) }
        } else {
            stored[position].withUnsafeBufferPointer { all in
                for r in buffer.indices { buffer[r] = all[unit * count + r] }
            }
        }
    }
}

/// A coefficient that differs between rows or panel units, as estimated.
public struct RandomCoefficient: Sendable, Codable, Identifiable {
    /// The column of the design matrix; 0 is the constant. In the multinomial model the id of its estimate.
    public let id: Int
    /// The variable, with its category if it has any. "Constant" for the constant. The multinomial model has the outcome category first.
    public let name: String
    public let distribution: CoefficientDistribution
    /// Of the coefficient itself, whatever the distribution. An ordered model has no constant; its mean is 0.
    public let mean: Double, deviation: Double
    /// The share of the population with a coefficient above zero.
    public let sharePositive: Double
    /// How far the coefficient spreads the index of a typical row, compared with the spread of a duration if the model is one.
    public let size: Double
}

/// What the user should know about a model with random parameters. Docs/Maths.md, section 5, *Limits*.
public enum RandomParameterWarning: Hashable, Sendable, Codable {
    /// How many units a model with more than five random coefficients needs for each parameter of their spread. A rough guide from simulations.
    public static let unitsPerSpread = 25
    /// Without a panel variable a random constant is hard to tell from the error of the row.
    case weakConstant
    /// Multinomial model without a panel variable: the spreads are uncertain, also in large samples.
    case weakSpreads
    /// Without a panel variable, the random coefficient of a two-valued variable only changes the variance of some rows.
    case twoValues(String)
    /// The variable changes within only a few units of the panel.
    case rarelyVaries(String, units: Int)
    /// The spread is so small that the coefficient could as well be fixed.
    case tinySpread(String)
    /// The data hardly determine the spread.
    case looseSpread(String)
    /// The likelihood of some units rests on very few draws, and different starting values lead to different results.
    case severalPeaks
    /// Zero-inflated models with random intercepts: different starting values lead to different maxima.
    case severalMaxima
    /// So few draws carry the likelihood of these units, the least of them `fewest`, that the standard errors can be too small; (103).
    case fewDraws(units: Int, fewest: Int)
    /// Without a panel variable, correlations rest only on how the spread of the outcome changes with the variables.
    case weakCorrelations
    /// Solutions that fit almost equally well have very different correlations of these two coefficients, from the first number to the second.
    case severalCorrelations(String, String, Double, Double)
    /// These two coefficients are almost perfectly correlated.
    case nearlyPerfect(String, String)
    /// The information matrix is nearly singular, so no standard errors are given.
    case noStandardErrors(String)
    /// More than five random coefficients, but fewer than 25 units for each parameter of their spread.
    case fewUnits(units: Int, spreads: Int)
    /// Many more draws give clearly different standard errors for these.
    case uncertainErrors([String])
    /// Linear regression without a panel variable: an error that grows with the variable would look the same.
    case likeUnequalErrors(String)
    /// Linear regression: so few panel units that the spreads tend to come out too small.
    case fewPanelUnits(Int)
    /// The expected count is infinite for some rows.
    case noExpectedCount(String)
}

extension ModelFamily {
    /// The error of a row is normal, so that a normal random constant cannot be told apart from it.
    public var hasNormalError: Bool { self == .probit || self == .orderedProbit || self == .logNormal || self == .linear }
    /// A random constant without a panel variable is hard to tell apart from the variation the model has already.
    public var absorbsRandomConstant: Bool { self != .poisson && self != .zeroInflatedPoisson && self != .exponential }
}
