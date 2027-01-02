import Foundation
import OASCore

/// Why a distribution has no fit to some values.
public enum DistributionProblem: LocalizedError, Equatable, Sendable {
    case tooFewValues(needed: Int), constant
    case needsPositive, needsNonNegative, needsUnitInterval, needsWholeNumbers, needsCountsFromOne
    /// The likelihood keeps rising towards a simpler distribution.
    case noFiniteMaximum
    case notConverged

    public var errorDescription: String? {
        switch self {
        case .tooFewValues(let n): "Needs at least \(n) values."
        case .constant: "Every value is the same."
        case .needsPositive: "Needs values above 0."
        case .needsNonNegative: "Needs values of 0 or more."
        case .needsUnitInterval: "Needs values between 0 and 1, without 0 and 1 themselves."
        case .needsWholeNumbers: "Needs whole numbers of 0 or more."
        case .needsCountsFromOne: "Needs whole numbers of 1 or more."
        case .noFiniteMaximum: "No best fit: the fit keeps improving as a parameter moves towards its limit, where this becomes a simpler distribution."
        case .notConverged: "The search for the best fit did not finish."
        }
    }
}

/// One distribution with its maximum likelihood estimates. Docs/Maths.md, section 37.
public struct FittedDistribution: Identifiable, Sendable {
    public struct Estimate: Sendable {
        public let role: DistributionKind.Role
        public let symbol: String
        public let value: Double
        /// Nil where the usual theory does not apply.
        public let standardError: Double?
        /// The 95% interval.
        public let lower: Double?, upper: Double?
    }

    public struct ChiSquared: Sendable, Equatable {
        public let statistic: Double
        public let cells: Int
        /// Nil if there are too few cells for a test.
        public let df: Int?, p: Double?
    }

    /// How far the distribution lies from the values of a sample.
    public struct Distances: Sendable, Equatable {
        public let kolmogorovSmirnov: Double, cramerVonMises: Double
        /// Nil if an end of the distribution lies on a value, where it is infinite.
        public let andersonDarling: Double?
    }

    public let kind: DistributionKind
    public let estimates: [Estimate]
    public let count: Int
    public let logLikelihood: Double
    /// Nil for counts.
    public let distances: Distances?
    /// Nil for measurements.
    public let chiSquared: ChiSquared?

    public var id: DistributionKind { kind }
    public var parameters: [Double] { estimates.map(\.value) }
    public var aic: Double { 2 * Double(estimates.count) - 2 * logLikelihood }
    public var bic: Double { log(Double(count)) * Double(estimates.count) - 2 * logLikelihood }
    /// AIC with the correction for small samples (Hurvich & Tsai 1989).
    public var aicc: Double {
        let k = Double(estimates.count)
        return aic + 2 * k * (k + 1) / (Double(count) - k - 1)
    }

    /// The density, or the probability of a count.
    public func density(_ x: [Double]) -> [Double] {
        let f = kind.logDensity(parameters), isPositive = kind.support == .positive, isUnit = kind.support == .unit, first = kind.isCount ? kind.firstCount(parameters) : 0
        return x.map { x in
            if isPositive, x < 0 || (x == 0 && !kind.allowsZero) { return 0 }
            if isUnit, x <= 0 || x >= 1 { return 0 }
            if kind.isCount, x < first || x != x.rounded() { return 0 }
            return exp(f(x))
        }
    }
    /// P(X ≤ x)
    public func cumulative(_ x: [Double]) -> [Double] { let f = kind.tails(parameters); return x.map { f($0).lower } }
    /// The values below which these shares lie. For measurements only.
    public func quantiles(_ shares: [Double]) -> [Double] { kind.isCount ? [] : shares.map(kind.quantile(parameters)) }

    /// Values must be finite.
    public init(_ kind: DistributionKind, _ values: [Double], isCancelled: @escaping @Sendable () -> Bool = { false }) throws {
        try self.init(kind, DistributionSample(values), isCancelled: isCancelled)
    }

    init(_ kind: DistributionKind, _ sample: DistributionSample, isCancelled: @escaping @Sendable () -> Bool = { false }) throws {
        try sample.check(kind)
        let solution = try DistributionSearch.solve(kind, sample, isCancelled: isCancelled)
        self.kind = kind
        count = sample.count
        logLikelihood = solution.logLikelihood
        estimates = zip(kind.parameters, solution.parameters).enumerated().map { i, item in
            let (parameter, value) = item, domain = parameter.domain, error = solution.standardErrors[i]
            // The interval is symmetric on the scale of the search, and so stays within the possible values.
            let reach = error.map { Distributions.normalQuantile(0.975) * $0 / domain.slope(value) }, t = domain.search(value)
            return Estimate(role: parameter.role, symbol: parameter.symbol, value: value, standardError: error,
                            lower: reach.map { domain.value(t - $0) }, upper: reach.map { domain.value(t + $0) })
        }
        distances = kind.isCount ? nil : Self.distances(sample.sorted, kind.tails(solution.parameters))
        chiSquared = kind.isCount ? Self.chiSquared(kind, solution.parameters, sample) : nil
    }

    /// The statistics of Kolmogorov and Smirnov, Cramér and von Mises, and Anderson and Darling (Stephens 1974).
    static func distances(_ sorted: [Double], _ tails: (Double) -> (lower: Double, upper: Double)) -> Distances {
        let n = Double(sorted.count), t = sorted.map(tails)
        var ks = 0.0, cvm = 1 / (12 * n), ad = 0.0
        for i in sorted.indices {
            let f = t[i].lower, k = Double(i)
            ks = max(ks, (k + 1) / n - f, f - k / n)
            let d = f - (2 * k + 1) / (2 * n)
            cvm += d * d
            ad += (2 * k + 1) * (log(f) + log(t[sorted.count - 1 - i].upper))
        }
        ad = -n - ad / n
        return Distances(kolmogorovSmirnov: ks, cramerVonMises: cvm, andersonDarling: ad.isFinite ? ad : nil)
    }

    /// Pearson's test. Neighbouring counts are put together until at least 5 rows are expected in every cell.
    private static func chiSquared(_ kind: DistributionKind, _ p: [Double], _ sample: DistributionSample) -> ChiSquared {
        let density = kind.logDensity(p), n = Double(sample.count)
        let observed = Dictionary(uniqueKeysWithValues: zip(sample.distinct, sample.weights))
        var statistic = 0.0, cells = 0, rest = n, left = n, e = 0.0, o = 0.0, k = kind.firstCount(p)
        func close() { statistic += (o - e) * (o - e) / e; cells += 1; (e, o) = (0, 0) }
        while true {
            let expected = n * exp(density(k))
            e += expected
            rest -= expected
            o += observed[k] ?? 0
            left -= observed[k] ?? 0
            k += 1
            if rest < 5 || k > 1e6 { e += rest; o += left; close(); break }
            if e >= 5 { close() }
        }
        let df = cells - 1 - p.count
        return ChiSquared(statistic: statistic, cells: cells, df: df > 0 ? df : nil, p: df > 0 ? Distributions.chiSquaredUpperP(statistic, df: Double(df)) : nil)
    }
}

/// The values of a sample with the summaries that searches start from.
struct DistributionSample: Sendable {
    static let fewest = 10
    let sorted: [Double]
    /// The different values, and how often each appears.
    let distinct: [Double], weights: [Double]
    let mean: Double, deviation: Double, skewness: Double

    var count: Int { sorted.count }
    var low: Double { sorted.first ?? .nan }
    var high: Double { sorted.last ?? .nan }

    init(_ values: [Double]) {
        sorted = values.sorted()
        var distinct: [Double] = [], weights: [Double] = []
        for x in sorted { if x == distinct.last { weights[weights.count - 1] += 1 } else { distinct.append(x); weights.append(1) } }
        (self.distinct, self.weights) = (distinct, weights)
        let n = Double(max(1, sorted.count)), mean = sorted.reduce(0, +) / n
        var two = 0.0, three = 0.0
        for x in sorted { let d = x - mean; two += d * d; three += d * d * d }
        self.mean = mean
        deviation = (two / n).squareRoot()
        skewness = two > 0 ? three / n / pow(two / n, 1.5) : 0
    }

    func average(_ f: (Double) -> Double) -> Double { zip(distinct, weights).reduce(0) { $0 + $1.1 * f($1.0) } / Double(count) }
    func quantile(_ p: Double) -> Double {
        let h = p * Double(count - 1), i = Int(h)
        return sorted[i] + (h - Double(i)) * (sorted[min(i + 1, count - 1)] - sorted[i])
    }

    /// Throws if the values cannot come from this distribution.
    func check(_ kind: DistributionKind) throws {
        guard count >= Self.fewest else { throw DistributionProblem.tooFewValues(needed: Self.fewest) }
        guard high > low else { throw DistributionProblem.constant }
        switch kind.support {
        case .real: break
        case .positive:
            if low < 0 { throw kind.allowsZero ? DistributionProblem.needsNonNegative : .needsPositive }
            if low == 0, !kind.allowsZero { throw DistributionProblem.needsPositive }
        case .unit: if low <= 0 || high >= 1 { throw DistributionProblem.needsUnitInterval }
        case .counts:
            guard low >= 0, high < 1e9, distinct.allSatisfy({ $0 == $0.rounded() }) else { throw DistributionProblem.needsWholeNumbers }
            if low < 1, !kind.allowsZero { throw DistributionProblem.needsCountsFromOne }
        }
    }
}

/// Maximum likelihood for every distribution.
enum DistributionSearch {
    struct Solution {
        var parameters: [Double]
        var logLikelihood: Double
        var standardErrors: [Double?]
    }

    /// The log-likelihood on the scale of the search, with exact derivatives.
    private final class Likelihood: Objective {
        let kind: DistributionKind, sample: DistributionSample, domains: [DistributionKind.Domain]
        private var last: (x: [Double], jet: Jet)?
        init(_ kind: DistributionKind, _ sample: DistributionSample) { (self.kind, self.sample, domains) = (kind, sample, kind.parameters.map(\.domain)) }

        var parameterCount: Int { domains.count }
        func natural(_ x: [Double]) -> [Double] { zip(domains, x).map { $0.value($1) } }
        func value(at x: [Double]) -> Double {
            let f = kind.logDensity(natural(x))
            var sum = 0.0
            for i in sample.distinct.indices { sum += sample.weights[i] * f(sample.distinct[i]) }
            return sum
        }
        private func jet(_ x: [Double]) -> Jet {
            if let last, last.x == x { return last.jet }
            let p = x.indices.map { domains[$0].value(Jet.variable(x[$0], $0)) }, f = kind.logDensity(p)
            var sum = Jet.constant(0)
            for i in sample.distinct.indices { sum = sum + f(sample.distinct[i]) * sample.weights[i] }
            last = (x, sum)
            return sum
        }
        func gradient(at x: [Double]) -> [Double] { let g = jet(x).gradient; return x.indices.map { g[$0] } }
        func hessian(at x: [Double]) -> Matrix { jet(x).hessian(x.count) }
    }

    static func solve(_ kind: DistributionKind, _ sample: DistributionSample, isCancelled: @escaping @Sendable () -> Bool) throws -> Solution {
        if let exact = try exact(kind, sample) { return exact }
        let likelihood = Likelihood(kind, sample), optimizer = Optimizer(isCancelled: isCancelled)
        var best: OptimizationResult?, highest = -Double.infinity
        for start in starts(kind, sample) {
            let x = zip(likelihood.domains, start).map { $0.search($1) }
            guard x.allSatisfy(\.isFinite) else { continue }
            let result = optimizer.maximize(likelihood, from: x)
            if result.status == .cancelled || isCancelled() { throw CancellationError() }
            guard result.value.isFinite else { continue }
            highest = max(highest, result.value)
            if result.converged, !isAtLimit(kind, likelihood.natural(result.parameters)), result.value > best?.value ?? -.infinity { best = result }
        }
        // A climb that got higher without an end shows that the peak found is not the best fit.
        guard let best, best.value >= highest - 1e-6 else { throw highest.isFinite ? DistributionProblem.noFiniteMaximum : .notConverged }
        guard let covariance = try? best.covariance() else { throw DistributionProblem.noFiniteMaximum }
        let p = likelihood.natural(best.parameters)
        // Below −1/2 the end of these distributions is estimated too fast for the usual theory (Smith 1985).
        let isRegular = !(kind == .generalizedExtremeValue && p[2] <= -0.5) && !(kind == .generalizedPareto && p[0] <= -0.5)
        return Solution(parameters: p, logLikelihood: best.value, standardErrors: p.indices.map { i in
            isRegular ? covariance[i, i].squareRoot() * abs(likelihood.domains[i].slope(p[i])) : nil
        })
    }

    /// The parameters for a simulated sample, from a climb that starts at the true ones. Only the distribution itself matters there,
    /// so a climb towards a limit counts with the last point it reached.
    static func refit(_ kind: DistributionKind, _ sample: DistributionSample, from truth: [Double]) -> [Double]? {
        if kind.isIrregular { return try? exact(kind, sample)?.parameters }
        let likelihood = Likelihood(kind, sample), optimizer = Optimizer(maxIterations: 60, tolerance: 1e-7)
        let result = optimizer.maximize(likelihood, from: zip(likelihood.domains, truth).map { $0.search($1) })
        let p = likelihood.natural(result.parameters)
        return result.status != .invalidStart && p.allSatisfy(\.isFinite) ? p : nil
    }

    /// Whether the parameters are so extreme that the distribution is the same as a simpler one for all purposes.
    private static func isAtLimit(_ kind: DistributionKind, _ p: [Double]) -> Bool {
        func isExtreme(_ x: Double) -> Bool { x > 1e4 || x < 1e-4 }
        return switch kind {
        case .studentT, .generalizedLogistic: isExtreme(p[2])
        case .skewNormal: abs(p[2]) > 1e4
        case .johnsonSU: p[3] > 1e3 || abs(p[2]) > 1e3
        case .exponentiallyModifiedNormal: p[2] / p[1] < 1e-2 || p[2] / p[1] > 1e4
        case .burr, .dagum, .pearsonVI: isExtreme(p[0]) || isExtreme(p[1])
        case .generalizedGamma, .exponentiatedWeibull: isExtreme(p[0]) || isExtreme(p[1])
        case .gompertz: p[0] > 1e4
        case .foldedNormal: p[0] / p[1] < 1e-3
        case .negativeBinomial: p[0] > 1e5
        case .zeroInflatedPoisson: p[1] < 1e-6
        case .zeroInflatedNegativeBinomial: p[0] > 1e5 || p[2] < 1e-6
        case .generalizedExtremeValue: p[2] <= -1
        case .generalizedPareto: p[0] <= -1
        default: false
        }
    }

    /// Estimates with a formula, for the distributions whose likelihood has a kink or ends at a value.
    private static func exact(_ kind: DistributionKind, _ s: DistributionSample) throws -> Solution? {
        let n = Double(s.count)
        func solution(_ p: [Double], _ errors: [Double?]) -> Solution {
            let f = kind.logDensity(p)
            return Solution(parameters: p, logLikelihood: n * s.average(f), standardErrors: errors)
        }
        switch kind {
        case .uniform, .discreteUniform: return solution([s.low, s.high], [nil, nil])
        case .laplace:
            let m = s.quantile(0.5), b = s.average { abs($0 - m) }, e = b / n.squareRoot()
            return solution([m, b], [e, e])
        case .pareto:
            let low = s.low, a = 1 / s.average { log($0 / low) }
            return solution([low, a], [nil, a / n.squareRoot()])
        case .asymmetricLaplace:
            // Kotz, Kozubowski & Podgórski (2001): the location is the value with the smallest √above + √below.
            var best = (Double.infinity, 0.0, 0.0, 0.0), below = 0.0, above = s.mean - s.low, seen = 0.0
            for i in s.distinct.indices {
                if i > 0 {
                    let gap = s.distinct[i] - s.distinct[i - 1]
                    below += gap * seen / n
                    above -= gap * (n - seen) / n
                }
                seen += s.weights[i]
                let size = max(0, above).squareRoot() + below.squareRoot()
                if size < best.0 { best = (size, s.distinct[i], i == s.distinct.count - 1 ? 0 : above, below) }
            }
            guard best.2 > 0, best.3 > 0 else { throw DistributionProblem.noFiniteMaximum }
            let k = pow(best.3 / best.2, 0.25)
            return solution([best.1, k * best.2 + best.3 / k, k], [nil, nil, nil])
        case .binomial:
            // Without less variation than a Poisson distribution the number of trials has no best value.
            guard s.deviation * s.deviation < s.mean else { throw DistributionProblem.noFiniteMaximum }
            func at(_ trials: Double) -> Solution {
                let p = s.mean / trials
                return solution([trials, p], [nil, (p * (1 - p) / (n * trials)).squareRoot()])
            }
            var trials = max(s.high, 1), best = at(trials)
            if s.mean == trials { throw DistributionProblem.constant }
            while trials < 1e5 {
                let next = at(trials + 1)
                guard next.logLikelihood > best.logLikelihood else { return best }
                (trials, best) = (trials + 1, next)
            }
            throw DistributionProblem.noFiniteMaximum
        default: return nil
        }
    }

    // MARK: Where the searches start

    private static func starts(_ kind: DistributionKind, _ s: DistributionSample) -> [[Double]] {
        let m = s.mean, d = s.deviation, euler = 0.5772156649, middle = s.quantile(0.5), g = s.skewness, side = g < 0 ? -1.0 : 1.0
        let spread = max(s.quantile(0.75) - s.quantile(0.25), d / 10)
        switch kind {
        case .normal: return [[m, d]]
        case .studentT: return [[middle, spread / 1.4, 4], [m, d * 0.9, 12], [middle, spread / 2, 1.2]]
        case .logistic: return [[m, d * 0.55]]
        case .cauchy: return [[middle, spread / 2]]
        case .gumbelMaximum: return [[m - euler * d * 0.78, d * 0.78]]
        case .gumbelMinimum: return [[m + euler * d * 0.78, d * 0.78]]
        case .generalizedExtremeValue: return [0.1, -0.2, 0.5].map { [m - 0.45 * d, d * 0.78, $0] }
        case .skewNormal:
            let a = pow(abs(g), 2.0 / 3), c = min(0.98, (Double.pi / 2 * a / (a + pow((4 - Double.pi) / 2, 2.0 / 3))).squareRoot())
            func start(_ c: Double) -> [Double] {
                let w = d / (1 - 2 * c * c / .pi).squareRoot()
                return [m - side * w * c * (2 / Double.pi).squareRoot(), w, side * c / (1 - c * c).squareRoot()]
            }
            return [start(max(c, 0.3)), start(0.9), start(0.6).enumerated().map { $0 == 2 ? -$1 : $0 == 0 ? 2 * m - $1 : $1 }]
        case .johnsonSU: return [[middle, spread, 0, 1.5], [middle, spread, -side, 1.5], [m, 2 * d, 0, 2.5]]
        case .hyperbolicSecant: return [[m, d * 0.64]]
        case .exponentiallyModifiedNormal:
            return [pow(max(abs(g), 0.1) / 2, 1.0 / 3), 0.5, 0.9].map { share in
                let t = min(share, 0.95) * d
                return [m - t, (d * d - t * t).squareRoot(), t]
            }
        case .generalizedLogistic: return [1, 4, 0.4].map { [m - d * 0.55 * log($0), d * 0.55, $0] }

        case .halfNormal: return [[s.average { $0 * $0 }.squareRoot()]]
        case .exponential: return [[m]]
        case .rayleigh: return [[(s.average { $0 * $0 } / 2).squareRoot()]]
        case .maxwell: return [[(s.average { $0 * $0 } / 3).squareRoot()]]
        case .halfCauchy: return [[max(middle, m / 100)]]
        case .halfLogistic: return [[m / 1.386]]
        case .gompertz: return [[0.1, m / 2], [1, 2 * m], [0.01, m / 5]]
        case .generalizedPareto:
            let x = min(0.4, max(-0.4, 0.5 * (1 - m * m / (d * d))))
            return [[x, m * (1 - x)], [0.3, 0.7 * m], [0.9, 0.3 * m]]
        case .foldedNormal: return [[m, d], [m / 2, s.average { $0 * $0 }.squareRoot()]]
        case .chiSquared: return [[m]]

        case .beta, .kumaraswamy:
            let t = max(0.1, m * (1 - m) / (d * d) - 1)
            return [[m * t, (1 - m) * t], [1, 1]]
        case .logitNormal:
            let l = s.average { log($0) - log1p(-$0) }
            return [[l, s.average { let e = log($0) - log1p(-$0) - l; return e * e }.squareRoot()]]

        case .poisson: return [[m]]
        case .negativeBinomial: return [[d * d > m ? m * m / (d * d - m) : 20, m], [1, m]]
        case .geometric: return [[1 / (1 + m)]]
        case .zeroInflatedPoisson, .zeroInflatedNegativeBinomial:
            let zeros = s.low == 0 ? s.weights[0] / Double(s.count) : 0
            return [0.9, 0.5, 0.1].map { part in
                let q = max(0.01, min(0.95, zeros * part)), count = m / (1 - q)
                return kind == .zeroInflatedPoisson ? [count, q] : [part > 0.3 ? 3 : 1, count, q]
            }
        case .logarithmic: return [[0.5], [0.95]]
        case .zeta: return [[1 + 1 / s.average { log($0 + 0.5) }]]
        case .yuleSimon: return [[m / (m - 1)], [1]]
        case .zeroTruncatedPoisson: return [[m]]
        case .uniform, .discreteUniform, .laplace, .pareto, .asymmetricLaplace, .binomial: return []
        default: return positiveStarts(kind, s)
        }
    }

    /// Starts from the mean and the spread of the logarithms.
    private static func positiveStarts(_ kind: DistributionKind, _ s: DistributionSample) -> [[Double]] {
        let m = s.mean, l = s.average(log), e = max(1e-9, s.average { let t = log($0) - l; return t * t }.squareRoot()), euler = 0.5772156649
        let inverse = s.average { 1 / $0 }, square = s.average { $0 * $0 }
        /// The shape of a gamma distribution whose log mean lies `gap` above its mean log (Minka 2002).
        func gamma(_ gap: Double) -> Double { let g = max(gap, 1e-12); return (3 - g + ((g - 3) * (g - 3) + 24 * g).squareRoot()) / (12 * g) }
        let k = gamma(log(m) - l), w = 1.28 / e, t = exp(l + euler / w), c = 1.8 / e, center = exp(l)
        switch kind {
        case .gamma: return [[k, m / k]]
        case .weibull: return [[w, t]]
        case .lognormal: return [[l, e]]
        case .logLogistic: return [[c, center]]
        case .inverseGaussian: return [[m, 1 / max(inverse - 1 / m, 1e-12)]]
        case .burr: return [[c, 1, center], [w, 5, t * pow(5, 1 / w)], [1.5 * c, 0.4, center * 0.7]]
        case .dagum: return [[c, 1, center], [w, 5, exp(l - euler / w) * pow(5, -1 / w)], [1.5 * c, 0.4, center * 1.4]]
        case .generalizedGamma: return [[1, w, t], [4, w / 2, t * pow(4, -2 / w)], [0.4, 1.7 * w, t * 1.5]]
        case .inverseGamma: let k = gamma(log(inverse) + l); return [[k, k / inverse]]
        case .frechet: return [[w, exp(l - euler / w)]]
        case .nakagami: return [[gamma(log(square) - 2 * l), square.squareRoot()]]
        case .birnbaumSaunders: return [[max(1e-6, 2 * ((m * inverse).squareRoot() - 1)).squareRoot(), (m / inverse).squareRoot()]]
        case .exponentiatedWeibull: return [[1, w, t], [4, w / 2, t * 0.4], [0.4, 1.7 * w, t * 1.3]]
        case .levy: return [[1 / inverse]]
        case .pearsonVI: return [[k + 1, 6, 6 * m / (k + 1)], [2, 2, center], [k + 1, 40, 40 * m / (k + 1)]]
        default: return []
        }
    }
}

extension FittedDistribution {
    /// Values drawn from a fitted distribution of measurements, for simulation studies.
    package func draws(_ count: Int, seed: UInt64) -> [Double] {
        var random = DistributionRandom(seed: seed)
        let p = parameters
        return (0..<count).map { _ in kind.draw(p, &random) }
    }
}
