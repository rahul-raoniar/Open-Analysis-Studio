import Foundation
import OASCore

/// Counts whose mean depends on earlier counts and earlier means (Ferland, Latour & Oraichi 2006; Fokianos & Tjøstheim 2011).
public struct CountForm: Equatable, Hashable, Sendable, Codable {
    /// Earlier counts and earlier means.
    public var counts = 1, means = 1
    /// The logarithm of the mean instead of the mean itself.
    public var isLog = true
    /// Counts that vary more than the Poisson distribution allows.
    public var isNegativeBinomial = true
    public init(counts: Int = 1, means: Int = 1, isLog: Bool = true, isNegativeBinomial: Bool = true) {
        (self.counts, self.means, self.isLog, self.isNegativeBinomial) = (counts, means, isLog, isNegativeBinomial)
    }
    public var name: String { (isLog ? "Log-linear " : "") + "INGARCH(\(counts), \(means)), " + (isNegativeBinomial ? "negative binomial" : "Poisson") }
    func count(_ predictors: Int) -> Int { 1 + counts + means + predictors + (isNegativeBinomial ? 1 : 0) }
}

struct CountFit {
    /// The means, held between these limits in simulated futures.
    private static let range = 1e-6...1e8

    /// Before the series every count and every mean is the mean of the series.
    private static func run(_ f: CountForm, _ y: [Double], _ x: [[Double]], _ p: [Dual]) -> [Dual]? {
        let middle = y.reduce(0, +) / Double(y.count), g = f.isLog ? y.map { log($0 + 1) } : y
        let firstCount = f.isLog ? log(middle + 1) : middle, firstMean = Dual(f.isLog ? log(middle) : middle)
        var s: [Dual] = []
        s.reserveCapacity(y.count)
        for t in y.indices {
            var v = p[0]
            for k in 0..<f.counts { v += (t - 1 - k >= 0 ? g[t - 1 - k] : firstCount) * p[1 + k] }
            for l in 0..<f.means { v += p[1 + f.counts + l] * (t - 1 - l >= 0 ? s[t - 1 - l] : firstMean) }
            for (j, c) in x.enumerated() { v += c[t] * p[1 + f.counts + f.means + j] }
            guard v.v.isFinite, f.isLog ? abs(v.v) < 50 : v.v > 0 else { return nil }
            s.append(v)
        }
        return s
    }

    private static func logLikelihood(_ f: CountForm, _ y: [Double], _ x: [[Double]], _ p: [Dual]) -> Dual? {
        guard let s = run(f, y, x, p) else { return nil }
        var sum = Dual(0)
        if f.isNegativeBinomial {
            let last = p[p.count - 1]
            guard last.v < 14 else { return nil }
            let size = last.exponential, own = size.logGamma
            for t in y.indices {
                let mean = f.isLog ? s[t].exponential : s[t], logMean = f.isLog ? s[t] : s[t].logarithm, both = (mean + size).logarithm
                sum += (y[t] + size).logGamma - own + size * (last - both) + y[t] * (logMean - both)
            }
        } else {
            for t in y.indices { sum += f.isLog ? y[t] * s[t] - s[t].exponential : y[t] * s[t].logarithm - s[t] }
        }
        return sum - y.reduce(0) { $0 + lgamma($1 + 1) }
    }

    let form: CountForm
    /// In the units of the predictors, with φ itself in the last place.
    private let parameters: [Double], errors: [Double], logLikelihood: Double, means: [Double], states: [Double]

    init(_ form: CountForm, _ data: SeriesData, method: Optimizer.Method, _ isCancelled: @escaping @Sendable () -> Bool) throws {
        let y = data.values, n = y.count, k = form.count(data.predictors.count)
        guard !data.usesLogarithm else { throw SeriesProblem("This model needs the counts themselves. Turn off “Use the logarithm”.") }
        guard y.allSatisfy({ $0 >= 0 && $0 == $0.rounded() && $0 < 1e7 }) else { throw SeriesProblem("This model needs counts: whole numbers from 0. “\(data.name)” has other values. Filling gaps along a straight line can also cause this.") }
        guard (1...8).contains(form.counts), (0...4).contains(form.means) else { throw SeriesProblem("The mean needs at least one earlier count.") }
        guard k <= 16 else { throw SeriesProblem("At most 16 parameters can be estimated. Choose fewer lags or predictors.") }
        guard n > 3 * k, n > 20 else { throw SeriesProblem("The series is too short for this model. It has \(n) values.") }
        let middle = y.reduce(0, +) / Double(n), spread = y.reduce(0) { $0 + ($1 - middle) * ($1 - middle) } / Double(n)
        guard spread > 0 else { throw SeriesProblem("The values of this series do not change.") }
        let sizes = data.predictors.map { x in (x.reduce(0) { $0 + $1 * $1 } / Double(n)).squareRoot() }
        let same = SeriesProblem("The predictors cannot be told apart from each other or from a constant. Leave one out.")
        guard sizes.allSatisfy({ $0 > 0 }) else { throw same }
        let x = zip(data.predictors, sizes).map { x, s in x.map { $0 / s } }
        if !x.isEmpty, (try? Tests.LeastSquares([[Double](repeating: 1, count: n)] + x, y)) == nil { throw same }
        let objective = DualObjective(k) { Self.logLikelihood(form, y, x, $0) }
        var starts: [[Double]] = []
        for (b, a) in form.means > 0 ? [(0.1, 0.2), (0.3, 0.4), (0.15, 0.75), (0.5, 0.2), (0.2, -0.3)] : [(0.1, 0), (0.3, 0), (0.6, 0)] {
            let level = form.isLog ? log(middle) * (1 - a) - b * log(middle + 1) : middle * (1 - a - b)
            starts.append([level] + [Double](repeating: b / Double(form.counts), count: form.counts) + [Double](repeating: a / Double(max(1, form.means)), count: form.means)
                          + [Double](repeating: 0, count: x.count) + (form.isNegativeBinomial ? [log(min(100, max(0.5, middle * middle / max(1e-3, spread - middle))))] : []))
        }
        guard let end = try objective.climb(starts, most: 5, method, isCancelled) else {
            throw SeriesProblem("The likelihood of this model has no clear highest point. " + (form.isNegativeBinomial ? "Usually the counts do not vary more than the Poisson distribution allows, or a term is not needed. Try Poisson or fewer terms." : "Try fewer terms, or the logarithm of the mean."))
        }
        var information = objective.hessian(at: end.parameters)
        for i in 0..<k { for j in 0..<k { information[i, j].negate() } }
        guard let covariance = try? LinearAlgebra.inversePositiveDefinite(information) else { throw SeriesProblem("The terms of this model cannot be told apart in this series. Try fewer terms.") }
        var p = end.parameters, unit = [Double](repeating: 1, count: k)
        for (j, s) in sizes.enumerated() { unit[1 + form.counts + form.means + j] = 1 / s }
        if form.isNegativeBinomial { p[k - 1] = exp(p[k - 1]); unit[k - 1] = p[k - 1] }
        for j in sizes.indices { p[1 + form.counts + form.means + j] /= sizes[j] }
        self.form = form
        parameters = p
        errors = (0..<k).map { covariance[$0, $0].squareRoot() * unit[$0] }
        logLikelihood = end.value
        states = Self.run(form, y, x, end.parameters.map { Dual($0) })!.map(\.v)
        means = form.isLog ? states.map { exp($0) } : states
    }

    /// The smallest count whose chance to be reached or stayed below is at least u.
    private static func quantile(_ u: Double, _ mean: Double, _ size: Double?) -> Double {
        if mean < 200 {
            var p = size.map { exp($0 * log($0 / ($0 + mean))) } ?? exp(-mean), sum = p, k = 0.0
            while sum < u, k < 1e5 {
                p *= (size.map { ($0 + k) * mean / ($0 + mean) } ?? mean) / (k + 1)
                k += 1
                sum += p
                if p < 1e-18, k > mean { break }
            }
            return k
        }
        func below(_ k: Double) -> Double { size.map { Distributions.betaLowerP($0 / ($0 + mean), a: $0, b: k + 1) } ?? Distributions.chiSquaredUpperP(2 * mean, df: 2 * (k + 1)) }
        var low = -1.0, high = (2 * mean).rounded()
        while below(high) < u { low = high; high *= 2 }
        while high - low > 1 { let m = ((low + high) / 2).rounded(.down); if below(m) >= u { high = m } else { low = m } }
        return high
    }

    func parts(_ data: SeriesData, _ horizon: Int) -> SeriesFit.Parts {
        let y = data.values, n = y.count, (p, q) = (form.counts, form.means), b = parameters, z95 = Distributions.normalQuantile(0.975)
        let names = ["Intercept"] + (0..<p).map { "Count, lag \($0 + 1)" } + (0..<q).map { form.isLog ? "Log mean, lag \($0 + 1)" : "Mean, lag \($0 + 1)" } + data.predictorNames + (form.isNegativeBinomial ? ["φ"] : [])
        let estimates = b.indices.map { i -> SeriesEstimate in
            if form.isNegativeBinomial, i == b.count - 1 { return .init(id: i, part: .dispersion, name: names[i], value: b[i], standardError: errors[i], lower: b[i] * exp(-z95 * errors[i] / b[i]), upper: b[i] * exp(z95 * errors[i] / b[i])) }
            return .init(id: i, part: .regression, name: names[i], value: b[i], standardError: errors[i], statistic: b[i] / errors[i], pValue: Distributions.normalTwoSidedP(b[i] / errors[i]), lower: b[i] - z95 * errors[i], upper: b[i] + z95 * errors[i])
        }
        let size = form.isNegativeBinomial ? b[b.count - 1] : nil
        func variance(_ m: Double) -> Double { m + (size.map { m * m / $0 } ?? 0) }
        let outside = (0..<horizon).map { h in data.predictors.indices.reduce(b[0]) { $0 + b[1 + p + q + $1] * data.predictor($1, at: n + h) } }
        /// The next state from the latest counts and states, the newest first.
        func next(_ h: Int, _ counts: [Double], _ states: [Double]) -> Double {
            var v = outside[h]
            for k in 0..<p { v += b[1 + k] * (form.isLog ? log(counts[k] + 1) : counts[k]) }
            for l in 0..<q { v += b[1 + p + l] * states[l] }
            return v
        }
        let counts = (0..<p).map { y[n - 1 - $0] }, past = (0..<q).map { states[n - 1 - $0] }
        var futures = [(counts: [Double], states: [Double])](repeating: (counts, past), count: SimulatedForecasts.paths)
        func shift(_ a: inout [Double], _ x: Double) { if !a.isEmpty { a.removeLast(); a.insert(x, at: 0) } }
        let simulated = SimulatedForecasts(horizon, areCounts: true) { h, i, random in
            let v = next(h, futures[i].counts, futures[i].states), mean = min(max(form.isLog ? exp(v) : v, Self.range.lowerBound), Self.range.upperBound), y = Self.quantile(random.uniform(), mean, size)
            shift(&futures[i].counts, y)
            shift(&futures[i].states, form.isLog ? log(mean) : mean)
            return y
        }
        var means = simulated.means
        // Without the logarithm the later means follow exactly, as if each count were its mean.
        var (c, s) = (counts, past)
        for h in 0..<horizon where h == 0 || !form.isLog {
            let v = next(h, c, s)
            means[h] = form.isLog ? exp(v) : v
            shift(&c, v); shift(&s, v)
        }
        let residuals = zip(y, self.means).map { ($0 - $1) / variance($1).squareRoot() }
        var parts = SeriesFit.Parts(model: .counts(form), name: form.name, estimates: estimates, logLikelihood: logLikelihood, parameterCount: b.count, observations: n, variance: zip(y, self.means).reduce(0) { $0 + ($1.0 - $1.1) * ($1.0 - $1.1) } / Double(n),
                                    fitted: self.means, residuals: residuals, forecasts: means.map { ($0, 0) }, fittedLags: p + q, season: 1)
        parts.limits = simulated.limits
        let memory = b[1..<(1 + p + q)].reduce(0, +)
        parts.figures = [.init(kind: .memory, value: memory), .init(kind: .dispersion, value: residuals.reduce(0) { $0 + $1 * $1 } / Double(n - b.count))]
        if memory >= 1 { parts.warnings.append(.countsNeverSettle) }
        return parts
    }
}
