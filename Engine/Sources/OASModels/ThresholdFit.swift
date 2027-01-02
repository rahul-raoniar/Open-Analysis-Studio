import Foundation
import OASCore

/// An autoregression with other coefficients when an earlier value was above a threshold (Tong 1990).
public struct ThresholdForm: Equatable, Hashable, Sendable, Codable {
    public var lags = 1
    /// How many steps back the value is that decides. Nil finds it among the lags.
    public var delay: Int?
    public init(lags: Int = 1, delay: Int? = nil) { (self.lags, self.delay) = (lags, delay) }
    public var name: String { "Threshold AR(\(lags)), 2 regimes" }
}

/// By least squares over all thresholds that leave enough values on both sides.
struct ThresholdFit {
    static let replicates = 1000
    /// Values in the order of the one that decides, with sums of products up to each place where the series may be split.
    private struct Split: Sendable {
        let delay: Int, order: [Int]
        /// Numbers of values below, and the inverses of the products on both sides.
        let places: [Int], below: [Matrix], above: [Matrix]
    }

    let form: ThresholdForm
    private let delay: Int, threshold: Double, low: Double, high: Double, lowerShare: Double, statistic: Double, chance: Double, plain: Double
    /// The intercept and the lags of both regimes, in the units of the series.
    private let coefficients: [[Double]], errorsOf: [[Double]]
    private let sum: Double, fitted: [Double], errors: [Double]

    init(_ form: ThresholdForm, _ data: SeriesData, _ isCancelled: @escaping @Sendable () -> Bool) throws {
        let p = form.lags, delays = form.delay.map { [$0] } ?? Array(1...max(1, p)), skip = max(p, delays.max()!)
        guard p >= 1, p <= 12, delays.allSatisfy({ (1...12).contains($0) }) else { throw SeriesProblem("Choose 1 to 12 lags, and a delay from 1 to 12.") }
        let y = data.values, n = y.count - skip, k = p + 1
        guard n >= 6 * k, n >= 30 else { throw SeriesProblem("The series is too short for this model. It has \(data.count) values, and each regime needs enough of them.") }
        let mean = y.reduce(0, +) / Double(y.count), scale = (y.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Double(y.count)).squareRoot()
        guard scale > 1e-12 * max(1, abs(mean)) else { throw SeriesProblem("The values of this series do not change.") }
        let all = y.map { ($0 - mean) / scale }, z = Array(all[skip...])
        // Each row after the other.
        let rows: [Double] = (skip..<y.count).flatMap { t -> [Double] in [1.0] + (1...p).map { (l: Int) -> Double in all[t - l] } }
        @Sendable func products(_ v: [Double], _ order: [Int], _ places: [Int]) -> [[Double]] {
            var s = [Double](repeating: 0, count: k), out: [[Double]] = [], next = 0
            for (i, t) in order.enumerated() {
                while next < places.count, places[next] == i { out.append(s); next += 1 }
                for a in 0..<k { s[a] += rows[t * k + a] * v[t] }
            }
            return out + [s]
        }
        @Sendable func quadratic(_ m: Matrix, _ b: [Double]) -> Double {
            var s = 0.0
            for i in 0..<k { for j in 0..<k { s += b[i] * m[i, j] * b[j] } }
            return s
        }
        let least = max(Int((0.15 * Double(n)).rounded(.up)), k + 1)
        var whole = Matrix(rows: k, columns: k)
        for t in 0..<n { for a in 0..<k { for b in 0..<k { whole[a, b] += rows[t * k + a] * rows[t * k + b] } } }
        guard let wholeInverse = try? LinearAlgebra.inversePositiveDefinite(whole) else { throw SeriesProblem("The earlier values of this series are exact combinations of each other, so this model cannot be estimated.") }
        let total = whole
        let splits = delays.map { d -> Split in
            let order = (0..<n).sorted { (all[skip + $0 - d], $0) < (all[skip + $1 - d], $1) }
            var places: [Int] = [], below: [Matrix] = [], above: [Matrix] = [], s = Matrix(rows: k, columns: k)
            for i in 0..<n {
                // Equal values stay on one side.
                if i >= least, n - i >= least, all[skip + order[i] - d] > all[skip + order[i - 1] - d] {
                    var rest = total
                    for a in 0..<k { for b in 0..<k { rest[a, b] -= s[a, b] } }
                    if let u = try? LinearAlgebra.inversePositiveDefinite(s), let v = try? LinearAlgebra.inversePositiveDefinite(rest) { places.append(i); below.append(u); above.append(v) }
                }
                let t = order[i]
                for a in 0..<k { for b in 0..<k { s[a, b] += rows[t * k + a] * rows[t * k + b] } }
            }
            return Split(delay: d, order: order, places: places, below: below, above: above)
        }
        /// The sum of squares without a threshold, and that of every split.
        @Sendable func squares(_ v: [Double]) -> (plain: Double, splits: [[Double]]) {
            let own = v.reduce(0) { $0 + $1 * $1 }
            var plain = own
            let list = splits.enumerated().map { i, s -> [Double] in
                let b = products(v, s.order, s.places), last = b[s.places.count]
                if i == 0 { plain = own - quadratic(wholeInverse, last) }
                return s.places.indices.map { j in own - quadratic(s.below[j], b[j]) - quadratic(s.above[j], zip(last, b[j]).map { $0 - $1 }) }
            }
            return (plain, list)
        }
        let found = squares(z), size = Double(n)
        let places: [(Int, Int)] = splits.indices.flatMap { i in found.splits[i].indices.map { (i, $0) } }
        guard let best = places.min(by: { a, b in found.splits[a.0][a.1] < found.splits[b.0][b.1] }) else {
            throw SeriesProblem("No threshold leaves enough different values on both sides. This series takes too few different values for the model.")
        }
        let split = splits[best.0], rest = found.splits[best.0][best.1]
        guard rest > 1e-12 * size else { throw SeriesProblem("The model fits the series exactly, so nothing can be said about errors.") }
        func value(_ j: Int) -> Double { y[skip + split.order[split.places[j] - 1] - split.delay] }
        self.form = form
        (delay, threshold, lowerShare) = (split.delay, value(best.1), Double(split.places[best.1]) / size)
        // Hansen (2000): all thresholds whose likelihood ratio stays below its 95% limit.
        let limit = -2 * log(1 - 0.95.squareRoot()), near = split.places.indices.filter { size * (found.splits[best.0][$0] - rest) / rest <= limit }
        (low, high) = (value(near.first!), value(near.last!))
        statistic = size * (found.plain - rest) / rest
        let plainLog: Double = log(2 * .pi * found.plain / size) + 1
        plain = SeriesFit.aicc(-size / 2 * plainLog - size * log(scale), k + 1, n)

        // Hansen (1996): the same statistic for noise on the same regressors, as large at each time as the error of a single equation there.
        // Without that, changing volatility would look like a threshold too often.
        let crossed = products(z, splits[0].order, [])[0]
        var line = [Double](repeating: 0, count: k)
        for i in 0..<k { for j in 0..<k { line[i] += wholeInverse[i, j] * crossed[j] } }
        let single = (0..<n).map { t in (0..<k).reduce(z[t]) { $0 - line[$1] * rows[t * k + $1] } }
        var random = SeriesRandom()
        let noise = (0..<Self.replicates).map { _ in single.map { $0 * random.normal() } }
        let higher = statistic
        let above = Parallel.map(Self.replicates, cost: n * k * delays.count * 4) { i -> Bool in
            if isCancelled() { return false }
            let s = squares(noise[i]), least = s.splits.joined().min()!
            return size * (s.plain - least) / least >= higher
        }
        if isCancelled() { throw CancellationError() }
        chance = Double(above.filter { $0 }.count) / Double(Self.replicates)

        let sums = products(z, split.order, split.places), lower = sums[best.1], upper = zip(sums[split.places.count], lower).map { $0 - $1 }
        let variance = rest / Double(n - 2 * k)
        var coefficients: [[Double]] = [], errorsOf: [[Double]] = []
        for (m, b) in [(split.below[best.1], lower), (split.above[best.1], upper)] {
            var c = [Double](repeating: 0, count: k)
            for i in 0..<k { for j in 0..<k { c[i] += m[i, j] * b[j] } }
            // Back to the units of the series. Only the intercept changes.
            let j = [scale] + [Double](repeating: -mean, count: p)
            let first = quadratic(m, j), slopes: Double = c.dropFirst().reduce(0, +)
            c[0] = mean * (1 - slopes) + scale * c[0]
            coefficients.append(c)
            errorsOf.append([(variance * first).squareRoot()] + (1..<k).map { (variance * m[$0, $0]).squareRoot() })
        }
        (self.coefficients, self.errorsOf) = (coefficients, errorsOf)
        let (delay, threshold) = (delay, threshold)
        fitted = (skip..<y.count).map { t in let c = coefficients[y[t - delay] <= threshold ? 0 : 1]; return (1...p).reduce(c[0]) { $0 + c[$1] * y[t - $1] } }
        errors = zip(y[skip...], fitted).map { $0 - $1 }
        sum = rest * scale * scale
    }

    func parts(_ data: SeriesData, _ horizon: Int) -> SeriesFit.Parts {
        let y = data.values, n = errors.count, k = form.lags + 1, df = Double(n - 2 * k), skip = y.count - n, z95 = Distributions.normalQuantile(0.975)
        var estimates: [SeriesEstimate] = []
        for g in 0..<2 {
            for i in 0..<k {
                let b = coefficients[g][i], se = errorsOf[g][i]
                estimates.append(.init(id: estimates.count, part: .regression, name: i == 0 ? "Intercept" : "Lag \(i)", value: b, standardError: se, statistic: b / se, pValue: Distributions.normalTwoSidedP(b / se),
                                       lower: b - z95 * se, upper: b + z95 * se, group: g == 0 ? "Regime 1" : "Regime 2"))
            }
        }
        let spread = (sum / df).squareRoot(), keep = max(form.lags, delay)
        // The latest value first.
        var past = [[Double]](repeating: (0..<keep).map { y[y.count - 1 - $0] }, count: SimulatedForecasts.paths)
        func next(_ v: [Double]) -> Double { let c = coefficients[v[delay - 1] <= threshold ? 0 : 1]; return (1..<k).reduce(c[0]) { $0 + c[$1] * v[$1 - 1] } }
        let first = next(past[0]), simulated = SimulatedForecasts(horizon) { _, i, random in
            let value = next(past[i]) + spread * random.normal()
            past[i].removeLast(); past[i].insert(value, at: 0)
            return value
        }
        var used = form
        used.delay = delay
        let blank = [Double?](repeating: nil, count: skip), variance = sum / Double(n)
        var parts = SeriesFit.Parts(model: .threshold(used), name: form.name, estimates: estimates, logLikelihood: -Double(n) / 2 * (log(2 * .pi * variance) + 1), parameterCount: 2 * k + 2, observations: n, variance: spread * spread,
                                    fitted: blank + fitted, residuals: blank + errors, forecasts: simulated.means.enumerated().map { ($0 == 0 ? first : $1, 0) }, fittedLags: form.lags, season: 1)
        parts.limits = simulated.limits
        parts.figures = [.init(kind: .threshold, value: threshold), .init(kind: .thresholdLow, value: low), .init(kind: .thresholdHigh, value: high), .init(kind: .delay, value: Double(delay)), .init(kind: .lowerShare, value: lowerShare), .init(kind: .plainAICc, value: plain)]
        parts.checks = [SeriesCheck(kind: .linearity(replicates: Self.replicates), statistic: statistic, pValue: chance)]
        return parts
    }
}
