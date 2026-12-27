import Foundation
import OASCore
import OASData

public struct TestProblem: LocalizedError, Equatable {
    public let message: String
    public var errorDescription: String? { message }
    init(_ message: String) { self.message = message }
}

public enum Alternative: CaseIterable, Sendable { case twoSided, less, greater }

/// What a hypothesis test reports.
public struct TestResult: Sendable {
    public enum Quantity: Sendable {
        case mean, meanDifference, median, proportion, proportionDifference, variance, varianceRatio, standardDeviation, rate, rateRatio
        case cohenD, rankBiserial, superiority, etaSquared, partialEtaSquared, omegaSquared, epsilonSquared, kendallW, cramerV, correctedCramerV, theilU, uncertaintyExplained
        case oddsRatio, relativeRisk, correlation, kappa, skewness, excessKurtosis, sphericity, cohenH, lags, slope, autocorrelation, changePoint
    }
    public struct Estimate: Sendable {
        public let quantity: Quantity, value: Double
        public var lower: Double?, upper: Double?
        /// The term of a two-way analysis that it belongs to.
        public var term = ""
    }
    /// A line of the table of tests: usually one, and one for each term in an analysis of variance.
    public struct Row: Sendable {
        public var term = ""
        public let symbol: String, value: Double
        public var df: [Double] = []
        public var p: Double?
        public var sumOfSquares: Double?
    }
    public struct Group: Sendable {
        public let name: String, count: Int, mean: Double, standardDeviation: Double?, median: Double
    }
    public struct Comparison: Sendable {
        public let first: String, second: String, difference: Double
        public var lower: Double?, upper: Double?
        public let statistic: Double, p: Double
    }
    public enum Method: Sendable { case tukey, gamesHowell, dunnHolm, pairedHolm }
    public struct Table: Sendable {
        public let rows: [String], columns: [String], counts: [[Double]]
        public var expected: [[Double]]?
    }
    public enum Note: Sendable { case exact, approximate, smallExpected, zerosLeftOut(Int), sphericityCorrected, tooManyForShapiro, largeP, pAtLeast(Double), pAtMost(Double), equivalence, rowsLeftOut(Int) }

    public var rows: [Row] = []
    public var estimates: [Estimate] = []
    public var groups: [Group] = []
    public var comparisons: [Comparison] = []
    public var method: Method?
    public var table: Table?
    public var notes: [Note] = []
    public var observations = 0
    /// The p-value that answers the question of the test.
    public var p: Double? { rows.first?.p }
}

struct Sample: Sendable {
    let name: String
    let values: [Double]
    var n: Double { Double(values.count) }
    var mean: Double { let low = values.first ?? 0; return low + values.reduce(0) { $0 + ($1 - low) } / n }
    var squares: Double { let m = mean; return values.reduce(0) { $0 + ($1 - m) * ($1 - m) } }
    var variance: Double { squares / (n - 1) }
    var median: Double { NumericSummary.quantile(0.5, values.sorted()) }
    var summary: TestResult.Group {
        .init(name: name, count: values.count, mean: mean, standardDeviation: values.count > 1 ? variance.squareRoot() : nil, median: median)
    }
}

enum Tail {
    /// From the chances of a statistic at most and at least as large as the observed one.
    static func p(_ lower: Double, _ upper: Double, _ side: Alternative) -> Double {
        switch side {
        case .less: min(1, lower)
        case .greater: min(1, upper)
        case .twoSided: min(1, 2 * min(lower, upper))
        }
    }
    static func normal(_ z: Double, _ side: Alternative = .twoSided) -> Double { p(Distributions.normalCDF(z), Distributions.normalCDF(-z), side) }
    static func student(_ t: Double, _ df: Double, _ side: Alternative = .twoSided) -> Double {
        let half = Distributions.studentTwoSidedP(t, df: df) / 2
        return t > 0 ? p(1 - half, half, side) : p(half, 1 - half, side)
    }
    static func binomial(_ k: Int, _ n: Int, _ q: Double) -> Double {
        guard q > 0, q < 1 else { return q <= 0 ? (k == 0 ? 1 : 0) : (k == n ? 1 : 0) }
        return exp(lgamma(Double(n) + 1) - lgamma(Double(k) + 1) - lgamma(Double(n - k) + 1) + Double(k) * log(q) + Double(n - k) * log1p(-q))
    }
    /// Exact. The two-sided p-value adds the chances of all results that are no more likely than the observed one.
    static func binomialP(_ k: Int, _ n: Int, _ q: Double, _ side: Alternative) -> Double {
        let chance = (0...n).map { binomial($0, n, q) }
        switch side {
        case .less: return min(1, chance[...k].reduce(0, +))
        case .greater: return min(1, chance[k...].reduce(0, +))
        case .twoSided: return min(1, chance.filter { $0 <= chance[k] * (1 + 1e-7) }.reduce(0, +))
        }
    }
    /// The exact limits of Clopper & Pearson (1934).
    static func binomialLimits(_ k: Int, _ n: Int, _ confidence: Double) -> (Double, Double) {
        let a = (1 - confidence) / 2, x = Double(k), m = Double(n)
        func root(_ f: (Double) -> Bool) -> Double {
            var low = 0.0, high = 1.0
            for _ in 0..<100 { let middle = (low + high) / 2; if f(middle) { low = middle } else { high = middle } }
            return (low + high) / 2
        }
        return (k == 0 ? 0 : root { Distributions.betaLowerP($0, a: x, b: m - x + 1) < a }, k == n ? 1 : root { Distributions.betaLowerP($0, a: x + 1, b: m - x) < 1 - a })
    }
    /// Holm's step-down adjustment (1979).
    static func holm(_ p: [Double]) -> [Double] {
        var adjusted = p, largest = 0.0
        for (k, i) in p.indices.sorted(by: { p[$0] < p[$1] }).enumerated() {
            largest = max(largest, min(1, Double(p.count - k) * p[i]))
            adjusted[i] = largest
        }
        return adjusted
    }
    /// Σ (t³ − t) over groups of t equal values.
    static func ties(_ values: [Double]) -> Double {
        let x = values.sorted()
        var sum = 0.0, i = 0
        while i < x.count {
            var j = i
            while j < x.count, x[j] == x[i] { j += 1 }
            let t = Double(j - i)
            sum += t * t * t - t
            i = j
        }
        return sum
    }
}

/// Small symmetric matrices, as rows.
enum Small {
    static func cholesky(_ a: [[Double]]) -> [[Double]]? {
        var l = a.map { $0.map { _ in 0.0 } }
        for i in a.indices {
            for j in 0...i {
                var s = a[i][j]
                for k in 0..<j { s -= l[i][k] * l[j][k] }
                if i == j {
                    guard s > 1e-12 * abs(a[i][i]), s > 0 else { return nil }
                    l[i][i] = s.squareRoot()
                } else { l[i][j] = s / l[j][j] }
            }
        }
        return l
    }
    static func logDeterminant(_ a: [[Double]]) -> Double? { cholesky(a).map { l in 2 * l.indices.reduce(0) { $0 + log(l[$1][$1]) } } }
    static func solve(_ a: [[Double]], _ b: [Double]) -> [Double]? {
        guard let l = cholesky(a) else { return nil }
        var x = b
        for i in x.indices { for k in 0..<i { x[i] -= l[i][k] * x[k] }; x[i] /= l[i][i] }
        for i in x.indices.reversed() { for k in (i + 1)..<max(i + 1, x.count) { x[i] -= l[k][i] * x[k] }; x[i] /= l[i][i] }
        return x
    }
    /// Sums of squares and products about the means. `rows` holds one array for each observation.
    static func products(_ rows: [[Double]]) -> (means: [Double], matrix: [[Double]]) {
        let k = rows[0].count, n = Double(rows.count)
        let means = (0..<k).map { j in rows.reduce(0) { $0 + $1[j] } / n }
        var m = [[Double]](repeating: [Double](repeating: 0, count: k), count: k)
        for r in rows { for i in 0..<k { for j in 0...i { m[i][j] += (r[i] - means[i]) * (r[j] - means[j]) } } }
        for i in 0..<k { for j in 0..<i { m[j][i] = m[i][j] } }
        return (means, m)
    }
}
