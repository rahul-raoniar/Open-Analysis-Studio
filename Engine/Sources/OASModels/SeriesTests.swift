import Foundation
import OASCore
import OASData

/// Tests of values in the order of time.
extension Tests {
    /// Least squares by orthogonal columns, which stays accurate for long trends.
    struct LeastSquares {
        let coefficients: [Double], standardErrors: [Double], residuals: [Double], squares: Double
        /// The inverse of the cross products of the columns.
        let inverse: [[Double]]
        init(_ columns: [[Double]], _ y: [Double]) throws {
            let k = columns.count, n = y.count
            func dot(_ a: [Double], _ b: [Double]) -> Double { var s = 0.0; for i in 0..<n { s += a[i] * b[i] }; return s }
            try Tests.needs(n > k, "The series is too short for this many lags.")
            var q: [[Double]] = [], r = [[Double]](repeating: [Double](repeating: 0, count: k), count: k)
            for (j, column) in columns.enumerated() {
                var v = column
                let size = dot(v, v).squareRoot()
                // Twice, so that the columns are orthogonal to the last digits.
                for _ in 0..<2 { for (i, u) in q.enumerated() { let c = dot(u, v); r[i][j] += c; for t in 0..<n { v[t] -= c * u[t] } } }
                r[j][j] = dot(v, v).squareRoot()
                try Tests.needs(r[j][j] > 1e-9 * size, "The test cannot be calculated, because the values follow an exact pattern.")
                q.append(v.map { $0 / r[j][j] })
            }
            var rest = y, projected = [Double](repeating: 0, count: k)
            for _ in 0..<2 { for (i, u) in q.enumerated() { let c = dot(u, rest); projected[i] += c; for t in 0..<n { rest[t] -= c * u[t] } } }
            func solve(_ b: [Double]) -> [Double] {
                var x = b
                for i in (0..<k).reversed() { for j in (i + 1)..<max(i + 1, k) { x[i] -= r[i][j] * x[j] }; x[i] /= r[i][i] }
                return x
            }
            coefficients = solve(projected)
            residuals = rest
            squares = dot(rest, rest)
            var inverse = [[Double]](repeating: [Double](repeating: 0, count: k), count: k)
            for j in 0..<k { let e = solve((0..<k).map { $0 == j ? 1 : 0 }); for a in 0..<k { for b in 0..<k { inverse[a][b] += e[a] * e[b] } } }
            self.inverse = inverse
            let s = squares / Double(n - k)
            standardErrors = (0..<k).map { (inverse[$0][$0] * s).squareRoot() }
        }
    }

    /// The level, and the trend if there is one, for `n` times from `first`.
    private static func deterministic(_ n: Int, _ hasTrend: Bool, from first: Int = 1) -> [[Double]] {
        [[Double](repeating: 1, count: n)] + (hasTrend ? [(0..<n).map { Double($0 + first) }] : [])
    }

    private static func varies(_ x: [Double]) throws { try needs(Set(x).count > 1, "All values are the same.") }

    /// The number of lags that the variance of a series is corrected for: 4 (n / 100)^¼, rounded down.
    private static func shortLags(_ n: Int) -> Int { Int(4 * pow(Double(n) / 100, 0.25)) }

    /// The long-run variance with weights that fall in a straight line (Newey & West 1987).
    private static func longRunVariance(_ e: [Double], _ lags: Int) -> Double {
        let n = e.count
        var total = e.reduce(0) { $0 + $1 * $1 }
        for k in 1..<max(1, lags + 1) where k < n { total += 2 * (1 - Double(k) / Double(lags + 1)) * (k..<n).reduce(0.0) { $0 + e[$1] * e[$1 - k] } }
        return total / Double(n)
    }

    // MARK: Unit roots

    /// MacKinnon's (1994) approximate p-value of a Dickey–Fuller statistic, with his coefficients of 2010.
    private static func unitRootP(_ t: Double, hasTrend: Bool, series: Int) -> Double {
        let near: [Double], far: [Double], middle: Double, low: Double, high: Double
        switch (hasTrend, series) {
        case (false, 1): (middle, low, high) = (-1.61, -18.83, 2.74); far = [2.1659, 1.4412, 0.038269]; near = [1.7339, 0.93202, -0.12745, -0.010368]
        case (true, 1): (middle, low, high) = (-2.89, -16.18, 0.7); far = [3.2512, 1.6047, 0.049588]; near = [2.5261, 0.61654, -0.37956, -0.060285]
        case (false, 2): (middle, low, high) = (-2.62, -18.86, 0.92); far = [2.92, 1.5012, 0.039796]; near = [2.1945, 0.64695, -0.29198, -0.042377]
        case (false, 3): (middle, low, high) = (-3.13, -23.48, 0.55); far = [3.4699, 1.4856, 0.03164]; near = [2.5893, 0.45168, -0.36529, -0.050074]
        case (false, 4): (middle, low, high) = (-3.47, -28.07, 0.61); far = [3.9673, 1.4777, 0.026315]; near = [3.0387, 0.45452, -0.33666, -0.041921]
        case (false, 5): (middle, low, high) = (-3.78, -25.96, 0.79); far = [4.5509, 1.5338, 0.029545]; near = [3.5049, 0.52098, -0.29158, -0.033468]
        case (false, _): (middle, low, high) = (-3.93, -23.27, 1); far = [5.1399, 1.6036, 0.034445]; near = [3.9489, 0.58933, -0.25359, -0.02721]
        default: (middle, low, high) = (-3.19, -21.15, 0.63); far = [3.6646, 1.5419, 0.036448]; near = [2.85, 0.5272, -0.36622, -0.051695]
        }
        if t > high { return 1 }
        if t < low { return 0 }
        return Distributions.normalCDF((t <= middle ? far : near).reversed().reduce(0) { $0 * t + $1 })
    }

    /// The t statistic of the last level in a regression of the changes, with as many earlier changes as asked for.
    private static func dickeyFuller(_ x: [Double], _ lags: Int, _ hasTrend: Bool?, from start: Int) throws -> (t: Double, information: Double) {
        let d = zip(x.dropFirst(), x).map { $0 - $1 }, rows = start..<d.count
        let columns = (hasTrend.map { deterministic(rows.count, $0) } ?? []) + [rows.map { x[$0] }] + (0..<lags).map { k in rows.map { d[$0 - k - 1] } }
        let fit = try LeastSquares(columns, rows.map { d[$0] }), place = hasTrend.map { $0 ? 2 : 1 } ?? 0, n = Double(rows.count)
        try needs(fit.squares > 0, "The test cannot be calculated, because the values follow an exact pattern.")
        return (fit.coefficients[place] / fit.standardErrors[place], n * log(fit.squares / n) + 2 * Double(columns.count))
    }

    /// The statistic with the lags that were asked for, or those with the lowest AIC over the same rows.
    private static func augmented(_ x: [Double], _ lags: Int?, _ hasTrend: Bool?) throws -> (t: Double, lags: Int) {
        let n = x.count, terms = hasTrend.map { $0 ? 2 : 1 } ?? 0
        if let lags {
            try needs(lags >= 0 && n - 1 - lags > terms + lags + 1, "The series is too short for this many lags.")
            return (try dickeyFuller(x, lags, hasTrend, from: lags).t, lags)
        }
        let most = min(n / 2 - terms - 1, Int((12 * pow(Double(n) / 100, 0.25)).rounded(.up)))
        try needs(most >= 0, "The series is too short.")
        let best = try (0...most).map { try dickeyFuller(x, $0, hasTrend, from: most).information }.enumerated().min { $0.element < $1.element }!.offset
        return (try dickeyFuller(x, best, hasTrend, from: best).t, best)
    }

    /// Dickey & Fuller (1979), Said & Dickey (1984).
    static func dickeyFuller(_ x: [Double], lags: Int?, hasTrend: Bool) throws -> TestResult {
        try needs(x.count >= 10, "The test needs at least 10 rows.")
        try varies(x)
        let found = try augmented(x, lags, hasTrend)
        var r = TestResult()
        r.observations = x.count
        r.rows = [Row(symbol: "τ", value: found.t, p: unitRootP(found.t, hasTrend: hasTrend, series: 1))]
        r.estimates = [.init(quantity: .lags, value: Double(found.lags))]
        r.notes = [.approximate]
        return r
    }

    /// Phillips & Perron (1988): the Dickey–Fuller statistic without lags, corrected for related and uneven errors.
    static func phillipsPerron(_ x: [Double], lags: Int?, hasTrend: Bool) throws -> TestResult {
        try needs(x.count >= 10, "The test needs at least 10 rows.")
        try varies(x)
        let n = x.count - 1, l = lags ?? shortLags(n)
        try needs(l >= 0 && l < n, "The series is too short for this many lags.")
        let fit = try LeastSquares(deterministic(n, hasTrend) + [Array(x.dropLast())], Array(x.dropFirst())), k = hasTrend ? 2 : 1
        try needs(fit.squares > 0, "The test cannot be calculated, because the values follow an exact pattern.")
        let short = fit.squares / Double(n), long = longRunVariance(fit.residuals, l), s = (fit.squares / Double(n - k - 1)).squareRoot(), se = fit.standardErrors[k]
        let t = (short / long).squareRoot() * (fit.coefficients[k] - 1) / se - 0.5 * (long - short) / long.squareRoot() * Double(n) * se / s
        var r = TestResult()
        r.observations = x.count
        r.rows = [Row(symbol: "Z(τ)", value: t, p: unitRootP(t, hasTrend: hasTrend, series: 1))]
        r.estimates = [.init(quantity: .lags, value: Double(l))]
        r.notes = [.approximate]
        return r
    }

    /// Kwiatkowski, Phillips, Schmidt & Shin (1992). Their table gives p-values from 0.01 to 0.1.
    static func kpss(_ x: [Double], lags: Int?, hasTrend: Bool) throws -> TestResult {
        try needs(x.count >= 10, "The test needs at least 10 rows.")
        try varies(x)
        let n = x.count, l = lags ?? shortLags(n), e = try LeastSquares(deterministic(n, hasTrend), x).residuals
        try needs(l >= 0 && l < n, "The series is too short for this many lags.")
        try needs(e.contains { abs($0) > 1e-12 * x.map(abs).max()! }, "The test cannot be calculated, because the values follow an exact pattern.")
        var sum = 0.0, squares = 0.0
        for v in e { sum += v; squares += sum * sum }
        let value = squares / Double(n * n) / longRunVariance(e, l)
        let table = hasTrend ? [0.119, 0.146, 0.176, 0.216] : [0.347, 0.463, 0.574, 0.739], chances = [0.1, 0.05, 0.025, 0.01]
        var r = TestResult()
        r.observations = n
        var p = value <= table[0] ? 0.1 : 0.01
        for i in 0..<3 where value > table[i] && value <= table[i + 1] { p = chances[i] + (chances[i + 1] - chances[i]) * (value - table[i]) / (table[i + 1] - table[i]) }
        r.rows = [Row(symbol: "η", value: value, p: p)]
        r.estimates = [.init(quantity: .lags, value: Double(l))]
        if value <= table[0] { r.notes.append(.pAtLeast(0.1)) } else if value > table[3] { r.notes.append(.pAtMost(0.01)) }
        return r
    }

    /// Engle & Granger (1987): is what is left of one series after the other stationary?
    static func cointegration(_ y: [Double], _ x: [Double], lags: Int?, hasTrend: Bool) throws -> TestResult {
        try needs(y.count >= 10, "The test needs at least 10 rows.")
        try varies(x)
        try varies(y)
        let fit = try LeastSquares(deterministic(y.count, hasTrend) + [x], y), found = try augmented(fit.residuals, lags, nil)
        var r = TestResult()
        r.observations = y.count
        r.rows = [Row(symbol: "τ", value: found.t, p: unitRootP(found.t, hasTrend: hasTrend, series: 2))]
        r.estimates = [.init(quantity: .slope, value: fit.coefficients.last!), .init(quantity: .lags, value: Double(found.lags))]
        r.notes = [.approximate]
        return r
    }

    /// The test of `cointegration` for errors of a regression on several variables with a constant. `series` counts all of them.
    /// The p-value is known for up to 6 series.
    static func residualUnitRoot(_ e: [Double], series: Int) throws -> (t: Double, lags: Int, p: Double?) {
        let found = try augmented(e, nil, nil)
        return (found.t, found.lags, series <= 6 ? unitRootP(found.t, hasTrend: false, series: series) : nil)
    }

    // MARK: Trend and change

    /// Mann (1945), Kendall (1975), with the slope of Sen (1968).
    static func mannKendall(_ x: [Double], times: [Double], _ side: Alternative) throws -> TestResult {
        try needs(x.count >= 4, "The test needs at least 4 rows.")
        try needs(x.count <= 5000, "This test takes at most 5,000 rows, because it compares every pair. Group the rows by a longer period first.")
        try varies(x)
        let n = Double(x.count)
        var s = 0.0, slopes: [Double] = []
        slopes.reserveCapacity(x.count * (x.count - 1) / 2)
        for i in x.indices { for j in (i + 1)..<max(i + 1, x.count) {
            s += x[j] > x[i] ? 1 : x[j] < x[i] ? -1 : 0
            slopes.append((x[j] - x[i]) / (times[j] - times[i]))
        } }
        let ties = Dictionary(grouping: x) { $0 }.values.map { Double($0.count) }, pairs = n * (n - 1) / 2
        let variance = (n * (n - 1) * (2 * n + 5) - ties.reduce(0) { $0 + $1 * ($1 - 1) * (2 * $1 + 5) }) / 18
        let z = (s - (s > 0 ? 1 : s < 0 ? -1 : 0)) / variance.squareRoot()
        var r = TestResult()
        r.observations = x.count
        r.rows = [Row(symbol: "z", value: z, p: Tail.normal(z, side)), Row(symbol: "S", value: s)]
        r.estimates = [.init(quantity: .slope, value: NumericSummary.quantile(0.5, slopes.sorted())),
                       .init(quantity: .correlation, value: s / (pairs * (pairs - ties.reduce(0) { $0 + $1 * ($1 - 1) / 2 })).squareRoot())]
        r.notes = [.approximate]
        return r
    }

    /// Pettitt (1979): the place where the values change most.
    static func pettitt(_ x: [Double], name: (Int) -> String) throws -> TestResult {
        try needs(x.count >= 6, "The test needs at least 6 rows.")
        try varies(x)
        let n = Double(x.count), ranks = PlotStatistics.ranks(x)
        var sum = 0.0, best = 0.0, place = 0
        for t in 0..<(x.count - 1) {
            sum += ranks[t]
            let u = abs(2 * sum - Double(t + 1) * (n + 1))
            if u > best { (best, place) = (u, t) }
        }
        var r = TestResult()
        r.observations = x.count
        r.rows = [Row(symbol: "K", value: best, p: min(1, 2 * exp(-6 * best * best / (n * n * n + n * n))))]
        r.estimates = [.init(quantity: .changePoint, value: Double(place + 1))]
        r.groups = [Sample(name: "\(name(0)) – \(name(place))", values: Array(x[...place])).summary, Sample(name: "\(name(place + 1)) – \(name(x.count - 1))", values: Array(x[(place + 1)...])).summary]
        r.notes = [.approximate]
        return r
    }

    // MARK: Dependence

    /// Durbin & Watson (1950) for the distances from the mean, with the exact distribution for normal values.
    static func durbinWatson(_ s: Sample, _ side: Alternative) throws -> TestResult {
        try needs(s.values.count >= 6 && s.squares > 0, "The test needs at least 6 rows with different values.")
        let m = s.mean, e = s.values.map { $0 - m }, n = e.count
        let d = zip(e.dropFirst(), e).reduce(0) { $0 + ($1.0 - $1.1) * ($1.0 - $1.1) } / s.squares
        // d is a ratio of sums of squares with these weights, so P(D < d) = P(Σ (weight − d) z² < 0).
        let (below, above) = signs((1..<n).map { 2 - 2 * cos(.pi * Double($0) / Double(n)) - d })
        var r = TestResult()
        r.observations = n
        // Values that follow each other make d small.
        r.rows = [Row(symbol: "d", value: d, p: side == .greater ? below : side == .less ? above : min(1, 2 * min(below, above)))]
        r.estimates = [.init(quantity: .autocorrelation, value: zip(e.dropFirst(), e).reduce(0) { $0 + $1.0 * $1.1 } / s.squares)]
        return r
    }

    /// The chances that a weighted sum of squared normal values is below and above 0 (Rice 1980). The smaller one keeps its digits, however small it is.
    static func signs(_ weights: [Double]) -> (below: Double, above: Double) {
        guard weights.contains(where: { $0 > 0 }) else { return (1, 0) }
        guard weights.contains(where: { $0 < 0 }) else { return (0, 1) }
        if weights.reduce(0, +) > 0 { let p = positive(weights.map { -$0 }); return (p, 1 - p) }
        let p = positive(weights)
        return (1 - p, p)
    }

    /// The chance of a sum above 0: the integral of exp(k(s)) / 2πi over a line that crosses the real axis where k is lowest, with k(s) = −½ Σ log(1 − 2ws) − log s.
    private static func positive(_ w: [Double]) -> Double {
        var low = 0.0, high = 0.5 / w.max()!
        for _ in 0..<200 {
            let c = (low + high) / 2
            if w.reduce(-1 / c, { $0 + $1 / (1 - 2 * $1 * c) }) < 0 { low = c } else { high = c }
        }
        let c = (low + high) / 2, top = w.reduce(-log(c)) { $0 - 0.5 * log1p(-2 * $1 * c) }
        let width = 1 / w.reduce(1 / (c * c)) { $0 + 2 * $1 * $1 / ((1 - 2 * $1 * c) * (1 - 2 * $1 * c)) }.squareRoot()
        func term(_ x: Double) -> Double {
            // y runs from 0 to infinity, with steps that shrink towards both ends.
            let y = width * exp(.pi / 2 * sinh(x))
            var size = -0.5 * log1p(y * y / (c * c)), angle = -atan(y / c)
            for a in w { let b = 2 * a * y / (1 - 2 * a * c); size -= 0.25 * log1p(b * b); angle += 0.5 * atan(b) }
            return exp(size) * cos(angle) * y * .pi / 2 * cosh(x)
        }
        var step = 0.5, sum = stride(from: -4.0, through: 4, by: step).reduce(0) { $0 + term($1) }, last = sum * step
        for _ in 0..<7 {
            sum += stride(from: -4 + step / 2, to: 4, by: step).reduce(0) { $0 + term($1) }
            step /= 2
            let new = sum * step, isSteady = abs(new - last) < 1e-12 * abs(new)
            last = new
            if isSteady { break }
        }
        return min(1, max(0, exp(top) * last / .pi))
    }

    /// Engle (1982): do large changes follow large changes?
    static func archEffect(_ s: Sample, lags: Int) throws -> TestResult {
        try needs(lags > 0 && s.values.count > 2 * lags + 2 && s.squares > 0, "The series is too short for this many lags.")
        let m = s.mean, u = s.values.map { ($0 - m) * ($0 - m) }, rows = lags..<u.count, y = rows.map { u[$0] }
        let fit = try LeastSquares([[Double](repeating: 1, count: y.count)] + (1...lags).map { k in rows.map { u[$0 - k] } }, y)
        let value = Double(y.count) * (1 - fit.squares / Sample(name: "", values: y).squares)
        var r = TestResult()
        r.observations = s.values.count
        r.rows = [Row(symbol: "LM", value: value, df: [Double(lags)], p: Distributions.chiSquaredUpperP(value, df: Double(lags)))]
        return r
    }

    /// Granger (1969), in both directions.
    static func granger(_ x: [Double], _ y: [Double], names: (String, String), lags: Int) throws -> TestResult {
        try needs(lags > 0 && x.count > 3 * lags + 1, "The series is too short for this many lags.")
        try varies(x)
        try varies(y)
        func row(_ cause: [Double], _ effect: [Double], _ term: String) throws -> Row {
            let rows = lags..<effect.count, own = [[Double](repeating: 1, count: rows.count)] + (1...lags).map { k in rows.map { effect[$0 - k] } }, target = rows.map { effect[$0] }
            let without = try LeastSquares(own, target).squares, with = try LeastSquares(own + (1...lags).map { k in rows.map { cause[$0 - k] } }, target).squares
            try needs(with > 0, "The test cannot be calculated, because the values follow an exact pattern.")
            let df = Double(rows.count - 2 * lags - 1), f = (without - with) / Double(lags) / (with / df)
            return Row(term: term, symbol: "F", value: f, df: [Double(lags), df], p: Distributions.fUpperP(f, df1: Double(lags), df2: df))
        }
        var r = TestResult()
        r.observations = x.count
        r.rows = [try row(x, y, "\(names.0) → \(names.1)"), try row(y, x, "\(names.1) → \(names.0)")]
        return r
    }
}
