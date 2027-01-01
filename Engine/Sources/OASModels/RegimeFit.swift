import Foundation
import OASCore

/// A series that moves between regimes that cannot be seen, each with its own level.
public struct RegimeForm: Equatable, Hashable, Sendable, Codable {
    /// 2 or 3.
    public var regimes = 2
    /// Earlier values that count.
    public var lags = 1
    /// Each regime has its own coefficients of the earlier values and the predictors.
    public var switchesCoefficients = false
    public var switchesVariance = true
    public init(regimes: Int = 2, lags: Int = 1, switchesCoefficients: Bool = false, switchesVariance: Bool = true) {
        (self.regimes, self.lags, self.switchesCoefficients, self.switchesVariance) = (regimes, lags, switchesCoefficients, switchesVariance)
    }
    public var name: String { "Markov switching" + (lags > 0 ? " AR(\(lags))" : "") + ", \(regimes) regimes" }
}

/// Markov switching regression (Hamilton 1989, 1994) by maximum likelihood.
struct RegimeFit {
    /// Where the parameters are: chances to change as logits against staying, intercepts, coefficients and logarithms of the standard deviations.
    private struct Layout: Sendable {
        let form: RegimeForm, slopes: Int
        /// Changes between regimes that never happen. Their chances are 0, and their places among the parameters mean nothing.
        var never: Set<Int> = []
        var regimes: Int { form.regimes }
        var intercepts: Int { regimes * (regimes - 1) }
        var coefficients: Int { intercepts + regimes }
        var deviations: Int { coefficients + slopes * (form.switchesCoefficients ? regimes : 1) }
        var count: Int { deviations + (form.switchesVariance ? regimes : 1) }
        func coefficient(_ k: Int, _ j: Int) -> Int { coefficients + k + (form.switchesCoefficients ? j * slopes : 0) }
        func deviation(_ j: Int) -> Int { deviations + (form.switchesVariance ? j : 0) }

        /// Chances to go from one regime to another.
        func transitions(_ p: [Dual]) -> [[Dual]] {
            (0..<regimes).map { i in
                var next = i * (regimes - 1), sum = Dual(1)
                var row = (0..<regimes).map { j -> Dual in
                    guard j != i else { return Dual(1) }
                    defer { next += 1 }
                    let x = never.contains(next) ? Dual(0) : p[next].exponential
                    sum += x
                    return x
                }
                for j in row.indices { row[j] = row[j] / sum }
                return row
            }
        }
    }

    /// The chances of the regimes before any value is known: those of the long run, as sums over the trees that lead to each.
    private static func longRun(_ m: [[Dual]]) -> [Dual] {
        let k = m.count
        var w = (0..<k).map { i -> Dual in
            let others = (0..<k).filter { $0 != i }
            if k == 2 { return m[others[0]][i] }
            let (a, b) = (others[0], others[1])
            return m[a][i] * m[b][i] + m[a][i] * m[b][a] + m[b][i] * m[a][b]
        }
        var sum = Dual(0)
        for x in w { sum += x }
        for i in w.indices { w[i] = w[i] / sum }
        return w
    }

    /// The filter of Hamilton. `see` gets the chances before and after each value and the means of the regimes.
    private static func logLikelihood(_ l: Layout, _ y: [Double], _ x: [[Double]], _ p: [Dual], see: ((_ before: [Dual], _ after: [Dual], _ means: [Dual]) -> Void)? = nil) -> Dual? {
        let k = l.regimes, moves = l.transitions(p)
        // A regime that holds on to a few equal values would make the likelihood endless.
        guard (0..<k).allSatisfy({ p[l.deviation($0)].v > log(0.01) }) else { return nil }
        let precision = (0..<k).map { (-1 * p[l.deviation($0)]).exponential }
        var chances = longRun(moves), sum = Dual(0), logs = chances, means = chances, next = chances
        for t in y.indices {
            var common = Dual(0)
            if !l.form.switchesCoefficients { for c in 0..<l.slopes { common += x[c][t] * p[l.coefficients + c] } }
            var top = -Double.infinity
            for j in 0..<k {
                var m = p[l.intercepts + j]
                if l.form.switchesCoefficients { for c in 0..<l.slopes { m += x[c][t] * p[l.coefficient(c, j)] } } else { m += common }
                let z = (Dual(y[t]) - m) * precision[j]
                means[j] = m
                logs[j] = -0.5 * (z * z) - p[l.deviation(j)]
                top = max(top, logs[j].v)
            }
            var total = Dual(0)
            for j in 0..<k { next[j] = chances[j] * (logs[j] - top).exponential; total += next[j] }
            guard total.v > 0 else { return nil }
            sum += top + total.logarithm
            for j in 0..<k { next[j] = next[j] / total }
            see?(chances, next, means)
            for j in 0..<k {
                var c = Dual(0)
                for i in 0..<k { c += next[i] * moves[i][j] }
                chances[j] = c
            }
        }
        return sum - Double(y.count) / 2 * log(2 * .pi)
    }

    let form: RegimeForm
    private let estimates: [SeriesEstimate]
    /// In the units of the series, with the regimes from the lowest values to the highest.
    private let moves: [[Double]], intercepts: [Double], slopes: [[Double]], deviations: [Double]
    private let logLikelihood: Double, plain: Double, count: Int
    private let fitted: [Double], errors: [Double], smooth: [[Double]], last: [Double]

    init(_ form: RegimeForm, _ data: SeriesData, method: Optimizer.Method, _ isCancelled: @escaping @Sendable () -> Bool) throws {
        guard (2...3).contains(form.regimes), form.lags >= 0 else { throw SeriesProblem("Choose two or three regimes.") }
        let y = data.values, n = y.count - form.lags, k = form.regimes, r = data.predictors.count
        var layout = Layout(form: form, slopes: form.lags + r)
        self.form = form
        count = layout.count
        guard count <= 16 else { throw SeriesProblem("This model would have \(count) parameters, and at most 16 can be estimated. Choose fewer regimes, lags or predictors, or the same coefficients in all regimes.") }
        guard n > 3 * count, n > 20 else { throw SeriesProblem("The series is too short for this model. It has \(data.count) values.") }
        func spread(_ x: [Double]) -> (mean: Double, scale: Double) {
            let m = x.reduce(0, +) / Double(x.count)
            return (m, (x.reduce(0) { $0 + ($1 - m) * ($1 - m) } / Double(x.count)).squareRoot())
        }
        let (mean, scale) = spread(y), sizes = data.predictors.map(spread)
        guard scale > 1e-12 * max(1, abs(mean)) else { throw SeriesProblem("The values of this series do not change.") }
        let same = SeriesProblem("The predictors cannot be told apart. One may be constant or an exact combination of the others or of earlier values. Leave one out.")
        guard sizes.allSatisfy({ $0.scale > 1e-12 * max(1, abs($0.mean)) }) else { throw same }
        let all = y.map { ($0 - mean) / scale }, z = Array(all[form.lags...])
        let x = (0..<form.lags).map { l in (form.lags..<y.count).map { all[$0 - 1 - l] } } + zip(data.predictors, sizes).map { p, s in p[form.lags...].map { ($0 - s.mean) / s.scale } }
        guard let line = try? Tests.LeastSquares([[Double](repeating: 1, count: n)] + x, z) else { throw same }
        let e = (0..<n).map { t in z[t] - line.coefficients[0] - x.indices.reduce(0) { $0 + line.coefficients[1 + $1] * x[$1][t] } }
        plain = SeriesFit.aicc(-Double(n) / 2 * (log(2 * .pi * e.reduce(0) { $0 + $1 * $1 } / Double(n)) + 1) - Double(n) * log(scale), layout.slopes + 2, n)

        // First guesses: the regimes as times of low and high errors, of small and large ones, of low and high values, or one after the other.
        func smoothed(_ v: [Double], _ w: Int) -> [Double] { v.indices.map { t in let a = max(0, t - w), b = min(v.count - 1, t + w); return v[a...b].reduce(0, +) / Double(b - a + 1) } }
        func groups(_ v: [Double]) -> [Int] {
            var g = [Int](repeating: 0, count: n)
            for (place, t) in v.indices.sorted(by: { (v[$0], $0) < (v[$1], $1) }).enumerated() { g[t] = place * k / n }
            return g
        }
        let clues = [0, 2, 8].map { smoothed(e, $0) } + [0, 2, 8].map { smoothed(e.map(abs), $0) } + [1, 6].map { smoothed(z, $0) } + [(0..<n).map(Double.init)]
        var starts: [[Double]] = []
        for g in clues.map(groups) { for stay in [0.8, 0.95] {
            var p = [Double](repeating: log((1 - stay) / stay / Double(k - 1)), count: layout.intercepts)
            let parts = (0..<k).map { j in spread((0..<n).filter { g[$0] == j }.map { e[$0] }) }
            p += parts.map { line.coefficients[0] + $0.mean }
            for _ in 0..<(form.switchesCoefficients ? k : 1) { p += line.coefficients.dropFirst() }
            let common = parts.reduce(0) { $0 + $1.scale } / Double(k)
            p += form.switchesVariance ? parts.map { log(max(0.05, $0.scale)) } : [log(max(0.05, common))]
            starts.append(p)
        } }
        let first = layout, objective = DualObjective(count) { Self.logLikelihood(first, z, x, $0) }
        let ends = Parallel.map(starts.count, cost: 1_000_000) { Optimizer(method: method, isCancelled: isCancelled).maximize(objective, from: starts[$0]) }
        if isCancelled() { throw CancellationError() }
        // Climbs towards a regime without any spread do not count.
        let ranked = ends.filter { end in end.value.isFinite && (0..<k).allSatisfy { end.parameters[layout.deviation($0)] > log(0.03) } }
        let top = ranked.map(\.value).max() ?? -.infinity
        let unclear = SeriesProblem("The likelihood of this model has no clear highest point. Usually the series has fewer regimes, or a regime that is entered only once. Try fewer regimes, or the same variance and coefficients in all of them.")
        guard let highest = ranked.first(where: { $0.value == top }) else { throw unclear }
        // With three regimes there is often a change that never happens. Its logit falls without end, so its chance is set to 0, as long as the regime can be left in another way.
        for i in 0..<k where k > 2 {
            let places = (i * (k - 1))..<((i + 1) * (k - 1)), low = places.filter { highest.parameters[$0] < -11 }
            if low.count < k - 1 { layout.never.formUnion(low) }
        }
        let final = layout, free = (0..<count).filter { !final.never.contains($0) }, size = count
        @Sendable func full(_ p: [Dual]) -> [Dual] {
            var all = [Dual](repeating: Dual(0), count: size)
            for (i, place) in free.enumerated() { all[place] = p[i] }
            return all
        }
        let last = DualObjective(free.count) { Self.logLikelihood(final, z, x, full($0)) }
        let candidates = final.never.isEmpty ? ranked : [Optimizer(method: method, isCancelled: isCancelled).maximize(last, from: free.map { highest.parameters[$0] })]
        if isCancelled() { throw CancellationError() }
        guard let end = candidates.first(where: { $0.converged && $0.value > top - 1e-7 * max(1, abs(top)) }) else { throw unclear }
        let found = full(end.parameters.map { Dual($0) }).map(\.v)
        var information = last.hessian(at: end.parameters)
        for i in free.indices { for j in free.indices { information[i, j].negate() } }
        guard let inverse = try? LinearAlgebra.inversePositiveDefinite(information) else { throw unclear }
        var covariance = Matrix(rows: count, columns: count)
        for (i, a) in free.enumerated() { for (j, b) in free.enumerated() { covariance[a, b] = inverse[i, j] } }

        // The chances at each time, from the values before it, up to it, and all of them.
        var before: [[Double]] = [], after: [[Double]] = [], means: [[Double]] = []
        _ = Self.logLikelihood(layout, z, x, found.map { Dual($0) }) { before.append($0.map(\.v)); after.append($1.map(\.v)); means.append($2.map(\.v)) }
        let p = found.enumerated().map { Dual(variable: $1, $0) }, m = layout.transitions(p), chances = m.map { $0.map(\.v) }
        var back = after
        for t in (0..<(n - 1)).reversed() { for i in 0..<k { back[t][i] = after[t][i] * (0..<k).reduce(0) { $0 + chances[i][$1] * back[t + 1][$1] / before[t + 1][$1] } } }
        let place = (0..<k).map { j -> Double in
            let w = back.reduce(0) { $0 + $1[j] }
            return zip(back, z).reduce(0) { $0 + $1.0[j] * $1.1 } / w
        }
        let order = (0..<k).sorted { place[$0] < place[$1] }
        smooth = back.map { row in order.map { row[$0] } }
        self.last = order.map { after[n - 1][$0] }
        moves = order.map { i in order.map { chances[i][$0] } }

        // Back to the units of the series, and with them the errors of the estimates.
        func slope(_ c: Int, _ j: Int) -> Dual { let b = p[layout.coefficient(c, j)]; return c < form.lags ? b : (scale / sizes[c - form.lags].scale) * b }
        func intercept(_ j: Int) -> Dual {
            var a = mean + scale * p[layout.intercepts + j]
            for c in 0..<layout.slopes { a = a - (c < form.lags ? mean : sizes[c - form.lags].mean) * slope(c, j) }
            return a
        }
        func deviation(_ j: Int) -> Dual { scale * p[layout.deviation(j)].exponential }
        intercepts = order.map { intercept($0).v }
        slopes = order.map { j in (0..<layout.slopes).map { slope($0, j).v } }
        deviations = order.map { deviation($0).v }
        let z95 = Distributions.normalQuantile(0.975)
        func error(_ d: Dual) -> Double { (0..<size).reduce(0) { s, a in s + (0..<size).reduce(0) { $0 + d.d[a] * covariance[a, $1] * d.d[$1] } }.squareRoot() }
        var list: [SeriesEstimate] = []
        func add(_ part: SeriesEstimate.Part, _ name: String, _ d: Dual, _ group: String? = nil) {
            let b = d.v, se = error(d)
            if part == .transition, b == 0 { return list.append(.init(id: list.count, part: part, name: name, value: 0)) }
            var limits = (b - z95 * se, b + z95 * se)
            // Inside the range that a deviation or a chance can have.
            if part == .spread { limits = (b * exp(-z95 * se / b), b * exp(z95 * se / b)) }
            if part == .transition {
                let logit = log(b / (1 - b)), s = z95 * se / (b * (1 - b))
                limits = (1 / (1 + exp(s - logit)), 1 / (1 + exp(-s - logit)))
            }
            let isTested = part == .regression
            list.append(.init(id: list.count, part: part, name: name, value: b, standardError: se, statistic: isTested ? b / se : nil, pValue: isTested ? Distributions.normalTwoSidedP(b / se) : nil, lower: limits.0, upper: limits.1, group: group))
        }
        let names = (0..<form.lags).map { "Lag \($0 + 1)" } + data.predictorNames
        for (i, j) in order.enumerated() {
            add(.regression, "Intercept", intercept(j), "Regime \(i + 1)")
            if form.switchesCoefficients { for (c, name) in names.enumerated() { add(.regression, name, slope(c, j), "Regime \(i + 1)") } }
        }
        if !form.switchesCoefficients { for (c, name) in names.enumerated() { add(.regression, name, slope(c, 0)) } }
        if form.switchesVariance { for (i, j) in order.enumerated() { add(.spread, "Regime \(i + 1)", deviation(j)) } } else { add(.spread, "All regimes", deviation(0)) }
        for (i, a) in order.enumerated() { for (j, b) in order.enumerated() where k > 2 || i == j { add(.transition, i == j ? "Stay in regime \(i + 1)" : "From regime \(i + 1) to \(j + 1)", m[a][b]) } }
        estimates = list
        logLikelihood = end.value - Double(n) * log(scale)
        fitted = (0..<n).map { t in mean + scale * (0..<k).reduce(0) { $0 + before[t][$1] * means[t][$1] } }
        errors = (0..<n).map { t in
            let middle = (0..<k).reduce(0) { $0 + before[t][$1] * means[t][$1] }
            let variance = (0..<k).reduce(0) { $0 + before[t][$1] * (exp(2 * found[layout.deviation($1)]) + means[t][$1] * means[t][$1]) } - middle * middle
            return (z[t] - middle) / variance.squareRoot()
        }
    }

    func parts(_ data: SeriesData, _ horizon: Int) -> SeriesFit.Parts {
        let k = form.regimes, n = data.count, y = data.values, lags = form.lags
        /// What the predictors add in each regime at a later time.
        let outside = (0..<horizon).map { h in (0..<k).map { j in data.predictors.indices.reduce(intercepts[j]) { $0 + slopes[j][lags + $1] * data.predictor($1, at: n + h) } } }
        // The means are exact: the chance of each regime and, times this chance, the mean of the last values.
        var chance = last, history = (0..<k).map { j in (0..<lags).map { last[j] * y[n - 1 - $0] } }
        var ahead: [[Double]] = [], means: [Double] = []
        for h in 0..<horizon {
            chance = (0..<k).map { j in (0..<k).reduce(0) { $0 + moves[$1][j] * chance[$1] } }
            let moved = (0..<k).map { j in (0..<lags).map { l in (0..<k).reduce(0) { $0 + moves[$1][j] * history[$1][l] } } }
            let now = (0..<k).map { j in (0..<lags).reduce(chance[j] * outside[h][j]) { $0 + slopes[j][$1] * moved[j][$1] } }
            history = (0..<k).map { j in lags == 0 ? [] : [now[j]] + moved[j].dropLast() }
            means.append(now.reduce(0, +))
            ahead.append(chance)
        }
        var regimes = [Int](repeating: 0, count: SimulatedForecasts.paths), past = [[Double]](repeating: (0..<lags).map { y[n - 1 - $0] }, count: SimulatedForecasts.paths)
        let simulated = SimulatedForecasts(horizon) { h, i, random in
            let u = random.uniform(), chances = h == 0 ? ahead[0] : moves[regimes[i]]
            var j = 0, sum = chances[0]
            while j < k - 1, u > sum { j += 1; sum += chances[j] }
            regimes[i] = j
            let value = (0..<lags).reduce(outside[h][j]) { $0 + slopes[j][$1] * past[i][$1] } + deviations[j] * random.normal()
            if lags > 0 { past[i].removeLast(); past[i].insert(value, at: 0) }
            return value
        }
        let blank = [Double?](repeating: nil, count: lags), m = Double(errors.count)
        var parts = SeriesFit.Parts(model: .regimes(form), name: form.name, estimates: estimates, logLikelihood: logLikelihood, parameterCount: count, observations: errors.count,
                                    variance: zip(y[lags...], fitted).reduce(0) { $0 + ($1.0 - $1.1) * ($1.0 - $1.1) } / m, fitted: blank + fitted, residuals: blank + errors, forecasts: means.map { ($0, 0) }, fittedLags: lags, season: 1)
        parts.limits = simulated.limits
        parts.paths = (0..<k).map { j in SeriesPath(id: j, kind: .probability, name: "Regime \(j + 1)", values: blank + smooth.map { $0[j] }, ahead: ahead.map { $0[j] }) }
        parts.figures = [.init(kind: .plainAICc, value: plain)]
        return parts
    }
}
