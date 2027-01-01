import Foundation
import OASCore

/// A test that belongs to one kind of time series model.
public struct SeriesCheck: Sendable, Codable {
    public enum Kind: Sendable, Equatable, Codable {
        /// Breusch (1978), Godfrey (1978): do the errors depend on earlier ones?
        case relatedErrors(lags: Int)
        /// Pesaran, Shin & Smith (2001): do the variables keep together in the long run?
        case bounds
        /// Engle & Granger (1987): is the long-run error stationary?
        case cointegration(lags: Int)
        /// Engle (1982): does the size of the errors depend on that of earlier ones?
        case unevenErrors(lags: Int)
        /// Hosking (1980): do the errors of several series depend on earlier ones?
        case relatedErrorsOfAll(lags: Int, df: Int)
        /// Hansen (1996): does a threshold improve the model more than it would by chance?
        case linearity(replicates: Int)

        var isAboutRelatedErrors: Bool {
            switch self {
            case .relatedErrors, .relatedErrorsOfAll: true
            default: false
            }
        }
    }
    public struct Limits: Sendable, Codable { public let level: Double, stationary: Double, integrated: Double }
    public let kind: Kind
    public let statistic: Double
    /// Nil if only limits are known.
    public var pValue: Double?
    /// For the bounds test: the limits if all predictors are stationary, and if all of them wander.
    public var limits: [Limits] = []
}

/// Regressions with the past among the regressors, all estimated by least squares.
struct DynamicFit {
    let model: SeriesModel
    let name: String
    let estimates: [SeriesEstimate]
    let regression: Tests.LeastSquares
    let y: [Double], columns: [[Double]]
    /// The first value of the series that the regression explains.
    let first: Int
    /// The fitted values of the series itself.
    let fitted: [Double]
    var checks: [SeriesCheck] = []
    /// The means of the next values, and their variances in units of that of an error. Nil for a model that only explains.
    var ahead: (Int) -> [(mean: Double, variance: Double)] = { _ in [] }

    var count: Int { y.count }
    var df: Int { y.count - columns.count }
    var variance: Double { regression.squares / Double(df) }
    var logLikelihood: Double { -Double(count) / 2 * (log(2 * .pi * regression.squares / Double(count)) + 1) }
    private static func aicc(_ r: Tests.LeastSquares, _ n: Int) -> Double { SeriesFit.aicc(-Double(n) / 2 * (log(2 * .pi * r.squares / Double(n)) + 1), r.coefficients.count + 1, n) }

    private static func estimates(_ part: SeriesEstimate.Part, _ names: [String], _ b: [Double], _ se: [Double]?, df: Int, from id: Int = 0) -> [SeriesEstimate] {
        let t = Distributions.studentTwoSidedQuantile(0.05, df: Double(df))
        return names.indices.map { i in
            guard let s = se?[i] else { return SeriesEstimate(id: id + i, part: part, name: names[i], value: b[i]) }
            return SeriesEstimate(id: id + i, part: part, name: names[i], value: b[i], standardError: s, statistic: b[i] / s, pValue: Distributions.studentTwoSidedP(b[i] / s, df: Double(df)), lower: b[i] - t * s, upper: b[i] + t * s)
        }
    }

    private static func solve(_ data: SeriesData, _ columns: [[Double]], _ y: [Double]) throws -> Tests.LeastSquares {
        guard y.count > columns.count + 2 else { throw SeriesProblem("The series is too short for this model. It has \(data.count) values.") }
        guard let fit = try? Tests.LeastSquares(columns, y) else { throw SeriesProblem("Some predictors, or their earlier values, are exact combinations of the others. Leave one out, or use fewer lags.") }
        let size = y.reduce(0) { max($0, abs($1)) }
        guard fit.squares > 1e-20 * size * size * Double(y.count) else { throw SeriesProblem("The model explains every value exactly, so there is nothing left to estimate.") }
        return fit
    }

    private static func needsPredictors(_ data: SeriesData) throws {
        guard !data.predictors.isEmpty else { throw SeriesProblem("Choose at least one predictor.") }
        guard data.predictors.count <= 10 else { throw SeriesProblem("Choose at most 10 predictors.") }
    }

    private static func ones(_ n: Int) -> [Double] { [Double](repeating: 1, count: n) }

    /// Breusch–Godfrey, with zeros for the errors before the first one.
    private static func relatedErrors(_ data: SeriesData, _ fit: Tests.LeastSquares, _ columns: [[Double]]) -> SeriesCheck? {
        let e = fit.residuals, n = e.count, m = data.suggestedSeason ?? 1, lags = max(1, m > 1 ? min(2 * m, n / 5) : min(10, n / 5))
        guard n > columns.count + lags + 1, let second = try? Tests.LeastSquares(columns + (1...lags).map { k in (0..<n).map { $0 >= k ? e[$0 - k] : 0 } }, e) else { return nil }
        let lm = Double(n) * (1 - second.squares / fit.squares)
        return SeriesCheck(kind: .relatedErrors(lags: lags), statistic: lm, pValue: Distributions.chiSquaredUpperP(lm, df: Double(lags)))
    }

    // MARK: Newey–West

    /// Least squares with standard errors that allow for related and uneven errors (Newey & West 1987).
    static func neweyWest(_ data: SeriesData, lags: Int?) throws -> DynamicFit {
        try needsPredictors(data)
        let n = data.count, x = [ones(n)] + data.predictors, k = x.count, fit = try solve(data, x, data.values)
        let l = lags ?? Int(4 * pow(Double(n) / 100, 2.0 / 9))
        guard l >= 0, l < n else { throw SeriesProblem("The series is too short for this many lags.") }
        let scores = x.map { column in zip(column, fit.residuals).map(*) }
        var middle = [[Double]](repeating: [Double](repeating: 0, count: k), count: k)
        for a in 0..<k { for b in 0..<k { for j in 0...l {
            let weight = 1 - Double(j) / Double(l + 1)
            var s = 0.0
            for t in j..<n { s += scores[a][t] * scores[b][t - j] }
            middle[a][b] += weight * s
            if j > 0 { middle[b][a] += weight * s }
        } } }
        let c = fit.inverse, scale = Double(n) / Double(n - k)
        let se = (0..<k).map { i -> Double in
            var v = 0.0
            for a in 0..<k { for b in 0..<k { v += c[i][a] * middle[a][b] * c[b][i] } }
            return (v * scale).squareRoot()
        }
        return DynamicFit(model: .neweyWest(lags: l), name: "Regression with Newey–West errors, \(l) \(l == 1 ? "lag" : "lags")", estimates: estimates(.regression, ["Constant"] + data.predictorNames, fit.coefficients, se, df: n - k),
                          regression: fit, y: data.values, columns: x, first: 0, fitted: zip(data.values, fit.residuals).map(-), checks: relatedErrors(data, fit, x).map { [$0] } ?? [])
    }

    // MARK: ARDL

    private static func columns(_ data: SeriesData, _ p: Int, _ q: [Int], from first: Int) -> [[Double]] {
        let rows = first..<data.count
        func lagged(_ v: [Double], _ k: Int) -> [Double] { rows.map { v[$0 - k] } }
        return [ones(rows.count)] + (1..<(p + 1)).map { lagged(data.values, $0) } + zip(data.predictors, q).flatMap { x, most in (0...most).map { lagged(x, $0) } }
    }

    private static func lagName(_ name: String, _ k: Int) -> String { k == 0 ? name : "\(name), lag \(k)" }

    static func ardl(_ data: SeriesData, p: Int, q: [Int]) throws -> DynamicFit {
        try needsPredictors(data)
        guard p >= 1, q.count == data.predictors.count, q.allSatisfy({ $0 >= 0 }) else { throw SeriesProblem("The variable itself needs at least one lag.") }
        let first = max(p, q.max()!)
        guard first < data.count else { throw SeriesProblem("The series is too short for this many lags. It has \(data.count) values.") }
        let x = columns(data, p, q, from: first), y = Array(data.values[first...])
        let fit = try solve(data, x, y), b = fit.coefficients, n = y.count, df = n - x.count, s2 = fit.squares / Double(df)
        func covariance(_ g: [Double], _ h: [Double]) -> Double {
            var v = 0.0
            for i in g.indices where g[i] != 0 { for j in h.indices where h[j] != 0 { v += g[i] * fit.inverse[i][j] * h[j] } }
            return v * s2
        }
        var place = p + 1, blocks: [Range<Int>] = []
        for most in q { blocks.append(place..<(place + most + 1)); place += most + 1 }
        let names = ["Constant"] + (1...p).map { lagName(data.name, $0) } + zip(data.predictorNames, q).flatMap { name, most in (0...most).map { lagName(name, $0) } }
        var all = estimates(.regression, names, b, fit.standardErrors, df: df)

        // The pull back to the long-run relation, and the relation itself by the delta method.
        let pull = b[1...p].reduce(0, +) - 1, lagged = b.indices.map { (1...p).contains($0) ? 1.0 : 0 }
        all += estimates(.adjustment, ["Speed of adjustment"], [pull], [covariance(lagged, lagged).squareRoot()], df: df, from: all.count)
        if abs(pull) > 1e-8 {
            var values: [Double] = [], errors: [Double] = []
            for block in [0..<1] + blocks {
                let value = -b[block].reduce(0, +) / pull, g = b.indices.map { block.contains($0) ? -1 / pull : (1...p).contains($0) ? -value / pull : 0 }
                values.append(value)
                errors.append(covariance(g, g).squareRoot())
            }
            all += estimates(.longRun, ["Constant"] + data.predictorNames, values, errors, df: df, from: all.count)
        }

        // All levels together: the lagged outcome and every predictor.
        let rows = [lagged] + blocks.map { block in b.indices.map { block.contains($0) ? 1.0 : 0 } }
        let gaps = [pull] + blocks.map { b[$0].reduce(0, +) }
        var checks = relatedErrors(data, fit, x).map { [$0] } ?? []
        if let solved = gauss(rows.map { r in rows.map { covariance(r, $0) } }, gaps) {
            let f = zip(gaps, solved).reduce(0) { $0 + $1.0 * $1.1 } / Double(gaps.count), limits = bounds[q.count - 1]
            checks.append(SeriesCheck(kind: .bounds, statistic: f, limits: zip([0.1, 0.05, 0.01], limits).map { .init(level: $0, stationary: $1.0, integrated: $1.1) }))
        }
        var result = DynamicFit(model: .ardl(p: p, q: q), name: "ARDL(" + ([p] + q).map(String.init).joined(separator: ", ") + ")", estimates: all, regression: fit, y: y, columns: x, first: first, fitted: zip(y, fit.residuals).map(-), checks: checks)
        let phi = Array(b[1...p])
        result.ahead = { horizon in
            var levels = data.values
            let n = data.count
            let means = (0..<horizon).map { h -> Double in
                var m = b[0]
                for i in 0..<p { m += phi[i] * levels[n + h - 1 - i] }
                for (j, block) in blocks.enumerated() { for (k, c) in b[block].enumerated() { m += c * data.predictor(j, at: n + h - k) } }
                levels.append(m)
                return m
            }
            return zip(means, spread(phi, horizon)).map { ($0, $1) }
        }
        return result
    }

    /// Limits of the F statistic with a constant and no trend, for 1 to 10 predictors at 10%, 5% and 1%: the simulated limits for long series of statsmodels, which Validation/bounds_limits.py repeats.
    static let bounds: [[(Double, Double)]] = [
        [(4.044, 4.777), (4.923, 5.722), (6.861, 7.782)], [(3.174, 4.108), (3.802, 4.812), (5.172, 6.322)], [(2.730, 3.747), (3.229, 4.322), (4.311, 5.543)], [(2.457, 3.516), (2.877, 4.010), (3.780, 5.050)],
        [(2.270, 3.354), (2.637, 3.791), (3.420, 4.706)], [(2.134, 3.231), (2.462, 3.627), (3.159, 4.450)], [(2.031, 3.136), (2.328, 3.500), (2.957, 4.252)], [(1.948, 3.060), (2.222, 3.397), (2.798, 4.092)],
        [(1.881, 2.996), (2.135, 3.311), (2.668, 3.960)], [(1.825, 2.942), (2.063, 3.239), (2.561, 3.848)],
    ]

    /// Every ARDL model with up to `most` lags, compared over the same values.
    static func bestARDL(_ data: SeriesData, most: Int, _ isCancelled: @escaping @Sendable () -> Bool) throws -> (DynamicFit, [SeriesFit.Candidate], Int) {
        try needsPredictors(data)
        let k = data.predictors.count, count = pow(Double(most + 1), Double(k)) * Double(most)
        guard most >= 1, count <= 20_000 else { throw SeriesProblem("These are \(Int(count).formatted()) models to compare. Choose fewer lags or fewer predictors.") }
        guard data.count - most > most + 1 + k * (most + 1) + 2 else { throw SeriesProblem("The series is too short to compare models with \(most) lags. It has \(data.count) values.") }
        let forms = (0..<Int(count)).map { code -> [Int] in
            var c = code / most, q: [Int] = []
            for _ in 0..<k { q.append(c % (most + 1)); c /= most + 1 }
            return [code % most + 1] + q
        }
        let y = Array(data.values[most...])
        let scores = Parallel.map(forms.count, cost: 20_000) { i -> Double? in isCancelled() ? nil : (try? Tests.LeastSquares(columns(data, forms[i][0], Array(forms[i].dropFirst()), from: most), y)).map { aicc($0, y.count) } }
        if isCancelled() { throw CancellationError() }
        let order = forms.indices.filter { scores[$0]?.isFinite == true }.sorted { scores[$0]! < scores[$1]! }
        guard let best = order.first else { return (try ardl(data, p: 1, q: [Int](repeating: 0, count: k)), [], forms.count) }
        let shown = order.prefix(8).enumerated().map { place, i in
            SeriesFit.Candidate(id: place, name: "ARDL(" + forms[i].map(String.init).joined(separator: ", ") + ")", parameters: 2 + forms[i][0] + forms[i].dropFirst().reduce(0) { $0 + $1 + 1 }, aicc: scores[i]!)
        }
        return (try ardl(data, p: forms[best][0], q: Array(forms[best].dropFirst())), shown, forms.count)
    }

    // MARK: Error correction

    private static func changes(_ data: SeriesData, _ e: [Double], _ p: Int, from first: Int) -> [[Double]] {
        let rows = first..<data.count
        func change(_ v: [Double], _ k: Int) -> [Double] { rows.map { v[$0 - k] - v[$0 - k - 1] } }
        return [ones(rows.count), rows.map { e[$0 - 1] }] + (1..<(p + 1)).map { change(data.values, $0) } + data.predictors.flatMap { x in (0...p).map { change(x, $0) } }
    }

    /// The two steps of Engle & Granger (1987). Without `lags`, the number with the lowest AICc, up to 4, over the same values.
    static func errorCorrection(_ data: SeriesData, lags: Int?) throws -> DynamicFit {
        try needsPredictors(data)
        let n = data.count, k = data.predictors.count, long = try solve(data, [ones(n)] + data.predictors, data.values), e = long.residuals
        var p = lags ?? 0
        if lags == nil {
            let most = min(4, (n - 8) / (2 * k + 3))
            let scores = (0..<max(1, most + 1)).map { i -> Double in
                let y = ((most + 1)..<n).map { data.values[$0] - data.values[$0 - 1] }
                return (try? Tests.LeastSquares(changes(data, e, i, from: most + 1), y)).map { aicc($0, y.count) } ?? .infinity
            }
            p = scores.enumerated().min { $0.element < $1.element }!.offset
        }
        guard p >= 0, p + 1 < n else { throw SeriesProblem("The series is too short for this many lags.") }
        let first = p + 1, x = changes(data, e, p, from: first), y = (first..<n).map { data.values[$0] - data.values[$0 - 1] }
        let fit = try solve(data, x, y), b = fit.coefficients, df = y.count - x.count
        let names = ["Constant", "Speed of adjustment"] + (1..<(p + 1)).map { lagName("Change of \(data.name)", $0) } + data.predictorNames.flatMap { name in (0...p).map { lagName("Change of \(name)", $0) } }
        let short = estimates(.regression, names, b, fit.standardErrors, df: df)
        var all = [SeriesEstimate(id: 0, part: .adjustment, name: short[1].name, value: short[1].value, standardError: short[1].standardError, statistic: short[1].statistic, pValue: short[1].pValue, lower: short[1].lower, upper: short[1].upper)]
        // Least squares gives no valid standard errors for series that wander.
        all += estimates(.longRun, ["Constant"] + data.predictorNames, long.coefficients, nil, df: df, from: 1)
        all += short.enumerated().filter { $0.offset != 1 }.map { i, s in SeriesEstimate(id: 100 + i, part: .shortRun, name: s.name, value: s.value, standardError: s.standardError, statistic: s.statistic, pValue: s.pValue, lower: s.lower, upper: s.upper) }
        var checks = relatedErrors(data, fit, x).map { [$0] } ?? []
        if let found = try? Tests.residualUnitRoot(e, series: k + 1) { checks.append(SeriesCheck(kind: .cointegration(lags: found.lags), statistic: found.t, pValue: found.p)) }
        var result = DynamicFit(model: .errorCorrection(lags: p), name: "Error correction model, \(p) \(p == 1 ? "lag" : "lags")", estimates: all, regression: fit, y: y, columns: x, first: first,
                                fitted: (first..<n).map { data.values[$0] - fit.residuals[$0 - first] }, checks: checks)
        let gamma = Array(b[2..<(2 + p)]), pull = b[1], a = long.coefficients
        // The same model as a regression on earlier values.
        let phi = (0...p).map { i in (i == 0 ? 1 + pull : 0) + (i < p ? gamma[i] : 0) - (i > 0 ? gamma[i - 1] : 0) }
        result.ahead = { horizon in
            var levels = data.values
            let means = (0..<horizon).map { h -> Double in
                let t = n + h
                var m = levels[t - 1] + b[0] + pull * (levels[t - 1] - a[0])
                for j in 0..<k { m -= pull * a[j + 1] * data.predictor(j, at: t - 1) }
                for i in 0..<p { m += gamma[i] * (levels[t - 1 - i] - levels[t - 2 - i]) }
                for j in 0..<k { for i in 0...p { m += b[2 + p + j * (p + 1) + i] * (data.predictor(j, at: t - i) - data.predictor(j, at: t - i - 1)) } }
                levels.append(m)
                return m
            }
            return zip(means, spread(phi, horizon)).map { ($0, $1) }
        }
        return result
    }

    // MARK: Help

    /// Variances of the forecasts for known predictors: sums of the squared effects of each later error.
    private static func spread(_ phi: [Double], _ horizon: Int) -> [Double] {
        var psi: [Double] = [], sum = 0.0
        return (0..<horizon).map { h in
            psi.append(h == 0 ? 1 : phi.enumerated().reduce(0) { $0 + ($1.offset < h ? $1.element * psi[h - 1 - $1.offset] : 0) })
            sum += psi[h] * psi[h]
            return sum
        }
    }

    /// The solution of a small system of equations, or nil if it has none.
    private static func gauss(_ a: [[Double]], _ b: [Double]) -> [Double]? {
        var a = zip(a, b).map { $0 + [$1] }
        let n = b.count
        for i in 0..<n {
            let pivot = (i..<n).max { abs(a[$0][i]) < abs(a[$1][i]) }!
            a.swapAt(i, pivot)
            guard abs(a[i][i]) > 0 else { return nil }
            for r in (i + 1)..<max(n, i + 1) { let f = a[r][i] / a[i][i]; for c in i...n { a[r][c] -= f * a[i][c] } }
        }
        var x = [Double](repeating: 0, count: n)
        for i in (0..<n).reversed() { x[i] = (a[i][n] - ((i + 1)..<max(n, i + 1)).reduce(0) { $0 + a[i][$1] * x[$1] }) / a[i][i] }
        return x
    }

    func parts(_ data: SeriesData, _ horizon: Int) -> SeriesFit.Parts {
        let blank = [Double?](repeating: nil, count: first), mean = data.values[first...].reduce(0, +) / Double(count)
        let total = data.values[first...].reduce(0) { $0 + ($1 - mean) * ($1 - mean) }
        return .init(model: model, name: name, estimates: estimates, logLikelihood: logLikelihood, parameterCount: columns.count + 1, observations: count, variance: variance, fitted: blank + fitted.map { $0 }, residuals: blank + regression.residuals.map { $0 },
                     forecasts: ahead(horizon).map { ($0.mean, ($0.variance * variance).squareRoot()) }, fittedLags: 0, season: data.suggestedSeason ?? 1, degreesOfFreedom: df, rSquared: 1 - regression.squares / total, checks: checks)
    }
}

extension SeriesData {
    /// The value of a predictor, also after the end. The last known one goes on.
    func predictor(_ j: Int, at t: Int) -> Double {
        if t < count { return predictors[j][t] }
        let later = futurePredictors[j]
        return t - count < later.count ? later[t - count] : later.last ?? predictors[j][count - 1]
    }
}
