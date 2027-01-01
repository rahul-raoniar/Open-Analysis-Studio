import Foundation
import OASCore

/// A regression with seasonal ARIMA errors, estimated by exact maximum likelihood for the differenced series.
struct ARIMAFit {
    let orders: ARIMAOrders
    let hasConstant: Bool
    /// φ, θ, Φ, Θ and then the coefficients.
    let parameters: [Double]
    let covariance: Matrix
    let evaluation: ARMAObjective.Evaluation
    let names: [String]
    private let isAtLimit: Bool

    var observations: Int { evaluation.innovations.count }
    var parameterCount: Int { parameters.count + 1 }
    var aicc: Double { SeriesFit.aicc(evaluation.value, parameterCount, observations) }
    var name: String { Self.name(orders, hasConstant, regressors: names.count - (hasConstant ? 1 : 0)) }
    static func name(_ o: ARIMAOrders, _ hasConstant: Bool, regressors: Int) -> String {
        "ARIMA" + o.text + (hasConstant ? o.differences == 0 ? " with mean" : " with drift" : "") + (regressors > 0 ? " and predictors" : "")
    }

    private static func regressors(_ data: SeriesData, _ o: ARIMAOrders, _ hasConstant: Bool) -> [[Double]] {
        (hasConstant ? [o.differences == 0 ? [Double](repeating: 1, count: data.count) : (1...data.count).map(Double.init)] : []) + data.predictors
    }

    init(_ orders: ARIMAOrders, hasConstant: Bool, _ data: SeriesData, _ isCancelled: @escaping @Sendable () -> Bool) throws {
        try self.init(orders, hasConstant: hasConstant, data, method: .newtonRaphson, isCancelled)
    }

    init(_ orders: ARIMAOrders, hasConstant: Bool, _ data: SeriesData, method: Optimizer.Method, _ isCancelled: @escaping @Sendable () -> Bool) throws {
        self.orders = orders
        self.hasConstant = hasConstant
        guard orders.parameterCount <= 16 else { throw SeriesProblem("At most 16 autoregressive and moving average terms can be estimated.") }
        guard orders.season <= 60 else { throw SeriesProblem("The season can have at most 60 steps in an ARIMA model. Group the rows by a longer period.") }
        guard !hasConstant || orders.differences < 2 else { throw SeriesProblem("A constant with two or more differences would be a curved trend that soon leaves every range. Leave the constant out.") }
        let y = orders.difference(data.values), x = Self.regressors(data, orders, hasConstant).map(orders.difference)
        names = (hasConstant ? [orders.differences == 0 ? "Mean" : "Drift"] : []) + data.predictorNames
        let k = orders.parameterCount, longest = max(orders.p + orders.season * orders.seasonalP, orders.q + orders.season * orders.seasonalQ)
        guard y.count > max(k + x.count + 2, longest + 1) else { throw SeriesProblem("The series is too short for this model. It has \(data.count) values.") }
        guard Set(y).count > 1 else { throw SeriesProblem("After taking differences all values are the same, so there is nothing left to model.") }
        if !x.isEmpty {
            for (j, column) in x.enumerated() where column.allSatisfy({ $0 == 0 }) { throw SeriesProblem("“\(names[j])” does not change after taking differences, so its effect cannot be estimated.") }
            guard (try? Tests.LeastSquares(x, y)) != nil else { throw SeriesProblem("Some predictors are exact combinations of the others, or of the constant. Leave one of them out.") }
        }

        let optimizer = Optimizer(method: method, isCancelled: isCancelled)
        var profile = ARMAObjective(orders: orders, y: y, x: x)
        profile.profiles = true
        var best = [Double](), top = -Double.infinity
        if k > 0 {
            for start in Self.starts(orders, y, x) where profile.value(at: start).isFinite {
                let found = optimizer.maximize(profile, from: start)
                if isCancelled() { throw CancellationError() }
                let x = Self.invertible(found.parameters, orders)
                if found.value > top + 1e-9 || found.converged && found.value > top - 1e-9 && best.isEmpty { (best, top) = (x, found.value) }
            }
        }
        guard k == 0 || !best.isEmpty, let start = profile.evaluate(best) else { throw SeriesProblem("No estimates were found for this model. Try a simpler one.") }
        let whole = ARMAObjective(orders: orders, y: y, x: x)
        if k + x.count == 0 {
            (parameters, covariance, evaluation, isAtLimit) = ([], Matrix(rows: 0, columns: 0), start, false)
            return
        }
        let end = optimizer.maximize(whole, from: best + start.coefficients)
        if isCancelled() { throw CancellationError() }
        guard end.converged, let covariance = try? end.covariance(), let evaluation = whole.evaluate(end.parameters) else {
            throw SeriesProblem(orders.p + orders.seasonalP > 0
                ? "The likelihood has no clear highest point for \(Self.name(orders, hasConstant, regressors: data.predictors.count)). Usually the model has more terms than the series supports, or the series needs a difference first."
                : "The likelihood has no clear highest point for \(Self.name(orders, hasConstant, regressors: data.predictors.count)). Try fewer terms.")
        }
        (parameters, self.covariance, self.evaluation) = (end.parameters, covariance, evaluation)
        isAtLimit = Self.roots(Self.movingAverage(end.parameters, orders)).contains { $0.size > 0.9999 }
    }

    // MARK: Starting values

    /// Zero, the estimates of Hannan & Rissanen (1982), and points on both sides, because the likelihood can have several peaks.
    private static func starts(_ o: ARIMAOrders, _ y: [Double], _ x: [[Double]]) -> [[Double]] {
        let k = o.parameterCount, n = y.count
        var starts = [[Double](repeating: 0, count: k)]
        let e = x.isEmpty ? y : (try? Tests.LeastSquares(x, y).residuals) ?? y
        let s = o.season, ar = (1..<(o.p + 1)).map { $0 } + (1..<(o.seasonalP + 1)).map { $0 * s }, ma = (1..<(o.q + 1)).map { $0 } + (1..<(o.seasonalQ + 1)).map { $0 * s }
        let long = min(n / 4, max((ar + ma).max() ?? 1, Int(10 * log10(Double(n)))))
        func lagged(_ v: [Double], _ lags: [Int], _ from: Int) -> [[Double]] { lags.map { l in (from..<n).map { v[$0 - l] } } }
        if long > 0, n - long > long + 2, let first = try? Tests.LeastSquares(lagged(e, Array(1...long), long), Array(e[long...])) {
            let a = [Double](repeating: 0, count: long) + first.residuals, from = long + (ma.max() ?? 0)
            if n - from > ar.count + ma.count + 2, let second = try? Tests.LeastSquares(lagged(e, ar, from) + lagged(a, ma, from), Array(e[from...])) {
                let c = second.coefficients
                let phi = c[0..<o.p], seasonalPhi = c[o.p..<(o.p + o.seasonalP)], theta = c[ar.count..<(ar.count + o.q)], seasonalTheta = c[(ar.count + o.q)...]
                var start = Array(phi) + Array(theta) + Array(seasonalPhi) + Array(seasonalTheta)
                for _ in 0..<40 where !isInside(start, o) { start = start.map { 0.85 * $0 } }
                starts.append(start)
            }
        }
        func point(_ a: Double, _ b: Double) -> [Double] {
            (0..<o.p).map { $0 == 0 ? a : 0 } + (0..<o.q).map { $0 == 0 ? b : 0 } + (0..<o.seasonalP).map { $0 == 0 ? a : 0 } + (0..<o.seasonalQ).map { $0 == 0 ? b : 0 }
        }
        return starts + [point(0.5, -0.5), point(-0.5, 0.5), point(0.8, -0.4), point(0.4, 0.4)]
    }

    private static func isInside(_ v: [Double], _ o: ARIMAOrders) -> Bool {
        let (p, q, sp) = (o.p, o.q, o.seasonalP)
        return [v[0..<p], v[(p + q)..<(p + q + sp)]].allSatisfy { ARMACovariance.isStable(Array($0)) } && [v[p..<(p + q)], v[(p + q + sp)...]].allSatisfy { ARMACovariance.isStable($0.map { -$0 }) }
    }

    // MARK: Roots

    static func autoregression(_ v: [Double], _ o: ARIMAOrders) -> [Double] { ARMACovariance(o, v)?.phi.map(\.v) ?? [] }
    static func movingAverage(_ v: [Double], _ o: ARIMAOrders) -> [Double] { ARMACovariance(o, v)?.theta.map(\.v) ?? [] }

    struct Complex {
        var x: Double, y: Double
        var size: Double { (x * x + y * y).squareRoot() }
        static func * (a: Complex, b: Complex) -> Complex { .init(x: a.x * b.x - a.y * b.y, y: a.x * b.y + a.y * b.x) }
        static func - (a: Complex, b: Complex) -> Complex { .init(x: a.x - b.x, y: a.y - b.y) }
        static func / (a: Complex, b: Complex) -> Complex { let s = b.x * b.x + b.y * b.y; return .init(x: (a.x * b.x + a.y * b.y) / s, y: (a.y * b.x - a.x * b.y) / s) }
    }

    /// The z with zᵏ + c₁zᵏ⁻¹ + … + cₖ = 0, all at once (Durand 1960, Kerner 1966). These are the inverses of the roots of 1 + c₁z + ….
    static func roots(_ c: [Double]) -> [Complex] {
        let c = Array(c.reversed().drop { $0 == 0 }.reversed()), k = c.count
        guard k > 0 else { return [] }
        let radius = pow(max(abs(c[k - 1]), 1e-12), 1 / Double(k))
        var z = (0..<k).map { i -> Complex in let a = 2 * Double.pi * (Double(i) + 0.25) / Double(k); return Complex(x: radius * cos(a), y: radius * sin(a)) }
        for _ in 0..<2000 {
            var change = 0.0
            for i in 0..<k {
                var value = Complex(x: 1, y: 0)
                for v in c { value = value * z[i]; value.x += v }
                var others = Complex(x: 1, y: 0)
                for j in 0..<k where j != i { others = others * (z[i] - z[j]) }
                guard others.size > 0 else { z[i].x += 1e-6; change = 1; continue }
                let step = value / others
                z[i] = z[i] - step
                change = max(change, step.size)
            }
            if change < 1e-15 { break }
        }
        return z
    }

    /// The same likelihood with every root of the moving averages outside the unit circle.
    private static func invertible(_ v: [Double], _ o: ARIMAOrders) -> [Double] {
        var v = v
        for range in [o.p..<(o.p + o.q), (o.p + o.q + o.seasonalP)..<v.count] where !range.isEmpty && !ARMACovariance.isStable(v[range].map { -$0 }) {
            let inverse = roots(Array(v[range])).map { z in z.size > 1 ? Complex(x: z.x, y: z.y) / Complex(x: z.size * z.size, y: 0) : z }
            guard inverse.count == range.count else { continue }
            var c = [Complex(x: 1, y: 0)]
            for z in inverse { c = (0...c.count).map { i in (i < c.count ? c[i] : Complex(x: 0, y: 0)) - (i > 0 ? c[i - 1] * z : Complex(x: 0, y: 0)) } }
            v.replaceSubrange(range, with: c.dropFirst().map(\.x))
        }
        return v
    }

    // MARK: Results

    func parts(_ data: SeriesData, _ horizon: Int) -> SeriesFit.Parts {
        let k = orders.parameterCount, o = orders, n = data.count, z95 = Distributions.normalQuantile(0.975)
        let armaNames = (1..<(o.p + 1)).map { "AR \($0)" } + (1..<(o.q + 1)).map { "MA \($0)" } + (1..<(o.seasonalP + 1)).map { "Seasonal AR \($0)" } + (1..<(o.seasonalQ + 1)).map { "Seasonal MA \($0)" }
        let estimates = (Array(k..<parameters.count) + Array(0..<k)).enumerated().map { place, i -> SeriesEstimate in
            let b = parameters[i], se = covariance[i, i].squareRoot()
            return SeriesEstimate(id: place, part: i < k ? .arma : .regression, name: i < k ? armaNames[i] : names[i - k], value: b, standardError: se, statistic: b / se,
                                  pValue: Distributions.normalTwoSidedP(b / se), lower: b - z95 * se, upper: b + z95 * se)
        }
        let blank = [Double?](repeating: nil, count: orders.lost)
        let fitted = blank + zip(evaluation.innovations, evaluation.scales).enumerated().map { i, e in data.values[i + orders.lost] - e.0 * e.1 }
        let held = data.predictors.isEmpty ? 0 : data.futurePredictors[0].count
        let arma = Array(parameters[..<k]), b = Array(parameters[k...])
        func plane(_ z: [Complex]) -> [SIMD2<Double>] { z.map { SIMD2($0.x, $0.y) } }
        let phi = Self.roots(Self.autoregression(arma, o).map { -$0 }), theta = Self.roots(Self.movingAverage(arma, o))
        var warnings: [SeriesFit.Warning] = []
        if isAtLimit { warnings.append(.movingAverageAtLimit) }
        if phi.contains(where: { $0.size > 0.99 }) { warnings.append(.autoregressionNearLimit) }

        // The values less the part of the regression, which the errors make.
        let x = Self.regressors(data, o, hasConstant)
        let errors = (0..<n).map { t in data.values[t] - zip(b, x).reduce(0) { $0 + $1.0 * $1.1[t] } }
        let ahead = Self.forecast(o, arma, errors, horizon)
        let forecasts = (1...horizon).map { h -> (mean: Double, deviation: Double) in
            var mean = ahead[h - 1].mean
            for (j, c) in b.enumerated() {
                if hasConstant, j == 0 { mean += c * (o.differences == 0 ? 1 : Double(n + h)); continue }
                let p = j - (hasConstant ? 1 : 0)
                mean += c * (h <= held ? data.futurePredictors[p][h - 1] : data.futurePredictors[p].last ?? data.predictors[p][n - 1])
            }
            return (mean, (ahead[h - 1].variance * evaluation.variance).squareRoot())
        }
        return .init(model: .arima(o, hasConstant: hasConstant), name: name, estimates: estimates, logLikelihood: evaluation.value, parameterCount: parameterCount, observations: observations, variance: evaluation.variance,
                     fitted: fitted, residuals: blank + evaluation.innovations.map { $0 }, forecasts: forecasts, fittedLags: k, season: max(1, o.hasSeasonalPart ? o.season : data.suggestedSeason ?? 1), warnings: warnings, roots: (plane(phi), plane(theta)))
    }

    /// The best linear forecasts from all values, and their variances in units of that of a. The first values, which the differences use up, count as known.
    private static func forecast(_ o: ARIMAOrders, _ arma: [Double], _ errors: [Double], _ horizon: Int) -> [(mean: Double, variance: Double)] {
        let y = o.difference(errors), n = y.count
        let process = ARMACovariance(o, arma)!, l = process.factor(n + horizon)!, w = l.width + 1
        let known = ARMACovariance.whiten(process.transformed(y.map { Dual($0) }), (l.rows, l.width)).map(\.v)
        let phi = process.phi.map(\.v), c = o.differenceWeights
        var z = y, levels = errors
        // For each future time, the weights of the new innovations up to it.
        var stationary: [[Double]] = [], weights: [[Double]] = []
        for h in 0..<horizon {
            let t = n + h
            var mean = 0.0, e = [Double](repeating: 0, count: horizon)
            for k in 0...min(t, l.width) {
                let f = l.rows[t * w + l.width - k].v
                if t - k < n { mean += f * known[t - k] } else { e[t - k - n] += f }
            }
            for (i, a) in phi.enumerated() {
                mean += a * z[t - i - 1]
                if h - i - 1 >= 0 { for j in 0..<horizon { e[j] += a * stationary[h - i - 1][j] } }
            }
            z.append(mean)
            stationary.append(e)
            for (i, a) in c.enumerated() where a != 0 {
                mean += a * levels[errors.count + h - i - 1]
                if h - i - 1 >= 0 { for j in 0..<horizon { e[j] += a * weights[h - i - 1][j] } }
            }
            levels.append(mean)
            weights.append(e)
        }
        return (0..<horizon).map { h in (levels[errors.count + h], weights[h].reduce(0) { $0 + $1 * $1 }) }
    }

    // MARK: Automatic choice

    /// How much of a series without its trend comes from the season, from 0 to 1 (Wang, Smith & Hyndman 2006), by classical decomposition.
    static func seasonalStrength(_ x: [Double], _ m: Int) -> Double {
        let n = x.count
        guard m > 1, n >= 2 * m + 2 else { return 0 }
        let half = m / 2
        var rest: [(season: Int, value: Double)] = []
        for t in half..<(n - half) {
            var trend = 0.0
            if m % 2 == 1 { for j in -half...half { trend += x[t + j] } } else { for j in -half...half { trend += x[t + j] * (abs(j) == half ? 0.5 : 1) } }
            rest.append((t % m, x[t] - trend / Double(m)))
        }
        let means = Dictionary(grouping: rest) { $0.season }.mapValues { v in v.reduce(0) { $0 + $1.value } / Double(v.count) }
        func variance(_ v: [Double]) -> Double { let a = v.reduce(0, +) / Double(v.count); return v.reduce(0) { $0 + ($1 - a) * ($1 - a) } }
        let all = variance(rest.map(\.value))
        return all > 0 ? max(0, 1 - variance(rest.map { $0.value - means[$0.season]! }) / all) : 0
    }

    /// The numbers of differences: a seasonal one if the season is strong, then ordinary ones until the KPSS test no longer rejects a steady level at 5%.
    /// The test looks back ⌊3√n/13⌋ values, the default of the R package forecast. That is fewer than in the test on its own, which finds a wandering series more often.
    static func differences(_ x: [Double], season m: Int) -> (d: Int, seasonalD: Int) {
        let seasonal = seasonalStrength(x, m) > 0.64 ? 1 : 0
        var y = ARIMAOrders(0, 0, 0, seasonal: (0, seasonal, 0), season: m).difference(x), d = 0
        while d < 2, Set(y).count > 1, let r = try? Tests.kpss(y, lags: Int(3 * Double(y.count).squareRoot() / 13), hasTrend: false), let p = r.p, p < 0.05 { y = zip(y.dropFirst(), y).map { $0 - $1 }; d += 1 }
        return (d, seasonal)
    }

    /// Fits every model with up to 3 + 3 ordinary and 1 + 1 seasonal terms, five in all, and takes the one with the lowest AICc.
    static func best(_ data: SeriesData, season: Int, _ isCancelled: @escaping @Sendable () -> Bool) throws -> (ARIMAFit, [SeriesFit.Candidate], Int) {
        let m = season > 1 && data.count >= 2 * season + 5 ? season : 1, (d, seasonalD) = differences(data.values, season: m)
        var forms: [(ARIMAOrders, Bool)] = []
        for p in 0...3 { for q in 0...3 { for sp in 0...(m > 1 ? 1 : 0) { for sq in 0...(m > 1 ? 1 : 0) where p + q + sp + sq <= 5 {
            let o = ARIMAOrders(p, d, q, seasonal: (sp, seasonalD, sq), season: m)
            forms.append((o, false))
            if d + seasonalD < 2 { forms.append((o, true)) }
        } } } }
        let fits = Parallel.map(forms.count, cost: 1_000_000) { i in isCancelled() ? nil : try? ARIMAFit(forms[i].0, hasConstant: forms[i].1, data, isCancelled) }
        if isCancelled() { throw CancellationError() }
        // Roots at the limit mean that terms cancel each other or that a difference is too much.
        let good = fits.compactMap { $0 }.filter { $0.aicc.isFinite && !$0.isAtLimit }.sorted { $0.aicc < $1.aicc }
        guard let best = good.first else {
            // Says what is wrong with the series, if anything is.
            return (try ARIMAFit(ARIMAOrders(0, d, 0, seasonal: (0, seasonalD, 0), season: m), hasConstant: d + seasonalD < 2, data, isCancelled), [], forms.count)
        }
        return (best, good.prefix(8).enumerated().map { .init(id: $0, name: $1.name, parameters: $1.parameterCount, aicc: $1.aicc) }, forms.count)
    }
}
