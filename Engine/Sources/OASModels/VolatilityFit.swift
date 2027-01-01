import Foundation
import OASCore

/// How the variance of a series depends on earlier errors and variances.
public struct VolatilityForm: Equatable, Hashable, Sendable, Codable {
    public enum Kind: String, CaseIterable, Sendable, Codable {
        /// Engle (1982) without earlier variances, and Bollerslev (1986) with them.
        case garch
        /// Glosten, Jagannathan & Runkle (1993): errors below zero can count for more.
        case gjr
        /// Nelson (1991): the logarithm of the variance, in which errors of both signs have effects of their own.
        case egarch
    }
    public var kind: Kind
    /// The numbers of earlier errors and of earlier variances.
    public var errors: Int, variances: Int
    /// Earlier values in the equation of the mean.
    public var lags = 0
    /// Student's t instead of the normal distribution.
    public var hasHeavyTails = false
    public init(_ kind: Kind, errors: Int = 1, variances: Int = 1, lags: Int = 0, hasHeavyTails: Bool = false) {
        (self.kind, self.errors, self.variances, self.lags, self.hasHeavyTails) = (kind, errors, variances, lags, hasHeavyTails)
    }
    var isAsymmetric: Bool { kind != .garch }
    public var name: String {
        let base = switch kind {
        case .garch where variances == 0: "ARCH(\(errors))"
        case .garch: "GARCH(\(errors), \(variances))"
        case .gjr: "GJR-GARCH(\(errors), \(variances))"
        case .egarch: "EGARCH(\(errors), \(variances))"
        }
        return (lags > 0 ? "AR(\(lags))–" : "") + base + (hasHeavyTails ? " with t errors" : "")
    }
    /// Places in the parameters: the constant and lags of the mean, ω, the effects of errors, the asymmetric ones, the variances, and log(ν − 2).
    var omega: Int { 1 + lags }
    var alpha: Range<Int> { omega + 1 ..< omega + 1 + errors }
    var gamma: Range<Int> { alpha.upperBound ..< alpha.upperBound + (isAsymmetric ? errors : 0) }
    var beta: Range<Int> { gamma.upperBound ..< gamma.upperBound + variances }
    var count: Int { beta.upperBound + (hasHeavyTails ? 1 : 0) }
}

/// A series with a constant or autoregressive mean whose variance changes over time, by maximum likelihood.
struct VolatilityFit {
    let form: VolatilityForm
    /// In the units of the series, with ν itself in the last place.
    let parameters: [Double]
    let covariance: Matrix
    let logLikelihood: Double
    let errors: [Double], variances: [Double]

    var aicc: Double { SeriesFit.aicc(logLikelihood, parameters.count, errors.count) }

    /// The errors and variances, or their logarithms for EGARCH. Nil where the parameters give no variance.
    /// With `signs` each error counts as being on that side of zero, which leaves a function without corners.
    private static func run(_ f: VolatilityForm, _ y: [Double], _ p: [Dual], signs: [Double]? = nil) -> (e: [Dual], v: [Dual])? {
        let n = y.count - f.lags, first = max(f.errors, f.variances), isLog = f.kind == .egarch
        if !isLog {
            guard p[f.omega].v > 0, f.beta.allSatisfy({ p[$0].v >= 0 }), f.alpha.allSatisfy({ p[$0].v >= 0 }),
                  f.gamma.allSatisfy({ p[$0].v + p[$0 - f.errors].v >= 0 }) else { return nil }
        }
        var e = [Dual](), squares = Dual(0)
        e.reserveCapacity(n)
        for t in 0..<n {
            var x = Dual(y[t + f.lags]) - p[0]
            for i in 0..<f.lags { x = x - y[t + f.lags - 1 - i] * p[1 + i] }
            e.append(x)
            squares += x * x
        }
        // The first variances are the mean of the squared errors.
        let middle = (1 / Double(n)) * squares, start = isLog ? middle.logarithm : middle
        var v = [Dual](repeating: start, count: min(first, n))
        v.reserveCapacity(n)
        let expected = isLog ? meanSize(f, p) : Dual(0)
        for t in first..<max(first, n) {
            var x = p[f.omega]
            for i in 0..<f.errors {
                let u = e[t - 1 - i]
                if isLog {
                    let z = u * (-0.5 * v[t - 1 - i]).exponential
                    let size = signs.map { $0[t - 1 - i] * z } ?? z.size
                    x += p[f.alpha.lowerBound + i] * (size - expected) + p[f.gamma.lowerBound + i] * z
                } else {
                    x += ((signs?[t - 1 - i] ?? u.v) < 0 && f.kind == .gjr ? p[f.alpha.lowerBound + i] + p[f.gamma.lowerBound + i] : p[f.alpha.lowerBound + i]) * (u * u)
                }
            }
            for (j, b) in f.beta.enumerated() { x += p[b] * v[t - 1 - j] }
            guard x.v.isFinite, isLog ? abs(x.v) < 500 : x.v > 0 else { return nil }
            v.append(x)
        }
        return (e, v)
    }

    /// E|z| of a standard error.
    private static func meanSize(_ f: VolatilityForm, _ p: [Dual]) -> Dual {
        guard f.hasHeavyTails else { return Dual((2 / Double.pi).squareRoot()) }
        let less = p[f.count - 1].exponential, nu = 2 + less
        return ((1 / Double.pi) * less).squareRoot * ((0.5 * (nu - 1)).logGamma - (0.5 * nu).logGamma).exponential
    }

    private static func logLikelihood(_ f: VolatilityForm, _ y: [Double], _ p: [Dual], signs: [Double]? = nil) -> Dual? {
        guard let (e, v) = run(f, y, p, signs: signs) else { return nil }
        let isLog = f.kind == .egarch, n = Double(e.count)
        var sum = Dual(0)
        if f.hasHeavyTails {
            guard p[f.count - 1].v < 12 else { return nil }
            let less = p[f.count - 1].exponential, nu = 2 + less, power = 0.5 * (1 + nu)
            for t in e.indices {
                let inverse = isLog ? (-1 * v[t]).exponential : Dual(1) / v[t]
                sum += (isLog ? v[t] : v[t].logarithm) * Dual(-0.5) - power * (1 + e[t] * e[t] * inverse / less).logarithm
            }
            return sum + n * (power.logGamma - (0.5 * nu).logGamma - 0.5 * (Double.pi * less).logarithm)
        }
        for t in e.indices { sum += isLog ? v[t] + e[t] * e[t] * (-1 * v[t]).exponential : v[t].logarithm + e[t] * e[t] / v[t] }
        return Dual(-n / 2 * log(2 * .pi)) - 0.5 * sum
    }

    init(_ form: VolatilityForm, _ data: SeriesData, method: Optimizer.Method, _ isCancelled: @escaping @Sendable () -> Bool) throws {
        self.form = form
        let y = data.values, n = y.count - form.lags, k = form.count
        guard form.errors >= 1, form.variances >= 0, form.lags >= 0 else { throw SeriesProblem("The variance needs at least one earlier error.") }
        guard k <= 16 else { throw SeriesProblem("At most 16 parameters can be estimated. Choose fewer lags.") }
        guard n > 3 * k, n > 20 else { throw SeriesProblem("The series is too short for this model. It has \(data.count) values.") }
        // In units of its spread, so that the steps of the search suit any series.
        let mean = y.reduce(0, +) / Double(y.count), scale = (y.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Double(y.count)).squareRoot()
        let z = y.map { ($0 - mean) / scale }
        var head = [0.0] + [Double](repeating: 0, count: form.lags)
        if form.lags > 0, let fit = try? Tests.LeastSquares([[Double](repeating: 1, count: n)] + (1...form.lags).map { l in (form.lags..<y.count).map { z[$0 - l] } }, Array(z[form.lags...])) { head = fit.coefficients }
        let objective = DualObjective(k) { Self.logLikelihood(form, z, $0) }
        var starts: [[Double]] = []
        for a in [0.03, 0.08, 0.2, 0.4] { for b in form.variances > 0 ? [0.3, 0.6, 0.8, 0.9] : [0] where a + b < 1 {
            let lag = Double(form.errors), isLog = form.kind == .egarch
            let sizes = [Double](repeating: (isLog ? 1.5 : 1) * a / lag, count: form.errors), signs = [Double](repeating: isLog ? -0.03 : a / 4 / lag, count: form.gamma.count)
            // The first of several earlier variances counts for most.
            let earlier = (0..<form.variances).map { j in form.variances == 1 ? b : j == 0 ? 0.7 * b : 0.3 * b / Double(form.variances - 1) }
            starts.append(head + [isLog ? 0 : 1 - a - b] + sizes + signs + earlier + (form.hasHeavyTails ? [log(6)] : []))
        } }
        guard let end = try Self.top(objective, form, z, starts, method, isCancelled), let (e, s) = Self.run(form, z, end.parameters.map { Dual($0) }),
              let v = try? Self.covariance(form, z, end.parameters, signs: e.map { $0.v == 0 ? 0 : $0.v < 0 ? -1 : 1 }) else {
            let advice = form.kind == .gjr ? " For GJR-GARCH the reason is often that rises do not count at all: EGARCH can describe that." : ""
            throw SeriesProblem((form.hasHeavyTails
                ? "The likelihood of \(form.name) has no clear highest point. Usually the series has no changing volatility, a term is not needed, or its errors are close to normal. Try fewer terms or normal errors."
                : "The likelihood of \(form.name) has no clear highest point. Usually the series has no changing volatility or a term is not needed. Try fewer terms.") + advice)
        }
        // Back to the units of the series, by a linear change of the parameters.
        var p = end.parameters
        var change = Matrix.identity(k)
        for i in 0..<k { change[i, i] = i == 0 ? scale : 1 }
        for i in 0..<form.lags { change[0, 1 + i] = -mean }
        p[0] = mean * (1 - p[1..<(1 + form.lags)].reduce(0, +)) + scale * p[0]
        if form.kind == .egarch {
            p[form.omega] += 2 * log(scale) * (1 - form.beta.reduce(0) { $0 + end.parameters[$1] })
            for b in form.beta { change[form.omega, b] = -2 * log(scale) }
        } else {
            p[form.omega] *= scale * scale
            change[form.omega, form.omega] = scale * scale
        }
        if form.hasHeavyTails {
            change[k - 1, k - 1] = exp(p[k - 1])
            p[k - 1] = 2 + exp(p[k - 1])
        }
        let backend = LinearAlgebra.defaultBackend
        covariance = backend.multiply(backend.multiply(change, transposeA: false, v, transposeB: false), transposeA: false, change, transposeB: true)
        parameters = p
        logLikelihood = end.value - Double(n) * log(scale)
        errors = e.map { $0.v * scale }
        variances = s.map { (form.kind == .egarch ? exp($0.v) : $0.v) * scale * scale }
    }

    /// The size |z| of EGARCH gives its likelihood a corner wherever an error is exactly 0, and the highest point can lie on one. Then that error is held at 0.
    private static func top(_ whole: DualObjective, _ form: VolatilityForm, _ z: [Double], _ starts: [[Double]], _ method: Optimizer.Method, _ isCancelled: @escaping @Sendable () -> Bool) throws -> (parameters: [Double], value: Double)? {
        if let end = try whole.climb(starts, most: 4, method, isCancelled) { return (end.parameters, end.value) }
        guard form.kind == .egarch else { return nil }
        let ranked = starts.map { ($0, whole.value(at: $0)) }.filter { $0.1.isFinite }.sorted { $0.1 > $1.1 }.prefix(4)
        let ends = Parallel.map(ranked.count, cost: 1_000_000) { Optimizer(method: method, isCancelled: isCancelled).maximize(whole, from: ranked[$0].0) }
        guard let near = ends.filter(\.value.isFinite).max(by: { $0.value < $1.value }), let e = run(form, z, near.parameters.map { Dual($0) })?.e else { return nil }
        let places = e.indices.sorted { abs(e[$0].v) < abs(e[$1].v) }.prefix(6)
        @Sendable func full(_ t: Int, _ p: [Dual]) -> [Dual] {
            var c = Dual(z[t + form.lags])
            for i in 0..<form.lags { c = c - z[t + form.lags - 1 - i] * p[i] }
            return [c] + p
        }
        let held = Parallel.map(places.count, cost: 1_000_000) { k -> (parameters: [Double], value: Double)? in
            let t = places[k], found = Optimizer(method: method, isCancelled: isCancelled).maximize(DualObjective(form.count - 1) { logLikelihood(form, z, full(t, $0)) }, from: Array(near.parameters.dropFirst()))
            return found.converged ? (full(t, found.parameters.map { Dual($0) }).map(\.v), found.value) : nil
        }
        if isCancelled() { throw CancellationError() }
        // Nothing that the free climb found may be higher.
        return held.compactMap { $0 }.max { $0.value < $1.value }.flatMap { $0.value >= near.value - 1e-9 ? $0 : nil }
    }

    /// From the curvature with every error on its side of zero.
    private static func covariance(_ form: VolatilityForm, _ z: [Double], _ p: [Double], signs: [Double]) throws -> Matrix {
        var information = DualObjective(form.count) { logLikelihood(form, z, $0, signs: form.isAsymmetric ? signs : nil) }.hessian(at: p)
        for i in 0..<form.count { for j in 0..<form.count { information[i, j].negate() } }
        return try LinearAlgebra.inversePositiveDefinite(information)
    }

    /// How much of a shock to the variance, or to its logarithm, is left after one step.
    var persistence: Double {
        let b = form.beta.reduce(0) { $0 + parameters[$1] }
        switch form.kind {
        case .garch: return b + form.alpha.reduce(0) { $0 + parameters[$1] }
        // Half of the errors are below zero.
        case .gjr: return b + form.alpha.reduce(0) { $0 + parameters[$1] } + form.gamma.reduce(0) { $0 + parameters[$1] } / 2
        case .egarch: return b
        }
    }

    /// Variances of the next errors. For EGARCH the exponential of the expected logarithm.
    private func variancesAhead(_ horizon: Int) -> [Double] {
        let p = parameters, n = errors.count, isLog = form.kind == .egarch
        var v = isLog ? variances.map { log($0) } : variances
        for h in 0..<horizon {
            var x = p[form.omega]
            for i in 0..<form.errors {
                let t = n + h - 1 - i, a = p[form.alpha.lowerBound + i], g = form.isAsymmetric ? p[form.gamma.lowerBound + i] : 0
                if isLog {
                    guard t < n else { continue }
                    let z = errors[t] / variances[t].squareRoot()
                    x += a * (abs(z) - expectedSize) + g * z
                } else {
                    x += t < n ? (a + (errors[t] < 0 ? g : 0)) * errors[t] * errors[t] : (a + g / 2) * v[t]
                }
            }
            for (j, b) in form.beta.enumerated() { x += p[b] * v[n + h - 1 - j] }
            v.append(x)
        }
        return v[n...].map { isLog ? exp($0) : $0 }
    }

    private var expectedSize: Double {
        Self.meanSize(form, parameters.enumerated().map { Dual(form.hasHeavyTails && $0.offset == parameters.count - 1 ? log($0.element - 2) : $0.element) }).v
    }

    func parts(_ data: SeriesData, _ horizon: Int) -> SeriesFit.Parts {
        let p = parameters, k = p.count, z95 = Distributions.normalQuantile(0.975), y = data.values
        func lag(_ name: String, _ i: Int) -> String { "\(name), lag \(i)" }
        let isLog = form.kind == .egarch
        let names = ["Constant"] + (1..<(form.lags + 1)).map { "AR \($0)" } + ["ω"] + (1...form.errors).map { lag(isLog ? "Size of the error" : "Squared error (α)", $0) }
            + (form.isAsymmetric ? (1...form.errors).map { lag(isLog ? "Sign of the error" : "Extra if below zero (γ)", $0) } : [])
            + (1..<(form.variances + 1)).map { lag(isLog ? "Log variance (β)" : "Variance (β)", $0) } + (form.hasHeavyTails ? ["Degrees of freedom (ν)"] : [])
        let estimates = (0..<k).map { i -> SeriesEstimate in
            let b = p[i], se = covariance[i, i].squareRoot(), part: SeriesEstimate.Part = i < form.omega ? .regression : .variance
            if form.hasHeavyTails, i == k - 1 {
                // ν is above 2, so its limits are set for log(ν − 2).
                let s = z95 * se / (b - 2)
                return SeriesEstimate(id: i, part: part, name: names[i], value: b, standardError: se, lower: 2 + (b - 2) * exp(-s), upper: 2 + (b - 2) * exp(s))
            }
            let isTested = i != form.omega
            return SeriesEstimate(id: i, part: part, name: names[i], value: b, standardError: se, statistic: isTested ? b / se : nil, pValue: isTested ? Distributions.normalTwoSidedP(b / se) : nil, lower: b - z95 * se, upper: b + z95 * se)
        }
        let blank = [Double?](repeating: nil, count: form.lags), phi = Array(p[1..<(1 + form.lags)]), ahead = variancesAhead(horizon)
        // The effects of an error on the later values.
        var psi = [1.0], levels = y, forecasts: [(mean: Double, deviation: Double)] = []
        for h in 0..<horizon {
            if h > 0 { psi.append(phi.enumerated().reduce(0) { $0 + ($1.offset < h ? $1.element * psi[h - 1 - $1.offset] : 0) }) }
            let m = phi.enumerated().reduce(p[0]) { $0 + $1.element * levels[y.count + h - 1 - $1.offset] }
            levels.append(m)
            forecasts.append((m, (0...h).reduce(0) { $0 + psi[h - $1] * psi[h - $1] * ahead[$1] }.squareRoot()))
        }
        let standard = zip(errors, variances).map { $0 / $1.squareRoot() }, rest = persistence
        var figures = [SeriesFigure(kind: .persistence, value: rest)]
        if rest > 0, rest < 1 {
            figures.append(.init(kind: .halfLife, value: log(0.5) / log(rest)))
            let long = p[form.omega] / (1 - rest)
            figures.append(.init(kind: .longRunDeviation, value: (isLog ? exp(long) : long).squareRoot()))
        }
        var parts = SeriesFit.Parts(model: .volatility(form), name: form.name, estimates: estimates, logLikelihood: logLikelihood, parameterCount: k, observations: errors.count, variance: variances.reduce(0, +) / Double(variances.count),
                                    fitted: blank + errors.enumerated().map { y[form.lags + $0.offset] - $0.element }, residuals: blank + standard.map { $0 }, forecasts: forecasts, fittedLags: form.lags, season: 1)
        parts.checks = Self.unevenErrors(standard).map { [$0] } ?? []
        parts.figures = figures
        parts.paths = [SeriesPath(id: 0, kind: .volatility, values: blank + variances.map { $0.squareRoot() }, ahead: ahead.map { $0.squareRoot() })]
        if form.hasHeavyTails {
            let nu = p[k - 1], unit = ((nu - 2) / nu).squareRoot()
            parts.reach = (Distributions.studentTwoSidedQuantile(0.2, df: nu) * unit, Distributions.studentTwoSidedQuantile(0.05, df: nu) * unit)
        }
        if rest >= 1 { parts.warnings.append(.volatilityNeverSettles) }
        return parts
    }

    /// Engle (1982): does the size of an error still depend on that of the ones before?
    static func unevenErrors(_ z: [Double]) -> SeriesCheck? {
        let n = z.count, lags = min(10, n / 5), q = z.map { $0 * $0 }, y = Array(q[lags...])
        guard lags > 0, n - lags > lags + 2, let fit = try? Tests.LeastSquares([[Double](repeating: 1, count: n - lags)] + (1...lags).map { l in (lags..<n).map { q[$0 - l] } }, y) else { return nil }
        let m = y.reduce(0, +) / Double(y.count), lm = Double(y.count) * (1 - fit.squares / y.reduce(0) { $0 + ($1 - m) * ($1 - m) })
        return SeriesCheck(kind: .unevenErrors(lags: lags), statistic: lm, pValue: Distributions.chiSquaredUpperP(lm, df: Double(lags)))
    }

    /// The model with the lowest AICc among those that are used most.
    static func best(_ data: SeriesData, lags: Int, _ isCancelled: @escaping @Sendable () -> Bool) throws -> (VolatilityFit, [SeriesFit.Candidate], Int) {
        let shapes: [(VolatilityForm.Kind, Int, Int)] = [(.garch, 1, 0), (.garch, 2, 0), (.garch, 1, 1), (.garch, 2, 1), (.garch, 1, 2), (.gjr, 1, 1), (.egarch, 1, 1)]
        let forms = [false, true].flatMap { heavy in shapes.map { VolatilityForm($0.0, errors: $0.1, variances: $0.2, lags: lags, hasHeavyTails: heavy) } }
        let fits = Parallel.map(forms.count, cost: 1_000_000) { i in isCancelled() ? nil : try? VolatilityFit(forms[i], data, method: .newtonRaphson, isCancelled) }
        if isCancelled() { throw CancellationError() }
        let good = fits.compactMap { $0 }.filter { $0.aicc.isFinite }.sorted { $0.aicc < $1.aicc }
        guard let best = good.first else { throw SeriesProblem("None of the volatility models fits this series. Usually its volatility does not change, so a model such as ARIMA is enough.") }
        return (best, good.prefix(8).enumerated().map { .init(id: $0, name: $1.form.name, parameters: $1.parameters.count, aicc: $1.aicc) }, forms.count)
    }
}
