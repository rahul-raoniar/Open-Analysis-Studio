import Foundation
import OASCore

/// A model of exponential smoothing, named by its error, trend and season as in ETS(A, Ad, M).
public struct SmoothingForm: Equatable, Hashable, Sendable, Codable {
    public enum Trend: String, CaseIterable, Sendable, Codable { case none = "N", additive = "A", damped = "Ad" }
    public enum Season: String, CaseIterable, Sendable, Codable { case none = "N", additive = "A", multiplicative = "M" }
    /// Errors that grow with the level of the series.
    public var hasRelativeErrors: Bool
    public var trend: Trend
    public var seasonal: Season
    /// The length of the season. 1 if there is none.
    public var season: Int
    public init(relativeErrors: Bool = false, trend: Trend = .none, seasonal: Season = .none, season: Int = 1) {
        (hasRelativeErrors, self.trend, self.seasonal, self.season) = (relativeErrors, trend, seasonal, seasonal == .none ? 1 : season)
    }
    public var text: String { "ETS(\(hasRelativeErrors ? "M" : "A"), \(trend.rawValue), \(seasonal.rawValue))" }
    /// Seasonal factors with errors of equal size have no stable forecasts variances, so they are not offered.
    public var isAllowed: Bool { hasRelativeErrors || seasonal != .multiplicative }

    var smoothingCount: Int { 1 + (trend == .none ? 0 : 1) + (seasonal == .none ? 0 : 1) + (trend == .damped ? 1 : 0) }
    var stateCount: Int { 1 + (trend == .none ? 0 : 1) + (seasonal == .none ? 0 : season - 1) }
    /// Smoothing parameters, first states and the variance.
    var parameterCount: Int { smoothingCount + stateCount + 1 }
}

/// Estimated by maximum likelihood together with the first states (Hyndman, Koehler, Snyder & Grose 2002).
struct SmoothingFit {
    /// α, β, γ and φ. Those that a model does not have are 0, or 1 for φ.
    struct Smoothing: Equatable { var alpha = 0.0, beta = 0.0, gamma = 0.0, phi = 1.0 }
    struct State { var level: Double, slope: Double, seasonal: [Double] }

    let form: SmoothingForm
    let smoothing: Smoothing
    let start: State, end: State
    let logLikelihood: Double, variance: Double
    let fitted: [Double], residuals: [Double]
    var aicc: Double { SeriesFit.aicc(logLikelihood, form.parameterCount, fitted.count) }

    /// A part of the limits 0 ≤ α ≤ 1, 0 ≤ β ≤ α, 0 ≤ γ ≤ 1 − α, 0.8 ≤ φ ≤ 0.98, on which some parameters are held.
    struct Face: Hashable {
        enum Hold: Hashable { case free, low, high }
        var alpha = Hold.free, beta = Hold.free, gamma = Hold.free, phi = Hold.free
    }

    struct Objective: OASCore.Objective {
        let form: SmoothingForm
        let y: [Double]
        var face = Face()

        private var hasTrend: Bool { form.trend != .none }
        private var hasSeason: Bool { form.seasonal != .none }
        private var isFree: [Bool] { [face.alpha == .free, hasTrend && face.beta == .free, hasSeason && face.gamma == .free, form.trend == .damped && face.phi == .free] }
        var parameterCount: Int { isFree.count { $0 } + form.stateCount }

        func smoothing(_ p: [Double]) -> Smoothing {
            var s = Smoothing(), i = 0
            func next(_ isFree: Bool) -> Double? { if isFree { i += 1; return p[i - 1] } else { return nil } }
            let free = isFree
            s.alpha = next(free[0]) ?? (face.alpha == .low ? 0 : 1)
            if hasTrend { s.beta = next(free[1]) ?? (face.beta == .low ? 0 : s.alpha) }
            if hasSeason { s.gamma = next(free[2]) ?? (face.gamma == .low ? 0 : 1 - s.alpha) }
            if form.trend == .damped { s.phi = next(free[3]) ?? (face.phi == .low ? 0.8 : 0.98) }
            return s
        }

        func state(_ p: [Double]) -> State {
            var rest = p.suffix(form.stateCount)
            let level = rest.removeFirst(), slope = hasTrend ? rest.removeFirst() : 0
            guard hasSeason else { return State(level: level, slope: slope, seasonal: []) }
            let total = form.seasonal == .additive ? 0 : Double(form.season)
            return State(level: level, slope: slope, seasonal: Array(rest) + [total - rest.reduce(0, +)])
        }

        func parameters(_ s: Smoothing, _ x: State) -> [Double] {
            zip([s.alpha, s.beta, s.gamma, s.phi], isFree).compactMap { $1 ? $0 : nil } + [x.level] + (hasTrend ? [x.slope] : []) + x.seasonal.dropLast()
        }

        static func isAllowed(_ s: Smoothing, _ form: SmoothingForm) -> Bool {
            s.alpha >= 0 && s.alpha <= 1 && s.beta >= 0 && s.beta <= s.alpha && s.gamma >= 0 && s.gamma <= 1 - s.alpha && (form.trend != .damped || s.phi >= 0.8 && s.phi <= 0.98)
        }

        struct Run {
            var value = -Double.infinity, variance = 0.0, end: State
            var fitted: [Double] = [], errors: [Double] = [], levels: [Double] = [], slopes: [Double] = [], seasons: [Double] = []
            init(end: State) { self.end = end }
        }

        /// Goes through the series once. Errors are relative if the model has such errors.
        func run(_ s: Smoothing, _ start: State) -> Run? {
            let m = form.season, isRelative = form.hasRelativeErrors, multiplies = form.seasonal == .multiplicative
            var out = Run(end: start), logs = 0.0, squares = 0.0, x = start
            out.fitted.reserveCapacity(y.count); out.errors.reserveCapacity(y.count); out.levels.reserveCapacity(y.count); out.slopes.reserveCapacity(y.count); out.seasons.reserveCapacity(y.count)
            for (t, v) in y.enumerated() {
                let old = hasSeason ? x.seasonal[t % m] : multiplies ? 1 : 0, q = x.level + s.phi * x.slope, mu = multiplies ? q * old : q + old
                if isRelative || multiplies { guard mu > 0, q > 0, !multiplies || old > 0 else { return nil } }
                out.levels.append(x.level); out.slopes.append(x.slope); out.seasons.append(old); out.fitted.append(mu)
                let e = v - mu, r = multiplies ? old : 1
                x.level = q + s.alpha * e / r
                if hasTrend { x.slope = s.phi * x.slope + s.beta * e / r }
                if hasSeason { x.seasonal[t % m] = old + s.gamma * e / (multiplies ? q : 1) }
                let error = isRelative ? e / mu : e
                out.errors.append(error)
                squares += error * error
                if isRelative { logs += log(mu) }
            }
            let n = Double(y.count)
            out.variance = squares / n
            guard out.variance > 0, out.variance.isFinite else { return nil }
            out.value = -n / 2 * (log(2 * .pi * out.variance) + 1) - logs
            out.end = x
            return out
        }

        func value(at p: [Double]) -> Double {
            let s = smoothing(p)
            return Self.isAllowed(s, form) ? run(s, state(p))?.value ?? -.infinity : -.infinity
        }

        /// By the chain rule from the last time back to the first. Also used just outside the limits, for differences.
        func full(_ p: [Double]) -> (smoothing: [Double], state: [Double])? {
            let s = smoothing(p)
            guard let run = run(s, state(p)) else { return nil }
            let m = form.season, isRelative = form.hasRelativeErrors, multiplies = form.seasonal == .multiplicative, v = run.variance
            var level = 0.0, slope = 0.0, seasonal = [Double](repeating: 0, count: hasSeason ? m : 0), d = [0.0, 0, 0, 0]
            for t in y.indices.reversed() {
                let b = run.slopes[t], old = run.seasons[t], mu = run.fitted[t], q = run.levels[t] + s.phi * b, e = y[t] - mu, error = run.errors[t]
                let r = multiplies ? old : 1, r2 = multiplies ? q : 1, later = hasSeason ? seasonal[t % m] : 0
                let byError = -error / v / (isRelative ? mu : 1) + (level * s.alpha + slope * s.beta) / r + later * s.gamma / r2
                let byMean = (isRelative ? error * error / (v * mu) - 1 / mu : 0) - byError
                d[0] += level * e / r
                d[1] += slope * e / r
                d[2] += later * e / r2
                var byQ = level, bySeason = later
                if multiplies {
                    bySeason -= (level * s.alpha + slope * s.beta) * e / (old * old)
                    byQ -= later * s.gamma * e / (q * q)
                }
                byQ += byMean * (multiplies ? old : 1)
                bySeason += byMean * (multiplies ? q : 1)
                d[3] += (byQ + slope) * b
                slope = (byQ + slope) * s.phi
                level = byQ
                if hasSeason { seasonal[t % m] = bySeason }
            }
            return (d, [level] + (hasTrend ? [slope] : []) + seasonal.dropLast().map { $0 - seasonal.last! })
        }

        func gradient(at p: [Double]) -> [Double] {
            guard let (d, state) = full(p) else { return [Double](repeating: .nan, count: parameterCount) }
            // Held parameters that move with α.
            let alpha = d[0] + (hasTrend && face.beta == .high ? d[1] : 0) - (hasSeason && face.gamma == .high ? d[2] : 0)
            return zip([alpha, d[1], d[2], d[3]], isFree).compactMap { $1 ? $0 : nil } + state
        }
    }

    init(_ form: SmoothingForm, _ data: SeriesData, method: Optimizer.Method = .newtonRaphson, _ isCancelled: @escaping @Sendable () -> Bool) throws {
        let y = data.values, n = y.count
        guard data.predictors.isEmpty else { throw SeriesProblem("Exponential smoothing has no predictors. Use an ARIMA model for them.") }
        guard form.isAllowed else { throw SeriesProblem("A multiplicative season needs multiplicative errors.") }
        guard form.seasonal == .none || (2...60).contains(form.season) else { throw SeriesProblem("The season must have between 2 and 60 steps.") }
        guard form.seasonal == .none || n >= 2 * form.season + 2 else { throw SeriesProblem("A seasonal model needs at least two full seasons and two more values.") }
        guard n > form.parameterCount + 1 else { throw SeriesProblem("The series is too short for this model. It has \(n) values.") }
        if form.hasRelativeErrors || form.seasonal == .multiplicative {
            guard y.allSatisfy({ $0 > 0 }) else { throw SeriesProblem("Multiplicative errors and seasons need values above 0, and “\(data.name)” has others. Choose additive ones.") }
        }
        let first = Self.firstState(form, y)
        var optimizer = Optimizer(method: method, isCancelled: isCancelled)
        optimizer.maxIterations = 80
        var best: (value: Double, face: Face, p: [Double])?
        for alpha in [0.3, 0.8, 0.05] {
            let begin = Smoothing(alpha: alpha, beta: form.trend == .none ? 0 : 0.2 * alpha, gamma: form.seasonal == .none ? 0 : 0.3 * (1 - alpha), phi: form.trend == .damped ? 0.9 : 1)
            // The likelihood can have one peak inside the limits and a higher one at β = 0 or γ = 0, so a climb starts on each of these.
            var faces = [Face()]
            if form.trend != .none { faces += faces.map { var f = $0; f.beta = .low; return f } }
            if form.seasonal != .none { faces += faces.map { var f = $0; f.gamma = .low; return f } }
            var waiting = faces.map { ($0, begin, first) }, seen = Set(faces)
            while let (face, s, x) = waiting.popLast() {
                if isCancelled() { throw CancellationError() }
                let objective = Objective(form: form, y: y, face: face), found = optimizer.maximize(objective, from: objective.parameters(s, x))
                let isValid = found.status != .invalidStart && found.value.isFinite
                let p = isValid ? found.parameters : objective.parameters(s, x), now = objective.smoothing(p), state = objective.state(p)
                if found.converged {
                    if best == nil || found.value > best!.value + 1e-9 { best = (found.value, face, p) }
                    // At a held parameter the likelihood may rise into the allowed region.
                    for open in Self.release(objective, p) where seen.insert(open.0).inserted { waiting.append((open.0, open.1, state)) }
                } else {
                    for side in Self.sides(form, face, now) where seen.insert(side).inserted { waiting.append((side, now, state)) }
                }
            }
        }
        if isCancelled() { throw CancellationError() }
        guard let best else { throw SeriesProblem("No estimates were found for \(form.text). Try a simpler model.") }
        let objective = Objective(form: form, y: y, face: best.face), s = objective.smoothing(best.p), x = objective.state(best.p), run = objective.run(s, x)!
        (self.form, smoothing, start, end, logLikelihood, variance, fitted, residuals) = (form, s, x, run.end, run.value, run.variance, run.fitted, run.errors)
    }

    /// The faces next to a point where a climb ended without a top: those of the limits that are close, or all if none is.
    private static func sides(_ form: SmoothingForm, _ face: Face, _ s: Smoothing) -> [Face] {
        var near: [Face] = [], all: [Face] = []
        func add(_ distance: Double, _ change: (inout Face) -> Void) {
            var f = face
            change(&f)
            all.append(f)
            if distance < 0.02 { near.append(f) }
        }
        if face.alpha == .free {
            add(s.alpha) { $0.alpha = .low; $0.beta = .low }
            add(1 - s.alpha) { $0.alpha = .high; $0.gamma = .low }
        }
        if form.trend != .none, face.beta == .free {
            add(s.beta) { $0.beta = .low }
            add(s.alpha - s.beta) { $0.beta = .high }
        }
        if form.seasonal != .none, face.gamma == .free {
            add(s.gamma) { $0.gamma = .low }
            add(1 - s.alpha - s.gamma) { $0.gamma = .high }
        }
        if form.trend == .damped, face.phi == .free {
            add(s.phi - 0.8) { $0.phi = .low }
            add(0.98 - s.phi) { $0.phi = .high }
        }
        return near.isEmpty ? all : near
    }

    private static func release(_ o: Objective, _ p: [Double]) -> [(Face, Smoothing)] {
        guard let d = o.full(p)?.smoothing else { return [] }
        let s = o.smoothing(p), face = o.face, small = 1e-6
        var open: [(Face, Smoothing)] = []
        func add(_ change: (inout Face, inout Smoothing) -> Void) {
            var (f, v) = (face, s)
            change(&f, &v)
            if Objective.isAllowed(v, o.form) { open.append((f, v)) }
        }
        if o.form.trend != .none, face.beta == .low, face.alpha != .low, d[1] > small { add { $0.beta = .free; $1.beta = min(0.01, s.alpha / 2) } }
        if o.form.trend != .none, face.beta == .high, d[1] < -small { add { $0.beta = .free; $1.beta = 0.95 * s.alpha } }
        if o.form.seasonal != .none, face.gamma == .low, face.alpha != .high, d[2] > small { add { $0.gamma = .free; $1.gamma = min(0.01, (1 - s.alpha) / 2) } }
        if o.form.seasonal != .none, face.gamma == .high, d[2] < -small { add { $0.gamma = .free; $1.gamma = 0.95 * (1 - s.alpha) } }
        if o.form.trend == .damped, face.phi == .low, d[3] > small { add { $0.phi = .free; $1.phi = 0.81 } }
        if o.form.trend == .damped, face.phi == .high, d[3] < -small { add { $0.phi = .free; $1.phi = 0.97 } }
        if face.alpha == .low, d[0] > small { add { $0.alpha = .free; $1.alpha = min(0.01, (1 - s.gamma) / 2) } }
        if face.alpha == .high, d[0] < -small { add { $0.alpha = .free; $1.alpha = 0.99; $1.beta = min(s.beta, 0.98) } }
        return open
    }

    /// Seasonal figures from a moving average over the first seasons and a line through the first ten values without them, as in the paper.
    private static func firstState(_ form: SmoothingForm, _ y: [Double]) -> State {
        let m = form.season
        var seasonal: [Double] = [], adjusted = y
        if form.seasonal != .none {
            let isProduct = form.seasonal == .multiplicative, early = Array(y.prefix(4 * m + 1)), half = m / 2
            var sums = [Double](repeating: 0, count: m), counts = sums
            for t in half..<max(half, early.count - half) {
                var trend = 0.0
                for j in -half...half { trend += early[t + j] * (m % 2 == 0 && abs(j) == half ? 0.5 : 1) }
                trend /= Double(m)
                sums[t % m] += isProduct ? early[t] / trend : early[t] - trend
                counts[t % m] += 1
            }
            seasonal = zip(sums, counts).map { $1 > 0 ? $0 / $1 : isProduct ? 1 : 0 }
            let mean = seasonal.reduce(0, +) / Double(m)
            seasonal = seasonal.map { isProduct ? max(0.05, $0 / mean) : $0 - mean }
            adjusted = y.enumerated().map { isProduct ? $1 / seasonal[$0 % m] : $1 - seasonal[$0 % m] }
        }
        let count = min(y.count, max(10, form.seasonal == .none ? 10 : 2 * m)), x = (1...count).map(Double.init), part = Array(adjusted.prefix(count))
        let mx = x.reduce(0, +) / Double(count), my = part.reduce(0, +) / Double(count)
        let slope = zip(x, part).reduce(0) { $0 + ($1.0 - mx) * ($1.1 - my) } / x.reduce(0) { $0 + ($1 - mx) * ($1 - mx) }
        guard form.trend != .none else { return State(level: my, slope: 0, seasonal: seasonal) }
        var level = my - slope * mx
        // Relative errors need a path above 0.
        if form.hasRelativeErrors, level <= 0 || level + slope * Double(count) <= 0 { level = my; return State(level: level, slope: 0, seasonal: seasonal) }
        return State(level: level, slope: slope, seasonal: seasonal)
    }

    // MARK: Results

    func parts(_ data: SeriesData, _ horizon: Int) -> SeriesFit.Parts {
        var estimates: [SeriesEstimate] = []
        func add(_ part: SeriesEstimate.Part, _ name: String, _ value: Double) { estimates.append(.init(id: estimates.count, part: part, name: name, value: value)) }
        add(.smoothing, "α (level)", smoothing.alpha)
        if form.trend != .none { add(.smoothing, "β (slope)", smoothing.beta) }
        if form.seasonal != .none { add(.smoothing, "γ (season)", smoothing.gamma) }
        if form.trend == .damped { add(.smoothing, "φ (damping)", smoothing.phi) }
        add(.start, "First level", start.level)
        if form.trend != .none { add(.start, "First slope", start.slope) }
        for (i, s) in start.seasonal.enumerated() { add(.start, "Season \(i + 1)", s) }
        return .init(model: .smoothing(form), name: form.text, estimates: estimates, logLikelihood: logLikelihood, parameterCount: form.parameterCount, observations: fitted.count, variance: variance,
                     fitted: fitted.map { $0 }, residuals: residuals.map { $0 }, forecasts: forecast(horizon), fittedLags: 0, season: form.seasonal == .none ? data.suggestedSeason ?? 1 : form.season)
    }

    /// Point forecasts, and standard deviations by the formulas of Hyndman, Koehler, Ord & Snyder (2005), or by exact moments for seasonal factors.
    private func forecast(_ horizon: Int) -> [(mean: Double, deviation: Double)] {
        let n = fitted.count, m = form.season, s = smoothing
        var means: [Double] = [], damp = 0.0
        for h in 1...horizon {
            damp += pow(s.phi, Double(h))
            let q = end.level + damp * end.slope, k = (n + h - 1) % m
            means.append(form.seasonal == .none ? q : form.seasonal == .additive ? q + end.seasonal[k] : q * end.seasonal[k])
        }
        if form.seasonal == .multiplicative { return zip(means, productDeviations(horizon)).map { ($0, $1) } }
        // The weight of an error j steps earlier.
        var sum = 0.0
        let c = (1...horizon).map { j -> Double in
            sum += pow(s.phi, Double(j))
            return s.alpha + (form.trend == .none ? 0 : s.beta * sum) + (form.seasonal != .none && j % m == 0 ? s.gamma : 0)
        }
        var squares: [Double] = []
        return means.enumerated().map { i, mean in
            let before = (0..<i).reduce(0.0) { $0 + c[$1] * c[$1] * (form.hasRelativeErrors ? squares[i - 1 - $1] : 1) }
            guard form.hasRelativeErrors else { return (mean, (variance * (1 + before)).squareRoot()) }
            let square = mean * mean + variance * before
            squares.append(square)
            return (mean, ((1 + variance) * square - mean * mean).squareRoot())
        }
    }

    /// Level and slope form a vector u and the season a vector z, both multiplied by matrices that hold the same error ε. So P = u zᵀ follows a linear
    /// recursion with coefficients in 1, ε and ε², and its second moments follow exactly from E ε² = σ² and E ε⁴ = 3σ⁴.
    private func productDeviations(_ horizon: Int) -> [Double] {
        let n = fitted.count, m = form.season, s = smoothing, size = 2 * m
        // z[0] is the figure of the next time.
        let u = [end.level, end.slope], z = (0..<m).map { end.seasonal[(n + $0) % m] }
        // u' = (F + G ε) u with a level and a slope; z' moves each figure one place on and puts z[0] (1 + γ ε) last.
        let f = [[1, s.phi], [0, form.trend == .none ? 0 : s.phi]], g = [[s.alpha, s.alpha * s.phi], [s.beta, s.beta * s.phi]]
        typealias Square = [[Double]]
        func apply(_ v: [Double], _ order: Int) -> [Double] {
            // P' for the part with εᵒʳᵈᵉʳ, where P[2k + i] = u[i] z[k].
            var out = [Double](repeating: 0, count: size)
            func add(_ a: [[Double]], _ k: Int, _ to: Int, _ w: Double) { for i in 0..<2 { out[2 * to + i] += w * (a[i][0] * v[2 * k] + a[i][1] * v[2 * k + 1]) } }
            switch order {
            case 0: for k in 0..<m { add(f, k, (k + m - 1) % m, 1) }
            case 1:
                for k in 0..<m { add(g, k, (k + m - 1) % m, 1) }
                add(f, 0, m - 1, s.gamma)
            default: add(g, 0, m - 1, s.gamma)
            }
            return out
        }
        /// A S Bᵀ for two of the parts.
        func sandwich(_ x: Square, _ a: Int, _ b: Int) -> Square {
            let half = x.map { apply($0, b) }
            var out = Square(repeating: [Double](repeating: 0, count: size), count: size)
            for j in 0..<size { let column = apply(half.map { $0[j] }, a); for i in 0..<size { out[i][j] = column[i] } }
            return out
        }
        let p = (0..<size).map { u[$0 % 2] * z[$0 / 2] }, v = variance
        var mean = p, second = p.map { a in p.map { a * $0 } }
        return (1...horizon).map { _ in
            // y = (level + φ slope) z[0] (1 + ε)
            let w = [1, s.phi], expected = w[0] * mean[0] + w[1] * mean[1]
            let square = w[0] * w[0] * second[0][0] + 2 * w[0] * w[1] * second[0][1] + w[1] * w[1] * second[1][1]
            let deviation = max(0, (1 + v) * square - expected * expected).squareRoot()
            mean = zip(apply(mean, 0), apply(mean, 2)).map { $0 + v * $1 }
            let s00 = sandwich(second, 0, 0), s11 = sandwich(second, 1, 1), s02 = sandwich(second, 0, 2), s22 = sandwich(second, 2, 2)
            for i in 0..<size { for j in 0..<size { second[i][j] = s00[i][j] + v * (s11[i][j] + s02[i][j] + s02[j][i]) + 3 * v * v * s22[i][j] } }
            return deviation
        }
    }

    // MARK: Automatic choice

    static func forms(season m: Int, isPositive: Bool) -> [SmoothingForm] {
        (isPositive ? [false, true] : [false]).flatMap { relative in
            SmoothingForm.Trend.allCases.flatMap { trend in
                (m > 1 ? SmoothingForm.Season.allCases : [.none]).map { SmoothingForm(relativeErrors: relative, trend: trend, seasonal: $0, season: m) }
            }
        }.filter(\.isAllowed)
    }

    static func best(_ data: SeriesData, season: Int, _ isCancelled: @escaping @Sendable () -> Bool) throws -> (SmoothingFit, [SeriesFit.Candidate], Int) {
        let forms = forms(season: data.count >= 2 * season + 2 ? season : 1, isPositive: data.values.allSatisfy { $0 > 0 })
        let fits = Parallel.map(forms.count, cost: 1_000_000) { i in isCancelled() ? nil : try? SmoothingFit(forms[i], data, isCancelled) }
        if isCancelled() { throw CancellationError() }
        let good = fits.compactMap { $0 }.filter(\.aicc.isFinite).sorted { $0.aicc < $1.aicc }
        guard let best = good.first else { return (try SmoothingFit(SmoothingForm(), data, isCancelled), [], forms.count) }
        return (best, good.prefix(8).enumerated().map { .init(id: $0, name: $1.form.text, parameters: $1.form.parameterCount, aicc: $1.aicc) }, forms.count)
    }
}
