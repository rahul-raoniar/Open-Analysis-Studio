import Foundation
import OASCore

/// An interrupted time series: a level and a trend that may change when something is introduced. Docs/Maths.md, section 33.
public struct InterventionForm: Equatable, Sendable, Codable {
    public enum Change: String, CaseIterable, Sendable, Codable { case levelAndSlope, level, slope }
    public enum Errors: String, CaseIterable, Sendable, Codable {
        /// Each error depends on the one before, by restricted maximum likelihood.
        case related
        /// Least squares with the standard errors of Newey and West.
        case neweyWest
        case independent
    }
    /// The first time with the intervention, as a place on the axis of the series. Of dates, any time in its period.
    public var start: Double
    public var change = Change.levelAndSlope
    public var errors = Errors.related
    /// For Newey and West; nil takes the usual number.
    public var lags: Int?
    /// Times from the start on during which the intervention is being introduced.
    public var transition = 0
    /// The length of a season whose times each have their own level.
    public var season: Int?
    public init(start: Double) { self.start = start }
}

struct InterruptedFit {
    let form: InterventionForm
    let data: SeriesData
    /// The first time that counts as after, past any transition.
    let start: Int
    let names: [String], columns: [[Double]]
    let y: [Double]
    /// Orthonormal columns with the same span, and the triangle that turns them into `columns`. All work is done on these, whatever the units.
    private let q: [[Double]], r: [[Double]]
    private let b: [Double], v: [[Double]]
    private let degrees: ([Double]) -> Double
    let autocorrelation: (value: Double, error: Double)?
    let variance: Double, logLikelihood: Double, rSquared: Double?, lags: Int?
    private var n: Int { y.count }
    private var k: Int { columns.count }

    init(_ form: InterventionForm, _ data: SeriesData) throws {
        let n = data.count
        let first = data.period.map { p in data.places.firstIndex { $0 >= p.start(of: p.index(of: form.start)) } } ?? data.places.firstIndex { $0 >= form.start }
        guard let first, form.transition >= 0 else { throw SeriesProblem("The intervention starts after the last value of the series.") }
        let start = first + form.transition
        guard first >= 2, n - start >= 2 else {
            throw SeriesProblem("The series needs at least two values before the intervention and two after it\(form.transition > 0 ? " and its introduction" : ""). It has \(first) before and \(max(0, n - start)) after.")
        }
        guard data.predictors.count <= 10 else { throw SeriesProblem("Choose at most 10 predictors.") }
        let isAfter = (0..<n).map { $0 >= start ? 1.0 : 0 }
        // (267)
        var names = ["Constant", "Trend before"], columns = [[Double](repeating: 1, count: n), (1...n).map(Double.init)]
        if form.change != .slope { names.append("Change in level"); columns.append(isAfter) }
        if form.change != .level { names.append("Change in slope"); columns.append((0..<n).map { Double(max(0, $0 - start)) }) }
        if let m = form.season {
            guard m >= 2, n >= 2 * m else { throw SeriesProblem("A season of \(m) needs at least two whole seasons.") }
            for s in 1..<m { names.append("Season \(s + 1)"); columns.append((0..<n).map { $0 % m == s ? 1 : 0 }) }
        }
        names += data.predictorNames
        columns += data.predictors
        for t in first..<start { names.append("Introduction, \(data.labels[t])"); columns.append((0..<n).map { $0 == t ? 1 : 0 }) }
        let k = columns.count
        guard n > k + 2 else { throw SeriesProblem("The series is too short for this model. It has \(n) values.") }
        // The comparison series is taken off, as a ratio if logarithms are used.
        let y = data.comparison.map { zip(data.values, $0).map(-) } ?? data.values
        (self.form, self.data, self.start, self.names, self.columns, self.y) = (form, data, start, names, columns, y)

        func dot(_ a: [Double], _ b: [Double]) -> Double { var s = 0.0; for i in a.indices { s += a[i] * b[i] }; return s }
        var q: [[Double]] = [], r = [[Double]](repeating: [Double](repeating: 0, count: k), count: k)
        for (j, column) in columns.enumerated() {
            var c = column
            let size = dot(c, c).squareRoot()
            for _ in 0..<2 { for (i, u) in q.enumerated() { let d = dot(u, c); r[i][j] += d; for t in 0..<n { c[t] -= d * u[t] } } }
            r[j][j] = dot(c, c).squareRoot()
            guard r[j][j] > 1e-9 * size else {
                throw SeriesProblem("“\(names[j])” is an exact combination of the other parts of the model, such as the trend, the change or the season. Leave it out.")
            }
            q.append(c.map { $0 / r[j][j] })
        }
        (self.q, self.r) = (q, r)
        var e = y, b = [Double](repeating: 0, count: k)
        for _ in 0..<2 { for (i, u) in q.enumerated() { let d = dot(u, e); b[i] += d; for t in 0..<n { e[t] -= d * u[t] } } }
        let squares = dot(e, e), size = y.reduce(0) { max($0, abs($1)) }, df = Double(n - k)
        guard squares > 1e-20 * size * size * Double(n) else { throw SeriesProblem("The model explains every value exactly, so there is nothing left to estimate.") }

        if form.errors != .related {
            autocorrelation = nil
            variance = squares / df
            logLikelihood = -Double(n) / 2 * (log(2 * .pi * squares / Double(n)) + 1)
            let mean = y.reduce(0, +) / Double(n), total = y.reduce(0) { $0 + ($1 - mean) * ($1 - mean) }
            rSquared = total > 0 ? 1 - squares / total : nil
            self.b = b
            degrees = { _ in df }
            if form.errors == .independent {
                lags = nil
                let s = squares / df
                v = (0..<k).map { i in (0..<k).map { i == $0 ? s : 0 } }
                return
            }
            // (221) with the whole matrix.
            let l = form.lags ?? Int(4 * pow(Double(n) / 100, 2.0 / 9))
            guard l >= 0, l < n else { throw SeriesProblem("The series is too short for this many lags.") }
            lags = l
            let scores = q.map { zip($0, e).map(*) }
            var middle = [[Double]](repeating: [Double](repeating: 0, count: k), count: k)
            for i in 0..<k { for j in 0..<k { for lag in 0...l {
                let weight = (1 - Double(lag) / Double(l + 1)) * Double(n) / df
                var s = 0.0
                for t in lag..<n { s += scores[i][t] * scores[j][t - lag] }
                middle[i][j] += weight * s
                if lag > 0 { middle[j][i] += weight * s }
            } } }
            v = middle
            return
        }

        // (271) to (274). P is 1 + ρ²·A − ρ·B, where A leaves out both ends and B holds the neighbours, so all products are found once.
        func inside(_ a: [Double], _ c: [Double]) -> Double { dot(a, c) - a[0] * c[0] - a[n - 1] * c[n - 1] }
        func beside(_ a: [Double], _ c: [Double]) -> Double { var s = 0.0; for t in 1..<n { s += a[t] * c[t - 1] + a[t - 1] * c[t] }; return s }
        let qa = q.map { u in q.map { inside(u, $0) } }, qb = q.map { u in q.map { beside(u, $0) } }
        let ea = q.map { inside($0, e) }, eb = q.map { beside($0, e) }, eea = inside(e, e), eeb = beside(e, e)
        struct State { var squares = 0.0, inverse: [[Double]] = [], shift: [Double] = [], logDeterminant = 0.0 }
        func state(_ rho: Double) -> State? {
            let a = (0..<k).map { i in (0..<k).map { (i == $0 ? 1 : 0) + rho * rho * qa[i][$0] - rho * qb[i][$0] } }, c = (0..<k).map { rho * rho * ea[$0] - rho * eb[$0] }
            guard let (inverse, logDeterminant) = Self.inverse(a) else { return nil }
            let shift = inverse.map { dot($0, c) }
            return State(squares: squares + rho * rho * eea - rho * eeb - dot(c, shift), inverse: inverse, shift: shift, logDeterminant: logDeterminant)
        }
        func likelihood(_ rho: Double, _ s: State) -> Double {
            -0.5 * (df * (log(2 * .pi * s.squares / df) + 1) - log(1 - rho * rho) + s.logDeterminant)
        }
        /// The first and second derivatives of P between two vectors, of which the shifted errors are e − Qb.
        func slopes(_ rho: Double, _ s: State) -> (squares: Double, trace: Double, j: [[Double]], cross: [Double]) {
            let j = (0..<k).map { i in (0..<k).map { 2 * rho * qa[i][$0] - qb[i][$0] } }, c = (0..<k).map { 2 * rho * ea[$0] - eb[$0] }
            let jb = j.map { dot($0, s.shift) }
            let first = 2 * rho * eea - eeb - 2 * dot(c, s.shift) + dot(s.shift, jb)
            return (first, (0..<k).reduce(0) { $0 + dot(s.inverse[$1], j[$1]) }, j, zip(c, jb).map(-))
        }
        func score(_ rho: Double) -> Double? {
            guard let s = state(rho), s.squares > 0 else { return nil }
            let d = slopes(rho, s)
            return -0.5 * (df * d.squares / s.squares + 2 * rho / (1 - rho * rho) + d.trace)
        }
        // The best of many places, and then the zero of the derivative between its neighbours.
        let limit = 0.999, grid = (-100...100).map { limit * (Double($0) / 100) }
        let heights = grid.map { rho in state(rho).map { likelihood(rho, $0) } ?? -.infinity }, best = heights.indices.max { heights[$0] < heights[$1] }!
        var low = grid[max(0, best - 1)], high = grid[min(grid.count - 1, best + 1)]
        guard let below = score(low), let above = score(high) else { throw SeriesProblem("The errors of this model depend on each other too strongly to be estimated.") }
        let rho: Double
        if below <= 0 { rho = low } else if above >= 0 { rho = high } else {
            for _ in 0..<200 where high - low > 1e-16 { let middle = (low + high) / 2; if (score(middle) ?? 0) > 0 { low = middle } else { high = middle } }
            rho = (low + high) / 2
        }
        guard let s = state(rho) else { throw SeriesProblem("The errors of this model depend on each other too strongly to be estimated.") }
        let s2 = s.squares / df, d = slopes(rho, s)
        // The second derivatives of (272) in ρ and log σ².
        let ja: [[Double]] = s.inverse.map { row in (0..<k).map { c in
            var sum = 0.0
            for m in 0..<k { sum += row[m] * d.j[m][c] }
            return sum
        } }
        var aTrace = 0.0, jj = 0.0
        for i in 0..<k {
            for m in 0..<k {
                aTrace += 2 * s.inverse[i][m] * qa[m][i]
                jj += ja[i][m] * ja[m][i]
            }
        }
        let qab = qa.map { dot($0, s.shift) }
        let crossed: [Double] = s.inverse.map { dot($0, d.cross) }
        let inner: Double = eea - 2 * dot(ea, s.shift) + dot(s.shift, qab)
        let second: Double = 2 * inner - 2 * dot(d.cross, crossed)
        let stationary: Double = 2 * (1 + rho * rho) / pow(1 - rho * rho, 2)
        let rr: Double = 0.5 * (second / s2 + stationary + aTrace - jj)
        let rs: Double = -0.5 * d.squares / s2, ss: Double = df / 2
        let determinant = rr * ss - rs * rs, isPeak = determinant > 0 && rr > 0
        let vq = s.inverse.map { $0.map { $0 * s2 } }
        self.b = zip(b, s.shift).map(+)
        v = vq
        variance = s2
        logLikelihood = likelihood(rho, s)
        (rSquared, lags) = (nil, nil)
        autocorrelation = (rho, isPeak ? (ss / determinant).squareRoot() : .nan)
        degrees = { w in
            guard isPeak else { return 2 }
            let u = vq.map { dot($0, w) }, value = dot(w, u)
            let g = -dot(u, d.j.map { dot($0, u) }) / s2
            return min(df, max(2, 2 * value * value * determinant / (g * g * ss - 2 * g * value * rs + value * value * rr)))
        }
    }

    /// By Cholesky, with the logarithm of the determinant.
    private static func inverse(_ a: [[Double]]) -> ([[Double]], Double)? {
        let k = a.count
        var l = [[Double]](repeating: [Double](repeating: 0, count: k), count: k), sum = 0.0
        for i in 0..<k { for j in 0...i {
            var s = a[i][j]
            for m in 0..<j { s -= l[i][m] * l[j][m] }
            if i == j { guard s > 0 else { return nil }; l[i][i] = s.squareRoot(); sum += log(s) } else { l[i][j] = s / l[j][j] }
        } }
        var inverse = [[Double]](repeating: [Double](repeating: 0, count: k), count: k)
        for c in 0..<k {
            var x = [Double](repeating: 0, count: k)
            for i in 0..<k { var s = i == c ? 1.0 : 0; for m in 0..<i { s -= l[i][m] * x[m] }; x[i] = s / l[i][i] }
            for i in (0..<k).reversed() { for m in (i + 1)..<max(k, i + 1) { x[i] -= l[m][i] * x[m] }; x[i] /= l[i][i] }
            for i in 0..<k { inverse[i][c] = x[i] }
        }
        return (inverse, sum)
    }

    /// A combination of the coefficients, with its error and the degrees of freedom of t.
    private func combination(_ w: [Double]) -> (value: Double, error: Double, df: Double) {
        // On the orthonormal columns: R′u = w.
        var u = w
        for i in 0..<k { for m in 0..<i { u[i] -= r[m][i] * u[m] }; u[i] /= r[i][i] }
        var value = 0.0, variance = 0.0
        for i in 0..<k { value += u[i] * b[i]; for j in 0..<k { variance += u[i] * v[i][j] * u[j] } }
        return (value, max(0, variance).squareRoot(), degrees(u))
    }

    private func estimate(_ id: Int, _ part: SeriesEstimate.Part, _ name: String, _ w: [Double]) -> SeriesEstimate {
        let c = combination(w), margin = Distributions.studentTwoSidedQuantile(0.05, df: c.df) * c.error
        return SeriesEstimate(id: id, part: part, name: name, value: c.value, standardError: c.error, statistic: c.value / c.error, pValue: Distributions.studentTwoSidedP(c.value / c.error, df: c.df),
                              lower: c.value - margin, upper: c.value + margin, degreesOfFreedom: c.df)
    }

    private func unit(_ i: Int) -> [Double] { (0..<k).map { $0 == i ? 1 : 0 } }
    private func row(_ t: Int) -> [Double] { columns.map { $0[t] } }
    /// The places of the change in level and in slope among the columns.
    private var changes: [Int] { Array(2..<(form.change == .levelAndSlope ? 4 : 3)) }
    private func withoutIt(_ z: [Double]) -> [Double] { z.indices.map { changes.contains($0) ? 0 : z[$0] } }

    func parts(_ data: SeriesData) -> SeriesFit.Parts {
        var all = names.indices.map { estimate($0, .regression, names[$0], unit($0)) }
        if form.change != .level { all.append(estimate(all.count, .effect, "Trend after", (0..<k).map { $0 == 1 || $0 == changes.last! ? 1 : 0 })) }
        let after = Array(start..<n), m = Double(after.count)
        let average = columns.map { c in after.reduce(0) { $0 + c[$1] } / m }
        // (268) and (269). With a change in slope alone there is none yet at the start.
        var effects: [(String, [Double])] = form.change == .slope ? [] : [(form.change == .level ? "Effect" : "Effect at \(data.labels[start])", row(start))]
        if form.change != .level { effects += [("Average effect, \(data.labels[start]) to \(data.labels[n - 1])", average), ("Effect at \(data.labels[n - 1])", row(n - 1))] }
        for (name, z) in effects { all.append(estimate(all.count, .effect, name, zip(z, withoutIt(z)).map(-))) }
        // (270), or the logarithm turned back. A difference of two series has no value to be a share of.
        for (name, z) in effects {
            let expected = withoutIt(z), w = zip(z, expected).map(-)
            if data.usesLogarithm {
                let e = estimate(all.count, .share, name, w), back = { (x: Double) in 100 * (exp(x) - 1) }
                all.append(SeriesEstimate(id: all.count, part: .share, name: name, value: back(e.value), standardError: 100 * exp(e.value) * e.standardError!,
                                          lower: back(e.lower!), upper: back(e.upper!), degreesOfFreedom: e.degreesOfFreedom))
            } else if data.comparison == nil {
                // For a change in level alone, in per cent of the average value expected without it.
                let base = form.change == .level ? withoutIt(average) : expected, level = combination(base).value
                guard level > 0 else { continue }
                let p = combination(w).value / level, e = estimate(all.count, .share, name, zip(w, base).map { 100 * ($0 - p * $1) / level })
                let margin = e.upper! - e.value
                all.append(SeriesEstimate(id: all.count, part: .share, name: name, value: 100 * p, standardError: e.standardError, lower: 100 * p - margin, upper: 100 * p + margin, degreesOfFreedom: e.degreesOfFreedom))
            }
        }
        if let a = autocorrelation { all.append(SeriesEstimate(id: all.count, part: .arma, name: "Autocorrelation ρ", value: a.value, standardError: a.error.isFinite ? a.error : nil)) }

        let level = (0..<n).map { t in combinationValue(row(t)) }, other = data.comparison ?? [Double](repeating: 0, count: n)
        let errors = zip(y, level).map(-), rho = autocorrelation?.value ?? 0
        let steps = errors.indices.map { t -> Double? in t == 0 ? errors[0] * (1 - rho * rho).squareRoot() : errors[t] - rho * errors[t - 1] }
        let back: (Double) -> Double = data.usesLogarithm ? { exp($0) } : { $0 }
        // What was expected without the intervention, from the first time with it on. Limits of a difference would not be those of the series.
        let expected = after.map { t -> (Double, Double, Double) in
            let c = combination(withoutIt(row(t))), margin = Distributions.studentTwoSidedQuantile(0.05, df: c.df) * c.error
            return (back(c.value + other[t]), back(c.value - margin + other[t]), back(c.value + margin + other[t]))
        }
        let gap = [Double?](repeating: nil, count: start)
        var path = SeriesPath(id: 0, kind: .expected, values: gap + expected.map { $0.0 })
        if data.comparison == nil { (path.lower, path.upper) = (gap + expected.map { $0.1 }, gap + expected.map { $0.2 }) }
        let effect = after.map { t in estimate(0, .effect, "", zip(row(t), withoutIt(row(t))).map(-)) }
        let isNone = { (t: Int) in form.change == .slope && t == 0 }
        let change = SeriesPath(id: 1, kind: .effect, values: gap + effect.map(\.value), lower: gap + effect.enumerated().map { isNone($0) ? 0 : $1.lower }, upper: gap + effect.enumerated().map { isNone($0) ? 0 : $1.upper })

        let title = switch form.errors {
        case .related: "AR(1) errors"
        case .neweyWest: "Newey–West errors, \(lags!) \(lags == 1 ? "lag" : "lags")"
        case .independent: "independent errors"
        }
        var used = form
        used.lags = lags
        var parts = SeriesFit.Parts(model: .interrupted(used), name: "Interrupted time series, \(title)", estimates: all, logLikelihood: logLikelihood, parameterCount: k + (autocorrelation == nil ? 1 : 2),
                                    observations: n, variance: variance, fitted: zip(level, other).map(+), residuals: steps, forecasts: [], fittedLags: autocorrelation == nil ? 0 : 1, season: form.season ?? 1)
        (parts.rSquared, parts.paths) = (rSquared, [path, change])
        if abs(rho) > 0.95 { parts.warnings.append(.autoregressionNearLimit) }
        return parts
    }

    private func combinationValue(_ w: [Double]) -> Double {
        var u = w, value = 0.0
        for i in 0..<k { for m in 0..<i { u[i] -= r[m][i] * u[m] }; u[i] /= r[i][i]; value += u[i] * b[i] }
        return value
    }
}
