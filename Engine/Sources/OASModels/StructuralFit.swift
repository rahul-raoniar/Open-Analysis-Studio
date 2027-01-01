import Foundation
import OASCore

/// The parts that a series is the sum of, each changing in its own way (Harvey 1989).
public struct StructuralForm: Equatable, Hashable, Sendable, Codable {
    public enum Trend: String, CaseIterable, Sendable, Codable {
        /// A level that wanders.
        case level
        /// A level and a slope that both wander.
        case slope
        /// A level that follows a wandering slope without jumps of its own.
        case smooth
    }
    public var trend: Trend
    /// The length of the season. 1 if there is none.
    public var season = 1
    /// The coefficients of the predictors wander too.
    public var changesCoefficients = false
    public init(_ trend: Trend, season: Int = 1, changesCoefficients: Bool = false) { (self.trend, self.season, self.changesCoefficients) = (trend, season, changesCoefficients) }

    public var name: String {
        let base = switch trend {
        case .level: "Local level"
        case .slope: "Local linear trend"
        case .smooth: "Smooth trend"
        }
        return base + (season > 1 ? " with season [\(season)]" : "") + (changesCoefficients ? ", changing coefficients" : "")
    }
}

/// A structural time series model by exact diffuse maximum likelihood (Koopman 1997; Durbin & Koopman 2012).
struct StructuralFit {
    /// y = Zₜα + ε with α moving on by T and by errors whose standard deviations are parameters. The first parameter is that of ε.
    struct Shape: Sendable {
        let form: StructuralForm
        let x: [[Double]]
        let hasSlope: Bool, seasonStart: Int, effectStart: Int, size: Int
        /// The state that each parameter but the first moves.
        let moved: [Int]

        init(_ form: StructuralForm, _ x: [[Double]]) {
            (self.form, self.x) = (form, x)
            hasSlope = form.trend != .level
            seasonStart = hasSlope ? 2 : 1
            effectStart = seasonStart + form.season - 1
            size = effectStart + x.count
            moved = (form.trend == .smooth ? [] : [0]) + (hasSlope ? [1] : []) + (form.season > 1 ? [seasonStart] : []) + (form.changesCoefficients ? Array(effectStart..<size) : [])
        }
        var parameterCount: Int { 1 + moved.count }

        /// The states that make up the value at a time, with their weights.
        func weights(_ t: Int, _ x: (Int) -> Double) -> [(Int, Double)] { [(0, 1)] + (form.season > 1 ? [(seasonStart, 1)] : []) + (effectStart..<size).map { ($0, x($0 - effectStart)) } }
        func weights(_ t: Int) -> [(Int, Double)] { weights(t) { x[$0][t] } }
        /// The next states as sums of the present ones.
        var moves: [[(Int, Double)]] {
            (0..<size).map { i in
                if i == 0 { return hasSlope ? [(0, 1), (1, 1)] : [(0, 1)] }
                if i == seasonStart, form.season > 1 { return (seasonStart..<effectStart).map { ($0, -1) } }
                if i > seasonStart, i < effectStart { return [(i - 1, 1)] }
                return [(i, 1)]
            }
        }
    }

    /// The Kalman filter with an exact start from unknown states. Nil where it has no value, or if the values cannot tell all states apart.
    private static func logLikelihood(_ s: Shape, _ y: [Double], _ p: [Dual]) -> Dual? {
        let d = s.size, moves = s.moves, noise = p[0] * p[0]
        var a = [Dual](repeating: Dual(0), count: d), cov = [Dual](repeating: Dual(0), count: d * d), wide = [Double](repeating: 0, count: d * d), rest = d, sum = Dual(0)
        for i in 0..<d { wide[i * d + i] = 1 }
        var m = a, wideM = [Double](repeating: 0, count: d), next = cov, nextWide = wide
        for t in y.indices {
            let z = s.weights(t)
            var v = Dual(y[t])
            for (j, w) in z { v = v - w * a[j] }
            var f = noise
            for i in 0..<d {
                var q = Dual(0)
                for (j, w) in z { q += w * cov[i * d + j] }
                m[i] = q
            }
            for (j, w) in z { f += w * m[j] }
            var known = 0.0
            if rest > 0 {
                for i in 0..<d { wideM[i] = z.reduce(0) { $0 + $1.1 * wide[i * d + $1.0] } }
                known = z.reduce(0) { $0 + $1.1 * wideM[$1.0] }
            }
            if rest > 0, known > 1e-9 * z.reduce(0, { $0 + $1.1 * $1.1 }) {
                sum += Dual(-0.5 * log(2 * .pi * known))
                for i in 0..<d { a[i] += (wideM[i] / known) * v }
                let g = (1 / (known * known)) * f
                for i in 0..<d { for j in 0...i {
                    let c = cov[i * d + j] + (wideM[i] * wideM[j]) * g - (1 / known) * (wideM[j] * m[i] + wideM[i] * m[j])
                    cov[i * d + j] = c; cov[j * d + i] = c
                    let w = wide[i * d + j] - wideM[i] * wideM[j] / known
                    wide[i * d + j] = w; wide[j * d + i] = w
                } }
                rest -= 1
            } else {
                guard f.v > 1e-14 else { return nil }
                sum += -0.5 * (Dual(log(2 * .pi)) + f.logarithm + v * v / f)
                let gain = v / f
                for i in 0..<d { a[i] += m[i] * gain }
                for i in 0..<d { let c = m[i] / f; for j in 0...i { let e = cov[i * d + j] - c * m[j]; cov[i * d + j] = e; cov[j * d + i] = e } }
            }
            // One step on.
            let old = a
            for i in 0..<d { a[i] = moves[i].reduce(Dual(0)) { $0 + $1.1 * old[$1.0] } }
            for i in 0..<d { for j in 0..<d { var q = Dual(0); for (k, w) in moves[i] { q += w * cov[k * d + j] }; next[i * d + j] = q } }
            for i in 0..<d { for j in 0...i { var q = Dual(0); for (k, w) in moves[j] { q += w * next[i * d + k] }; cov[i * d + j] = q; cov[j * d + i] = q } }
            for (k, i) in s.moved.enumerated() { cov[i * d + i] += p[1 + k] * p[1 + k] }
            if rest > 0 {
                for i in 0..<d { for j in 0..<d { nextWide[i * d + j] = moves[i].reduce(0) { $0 + $1.1 * wide[$1.0 * d + j] } } }
                for i in 0..<d { for j in 0..<d { wide[i * d + j] = moves[j].reduce(0) { $0 + $1.1 * nextWide[i * d + $1.0] } } }
            }
        }
        return rest == 0 ? sum : nil
    }

    /// The series less its mean and in units of its changes, and the predictors in units of their size. Large numbers would blur which states are known.
    let shape: Shape
    let y: [Double]
    let mean: Double, scale: Double, sizes: [Double]
    /// Standard deviations, and their standard errors where they are not zero, on that scale.
    let deviations: [Double], errors: [Double?]
    let logLikelihood: Double
    /// Each time before its value is known, and what the whole series says about it.
    private struct Step { var a: [Double], p: [Double], wide: [Double], v: Double, f: Double, known: Double }
    private var steps: [Step] = []
    private var last: (a: [Double], p: [Double])
    private(set) var smooth: [(a: [Double], variance: [Double])] = []

    init(_ form: StructuralForm, _ data: SeriesData, method: Optimizer.Method, _ isCancelled: @escaping @Sendable () -> Bool) throws {
        guard form.season >= 1, form.season <= 60 else { throw SeriesProblem("This model takes seasons of up to 60 steps.") }
        guard data.predictors.count <= 10 else { throw SeriesProblem("Choose at most 10 predictors.") }
        if form.changesCoefficients, data.predictors.isEmpty { throw SeriesProblem("Choose at least one predictor whose coefficient can change.") }
        let n = data.count, whole = Shape(form, data.predictors), k = whole.parameterCount
        guard n > whole.size + k + 3, n > 2 * form.season else { throw SeriesProblem("The series is too short for this model. It has \(n) values and the model starts from \(whole.size) unknown states.") }
        // In units of the changes from one value to the next, and of the size of each predictor.
        let mean = data.values.reduce(0, +) / Double(n), changes = zip(data.values.dropFirst(), data.values).map { $0 - $1 }
        let scale = (changes.reduce(0) { $0 + $1 * $1 } / Double(changes.count)).squareRoot()
        guard scale > 1e-12 * max(1, abs(mean)) else { throw SeriesProblem("The values of this series do not change.") }
        let sizes = data.predictors.map { x in (x.reduce(0) { $0 + $1 * $1 } / Double(n)).squareRoot() }
        let same = SeriesProblem("The level and the predictors cannot be told apart. A predictor may be constant, follow a straight line, or be an exact combination of the others. Leave one out.")
        guard sizes.allSatisfy({ $0 > 0 }) else { throw same }
        let z = data.values.map { ($0 - mean) / scale }, s = Shape(form, zip(data.predictors, sizes).map { x, size in x.map { $0 / size } })
        let objective = DualObjective(k) { Self.logLikelihood(s, z, $0) }
        guard objective.value(at: [0.5] + [Double](repeating: 0.1, count: k - 1)).isFinite else { throw same }
        var starts: [[Double]] = []
        for noise in [0.15, 0.6] { for level in [0.08, 0.5] { for other in [0.01, 0.1] { for effect in form.changesCoefficients ? [0.02, 0.2] : [0] {
            starts.append([noise] + s.moved.map { $0 == 0 ? level : $0 >= s.effectStart ? effect : other })
        } } } }
        guard let end = try objective.climb(starts, most: 4, method, isCancelled) else {
            throw SeriesProblem("The likelihood of this model has no clear highest point. Try a model with fewer parts.")
        }
        let isZero = end.parameters.map { abs($0) < 1e-5 }, kept = (0..<k).filter { !isZero[$0] }
        // A deviation of zero is a flat top that has nothing to do with the others.
        let hessian = objective.hessian(at: end.parameters)
        var information = Matrix(rows: kept.count, columns: kept.count)
        for (a, i) in kept.enumerated() { for (b, j) in kept.enumerated() { information[a, b] = -hessian[i, j] } }
        let inverse = try? LinearAlgebra.inversePositiveDefinite(information)
        deviations = (0..<k).map { isZero[$0] ? 0 : abs(end.parameters[$0]) }
        errors = (0..<k).map { i in kept.firstIndex(of: i).flatMap { a in inverse.map { $0[a, a].squareRoot() } } }
        logLikelihood = end.value - Double(n - s.size) * log(scale) - sizes.reduce(0) { $0 + log($1) }
        (shape, y) = (s, z)
        (self.mean, self.scale, self.sizes) = (mean, scale, sizes)
        last = ([], [])
        run()
    }

    private func moved(_ p: [Double], _ moves: [[(Int, Double)]]) -> [Double] {
        let d = shape.size
        var half = p, all = p
        for i in 0..<d { for j in 0..<d { half[i * d + j] = moves[i].reduce(0) { $0 + $1.1 * p[$1.0 * d + j] } } }
        for i in 0..<d { for j in 0..<d { all[i * d + j] = moves[j].reduce(0) { $0 + $1.1 * half[i * d + $1.0] } } }
        return all
    }

    /// The filter at the estimates, and back again for the smoothed states.
    private mutating func run() {
        let d = shape.size, moves = shape.moves, noise = deviations[0] * deviations[0], tiny = 1e-9
        var a = [Double](repeating: 0, count: d), p = [Double](repeating: 0, count: d * d), wide = p, rest = d
        for i in 0..<d { wide[i * d + i] = 1 }
        func times(_ m: [Double], _ z: [(Int, Double)]) -> [Double] { (0..<d).map { i in z.reduce(0) { $0 + $1.1 * m[i * d + $1.0] } } }
        func dot(_ m: [Double], _ z: [(Int, Double)]) -> Double { z.reduce(0) { $0 + $1.1 * m[$1.0] } }
        for t in y.indices {
            let z = shape.weights(t), m = times(p, z), v = y[t] - dot(a, z), f = dot(m, z) + noise, wideM = times(wide, z)
            let size = z.reduce(0) { $0 + $1.1 * $1.1 }, spread = dot(wideM, z), known = rest > 0 && spread > tiny * size ? spread : 0
            steps.append(Step(a: a, p: p, wide: rest > 0 ? wide : [], v: v, f: f, known: known))
            if known > 0 {
                for i in 0..<d { a[i] += wideM[i] * v / known }
                for i in 0..<d { for j in 0..<d {
                    p[i * d + j] += wideM[i] * wideM[j] * f / (known * known) - (wideM[j] * m[i] + wideM[i] * m[j]) / known
                    wide[i * d + j] -= wideM[i] * wideM[j] / known
                } }
                rest -= 1
            } else {
                for i in 0..<d { a[i] += m[i] * v / f }
                for i in 0..<d { for j in 0..<d { p[i * d + j] -= m[i] * m[j] / f } }
            }
            let old = a
            for i in 0..<d { a[i] = moves[i].reduce(0) { $0 + $1.1 * old[$1.0] } }
            p = moved(p, moves)
            for (k, i) in shape.moved.enumerated() { p[i * d + i] += deviations[1 + k] * deviations[1 + k] }
            if rest > 0 { wide = moved(wide, moves) }
        }
        last = (a, p)

        // Back: r and N are kept in powers of the unknown variance at the start.
        typealias M = Matrix
        let backend = LinearAlgebra.defaultBackend
        func matrix(_ s: [Double]) -> M { M(rows: d, columns: d, columnMajor: s) }
        func mul(_ a: M, _ b: M, _ flip: Bool = false) -> M { backend.multiply(a, transposeA: flip, b, transposeB: false) }
        func add(_ list: [(Double, M)]) -> M { M(rows: d, columns: d, columnMajor: (0..<(d * d)).map { i in list.reduce(0) { $0 + $1.0 * $1.1.storage[i] } }) }
        var move = M(rows: d, columns: d)
        for i in 0..<d { for (j, w) in moves[i] { move[i, j] = w } }
        let zero = M(rows: d, columns: d)
        var r0 = [Double](repeating: 0, count: d), r1 = r0, n0 = zero, n1 = zero, n2 = zero
        smooth = [(a: [Double], variance: [Double])](repeating: ([], []), count: y.count)
        func apply(_ m: M, _ r: [Double]) -> [Double] { backend.multiply(m, transposeA: true, M(vector: r), transposeB: false).storage }
        for t in y.indices.reversed() {
            let s = steps[t], z = shape.weights(t), m = times(s.p, z)
            func less(_ g: [Double], from: M?) -> M {
                // from − T g Z
                let tg = (0..<d).map { i in moves[i].reduce(0) { $0 + $1.1 * g[$1.0] } }
                var l = from ?? zero
                for (j, w) in z { for i in 0..<d { l[i, j] -= tg[i] * w } }
                return l
            }
            func outer(_ c: Double) -> M { var o = zero; for (i, a) in z { for (j, b) in z { o[i, j] += c * a * b } }; return o }
            if s.known > 0 {
                let wideM = times(s.wide, z), f1 = 1 / s.known, f2 = -s.f / (s.known * s.known)
                let l0 = less(wideM.map { $0 * f1 }, from: move), l1 = less((0..<d).map { m[$0] * f1 + wideM[$0] * f2 }, from: nil)
                var new = zip(apply(l0, r1), apply(l1, r0)).map { $0 + $1 }
                for (j, w) in z { new[j] += w * f1 * s.v }
                r1 = new
                r0 = apply(l0, r0)
                let n0l0 = mul(n0, l0), n0l1 = mul(n0, l1), n1l0 = mul(n1, l0), n1l1 = mul(n1, l1)
                let a = mul(l0, n0l0, true), b = mul(l1, n0l0, true), c = mul(l0, n1l1, true)
                n2 = add([(1, outer(f2)), (1, mul(l0, mul(n2, l0), true)), (1, c), (1, c.transposed), (1, mul(l1, n0l1, true))])
                n1 = add([(1, outer(f1)), (1, mul(l0, n1l0, true)), (1, b), (1, b.transposed)])
                n0 = a
            } else {
                let l = less(m.map { $0 / s.f }, from: move)
                r0 = apply(l, r0)
                for (j, w) in z { r0[j] += w * s.v / s.f }
                n0 = add([(1, outer(1 / s.f)), (1, mul(l, mul(n0, l), true))])
                if !s.wide.isEmpty {
                    r1 = apply(l, r1)
                    n1 = mul(l, mul(n1, l), true)
                    n2 = mul(l, mul(n2, l), true)
                }
            }
            // The matrices are symmetric, so the order of their storage does not matter.
            let p = matrix(s.p), first = backend.multiply(p, transposeA: false, M(vector: r0), transposeB: false).storage
            var state = zip(s.a, first).map { $0 + $1 }, v = add([(1, p), (-1, mul(p, mul(n0, p)))])
            if !s.wide.isEmpty {
                let w = matrix(s.wide), more = backend.multiply(w, transposeA: false, M(vector: r1), transposeB: false).storage, c = mul(w, mul(n1, p))
                state = zip(state, more).map { $0 + $1 }
                v = add([(1, v), (-1, c), (-1, c.transposed), (-1, mul(w, mul(n2, w)))])
            }
            smooth[t] = (state, (0..<d).map { max(0, v[$0, $0]) })
        }
    }

    func parts(_ data: SeriesData, _ horizon: Int) -> SeriesFit.Parts {
        let z95 = Distributions.normalQuantile(0.975), s = shape, d = s.size, n = y.count, moves = s.moves, form = s.form
        // Back to the units of the series.
        let units = (0..<d).map { $0 >= s.effectStart ? scale / sizes[$0 - s.effectStart] : scale }
        let states = smooth.map { x in (a: (0..<d).map { x.a[$0] * units[$0] + ($0 == 0 ? mean : 0) }, error: (0..<d).map { x.variance[$0].squareRoot() * units[$0] }) }
        var estimates: [SeriesEstimate] = []
        func add(_ part: SeriesEstimate.Part, _ name: String, _ b: Double, _ se: Double, isTested: Bool) {
            estimates.append(.init(id: estimates.count, part: part, name: name, value: b, standardError: se, statistic: isTested ? b / se : nil, pValue: isTested ? Distributions.normalTwoSidedP(b / se) : nil, lower: b - z95 * se, upper: b + z95 * se))
        }
        let end = states[n - 1]
        for (j, name) in data.predictorNames.enumerated() { add(.regression, name, end.a[s.effectStart + j], end.error[s.effectStart + j], isTested: true) }
        add(.finish, "Level", end.a[0], end.error[0], isTested: false)
        if s.hasSlope { add(.finish, "Slope", end.a[1], end.error[1], isTested: false) }
        if form.season > 1 { add(.finish, "Season", end.a[s.seasonStart], end.error[s.seasonStart], isTested: false) }
        let names = ["Irregular part"] + s.moved.map { $0 == 0 ? "Level" : s.hasSlope && $0 == 1 ? "Slope" : $0 >= s.effectStart ? "Coefficient of \(data.predictorNames[$0 - s.effectStart])" : "Season" }
        for (i, name) in names.enumerated() {
            let unit = i == 0 ? scale : units[s.moved[i - 1]], b = deviations[i] * unit, se = errors[i].map { $0 * unit }
            estimates.append(.init(id: estimates.count, part: .deviation, name: name, value: b, standardError: se, lower: se.map { b * exp(-z95 * $0 / b) }, upper: se.map { b * exp(z95 * $0 / b) }))
        }
        var (a, p) = last, forecasts: [(mean: Double, deviation: Double)] = []
        for h in 0..<horizon {
            let z = s.weights(n + h) { data.predictor($0, at: n + h) / sizes[$0] }
            let m = (0..<d).map { i in z.reduce(0) { $0 + $1.1 * p[i * d + $1.0] } }
            forecasts.append((mean + scale * z.reduce(0) { $0 + $1.1 * a[$1.0] }, scale * (z.reduce(deviations[0] * deviations[0]) { $0 + $1.1 * m[$1.0] }).squareRoot()))
            let old = a
            a = moves.map { $0.reduce(0) { $0 + $1.1 * old[$1.0] } }
            p = moved(p, moves)
            for (k, i) in s.moved.enumerated() { p[i * d + i] += deviations[1 + k] * deviations[1 + k] }
        }
        var paths: [SeriesPath] = []
        func path(_ kind: SeriesPath.Kind, _ i: Int, _ name: String = "") {
            paths.append(.init(id: paths.count, kind: kind, name: name, values: states.map { $0.a[i] }, lower: states.map { $0.a[i] - z95 * $0.error[i] }, upper: states.map { $0.a[i] + z95 * $0.error[i] }))
        }
        path(.level, 0)
        if s.hasSlope { path(.slope, 1) }
        if form.season > 1 { path(.season, s.seasonStart) }
        if form.changesCoefficients { for (j, name) in data.predictorNames.enumerated() { path(.coefficient, s.effectStart + j, name) } }
        // As long as a state is unknown there is no forecast.
        let fitted = steps.enumerated().map { t, x in x.known > 0 ? nil : data.values[t] - scale * x.v }, residuals = steps.map { $0.known > 0 ? nil : $0.v / $0.f.squareRoot() }
        var parts = SeriesFit.Parts(model: .structural(form), name: form.name, estimates: estimates, logLikelihood: logLikelihood, parameterCount: s.parameterCount + d, observations: n, variance: scale * scale * steps[n - 1].f,
                                    fitted: fitted, residuals: residuals, forecasts: forecasts, fittedLags: s.parameterCount - 1, season: max(form.season, 1))
        parts.paths = paths
        return parts
    }
}
