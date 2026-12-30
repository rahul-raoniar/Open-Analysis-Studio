import Foundation
import OASCore

/// The multinomial logit, or probit, with up to three normal random effects shared by the rows of a group. Each belongs to a variable, or to the
/// constant, and an outcome category. Parameters are the coefficients of category 1, of category 2 and so on, then the entries of Γ.
/// Docs/Maths.md, section 11, has the equations and their numbers, and section 12 those of the probit.
struct MultinomialGroupsLikelihood: GroupedObjective {
    let x: Matrix
    /// The category of each row, 0 for the base.
    let y: [Int]
    /// The variable of each random effect, a column of ones for an intercept, and its category, counted from 0 without the base.
    let z: Matrix, categoryOf: [Int]
    let covariance: RandomCovariance
    /// The number of categories without the base.
    let equations: Int
    let isProbit: Bool
    let members: [[Int]]
    let backend: any LinearAlgebraBackend
    private var recent = Recent()
    var tolerance = 1e-8
    /// Points allowed in one group. Past them there is no value, and the search steps back.
    var mostPoints = 500_000
    /// Uses one coarse grid without checking it.
    var isRough = false

    var rough: any GroupedObjective {
        var copy = self
        copy.isRough = true
        copy.recent = Recent()
        return copy
    }

    init(x: Matrix, y: [Double], z: Matrix, categoryOf: [Int], equations: Int, isProbit: Bool, isCorrelated: Bool, groups: [Int], count: Int,
         backend: any LinearAlgebraBackend) {
        var members = [[Int]](repeating: [], count: count)
        for (i, g) in groups.enumerated() { members[g].append(i) }
        self.x = x
        self.y = y.map { Int($0) }
        self.z = z
        self.categoryOf = categoryOf
        self.equations = equations
        self.isProbit = isProbit
        self.members = members
        self.backend = backend
        covariance = RandomCovariance(size: z.columns, isCorrelated: isCorrelated)
    }

    private var size: Int { z.columns }
    private var coefficientCount: Int { x.columns * equations }
    var parameterCount: Int { coefficientCount + covariance.entries.count }
    private var cost: Int { [60, 1000, 15000][size - 1] / (isRough ? 10 : 1) * 3 * equations * (isProbit ? 40 : 1) * max(1, x.rows / max(1, members.count)) }

    /// x′b of every row and category, row after row, and Γ.
    private struct State {
        let index: [Double], factor: [[Double]]
    }

    private func state(_ p: [Double]) -> State {
        let b = Matrix(rows: x.columns, columns: equations, columnMajor: Array(p.prefix(coefficientCount)))
        let product = backend.multiply(x, transposeA: false, b, transposeB: false).storage, n = x.rows
        var index = product
        for e in 0..<equations { for i in 0..<n { index[i * equations + e] = product[e * n + i] } }
        return State(index: index, factor: covariance.factor(p.dropFirst(coefficientCount)))
    }

    /// a of (127) for every row and category of a group, one after another.
    private func loads(_ own: [Int], _ s: State) -> [Double] {
        let d = size, c = equations
        var loads = [Double](repeating: 0, count: own.count * c * d)
        for (r, i) in own.enumerated() {
            for k in 0..<d { for m in 0...k { loads[(r * c + categoryOf[k]) * d + m] += s.factor[k][m] * z[i, k] } }
        }
        return loads
    }

    /// Replaces the indices of one row by its probabilities without that of the base. Returns the logarithm of the sum of all exponentials.
    @inline(__always)
    static func setProbabilities(_ p: UnsafeMutablePointer<Double>, _ count: Int) -> Double {
        var largest = 0.0
        for e in 0..<count { largest = max(largest, p[e]) }
        var sum = exp(-largest)
        for e in 0..<count {
            p[e] = exp(p[e] - largest)
            sum += p[e]
        }
        for e in 0..<count { p[e] /= sum }
        return largest + log(sum)
    }

    private struct Terms: GroupTerms {
        /// The categories of the rows.
        let y: [Int], equations: Int, choice: ProbitChoice?

        func add(to sum: Double, _ index: UnsafePointer<Double>) -> Double {
            var total = sum
            if let choice {
                for r in y.indices { total += choice.logProbability(index + r * equations, y[r]) }
                return total
            }
            for r in y.indices {
                let own = index + r * equations
                var largest = 0.0
                for e in 0..<equations { largest = max(largest, own[e]) }
                var all = exp(-largest)
                for e in 0..<equations { all += exp(own[e] - largest) }
                total += (y[r] > 0 ? own[y[r] - 1] : 0) - largest - log(all)
            }
            return total
        }
    }

    // MARK: Integration

    private final class Recent: @unchecked Sendable {
        private let lock = NSLock()
        private var parameters: [Double] = [], integrals: [Integral?] = []

        func get(_ p: [Double]) -> [Integral?]? { lock.withLock { !integrals.isEmpty && p == parameters ? integrals : nil } }
        func set(_ p: [Double], _ new: [Integral?]) { lock.withLock { (parameters, integrals) = (p, new) } }
    }

    /// Points v of one group, `size` numbers each, with weights that add up to 1.
    private struct Integral {
        let value: Double, points: [Double], weights: [Double]
    }

    private func integrals(_ p: [Double], _ s: State) -> [Integral?] {
        if let known = recent.get(p) { return known }
        let all = Parallel.map(members.count, cost: cost) { integral(members[$0], s) }
        // Kept only if they take less than about 200 MB.
        let size = all.reduce(0) { $0 + ($1?.weights.count ?? 0) } * (self.size + 1)
        recent.set(size < 25_000_000 ? p : [], size < 25_000_000 ? all : [])
        return all
    }

    /// (128) for one group. Nil if the sum does not settle.
    private func integral(_ own: [Int], _ s: State) -> Integral? {
        let d = size, c = equations, count = own.count * c
        let loads = loads(own, s), choice = isProbit ? ProbitChoice(equations: c) : nil
        let terms = Terms(y: own.map { y[$0] }, equations: c, choice: choice)
        let middle = own.flatMap { i in (0..<c).map { s.index[i * c + $0] } }
        var index = middle
        func setIndex(_ v: [Double]) {
            for q in 0..<count {
                var sum = middle[q]
                for a in 0..<d { sum += loads[q * d + a] * v[a] }
                index[q] = sum
            }
        }
        func height(_ v: [Double]) -> Double {
            setIndex(v)
            return index.withUnsafeBufferPointer { terms.add(to: -0.5 * v.reduce(0) { $0 + $1 * $1 }, $0.baseAddress!) }
        }

        // The peak, by Newton's method. There is only one, because N in (130) is positive definite everywhere.
        var mode = [Double](repeating: 0, count: d), top = height(mode)
        var shape = [[Double]](repeating: [Double](repeating: 0, count: d), count: d)  // Cholesky factor of N
        guard top.isFinite else { return nil }
        var isDone = false
        for _ in 0..<400 {
            var slope = mode.map { -$0 }, bend = shape
            for a in 0..<d { for b in 0..<d { bend[a][b] = a == b ? 1 : 0 } }
            setIndex(mode)
            index.withUnsafeMutableBufferPointer { index in
                for r in own.indices {
                    let p = index.baseAddress! + r * c
                    if let choice {
                        _ = choice.setDerivatives(p, terms.y[r])
                        for e in 0..<c {
                            let first = (r * c + e) * d
                            for a in 0..<d {
                                slope[a] += choice.gradient[e] * loads[first + a]
                                for f in 0..<c {
                                    let part = choice.curvature[e * c + f] * loads[first + a], second = (r * c + f) * d
                                    for b in 0...a { bend[a][b] -= part * loads[second + b] }
                                }
                            }
                        }
                        continue
                    }
                    _ = Self.setProbabilities(p, c)
                    var mean = [Double](repeating: 0, count: d)
                    for e in 0..<c {
                        let residual = (terms.y[r] == e + 1 ? 1 : 0) - p[e], first = (r * c + e) * d
                        for a in 0..<d {
                            let load = loads[first + a]
                            slope[a] += residual * load
                            mean[a] += p[e] * load
                            for b in 0...a { bend[a][b] += p[e] * load * loads[first + b] }
                        }
                    }
                    for a in 0..<d { for b in 0...a { bend[a][b] -= mean[a] * mean[b] } }
                }
            }
            for a in 0..<d {
                for b in 0...a {
                    let rest = bend[a][b] - (0..<b).reduce(0) { $0 + shape[a][$1] * shape[b][$1] }
                    shape[a][b] = a == b ? rest.squareRoot() : rest / shape[b][b]
                }
            }
            if isDone { break }
            var step = slope
            for a in 0..<d { step[a] = (step[a] - (0..<a).reduce(0) { $0 + shape[a][$1] * step[$1] }) / shape[a][a] }
            let decrement = step.reduce(0) { $0 + $1 * $1 }
            for a in (0..<d).reversed() { step[a] = (step[a] - ((a + 1)..<d).reduce(0) { $0 + shape[$1][a] * step[$1] }) / shape[a][a] }
            guard decrement.isFinite else { return nil }
            var t = 1.0, next = mode, value = top
            for _ in 0..<60 {
                next = zip(mode, step).map { $0 + t * $1 }
                value = height(next)
                if value >= top - 1e-12 * abs(top) { break }
                t /= 2
            }
            mode = next
            top = value
            // The shape is computed once more, where the search ended.
            isDone = decrement < 1e-6
        }

        // v = mode + Ku with K = N^(−1/2), the inverse of the transposed Cholesky factor.
        var spread = [[Double]](repeating: [Double](repeating: 0, count: d), count: d)
        for j in 0..<d {
            for a in (0...j).reversed() {
                let rest = (a == j ? 1 : 0) - ((a + 1)..<(j + 1)).reduce(0.0) { $0 + shape[$1][a] * spread[$1][j] }
                spread[a][j] = rest / shape[a][a]
            }
        }
        var along = loads
        for q in 0..<count { for b in 0..<d { along[q * d + b] = (0...b).reduce(0) { $0 + loads[q * d + $1] * spread[$1][b] } } }
        // (131): the largest difference between the indices of two categories, the base included.
        var widest = 1.0, rounding = 0.0
        setIndex(mode)
        let base = index
        for r in own.indices {
            rounding += (0..<c).reduce(0) { max($0, abs(base[r * c + $1])) }
            for e in 0..<c {
                for f in e...c {
                    if f == e { continue }
                    var length = 0.0
                    for b in 0..<d {
                        // The place after the last stands for the base, whose index does not move.
                        let gap = along[(r * c + e) * d + b] - (f < c ? along[(r * c + f) * d + b] : 0)
                        length += gap * gap
                    }
                    widest = max(widest, length.squareRoot())
                }
            }
        }
        guard widest.isFinite else { return nil }
        let settled = max(tolerance, 1e-14 * rounding)
        let logSpread = (0..<d).reduce(0) { $0 - log(shape[$1][$1]) } - Double(d) / 2 * log(2 * .pi)

        // A single random effect uses the step of section 1.
        var step = (isRough ? 1.25 : d == 1 ? 1 : 0.9) / widest, used = 0
        while used < mostPoints {
            var walk = GridWalk(terms: terms, base: base, along: along, mode: mode, spread: spread, step: step,
                                largest: top, depth: isRough ? 18 : 30, room: mostPoints - used)
            guard walk.cover(offset: 0) else { return nil }
            let first = walk.logs.count
            if isRough {
                let sum = walk.logs.reduce(0) { $0 + exp($1 - walk.largest) }
                return Integral(value: walk.largest + Double(d) * log(step) + logSpread + log(sum), points: walk.points,
                                weights: walk.logs.map { exp($0 - walk.largest) / sum })
            }
            guard walk.cover(offset: 0.5) else { return nil }
            used += walk.logs.count
            var grid = 0.0, all = 0.0
            for (k, log) in walk.logs.enumerated() {
                let term = exp(log - walk.largest)
                if k < first { grid += term }
                all += term
            }
            if abs(log(2 * grid / all)) <= settled {
                return Integral(value: walk.largest + Double(d) * log(step) + logSpread + log(all / 2), points: walk.points,
                                weights: walk.logs.map { exp($0 - walk.largest) / all })
            }
            step /= 2
        }
        return nil
    }

    // MARK: Likelihood

    func value(at p: [Double]) -> Double { integrals(p, state(p)).reduce(0) { $0 + ($1?.value ?? .nan) } }

    /// (129) averaged over the points of a group.
    private struct Part {
        /// d − p of each row and category, and the sums for the entries of Γ.
        var residuals: [Double], entries: [Double]
        /// For the Hessian: the average of p_c p_m − [c = m] p_c of each row, and the block of everything but the products of x with x.
        var curves: [Double] = [], rest = Matrix(rows: 0, columns: 0)
    }

    private func part(_ g: Int, _ integral: Integral, _ s: State, needsHessian: Bool) -> Part {
        let own = members[g], n = own.count, c = equations, d = size, k = x.columns, main = coefficientCount
        let entries = covariance.entries, total = main + entries.count, loads = loads(own, s)
        let choice = isProbit ? ProbitChoice(equations: c) : nil
        /// The chain rule for the diagonal of Γ.
        let inner = entries.map { $0.row == $0.column ? s.factor[$0.row][$0.row] : 1 }
        let z = own.flatMap { i in (0..<d).map { self.z[i, $0] } }, y = own.map { self.y[$0] }
        let middle = own.flatMap { i in (0..<c).map { s.index[i * c + $0] } }
        var result = Part(residuals: [Double](repeating: 0, count: n * c), entries: [Double](repeating: 0, count: entries.count))
        var p = [Double](repeating: 0, count: n * c), sums = [Double](repeating: 0, count: d)
        // For the Hessian, averages of the second derivatives in two indices of a row, e ≥ f, times 1, v and the products of two entries of v.
        let moments = 1 + d + d * (d + 1) / 2, pairs = c * (c + 1) / 2
        var curve = [Double](repeating: 0, count: needsHessian ? n * pairs * moments : 0), powers = [Double](repeating: 0, count: moments)
        let x = needsHessian ? own.flatMap { i in (0..<k).map { self.x[i, $0] } } : []
        // The covariance of s over the points, from its distances to s at the first point, which is close to the average. Added up in blocks.
        let block = 256
        var scores = [Double](repeating: 0, count: needsHessian ? total * block : 0), score = [Double](repeating: 0, count: total)
        var origin = score, mean = score, filled = 0, h = Matrix(rows: total, columns: total)
        func flush() {
            guard filled > 0 else { return }
            let part = Matrix(rows: total, columns: filled, columnMajor: Array(scores.prefix(total * filled)))
            let product = backend.multiply(part, transposeA: false, part, transposeB: true)
            for b in 0..<total { for a in 0...b { h[a, b] += product[a, b] } }
            filled = 0
        }
        for (q, weight) in integral.weights.enumerated() {
            integral.points.withUnsafeBufferPointer { points in
                let v = points.baseAddress! + q * d
                for a in 0..<d { sums[a] = 0 }
                if needsHessian {
                    powers[0] = 1
                    var at = 1 + d
                    for a in 0..<d {
                        powers[1 + a] = v[a]
                        for b in 0...a {
                            powers[at] = v[a] * v[b]
                            at += 1
                        }
                    }
                }
                p.withUnsafeMutableBufferPointer { p in
                    loads.withUnsafeBufferPointer { loads in
                        for e in 0..<(n * c) {
                            var index = middle[e]
                            for a in 0..<d { index += loads[e * d + a] * v[a] }
                            p[e] = index
                        }
                    }
                    if let choice {
                        for r in 0..<n {
                            let row = p.baseAddress! + r * c
                            _ = choice.setDerivatives(row, y[r])
                            if needsHessian {
                                var at = r * pairs * moments
                                for e in 0..<c {
                                    for f in 0...e {
                                        let bend = weight * choice.curvature[e * c + f]
                                        for m in 0..<moments { curve[at + m] += bend * powers[m] }
                                        at += moments
                                    }
                                }
                            }
                            for e in 0..<c { row[e] = choice.gradient[e] }
                        }
                    } else {
                        for r in 0..<n { _ = Self.setProbabilities(p.baseAddress! + r * c, c) }
                    }
                    if needsHessian, choice == nil {
                        curve.withUnsafeMutableBufferPointer { curve in
                            powers.withUnsafeBufferPointer { powers in
                                var at = curve.baseAddress!
                                for r in 0..<n {
                                    let row = p.baseAddress! + r * c
                                    for e in 0..<c {
                                        for f in 0...e {
                                            let bend = weight * row[e] * (row[f] - (e == f ? 1 : 0))
                                            for m in 0..<moments { at[m] += bend * powers[m] }
                                            at += moments
                                        }
                                    }
                                }
                            }
                        }
                    }
                    // From here on the residuals d − p, or the first derivatives of the probit.
                    for r in 0..<n {
                        for e in 0..<c {
                            if choice == nil { p[r * c + e] = (y[r] == e + 1 ? 1 : 0) - p[r * c + e] }
                            result.residuals[r * c + e] += weight * p[r * c + e]
                        }
                        for a in 0..<d { sums[a] += p[r * c + categoryOf[a]] * z[r * d + a] }
                    }
                }
                for (e, entry) in entries.enumerated() {
                    score[main + e] = inner[e] * sums[entry.row] * v[entry.column]
                    result.entries[e] += weight * score[main + e]
                }
            }
            guard needsHessian else { continue }
            score.withUnsafeMutableBufferPointer { score in
                x.withUnsafeBufferPointer { x in
                    for j in 0..<main { score[j] = 0 }
                    for r in 0..<n {
                        for e in 0..<c {
                            let residual = p[r * c + e]
                            for j in 0..<k { score[e * k + j] += x[r * k + j] * residual }
                        }
                    }
                }
            }
            if q == 0 { origin = score }
            let root = weight.squareRoot()
            scores.withUnsafeMutableBufferPointer { scores in
                let at = scores.baseAddress! + filled * total
                for j in 0..<total {
                    let distance = score[j] - origin[j]
                    mean[j] += weight * distance
                    at[j] = root * distance
                }
            }
            filled += 1
            if filled == block { flush() }
        }
        guard needsHessian else { return result }
        flush()
        for b in 0..<total { for a in 0...b { h[a, b] -= mean[a] * mean[b] } }

        for (e, entry) in entries.enumerated() where entry.row == entry.column { h[main + e, main + e] += result.entries[e] }
        /// The place of a pair of categories of one row, and of a product of two entries of v.
        func place(_ r: Int, _ e: Int, _ f: Int) -> Int { (r * pairs + max(e, f) * (max(e, f) + 1) / 2 + min(e, f)) * moments }
        func product(_ a: Int, _ b: Int) -> Int { 1 + d + max(a, b) * (max(a, b) + 1) / 2 + min(a, b) }
        for r in 0..<n {
            for (e, entry) in entries.enumerated() {
                let own = categoryOf[entry.row], scale = inner[e] * z[r * d + entry.row]
                for f in 0..<c {
                    let part = scale * curve[place(r, f, own) + 1 + entry.column]
                    for j in 0..<k { h[f * k + j, main + e] += x[r * k + j] * part }
                }
                for (f, other) in entries.enumerated().prefix(e + 1) {
                    let pair = curve[place(r, own, categoryOf[other.row]) + product(entry.column, other.column)]
                    h[main + f, main + e] += scale * inner[f] * z[r * d + other.row] * pair
                }
            }
        }
        result.curves = (0..<n).flatMap { r in (0..<c).flatMap { e in (0..<c).map { curve[place(r, e, $0)] } } }
        result.rest = h
        return result
    }

    func gradient(at p: [Double]) -> [Double] {
        let s = state(p), integrals = integrals(p, s), n = x.rows
        let parts = Parallel.map(members.count, cost: 2 * cost) { g in integrals[g].map { part(g, $0, s, needsHessian: false) } }
        var residuals = Matrix(rows: n, columns: equations), other = [Double](repeating: 0, count: covariance.entries.count)
        for (g, part) in parts.enumerated() {
            guard let part else { return p.map { _ in .nan } }
            for (r, i) in members[g].enumerated() { for e in 0..<equations { residuals[i, e] = part.residuals[r * equations + e] } }
            for e in other.indices { other[e] += part.entries[e] }
        }
        return backend.multiply(x, transposeA: true, residuals, transposeB: false).storage + other
    }

    func hessian(at p: [Double]) -> Matrix {
        let s = state(p), integrals = integrals(p, s), total = parameterCount, c = equations, k = x.columns
        let parts = Parallel.map(members.count, cost: 4 * cost) { g in integrals[g].map { part(g, $0, s, needsHessian: true) } }
        var h = Matrix(rows: total, columns: total), curves = [[Double]](repeating: [Double](repeating: 0, count: x.rows), count: c * c)
        for (g, part) in parts.enumerated() {
            guard let part else { return Matrix(rows: total, columns: total, repeating: .nan) }
            for (r, i) in members[g].enumerated() { for q in 0..<(c * c) { curves[q][i] = part.curves[r * c * c + q] } }
            for b in 0..<total { for a in 0...b { h[a, b] += part.rest[a, b] } }
        }
        for e in 0..<c {
            for f in e..<c {
                let block = weightedCrossProduct(x, curves[e * c + f], x, backend)
                for j in 0..<k { for i in 0..<k where e * k + i <= f * k + j { h[e * k + i, f * k + j] += block[i, j] } }
            }
        }
        for b in 0..<total { for a in 0..<b { h[b, a] = h[a, b] } }
        return h
    }

    // MARK: Results

    /// Each group's expected random effects given its data, E[Γv].
    func effects(at p: [Double]) -> [[Double]] {
        let d = size, s = state(p)
        return integrals(p, s).map { integral in
            guard let integral else { return [Double](repeating: .nan, count: d) }
            var mean = [Double](repeating: 0, count: d)
            for (q, weight) in integral.weights.enumerated() { for m in 0..<d { mean[m] += weight * integral.points[q * d + m] } }
            return s.factor.map { zip($0, mean).reduce(0) { $0 + $1.0 * $1.1 } }
        }
    }

    /// The largest diagonal entry of T in (54), with the sums of (132). `p` holds the coefficients alone.
    func slopeAtZero(_ p: [Double]) -> Double {
        let c = equations, s = state(p + covariance.entries.map { $0.row == $0.column ? -.infinity : 0 })
        var all = s.index
        if isProbit {
            let choice = ProbitChoice(equations: c)
            // The first derivatives and the diagonal of the second ones for the category of each effect.
            let rows = s.index.withUnsafeBufferPointer { index in
                y.indices.map { i in
                    _ = choice.setDerivatives(index.baseAddress! + i * c, y[i])
                    return categoryOf.map { (choice.gradient[$0], choice.curvature[$0 * c + $0]) }
                }
            }
            return (0..<size).map { k in
                members.reduce(0) { sum, own in
                    let first = own.reduce(0) { $0 + rows[$1][k].0 * z[$1, k] }
                    return sum + first * first + own.reduce(0) { $0 + rows[$1][k].1 * z[$1, k] * z[$1, k] }
                }
            }.max()!
        }
        all.withUnsafeMutableBufferPointer { all in for i in 0..<x.rows { _ = Self.setProbabilities(all.baseAddress! + i * c, c) } }
        return (0..<size).map { k in
            members.reduce(0) { sum, own in
                var first = 0.0, second = 0.0
                for i in own {
                    let share = all[i * c + categoryOf[k]]
                    first += ((y[i] == categoryOf[k] + 1 ? 1 : 0) - share) * z[i, k]
                    second -= share * (1 - share) * z[i, k] * z[i, k]
                }
                return sum + first * first + second
            }
        }.max()!
    }
}
