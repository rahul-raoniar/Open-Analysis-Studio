import Foundation
import OASCore

/// Any model whose rows depend on one index, with up to three random effects shared by the rows of a
/// group: index = x′b + offset + z′Γv, v ~ N(0, I). Parameters are b, then the extra ones of the row
/// model, then the entries of Γ. Docs/Maths.md, section 3, has the equations and their numbers.
struct RandomSlopesLikelihood<Rows: RowLikelihood>: GroupedObjective {
    let x: Matrix
    /// The variables with random effects; a column of ones for the intercept.
    let z: Matrix
    let covariance: RandomCovariance
    /// Added to the index with no coefficient.
    let offset: [Double]?
    let rows: Rows
    let members: [[Int]]
    let backend: any LinearAlgebraBackend
    /// The integrals at the parameters used last: the value, gradient and Hessian are asked for one after another.
    private var recent = Recent()
    var tolerance = 1e-8
    /// Points allowed in one group. Past them there is no value, and the search steps back.
    var mostPoints = 500_000
    /// Uses one coarse grid without checking it. The error is about 1e-4 in each group.
    var isRough = false

    var rough: any GroupedObjective {
        var copy = self
        copy.isRough = true
        copy.recent = Recent()
        return copy
    }

    init(x: Matrix, z: Matrix, isCorrelated: Bool, offset: [Double]?, rows: Rows, groups: [Int], count: Int,
         backend: any LinearAlgebraBackend) {
        var members = [[Int]](repeating: [], count: count)
        for (i, g) in groups.enumerated() { members[g].append(i) }
        self.x = x
        self.z = z
        covariance = RandomCovariance(size: z.columns, isCorrelated: isCorrelated)
        self.offset = offset
        self.rows = rows
        self.members = members
        self.backend = backend
    }

    var parameterCount: Int { x.columns + rows.extraCount + covariance.entries.count }
    private var size: Int { z.columns }
    private var cost: Int { [60, 1000, 15000][size - 1] / (isRough ? 10 : 1) * Rows.Evaluator.cost * max(1, x.rows / max(1, members.count)) }

    private struct State {
        let index: [Double], evaluator: Rows.Evaluator, factor: [[Double]]
    }

    private func state(_ p: [Double]) -> State? {
        let k = x.columns, q = rows.extraCount
        guard let evaluator = rows.evaluator(Array(p[k..<(k + q)])) else { return nil }
        var index = backend.multiply(x, transposeA: false, Matrix(vector: Array(p.prefix(k))), transposeB: false).storage
        if let offset { for i in index.indices { index[i] += offset[i] } }
        return State(index: index, evaluator: evaluator, factor: covariance.factor(p.dropFirst(k + q)))
    }

    // MARK: Integration

    private final class Recent: @unchecked Sendable {
        private let lock = NSLock()
        private var parameters: [Double] = [], integrals: [Integral?] = []

        func get(_ p: [Double]) -> [Integral?]? { lock.withLock { !integrals.isEmpty && p == parameters ? integrals : nil } }
        func set(_ p: [Double], _ new: [Integral?]) { lock.withLock { (parameters, integrals) = (p, new) } }
    }

    /// The integrals of all groups.
    private func integrals(_ p: [Double], _ s: State) -> [Integral?] {
        if let known = recent.get(p) { return known }
        let all = Parallel.map(members.count, cost: cost) { integral(members[$0], s) }
        // Kept only if they take less than about 200 MB.
        let size = all.reduce(0) { $0 + ($1?.weights.count ?? 0) } * (self.size + 1)
        recent.set(size < 25_000_000 ? p : [], size < 25_000_000 ? all : [])
        return all
    }

    /// Points v of one group, `size` numbers each, with weights that add up to 1.
    private struct Integral {
        let value: Double
        let points: [Double]
        let weights: [Double]
    }

    /// Nil if the sum does not settle.
    private func integral(_ own: [Int], _ s: State) -> Integral? {
        let d = size
        let loads = loads(own, s)
        func shift(_ r: Int, _ v: [Double]) -> Double { (0..<d).reduce(0) { $0 + loads[r * d + $1] * v[$1] } }
        func height(_ v: [Double]) -> Double {
            var sum = -0.5 * v.reduce(0) { $0 + $1 * $1 }
            for (r, i) in own.enumerated() { sum += s.evaluator.value(row: i, index: s.index[i] + shift(r, v)) }
            return sum
        }

        // The peak, by Newton's method. It only has to be close, to place the points.
        var mode = [Double](repeating: 0, count: d), top = height(mode)
        var shape = [[Double]](repeating: [Double](repeating: 0, count: d), count: d)  // Cholesky factor of N
        guard top.isFinite else { return nil }
        var isDone = false
        for _ in 0..<400 {
            var slope = mode.map { -$0 }, bend = shape
            for a in 0..<d { for b in 0..<d { bend[a][b] = a == b ? 1 : 0 } }
            for (r, i) in own.enumerated() {
                let at = s.evaluator.derivatives(row: i, index: s.index[i] + shift(r, mode))
                for a in 0..<d {
                    let c = loads[r * d + a]
                    slope[a] += at.index * c
                    for b in 0...a { bend[a][b] -= at.indexIndex * c * loads[r * d + b] }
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
        // The change of each row's index along each direction of u.
        var along = loads
        var widest = 1.0, rounding = 0.0
        for (r, i) in own.enumerated() {
            var length = 0.0
            for b in 0..<d {
                along[r * d + b] = (0...b).reduce(0) { $0 + loads[r * d + $1] * spread[$1][b] }
                length += along[r * d + b] * along[r * d + b]
            }
            widest = max(widest, length.squareRoot())
            rounding += s.evaluator.scale(row: i, index: s.index[i] + shift(r, mode))
        }
        guard widest.isFinite else { return nil }
        let settled = max(tolerance, 1e-14 * rounding)
        let base = own.enumerated().map { r, i in s.index[i] + shift(r, mode) }
        let logSpread = (0..<d).reduce(0) { $0 - log(shape[$1][$1]) } - Double(d) / 2 * log(2 * .pi)

        var step = (isRough ? 1.25 : 0.9) / widest, used = 0
        while used < mostPoints {
            var walk = GridWalk(terms: RowTerms(own: own, evaluator: s.evaluator), base: base, along: along, mode: mode, spread: spread, step: step,
                                largest: top, depth: isRough ? 18 : 30, room: mostPoints - used)
            // (51): the grid, then the centres of its cells.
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
            let scale = walk.largest + Double(d) * log(step) + logSpread
            if abs(log(2 * grid / all)) <= settled {
                return Integral(value: scale + log(all / 2), points: walk.points, weights: walk.logs.map { exp($0 - walk.largest) / all })
            }
            step /= 2
        }
        return nil
    }

    // MARK: Likelihood

    func value(at p: [Double]) -> Double {
        guard let s = state(p) else { return -.infinity }
        var sum = 0.0
        for integral in integrals(p, s) { sum += integral?.value ?? .nan }
        return sum
    }

    /// (46) and (47)
    func gradient(at p: [Double]) -> [Double] {
        guard let s = state(p) else { return p.map { _ in .nan } }
        let q = rows.extraCount, d = size, entries = covariance.entries, integrals = integrals(p, s)
        let all = Parallel.map(members.count, cost: 2 * cost) { g -> (rows: [Double], other: [Double])? in
            guard let integral = integrals[g] else { return nil }
            let own = members[g], loads = loads(own, s), z = local(z, own)
            var scores = [Double](repeating: 0, count: own.count), other = [Double](repeating: 0, count: q + entries.count)
            var sums = [Double](repeating: 0, count: d)
            for (k, weight) in integral.weights.enumerated() {
                for a in 0..<d { sums[a] = 0 }
                for (r, i) in own.enumerated() {
                    var index = s.index[i]
                    for m in 0..<d { index += loads[r * d + m] * integral.points[k * d + m] }
                    let at = s.evaluator.derivatives(row: i, index: index)
                    scores[r] += weight * at.index
                    for a in 0..<d { sums[a] += at.index * z[r * d + a] }
                    if at.a >= 0 { other[at.a] += weight * at.dA }
                    if at.b >= 0 { other[at.b] += weight * at.dB }
                }
                for (e, entry) in entries.enumerated() { other[q + e] += weight * sums[entry.row] * integral.points[k * d + entry.column] }
            }
            for (e, entry) in entries.enumerated() where entry.row == entry.column { other[q + e] *= s.factor[entry.row][entry.row] }
            return (scores, other)
        }
        var scores = s.index, other = [Double](repeating: 0, count: q + entries.count)
        for (g, part) in all.enumerated() {
            guard let part else { return p.map { _ in .nan } }
            for (r, i) in members[g].enumerated() { scores[i] = part.rows[r] }
            for k in other.indices { other[k] += part.other[k] }
        }
        return backend.multiply(x, transposeA: true, Matrix(vector: scores), transposeB: false).storage + other
    }

    /// These rows of a matrix, one after another.
    private func local(_ matrix: Matrix, _ own: [Int]) -> [Double] {
        own.flatMap { i in (0..<matrix.columns).map { matrix[i, $0] } }
    }

    /// c = Γ′z of every row, one after another.
    private func loads(_ own: [Int], _ s: State) -> [Double] {
        let d = size
        var loads = [Double](repeating: 0, count: own.count * d)
        for (r, i) in own.enumerated() {
            for m in 0..<d { for k in m..<d { loads[r * d + m] += s.factor[k][m] * z[i, k] } }
        }
        return loads
    }

    /// (48) and (49), with E[ss′] − E[s]E[s]′ computed as the covariance of s.
    func hessian(at p: [Double]) -> Matrix {
        let k = x.columns, q = rows.extraCount, d = size, entries = covariance.entries, t = k + q, total = t + entries.count
        guard let s = state(p) else { return Matrix(rows: total, columns: total, repeating: .nan) }
        /// The chain rule for the diagonal of Γ.
        let inner = entries.map { $0.row == $0.column ? s.factor[$0.row][$0.row] : 1 }
        let integrals = integrals(p, s)
        let all = Parallel.map(members.count, cost: 4 * cost) { g -> (curvatures: [Double], rest: Matrix)? in
            guard let integral = integrals[g] else { return nil }
            let own = members[g], n = own.count, loads = loads(own, s), points = integral.points
            let x = local(x, own), z = local(z, own)
            var curvatures = [Double](repeating: 0, count: n)
            // For each row, the averages of its second derivative times v, times vv′, and those in the extra parameters.
            var byPoint = [Double](repeating: 0, count: n * d), byPair = [Double](repeating: 0, count: n * d * d)
            var byExtra = [Double](repeating: 0, count: n * q)
            var h = Matrix(rows: total, columns: total), mean = [Double](repeating: 0, count: total)
            var scores = [Double](repeating: 0, count: total * integral.weights.count)
            var sums = [Double](repeating: 0, count: d), first = [Double](repeating: 0, count: n)
            for (c, weight) in integral.weights.enumerated() {
                let score = c * total, v = c * d
                for a in 0..<d { sums[a] = 0 }
                for (r, i) in own.enumerated() {
                    var index = s.index[i]
                    for m in 0..<d { index += loads[r * d + m] * points[v + m] }
                    let at = s.evaluator.derivatives(row: i, index: index), bend = weight * at.indexIndex
                    first[r] = at.index
                    curvatures[r] += bend
                    for a in 0..<d {
                        sums[a] += at.index * z[r * d + a]
                        let part = bend * points[v + a]
                        byPoint[r * d + a] += part
                        for b in 0...a { byPair[(r * d + a) * d + b] += part * points[v + b] }
                    }
                    if at.a >= 0 {
                        scores[score + k + at.a] += at.dA
                        byExtra[r * q + at.a] += weight * at.indexA
                        h[k + at.a, k + at.a] += weight * at.dAA
                        for (e, entry) in entries.enumerated() { h[k + at.a, t + e] += weight * at.indexA * inner[e] * z[r * d + entry.row] * points[v + entry.column] }
                    }
                    if at.b >= 0 {
                        scores[score + k + at.b] += at.dB
                        byExtra[r * q + at.b] += weight * at.indexB
                        h[k + at.b, k + at.b] += weight * at.dBB
                        h[min(k + at.a, k + at.b), max(k + at.a, k + at.b)] += weight * at.dAB
                        for (e, entry) in entries.enumerated() { h[k + at.b, t + e] += weight * at.indexB * inner[e] * z[r * d + entry.row] * points[v + entry.column] }
                    }
                }
                for j in 0..<k {
                    var sum = 0.0
                    for r in 0..<n { sum += x[r * k + j] * first[r] }
                    scores[score + j] = sum
                }
                for (e, entry) in entries.enumerated() {
                    let part = inner[e] * sums[entry.row] * points[v + entry.column]
                    scores[score + t + e] = part
                    if entry.row == entry.column { h[t + e, t + e] += weight * part }
                }
                for j in 0..<total { mean[j] += weight * scores[score + j] }
            }
            for r in 0..<n {
                for j in 0..<k {
                    for c in 0..<q { h[j, k + c] += x[r * k + j] * byExtra[r * q + c] }
                    for (e, entry) in entries.enumerated() { h[j, t + e] += x[r * k + j] * inner[e] * z[r * d + entry.row] * byPoint[r * d + entry.column] }
                }
                for (e, a) in entries.enumerated() {
                    for (f, b) in entries.enumerated().prefix(e + 1) {
                        let pair = byPair[(r * d + max(a.column, b.column)) * d + min(a.column, b.column)]
                        h[t + f, t + e] += inner[e] * inner[f] * z[r * d + a.row] * z[r * d + b.row] * pair
                    }
                }
            }
            var products = [Double](repeating: 0, count: total * total)
            for (c, weight) in integral.weights.enumerated() {
                for a in 0..<total { scores[c * total + a] -= mean[a] }
                for b in 0..<total {
                    let scaled = weight * scores[c * total + b]
                    for a in 0...b { products[b * total + a] += scaled * scores[c * total + a] }
                }
            }
            for b in 0..<total { for a in 0...b { h[a, b] += products[b * total + a] } }
            return (curvatures, h)
        }
        var weights = s.index, h = Matrix(rows: total, columns: total)
        for (g, part) in all.enumerated() {
            guard let part else { return Matrix(rows: total, columns: total, repeating: .nan) }
            for (r, i) in members[g].enumerated() { weights[i] = part.curvatures[r] }
            for b in 0..<total { for a in 0...b { h[a, b] += part.rest[a, b] } }
        }
        let main = weightedCrossProduct(x, weights, x, backend)
        for b in 0..<k { for a in 0...b { h[a, b] += main[a, b] } }
        for b in 0..<total { for a in 0..<b { h[b, a] = h[a, b] } }
        return h
    }

    // MARK: Results

    /// Each group's expected random effects given its data, E[Γv].
    func effects(at p: [Double]) -> [[Double]] {
        let d = size
        guard let s = state(p) else { return members.map { _ in [Double](repeating: .nan, count: d) } }
        return integrals(p, s).map { integral in
            guard let integral else { return [Double](repeating: .nan, count: d) }
            var mean = [Double](repeating: 0, count: d)
            for (k, weight) in integral.weights.enumerated() { for m in 0..<d { mean[m] += weight * integral.points[k * d + m] } }
            return s.factor.map { zip($0, mean).reduce(0) { $0 + $1.0 * $1.1 } }
        }
    }

    /// Twice the slope of the log-likelihood in the variance of one effect at Σ = 0, a diagonal entry of T in (54).
    /// The largest is returned. `p` holds the parameters without those of Σ.
    func slopeAtZero(_ p: [Double]) -> Double {
        guard let s = state(p + covariance.entries.map { $0.row == $0.column ? -.infinity : 0 }) else { return .nan }
        return (0..<size).map { k in
            members.reduce(0) { sum, own in
                var first = 0.0, second = 0.0
                for i in own {
                    let at = s.evaluator.derivatives(row: i, index: s.index[i])
                    first += at.index * z[i, k]
                    second += at.indexIndex * z[i, k] * z[i, k]
                }
                return sum + first * first + second
            }
        }.max()!
    }
}

/// What the rows of a group add to the logarithm of the integrand.
protocol GroupTerms {
    /// Adds the rows to `sum`, from the indices of all rows.
    func add(to sum: Double, _ index: UnsafePointer<Double>) -> Double
}

/// Rows with one index each.
private struct RowTerms<Evaluator: RowEvaluator>: GroupTerms {
    let own: [Int], evaluator: Evaluator

    func add(to sum: Double, _ index: UnsafePointer<Double>) -> Double {
        var sum = sum
        for r in own.indices { sum += evaluator.value(row: own[r], index: index[r]) }
        return sum
    }
}

/// Walks over a grid outwards from the peak of a group's integrand. The integrand has one peak along
/// every line, and the heights of these peaks have one peak too, so each direction ends where the terms
/// no longer count.
struct GridWalk<Terms: GroupTerms> {
    let terms: Terms
    /// Each index at the peak, and its change along each direction of the grid.
    let base: [Double], along: [Double]
    let mode: [Double], spread: [[Double]]
    let step: Double
    var largest: Double
    /// Terms this far below the largest are left out.
    let depth: Double
    let room: Int

    /// The logarithm of the integrand at each point kept, and the points.
    var logs: [Double] = [], points: [Double] = []
    private var size: Int { mode.count }
    private var offset = 0.0
    /// Each index with the outer coordinates in place, one stretch for each level.
    private var held: [Double] = []
    private var place: [Double] = [], index: [Double]

    init(terms: Terms, base: [Double], along: [Double], mode: [Double], spread: [[Double]], step: Double,
         largest: Double, depth: Double, room: Int) {
        self.terms = terms
        index = base
        self.base = base
        self.along = along
        self.mode = mode
        self.spread = spread
        self.step = step
        self.largest = largest
        self.depth = depth
        self.room = room
    }

    /// False if there are too many points.
    mutating func cover(offset: Double) -> Bool {
        self.offset = offset
        let n = base.count
        held = [Double](repeating: 0, count: n * (size + 1))
        for r in 0..<n { held[size * n + r] = base[r] }
        place = [Double](repeating: 0, count: size)
        var best = [Int](repeating: 0, count: size)
        return scan(size - 1, &best) != nil
    }

    /// Adds all points along coordinate `k`, with the outer ones in place, starting from the last best
    /// position. Returns the height of the highest and leaves its position in `best`.
    private mutating func scan(_ k: Int, _ best: inout [Int]) -> Double? {
        let start = best[k]
        guard let middle = visit(k, start, &best) else { return nil }
        var highest = middle, position = best
        let center = best
        for direction in [-1, 1] {
            best = center
            var at = start, last = middle
            while true {
                at += direction
                guard let height = visit(k, at, &best) else { return nil }
                if height > highest {
                    highest = height
                    position = best
                    position[k] = at
                }
                if !(height >= largest - depth), !(height > last) { break }
                last = height
            }
        }
        best = position
        return highest
    }

    private mutating func visit(_ k: Int, _ at: Int, _ best: inout [Int]) -> Double? {
        let n = base.count, d = size, move = (Double(at) + offset) * step
        place[k] = move
        if k > 0 {
            for r in 0..<n { held[k * n + r] = held[(k + 1) * n + r] + move * along[r * d + k] }
            return scan(k - 1, &best)
        }
        guard logs.count < room else { return nil }
        var sum = 0.0
        let first = points.count
        for a in 0..<d {
            var v = mode[a]
            for b in a..<d { v += spread[a][b] * place[b] }
            points.append(v)
            sum -= 0.5 * v * v
        }
        for r in 0..<n { index[r] = held[n + r] + move * along[r * d] }
        sum = index.withUnsafeBufferPointer { terms.add(to: sum, $0.baseAddress!) }
        largest = max(largest, sum)
        if sum >= largest - depth { logs.append(sum) } else { points.removeSubrange(first...) }
        return sum
    }
}
