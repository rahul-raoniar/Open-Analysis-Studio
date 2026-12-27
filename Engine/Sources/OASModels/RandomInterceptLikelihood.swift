import Foundation
import OASCore

/// A likelihood with random effects for each group, whatever its row model.
protocol GroupedObjective: Objective {
    /// Each group's expected effects given its data.
    func effects(at p: [Double]) -> [[Double]]
    func slopeAtZero(_ p: [Double]) -> Double
    /// A cheaper version, close enough to climb most of the way.
    var rough: any GroupedObjective { get }
}

extension GroupedObjective {
    var rough: any GroupedObjective { self }
}

/// The average of `f` over v ~ N(0, 1), by the trapezoidal rule with a step halved until every
/// result settles. `step` should be narrower than any feature of `f`.
func averageOverGroups(step: Double, _ f: (Double) -> [Double]) -> [Double] {
    var step = min(1, step), count = Int((9 / step).rounded(.up)), sums: [Double] = []
    func add(_ v: Double) {
        let w = Distributions.normalDensity(v), values = f(v)
        if sums.isEmpty { sums = values.map { w * $0 } } else { for k in sums.indices { sums[k] += w * values[k] } }
    }
    for k in -count...count { add(Double(k) * step) }
    for _ in 0..<12 {
        let last = sums.map { $0 * step }
        for k in -count..<count { add((Double(k) + 0.5) * step) }
        step /= 2
        count *= 2
        if zip(sums, last).allSatisfy({ abs($0 * step - $1) <= 1e-9 }) { break }
    }
    return sums.map { $0 * step }
}

/// Any model whose rows depend on one index, with a random intercept shared by the rows of
/// a group: index = x′b + offset + σv, v ~ N(0, 1). Parameters are b, then the extra ones
/// of the row model, then log σ.
///
/// v is integrated out group by group. Docs/Maths.md, sections 1 and 2, have the equations; the
/// numbers in brackets below are those used there.
struct RandomInterceptLikelihood<Rows: RowLikelihood>: GroupedObjective {
    let x: Matrix
    /// Added to the index with no coefficient.
    let offset: [Double]?
    let rows: Rows
    /// The rows of each group.
    let members: [[Int]]
    let backend: any LinearAlgebraBackend
    /// The step of the integration is halved until the logarithm of a group's integral changes by no more than this.
    var tolerance = 1e-8

    init(x: Matrix, offset: [Double]?, rows: Rows, groups: [Int], count: Int, backend: any LinearAlgebraBackend) {
        var members = [[Int]](repeating: [], count: count)
        for (i, g) in groups.enumerated() { members[g].append(i) }
        self.x = x
        self.offset = offset
        self.rows = rows
        self.members = members
        self.backend = backend
    }

    var parameterCount: Int { x.columns + rows.extraCount + 1 }
    /// The work in a group of average size, as in `Parallel.map`.
    private var cost: Int { 60 * Rows.Evaluator.cost * max(1, x.rows / max(1, members.count)) }

    /// Everything that is fixed while v varies.
    private struct State {
        let index: [Double], evaluator: Rows.Evaluator, sigma: Double
    }

    private func state(_ p: [Double]) -> State? {
        guard let evaluator = rows.evaluator(Array(p[x.columns..<(p.count - 1)])) else { return nil }
        var index = backend.multiply(x, transposeA: false, Matrix(vector: Array(p.prefix(x.columns))),
                                     transposeB: false).storage
        if let offset { for i in index.indices { index[i] += offset[i] } }
        return State(index: index, evaluator: evaluator, sigma: exp(p.last!))
    }

    // MARK: Integration

    /// The integral of one group: its logarithm, and the points used with weights that add up to 1.
    private struct Integral {
        let value: Double
        let points: [(v: Double, weight: Double)]
    }

    /// Far more points than any likely σ needs. One in the hundreds, which the search may try for a
    /// moment, would take a step of 1/σ and never end.
    private static var mostPoints: Int { 6000 }

    /// Nil if the sum does not settle.
    private func integral(_ rows: [Int], _ s: State) -> Integral? {
        /// The logarithm of the integrand, without the constant of the normal density.
        func height(_ v: Double) -> Double {
            let shift = s.sigma * v
            return rows.reduce(-0.5 * v * v) { $0 + s.evaluator.value(row: $1, index: s.index[$1] + shift) }
        }
        func slopes(_ v: Double) -> (first: Double, second: Double) {
            var first = 0.0, second = 0.0
            for i in rows {
                let d = s.evaluator.derivatives(row: i, index: s.index[i] + s.sigma * v)
                first += d.index
                second += d.indexIndex
            }
            return (s.sigma * first - v, s.sigma * s.sigma * second - 1)
        }
        // The peak lies between 0 and the slope at 0. It only has to be close, to place the points.
        var mode = 0.0, at = slopes(0), low = min(0, at.first), high = max(0, at.first)
        for turn in 0..<200 {
            if at.first > 0 { low = mode } else { high = mode }
            var next = mode - at.first / at.second
            // Newton's steps are short where the mean of a count is far too high, so halving takes turns with them.
            if !(next >= low && next <= high) || turn > 20 && turn % 2 == 0 { next = (low + high) / 2 }
            let moved = abs(next - mode)
            mode = next
            at = slopes(mode)
            if moved * max(1, -at.second).squareRoot() < 1e-3 { break }
        }

        // Trapezoidal rule (14), out to where the terms no longer count.
        var step = min(1 / max(1, -at.second).squareRoot(), 1 / s.sigma)
        var points = [(v: mode, log: height(mode))], largest = points[0].log
        guard largest.isFinite, step > 0 else { return nil }
        var ends = [0, 0]
        for (side, direction) in [-1.0, 1].enumerated() {
            while true {
                ends[side] += 1
                let v = mode + direction * Double(ends[side]) * step, log = height(v)
                points.append((v, log))
                largest = max(largest, log)
                if !(log > largest - 40) { break }
                guard points.count < Self.mostPoints else { return nil }
            }
        }
        // Rounding limits how closely the sums can agree when counts are very large.
        let shift = s.sigma * mode
        let tolerance = max(tolerance, 1e-14 * rows.reduce(0) { $0 + s.evaluator.scale(row: $1, index: s.index[$1] + shift) })
        func total() -> Double { largest + log(points.reduce(0) { $0 + exp($1.log - largest) } * step) }
        // Points are added halfway until the sum settles.
        var value = total()
        while points.count < Self.mostPoints {
            for k in -ends[0]..<ends[1] {
                let v = mode + (Double(k) + 0.5) * step, log = height(v)
                points.append((v, log))
                largest = max(largest, log)
            }
            step /= 2
            ends = ends.map { 2 * $0 }
            let finer = total(), change = abs(finer - value)
            value = finer
            if change <= tolerance {
                let scale = largest + log(points.reduce(0) { $0 + exp($1.log - largest) })
                return Integral(value: value - 0.5 * log(2 * .pi), points: points.compactMap {
                    let weight = exp($0.log - scale)
                    return weight > 1e-18 ? ($0.v, weight) : nil
                })
            }
        }
        return nil
    }

    // MARK: Likelihood

    func value(at p: [Double]) -> Double {
        guard let s = state(p) else { return -.infinity }
        var sum = 0.0
        for v in Parallel.map(members.count, cost: cost, { integral(members[$0], s)?.value ?? .nan }) { sum += v }
        return sum
    }

    /// (9) and (10)
    func gradient(at p: [Double]) -> [Double] {
        guard let s = state(p) else { return p.map { _ in .nan } }
        let q = rows.extraCount
        let all = Parallel.map(members.count, cost: 2 * cost) { g -> (rows: [Double], other: [Double])? in
            guard let integral = integral(members[g], s) else { return nil }
            var scores = [Double](repeating: 0, count: members[g].count), other = [Double](repeating: 0, count: q + 1)
            for (v, weight) in integral.points {
                let shift = s.sigma * v
                for (r, i) in members[g].enumerated() {
                    let d = s.evaluator.derivatives(row: i, index: s.index[i] + shift)
                    scores[r] += weight * d.index
                    other[q] += weight * shift * d.index
                    if d.a >= 0 { other[d.a] += weight * d.dA }
                    if d.b >= 0 { other[d.b] += weight * d.dB }
                }
            }
            return (scores, other)
        }
        var scores = s.index, other = [Double](repeating: 0, count: q + 1)
        for (g, part) in all.enumerated() {
            guard let part else { return p.map { _ in .nan } }
            for (r, i) in members[g].enumerated() { scores[i] = part.rows[r] }
            for k in other.indices { other[k] += part.other[k] }
        }
        return backend.multiply(x, transposeA: true, Matrix(vector: scores), transposeB: false).storage + other
    }

    /// (11) to (13), with E[ss′] − E[s]E[s]′ computed as the covariance of s.
    func hessian(at p: [Double]) -> Matrix {
        let k = x.columns, q = rows.extraCount, m = k + q + 1
        guard let s = state(p) else { return Matrix(rows: m, columns: m, repeating: .nan) }
        let all = Parallel.map(members.count, cost: 4 * cost) { g -> (curvatures: [Double], rest: Matrix)? in
            guard let integral = integral(members[g], s) else { return nil }
            let own = members[g]
            var curvatures = [Double](repeating: 0, count: own.count)
            // For each row, the averages of its derivatives in the index and in each other parameter.
            var cross = [Double](repeating: 0, count: own.count * (q + 1))
            var h = Matrix(rows: m, columns: m), scores: [[Double]] = [], mean = [Double](repeating: 0, count: m)
            for (v, weight) in integral.points {
                let shift = s.sigma * v
                var score = [Double](repeating: 0, count: m), first = 0.0, second = 0.0
                for (r, i) in own.enumerated() {
                    let d = s.evaluator.derivatives(row: i, index: s.index[i] + shift)
                    first += d.index
                    second += d.indexIndex
                    curvatures[r] += weight * d.indexIndex
                    cross[r * (q + 1) + q] += weight * shift * d.indexIndex
                    for j in 0..<k { score[j] += x[i, j] * d.index }
                    if d.a >= 0 {
                        score[k + d.a] += d.dA
                        cross[r * (q + 1) + d.a] += weight * d.indexA
                        h[k + d.a, k + d.a] += weight * d.dAA
                        h[k + d.a, m - 1] += weight * shift * d.indexA
                    }
                    if d.b >= 0 {
                        score[k + d.b] += d.dB
                        cross[r * (q + 1) + d.b] += weight * d.indexB
                        h[k + d.b, k + d.b] += weight * d.dBB
                        h[k + d.b, m - 1] += weight * shift * d.indexB
                        h[min(k + d.a, k + d.b), max(k + d.a, k + d.b)] += weight * d.dAB
                    }
                }
                score[m - 1] = shift * first
                h[m - 1, m - 1] += weight * (shift * shift * second + shift * first)
                for j in 0..<m { mean[j] += weight * score[j] }
                scores.append(score)
            }
            for (r, i) in own.enumerated() {
                for c in 0...q { for j in 0..<k { h[j, k + c] += x[i, j] * cross[r * (q + 1) + c] } }
            }
            for (score, point) in zip(scores, integral.points) {
                for b in 0..<m {
                    let scaled = point.weight * (score[b] - mean[b])
                    for a in 0...b { h[a, b] += scaled * (score[a] - mean[a]) }
                }
            }
            return (curvatures, h)
        }
        var weights = s.index, h = Matrix(rows: m, columns: m)
        for (g, part) in all.enumerated() {
            guard let part else { return Matrix(rows: m, columns: m, repeating: .nan) }
            for (r, i) in members[g].enumerated() { weights[i] = part.curvatures[r] }
            for b in 0..<m { for a in 0...b { h[a, b] += part.rest[a, b] } }
        }
        let main = weightedCrossProduct(x, weights, x, backend)
        for b in 0..<k { for a in 0...b { h[a, b] += main[a, b] } }
        for b in 0..<m { for a in 0..<b { h[b, a] = h[a, b] } }
        return h
    }

    // MARK: Results

    /// Each group's expected intercept given its data, σE[v].
    func effects(at p: [Double]) -> [[Double]] {
        guard let s = state(p) else { return members.map { _ in [.nan] } }
        return Parallel.map(members.count, cost: cost) { g -> [Double] in
            guard let integral = integral(members[g], s) else { return [.nan] }
            return [s.sigma * integral.points.reduce(0) { $0 + $1.v * $1.weight }]
        }
    }

    /// Twice the slope of the log-likelihood in σ² at σ = 0, T in (15). `p` holds the
    /// parameters without log σ.
    func slopeAtZero(_ p: [Double]) -> Double {
        guard let s = state(p + [-.infinity]) else { return .nan }
        return members.reduce(0) { sum, own in
            var first = 0.0, second = 0.0
            for i in own {
                let d = s.evaluator.derivatives(row: i, index: s.index[i])
                first += d.index
                second += d.indexIndex
            }
            return sum + first * first + second
        }
    }
}
