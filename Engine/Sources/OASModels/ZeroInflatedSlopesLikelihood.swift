import Foundation
import OASCore

/// A zero-inflated count model with up to three random effects of groups, intercepts and slopes, in its two parts:
/// index = x′b + offset + u′Γv for the counts and z′g + w′Γv for the extra zeros. The effects of different parts are independent.
/// Parameters are b, g, log α if the counts have it, then the entries of Γ, those of the counts first.
///
/// Docs/Maths.md, section 15, has the equations; the numbers in brackets are those used there.
struct ZeroInflatedSlopesLikelihood<Count: RowLikelihood>: GroupedObjective where Count.Evaluator: LaneRowEvaluator {
    let x: Matrix
    let offset: [Double]?
    let z: Matrix
    let y: [Double]
    let counts: Count
    /// The variables with random effects in each part; a column of ones for an intercept.
    let u: [[Double]], w: [[Double]]
    let covariance: RandomCovariance
    let members: [[Int]]
    let backend: any LinearAlgebraBackend
    /// The value, gradient and Hessian are asked for one after another at the same parameters.
    private var recent = Recent()
    /// Uses one coarse grid without checking it.
    private var isRough = false

    /// Close enough to climb most of the way.
    var roughly: Self {
        var copy = self
        copy.isRough = true
        copy.recent = Recent()
        return copy
    }

    init(x: Matrix, offset: [Double]?, z: Matrix, y: [Double], counts: Count, u: [[Double]], w: [[Double]], covariance: RandomCovariance,
         groups: [Int], count: Int, backend: any LinearAlgebraBackend) {
        var members = [[Int]](repeating: [], count: count)
        for (i, g) in groups.enumerated() { members[g].append(i) }
        self.x = x
        self.offset = offset
        self.z = z
        self.y = y
        self.counts = counts
        self.u = u
        self.w = w
        self.covariance = covariance
        self.members = members
        self.backend = backend
    }

    private typealias Vector = SIMD4<Double>
    private typealias Eight = SIMD8<Double>

    /// Eight points, one coordinate after another.
    private struct Points {
        var x = Eight(), y = Eight(), z = Eight()

        @inline(__always) func along(_ change: Vector) -> Eight { (change.x * x).addingProduct(Eight(repeating: change.y), y).addingProduct(Eight(repeating: change.z), z) }
        subscript(_ k: Int) -> Eight { k == 0 ? x : k == 1 ? y : z }
        mutating func set(_ lane: Int, _ v: Vector) { (x[lane], y[lane], z[lane]) = (v.x, v.y, v.z) }
        func point(_ lane: Int) -> Vector { Vector(x[lane], y[lane], z[lane], 0) }
    }

    /// Derivatives of one row at eight points, as in `TwoPartDerivatives`.
    private struct TwoPartLanes {
        var d1 = Eight(), d2 = Eight(), d3 = Eight(), d11 = Eight(), d12 = Eight(), d13 = Eight(), d22 = Eight(), d23 = Eight(), d33 = Eight()
    }

    /// The chances of an extra zero and of none.
    @inline(__always)
    private static func shares(_ second: Eight) -> (extra: Eight, none: Eight) {
        let isPositive = second .> 0, t = NormalLanes.exponential(second.replacing(with: -second, where: isPositive)), high = 1 / (1 + t), low = t * high
        return (low.replacing(with: high, where: isPositive), high.replacing(with: low, where: isPositive))
    }

    @inline(__always)
    private static func derivatives(_ rows: Evaluator, _ i: Int, isZero: Bool, _ first: Eight, _ second: Eight) -> TwoPartLanes {
        let count = rows.counts.lanes(row: i, first.replacing(with: 300, where: first .> 300)), (extra, none) = shares(second)
        guard isZero else {
            return TwoPartLanes(d1: count.index, d2: -extra, d3: count.dA, d11: count.indexIndex, d13: count.indexA, d22: -extra * none, d33: count.dAA)
        }
        // The chance that this zero is an extra one.
        let own = none * NormalLanes.exponential(count.value), sum = extra + own
        let r = (extra / sum).replacing(with: 1, where: sum .<= 0), q = 1 - r, both = r * q
        return TwoPartLanes(d1: q * count.index, d2: r - extra, d3: q * count.dA,
                            d11: q * count.indexIndex + both * count.index * count.index, d12: -both * count.index,
                            d13: q * count.indexA + both * count.index * count.dA, d22: both - extra * none, d23: -both * count.dA,
                            d33: q * count.dAA + both * count.dA * count.dA)
    }
    private typealias Evaluator = ZeroInflatedRows<Count>.Evaluator

    /// The number of random effects.
    private var d: Int { covariance.size }
    var parameterCount: Int { x.columns + z.columns + counts.extraCount + covariance.entries.count }
    private var cost: Int { [500, 3000, 60_000][d - 1] / (isRough ? 10 : 1) * Count.Evaluator.cost * max(1, x.rows / max(1, members.count)) }
    /// How far below its largest value the integrand no longer counts.
    private var drop: Double { isRough ? 16 : 40 }
    /// Beyond these the integral has no value and the search takes a shorter step. The rough version gives up sooner.
    private var mostBoxes: Int { isRough ? 20_000 : 400_000 }
    private var mostPoints: Int { isRough ? 200_000 : 4_000_000 }

    private struct State {
        let first: [Double], second: [Double], rows: Evaluator, factor: [[Double]]
    }

    private func state(_ p: [Double]) -> State? {
        let k = x.columns, m = z.columns, q = counts.extraCount
        guard let evaluator = counts.evaluator(Array(p[(k + m)..<(k + m + q)])) else { return nil }
        var first = backend.multiply(x, transposeA: false, Matrix(vector: Array(p.prefix(k))), transposeB: false).storage
        if let offset { for i in first.indices { first[i] += offset[i] } }
        let second = backend.multiply(z, transposeA: false, Matrix(vector: Array(p[k..<(k + m)])), transposeB: false).storage
        return State(first: first, second: second, rows: Evaluator(y: y, counts: evaluator), factor: covariance.factor(p.dropFirst(k + m + q)))
    }

    // MARK: Integration

    private final class Recent: @unchecked Sendable {
        private let lock = NSLock()
        private var parameters: [Double] = [], integrals: [Integral?] = []

        func get(_ p: [Double]) -> [Integral?]? { lock.withLock { !integrals.isEmpty && p == parameters ? integrals : nil } }
        func set(_ p: [Double], _ new: [Integral?]) { lock.withLock { (parameters, integrals) = (p, new) } }
    }

    private final class Failure: @unchecked Sendable {
        private let lock = NSLock()
        private var isSet = false
        var hasHappened: Bool { lock.withLock { isSet } }
        func happened() { lock.withLock { isSet = true } }
    }

    private func integrals(_ p: [Double], _ s: State) -> [Integral?] {
        if let known = recent.get(p) { return known }
        // One group without a value is enough to stop.
        let failure = Failure()
        let all = Parallel.map(members.count, cost: cost) { k -> Integral? in
            guard !failure.hasHappened else { return nil }
            let result = integral(members[k], s)
            if result == nil { failure.happened() }
            return result
        }
        // Kept only if they take less than about 400 MB.
        let isSmall = all.reduce(0) { $0 + ($1?.points.count ?? 0) } < 1_500_000
        recent.set(isSmall ? p : [], isSmall ? all : [])
        return all
    }

    /// Points v of one group with their weights, which add up to 1. Unused places have a weight of 0.
    private struct Integral {
        let value: Double, points: [(v: Points, weight: Eight)]
        /// E[v]
        let mean: Vector
    }

    /// One group's integrand on the log scale, G, in the coordinates w of v = Kw.
    private struct Group {
        /// The indices at w = 0 and their changes with w; p and q of (169) times K.
        let first: [Double], second: [Double]
        var one: [Vector], two: [Vector]
        let own: [Int], rows: Evaluator, isZero: [Bool]
        /// The columns of K, and the squared lengths of these.
        var axes = [Vector(1, 0, 0, 0), Vector(0, 1, 0, 0), Vector(0, 0, 1, 0)]
        var lengths = Vector(1, 1, 1, 0)

        /// Beyond this only the size of an index matters.
        private static var most: Double { 300 }

        func v(_ w: Vector) -> Vector { axes[0] * w.x + axes[1] * w.y + axes[2] * w.z }

        func height(_ w: Vector) -> Double {
            let v = v(w)
            var sum = -0.5 * (v * v).sum()
            for r in own.indices { sum += rows.value(row: own[r], min(first[r] + (one[r] * w).sum(), Self.most), second[r] + (two[r] * w).sum()) }
            return sum
        }

        /// The same at eight points.
        func heights(_ w: Points) -> Eight {
            let a = w.along(Vector(axes[0].x, axes[1].x, axes[2].x, 0)), b = w.along(Vector(axes[0].y, axes[1].y, axes[2].y, 0))
            let c = w.along(Vector(axes[0].z, axes[1].z, axes[2].z, 0))
            return logs(w, Points(), -0.5 * (a * a + b * b + c * c), zerosOnly: false)
        }

        /// The sum over the rows, each zero at the best place inside a box with half sides `half`. The factors of the extra zeros are
        /// multiplied, and their product is kept between 1 and 2.
        @inline(__always)
        private func logs(_ w: Points, _ half: Points, _ start: Eight, zerosOnly: Bool) -> Eight {
            var sum = start, product = Eight(repeating: 1), powers = SIMD8<Int64>(), lowest = product
            for r in own.indices where isZero[r] || !zerosOnly {
                var a = first[r] + w.along(one[r]), b = second[r] + w.along(two[r])
                if zerosOnly { a -= half.along(one[r].size); b += half.along(two[r].size) }
                a = a.replacing(with: Self.most, where: a .> Self.most)
                let count = rows.counts.values(row: own[r], a), (extra, none) = ZeroInflatedSlopesLikelihood.shares(b)
                let factor: Eight
                if isZero[r] { factor = extra + none * NormalLanes.exponential(count) } else {
                    sum += count
                    factor = none
                }
                lowest = lowest.replacing(with: factor, where: factor .< lowest)
                product *= factor.replacing(with: 1e-290, where: factor .< 1e-290)
                let bits = unsafeBitCast(product, to: SIMD8<Int64>.self), power = (bits &>> 52) &- 1023
                powers = powers &+ power
                product = unsafeBitCast(bits &- (power &<< 52), to: Eight.self)
            }
            sum += Lanes.log(product) + Eight(powers) * 0.6931471805599453
            // Far out the factors can be too small for this; those points are computed one by one.
            guard any(lowest .< 1e-290) || !(sum.sum().isFinite) else { return sum }
            for lane in 0..<8 {
                sum[lane] = start[lane]
                let w = w.point(lane), h = half.point(lane)
                for r in own.indices where isZero[r] || !zerosOnly {
                    let a = first[r] + (one[r] * w).sum() - (zerosOnly ? (one[r].size * h).sum() : 0), b = second[r] + (two[r] * w).sum() + (zerosOnly ? (two[r].size * h).sum() : 0)
                    sum[lane] += rows.value(row: own[r], min(a, Self.most), b)
                }
            }
            return sum
        }

        /// (171) and N of (172) for eight boxes.
        func bounds(_ w: Points, _ half: Points) -> (top: Eight, curvature: Points) {
            let v = Points(x: w.along(Vector(axes[0].x, axes[1].x, axes[2].x, 0)), y: w.along(Vector(axes[0].y, axes[1].y, axes[2].y, 0)),
                           z: w.along(Vector(axes[0].z, axes[1].z, axes[2].z, 0)))
            var slope = Points(x: -v.along(axes[0]), y: -v.along(axes[1]), z: -v.along(axes[2])), concave = -0.5 * (v.x * v.x + v.y * v.y + v.z * v.z)
            var bend = Points(x: Eight(repeating: lengths.x), y: Eight(repeating: lengths.y), z: Eight(repeating: lengths.z))
            for r in own.indices {
                let a = first[r] + w.along(one[r]), b = second[r] + w.along(two[r]), c = one[r], d = two[r]
                let at = ZeroInflatedSlopesLikelihood.derivatives(rows, own[r], isZero: isZero[r], a, b)
                let e = pointwiseMax(at.d11, -at.d11), f = pointwiseMax(at.d22, -at.d22)
                bend.x += e * (c.x * c.x) + f * (d.x * d.x)
                bend.y += e * (c.y * c.y) + f * (d.y * d.y)
                bend.z += e * (c.z * c.z) + f * (d.z * d.z)
                guard !isZero[r] else { continue }
                // log(1 − π) = −log(1 + e^b), also where that is too small for a Double.
                let rest = -pointwiseMax(b, Eight()) - Lanes.log1p(NormalLanes.exponential(-pointwiseMax(b, -b)))
                concave += rows.counts.values(row: own[r], pointwiseMin(a, Eight(repeating: Self.most))) + rest
                slope.x += at.d1 * c.x + at.d2 * d.x
                slope.y += at.d1 * c.y + at.d2 * d.y
                slope.z += at.d1 * c.z + at.d2 * d.z
            }
            concave += pointwiseMax(slope.x, -slope.x) * half.x + pointwiseMax(slope.y, -slope.y) * half.y + pointwiseMax(slope.z, -slope.z) * half.z
            return (logs(w, half, concave, zerosOnly: true), bend)
        }

        /// The slope at v = w, before any K, and the matrix whose inverse is KK′.
        func shape(_ v: Vector) -> (slope: Vector, matrix: [Vector]) {
            var slope = -v, matrix = axes
            for r in own.indices {
                let at = rows.derivatives(row: own[r], min(first[r] + (one[r] * v).sum(), Self.most), second[r] + (two[r] * v).sum())
                slope += at.d1 * one[r] + at.d2 * two[r]
                for a in 0..<3 { matrix[a] += (abs(at.d11) * one[r][a]) * one[r] + (abs(at.d22) * two[r][a]) * two[r] }
            }
            return (slope, matrix)
        }

        /// The value no point can pass.
        var ceiling: Double { own.indices.reduce(0) { isZero[$1] ? $0 : $0 + rows.counts.value(row: own[$1], index: log(rows.y[own[$1]])) } }
    }

    private struct Box {
        var low: Vector, high: Vector
        var top = 0.0, curvature = Vector()
        var middle: Vector { (low + high) / 2 }
        var half: Vector { (high - low) / 2 }
    }

    /// p and q of (169) for the rows of a group.
    private func loads(_ own: [Int], _ s: State) -> (one: [Vector], two: [Vector]) {
        let split = u.count
        var one = [Vector](repeating: Vector(), count: own.count), two = one
        for (r, i) in own.enumerated() {
            for m in 0..<split { for k in m..<split { one[r][m] += s.factor[k][m] * u[k][i] } }
            for m in split..<d { for k in m..<d { two[r][m] += s.factor[k][m] * w[k - split][i] } }
        }
        return (one, two)
    }

    /// The boxes that can hold G within `drop` of its largest value. Nil if there are too many.
    private func boxes(_ group: Group, _ start: Vector, _ edges: Vector) -> [Box]? {
        var best = group.height(start)
        guard best.isFinite else { return nil }
        // |v| is at most this where G counts.
        let reach = (2 * max(0, group.ceiling - best + drop)).squareRoot() + 1e-9
        guard reach.isFinite, edges.sum().isFinite else { return nil }
        var open = [Box(low: -reach * edges, high: reach * edges)], done: [Box] = [], seen = 0
        while !open.isEmpty {
            seen += open.count
            guard seen < mostBoxes else { return nil }
            for start in stride(from: 0, to: open.count, by: 8) {
                var middles = Points(), halves = middles
                let last = min(start + 8, open.count)
                for lane in 0..<8 {
                    let box = open[min(start + lane, last - 1)]
                    middles.set(lane, box.middle)
                    halves.set(lane, box.half)
                }
                best = max(best, group.heights(middles).max())
                let (tops, bends) = group.bounds(middles, halves)
                for i in start..<last {
                    open[i].top = tops[i - start].isNaN ? .infinity : tops[i - start]
                    open[i].curvature = bends.point(i - start)
                }
            }
            var next: [Box] = []
            for box in open {
                guard box.top >= best - drop else { continue }
                let ratio = box.half * box.curvature.squareRoot()
                let k = ratio.x >= ratio.y && ratio.x >= ratio.z ? 0 : ratio.y >= ratio.z ? 1 : 2
                guard ratio[k] > 1 else { done.append(box); continue }
                var low = box, high = box
                let middle = box.middle[k]
                (low.high[k], high.low[k]) = (middle, middle)
                next += [low, high]
            }
            open = next
        }
        return done.filter { $0.top >= best - drop }
    }

    /// Nil if the sum does not settle.
    private func integral(_ own: [Int], _ s: State) -> Integral? {
        let d = d, loads = loads(own, s)
        var group = Group(first: own.map { s.first[$0] }, second: own.map { s.second[$0] }, one: loads.one, two: loads.two,
                          own: own, rows: s.rows, isZero: own.map { y[$0] == 0 })

        // A peak, by steps along the slope that the sizes of the curvatures keep short. It only has to be close.
        var mode = Vector(), top = group.height(mode)
        guard top.isFinite else { return nil }
        var shape = [Vector](repeating: Vector(), count: 3)  // Cholesky factor of the matrix
        for round in 0..<100 {
            let (slope, matrix) = group.shape(mode)
            for a in 0..<3 {
                for b in 0...a {
                    var rest = matrix[a][b]
                    for c in 0..<b { rest -= shape[a][c] * shape[b][c] }
                    shape[a][b] = a == b ? rest.squareRoot() : rest / shape[b][b]
                }
            }
            guard shape[0].sum().isFinite, shape[1].sum().isFinite, shape[2].sum().isFinite else { return nil }
            if round == 99 { break }
            var step = slope
            for a in 0..<3 { for c in 0..<a { step[a] -= shape[a][c] * step[c] }; step[a] /= shape[a][a] }
            let decrement = (step * step).sum()
            if decrement < 1e-4 { break }
            for a in (0..<3).reversed() { for c in (a + 1)..<3 { step[a] -= shape[c][a] * step[c] }; step[a] /= shape[a][a] }
            var t = 1.0
            while t > 1e-9 {
                let value = group.height(mode + t * step)
                if value >= top { (mode, top) = (mode + t * step, value); break }
                t /= 2
            }
            if t <= 1e-9 { break }
        }
        // K is the inverse of the transposed factor, so w = K⁻¹v is the transposed factor times v.
        var start = Vector(), edges = Vector(), logSize = -0.5 * Double(d) * log(2 * .pi)
        for k in 0..<d {
            for a in k..<3 { start[k] += shape[a][k] * mode[a]; edges[k] += shape[a][k] * shape[a][k] }
            edges[k] = edges[k].squareRoot()
            logSize -= log(shape[k][k])
        }
        for j in 0..<3 {
            var axis = Vector()
            for a in (0...j).reversed() {
                var rest = a == j ? 1.0 : 0
                for c in (a + 1)..<(j + 1) { rest -= shape[c][a] * axis[c] }
                axis[a] = rest / shape[a][a]
            }
            group.axes[j] = axis
            group.lengths[j] = (axis * axis).sum()
        }
        for r in own.indices {
            let one = group.one[r], two = group.two[r]
            for j in 0..<3 { (group.one[r][j], group.two[r][j]) = ((one * group.axes[j]).sum(), (two * group.axes[j]).sum()) }
        }

        guard let boxes = boxes(group, start, edges), !boxes.isEmpty else { return nil }
        // (172)
        var size = Vector()
        for box in boxes { size = pointwiseMax(size, box.curvature.squareRoot()) }
        for r in own.indices { size = pointwiseMax(size, pointwiseMax(group.one[r].size, group.two[r].size)) }
        var step = Vector(1, 1, 1, 0)
        for k in 0..<d { step[k] = (isRough ? 1.3 : 0.9) / size[k] }
        guard step.x > 0, step.y > 0, step.z > 0 else { return nil }

        var points: [Points] = [], logs: [Eight] = []
        /// Adds the grid points (k + shift)·step inside the boxes, each of which holds its lower edges but not its upper ones.
        /// Returns the sum of their integrands over exp(`largest`), the highest so far.
        let largest = top
        func cover(_ shift: Double) -> Double {
            var block = Points(), lane = 0
            let from = logs.count
            func flush() {
                guard lane > 0 else { return }
                for rest in lane..<8 { block.set(rest, block.point(lane - 1)) }
                var values = group.heights(block)
                for rest in lane..<8 { values[rest] = -.infinity }
                points.append(block)
                logs.append(values)
                lane = 0
            }
            for box in boxes {
                func range(_ k: Int) -> Range<Int> {
                    guard k < d else { return 0..<1 }
                    let first = Int((box.low[k] / step[k] - shift).rounded(.up))
                    return first..<max(first, Int((box.high[k] / step[k] - shift).rounded(.up)))
                }
                func place(_ i: Int, _ k: Int) -> Double { k < d ? (Double(i) + shift) * step[k] : 0 }
                for c in range(2) {
                    for b in range(1) {
                        for a in range(0) {
                            block.set(lane, Vector(place(a, 0), place(b, 1), place(c, 2), 0))
                            lane += 1
                            if lane == 8 { flush() }
                        }
                    }
                }
            }
            flush()
            var sum = 0.0
            for k in from..<logs.count { sum += weights(logs[k]).sum() }
            return sum
        }
        /// The integrand over its value at the first peak. No point is much higher than e^40 times that, or the sum is not finite.
        func weights(_ logs: Eight) -> Eight {
            let above = logs - largest
            return above.max() < 700 ? Lanes.exp(above.replacing(with: -701, where: above .< -700)) : Eight(repeating: .infinity)
        }
        /// The value, and the points that count.
        func finished(_ sum: Double, grids: Double) -> Integral {
            var kept: [(v: Points, weight: Eight)] = [], block = Points(), weight = Eight(), lane = 0, mean = Vector()
            kept.reserveCapacity(points.count)
            for k in points.indices {
                let all = weights(logs[k]) / sum
                for i in 0..<8 where all[i] > 1e-15 {
                    let v = group.v(points[k].point(i))
                    block.set(lane, v)
                    weight[lane] = all[i]
                    mean += all[i] * v
                    lane += 1
                    if lane == 8 { kept.append((block, weight)); (lane, weight) = (0, Eight()) }
                }
            }
            if lane > 0 { kept.append((block, weight)) }
            let cell = (0..<d).reduce(0) { $0 + log(step[$1]) }
            return Integral(value: largest + log(sum / grids) + cell + logSize, points: kept, mean: mean)
        }
        // Rounding limits how closely the sums can agree when counts are very large.
        var rounding = 0.0
        for r in own.indices { rounding += s.rows.counts.scale(row: own[r], index: min(group.first[r] + (group.one[r] * start).sum(), 300)) }
        let settled = max(2e-8, 1e-14 * rounding)
        for _ in 0..<8 {
            var expected = 0.0
            for box in boxes {
                var cells = 1.0
                for k in 0..<d { cells = cells * (box.high[k] - box.low[k]) / step[k] }
                expected += cells
            }
            guard expected < Double(mostPoints) else { return nil }
            points.removeAll(keepingCapacity: true)
            logs.removeAll(keepingCapacity: true)
            let one = cover(0)
            if isRough { return one > 0 && one.isFinite ? finished(one, grids: 1) : nil }
            let two = cover(0.5)
            guard one.isFinite, two.isFinite, one + two > 0 else { return nil }
            if abs(log(one / two)) < settled { return finished(one + two, grids: 2) }
            step /= d == 3 ? Vector(repeating: 2.0.squareRoot()) : Vector(repeating: 2)
            for k in d..<3 { step[k] = 1 }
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

    /// The chain rule for the diagonal of Γ.
    private func inner(_ s: State) -> [Double] { covariance.entries.map { $0.row == $0.column ? s.factor[$0.row][$0.row] : 1 } }
    /// The variables with random effects of a group's rows, each effect in its place.
    private func variables(_ own: [Int]) -> [Vector] {
        own.map { i in
            var all = Vector()
            for k in 0..<d { all[k] = k < u.count ? u[k][i] : w[k - u.count][i] }
            return all
        }
    }

    /// (152), first part, with the terms of section 15
    func gradient(at p: [Double]) -> [Double] {
        guard let s = state(p) else { return p.map { _ in .nan } }
        let k = x.columns, m = z.columns, q = counts.extraCount, entries = covariance.entries, inner = inner(s), split = u.count
        let integrals = integrals(p, s)
        let all = Parallel.map(members.count, cost: 2 * cost) { g -> [Double]? in
            guard let integral = integrals[g] else { return nil }
            let own = members[g], loads = loads(own, s), variables = variables(own)
            var one = [Double](repeating: 0, count: own.count), two = one, result = [Double](repeating: 0, count: p.count)
            for (v, weight) in integral.points {
                var sums = (Eight(), Eight(), Eight()), extra = Eight()
                for (r, i) in own.enumerated() {
                    let at = Self.derivatives(s.rows, i, isZero: y[i] == 0, s.first[i] + v.along(loads.one[r]), s.second[i] + v.along(loads.two[r]))
                    one[r] += (weight * at.d1).sum()
                    two[r] += (weight * at.d2).sum()
                    extra += at.d3
                    let c = variables[r]
                    sums.0.addProduct(split > 0 ? at.d1 : at.d2, Eight(repeating: c.x))
                    sums.1.addProduct(split > 1 ? at.d1 : at.d2, Eight(repeating: c.y))
                    sums.2.addProduct(split > 2 ? at.d1 : at.d2, Eight(repeating: c.z))
                }
                if q == 1 { result[k + m] += (weight * extra).sum() }
                for (e, entry) in entries.enumerated() {
                    result[k + m + q + e] += inner[e] * (weight * (entry.row == 0 ? sums.0 : entry.row == 1 ? sums.1 : sums.2) * v[entry.column]).sum()
                }
            }
            for (r, i) in own.enumerated() {
                for j in 0..<k { result[j] += x[i, j] * one[r] }
                for j in 0..<m { result[k + j] += z[i, j] * two[r] }
            }
            return result
        }
        var sum = [Double](repeating: 0, count: p.count)
        for part in all {
            guard let part else { return p.map { _ in .nan } }
            for j in sum.indices { sum[j] += part[j] }
        }
        return sum
    }

    /// (151) and (152), with E[ss′] − E[s]E[s]′ computed as the covariance of s.
    func hessian(at p: [Double]) -> Matrix {
        let k = x.columns, m = z.columns, q = counts.extraCount, size = p.count, entries = covariance.entries, split = u.count
        guard let s = state(p) else { return Matrix(rows: size, columns: size, repeating: .nan) }
        let inner = inner(s), integrals = integrals(p, s), atR = k + m, atE = k + m + q
        let all = Parallel.map(members.count, cost: 4 * cost) { g -> [Double]? in
            guard let integral = integrals[g] else { return nil }
            let own = members[g], n = own.count, loads = loads(own, s), variables = variables(own)
            let xs = own.flatMap { i in (0..<k).map { x[i, $0] } }, zs = own.flatMap { i in (0..<m).map { z[i, $0] } }
            var h = [Double](repeating: 0, count: size * size), spread = [Double](repeating: 0, count: size * size)
            /// The entry of row a and column b, for a ≤ b.
            func add(_ a: Int, _ b: Int, _ value: Double) { h[b * size + a] += value }
            // For each row, the averages of its second derivatives times v, with the averages themselves in the last place.
            var r11 = [Vector](repeating: Vector(), count: n), r12 = r11, r22 = r11
            var r13 = [Double](repeating: 0, count: n), r23 = r13
            // The scores at E[v] lie close to their averages, so that no digits are lost in the covariance.
            var center = [Eight](repeating: Eight(), count: size), score = center, mean = [Double](repeating: 0, count: size)

            func visit(_ v: Points, _ weight: Eight?) {
                for j in 0..<size { score[j] = Eight() }
                var sums = (Eight(), Eight(), Eight()), mixed = sums, extra = (Eight(), Eight())
                // Second derivatives in the effects of the group: 00, 01, 02, 11, 12, 22.
                var products = (Eight(), Eight(), Eight(), Eight(), Eight(), Eight())
                for r in 0..<n {
                    let i = own[r], c = variables[r]
                    let at = Self.derivatives(s.rows, i, isZero: y[i] == 0, s.first[i] + v.along(loads.one[r]), s.second[i] + v.along(loads.two[r]))
                    for j in 0..<k { score[j].addProduct(Eight(repeating: xs[r * k + j]), at.d1) }
                    for j in 0..<m { score[k + j].addProduct(Eight(repeating: zs[r * m + j]), at.d2) }
                    sums.0.addProduct(split > 0 ? at.d1 : at.d2, Eight(repeating: c.x))
                    sums.1.addProduct(split > 1 ? at.d1 : at.d2, Eight(repeating: c.y))
                    sums.2.addProduct(split > 2 ? at.d1 : at.d2, Eight(repeating: c.z))
                    extra.0 += at.d3
                    guard let weight else { continue }
                    let a = weight * at.d11, b = weight * at.d12, e = weight * at.d22
                    r11[r] += Vector((a * v.x).sum(), (a * v.y).sum(), (a * v.z).sum(), a.sum())
                    r12[r] += Vector((b * v.x).sum(), (b * v.y).sum(), (b * v.z).sum(), b.sum())
                    r22[r] += Vector((e * v.x).sum(), (e * v.y).sum(), (e * v.z).sum(), e.sum())
                    @inline(__always) func bend(_ row: Int, _ column: Int) -> Eight { column < split ? at.d11 : row < split ? at.d12 : at.d22 }
                    products.0.addProduct(bend(0, 0), Eight(repeating: c.x * c.x))
                    products.1.addProduct(bend(0, 1), Eight(repeating: c.x * c.y))
                    products.2.addProduct(bend(0, 2), Eight(repeating: c.x * c.z))
                    products.3.addProduct(bend(1, 1), Eight(repeating: c.y * c.y))
                    products.4.addProduct(bend(1, 2), Eight(repeating: c.y * c.z))
                    products.5.addProduct(bend(2, 2), Eight(repeating: c.z * c.z))
                    if q == 1 {
                        extra.1 += at.d33
                        r13[r] += (weight * at.d13).sum()
                        r23[r] += (weight * at.d23).sum()
                        mixed.0.addProduct(split > 0 ? at.d13 : at.d23, Eight(repeating: c.x))
                        mixed.1.addProduct(split > 1 ? at.d13 : at.d23, Eight(repeating: c.y))
                        mixed.2.addProduct(split > 2 ? at.d13 : at.d23, Eight(repeating: c.z))
                    }
                }
                if q == 1 { score[atR] = extra.0 }
                func pick(_ all: (Eight, Eight, Eight), _ k: Int) -> Eight { k == 0 ? all.0 : k == 1 ? all.1 : all.2 }
                func product(_ a: Int, _ b: Int) -> Eight {
                    switch (min(a, b), max(a, b)) {
                    case (0, 0): products.0
                    case (0, 1): products.1
                    case (0, 2): products.2
                    case (1, 1): products.3
                    case (1, 2): products.4
                    default: products.5
                    }
                }
                for (e, a) in entries.enumerated() { score[atE + e] = inner[e] * v[a.column] * pick(sums, a.row) }
                guard let weight else { return }
                if q == 1 { add(atR, atR, (weight * extra.1).sum()) }
                for (e, a) in entries.enumerated() {
                    let own = weight * v[a.column] * inner[e]
                    if a.row == a.column { add(atE + e, atE + e, (weight * score[atE + e]).sum()) }
                    if q == 1 { add(atR, atE + e, (own * pick(mixed, a.row)).sum()) }
                    for f in 0...e { add(atE + f, atE + e, inner[f] * (own * v[entries[f].column] * product(a.row, entries[f].row)).sum()) }
                }
                for j in 0..<size {
                    score[j] -= center[j]
                    mean[j] += (weight * score[j]).sum()
                }
                for b in 0..<size {
                    let scaled = weight * score[b]
                    for a in 0...b { spread[b * size + a] += (scaled * score[a]).sum() }
                }
            }
            let middle = integral.mean
            visit(Points(x: Eight(repeating: middle.x), y: Eight(repeating: middle.y), z: Eight(repeating: middle.z)), nil)
            center = score
            for (v, weight) in integral.points { visit(v, weight) }
            for b in 0..<size { for a in 0...b { spread[b * size + a] -= mean[a] * mean[b] } }
            for r in 0..<n {
                for j in 0..<k {
                    let value = xs[r * k + j]
                    for l in 0...j { add(l, j, value * xs[r * k + l] * r11[r].w) }
                    for l in 0..<m { add(j, k + l, value * zs[r * m + l] * r12[r].w) }
                    if q == 1 { add(j, atR, value * r13[r]) }
                    for (e, a) in entries.enumerated() { add(j, atE + e, value * inner[e] * variables[r][a.row] * (a.row < split ? r11 : r12)[r][a.column]) }
                }
                for j in 0..<m {
                    let value = zs[r * m + j]
                    for l in 0...j { add(k + l, k + j, value * zs[r * m + l] * r22[r].w) }
                    if q == 1 { add(k + j, atR, value * r23[r]) }
                    for (e, a) in entries.enumerated() { add(k + j, atE + e, value * inner[e] * variables[r][a.row] * (a.row < split ? r12 : r22)[r][a.column]) }
                }
            }
            for j in h.indices { h[j] += spread[j] }
            return h
        }
        var sum = [Double](repeating: 0, count: size * size)
        for part in all {
            guard let part else { return Matrix(rows: size, columns: size, repeating: .nan) }
            for j in sum.indices { sum[j] += part[j] }
        }
        var h = Matrix(rows: size, columns: size, columnMajor: sum)
        for b in 0..<size { for a in 0..<b { h[b, a] = h[a, b] } }
        return h
    }

    // MARK: Results

    /// Each group's expected effects given its data, ΓE[v].
    func effects(at p: [Double]) -> [[Double]] {
        let none = [Double](repeating: .nan, count: d)
        guard let s = state(p) else { return members.map { _ in none } }
        return integrals(p, s).map { integral in
            guard let integral else { return none }
            return s.factor.map { row in row.indices.reduce(0) { $0 + row[$1] * integral.mean[$1] } }
        }
    }

    /// Only the models with one index need it.
    func slopeAtZero(_ p: [Double]) -> Double { .nan }
}

private extension SIMD4<Double> {
    /// The size of each element.
    var size: Self { pointwiseMax(self, -self) }
}

private extension SIMD8<Double> {
    @inline(__always) mutating func addProduct(_ a: Self, _ b: Self) { self = addingProduct(a, b) }
}
