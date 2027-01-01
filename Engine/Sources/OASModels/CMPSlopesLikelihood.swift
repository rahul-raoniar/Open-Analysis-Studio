import Foundation
import OASCore

/// CMP regression with up to three random effects of groups, an intercept and slopes, in the expected count:
/// index = x′b + offset + u′Γv, v ~ N(0, I). Parameters are b, g, then the entries of Γ. In the CMP model g is a constant.
///
/// The integral is that of Docs/Maths.md, section 15, with the bound of section 14. Section 17 has what is new, and the numbers in brackets.
struct CMPSlopesLikelihood: GroupedObjective {
    let x: Matrix
    let offset: [Double]?
    let z: Matrix
    /// The variables with random effects; a column of ones for the intercept.
    let u: [[Double]]
    let covariance: RandomCovariance
    let backend: any LinearAlgebraBackend
    private let members: [[Kind]]
    /// The value, gradient and Hessian are asked for one after another at the same parameters.
    private var recent = Recent()
    private let curves: Curves
    /// Uses one coarse grid without checking it.
    private var isRough = false

    private typealias Vector = SIMD4<Double>

    /// Rows of a group that share x, z, u and the offset.
    private struct Kind {
        /// One of these rows.
        let row: Int
        var sums = CMPRowSums()
        /// The different counts, and how many rows have each.
        var counts: [Double: Double] = [:]
    }

    var rough: any GroupedObjective {
        var copy = self
        copy.isRough = true
        copy.recent = Recent()
        return copy
    }

    init(x: Matrix, offset: [Double]?, z: Matrix, u: [[Double]], covariance: RandomCovariance, y: [Double], groups: [Int], count: Int, backend: any LinearAlgebraBackend) {
        (self.x, self.offset, self.z, self.u, self.covariance, self.backend) = (x, offset, z, u, covariance, backend)
        curves = Curves()
        var members = [[Kind]](repeating: [], count: count), places = [[[Double]: Int]](repeating: [:], count: count)
        for (i, g) in groups.enumerated() {
            var key = (0..<x.columns).map { x[i, $0] }
            for j in 0..<z.columns { key.append(z[i, j]) }
            for column in u { key.append(column[i]) }
            if let offset { key.append(offset[i]) }
            let place: Int
            if let known = places[g][key] { place = known } else {
                place = members[g].count
                places[g][key] = place
                members[g].append(Kind(row: i))
            }
            members[g][place].sums.add(y[i])
            members[g][place].counts[y[i], default: 0] += 1
        }
        self.members = members
    }

    /// The number of random effects.
    private var d: Int { covariance.size }
    var parameterCount: Int { x.columns + z.columns + covariance.entries.count }
    private var cost: Int { [2_000, 40_000, 1_000_000][d - 1] / (isRough ? 10 : 1) * max(1, x.rows / max(1, members.count)) }
    /// How far below its largest value the integrand no longer counts.
    private var drop: Double { isRough ? 16 : 40 }
    /// Beyond these the integral has no value and the search takes a shorter step.
    private var mostBoxes: Int { isRough ? 20_000 : 400_000 }
    private var mostPoints: Int { isRough ? 200_000 : 4_000_000 }

    private struct State {
        let first: [Double], nus: [Double], factor: [[Double]], curves: [Double: CMPCurve]
    }

    private func state(_ p: [Double]) -> State {
        let k = x.columns, m = z.columns
        var first = backend.multiply(x, transposeA: false, Matrix(vector: Array(p.prefix(k))), transposeB: false).storage
        if let offset { for i in first.indices { first[i] += offset[i] } }
        let nus = backend.multiply(z, transposeA: false, Matrix(vector: Array(p[k..<(k + m)])), transposeB: false).storage.map { exp($0) }
        return State(first: first, nus: nus, factor: covariance.factor(p.dropFirst(k + m)), curves: curves.get(nus))
    }

    /// With so many points a series pays off for every ν. They come from the shared `CMPSurface`. Those of the last parameters are used again.
    private final class Curves: @unchecked Sendable {
        private let lock = NSLock()
        private var known: [Double: CMPCurve] = [:]

        func get(_ nus: [Double]) -> [Double: CMPCurve] {
            lock.lock()
            defer { lock.unlock() }
            var new: [Double: CMPCurve] = [:]
            for nu in nus where new[nu] == nil { new[nu] = known[nu] ?? CMPCurve(nu: nu, readsSurface: true) }
            known = new
            return new
        }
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
            let result = integral(Group(members[k], self, s))
            if result == nil { failure.happened() }
            return result
        }
        // Kept only if they take less than about 400 MB.
        let isSmall = all.reduce(0) { $0 + ($1?.points.count ?? 0) } < 12_000_000
        recent.set(isSmall ? p : [], isSmall ? all : [])
        return all
    }

    /// Points v of one group, with their weights in the last place. The weights add up to 1.
    private struct Integral {
        let value: Double, points: [Vector]
    }

    /// One group's integrand on the log scale, G, in the coordinates w of v = Kw.
    private final class Group {
        let kinds: [Kind], nus: [Double], sources: [CMPSource]
        /// The index of each kind at w = 0, and its change with v and with w.
        let index: [Double], byV: [Vector]
        private(set) var byW: [Vector]
        /// The columns of K, and the squared lengths of these.
        private(set) var axes = [Vector(1, 0, 0, 0), Vector(0, 1, 0, 0), Vector(0, 0, 1, 0)]
        private var lengths = Vector(1, 1, 1, 0)
        /// For each kind: its counts, with the index at which each is most likely and the value there.
        private let peaks: [[(y: Double, many: Double, index: Double, top: Double)]]
        /// The largest index of each kind that can be computed, once one was found that cannot.
        private var limits: [Double?]
        /// Beyond this only the size of an index matters.
        private static let most = 300.0

        init(_ kinds: [Kind], _ model: CMPSlopesLikelihood, _ s: State) {
            self.kinds = kinds
            index = kinds.map { s.first[$0.row] }
            nus = kinds.map { s.nus[$0.row] }
            var byNu: [Double: CMPSource] = [:], tops: [Double: [Double: Double]] = [:]
            var sources: [CMPSource] = []
            for nu in nus {
                let source = byNu[nu] ?? CMPSource(nu: nu, curve: s.curves[nu])
                byNu[nu] = source
                sources.append(source)
            }
            self.sources = sources
            let own = nus
            peaks = kinds.indices.map { k in
                kinds[k].counts.map { y, many in
                    guard y > 0 else { return (y, many, -Double.infinity, 0) }
                    if let known = tops[own[k]]?[y] { return (y, many, log(y), known) }
                    // A count that cannot be computed leaves the bound open.
                    let root = sources[k].root(log(y))
                    let top = root.map { y * $0.tau - $0.logTotal - own[k] * CMPTable.logFactorial(y) } ?? .infinity
                    tops[own[k], default: [:]][y] = top
                    return (y, many, log(y), top)
                }
            }
            byV = kinds.map { kind in
                var load = Vector()
                for m in 0..<model.d { for k in m..<model.d { load[m] += s.factor[k][m] * model.u[k][kind.row] } }
                return load
            }
            byW = byV
            limits = kinds.map { _ in nil }
        }

        func turn(_ k: [Vector]) {
            axes = k
            for j in 0..<3 { lengths[j] = (k[j] * k[j]).sum() }
            byW = byV.map { load in Vector((load * k[0]).sum(), (load * k[1]).sum(), (load * k[2]).sum(), 0) }
        }

        func v(_ w: Vector) -> Vector { axes[0] * w.x + axes[1] * w.y + axes[2] * w.z }

        /// The value no point can pass.
        var ceiling: Double {
            var sum = 0.0
            for own in peaks { for p in own { sum += p.many * p.top } }
            return sum
        }

        func height(_ w: Vector) -> Double {
            let v = v(w)
            var sum = -0.5 * (v * v).sum()
            for k in kinds.indices {
                guard let root = sources[k].root(index[k] + (byW[k] * w).sum()) else { return -.infinity }
                sum += kinds[k].sums.value(root, nus[k])
            }
            return sum
        }

        /// νμ of a kind of row: the size of its second derivative without the narrow peaks, as in (165).
        private func bend(_ k: Int, _ eta: Double) -> Double { kinds[k].sums.count * nus[k] * exp(min(eta, Self.most)) }

        /// N of (189) at the middle of a box
        func curvature(_ w: Vector) -> Vector {
            var sum = lengths
            for k in kinds.indices { sum += bend(k, index[k] + (byW[k] * w).sum()) * (byW[k] * byW[k]) }
            return sum
        }

        /// The slope at v = w, before any K, and the matrix whose inverse is KK′. Nil where a distribution is too wide.
        func shape(_ v: Vector) -> (slope: Vector, matrix: [Vector])? {
            var slope = -v, matrix = axes
            for k in kinds.indices {
                let eta = index[k] + (byV[k] * v).sum()
                guard let root = sources[k].root(eta) else { return nil }
                let mean = exp(eta), sums = kinds[k].sums, own = bend(k, eta)
                slope += ((sums.y - sums.count * mean) * mean / root.variance) * byV[k]
                for a in 0..<3 { matrix[a] += (own * byV[k][a]) * byV[k] }
            }
            return (slope, matrix)
        }

        /// The root at the largest index of this kind that can be computed.
        private func widest(_ k: Int) -> (eta: Double, root: CMPTable.Root)? {
            var limit = limits[k] ?? log(1e5) - 1e-9
            while limit > -20 {
                if let root = sources[k].root(limit) {
                    limits[k] = limit
                    return (limit, root)
                }
                limit -= 0.25
            }
            return nil
        }

        /// (188): each count at the best index inside the box, and the normal density below its tangent plane.
        func bound(_ middle: Vector, _ half: Vector) -> Double {
            let v = v(middle)
            var top = -0.5 * (v * v).sum()
            for j in 0..<3 { top += abs((v * axes[j]).sum()) * half[j] }
            for k in kinds.indices {
                let eta = index[k] + (byW[k] * middle).sum(), change = byW[k] * half
                let side = abs(change.x) + abs(change.y) + abs(change.z), low = eta - side, high = eta + side
                var ends: (low: CMPTable.Root?, high: CMPTable.Root?) = (nil, nil)
                for p in peaks[k] {
                    let root: CMPTable.Root?
                    if p.index < low {
                        if ends.low == nil {
                            // The count is less and less likely beyond its peak, so its value at any index before `low` is a bound too.
                            ends.low = sources[k].root(low)
                            if ends.low == nil, let last = widest(k), last.eta < low { ends.low = last.root }
                        }
                        root = limits[k].map { $0 < p.index } == true ? nil : ends.low
                    } else if p.index > high {
                        if ends.high == nil { ends.high = sources[k].root(high) }
                        root = ends.high
                    } else { root = nil }
                    top += p.many * (root.map { p.y * $0.tau - $0.logTotal - nus[k] * CMPTable.logFactorial(p.y) } ?? p.top)
                }
            }
            return top
        }
    }

    private struct Box {
        var low: Vector, high: Vector
        var top = 0.0, curvature = Vector()
        var middle: Vector { (low + high) / 2 }
        var half: Vector { (high - low) / 2 }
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
            for i in open.indices {
                let middle = open[i].middle
                best = max(best, group.height(middle))
                open[i].top = group.bound(middle, open[i].half)
                open[i].curvature = group.curvature(middle)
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
    private func integral(_ group: Group) -> Integral? {
        let d = d
        // A peak, by steps along the slope that the sizes of the curvatures keep short. It only has to be close.
        var mode = Vector(), top = group.height(mode)
        guard top.isFinite else { return nil }
        var shape = [Vector](repeating: Vector(), count: 3)  // Cholesky factor of the matrix
        for round in 0..<100 {
            guard let (slope, matrix) = group.shape(mode) else { return nil }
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
            for a in 0..<3 {
                for c in 0..<a { step[a] -= shape[a][c] * step[c] }
                step[a] /= shape[a][a]
            }
            if (step * step).sum() < 1e-4 { break }
            for a in (0..<3).reversed() {
                for c in (a + 1)..<3 { step[a] -= shape[c][a] * step[c] }
                step[a] /= shape[a][a]
            }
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
            for a in k..<3 {
                start[k] += shape[a][k] * mode[a]
                edges[k] += shape[a][k] * shape[a][k]
            }
            edges[k] = edges[k].squareRoot()
            logSize -= log(shape[k][k])
        }
        var axes: [Vector] = []
        for j in 0..<3 {
            var axis = Vector()
            for a in (0...j).reversed() {
                var rest = a == j ? 1.0 : 0
                for c in (a + 1)..<(j + 1) { rest -= shape[c][a] * axis[c] }
                axis[a] = rest / shape[a][a]
            }
            axes.append(axis)
        }
        group.turn(axes)

        guard let boxes = boxes(group, start, edges), !boxes.isEmpty else { return nil }
        // (189)
        var size = Vector()
        for box in boxes { size = pointwiseMax(size, box.curvature.squareRoot()) }
        for load in group.byW { size = pointwiseMax(size, pointwiseMax(load, -load)) }
        var step = Vector(1, 1, 1, 0)
        for k in 0..<d { step[k] = (isRough ? 1.3 : 0.9) / size[k] }
        guard step.x > 0, step.y > 0, step.z > 0 else { return nil }

        let kinds = group.kinds.count, largest = top
        /// Points w, with G less its value at the first peak in the last place.
        var points: [Vector] = []
        /// The shifts of the second grid. An error that runs diagonally would be the same in both grids if these were all one half.
        let shifts = [0.5, 0.25, 0.125]
        /// Adds the grid points (k + shift)·step inside the boxes, each of which holds its lower edges but not its upper ones.
        /// Returns the sum of their integrands over exp(`largest`). Not finite if a distribution is too wide.
        func cover(_ isShifted: Bool) -> Double {
            var sum = 0.0, held = [Double](repeating: 0, count: kinds)
            for box in boxes {
                func range(_ k: Int) -> Range<Int> {
                    guard k < d else { return 0..<1 }
                    let shift = isShifted ? shifts[k] : 0
                    let first = Int((box.low[k] / step[k] - shift).rounded(.up))
                    return first..<max(first, Int((box.high[k] / step[k] - shift).rounded(.up)))
                }
                func place(_ i: Int, _ k: Int) -> Double { k < d ? (Double(i) + (isShifted ? shifts[k] : 0)) * step[k] : 0 }
                let along = range(0)
                guard !along.isEmpty else { continue }
                for c in range(2) {
                    for b in range(1) {
                        var w = Vector(0, place(b, 1), place(c, 2), 0)
                        for k in 0..<kinds { held[k] = group.index[k] + (group.byW[k] * w).sum() }
                        for a in along {
                            w.x = place(a, 0)
                            let v = group.v(w)
                            var height = -0.5 * (v * v).sum() - largest
                            for k in 0..<kinds {
                                guard let root = group.sources[k].root(held[k] + group.byW[k].x * w.x) else { return .infinity }
                                height += group.kinds[k].sums.value(root, group.nus[k])
                            }
                            if height > -80 {
                                sum += exp(height)
                                points.append(Vector(w.x, w.y, w.z, height))
                            }
                        }
                    }
                }
            }
            return sum
        }
        func finished(_ sum: Double, grids: Double) -> Integral {
            var kept: [Vector] = []
            kept.reserveCapacity(points.count)
            for w in points {
                let weight = exp(w.w) / sum
                guard weight > 1e-15 else { continue }
                var v = group.v(w)
                v.w = weight
                kept.append(v)
            }
            let cell = (0..<d).reduce(0) { $0 + log(step[$1]) }
            return Integral(value: largest + log(sum / grids) + cell + logSize, points: kept)
        }
        /// The averages of the slopes in b, g and the random effects over the points from `first` on. Where ν is large the slopes have
        /// narrow peaks that the values do not show.
        func slopes(_ first: Int, _ last: Int, _ total: Double) -> (Vector, Double) {
            var effects = Vector(), others = 0.0
            for w in points[first..<last] {
                let weight = exp(w.w) / total
                guard weight > 1e-12 else { continue }
                var v = group.v(w)
                v.w = 0
                for k in 0..<kinds {
                    guard let q = group.sources[k].moments(group.index[k] + (group.byV[k] * v).sum()) else { return (Vector(repeating: .nan), .nan) }
                    let at = group.kinds[k].sums.derivatives(q, group.nus[k])
                    effects += (weight * at.d1) * group.byV[k]
                    effects.w += weight * at.d1
                    others += weight * at.d2
                }
            }
            return (effects, others)
        }
        let hasPeaks = !isRough && group.nus.max()! > 4
        // Rounding limits how closely the sums can agree when counts are very large.
        var rounding = 0.0
        for own in group.kinds { rounding += abs(own.sums.l) + own.sums.count }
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
            let one = cover(false)
            if isRough { return one > 0 && one.isFinite ? finished(one, grids: 1) : nil }
            let half = points.count, two = cover(true)
            guard one.isFinite, two.isFinite, one + two > 0 else { return nil }
            if abs(log(one / two)) < settled {
                // The slopes are only made to settle where that takes no more than a few hundred thousand points.
                guard hasPeaks, expected < 100_000 else { return finished(one + two, grids: 2) }
                let a = slopes(0, half, one), b = slopes(half, points.count, two), gap = a.0 - b.0
                let largest = max(pointwiseMax(gap, -gap).max(), abs(a.1 - b.1))
                if !(largest > 3e-6) { return finished(one + two, grids: 2) }
            }
            step /= d == 3 ? Vector(repeating: 2.0.squareRoot()) : Vector(repeating: 2)
            for k in d..<3 { step[k] = 1 }
        }
        return nil
    }

    // MARK: Likelihood

    func value(at p: [Double]) -> Double {
        var sum = 0.0
        for integral in integrals(p, state(p)) { sum += integral?.value ?? .nan }
        return sum
    }

    /// The chain rule for the diagonal of Γ.
    private func inner(_ s: State) -> [Double] { covariance.entries.map { $0.row == $0.column ? s.factor[$0.row][$0.row] : 1 } }

    func gradient(at p: [Double]) -> [Double] { derivatives(p, hasCurvature: false).map(\.gradient) ?? p.map { _ in .nan } }

    func hessian(at p: [Double]) -> Matrix {
        let size = p.count
        guard let all = derivatives(p, hasCurvature: true) else { return Matrix(rows: size, columns: size, repeating: .nan) }
        var h = Matrix(rows: size, columns: size, columnMajor: all.hessian)
        for b in 0..<size { for a in 0..<b { h[b, a] = h[a, b] } }
        return h
    }

    /// (151) and (152) with the terms of (187). Nil if a group has no value.
    private func derivatives(_ p: [Double], hasCurvature: Bool) -> (gradient: [Double], hessian: [Double])? {
        let k = x.columns, m = z.columns, size = p.count, entries = covariance.entries, start = k + m, d = d
        let s = state(p), inner = inner(s), integrals = integrals(p, s)
        let all = Parallel.map(members.count, cost: (hasCurvature ? 4 : 2) * cost) { g -> (gradient: [Double], hessian: [Double])? in
            guard let integral = integrals[g] else { return nil }
            let group = Group(members[g], self, s), n = group.kinds.count
            let xs = group.kinds.flatMap { kind in (0..<k).map { x[kind.row, $0] } }, zs = group.kinds.flatMap { kind in (0..<m).map { z[kind.row, $0] } }
            let us = group.kinds.map { kind in
                var all = Vector()
                for j in 0..<d { all[j] = u[j][kind.row] }
                return all
            }
            var gradient = [Double](repeating: 0, count: size), h = [Double](repeating: 0, count: hasCurvature ? size * size : 0)
            /// The entry of row a and column b, for a ≤ b.
            func add(_ a: Int, _ b: Int, _ value: Double) { h[b * size + a] += value }
            // For each kind of row, the averages of its second derivatives times v, with the averages themselves in the last place.
            var r11 = [Vector](repeating: Vector(), count: n), r12 = r11, r22 = [Double](repeating: 0, count: n)
            // The scores less those of the first point, so that no digits are lost in the covariance.
            var score = [Double](repeating: 0, count: size), center: [Double]?, mean = score, spread = h
            for point in integral.points {
                let weight = point.w
                var v = point
                v.w = 0
                for j in 0..<size { score[j] = 0 }
                var sums = Vector(), products = [Vector](repeating: Vector(), count: hasCurvature ? 3 : 0)
                for r in 0..<n {
                    guard let q = group.sources[r].moments(group.index[r] + (group.byV[r] * v).sum()) else { return nil }
                    let at = group.kinds[r].sums.derivatives(q, group.nus[r]), c = us[r]
                    for j in 0..<k { score[j] += xs[r * k + j] * at.d1 }
                    for j in 0..<m { score[k + j] += zs[r * m + j] * at.d2 }
                    sums += at.d1 * c
                    guard hasCurvature else { continue }
                    var one = weight * at.d11 * v, two = weight * at.d12 * v
                    (one.w, two.w) = (weight * at.d11, weight * at.d12)
                    r11[r] += one
                    r12[r] += two
                    r22[r] += weight * at.d22
                    for a in 0..<d { products[a] += (at.d11 * c[a]) * c }
                }
                for (e, a) in entries.enumerated() { score[start + e] = inner[e] * v[a.column] * sums[a.row] }
                for j in 0..<size { gradient[j] += weight * score[j] }
                guard hasCurvature else { continue }
                for (e, a) in entries.enumerated() {
                    let own = weight * v[a.column] * inner[e]
                    if a.row == a.column { add(start + e, start + e, weight * score[start + e]) }
                    for f in 0...e { add(start + f, start + e, inner[f] * own * v[entries[f].column] * products[a.row][entries[f].row]) }
                }
                if let center { for j in 0..<size { score[j] -= center[j] } } else {
                    center = score
                    continue
                }
                for j in 0..<size { mean[j] += weight * score[j] }
                for b in 0..<size {
                    let scaled = weight * score[b]
                    for a in 0...b { spread[b * size + a] += scaled * score[a] }
                }
            }
            guard hasCurvature else { return (gradient, []) }
            for b in 0..<size { for a in 0...b { spread[b * size + a] -= mean[a] * mean[b] } }
            for r in 0..<n {
                for j in 0..<k {
                    let value = xs[r * k + j]
                    for l in 0...j { add(l, j, value * xs[r * k + l] * r11[r].w) }
                    for l in 0..<m { add(j, k + l, value * zs[r * m + l] * r12[r].w) }
                    for (e, a) in entries.enumerated() { add(j, start + e, value * inner[e] * us[r][a.row] * r11[r][a.column]) }
                }
                for j in 0..<m {
                    let value = zs[r * m + j]
                    for l in 0...j { add(k + l, k + j, value * zs[r * m + l] * r22[r]) }
                    for (e, a) in entries.enumerated() { add(k + j, start + e, value * inner[e] * us[r][a.row] * r12[r][a.column]) }
                }
            }
            for j in h.indices { h[j] += spread[j] }
            return (gradient, h)
        }
        var sum = (gradient: [Double](repeating: 0, count: size), hessian: [Double](repeating: 0, count: hasCurvature ? size * size : 0))
        for part in all {
            guard let part else { return nil }
            for j in part.gradient.indices { sum.gradient[j] += part.gradient[j] }
            for j in part.hessian.indices { sum.hessian[j] += part.hessian[j] }
        }
        return sum
    }

    // MARK: Results

    /// Each group's expected effects given its data, ΓE[v].
    func effects(at p: [Double]) -> [[Double]] {
        let s = state(p)
        return integrals(p, s).map { integral in
            guard let integral else { return [Double](repeating: .nan, count: d) }
            var mean = Vector()
            for point in integral.points { mean += point.w * point }
            return s.factor.map { row in row.indices.reduce(0) { $0 + row[$1] * mean[$1] } }
        }
    }

    /// The climbs try small deviations themselves.
    func slopeAtZero(_ p: [Double]) -> Double { .nan }
}
