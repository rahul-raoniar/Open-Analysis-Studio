import Foundation
import OASCore

/// CMP regression with a random intercept in the expected count. Parameters are b, g, then log σ. In the CMP model g is a constant.
///
/// A sum of rows can have several peaks if ν > 1, so a search with an upper bound finds every region that counts. Docs/Maths.md,
/// section 14, has the equations; the numbers in brackets are those used there.
struct CMPGroupsLikelihood: GroupedObjective {
    let x: Matrix
    let offset: [Double]?
    let z: Matrix
    let y: [Double]
    let backend: any LinearAlgebraBackend
    var tolerance = 1e-8

    /// Rows of a group that share x, z and the offset.
    private struct Kind {
        /// One of these rows.
        let row: Int
        var sums = CMPRowSums()
        /// The different counts, and how many rows have each.
        var counts: [Double: Double] = [:]
    }
    private let members: [[Kind]]
    /// The value, slopes and curvature are wanted at the same point one after the other, so the last integrals are kept.
    private let last = Last()

    private final class Last: @unchecked Sendable {
        private let lock = NSLock()
        private var point: [Double] = [], integrals: [Integral?] = [], curves: [Double: CMPCurve] = [:]

        func integrals(at p: [Double], _ compute: () -> [Integral?]) -> [Integral?] {
            lock.lock()
            defer { lock.unlock() }
            if point != p { (integrals, point) = (compute(), p) }
            return integrals
        }

        /// Those of the last point are used again.
        func curves(_ nus: [Double]) -> [Double: CMPCurve] {
            lock.lock()
            defer { lock.unlock() }
            var new: [Double: CMPCurve] = [:]
            for nu in nus { new[nu] = curves[nu] ?? CMPCurve(nu: nu) }
            curves = new
            return new
        }
    }

    init(x: Matrix, offset: [Double]?, z: Matrix, y: [Double], groups: [Int], count: Int, backend: any LinearAlgebraBackend) {
        self.x = x
        self.offset = offset
        self.z = z
        self.y = y
        self.backend = backend
        var members = [[Kind]](repeating: [], count: count), places = [[[Double]: Int]](repeating: [:], count: count)
        for (i, g) in groups.enumerated() {
            var key = (0..<x.columns).map { x[i, $0] }
            for j in 0..<z.columns { key.append(z[i, j]) }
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

    var parameterCount: Int { x.columns + z.columns + 1 }
    private var cost: Int { 100 * CMPRows.cost * max(1, x.rows / max(1, members.count)) }

    private struct State {
        let first: [Double], second: [Double], sigma: Double
        /// For each ν that many rows share.
        let curves: [Double: CMPCurve]
    }

    private func state(_ p: [Double]) -> State {
        let k = x.columns, m = z.columns
        var first = backend.multiply(x, transposeA: false, Matrix(vector: Array(p.prefix(k))), transposeB: false).storage
        if let offset { for i in first.indices { first[i] += offset[i] } }
        let second = backend.multiply(z, transposeA: false, Matrix(vector: Array(p[k..<(k + m)])), transposeB: false).storage
        var counts: [Double: Int] = [:]
        for own in members { for kind in own { counts[exp(second[kind.row]), default: 0] += 1 } }
        let curves = last.curves(counts.filter { $0.value >= 8 }.map(\.key))
        return State(first: first, second: second, sigma: exp(p[k + m]), curves: curves)
    }

    private static func sources(_ nus: [Double], _ s: State) -> [CMPSource] {
        var byNu: [Double: CMPSource] = [:]
        return nus.map { nu in
            if let known = byNu[nu] { return known }
            let new = CMPSource(nu: nu, curve: s.curves[nu])
            byNu[nu] = new
            return new
        }
    }

    // MARK: Integration

    private struct Integral {
        let value: Double
        /// Weights add up to 1. The roots are those of each kind of row, at each point in turn.
        let points: [(v: Double, weight: Double)], roots: [CMPTable.Root]
    }

    private static let mostPoints = 500_000, mostBoxes = 100_000
    /// How far below its largest value the integrand no longer counts.
    private static let drop = 40.0

    /// One group's integrand on the log scale, G.
    private final class Group {
        struct Point { let v: Double, height: Double, roots: [CMPTable.Root] }

        let kinds: [Kind], sigma: Double
        let index: [Double], nus: [Double], sources: [CMPSource]
        /// For each kind: its counts with the point at which each is most likely, and the value there.
        private let peaks: [[(y: Double, many: Double, v: Double, top: Double)]]
        /// The largest index of each kind that can be computed, once one was found that cannot.
        private var limits: [Double?]
        private var values: [Double: [CMPTable.Root?]] = [:]
        private var nearest: [CMPTable.Root?], nearestV = 0.0

        init(_ kinds: [Kind], _ s: State) {
            self.kinds = kinds
            sigma = s.sigma
            let own = kinds.map { s.first[$0.row] }, nus = kinds.map { exp(s.second[$0.row]) }
            let sources = CMPGroupsLikelihood.sources(nus, s)
            var tops: [Double: [Double: Double]] = [:]
            peaks = kinds.indices.map { k in
                kinds[k].counts.map { y, many in
                    guard y > 0 else { return (y, many, -Double.infinity, 0) }
                    let nu = nus[k], top: Double
                    if let known = tops[nu]?[y] { top = known } else {
                        // A count that cannot be computed leaves the bound open.
                        let root = sources[k].root(log(y))
                        top = root.map { y * $0.tau - $0.logTotal - nu * CMPTable.logFactorial(y) } ?? .infinity
                        tops[nu, default: [:]][y] = top
                    }
                    return (y, many, (log(y) - own[k]) / s.sigma, top)
                }
            }
            index = own
            self.nus = nus
            self.sources = sources
            limits = kinds.map { _ in nil }
            nearest = kinds.map { _ in nil }
        }

        /// The value no point can pass.
        var ceiling: Double {
            var sum = 0.0
            for own in peaks { for p in own { sum += p.many * p.top } }
            return sum
        }

        /// The root of each kind of row at v, nil where the distribution is too wide.
        func roots(_ v: Double) -> [CMPTable.Root?] {
            if let known = values[v] { return known }
            let new = kinds.indices.map { k -> CMPTable.Root? in
                let eta = index[k] + sigma * v
                guard let near = nearest[k] else { return sources[k].root(eta) }
                // The root moves by μ/V for each unit of the index.
                let from = exp(index[k] + sigma * nearestV), move = sigma * (v - nearestV) * from / near.variance
                return sources[k].root(eta, near: abs(move) < 1 ? near.tau + move : nil)
            }
            values[v] = new
            (nearest, nearestV) = (new, v)
            return new
        }

        func height(_ v: Double) -> Double {
            var sum = -v * v / 2
            for (k, root) in roots(v).enumerated() {
                guard let root else { return -.infinity }
                sum += kinds[k].sums.value(root, nus[k])
            }
            return sum
        }

        func point(_ v: Double) -> Point? {
            var all: [CMPTable.Root] = []
            for root in roots(v) {
                guard let root else { return nil }
                all.append(root)
            }
            return Point(v: v, height: height(v), roots: all)
        }

        /// N in (165)
        func curvature(_ v: Double) -> Double {
            var sum = 0.0
            for k in kinds.indices { sum += kinds[k].sums.count * nus[k] * exp(min(index[k] + sigma * v, 300)) }
            return 1 + sigma * sigma * sum
        }

        /// A root at an index between that of the wide point `v` and the peak of the row, found once for each kind.
        private func widest(_ k: Int) -> CMPTable.Root? {
            var limit = limits[k] ?? log(1e5) - 1e-9
            while limit > -20 {
                if let root = sources[k].root(limit) {
                    limits[k] = limit
                    return root
                }
                limit -= 0.25
            }
            return nil
        }

        /// (166)
        func bound(_ a: Double, _ b: Double) -> Double {
            var top = 0.0
            for k in kinds.indices {
                for p in peaks[k] {
                    if p.v >= a, p.v <= b { top += p.many * p.top; continue }
                    let v = p.v < a ? a : b
                    var root = roots(v)[k]
                    if root == nil, p.v < a {
                        // The row falls all the way from its peak, so its value anywhere before a is a bound too.
                        root = widest(k)
                        if let limit = limits[k], limit < index[k] + sigma * p.v { root = nil }
                    }
                    guard let root else { top += p.many * p.top; continue }
                    top += p.many * (p.y * root.tau - root.logTotal - nus[k] * CMPTable.logFactorial(p.y))
                }
            }
            let near = a <= 0 && b >= 0 ? 0 : min(abs(a), abs(b))
            return top - near * near / 2
        }

        func forget() { values = [:] }
    }

    /// The intervals that can hold G within 40 of its largest value. Nil if there are too many.
    private func boxes(_ group: Group) -> [(low: Double, high: Double)]? {
        var best = group.height(0)
        if !best.isFinite {
            // The middle of the group can be too wide at first. Its peak then lies further down.
            for v in stride(from: -0.5, through: -40, by: -0.5) where !best.isFinite { best = group.height(v) }
        }
        guard best.isFinite else { return nil }
        let reach = (2 * max(0, group.ceiling - best + Self.drop)).squareRoot() + 1e-9
        guard reach.isFinite else { return nil }
        // Outwards from 0 in short intervals. (166) for everything beyond a point can only fall as the point moves out, so each walk ends
        // where nothing further out can count, and far expected counts are never computed.
        let width = 1 / max(1, group.sigma)
        guard reach / width < Double(Self.mostBoxes) else { return nil }
        var done: [(low: Double, high: Double)] = []
        for side in [1.0, -1.0] {
            var near = 0.0
            while near < reach {
                let bound = side > 0 ? group.bound(near, reach) : group.bound(-reach, -near)
                if bound < best - Self.drop { break }
                let far = near + width, box = side > 0 ? (low: near, high: far) : (low: -far, high: -near)
                best = max(best, group.height((box.low + box.high) / 2))
                done.append(box)
                near = far
            }
        }
        return done.filter { group.bound($0.low, $0.high) >= best - Self.drop }.sorted { $0.low < $1.low }
    }

    /// Nil if the sum does not settle, or if a point that counts cannot be computed.
    private func integral(_ g: Int, _ s: State) -> Integral? {
        guard s.sigma > 0, s.sigma.isFinite else { return nil }
        let group = Group(members[g], s)
        guard let boxes = boxes(group), !boxes.isEmpty else { return nil }
        // (165), from the boxes whose middle matters
        let middles = boxes.map { ($0.low + $0.high) / 2 }, heights = middles.map(group.height), top = heights.max()!
        var widest = 1.0
        for (v, height) in zip(middles, heights) where height >= top - Self.drop { widest = max(widest, group.curvature(v)) }
        var step = 0.9 * min(1 / s.sigma, 1 / widest.squareRoot())
        guard step > 0 else { return nil }
        group.forget()

        /// G at the points (k + shift)·step inside the boxes, each of which holds its lower edge but not its upper one.
        func grid(_ shift: Double, room: Int) -> [Group.Point]? {
            var points: [Group.Point] = []
            for box in boxes {
                let low = (box.low / step - shift).rounded(.up), high = (box.high / step - shift).rounded(.up)
                guard high - low < Double(room - points.count) else { return nil }
                for k in Int(low)..<max(Int(low), Int(high)) {
                    guard let point = group.point((Double(k) + shift) * step) else { return nil }
                    points.append(point)
                }
            }
            group.forget()
            return points
        }
        func total(_ points: [Group.Point]) -> Double {
            let largest = points.reduce(-Double.infinity) { max($0, $1.height) }
            return largest + log(points.reduce(0) { $0 + exp($1.height - largest) })
        }
        // Rounding limits how closely the sums can agree when counts are very large.
        let size = members[g].reduce(0.0) { $0 + abs($1.sums.y * s.first[$1.row]) + exp(s.second[$1.row]) * $1.sums.l }
        let tolerance = max(tolerance, 1e-14 * size)
        guard var points = grid(0, room: Self.mostPoints) else { return nil }
        for _ in 0..<16 {
            guard let middle = grid(0.5, room: Self.mostPoints - points.count) else { return nil }
            let before = total(points)
            points += middle
            step /= 2
            let after = total(points)
            guard abs(after - before - log(2)) <= tolerance else { continue }
            var kept: [(v: Double, weight: Double)] = [], roots: [CMPTable.Root] = []
            for point in points {
                let weight = exp(point.height - after)
                guard weight > 1e-18 else { continue }
                kept.append((point.v, weight))
                roots += point.roots
            }
            return Integral(value: after + log(step) - 0.5 * log(2 * .pi), points: kept, roots: roots)
        }
        return nil
    }

    private func integrals(at p: [Double], _ s: State) -> [Integral?] {
        last.integrals(at: p) { Parallel.map(members.count, cost: cost) { integral($0, s) } }
    }

    // MARK: Likelihood

    func value(at p: [Double]) -> Double {
        var sum = 0.0
        for part in integrals(at: p, state(p)) { sum += part?.value ?? .nan }
        return sum
    }

    /// Calls `body` with the derivatives of every kind of row, at each point of a group's integral.
    private func walk(_ g: Int, _ integral: Integral, _ s: State, _ body: (_ v: Double, _ weight: Double, [TwoPartDerivatives]) -> Void) {
        let kinds = members[g], nus = kinds.map { exp(s.second[$0.row]) }
        let sources = Self.sources(nus, s), none = TwoPartDerivatives(d1: .nan, d2: .nan)
        for (place, point) in integral.points.enumerated() {
            let rows = kinds.indices.map { k -> TwoPartDerivatives in
                let eta = s.first[kinds[k].row] + s.sigma * point.v
                guard let m = sources[k].moments(eta, integral.roots[place * kinds.count + k]) else { return none }
                return kinds[k].sums.derivatives(m, nus[k])
            }
            body(point.v, point.weight, rows)
        }
    }

    /// (152), first part
    func gradient(at p: [Double]) -> [Double] {
        let s = state(p), k = x.columns, m = z.columns, integrals = integrals(at: p, s)
        let all = Parallel.map(members.count, cost: cost) { g -> [Double]? in
            guard let integral = integrals[g] else { return nil }
            var one = [Double](repeating: 0, count: members[g].count), two = one, spread = 0.0
            walk(g, integral, s) { v, weight, rows in
                var sum = 0.0
                for (r, d) in rows.enumerated() {
                    one[r] += weight * d.d1
                    two[r] += weight * d.d2
                    sum += d.d1
                }
                spread += weight * s.sigma * v * sum
            }
            var result = [Double](repeating: 0, count: p.count)
            for (r, kind) in members[g].enumerated() {
                for j in 0..<k { result[j] += x[kind.row, j] * one[r] }
                for j in 0..<m { result[k + j] += z[kind.row, j] * two[r] }
            }
            result[k + m] = spread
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
        let s = state(p), k = x.columns, m = z.columns, size = p.count, at = k + m, integrals = integrals(at: p, s)
        let all = Parallel.map(members.count, cost: 2 * cost) { g -> [Double]? in
            guard let integral = integrals[g] else { return nil }
            let kinds = members[g], n = kinds.count
            var h = [Double](repeating: 0, count: size * size), mean = [Double](repeating: 0, count: size)
            /// The entry of row a and column b, for a ≤ b.
            func add(_ a: Int, _ b: Int, _ value: Double) { h[b * size + a] += value }
            // Averages for each kind of row: 11, 12, 22, 11·σv, 12·σv.
            var rows = [Double](repeating: 0, count: 5 * n), scores: [Double] = []
            scores.reserveCapacity(size * integral.points.count)
            walk(g, integral, s) { v, w, own in
                let u = s.sigma * v
                var score = [Double](repeating: 0, count: size), first = 0.0, second = 0.0
                for (r, d) in own.enumerated() {
                    let i = kinds[r].row, o = 5 * r
                    for j in 0..<k { score[j] += x[i, j] * d.d1 }
                    for j in 0..<m { score[k + j] += z[i, j] * d.d2 }
                    first += d.d1
                    second += d.d11
                    rows[o] += w * d.d11
                    rows[o + 1] += w * d.d12
                    rows[o + 2] += w * d.d22
                    rows[o + 3] += w * u * d.d11
                    rows[o + 4] += w * u * d.d12
                }
                score[at] = u * first
                add(at, at, w * (u * u * second + u * first))
                for j in 0..<size { mean[j] += w * score[j] }
                scores += score
            }
            for (r, kind) in kinds.enumerated() {
                let i = kind.row, o = 5 * r
                for j in 0..<k {
                    let v = x[i, j]
                    for l in 0...j { add(l, j, v * x[i, l] * rows[o]) }
                    for l in 0..<m { add(j, k + l, v * z[i, l] * rows[o + 1]) }
                    add(j, at, v * rows[o + 3])
                }
                for j in 0..<m {
                    let v = z[i, j]
                    for l in 0...j { add(k + l, k + j, v * z[i, l] * rows[o + 2]) }
                    add(k + j, at, v * rows[o + 4])
                }
            }
            for (place, point) in integral.points.enumerated() {
                for b in 0..<size { scores[place * size + b] -= mean[b] }
                for b in 0..<size {
                    let scaled = point.weight * scores[place * size + b]
                    for a in 0...b { h[b * size + a] += scaled * scores[place * size + a] }
                }
            }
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

    /// Each group's expected intercept given its data, σE[v].
    func effects(at p: [Double]) -> [[Double]] {
        let s = state(p)
        return integrals(at: p, s).map { integral in
            guard let integral else { return [.nan] }
            return [s.sigma * integral.points.reduce(0) { $0 + $1.v * $1.weight }]
        }
    }

    /// Twice the slope of the log-likelihood in σ² at σ = 0, T in (155). `p` holds the parameters without log σ.
    func slopeAtZero(_ p: [Double]) -> Double {
        let s = state(p + [-.infinity])
        return Parallel.map(members.count, cost: 2 * CMPRows.cost * max(1, x.rows / max(1, members.count))) { g -> Double in
            var first = 0.0, second = 0.0
            for kind in members[g] {
                let nu = exp(s.second[kind.row]), table = CMPTable(nu: nu)
                guard let root = table.root(mean: exp(s.first[kind.row])), let m = table.moments(root) else { return .nan }
                let d = kind.sums.derivatives(m, nu)
                first += d.d1
                second += d.d11
            }
            return first * first + second
        }.reduce(0, +)
    }
}
