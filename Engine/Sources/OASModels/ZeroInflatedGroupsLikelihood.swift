import Foundation
import OASCore

/// A zero-inflated count model with a random intercept in the count part, in the extra-zero part, or independent ones in
/// both. Parameters are b, g, log α if the counts have it, then log σ of each random intercept.
///
/// A zero is not concave in its indices, so a group can have several far peaks. A search with an upper bound finds every
/// region that counts. Docs/Maths.md, section 13, has the equations; the numbers in brackets are those used there.
struct ZeroInflatedGroupsLikelihood<Count: RowLikelihood>: GroupedObjective {
    let x: Matrix
    let offset: [Double]?
    let z: Matrix
    let y: [Double]
    let counts: Count
    /// Whether the count part and the extra-zero part have a random intercept.
    let inCounts: Bool, inZeros: Bool
    /// The rows of each group, those with a zero first, and the number of zeros.
    let members: [(rows: [Int], zeros: Int)]
    let backend: any LinearAlgebraBackend
    var tolerance = 1e-8
    /// The value, slopes and curvature are wanted at the same point one after the other, so the last integrals are kept.
    private let last = Last()

    private final class Last: @unchecked Sendable {
        private let lock = NSLock()
        private var point: [Double] = [], integrals: [Integral?] = []

        func integrals(at p: [Double], _ compute: () -> [Integral?]) -> [Integral?] {
            lock.lock()
            defer { lock.unlock() }
            if point != p { (integrals, point) = (compute(), p) }
            return integrals
        }
    }

    private func integrals(at p: [Double], _ s: State) -> [Integral?] {
        last.integrals(at: p) { Parallel.map(members.count, cost: cost) { integral($0, s) } }
    }

    init(x: Matrix, offset: [Double]?, z: Matrix, y: [Double], counts: Count, inCounts: Bool, inZeros: Bool,
         groups: [Int], count: Int, backend: any LinearAlgebraBackend) {
        var zeros = [[Int]](repeating: [], count: count), others = zeros
        for (i, g) in groups.enumerated() { if y[i] == 0 { zeros[g].append(i) } else { others[g].append(i) } }
        self.x = x
        self.offset = offset
        self.z = z
        self.y = y
        self.counts = counts
        self.inCounts = inCounts
        self.inZeros = inZeros
        self.members = zip(zeros, others).map { ($0 + $1, $0.count) }
        self.backend = backend
    }

    private var effectCount: Int { (inCounts ? 1 : 0) + (inZeros ? 1 : 0) }
    var parameterCount: Int { x.columns + z.columns + counts.extraCount + effectCount }
    private var cost: Int { (effectCount == 2 ? 2000 : 150) * Count.Evaluator.cost * max(1, x.rows / max(1, members.count)) }

    private struct State {
        let first: [Double], second: [Double], rows: ZeroInflatedRows<Count>.Evaluator
        /// 0 for a part without a random intercept.
        let sigma: (Double, Double)
    }

    private func state(_ p: [Double]) -> State? {
        let k = x.columns, m = z.columns
        guard let evaluator = counts.evaluator(Array(p[(k + m)..<(k + m + counts.extraCount)])) else { return nil }
        var first = backend.multiply(x, transposeA: false, Matrix(vector: Array(p.prefix(k))), transposeB: false).storage
        if let offset { for i in first.indices { first[i] += offset[i] } }
        let second = backend.multiply(z, transposeA: false, Matrix(vector: Array(p[k..<(k + m)])), transposeB: false).storage
        let deviations = p.suffix(effectCount).map { exp($0) }
        return State(first: first, second: second, rows: .init(y: y, counts: evaluator),
                     sigma: (inCounts ? deviations[0] : 0, inZeros ? deviations.last! : 0))
    }

    // MARK: Integration

    private struct Integral {
        let value: Double
        /// The different values of v in each direction, and the points as places in these two lists. Weights add up to 1.
        let first: [Double], second: [Double]
        let points: [(a: Int, b: Int, weight: Double)]
    }

    private struct Box { var low: (Double, Double), high: (Double, Double) }

    /// Far more than any likely σ needs. A search may try a very large one for a moment.
    private static var mostBoxes: Int { 40_000 }
    private static var mostPoints: Int { 1_500_000 }
    /// How far below its largest value the integrand no longer counts.
    private static var drop: Double { 40 }

    /// Beyond this only the size of an index matters.
    private static func index(_ i: Int, _ a: Double, _ s: State) -> Double { min(s.first[i] + s.sigma.0 * a, 300) }

    /// One group's integrand on the log scale, G, and what the search needs of it. Nearly everything depends on one of the two
    /// directions alone and is kept, because the boxes and the grid use the same values again and again.
    private final class Group {
        /// For one value of v₁: the counts above zero with their part of the normal density, which is concave, its slope, and the
        /// sum of the sizes of their curvatures; and for each zero log f(0) with its derivatives.
        final class First {
            let rest: Double, slope: Double, bend: Double
            let zeros: [Double], slopes: [Double], bends: [Double]
            init(rest: Double, slope: Double, bend: Double, zeros: [Double], slopes: [Double], bends: [Double]) {
                (self.rest, self.slope, self.bend, self.zeros, self.slopes, self.bends) = (rest, slope, bend, zeros, slopes, bends)
            }
        }
        /// For one value of v₂: the chances of the rows not to be extra zeros, those of the counts above zero alone, the sum of the
        /// curvatures of these; and for each zero its second index and the density there.
        final class Second {
            let all: Double, others: Double, bend: Double
            let zeros: [Double], densities: [Double]
            init(all: Double, others: Double, bend: Double, zeros: [Double], densities: [Double]) {
                (self.all, self.others, self.bend, self.zeros, self.densities) = (all, others, bend, zeros, densities)
            }
        }
        let zeros: ArraySlice<Int>, others: ArraySlice<Int>, s: State
        private var firsts: [Double: First] = [:], seconds: [Double: Second] = [:]

        init(zeros: ArraySlice<Int>, others: ArraySlice<Int>, s: State) {
            self.zeros = zeros
            self.others = others
            self.s = s
        }

        func first(_ a: Double) -> First {
            if let known = firsts[a] { return known }
            var rest = -a * a / 2, slope = 0.0, bend = 0.0
            for i in others {
                let index = ZeroInflatedGroupsLikelihood.index(i, a, s), d = s.rows.counts.derivatives(row: i, index: index)
                rest += s.rows.counts.value(row: i, index: index)
                slope += d.index
                bend += abs(d.indexIndex)
            }
            var values: [Double] = [], slopes = values, bends = values
            values.reserveCapacity(zeros.count)
            slopes.reserveCapacity(zeros.count)
            bends.reserveCapacity(zeros.count)
            for i in zeros {
                let index = ZeroInflatedGroupsLikelihood.index(i, a, s), d = s.rows.counts.derivatives(row: i, index: index)
                values.append(s.rows.counts.value(row: i, index: index))
                slopes.append(d.index)
                bends.append(d.indexIndex)
            }
            let new = First(rest: rest, slope: s.sigma.0 * slope - a, bend: bend, zeros: values, slopes: slopes, bends: bends)
            firsts[a] = new
            return new
        }

        func second(_ b: Double) -> Second {
            if let known = seconds[b] { return known }
            var rest = 0.0, bend = 0.0, own = 0.0
            for i in others {
                let index = s.second[i] + s.sigma.1 * b
                rest += BinaryLink.logit.logLikelihood(index, y: 0)
                bend += BinaryLink.logit.density(index)
            }
            let values = zeros.map { s.second[$0] + s.sigma.1 * b }
            for index in values { own += BinaryLink.logit.logLikelihood(index, y: 0) }
            let new = Second(all: rest + own, others: rest, bend: bend, zeros: values, densities: values.map(BinaryLink.logit.density))
            seconds[b] = new
            return new
        }

        /// The sum of log(e^ζ + f(0)) over the zeros.
        func zeroRows(_ a: First, _ b: Second) -> Double {
            var sum = 0.0
            a.zeros.withUnsafeBufferPointer { a in
                b.zeros.withUnsafeBufferPointer { b in
                    for i in 0..<a.count {
                        let gap = abs(a[i] - b[i])
                        sum += max(a[i], b[i]) + (gap < 40 ? log1p(exp(-gap)) : 0)
                    }
                }
            }
            return sum
        }

        func height(_ a: Double, _ b: Double) -> Double {
            let x = first(a), z = second(b)
            return zeroRows(x, z) + x.rest + z.all - b * b / 2
        }

        /// The value no point can pass.
        var ceiling: Double { others.reduce(0) { $0 + s.rows.counts.value(row: $1, index: log(s.rows.y[$1])) } }

        /// N in (154)
        func curvature(_ a: Double, _ b: Double) -> (Double, Double) {
            let x = first(a), z = second(b)
            var one = x.bend, two = z.bend
            for i in x.zeros.indices {
                let r = BinaryLink.logit.probability(z.zeros[i] - x.zeros[i]), q = 1 - r
                one += abs(q * x.bends[i] + r * q * x.slopes[i] * x.slopes[i])
                two += abs(r * q - z.densities[i])
            }
            return (1 + s.sigma.0 * s.sigma.0 * one, 1 + s.sigma.1 * s.sigma.1 * two)
        }

        /// (153)
        func bound(_ box: Box) -> Double {
            let (a, c) = box.low, (b, d) = box.high
            let low = first(a), high = first(b), left = second(c), right = second(d)
            var top = zeroRows(low, right) + (right.all - right.others) + left.others
            if low.slope <= 0 { top += low.rest } else if high.slope >= 0 { top += high.rest } else {
                // The tangents of a concave function cross above it. Computed from the end with less rounding.
                let width = b - a, t = min(max((high.rest - low.rest - high.slope * width) / (low.slope - high.slope), 0), width)
                top += abs(low.rest) < abs(high.rest) ? low.rest + low.slope * t : high.rest - high.slope * (width - t)
            }
            let near = c <= 0 && d >= 0 ? 0 : min(abs(c), abs(d))
            top -= near * near / 2
            return top.isNaN ? .infinity : top
        }
    }

    /// The boxes that can hold G within 40 of its largest value. Nil if there are too many.
    private func boxes(_ group: Group) -> [Box]? {
        let sigma = group.s.sigma
        var best = group.height(0, 0)
        guard best.isFinite else { return nil }
        let reach = (2 * (group.ceiling - best + Self.drop)).squareRoot() + 1e-9
        guard reach.isFinite else { return nil }
        let half = (inCounts ? reach : 0, inZeros ? reach : 0)
        var open = [Box(low: (-half.0, -half.1), high: half)], done: [Box] = [], rounds = 0
        while !open.isEmpty {
            rounds += 1
            // A Double can be halved about 53 times in each direction. With an endless curvature, one box would be halved forever.
            guard open.count + done.count < Self.mostBoxes, rounds <= 110 else { return nil }
            for box in open { best = max(best, group.height((box.low.0 + box.high.0) / 2, (box.low.1 + box.high.1) / 2)) }
            var next: [Box] = []
            for box in open where group.bound(box) >= best - Self.drop {
                let middle = ((box.low.0 + box.high.0) / 2, (box.low.1 + box.high.1) / 2)
                let n = group.curvature(middle.0, middle.1)
                let ratio = ((box.high.0 - box.low.0) * max(1, sigma.0, n.0.squareRoot() / 2),
                             (box.high.1 - box.low.1) * max(1, sigma.1, n.1.squareRoot() / 2))
                guard max(ratio.0, ratio.1) > 1 else { done.append(box); continue }
                var low = box, high = box
                if ratio.0 >= ratio.1 { (low.high.0, high.low.0) = (middle.0, middle.0) } else { (low.high.1, high.low.1) = (middle.1, middle.1) }
                next += [low, high]
            }
            open = next
        }
        return done.filter { group.bound($0) >= best - Self.drop }
    }

    /// Nil if the sum does not settle.
    private func integral(_ g: Int, _ s: State) -> Integral? {
        let own = members[g], group = Group(zeros: own.rows[..<own.zeros], others: own.rows[own.zeros...], s: s)
        guard let boxes = boxes(group), !boxes.isEmpty else { return nil }
        // (154)
        var widest = (0.0, 0.0)
        for box in boxes {
            let n = group.curvature((box.low.0 + box.high.0) / 2, (box.low.1 + box.high.1) / 2)
            widest = (max(widest.0, n.0), max(widest.1, n.1))
        }
        var step = (inCounts ? 0.9 * min(1 / widest.0.squareRoot(), 1 / s.sigma.0) : 1,
                    inZeros ? 0.9 * min(1 / widest.1.squareRoot(), 1 / s.sigma.1) : 1)
        guard step.0 > 0, step.1 > 0 else { return nil }
        let isDouble = inCounts && inZeros

        /// G at the grid points (k + shift)·step inside the boxes, each of which holds its lower edges but not its upper ones.
        func grid(_ shift: Double) -> [(a: Double, b: Double, log: Double)]? {
            func range(_ low: Double, _ high: Double, _ step: Double, _ isOn: Bool) -> Range<Int> {
                guard isOn else { return 0..<1 }
                let first = Int((low / step - shift).rounded(.up))
                return first..<max(first, Int((high / step - shift).rounded(.up)))
            }
            let ranges = boxes.map { (range($0.low.0, $0.high.0, step.0, inCounts), range($0.low.1, $0.high.1, step.1, inZeros)) }
            let total = ranges.reduce(0) { $0 + $1.0.count * $1.1.count }
            guard total <= Self.mostPoints else { return nil }
            var points: [(a: Double, b: Double, log: Double)] = []
            points.reserveCapacity(total)
            for (first, second) in ranges {
                let across = second.map { inZeros ? (Double($0) + shift) * step.1 : 0 }.map { (b: $0, group.second($0)) }
                for k in first {
                    let a = inCounts ? (Double(k) + shift) * step.0 : 0, x = group.first(a)
                    for (b, z) in across { points.append((a, b, group.zeroRows(x, z) + x.rest + z.all - b * b / 2)) }
                }
            }
            return points
        }
        func finished(_ points: [(a: Double, b: Double, log: Double)], _ step: (Double, Double)) -> Integral {
            let largest = points.reduce(-Double.infinity) { max($0, $1.log) }
            let sum = points.reduce(0) { $0 + exp($1.log - largest) }
            let constant = 0.5 * Double(effectCount) * log(2 * .pi)
            var first: [Double: Int] = [:], second: [Double: Int] = [:], firsts: [Double] = [], seconds: [Double] = []
            func place(_ v: Double, _ places: inout [Double: Int], _ values: inout [Double]) -> Int {
                if let known = places[v] { return known }
                places[v] = values.count
                values.append(v)
                return values.count - 1
            }
            var kept: [(a: Int, b: Int, weight: Double)] = []
            for point in points {
                let weight = exp(point.log - largest) / sum
                if weight > 1e-18 { kept.append((place(point.a, &first, &firsts), place(point.b, &second, &seconds), weight)) }
            }
            return Integral(value: largest + log(sum) + log(step.0 * step.1) - constant, first: firsts, second: seconds, points: kept)
        }
        func total(_ points: [(a: Double, b: Double, log: Double)]) -> Double {
            let largest = points.reduce(-Double.infinity) { max($0, $1.log) }
            return largest + log(points.reduce(0) { $0 + exp($1.log - largest) })
        }
        // Rounding limits how closely the sums can agree when counts are very large.
        let tolerance = max(tolerance, 1e-14 * own.rows.reduce(0) { $0 + s.rows.counts.scale(row: $1, index: min(s.first[$1], 300)) })
        guard var points = grid(0) else { return nil }
        for _ in 0..<12 {
            guard let middle = grid(0.5) else { return nil }
            let difference = abs(total(middle) - total(points)) / 2
            points += middle
            if difference <= tolerance { return finished(points, isDouble ? (step.0 / 2, step.1) : (inCounts ? step.0 / 2 : 1, inZeros ? step.1 / 2 : 1)) }
            step = (inCounts ? step.0 / 2 : 1, inZeros ? step.1 / 2 : 1)
            // In one direction the points so far are the whole finer grid.
            if isDouble {
                guard let finer = grid(0) else { return nil }
                points = finer
            }
        }
        return nil
    }

    // MARK: Likelihood

    func value(at p: [Double]) -> Double {
        guard let s = state(p) else { return -.infinity }
        var sum = 0.0
        for part in integrals(at: p, s) { sum += part?.value ?? .nan }
        return sum
    }

    /// The derivatives of a group's rows at the points of its integral. Those of the count depend on v₁ alone, and the chance of an
    /// extra zero on v₂ alone.
    private struct Tables {
        /// For each value of v₁ and each row, for each value of v₂ and each row.
        let counts: [RowDerivatives], logs: [Double], shares: [Double], densities: [Double], indices: [Double]
        /// σv
        let first: [Double], second: [Double]

        init(_ integral: Integral, _ own: [Int], zeros: Int, _ s: State) {
            first = integral.first.map { s.sigma.0 * $0 }
            second = integral.second.map { s.sigma.1 * $0 }
            var counts: [RowDerivatives] = [], logs: [Double] = [], indices = logs
            for a in integral.first {
                for (r, i) in own.enumerated() {
                    let index = ZeroInflatedGroupsLikelihood.index(i, a, s)
                    counts.append(s.rows.counts.derivatives(row: i, index: index))
                    if r < zeros { logs.append(s.rows.counts.value(row: i, index: index)) }
                }
            }
            for shift in second { for i in own { indices.append(s.second[i] + shift) } }
            self.counts = counts
            self.logs = logs
            self.indices = indices
            shares = indices.map(BinaryLink.logit.probability)
            densities = indices.map(BinaryLink.logit.density)
        }
    }

    /// (152), first part
    func gradient(at p: [Double]) -> [Double] {
        guard let s = state(p) else { return p.map { _ in .nan } }
        let k = x.columns, m = z.columns, q = counts.extraCount, integrals = integrals(at: p, s)
        let all = Parallel.map(members.count, cost: 2 * cost) { g -> [Double]? in
            guard let integral = integrals[g] else { return nil }
            let own = members[g].rows, zeros = members[g].zeros, n = own.count, table = Tables(integral, own, zeros: zeros, s)
            var one = [Double](repeating: 0, count: n), two = one, result = [Double](repeating: 0, count: p.count)
            var byFirst = [Double](repeating: 0, count: table.first.count), bySecond = [Double](repeating: 0, count: table.second.count)
            var extra = 0.0, spread = (0.0, 0.0)
            for (a, b, weight) in integral.points {
                byFirst[a] += weight
                bySecond[b] += weight
                var first = 0.0, second = 0.0
                for r in 0..<zeros {
                    let share = BinaryLink.logit.probability(table.indices[b * n + r] - table.logs[a * zeros + r]), d = table.counts[a * n + r]
                    let slope = (1 - share) * d.index
                    first += slope
                    second += share
                    one[r] += weight * slope
                    two[r] += weight * share
                    if q == 1 { extra += weight * (1 - share) * d.dA }
                }
                spread.0 += weight * table.first[a] * first
                spread.1 += weight * table.second[b] * second
            }
            for (a, weight) in byFirst.enumerated() {
                for r in zeros..<n {
                    let d = table.counts[a * n + r]
                    one[r] += weight * d.index
                    spread.0 += weight * table.first[a] * d.index
                    if q == 1 { extra += weight * d.dA }
                }
            }
            for (b, weight) in bySecond.enumerated() {
                for r in 0..<n {
                    two[r] -= weight * table.shares[b * n + r]
                    spread.1 -= weight * table.second[b] * table.shares[b * n + r]
                }
            }
            for (r, i) in own.enumerated() {
                for j in 0..<k { result[j] += x[i, j] * one[r] }
                for j in 0..<m { result[k + j] += z[i, j] * two[r] }
            }
            if q == 1 { result[k + m] = extra }
            if inCounts { result[k + m + q] = spread.0 }
            if inZeros { result[p.count - 1] = spread.1 }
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
        let k = x.columns, m = z.columns, q = counts.extraCount, size = p.count
        guard let s = state(p) else { return Matrix(rows: size, columns: size, repeating: .nan) }
        let integrals = integrals(at: p, s)
        let all = Parallel.map(members.count, cost: 4 * cost) { g -> [Double]? in
            guard let integral = integrals[g] else { return nil }
            let own = members[g].rows, zeros = members[g].zeros, n = own.count, table = Tables(integral, own, zeros: zeros, s)
            let atR = k + m, atC = k + m + q, atZ = size - 1
            let xs = own.flatMap { i in (0..<k).map { x[i, $0] } }, zs = own.flatMap { i in (0..<m).map { z[i, $0] } }
            var h = [Double](repeating: 0, count: size * size), mean = [Double](repeating: 0, count: size)
            /// The entry of row a and column b, for a ≤ b.
            func add(_ a: Int, _ b: Int, _ value: Double) { h[b * size + a] += value }
            // Averages for each row: 11, 12, 22, 13, 23, 11·σv₁, 12·σv₂, 12·σv₁, 22·σv₂.
            var rows = [Double](repeating: 0, count: 9 * n)

            // What the counts above zero add for each v₁, and the chances of an extra zero for each v₂: scores and sums.
            var fromFirst = [Double](repeating: 0, count: table.first.count * size), fromSecond = [Double](repeating: 0, count: table.second.count * size)
            var weightFirst = [Double](repeating: 0, count: table.first.count), weightSecond = [Double](repeating: 0, count: table.second.count)
            var scores = [Double](repeating: 0, count: size * integral.points.count)
            for (a, b, weight) in integral.points {
                weightFirst[a] += weight
                weightSecond[b] += weight
            }
            for (a, u) in table.first.enumerated() {
                let w = weightFirst[a], at = a * size
                for r in zeros..<n {
                    let d = table.counts[a * n + r], o = 9 * r
                    for j in 0..<k { fromFirst[at + j] += xs[r * k + j] * d.index }
                    rows[o] += w * d.indexIndex
                    rows[o + 5] += w * u * d.indexIndex
                    if q == 1 {
                        fromFirst[at + atR] += d.dA
                        rows[o + 3] += w * d.indexA
                        add(atR, atR, w * d.dAA)
                        if inCounts { add(atR, atC, w * u * d.indexA) }
                    }
                    if inCounts {
                        fromFirst[at + atC] += u * d.index
                        add(atC, atC, w * (u * u * d.indexIndex + u * d.index))
                    }
                }
            }
            for (b, t) in table.second.enumerated() {
                let w = weightSecond[b], at = b * size
                for r in 0..<n {
                    let share = table.shares[b * n + r], density = table.densities[b * n + r], o = 9 * r
                    for j in 0..<m { fromSecond[at + k + j] -= zs[r * m + j] * share }
                    rows[o + 2] -= w * density
                    rows[o + 8] -= w * t * density
                    if inZeros {
                        fromSecond[at + atZ] -= t * share
                        add(atZ, atZ, -w * (t * t * density + t * share))
                    }
                }
            }
            for (place, point) in integral.points.enumerated() {
                let (a, b, w) = point, u = table.first[a], t = table.second[b], at = place * size
                for j in 0..<size { scores[at + j] = fromFirst[a * size + j] + fromSecond[b * size + j] }
                var sum = TwoPartDerivatives()
                for r in 0..<zeros {
                    let c = table.counts[a * n + r], o = 9 * r
                    let share = BinaryLink.logit.probability(table.indices[b * n + r] - table.logs[a * zeros + r]), other = 1 - share, both = share * other
                    // (150), without what depends on v₂ alone
                    let d1 = other * c.index, d11 = other * c.indexIndex + both * c.index * c.index, d12 = -both * c.index
                    for j in 0..<k { scores[at + j] += xs[r * k + j] * d1 }
                    for j in 0..<m { scores[at + k + j] += zs[r * m + j] * share }
                    sum.d1 += d1
                    sum.d2 += share
                    sum.d11 += d11
                    sum.d12 += d12
                    sum.d22 += both
                    rows[o] += w * d11
                    rows[o + 1] += w * d12
                    rows[o + 2] += w * both
                    rows[o + 5] += w * u * d11
                    rows[o + 6] += w * t * d12
                    rows[o + 7] += w * u * d12
                    rows[o + 8] += w * t * both
                    if q == 1 {
                        let d13 = other * c.indexA + both * c.index * c.dA, d23 = -both * c.dA
                        sum.d3 += other * c.dA
                        sum.d13 += d13
                        sum.d23 += d23
                        sum.d33 += other * c.dAA + both * c.dA * c.dA
                        rows[o + 3] += w * d13
                        rows[o + 4] += w * d23
                    }
                }
                if q == 1 {
                    scores[at + atR] += sum.d3
                    add(atR, atR, w * sum.d33)
                    if inCounts { add(atR, atC, w * u * sum.d13) }
                    if inZeros { add(atR, atZ, w * t * sum.d23) }
                }
                if inCounts {
                    scores[at + atC] += u * sum.d1
                    add(atC, atC, w * (u * u * sum.d11 + u * sum.d1))
                }
                if inZeros {
                    scores[at + atZ] += t * sum.d2
                    add(atZ, atZ, w * (t * t * sum.d22 + t * sum.d2))
                }
                if inCounts, inZeros { add(atC, atZ, w * u * t * sum.d12) }
                for j in 0..<size { mean[j] += w * scores[at + j] }
            }
            for r in 0..<n {
                let o = 9 * r
                for j in 0..<k {
                    let v = xs[r * k + j]
                    for l in 0...j { add(l, j, v * xs[r * k + l] * rows[o]) }
                    for l in 0..<m { add(j, k + l, v * zs[r * m + l] * rows[o + 1]) }
                    if q == 1 { add(j, atR, v * rows[o + 3]) }
                    if inCounts { add(j, atC, v * rows[o + 5]) }
                    if inZeros { add(j, atZ, v * rows[o + 6]) }
                }
                for j in 0..<m {
                    let v = zs[r * m + j]
                    for l in 0...j { add(k + l, k + j, v * zs[r * m + l] * rows[o + 2]) }
                    if q == 1 { add(k + j, atR, v * rows[o + 4]) }
                    if inCounts { add(k + j, atC, v * rows[o + 7]) }
                    if inZeros { add(k + j, atZ, v * rows[o + 8]) }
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

    /// Only the models with one index need it.
    func slopeAtZero(_ p: [Double]) -> Double { .nan }

    /// Each group's expected random intercepts given its data, σE[v], in the order of their parameters.
    func effects(at p: [Double]) -> [[Double]] {
        let none = [Double](repeating: .nan, count: effectCount)
        guard let s = state(p) else { return members.map { _ in none } }
        let integrals = integrals(at: p, s)
        return integrals.map { integral -> [Double] in
            guard let integral else { return none }
            return (inCounts ? [s.sigma.0 * integral.points.reduce(0) { $0 + integral.first[$1.a] * $1.weight }] : [])
                + (inZeros ? [s.sigma.1 * integral.points.reduce(0) { $0 + integral.second[$1.b] * $1.weight }] : [])
        }
    }
}
