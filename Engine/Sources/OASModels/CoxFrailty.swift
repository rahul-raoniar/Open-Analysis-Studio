import Foundation
import OASCore

/// The Cox model in which all rows of a group share a normal random intercept, known as a shared frailty (Ripatti & Palmgren, 2000).
/// The coefficients and the group effects maximize the penalized partial likelihood for a given σ, and σ maximizes the Laplace
/// approximation of the partial likelihood integrated over the groups. Docs/Maths.md, section 20.
struct CoxFrailty {
    /// Rows that end or are censored at the same time.
    private struct Time { let rows: Range<Int>, events: Int }

    /// The number of coefficients and of groups.
    let p: Int, q: Int
    /// Centred values, row after row, from the longest duration to the shortest.
    private let x: [Double]
    private let ended: [Bool], groups: [Int], times: [Time]
    private let backend: any LinearAlgebraBackend

    /// The largest penalized partial likelihood for one σ.
    struct Peak {
        /// The coefficients, and u of every group, which is its effect divided by σ.
        var b: [Double], u: [Double]
        var sigma: Double
        /// The Laplace approximation.
        var value: Double
        /// The inverse of the coefficients' part of the penalized information.
        var covariance: Matrix
    }

    init(_ x: Matrix, times: [Double], events: [Double], groups: [Int], count: Int, backend: any LinearAlgebraBackend) {
        let order = times.indices.sorted { times[$0] > times[$1] }
        let columns = (0..<x.columns).map { j in
            let c = x.column(j), mean = c.reduce(0, +) / Double(c.count)
            return c.map { $0 - mean }
        }
        (p, q) = (x.columns, count)
        self.x = order.flatMap { i in columns.map { $0[i] } }
        ended = order.map { events[$0] == 1 }
        self.groups = order.map { groups[$0] }
        self.backend = backend
        var blocks: [Time] = [], start = 0
        while start < order.count {
            var end = start
            while end < order.count, times[order[end]] == times[order[start]] { end += 1 }
            blocks.append(Time(rows: start..<end, events: order[start..<end].count { events[$0] == 1 }))
            start = end
        }
        self.times = blocks
    }

    private func index(_ b: [Double], _ v: [Double]) -> [Double] {
        ended.indices.map { i in
            var sum = v[groups[i]]
            for j in 0..<p { sum += x[i * p + j] * b[j] }
            return sum
        }
    }

    /// Efron's partial log-likelihood.
    private func value(_ b: [Double], _ v: [Double]) -> Double {
        let index = index(b, v), largest = index.max() ?? 0
        var value = 0.0, risk = 0.0
        for time in times {
            var tied = 0.0
            for i in time.rows {
                let weight = exp(index[i] - largest)
                risk += weight
                if ended[i] { tied += weight; value += index[i] - largest }
            }
            for l in 0..<time.events { value -= log(risk - Double(l) / Double(time.events) * tied) }
        }
        return value
    }

    /// The gradient of the partial log-likelihood in b and v, and its negative Hessian.
    private func derivatives(_ b: [Double], _ v: [Double]) -> (gradient: [Double], information: Matrix) {
        let n = ended.count, size = p + q, index = index(b, v), largest = index.max() ?? 0
        let weights = index.map { exp($0 - largest) }
        let eventCount = times.reduce(0) { $0 + $1.events }
        // One column for each ended duration: the average of the rows' values over those at risk.
        var means = [Double](repeating: 0, count: size * max(1, eventCount))
        var sums = [Double](repeating: 0, count: size), risk = 0.0, k = 0
        // Of each time, Σ 1/total, and the same with the share of the tied rows that is left out.
        var all = [Double](repeating: 0, count: times.count), left = all
        for (t, time) in times.enumerated() {
            var tied = 0.0, tiedSums = [Double](repeating: 0, count: time.events > 1 ? size : 0)
            for i in time.rows {
                let w = weights[i], isTied = ended[i] && time.events > 1
                risk += w
                sums[p + groups[i]] += w
                if isTied { tied += w; tiedSums[p + groups[i]] += w }
                for j in 0..<p {
                    sums[j] += w * x[i * p + j]
                    if isTied { tiedSums[j] += w * x[i * p + j] }
                }
            }
            for l in 0..<time.events {
                let share = Double(l) / Double(time.events), total = risk - share * tied
                all[t] += 1 / total
                left[t] += share / total
                if share == 0 { for j in 0..<size { means[k * size + j] = sums[j] / total } }
                else { for j in 0..<size { means[k * size + j] = (sums[j] - share * tiedSums[j]) / total } }
                k += 1
            }
        }
        var gradient = [Double](repeating: 0, count: size)
        let lines = Matrix(rows: size, columns: max(1, eventCount), columnMajor: means)
        var information = backend.multiply(lines, transposeA: false, lines, transposeB: true)
        information = Matrix(rows: size, columns: size, columnMajor: information.storage.map { -$0 })
        // A row is at risk at its own time and at all shorter ones, which come later in the order.
        var hazard = 0.0, t = times.count - 1
        var own = [Double](repeating: 0, count: n)
        while t >= 0 {
            hazard += all[t]
            for i in times[t].rows { own[i] = weights[i] * (hazard - (ended[i] ? left[t] : 0)) }
            t -= 1
        }
        for i in 0..<n {
            let g = p + groups[i], rest = (ended[i] ? 1 : 0) - own[i]
            gradient[g] += rest
            information[g, g] += own[i]
            for j in 0..<p {
                let a = x[i * p + j]
                gradient[j] += rest * a
                information[j, g] += own[i] * a
                information[g, j] += own[i] * a
                for m in 0..<p { information[j, m] += own[i] * a * x[i * p + m] }
            }
        }
        return (gradient, information)
    }

    /// How fast the approximation, which is the exact integral there, rises with σ² from σ = 0.
    func slopeAtZero(_ b: [Double]) -> Double {
        let (gradient, information) = derivatives(b, [Double](repeating: 0, count: q))
        return (0..<q).reduce(0) { $0 + gradient[p + $1] * gradient[p + $1] - information[p + $1, p + $1] } / 2
    }

    /// Nil if the climb does not arrive.
    func peak(sigma: Double, from start: Peak) -> Peak? {
        // The effects themselves change least from one σ to the next.
        var b = start.b, u = start.u.map { $0 * start.sigma / sigma }
        func penalized(_ b: [Double], _ u: [Double]) -> Double { value(b, u.map { $0 * sigma }) - u.reduce(0) { $0 + $1 * $1 } / 2 }
        var now = penalized(b, u), isLast = false
        for _ in 0..<100 {
            var (gradient, information) = derivatives(b, u.map { $0 * sigma })
            for g in p..<(p + q) {
                gradient[g] = gradient[g] * sigma - u[g - p]
                for j in 0..<(p + q) { information[g, j] *= sigma; information[j, g] *= sigma }
                information[g, g] += 1
            }
            // The groups come first in the factor, so that its first part is that of their information alone.
            let order = Array(p..<(p + q)) + Array(0..<p)
            var sorted = Matrix(rows: p + q, columns: p + q)
            for j in order.indices { for i in order.indices { sorted[i, j] = information[order[i], order[j]] } }
            guard let factor = backend.cholesky(sorted) else { return nil }
            if isLast {
                let logs = factor.diagonal.prefix(q).reduce(0) { $0 + log($1) }
                // The last part of the factor belongs to the information of b with the groups taken into account.
                var end = Matrix(rows: p, columns: p)
                for i in 0..<p { for j in 0...i { end[i, j] = factor[q + i, q + j] } }
                let half = p == 0 ? end : backend.solveTriangular(end, lower: true, transpose: false, Matrix.identity(p))
                let covariance = p == 0 ? end : backend.multiply(half, transposeA: true, half, transposeB: false)
                return Peak(b: b, u: u, sigma: sigma, value: now - logs, covariance: covariance)
            }
            let right = Matrix(vector: order.map { gradient[$0] })
            let step = backend.solveTriangular(factor, lower: true, transpose: true, backend.solveTriangular(factor, lower: true, transpose: false, right)).storage
            let gain = zip(step, right.storage).reduce(0) { $0 + $1.0 * $1.1 }
            guard gain.isFinite else { return nil }
            var size = 1.0
            while true {
                let nextB = (0..<p).map { b[$0] + size * step[q + $0] }, nextU = (0..<q).map { u[$0] + size * step[$0] }
                let next = penalized(nextB, nextU)
                if next >= now - 1e-11 * max(1, abs(now)) { (b, u, now) = (nextB, nextU, next); break }
                size /= 2
                if size < 1e-9 { return nil }
            }
            // Steps square the error, so after one this small the rest is rounding.
            isLast = size == 1 && gain < 1e-12
        }
        return nil
    }
}

extension Estimator {
    /// `x` includes the constant, which the Cox model leaves out. The parameters are the coefficients and log σ.
    func fitCoxFrailty(_ x: Matrix, isReduced: Bool, near: [Double]?) throws -> Result {
        let ordinary = try fit(x, as: .cox, isReduced: isReduced)
        let slopes = Matrix(columns: (1..<x.columns).map(x.column), rows: x.rows)
        let model = CoxFrailty(slopes, times: design.y, events: design.events!, groups: design.groups, count: design.groupNames.count, backend: backend)
        func withoutGroups() throws -> Result {
            guard isReduced else { throw ModelError.noGroupVariation(groupName, useInstead: .cox) }
            return Result(parameters: [], value: ordinary.value, covariance: Matrix(rows: 0, columns: 0), iterations: 0)
        }
        let b = ordinary.parameters.isEmpty ? [Double](repeating: 0, count: model.p) : ordinary.parameters
        startClimb()
        let first = CoxFrailty.Peak(b: b, u: [Double](repeating: 0, count: model.q), sigma: 1, value: ordinary.value, covariance: ordinary.covariance)
        var best: (log: Double, peak: CoxFrailty.Peak)?
        var steps = 0
        /// Keeps the best place so far, from which the next climb starts.
        func at(_ logSigma: Double, from start: CoxFrailty.Peak? = nil) throws -> Double {
            if isCancelled() { throw CancellationError() }
            guard let peak = model.peak(sigma: exp(logSigma), from: start ?? best?.peak ?? first) else { throw ModelError.didNotConverge }
            steps += 1
            if best == nil || peak.value > best!.peak.value { best = (logSigma, peak) }
            return peak.value
        }
        // A coarse search, since the approximation can have a second peak near σ = 0.
        var grid: [Double] = [0.02, 0.1, 0.25, 0.5, 1, 2].map { log($0) }
        if let last = near?.last { grid.append(last) }
        for place in grid { _ = try at(place) }
        while best!.log > log(1.9), best!.log < 5 { let before = best!.log; _ = try at(before + 0.7); if best!.log == before { break } }
        guard best!.log < 5 else { throw ModelError.sameDurationsWithinGroups(group: groupName, outcome: outcomeName) }
        let least = ordinary.value + 1e-9 * max(1, abs(ordinary.value))
        guard best!.peak.value > least || model.slopeAtZero(b) > 0 else { return try withoutGroups() }

        // Around the best place so far, a polynomial through nine values gives the top and the curvature there. The first is wide, the last narrow.
        var place = best!.log, curvature = 0.0, isDone = false
        for round in 0..<40 where !isDone {
            let step = round == 0 ? 0.25 : curvature < 0 ? 0.05 : 0.25, start = best!.peak
            var values = [Double](repeating: 0, count: 9)
            for k in 0..<9 { values[k] = try at(place + Double(k - 4) * step, from: start) }
            let highest = values.indices.max { values[$0] < values[$1] }!
            if place < -9 { return try withoutGroups() }
            if highest == 0 || highest == 8 { place += Double(highest - 4) * step; curvature = 0; continue }
            let top = Self.top(of: values, near: highest)
            guard top.curvature < 0 else {
                // So flat that rounding decides.
                if best!.peak.value <= least { return try withoutGroups() }
                throw ModelError.didNotConverge
            }
            isDone = curvature < 0 && abs(top.place) < 2
            place += top.place * step
            curvature = top.curvature / (step * step)
        }
        guard isDone else { throw ModelError.didNotConverge }
        guard let end = model.peak(sigma: exp(place), from: best!.peak) else { throw ModelError.didNotConverge }
        guard end.value > least else { return try withoutGroups() }
        // As in the literature, the errors of the coefficients are those for the estimated σ.
        var covariance = Matrix(rows: model.p + 1, columns: model.p + 1)
        for i in 0..<model.p { for j in 0..<model.p { covariance[i, j] = end.covariance[i, j] } }
        covariance[model.p, model.p] = -1 / curvature
        return Result(parameters: end.b + [place], value: end.value, covariance: covariance, iterations: steps)
    }

    /// The top of the polynomial of degree 8 through values at −4…4, near one of them, and its second derivative there.
    private static func top(of values: [Double], near highest: Int) -> (place: Double, curvature: Double) {
        // Newton's divided differences, which keep small differences between large values accurate.
        var c = values.map { $0 - values[4] }
        for order in 1..<9 { for k in stride(from: 8, through: order, by: -1) { c[k] = (c[k] - c[k - 1]) / Double(order) } }
        func derivatives(_ z: Double) -> (Double, Double) {
            var value = c[8], first = 0.0, second = 0.0
            for k in stride(from: 7, through: 0, by: -1) {
                let d = z - Double(k - 4)
                second = second * d + 2 * first
                first = first * d + value
                value = value * d + c[k]
            }
            return (first, second)
        }
        // The top lies between the neighbours of the highest value.
        var low = Double(highest - 5), high = Double(highest - 3), z = Double(highest - 4)
        for _ in 0..<100 {
            let (first, second) = derivatives(z)
            if first > 0 { low = z } else { high = z }
            var next = z - first / second
            if !(next > low && next < high) || second >= 0 { next = (low + high) / 2 }
            let moved = abs(next - z)
            z = next
            if moved < 1e-13 { break }
        }
        return (z, derivatives(z).1)
    }

    /// The effect of every group at the estimates.
    func coxGroupEffects(_ p: [Double]) -> [Double] {
        let slopes = Matrix(columns: (1..<design.x.columns).map(design.x.column), rows: design.x.rows), sigma = exp(p.last!)
        let model = CoxFrailty(slopes, times: design.y, events: design.events!, groups: design.groups, count: design.groupNames.count, backend: backend)
        let start = CoxFrailty.Peak(b: Array(p.dropLast()), u: [Double](repeating: 0, count: model.q), sigma: 1, value: 0, covariance: Matrix(rows: 0, columns: 0))
        return model.peak(sigma: sigma, from: start)?.u.map { $0 * sigma } ?? start.u
    }
}
