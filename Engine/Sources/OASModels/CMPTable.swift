import Foundation
import OASCore

/// The Conway–Maxwell–Poisson distribution for one ν and many means, as `CMPDistribution` for a single one. Powers of the counts are
/// kept, and the root for one mean starts from that of another nearby. For use in one thread. Docs/Maths.md, (161) to (163).
final class CMPTable {
    /// log λ for a mean, and log Z.
    struct Root {
        let tau: Double, logTotal: Double
        let variance: Double
    }

    /// Central moments, with l = log y!: `k21` = E[(y−μ)²(l−L)].
    struct Moments {
        let mean: Double
        let L: Double, V: Double, C: Double, W: Double, k30: Double, k21: Double, k12: Double
    }

    let nu: Double

    /// The limits that `CMPDistribution` has.
    private static let longest = 200_000, largestMean = 1e5
    /// log y and log y! for every count that these allow.
    nonisolated(unsafe) private static let logs: UnsafeMutablePointer<Double> = {
        let table = UnsafeMutablePointer<Double>.allocate(capacity: size)
        for y in 0..<size { table[y] = log(Double(y)) }
        return table
    }()
    nonisolated(unsafe) private static let factorials: UnsafeMutablePointer<Double> = {
        let table = UnsafeMutablePointer<Double>.allocate(capacity: size)
        for y in 0..<size { table[y] = lgamma(Double(y) + 1) }
        return table
    }()
    private static let size = 320_000

    /// y^−ν
    private var powers: UnsafeMutablePointer<Double>, powerCount = 0, powerRoom = 256
    private var weights: UnsafeMutablePointer<Double>, weightRoom = 256

    /// The terms in `weights` belong to these.
    private var known: (theta: Double, sums: Sums)?

    init(nu: Double) {
        self.nu = nu
        powers = .allocate(capacity: powerRoom)
        weights = .allocate(capacity: weightRoom)
    }
    deinit {
        powers.deallocate()
        weights.deallocate()
    }

    static func logFactorial(_ y: Double) -> Double { y < Double(size) ? factorials[Int(y)] : lgamma(y + 1) }

    private func needPowers(_ count: Int) {
        guard count > powerCount else { return }
        if count > powerRoom {
            let room = max(count, 2 * powerRoom), wider = UnsafeMutablePointer<Double>.allocate(capacity: room)
            wider.update(from: powers, count: powerCount)
            powers.deallocate()
            (powers, powerRoom) = (wider, room)
        }
        let logs = Self.logs
        for y in powerCount..<count { powers[y] = exp(-nu * logs[y]) }
        powerCount = count
    }

    private func needWeights(_ count: Int) {
        guard count > weightRoom else { return }
        let room = max(count, 2 * weightRoom), wider = UnsafeMutablePointer<Double>.allocate(capacity: room)
        wider.update(from: weights, count: weightRoom)
        weights.deallocate()
        (weights, weightRoom) = (wider, room)
    }

    private struct Sums {
        let first: Int, mode: Int, count: Int, total: Double, mean: Double, variance: Double
    }

    private typealias Eight = SIMD8<Double>
    private static let steps = Eight(0, 1, 2, 3, 4, 5, 6, 7)
    @inline(__always) private static func eight(_ p: UnsafeMutablePointer<Double>, _ k: Int) -> Eight {
        UnsafeRawPointer(p + k).loadUnaligned(as: Eight.self)
    }

    /// The terms of Z, relative to the largest, in `weights`. Nil if there would be too many.
    private func sums(_ theta: Double) -> Sums? {
        if let known, known.theta == theta { return known.sums }
        known = nil
        let peak = max(0, exp(min(theta / nu, 50)).rounded(.down))
        guard peak < Self.largestMean + 2 else { return nil }
        let mode = Int(peak), logs = Self.logs, nu = nu
        // λ and y^−ν can overflow for a very large ν.
        let isLarge = abs(theta) > 500 || nu * logs[mode + 1] > 500, lambda = isLarge ? 0 : exp(theta)
        needPowers(mode + 32)
        // Downwards, then turned round.
        var below = 0, w = 1.0, y = mode
        while y > 0 {
            w *= isLarge ? exp(nu * logs[y] - theta) : 1 / (lambda * powers[y])
            if w < 1e-22 { break }
            if below == weightRoom { needWeights(below + 1) }
            weights[below] = w
            below += 1
            y -= 1
        }
        var a = 0, b = below - 1
        while a < b {
            (weights[a], weights[b]) = (weights[b], weights[a])
            a += 1
            b -= 1
        }
        var count = below
        needWeights(count + 1)
        weights[count] = 1
        count += 1
        w = 1
        y = mode
        while true {
            y += 1
            if y >= powerCount { needPowers(min(Self.size, 2 * y)) }
            guard y < Self.size - 1 else { return nil }
            let ratio = isLarge ? exp(theta - nu * logs[y]) : lambda * powers[y]
            w *= ratio
            if count == weightRoom { needWeights(count + 1) }
            weights[count] = w
            count += 1
            if ratio < 1, w < 1e-22 * (1 - ratio) { break }
            if count - below > Self.longest { return nil }
        }
        let first = mode - below, weights = weights
        // Counted from the mode, which loses no digits when the counts are large.
        let whole = count & ~7
        var totals = Eight(), sums = Eight(), at = Self.steps - Double(below)
        for k in stride(from: 0, to: whole, by: 8) {
            let w = Self.eight(weights, k)
            totals += w
            sums += w * at
            at += 8
        }
        var total = totals.sum(), sum = sums.sum()
        for k in whole..<count {
            total += weights[k]
            sum += weights[k] * Double(k - below)
        }
        let shift = sum / total
        var squares = Eight()
        at = Self.steps - (Double(below) + shift)
        for k in stride(from: 0, to: whole, by: 8) {
            squares += Self.eight(weights, k) * at * at
            at += 8
        }
        var variance = squares.sum()
        for k in whole..<count {
            let d = Double(k - below) - shift
            variance += weights[k] * d * d
        }
        let all = Sums(first: first, mode: mode, count: count, total: total, mean: Double(mode) + shift, variance: variance / total)
        known = (theta, all)
        return all
    }

    /// `near` is a guess of log λ. Nil if the distribution is too wide to compute.
    func root(mean: Double, near: Double? = nil) -> Root? {
        guard mean > 0, mean < Self.largestMean, nu > 1e-8, nu < 1e4 else { return nil }
        var theta: Double
        if let near, near.isFinite { theta = near } else {
            theta = nu < 1 ? log(mean) - (1 - nu) * log1p(mean) : nu * log(max(mean + (nu - 1) / (2 * nu), 1e-3 * mean))
            if nu > 1, mean < 1 { theta = min(theta, log(mean) + 1) }
        }
        func finished(_ s: Sums) -> Root {
            let largest = Double(s.mode) * theta - nu * Self.factorials[s.mode]
            return Root(tau: theta, logTotal: largest + log(s.total), variance: s.variance)
        }
        var low = -Double.infinity, high = Double.infinity
        for _ in 0..<200 {
            var step: Double
            if let sums = sums(theta) {
                let error = log(sums.mean / mean)
                if error > 0 { high = theta } else { low = theta }
                step = -error * sums.mean / sums.variance
                let small = 1e-15 * max(1, abs(theta))
                if abs(error) < 1e-14 || abs(step) < small || high - low < small { return finished(sums) }
            } else {
                high = theta
                step = -1
            }
            var next = theta + max(-3, min(3, step))
            if next <= low || next >= high {
                next = low.isFinite && high.isFinite ? (low + high) / 2 : low.isFinite ? theta + 0.5 : theta - 0.5
            }
            // The last digits can flicker; accept what has been reached.
            if next == theta { return sums(theta).map(finished) }
            theta = next
        }
        return nil
    }

    func moments(_ root: Root) -> Moments? {
        guard let s = sums(root.tau) else { return nil }
        let l = Self.factorials + s.first, w = weights, offset = Double(s.first) - s.mean
        // Counted from log y! at the mode, for the same reason.
        let middle = Self.factorials[s.mode]
        let whole = s.count & ~7
        var sums = Eight()
        for k in stride(from: 0, to: whole, by: 8) { sums += Self.eight(w, k) * (Self.eight(l, k) - middle) }
        var sum = sums.sum()
        for k in whole..<s.count { sum += w[k] * (l[k] - middle) }
        let L = sum / s.total
        var vV = Eight(), vC = Eight(), vW = Eight(), v30 = Eight(), v21 = Eight(), v12 = Eight(), at = Self.steps + offset
        let from = Eight(repeating: middle + L)
        for k in stride(from: 0, to: whole, by: 8) {
            let dy = at, dl = Self.eight(l, k) - from, p = Self.eight(w, k)
            let py = p * dy, pl = p * dl
            let yy = py * dy, yl = py * dl, ll = pl * dl
            vV += yy
            vC += yl
            vW += ll
            v30 += yy * dy
            v21 += yy * dl
            v12 += ll * dy
            at += 8
        }
        var V = vV.sum(), C = vC.sum(), W = vW.sum(), k30 = v30.sum(), k21 = v21.sum(), k12 = v12.sum()
        for k in whole..<s.count {
            let dy = Double(k) + offset, dl = l[k] - middle - L, p = w[k]
            let yy = p * dy * dy, yl = p * dy * dl, ll = p * dl * dl
            V += yy
            C += yl
            W += ll
            k30 += yy * dy
            k21 += yy * dl
            k12 += ll * dy
        }
        let t = 1 / s.total
        return Moments(mean: s.mean, L: middle + L, V: V * t, C: C * t, W: W * t, k30: k30 * t, k21: k21 * t, k12: k12 * t)
    }
}

/// Rows with the same variables, whose likelihood depends on their counts through three sums.
struct CMPRowSums {
    /// The number of rows, the sum of the counts and that of log y!.
    var count = 0.0, y = 0.0, l = 0.0

    mutating func add(_ value: Double) {
        count += 1
        y += value
        l += CMPTable.logFactorial(value)
    }

    func value(_ root: CMPTable.Root, _ nu: Double) -> Double { y * root.tau - count * root.logTotal - nu * l }

    /// (163), added up over the rows
    func derivatives(_ m: CMPTable.Moments, _ nu: Double) -> TwoPartDerivatives {
        let a = m.mean / m.V, beta = m.C / m.V
        let r = y - count * m.mean, D = r * beta - (l - count * m.L)
        let bend = beta * m.k30 - m.k21
        let inner = beta * m.k21 - m.k12 - beta * bend
        let twice = r * inner / m.V + count * (beta * m.C - m.W)
        let d11 = -count * m.mean * a + r * a * (1 - a * m.k30 / m.V)
        return TwoPartDerivatives(d1: r * a, d2: nu * D, d11: d11, d12: -nu * r * a * bend / m.V, d22: nu * D + nu * nu * twice)
    }
}
