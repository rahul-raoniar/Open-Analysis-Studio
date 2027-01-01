import Foundation
import OASCore

/// A number with its derivatives by up to 16 parameters.
struct Dual {
    var v: Double
    var d: SIMD16<Double>
    @inline(__always) init(_ v: Double, _ d: SIMD16<Double> = .zero) { (self.v, self.d) = (v, d) }
    @inline(__always) static func + (a: Dual, b: Dual) -> Dual { Dual(a.v + b.v, a.d + b.d) }
    @inline(__always) static func - (a: Dual, b: Dual) -> Dual { Dual(a.v - b.v, a.d - b.d) }
    @inline(__always) static func * (a: Dual, b: Dual) -> Dual { Dual(a.v * b.v, a.v * b.d + b.v * a.d) }
    @inline(__always) static func / (a: Dual, b: Dual) -> Dual { let q = a.v / b.v; return Dual(q, (a.d - q * b.d) / b.v) }
    @inline(__always) static func * (a: Double, b: Dual) -> Dual { Dual(a * b.v, a * b.d) }
    @inline(__always) var squareRoot: Dual { let r = v.squareRoot(); return Dual(r, d / (2 * r)) }
    @inline(__always) var logarithm: Dual { Dual(log(v), d / v) }
}

/// The orders of a seasonal ARIMA model (p, d, q)(P, D, Q)ₘ.
public struct ARIMAOrders: Equatable, Hashable, Sendable, Codable {
    public var p: Int, d: Int, q: Int
    public var seasonalP: Int, seasonalD: Int, seasonalQ: Int
    /// The length of the season. 1 if there is none.
    public var season: Int
    public init(_ p: Int, _ d: Int, _ q: Int, seasonal: (Int, Int, Int) = (0, 0, 0), season: Int = 1) {
        (self.p, self.d, self.q, self.season) = (p, d, q, season)
        (seasonalP, seasonalD, seasonalQ) = seasonal
    }
    public var hasSeasonalPart: Bool { season > 1 && seasonalP + seasonalD + seasonalQ > 0 }
    public var parameterCount: Int { p + q + seasonalP + seasonalQ }
    public var differences: Int { d + seasonalD }
    /// As papers write it.
    public var text: String { "(\(p), \(d), \(q))" + (hasSeasonalPart ? "(\(seasonalP), \(seasonalD), \(seasonalQ))[\(season)]" : "") }

    /// Takes the differences of a series: (1 − B)ᵈ (1 − Bᵐ)ᴰ x.
    func difference(_ x: [Double]) -> [Double] {
        var x = x
        for lag in [Int](repeating: 1, count: d) + [Int](repeating: season, count: seasonalD) { x = zip(x.dropFirst(lag), x).map { $0 - $1 } }
        return x
    }
    var lost: Int { d + season * seasonalD }

    /// The weights c of (1 − B)ᵈ (1 − Bᵐ)ᴰ x = xₜ − c₁xₜ₋₁ − …
    var differenceWeights: [Double] {
        var c = [1.0]
        for lag in [Int](repeating: 1, count: d) + [Int](repeating: season, count: seasonalD) {
            var new = c + [Double](repeating: 0, count: lag)
            for (i, x) in c.enumerated() { new[i + lag] -= x }
            c = new
        }
        return c.dropFirst().map { -$0 }
    }
}

/// The exact likelihood of a stationary seasonal ARMA process, by a banded Cholesky factor of its covariances (Ansley 1979).
/// The first m = max(p, q) values are taken as they are and the later ones as φ(B)x, which depend on each other over q steps only.
struct ARMACovariance {
    let orders: ARIMAOrders
    /// The expanded polynomials: x = Σ φᵢ xₜ₋ᵢ + a + Σ θⱼ aₜ₋ⱼ.
    let phi: [Dual], theta: [Dual]
    /// Covariances of x, in units of the variance of a.
    private let gamma: [Dual]
    private let psi: [Dual]
    let first: Int

    /// Nil if the autoregressive part is not stationary. `x` holds φ, θ, Φ, Θ.
    init?(_ orders: ARIMAOrders, _ x: [Double]) {
        self.orders = orders
        let variables = x.enumerated().map { i, v in var d = SIMD16<Double>.zero; d[i] = 1; return Dual(v, d) }
        let (p, q, sp, sq, s) = (orders.p, orders.q, orders.seasonalP, orders.seasonalQ, orders.season)
        func expand(_ a: ArraySlice<Dual>, _ b: ArraySlice<Dual>, sign: Double) -> [Dual] {
            var c = [Dual](repeating: Dual(0), count: a.count + s * b.count)
            for (i, v) in a.enumerated() { c[i] = c[i] + v }
            for (j, w) in b.enumerated() {
                c[s * (j + 1) - 1] = c[s * (j + 1) - 1] + w
                for (i, v) in a.enumerated() { let k = s * (j + 1) + i; c[k] = c[k] + sign * (v * w) }
            }
            return c
        }
        phi = expand(variables[0..<p], variables[(p + q)..<(p + q + sp)], sign: -1)
        theta = expand(variables[p..<(p + q)], variables[(p + q + sp)..<(p + q + sp + sq)], sign: 1)
        guard Self.isStable(Array(x[0..<p])), Self.isStable(Array(x[(p + q)..<(p + q + sp)])) else { return nil }
        let (a, b) = (phi.count, theta.count)
        first = max(a, b)
        var psi = [Dual](repeating: Dual(0), count: b + 1)
        psi[0] = Dual(1)
        for j in 1..<max(1, b + 1) {
            var v = theta[j - 1]
            for i in 1..<max(1, min(a, j) + 1) { v = v + phi[i - 1] * psi[j - i] }
            psi[j] = v
        }
        self.psi = psi
        // γ(k) − Σ φᵢ γ(k − i) = Σ_{j ≥ k} θⱼ ψⱼ₋ₖ for k = 0…p.
        let weights = [Dual(1)] + theta
        func right(_ k: Int) -> Dual { var v = Dual(0); for j in k..<max(k, b + 1) { v = v + weights[j] * psi[j - k] }; return v }
        var gamma: [Dual]
        if a == 0 { gamma = [right(0)] } else {
            var m = [[Dual]](repeating: [Dual](repeating: Dual(0), count: a + 1), count: a + 1), y = (0...a).map(right)
            for k in 0...a {
                m[k][k] = m[k][k] + Dual(1)
                for i in 1...a { let j = abs(k - i); m[k][j] = m[k][j] - phi[i - 1] }
            }
            guard Self.solve(&m, &y) else { return nil }
            gamma = y
        }
        for k in gamma.count..<max(gamma.count, first + 1) {
            var v = right(k)
            for i in 1..<max(1, a + 1) { v = v + phi[i - 1] * gamma[abs(k - i)] }
            gamma.append(v)
        }
        guard gamma[0].v.isFinite, gamma[0].v > 0 else { return nil }
        self.gamma = gamma
    }

    /// Whether 1 − c₁z − c₂z² … has no root on or inside the unit circle: its partial autocorrelations lie between −1 and 1 (Barndorff-Nielsen & Schou 1973).
    static func isStable(_ c: [Double]) -> Bool {
        var c = c
        while let r = c.last {
            guard abs(r) < 1 else { return false }
            let k = c.count - 1
            c = (0..<k).map { (c[$0] + r * c[k - 1 - $0]) / (1 - r * r) }
        }
        return true
    }

    private static func solve(_ m: inout [[Dual]], _ y: inout [Dual]) -> Bool {
        let n = y.count
        for k in 0..<n {
            let best = (k..<n).max { abs(m[$0][k].v) < abs(m[$1][k].v) }!
            guard abs(m[best][k].v) > 1e-14 else { return false }
            m.swapAt(k, best); y.swapAt(k, best)
            for i in (k + 1)..<max(k + 1, n) where m[i][k].v != 0 || m[i][k].d != .zero {
                let f = m[i][k] / m[k][k]
                for j in k..<n { m[i][j] = m[i][j] - f * m[k][j] }
                y[i] = y[i] - f * y[k]
            }
        }
        for k in (0..<n).reversed() {
            for j in (k + 1)..<max(k + 1, n) { y[k] = y[k] - m[k][j] * y[j] }
            y[k] = y[k] / m[k][k]
        }
        return true
    }

    /// The covariance of the values s ≤ t of the transformed series, counted from 0.
    private func covariance(_ s: Int, _ t: Int) -> Dual {
        let k = t - s, b = theta.count
        if t < first { return gamma[k] }
        guard k <= b else { return Dual(0) }
        var v = Dual(0)
        if s < first {
            for j in k..<(b + 1) { v = v + (j == 0 ? Dual(1) : theta[j - 1]) * psi[j - k] }
        } else {
            for j in 0..<(b + 1 - k) { v = v + (j == 0 ? Dual(1) : theta[j - 1]) * (j + k == 0 ? Dual(1) : theta[j + k - 1]) }
        }
        return v
    }

    /// Rows of the lower triangular factor: for each time, the factors of the `width` times before it, and its own last.
    func factor(_ n: Int) -> (rows: [Dual], width: Int)? {
        let width = first, w = width + 1, b = theta.count
        // Covariances of the later values depend only on their distance.
        let later = (0...b).map { covariance(first, first + $0) }
        var l = [Dual](repeating: Dual(0), count: n * w)
        let isFine = l.withUnsafeMutableBufferPointer { l -> Bool in
            for t in 0..<n {
                // The factor is zero further back than this.
                let low = t < first ? 0 : max(0, t - b)
                for s in low...t {
                    let k = t - s
                    var v = t < first || s < first ? covariance(s, t) : later[k]
                    let from = max(low, s < first ? 0 : s - b)
                    for j in from..<max(from, s) { v = v - l[t * w + width - (t - j)] * l[s * w + width - (s - j)] }
                    if s == t {
                        guard v.v > 0, v.v.isFinite else { return false }
                        l[t * w + width] = v.squareRoot
                    } else {
                        l[t * w + width - k] = v / l[s * w + width]
                    }
                }
            }
            return true
        }
        return isFine ? (l, width) : nil
    }

    /// Values before `first` as they are and φ(B)x for the later ones.
    func transformed(_ x: [Dual]) -> [Dual] {
        x.indices.map { t in
            guard t >= first else { return x[t] }
            var v = x[t]
            for (i, f) in phi.enumerated() { v = v - f * x[t - i - 1] }
            return v
        }
    }

    /// Solves L u = w.
    static func whiten(_ w: [Dual], _ l: (rows: [Dual], width: Int)) -> [Dual] {
        var u = w
        for t in w.indices {
            let row = t * (l.width + 1)
            for k in 1..<max(1, min(t, l.width) + 1) where l.rows[row + l.width - k].v != 0 { u[t] = u[t] - l.rows[row + l.width - k] * u[t - k] }
            u[t] = u[t] / l.rows[row + l.width]
        }
        return u
    }
}

/// The log-likelihood of a regression with ARMA errors, over φ, θ, Φ, Θ and the coefficients, with the variance at its best value.
struct ARMAObjective: Objective {
    let orders: ARIMAOrders
    let y: [Double]
    let x: [[Double]]
    /// The coefficients are at their best values for each φ and θ, so that only these are free.
    var profiles = false
    var parameterCount: Int { orders.parameterCount + (profiles ? 0 : x.count) }

    struct Evaluation {
        let value: Double, gradient: [Double], coefficients: [Double], variance: Double
        /// Errors of the one-step forecasts, each divided by its standard deviation in units of that of a.
        let innovations: [Double]
        /// Those standard deviations.
        let scales: [Double]
    }

    func evaluate(_ p: [Double]) -> Evaluation? {
        let k = orders.parameterCount, n = y.count
        guard let arma = ARMACovariance(orders, Array(p[..<k])), let l = arma.factor(n) else { return nil }
        func whitened(_ v: [Double]) -> [Dual] { ARMACovariance.whiten(arma.transformed(v.map { Dual($0) }), l) }
        let wx = x.map(whitened), wy = whitened(y)
        let b: [Double]
        if profiles, !x.isEmpty {
            guard let fit = try? Tests.LeastSquares(wx.map { $0.map(\.v) }, wy.map(\.v)) else { return nil }
            b = fit.coefficients
        } else { b = Array(p[k...]) }
        var squares = Dual(0), logs = Dual(0), u = [Double](repeating: 0, count: n), scales = u
        var slopes = [Double](repeating: 0, count: b.count)
        for t in 0..<n {
            var e = wy[t]
            for (j, c) in b.enumerated() { e = e - c * wx[j][t] }
            for j in b.indices { slopes[j] += wx[j][t].v * e.v }
            squares = squares + e * e
            let scale = l.rows[t * (l.width + 1) + l.width]
            logs = logs + scale.logarithm
            (u[t], scales[t]) = (e.v, scale.v)
        }
        let m = Double(n), variance = squares.v / m
        guard variance > 0, variance.isFinite else { return nil }
        let value = -m / 2 * (log(2 * .pi * variance) + 1) - logs.v
        let d = (-0.5 / variance) * squares.d - logs.d
        return Evaluation(value: value, gradient: (0..<k).map { d[$0] } + (profiles ? [] : slopes.map { $0 / variance }), coefficients: b, variance: variance, innovations: u, scales: scales)
    }

    func value(at p: [Double]) -> Double { evaluate(p)?.value ?? -.infinity }
    func gradient(at p: [Double]) -> [Double] { evaluate(p)?.gradient ?? [Double](repeating: .nan, count: parameterCount) }
}
