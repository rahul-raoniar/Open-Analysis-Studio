import Foundation
import OASCore

/// The Conway–Maxwell–Poisson distribution, P(y) ∝ λ^y / (y!)^ν, given its mean μ instead
/// of λ (Shmueli et al., 2005; Huang, 2017). ν = 1 is Poisson. Counts vary less than Poisson
/// if ν > 1 and more if ν < 1.
struct CMPDistribution {
    let mean: Double, nu: Double
    private(set) var logLambda = 0.0
    private(set) var logTotal = 0.0
    /// The mean of log y!, and central moments of y and log y!, such as `yyl` = E[(y−μ)²(l−L)].
    private(set) var logFactorialMean = 0.0
    private(set) var yy = 0.0, yl = 0.0, ll = 0.0, yyy = 0.0, yyl = 0.0, yll = 0.0

    /// Beyond this many terms the sums would take too long.
    private static let longest = 200_000

    /// Nil if the distribution is too wide to compute.
    init?(mean: Double, nu: Double) {
        guard mean > 0, mean < 1e5, nu > 1e-8, nu < 1e4 else { return nil }
        self.mean = mean
        self.nu = nu
        // Exact at ν = 0 and 1, and close for ν > 1.
        var theta = nu < 1 ? log(mean) - (1 - nu) * log1p(mean)
            : nu * log(max(mean + (nu - 1) / (2 * nu), 1e-3 * mean))
        if nu > 1, mean < 1 { theta = min(theta, log(mean) + 1) }
        var low = -Double.infinity, high = Double.infinity
        for _ in 0..<200 {
            var step: Double
            if let sums = Self.sums(theta, nu) {
                let error = log(sums.mean / mean)
                if error > 0 { high = theta } else { low = theta }
                step = -error * sums.mean / sums.variance
                if abs(error) < 1e-14 || abs(step) < 1e-15 * max(1, abs(theta)) || high - low < 1e-15 * max(1, abs(theta)) {
                    logLambda = theta
                    store(sums)
                    return
                }
            } else {
                high = theta
                step = -1
            }
            var next = theta + max(-3, min(3, step))
            if next <= low || next >= high {
                next = low.isFinite && high.isFinite ? (low + high) / 2 : low.isFinite ? theta + 0.5 : theta - 0.5
            }
            // The last digits can flicker; accept what has been reached.
            if next == theta {
                guard let sums = Self.sums(theta, nu) else { return nil }
                logLambda = theta
                store(sums)
                return
            }
            theta = next
        }
        return nil
    }

    func logProbability(_ y: Double) -> Double { y * logLambda - nu * lgamma(y + 1) - logTotal }

    private struct Sums {
        /// Weights relative to the largest, starting at count `first`.
        let weights: [Double], first: Int
        let logLargest: Double, total: Double, mean: Double, variance: Double
    }

    private static func sums(_ theta: Double, _ nu: Double) -> Sums? {
        // Weights rise until λ = y^ν.
        let peak = max(0, exp(min(theta / nu, 50)).rounded(.down))
        guard peak < 1e6 else { return nil }
        let mode = Int(peak)
        var below: [Double] = [], above: [Double] = [1]
        var w = 1.0
        for y in stride(from: mode, to: 0, by: -1) {
            w *= exp(nu * log(Double(y)) - theta)
            if w < 1e-22 { break }
            below.append(w)
        }
        w = 1
        var y = Double(mode)
        while true {
            y += 1
            let ratio = exp(theta - nu * log(y))
            w *= ratio
            above.append(w)
            if ratio < 1, w < 1e-22 * (1 - ratio) { break }
            if above.count > longest { return nil }
        }
        let weights = below.reversed() + above, first = mode - below.count
        var total = 0.0, sum = 0.0
        for (k, w) in weights.enumerated() {
            total += w
            sum += w * Double(k + first)
        }
        let mean = sum / total
        var variance = 0.0
        for (k, w) in weights.enumerated() {
            let d = Double(k + first) - mean
            variance += w * d * d
        }
        return Sums(weights: weights, first: first,
                    logLargest: Double(mode) * theta - nu * lgamma(Double(mode) + 1),
                    total: total, mean: mean, variance: variance / total)
    }

    private mutating func store(_ s: Sums) {
        logTotal = s.logLargest + log(s.total)
        let logs: [Double] = s.weights.indices.map { k in lgamma(Double(k + s.first) + 1) }
        logFactorialMean = zip(s.weights, logs).reduce(0) { $0 + $1.0 * $1.1 } / s.total
        for (k, w) in s.weights.enumerated() {
            let p = w / s.total, dy = Double(k + s.first) - s.mean, dl = logs[k] - logFactorialMean
            yy += p * dy * dy
            yl += p * dy * dl
            ll += p * dl * dl
            yyy += p * dy * dy * dy
            yyl += p * dy * dy * dl
            yll += p * dy * dl * dl
        }
    }
}

/// CMP regression: log μ is the main index and log ν the second.
struct CMPRows: TwoPartRows, TwoPartEvaluator {
    let y: [Double]
    private let logFactorials: [Double]

    init(_ y: [Double]) {
        self.y = y
        logFactorials = y.map { (v: Double) -> Double in lgamma(v + 1) }
    }

    var extraCount: Int { 0 }
    static var cost: Int { 300 }
    func evaluator(_ extra: Double?) -> CMPRows? { self }

    func value(row i: Int, _ first: Double, _ second: Double) -> Double {
        CMPDistribution(mean: exp(first), nu: exp(second))?.logProbability(y[i]) ?? -.infinity
    }

    /// With θ = log λ, holding μ fixed gives dθ/dν = Cov(y, log y!)/Var(y), and
    /// holding ν fixed gives dθ/dμ = 1/Var(y). The rest follows from the derivatives of
    /// moments in an exponential family, which are the next higher moments.
    func derivatives(row i: Int, _ first: Double, _ second: Double) -> TwoPartDerivatives {
        guard let c = CMPDistribution(mean: exp(first), nu: exp(second)) else {
            return TwoPartDerivatives(d1: .nan, d2: .nan)
        }
        let v = c.yy, scale = c.mean / v, pull = c.yl / v, residual = y[i] - c.mean
        // Changes of Var(y) and Cov(y, log y!) with log μ and with ν.
        let varianceByMean = scale * c.yyy
        let varianceByNu = pull * c.yyy - c.yyl, covarianceByNu = pull * c.yyl - c.yll
        let byNu = residual * pull - logFactorials[i] + c.logFactorialMean
        let byNuNu = residual * (covarianceByNu - pull * varianceByNu) / v + pull * c.yl - c.ll
        return TwoPartDerivatives(
            d1: residual * scale, d2: c.nu * byNu,
            d11: -c.mean * scale + residual * scale * (1 - varianceByMean / v),
            d12: -c.nu * residual * scale * varianceByNu / v,
            d22: c.nu * byNu + c.nu * c.nu * byNuNu)
    }
}
