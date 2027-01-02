import Foundation
import OASCore

private let halfLog2Pi = 0.5 * log(2 * Double.pi)
private func logGamma(_ x: Double) -> Double { lgamma(x) }

extension DistributionKind {
    /// The logarithm of the density, or of the probability of a count, as a function of the value. What does not depend on the value
    /// is worked out once. −∞ outside the support. Docs/Maths.md, (257) to (311).
    func logDensity<N: Smooth>(_ p: [N]) -> (Double) -> N {
        let none = N.constant(-.infinity)
        /// (x − location)/scale
        func standard(_ location: N, _ scale: N) -> (Double) -> N {
            let r = 1 / scale
            return { ($0 - location) * r }
        }
        /// k (log x − log s)
        func power(_ k: N, _ s: N) -> (Double) -> N {
            let ls = s.ln
            return { k * (log($0) - ls) }
        }

        switch self {
        // MARK: Any value
        case .normal:
            let z = standard(p[0], p[1]), c = -p[1].ln - halfLog2Pi
            return { c - 0.5 * z($0).squared }
        case .studentT:
            let z = standard(p[0], p[1]), v = p[2], half = 0.5 * (v + 1.0), r = 1 / v
            let c = half.lnGamma - (0.5 * v).lnGamma - 0.5 * (v * Double.pi).ln - p[1].ln
            return { c - half * (z($0).squared * r).lnOnePlus }
        case .logistic:
            let z = standard(p[0], p[1]), c = -p[1].ln
            return { let z = z($0); return c - z - 2.0 * (-z).softplus }
        case .laplace:
            let m = p[0], r = 1 / p[1], c = -(2.0 * p[1]).ln
            return { $0 < m.value ? c - (m - $0) * r : c - ($0 - m) * r }
        case .cauchy:
            let z = standard(p[0], p[1]), c = -(p[1] * Double.pi).ln
            return { c - z($0).squared.lnOnePlus }
        case .gumbelMaximum:
            let z = standard(p[0], p[1]), c = -p[1].ln
            return { let z = z($0); return c - z - (-z).exponential }
        case .gumbelMinimum:
            let z = standard(p[0], p[1]), c = -p[1].ln
            return { let z = z($0); return c + z - z.exponential }
        case .generalizedExtremeValue:
            let z = standard(p[0], p[1]), c = -p[1].ln, shape = p[2], above = 1 + p[2]
            return { x in
                let z = z(x), u = shape * z
                guard u.value > -1 else { return none }
                let y = z * u.lnOnePlusRatio
                return c - above * y - (-y).exponential
            }
        case .skewNormal:
            let z = standard(p[0], p[1]), c = log(2) - halfLog2Pi - p[1].ln, a = p[2]
            return { let z = z($0); return c - 0.5 * z.squared + (a * z).lnNormalCDF }
        case .uniform:
            let c = -(p[1] - p[0]).ln, low = p[0].value, high = p[1].value
            return { $0 < low || $0 > high ? none : c }
        case .johnsonSU:
            let y = standard(p[0], p[1]), a = p[2], b = p[3], c = b.ln - p[1].ln - halfLog2Pi
            return { x in
                let y = y(x), w = a + b * y.areaSinh
                return c - 0.5 * y.squared.lnOnePlus - 0.5 * w.squared
            }
        case .hyperbolicSecant:
            let z = standard(p[0], p[1]), c = log(2 / Double.pi) - p[1].ln
            return { let z = z($0); return c - z - (-2.0 * z).softplus }
        case .asymmetricLaplace:
            let m = p[0], k = p[2], up = k / p[1], down = 1 / (k * p[1]), c = -(p[1] * (k + 1 / k)).ln
            return { $0 < m.value ? c - (m - $0) * down : c - ($0 - m) * up }
        case .exponentiallyModifiedNormal:
            let z = standard(p[0], p[1]), r = p[1] / p[2], c = 0.5 * r.squared - p[2].ln
            return { let z = z($0); return c - z * r + (z - r).lnNormalCDF }
        case .generalizedLogistic:
            let z = standard(p[0], p[1]), c = p[2].ln - p[1].ln, above = p[2] + 1.0
            return { let z = z($0); return c - z - above * (-z).softplus }

        // MARK: Positive values
        case .exponential:
            let c = -p[0].ln, r = 1 / p[0]
            return { c - $0 * r }
        case .gamma:
            let c = -p[0].lnGamma - p[0] * p[1].ln, below = p[0] - 1.0, r = 1 / p[1]
            return { c + below * log($0) - $0 * r }
        case .weibull:
            let z = power(p[0], p[1]), c = p[0].ln
            return { let z = z($0); return c - log($0) + z - z.exponential }
        case .lognormal:
            let z = standard(p[0], p[1]), c = -p[1].ln - halfLog2Pi
            return { let l = log($0); return c - l - 0.5 * z(l).squared }
        case .logLogistic:
            let z = power(p[0], p[1]), c = p[0].ln
            return { let z = z($0); return c - log($0) - z - 2.0 * (-z).softplus }
        case .inverseGaussian:
            let m = p[0], c = 0.5 * p[1].ln - halfLog2Pi, half = 0.5 * p[1] / m.squared
            return { c - 1.5 * log($0) - half * ($0 - m).squared / $0 }
        case .rayleigh:
            let c = -2.0 * p[0].ln, r = 0.5 / p[0].squared
            return { c + log($0) - $0 * $0 * r }
        case .pareto:
            let low = p[0].value, a = p[1], c = a.ln + a * p[0].ln, above = a + 1.0
            return { $0 < low ? none : c - above * log($0) }
        case .burr:
            let z = power(p[0], p[2]), c = p[0].ln + p[1].ln, above = p[1] + 1.0
            return { let z = z($0); return c - log($0) + z - above * z.softplus }
        case .dagum:
            let z = power(p[0], p[2]), c = p[0].ln + p[1].ln, above = p[1] + 1.0
            return { let z = z($0); return c - log($0) - z - above * (-z).softplus }
        case .halfNormal:
            let c = 0.5 * log(2 / Double.pi) - p[0].ln, r = 0.5 / p[0].squared
            return { c - $0 * $0 * r }
        case .maxwell:
            let c = 0.5 * log(2 / Double.pi) - 3.0 * p[0].ln, r = 0.5 / p[0].squared
            return { c + 2 * log($0) - $0 * $0 * r }
        case .generalizedGamma:
            let z = power(p[1], p[2]), a = p[0], c = p[1].ln - a.lnGamma
            return { let z = z($0); return c - log($0) + a * z - z.exponential }
        case .inverseGamma:
            let c = p[0] * p[1].ln - p[0].lnGamma, above = p[0] + 1.0, s = p[1]
            return { c - above * log($0) - s / $0 }
        case .frechet:
            let z = power(p[0], p[1]), c = p[0].ln
            return { let z = z($0); return c - log($0) - z - (-z).exponential }
        case .nakagami:
            let m = p[0], c = log(2) + m * m.ln - m.lnGamma - 2.0 * m * p[1].ln, twice = 2.0 * m - 1.0, r = m / p[1].squared
            return { c + twice * log($0) - $0 * $0 * r }
        case .birnbaumSaunders:
            let r = 1 / p[1], ls = p[1].ln, c = -log(2) - halfLog2Pi - p[0].ln - ls, k = 0.5 / p[0].squared
            return { x in
                let y = x * r, l = log(x) - ls
                return c + y.lnOnePlus - 1.5 * l - k * (y - 1.0).squared / y
            }
        case .gompertz:
            let r = 1 / p[1], c = p[0].ln - p[1].ln, a = p[0]
            return { let y = $0 * r; return c + y - a * y.expMinusOne }
        case .exponentiatedWeibull:
            let z = power(p[1], p[2]), c = p[0].ln + p[1].ln, below = p[0] - 1.0
            return { x in
                let z = z(x), t = z.exponential
                return c - log(x) + z - t + below * t.lnOneMinusExp
            }
        case .levy:
            let c = 0.5 * p[0].ln - halfLog2Pi, half = 0.5 * p[0]
            return { c - 1.5 * log($0) - half / $0 }
        case .chiSquared:
            let half = 0.5 * p[0], c = -half * log(2) - half.lnGamma, below = half - 1.0
            return { c + below * log($0) - $0 / 2 }
        case .generalizedPareto:
            let r = 1 / p[1], c = -p[1].ln, shape = p[0], above = 1 + p[0]
            return { x in
                let z = x * r, u = shape * z
                guard u.value > -1 else { return none }
                return c - above * (z * u.lnOnePlusRatio)
            }
        case .foldedNormal:
            let z = standard(p[0], p[1]), c = -p[1].ln - halfLog2Pi, twice = -2.0 * p[0] / p[1].squared
            return { c - 0.5 * z($0).squared + ($0 * twice).softplus }
        case .halfCauchy:
            let r = 1 / p[0], c = log(2 / Double.pi) - p[0].ln
            return { c - ($0 * r).squared.lnOnePlus }
        case .halfLogistic:
            let r = 1 / p[0], c = log(2) - p[0].ln
            return { let y = $0 * r; return c - y - 2.0 * (-y).softplus }
        case .pearsonVI:
            let a = p[0], b = p[1], r = 1 / p[2], ls = p[2].ln, sum = a + b
            let c = sum.lnGamma - a.lnGamma - b.lnGamma - ls, below = a - 1.0
            return { c + below * (log($0) - ls) - sum * ($0 * r).lnOnePlus }

        // MARK: Between 0 and 1
        case .beta:
            let a = p[0] - 1.0, b = p[1] - 1.0, c = (p[0] + p[1]).lnGamma - p[0].lnGamma - p[1].lnGamma
            return { c + a * log($0) + b * log1p(-$0) }
        case .kumaraswamy:
            let a = p[0], c = a.ln + p[1].ln, above = a - 1.0, b = p[1] - 1.0
            return { let l = log($0); return c + above * l + b * (-l * a).lnOneMinusExp }
        case .logitNormal:
            let z = standard(p[0], p[1]), c = -p[1].ln - halfLog2Pi
            return { let l = log($0), k = log1p(-$0); return c - (l + k) - 0.5 * z(l - k).squared }

        // MARK: Counts
        case .poisson:
            let l = p[0].ln, m = p[0]
            return { $0 * l - m - logGamma($0 + 1) }
        case .negativeBinomial: return Self.logNegativeBinomial(p[0], p[1])
        case .geometric:
            let c = p[0].ln, l = (1 - p[0]).ln
            return { c + $0 * l }
        case .binomial:
            let n = p[0].value, l = p[1].ln, k = (1 - p[1]).ln, c = logGamma(n + 1)
            return { $0 > n ? none : (c - logGamma($0 + 1) - logGamma(n - $0 + 1)) + $0 * l + (n - $0) * k }
        case .zeroInflatedPoisson:
            let l = p[0].ln, m = p[0], rest = (1 - p[1]).ln, zero = (p[1] + (1 - p[1]) * (-m).exponential).ln
            return { $0 == 0 ? zero : rest + $0 * l - m - logGamma($0 + 1) }
        case .zeroInflatedNegativeBinomial:
            let count = Self.logNegativeBinomial(p[0], p[1]), rest = (1 - p[2]).ln, zero = (p[2] + (1 - p[2]) * count(0).exponential).ln
            return { $0 == 0 ? zero : rest + count($0) }
        case .logarithmic:
            let l = p[0].ln, c = -(-(1 - p[0]).ln).ln
            return { c + $0 * l - log($0) }
        case .zeta:
            let s = p[0], c = -Self.zetaFunction(s).ln
            return { c - s * log($0) }
        case .yuleSimon:
            let above = p[0] + 1.0, c = p[0].ln + above.lnGamma
            return { c + logGamma($0) - (above + $0).lnGamma }
        case .zeroTruncatedPoisson:
            let l = p[0].ln, c = -p[0] - p[0].lnOneMinusExp
            return { c + $0 * l - logGamma($0 + 1) }
        case .discreteUniform:
            let c = -(p[1] - p[0] + 1.0).ln, low = p[0].value, high = p[1].value
            return { $0 < low || $0 > high ? none : c }
        }
    }

    private static func logNegativeBinomial<N: Smooth>(_ r: N, _ m: N) -> (Double) -> N {
        let c = -r.lnGamma - r * (m / r).lnOnePlus, l = m.ln - (r + m).ln
        return { c + (r + $0).lnGamma - logGamma($0 + 1) + $0 * l }
    }

    /// Riemann's zeta function for s above 1, by the Euler–Maclaurin formula (DLMF 25.2.9).
    static func zetaFunction<N: Smooth>(_ s: N) -> N {
        let n = 12.0, ln = log(n), last = (-s * ln).exponential
        var sum = N.constant(1)
        for k in 2..<12 { sum = sum + (-s * log(Double(k))).exponential }
        sum = sum + last * n / (s - 1.0) + 0.5 * last
        // B₂ₖ/(2k)! · s(s + 1)…(s + 2k − 2) n^(−s − 2k + 1)
        var term = s * last / n
        for (k, b) in [1.0 / 12, -1.0 / 720, 1.0 / 30240, -1.0 / 1_209_600, 1.0 / 47_900_160, -691.0 / 1_307_674_368_000].enumerated() {
            sum = sum + b * term
            let j = Double(2 * k + 1)
            term = term * (s + j) * (s + (j + 1)) / (n * n)
        }
        return sum
    }
}
