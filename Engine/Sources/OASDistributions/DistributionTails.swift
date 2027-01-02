import Foundation
import OASCore

extension DistributionKind {
    /// P(X ≤ x) and P(X > x) of a distribution of measurements. Each is worked out directly where it is small, so that it keeps its digits.
    func tails(_ p: [Double]) -> (Double) -> (lower: Double, upper: Double) {
        func normal(_ z: Double) -> (Double, Double) { (Distributions.normalCDF(z), Distributions.normalCDF(-z)) }
        /// From the logarithm of the lower tail.
        func fromLower(_ l: Double) -> (Double, Double) { (exp(l), -expm1(l)) }
        func fromUpper(_ l: Double) -> (Double, Double) { (-expm1(l), exp(l)) }
        func softplus(_ x: Double) -> Double { DistributionMath.softplus(x) }
        func logistic(_ z: Double) -> (Double, Double) { (1 / (1 + exp(-z)), 1 / (1 + exp(z))) }
        /// Values from 0 upwards, where the formula below 0 would be wrong.
        func positive(_ f: @escaping (Double) -> (Double, Double)) -> (Double) -> (lower: Double, upper: Double) { { $0 > 0 ? f($0) : (0, 1) } }

        switch self {
        case .normal: return { normal(($0 - p[0]) / p[1]) }
        case .studentT:
            return { x in
                let t = (x - p[0]) / p[1], tail = Distributions.studentTwoSidedP(t, df: p[2]) / 2
                return t < 0 ? (tail, 1 - tail) : (1 - tail, tail)
            }
        case .logistic: return { logistic(($0 - p[0]) / p[1]) }
        case .laplace:
            return { x in
                let z = (x - p[0]) / p[1], tail = exp(-abs(z)) / 2
                return z < 0 ? (tail, 1 - tail) : (1 - tail, tail)
            }
        case .cauchy:
            return { x in
                let z = (x - p[0]) / p[1]
                return (atan2(1, -z) / .pi, atan2(1, z) / .pi)
            }
        case .gumbelMaximum: return { fromLower(-exp(-($0 - p[0]) / p[1])) }
        case .gumbelMinimum: return { fromUpper(-exp(($0 - p[0]) / p[1])) }
        case .generalizedExtremeValue:
            return { x in
                let z = (x - p[0]) / p[1], u = p[2] * z
                guard u > -1 else { return p[2] > 0 ? (0, 1) : (1, 0) }
                return fromLower(-exp(-z * DistributionMath.logRatio(u).value))
            }
        case .skewNormal:
            return { x in
                let z = (x - p[0]) / p[1]
                return (DistributionMath.skewNormalLower(z, p[2]), DistributionMath.skewNormalLower(-z, -p[2]))
            }
        case .uniform: return { x in (min(1, max(0, (x - p[0]) / (p[1] - p[0]))), min(1, max(0, (p[1] - x) / (p[1] - p[0])))) }
        case .johnsonSU: return { normal(p[2] + p[3] * asinh(($0 - p[0]) / p[1])) }
        case .hyperbolicSecant:
            return { x in
                let z = (x - p[0]) / p[1]
                return (2 / .pi * atan(exp(z)), 2 / .pi * atan(exp(-z)))
            }
        case .asymmetricLaplace:
            let k = p[2], whole = 1 + k * k
            return { x in
                let z = (x - p[0]) / p[1]
                if z < 0 { let lower = k * k / whole * exp(z / k); return (lower, 1 - lower) }
                let upper = exp(-k * z) / whole
                return (1 - upper, upper)
            }
        case .exponentiallyModifiedNormal:
            let r = p[1] / p[2]
            return { x in
                let z = (x - p[0]) / p[1], l = Distributions.logNormalCDF(z), second = r * r / 2 - z * r + Distributions.logNormalCDF(z - r)
                return (max(0, -exp(l) * expm1(second - l)), Distributions.normalCDF(-z) + exp(second))
            }
        case .generalizedLogistic: return { fromLower(-p[2] * softplus(-($0 - p[0]) / p[1])) }

        case .exponential: return positive { fromUpper(-$0 / p[0]) }
        case .gamma: return positive { Distributions.gammaTails(a: p[0], x: $0 / p[1]) }
        case .weibull: return positive { fromUpper(-pow($0 / p[1], p[0])) }
        case .lognormal: return positive { normal((log($0) - p[0]) / p[1]) }
        case .logLogistic: return positive { logistic(p[0] * log($0 / p[1])) }
        case .inverseGaussian:
            return positive { x in
                let r = (p[1] / x).squareRoot(), a = r * (x / p[0] - 1), b = r * (x / p[0] + 1)
                let second = 2 * p[1] / p[0] + Distributions.logNormalCDF(-b), l = Distributions.logNormalCDF(-a)
                return (Distributions.normalCDF(a) + exp(second), max(0, -exp(l) * expm1(second - l)))
            }
        case .rayleigh: return positive { let y = $0 / p[0]; return fromUpper(-y * y / 2) }
        case .pareto: return { $0 <= p[0] ? (0, 1) : fromUpper(-p[1] * log($0 / p[0])) }
        case .burr: return positive { fromUpper(-p[1] * softplus(p[0] * log($0 / p[2]))) }
        case .dagum: return positive { fromLower(-p[1] * softplus(-p[0] * log($0 / p[2]))) }
        case .halfNormal: return positive { let y = $0 / p[0] / 2.0.squareRoot(); return (erf(y), erfc(y)) }
        case .maxwell: return positive { let y = $0 / p[0]; return Distributions.gammaTails(a: 1.5, x: y * y / 2) }
        case .generalizedGamma: return positive { Distributions.gammaTails(a: p[0], x: pow($0 / p[2], p[1])) }
        case .inverseGamma: return positive { let t = Distributions.gammaTails(a: p[0], x: p[1] / $0); return (t.upper, t.lower) }
        case .frechet: return positive { fromLower(-pow($0 / p[1], -p[0])) }
        case .nakagami: return positive { let y = $0 / p[1]; return Distributions.gammaTails(a: p[0], x: p[0] * y * y) }
        case .birnbaumSaunders: return positive { let y = ($0 / p[1]).squareRoot(); return normal((y - 1 / y) / p[0]) }
        case .gompertz: return positive { fromUpper(-p[0] * expm1($0 / p[1])) }
        case .exponentiatedWeibull: return positive { fromLower(p[0] * DistributionMath.lnOneMinusExp(pow($0 / p[2], p[1]))) }
        case .levy: return positive { let y = (p[0] / (2 * $0)).squareRoot(); return (erfc(y), erf(y)) }
        case .chiSquared: return positive { Distributions.gammaTails(a: p[0] / 2, x: $0 / 2) }
        case .generalizedPareto:
            return positive { x in
                let z = x / p[1], u = p[0] * z
                return u > -1 ? fromUpper(-z * DistributionMath.logRatio(u).value) : (1, 0)
            }
        case .foldedNormal:
            return positive { x in
                let a = normal((x - p[0]) / p[1]), b = normal((x + p[0]) / p[1])
                return (max(0, a.0 - b.1), a.1 + b.1)
            }
        case .halfCauchy: return positive { (2 / .pi * atan($0 / p[0]), 2 / .pi * atan(p[0] / $0)) }
        case .halfLogistic: return positive { (tanh($0 / p[0] / 2), 2 / (1 + exp($0 / p[0]))) }
        case .pearsonVI: return positive { let y = $0 / p[2]; return Distributions.betaTails(y / (1 + y), complement: 1 / (1 + y), a: p[0], b: p[1]) }

        case .beta: return positive { $0 < 1 ? Distributions.betaTails($0, complement: 1 - $0, a: p[0], b: p[1]) : (1, 0) }
        case .kumaraswamy: return positive { $0 < 1 ? fromUpper(p[1] * DistributionMath.lnOneMinusExp(-p[0] * log($0))) : (1, 0) }
        case .logitNormal: return positive { $0 < 1 ? normal((log($0) - log1p(-$0) - p[0]) / p[1]) : (1, 0) }

        default:
            // Counts: the sum of the probabilities.
            let density = logDensity(p)
            return { x in
                guard x >= self.firstCount(p) else { return (0, 1) }
                var sum = 0.0
                for k in stride(from: self.firstCount(p), through: x.rounded(.down), by: 1) { sum += exp(density(k)) }
                return (min(1, sum), max(0, 1 - sum))
            }
        }
    }

    /// The smallest count with a probability above 0.
    func firstCount(_ p: [Double]) -> Double {
        switch self {
        case .logarithmic, .zeta, .yuleSimon, .zeroTruncatedPoisson: 1
        case .discreteUniform: p[0]
        default: 0
        }
    }

    /// The value with P(X ≤ x) = q of a distribution of measurements, by halving.
    func quantile(_ p: [Double]) -> (Double) -> Double {
        let tails = tails(p)
        let center = support == .real && self != .uniform ? p[0] : 0, scale = support == .real && self != .uniform ? p[1] : 1
        func place(_ t: Double) -> Double {
            switch support {
            case .real: self == .uniform ? p[0] + (p[1] - p[0]) / (1 + exp(-t)) : center + scale * sinh(t)
            case .unit: 1 / (1 + exp(-t))
            default: exp(t)
            }
        }
        return { q in
            guard q > 0, q < 1 else { return .nan }
            // The smaller tail has more digits.
            func isBelow(_ t: Double) -> Bool { let v = tails(place(t)); return q < 0.5 ? v.lower < q : v.upper > 1 - q }
            var low = -1.0, high = 1.0
            while !isBelow(low), low > -700 { high = low; low *= 2 }
            while isBelow(high), high < 700 { low = high; high *= 2 }
            for _ in 0..<80 {
                let middle = (low + high) / 2
                guard middle > low, middle < high else { break }
                if isBelow(middle) { low = middle } else { high = middle }
            }
            return place((low + high) / 2)
        }
    }
}

/// Random numbers for simulated samples: SplitMix64 (Steele, Lea & Flood 2014), so that the same choices always give the same p-value.
struct DistributionRandom: Sendable {
    private var state: UInt64
    /// The seed is mixed, because neighbouring seeds would otherwise give nearly the same numbers, only shifted.
    init(seed: UInt64) { state = Self.mixed(seed &+ 0x632B_E59B_D9B4_E019) }

    private static func mixed(_ x: UInt64) -> UInt64 {
        var z = x
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
    private mutating func bits() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        return Self.mixed(state)
    }
    /// Between 0 and 1, never one of them.
    mutating func uniform() -> Double { (Double(bits() >> 12) + 0.5) * 0x1p-52 }
    mutating func normal() -> Double { Distributions.fastNormalQuantile(uniform()) }
    mutating func exponential() -> Double { -log(uniform()) }

    /// The logarithm of a gamma variable with scale 1 (Marsaglia & Tsang 2000), which cannot run out of digits near 0.
    mutating func logGamma(_ shape: Double) -> Double {
        if shape < 1 { return logGamma(shape + 1) + log(uniform()) / shape }
        let d = shape - 1.0 / 3, c = 1 / (9 * d).squareRoot()
        while true {
            let z = normal(), v = 1 + c * z
            guard v > 0 else { continue }
            let l = 3 * log(v)
            if log(uniform()) < z * z / 2 + d - d * exp(l) + d * l { return log(d) + l }
        }
    }
}

extension DistributionKind {
    /// Draws one value of a distribution of measurements.
    func draw(_ p: [Double], _ r: inout DistributionRandom) -> Double {
        /// log(u/(1 − u))
        func logit() -> Double { let u = r.uniform(); return log(u) - log1p(-u) }
        switch self {
        case .normal: return p[0] + p[1] * r.normal()
        case .studentT:
            let z = r.normal()
            return p[0] + p[1] * z * exp(0.5 * (log(p[2] / 2) - r.logGamma(p[2] / 2)))
        case .logistic: return p[0] + p[1] * logit()
        case .laplace: let e = r.exponential(); return p[0] + (r.uniform() < 0.5 ? -e : e) * p[1]
        case .cauchy: return p[0] + p[1] * tan(.pi * (r.uniform() - 0.5))
        case .gumbelMaximum: return p[0] - p[1] * log(r.exponential())
        case .gumbelMinimum: return p[0] + p[1] * log(r.exponential())
        case .generalizedExtremeValue:
            let y = -log(r.exponential())
            return p[0] + p[1] * (p[2] == 0 ? y : expm1(p[2] * y) / p[2])
        case .skewNormal:
            let d = p[2] / (1 + p[2] * p[2]).squareRoot(), a = abs(r.normal()), b = r.normal()
            return p[0] + p[1] * (d * a + (1 - d * d).squareRoot() * b)
        case .uniform: return p[0] + (p[1] - p[0]) * r.uniform()
        case .johnsonSU: return p[0] + p[1] * sinh((r.normal() - p[2]) / p[3])
        case .hyperbolicSecant: return p[0] + p[1] * log(tan(.pi / 2 * r.uniform()))
        case .asymmetricLaplace:
            let e = r.exponential(), isBelow = r.uniform() < p[2] * p[2] / (1 + p[2] * p[2])
            return p[0] + p[1] * (isBelow ? -e * p[2] : e / p[2])
        case .exponentiallyModifiedNormal: let z = r.normal(); return p[0] + p[1] * z + p[2] * r.exponential()
        case .generalizedLogistic: return p[0] - p[1] * log(expm1(r.exponential() / p[2]))

        case .exponential: return p[0] * r.exponential()
        case .gamma: return p[1] * exp(r.logGamma(p[0]))
        case .weibull: return p[1] * pow(r.exponential(), 1 / p[0])
        case .lognormal: return exp(p[0] + p[1] * r.normal())
        case .logLogistic: return p[1] * exp(logit() / p[0])
        case .inverseGaussian:
            // Michael, Schucany & Haas (1976)
            let z = r.normal(), y = p[0] * z * z / (2 * p[1]), x = p[0] / (1 + y + (y * (y + 2)).squareRoot())
            return r.uniform() <= p[0] / (p[0] + x) ? x : p[0] * p[0] / x
        case .rayleigh: return p[0] * (2 * r.exponential()).squareRoot()
        case .pareto: return p[0] * exp(r.exponential() / p[1])
        case .burr: return p[2] * pow(expm1(r.exponential() / p[1]), 1 / p[0])
        case .dagum: return p[2] * pow(expm1(r.exponential() / p[1]), -1 / p[0])
        case .halfNormal: return p[0] * abs(r.normal())
        case .maxwell: return p[0] * (2 * exp(r.logGamma(1.5))).squareRoot()
        case .generalizedGamma: return p[2] * exp(r.logGamma(p[0]) / p[1])
        case .inverseGamma: return p[1] * exp(-r.logGamma(p[0]))
        case .frechet: return p[1] * pow(r.exponential(), -1 / p[0])
        case .nakagami: return p[1] * exp(0.5 * (r.logGamma(p[0]) - log(p[0])))
        case .birnbaumSaunders: let w = p[0] * r.normal() / 2; return p[1] * exp(2 * asinh(w))
        case .gompertz: return p[1] * log1p(r.exponential() / p[0])
        case .exponentiatedWeibull: return p[2] * pow(-DistributionMath.lnOneMinusExp(r.exponential() / p[0]), 1 / p[1])
        case .levy: let z = r.normal(); return p[0] / (z * z)
        case .chiSquared: return 2 * exp(r.logGamma(p[0] / 2))
        case .generalizedPareto: let y = r.exponential(); return p[1] * (p[0] == 0 ? y : expm1(p[0] * y) / p[0])
        case .foldedNormal: return abs(p[0] + p[1] * r.normal())
        case .halfCauchy: return p[0] * tan(.pi / 2 * r.uniform())
        case .halfLogistic: return p[0] * abs(logit())
        case .pearsonVI: let a = r.logGamma(p[0]); return p[2] * exp(a - r.logGamma(p[1]))

        case .beta: let a = r.logGamma(p[0]), b = r.logGamma(p[1]); return 1 / (1 + exp(b - a))
        case .kumaraswamy: return pow(-expm1(-r.exponential() / p[1]), 1 / p[0])
        case .logitNormal: return 1 / (1 + exp(-p[0] - p[1] * r.normal()))
        default: return .nan
        }
    }
}
