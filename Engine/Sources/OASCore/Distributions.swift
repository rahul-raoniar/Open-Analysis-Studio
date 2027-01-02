import Foundation

/// Probabilities for test statistics, computed as tails so that very small
/// p-values keep their accuracy.
///
/// Formulas are from the NIST Digital Library of Mathematical Functions (DLMF),
/// chapters 7 and 8.
public enum Distributions {
    // MARK: Normal

    public static func normalDensity(_ z: Double) -> Double {
        exp(-z * z / 2) / (2 * Double.pi).squareRoot()
    }

    public static func normalCDF(_ z: Double) -> Double { 0.5 * erfc(-z / 2.0.squareRoot()) }

    /// log Φ(z), accurate in both tails.
    public static func logNormalCDF(_ z: Double) -> Double {
        if z > 0 { return log1p(-0.5 * erfc(z / 2.0.squareRoot())) }
        if z > -30 { return log(normalCDF(z)) }
        return -z * z / 2 - log(-z) - 0.5 * log(2 * Double.pi) + log(lowerTailSeries(z))
    }

    /// φ(z)/Φ(z), accurate in both tails.
    public static func inverseMillsRatio(_ z: Double) -> Double {
        z > -30 ? normalDensity(z) / normalCDF(z) : -z / lowerTailSeries(z)
    }

    /// Φ(z)·|z|/φ(z) for very negative z (DLMF 7.12.1).
    private static func lowerTailSeries(_ z: Double) -> Double {
        let u = 1 / (z * z)
        return 1 - u * (1 - 3 * u * (1 - 5 * u * (1 - 7 * u)))
    }

    public static func normalTwoSidedP(_ z: Double) -> Double { erfc(abs(z) / 2.0.squareRoot()) }

    /// The z with Φ(z) = p.
    public static func normalQuantile(_ p: Double) -> Double {
        p < 0.5 ? -upperQuantile(p) { 0.5 * erfc($0 / 2.0.squareRoot()) }
                : upperQuantile(1 - p) { 0.5 * erfc($0 / 2.0.squareRoot()) }
    }

    /// The same for millions of values: the approximation 26.2.23 of Abramowitz & Stegun (1964), improved by
    /// two of Halley's steps. Agrees with `normalQuantile` to about 14 digits.
    public static func fastNormalQuantile(_ p: Double) -> Double {
        let tail = min(p, 1 - p)
        guard tail > 1e-300 else { return normalQuantile(p) }
        let t = (-2 * log(tail)).squareRoot()
        var z = (2.515517 + t * (0.802853 + t * 0.010328)) / (1 + t * (1.432788 + t * (0.189269 + t * 0.001308))) - t
        for _ in 0..<2 {
            let error = (normalCDF(z) - tail) / normalDensity(z)
            z -= error / (1 + z * error / 2)
        }
        return p < 0.5 ? z : -z
    }

    // MARK: Student t, F and chi-squared

    public static func studentTwoSidedP(_ t: Double, df: Double) -> Double {
        guard t.isFinite else { return t.isNaN ? .nan : 0 }
        return regularizedBeta(df / (df + t * t), complement: t * t / (df + t * t), a: df / 2, b: 0.5)
    }

    /// The t with P(|T| > t) = p.
    public static func studentTwoSidedQuantile(_ p: Double, df: Double) -> Double {
        upperQuantile(p / 2) { studentTwoSidedP($0, df: df) / 2 }
    }

    /// P(F > f)
    public static func fUpperP(_ f: Double, df1: Double, df2: Double) -> Double {
        guard f > 0 else { return 1 }
        guard f.isFinite else { return 0 }
        let total = df2 + df1 * f
        return regularizedBeta(df2 / total, complement: df1 * f / total, a: df2 / 2, b: df1 / 2)
    }

    /// P(χ² > x)
    public static func chiSquaredUpperP(_ x: Double, df: Double) -> Double {
        guard x > 0 else { return 1 }
        return x.isFinite ? upperGamma(a: df / 2, x: x / 2) : 0
    }

    /// The x with P(χ² > x) = p.
    public static func chiSquaredUpperQuantile(_ p: Double, df: Double) -> Double { upperQuantile(p) { chiSquaredUpperP($0, df: df) } }

    /// The f with P(F > f) = p.
    public static func fUpperQuantile(_ p: Double, df1: Double, df2: Double) -> Double { upperQuantile(p) { fUpperP($0, df1: df1, df2: df2) } }

    /// P(X ≤ x) of a beta variable, for x from 0 to 1.
    public static func betaLowerP(_ x: Double, a: Double, b: Double) -> Double { regularizedBeta(x, complement: 1 - x, a: a, b: b) }

    /// P(Q > q) of the studentised range of `groups` means. Both integrals of its definition are smooth and vanish at the ends,
    /// where the trapezoidal rule converges very fast.
    public static func studentizedRangeUpperP(_ q: Double, groups: Int, df: Double) -> Double {
        guard q > 0 else { return 1 }
        let k = groups
        // The same range of normal variables whose standard deviation is known: k ∫ φ(z) [Φ(z)ᵏ⁻¹ − (Φ(z) − Φ(z − w))ᵏ⁻¹] dz.
        func tail(_ w: Double) -> Double {
            let step = 0.125
            var sum = 0.0
            for i in -80...104 {
                let z = Double(i) * step, a = normalCDF(z), c = normalCDF(z - w), b = a - c
                var powers = 0.0
                for j in 0..<(k - 1) { powers += pow(a, Double(j)) * pow(b, Double(k - 2 - j)) }
                sum += normalDensity(z) * c * powers
            }
            return Double(k) * step * sum
        }
        guard df.isFinite, df < 1e7 else { return min(1, tail(q)) }
        // Over the logarithm u of the estimated standard deviation, whose density is largest at 0.
        let step = 0.2 / (2 * df).squareRoot(), top = log(2) + df / 2 * log(df / 2) - lgamma(df / 2) - df / 2
        var sum = 0.0
        for side in [1.0, -1.0] {
            var i = side > 0 ? 0.0 : 1.0
            while true {
                let u = side * i * step, exponent = df * (u - expm1(2 * u) / 2)
                if exponent < -45 { break }
                sum += exp(top + exponent) * tail(q * exp(u))
                i += 1
            }
        }
        return min(1, step * sum)
    }

    public static func studentizedRangeQuantile(_ p: Double, groups: Int, df: Double) -> Double {
        var low = 0.0, high = 4.0
        while studentizedRangeUpperP(high, groups: groups, df: df) > p, high < 1e6 { low = high; high *= 2 }
        while high - low > 1e-10 * high {
            let middle = (low + high) / 2
            if studentizedRangeUpperP(middle, groups: groups, df: df) > p { low = middle } else { high = middle }
        }
        return (low + high) / 2
    }

    /// Finds x ≥ 0 where a decreasing upper tail equals p (0 < p < 1), by bisection.
    private static func upperQuantile(_ p: Double, tail: (Double) -> Double) -> Double {
        guard p > 0 else { return .infinity }
        var low = 0.0, high = 1.0
        while tail(high) > p, high < 1e300 { low = high; high *= 2 }
        while true {
            let middle = (low + high) / 2
            guard middle > low, middle < high else { return middle }
            if tail(middle) > p { low = middle } else { high = middle }
        }
    }

    // MARK: Special functions

    /// P(a, x) and Q(a, x), the regularised incomplete gamma functions, each accurate when it is small.
    package static func gammaTails(a: Double, x: Double) -> (lower: Double, upper: Double) {
        guard x > 0 else { return (0, 1) }
        guard x.isFinite else { return (1, 0) }
        if x >= a + 1 {
            let upper = upperGamma(a: a, x: x)
            return (1 - upper, upper)
        }
        var term = 1 / a, sum = term, n = a
        while term > sum * 1e-17 { n += 1; term *= x / n; sum += term }
        let lower = min(1, exp(a * log(x) - x - lgamma(a)) * sum)
        return (lower, 1 - lower)
    }

    /// Iₓ(a, b) and 1 − Iₓ(a, b), each accurate when it is small.
    package static func betaTails(_ x: Double, complement: Double, a: Double, b: Double) -> (lower: Double, upper: Double) {
        (regularizedBeta(x, complement: complement, a: a, b: b), regularizedBeta(complement, complement: x, a: b, b: a))
    }

    /// The first two derivatives of log Γ, by recurrence and the asymptotic series (DLMF 5.5.2, 5.11.2 and 5.15.8).
    package static func logGammaDerivatives(_ x: Double) -> (first: Double, second: Double) {
        var x = x, first = 0.0, second = 0.0
        while x < 12 { first -= 1 / x; second += 1 / (x * x); x += 1 }
        let u = 1 / (x * x)
        let a = u * (1.0 / 12 - u * (1.0 / 120 - u * (1.0 / 252 - u * (1.0 / 240 - u * (1.0 / 132 - u * 691.0 / 32760)))))
        let b = u * (1.0 / 6 - u * (1.0 / 30 - u * (1.0 / 42 - u * (1.0 / 30 - u * (5.0 / 66 - u * 691.0 / 2730)))))
        first += log(x) - 0.5 / x - a
        second += 1 / x + u / 2 + b / x
        return (first, second)
    }

    /// Regularised incomplete beta Iₓ(a, b), by continued fraction (DLMF 8.17.22).
    /// `complement` is 1 − x, passed separately because it is often tiny.
    static func regularizedBeta(_ x: Double, complement: Double, a: Double, b: Double) -> Double {
        guard x > 0 else { return 0 }
        guard complement > 0 else { return 1 }
        // The fraction converges fast for x ≤ (a + 1)/(a + b + 2); use symmetry on the other side. Written so that rounding
        // can never make it true for both sides, which would go back and forth without end.
        if x * (b + 1) > complement * (a + 1) { return 1 - regularizedBeta(complement, complement: x, a: b, b: a) }
        func logOf(_ v: Double, _ rest: Double) -> Double { rest < 0.5 ? log1p(-rest) : log(v) }
        let front = exp(a * logOf(x, complement) + b * logOf(complement, x) - logBeta(a, b)) / a
        let fraction = continuedFraction { n in
            if n == 0 { return (1, 1) }
            let m = Double(n / 2)
            let d = n % 2 == 0
                ? m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m))
                : -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))
            return (d, 1)
        }
        return front * fraction
    }

    /// log B(a, b). For a large argument, log Γ(large) − log Γ(large + small) is taken
    /// from Stirling's series (DLMF 5.11.1) so that the huge leading terms cancel exactly.
    static func logBeta(_ a: Double, _ b: Double) -> Double {
        let large = max(a, b), small = min(a, b), sum = large + small
        guard large > 100 else { return lgamma(a) + lgamma(b) - lgamma(a + b) }
        func correction(_ v: Double) -> Double {
            let u = 1 / (v * v)
            return (1.0 / 12 - u * (1.0 / 360 - u * (1.0 / 1260 - u / 1680))) / v
        }
        return lgamma(small) - (large - 0.5) * log1p(small / large) - small * log(sum) + small
            + correction(large) - correction(sum)
    }

    /// Regularised upper incomplete gamma Q(a, x) (DLMF 8.7.1 and 8.9.2).
    static func upperGamma(a: Double, x: Double) -> Double {
        let front = exp(a * log(x) - x - lgamma(a))
        if x < a + 1 {
            var term = 1 / a, sum = term, n = a
            while term > sum * 1e-17 { n += 1; term *= x / n; sum += term }
            return 1 - front * sum
        }
        return front * continuedFraction { n in
            n == 0 ? (1, x + 1 - a) : (-Double(n) * (Double(n) - a), x + 1 - a + 2 * Double(n))
        }
    }

    /// a₀/(b₀ + a₁/(b₁ + a₂/(b₂ + …))), by the Lentz–Thompson–Barnett recurrence.
    private static func continuedFraction(_ term: (Int) -> (a: Double, b: Double)) -> Double {
        let tiny = 1e-300
        var value = tiny, c = tiny, d = 0.0
        for n in 0..<100_000 {
            let (a, b) = term(n)
            d = b + a * d
            if d == 0 { d = tiny }
            d = 1 / d
            c = b + a / c
            if c == 0 { c = tiny }
            value *= c * d
            if abs(c * d - 1) < 1e-16 { break }
        }
        return value
    }
}
