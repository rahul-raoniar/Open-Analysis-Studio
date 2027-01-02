import Foundation
import OASCore

/// The arithmetic that densities are written in. With `Double` it gives their value, and with `Jet` also their exact derivatives.
protocol Smooth: Sendable {
    static func constant(_ value: Double) -> Self
    var value: Double { get }

    static func + (a: Self, b: Self) -> Self
    static func - (a: Self, b: Self) -> Self
    static func * (a: Self, b: Self) -> Self
    static func / (a: Self, b: Self) -> Self
    static func + (a: Self, b: Double) -> Self
    static func - (a: Self, b: Double) -> Self
    static func * (a: Self, b: Double) -> Self
    static func / (a: Self, b: Double) -> Self
    static func + (a: Double, b: Self) -> Self
    static func - (a: Double, b: Self) -> Self
    static func * (a: Double, b: Self) -> Self
    static func / (a: Double, b: Self) -> Self
    static prefix func - (a: Self) -> Self

    /// A function of this number with its first two derivatives. `Double` needs only the value.
    func apply(_ value: (Double) -> Double, _ slopes: (Double) -> (first: Double, second: Double)) -> Self
}

extension Smooth {
    var squared: Self { self * self }
    var ln: Self { apply(log) { (1 / $0, -1 / ($0 * $0)) } }
    var exponential: Self { apply(exp) { let e = exp($0); return (e, e) } }
    var lnOnePlus: Self { apply(log1p) { let d = 1 / (1 + $0); return (d, -d * d) } }
    /// eˣ − 1
    var expMinusOne: Self { apply(expm1) { let e = exp($0); return (e, e) } }
    var lnGamma: Self { apply(lgamma, Distributions.logGammaDerivatives) }
    /// log Φ(x)
    var lnNormalCDF: Self {
        apply(Distributions.logNormalCDF) { let m = Distributions.inverseMillsRatio($0); return (m, -m * ($0 + m)) }
    }
    /// log(1 + eˣ)
    var softplus: Self {
        apply(DistributionMath.softplus) { let p = $0 > 0 ? 1 / (1 + exp(-$0)) : exp($0) / (1 + exp($0)); return (p, p * (1 - p)) }
    }
    /// log(1 − e⁻ˣ) for x above 0
    var lnOneMinusExp: Self {
        apply(DistributionMath.lnOneMinusExp) { let d = 1 / expm1($0); return (d, -d * (1 + d)) }
    }
    var areaSinh: Self {
        apply(asinh) { let r = 1 / ($0 * $0 + 1).squareRoot(); return (r, -$0 * r * r * r) }
    }
    /// log(1 + x)/x, which is 1 at 0
    var lnOnePlusRatio: Self { apply({ DistributionMath.logRatio($0).value }) { let r = DistributionMath.logRatio($0); return (r.first, r.second) } }
}

extension Double: Smooth {
    static func constant(_ value: Double) -> Double { value }
    var value: Double { self }
    func apply(_ value: (Double) -> Double, _ slopes: (Double) -> (first: Double, second: Double)) -> Double { value(self) }
}

/// A number with its gradient and its Hessian in up to four parameters.
struct Jet: Smooth {
    typealias Vector = SIMD4<Double>
    var value: Double
    var gradient = Vector.zero
    var h0 = Vector.zero, h1 = Vector.zero, h2 = Vector.zero, h3 = Vector.zero

    static func constant(_ value: Double) -> Jet { Jet(value: value) }
    static func variable(_ value: Double, _ index: Int) -> Jet {
        var j = Jet(value: value)
        j.gradient[index] = 1
        return j
    }

    /// p·a + q·b
    @inline(__always) private static func combine(_ value: Double, _ p: Double, _ a: Jet, _ q: Double, _ b: Jet) -> Jet {
        Jet(value: value, gradient: p * a.gradient + q * b.gradient, h0: p * a.h0 + q * b.h0, h1: p * a.h1 + q * b.h1, h2: p * a.h2 + q * b.h2, h3: p * a.h3 + q * b.h3)
    }
    @inline(__always) private func scaled(_ value: Double, _ p: Double) -> Jet {
        Jet(value: value, gradient: p * gradient, h0: p * h0, h1: p * h1, h2: p * h2, h3: p * h3)
    }
    @inline(__always) private func chained(_ value: Double, _ first: Double, _ second: Double) -> Jet {
        var j = scaled(value, first)
        let g = second * gradient
        j.h0 += gradient.x * g
        j.h1 += gradient.y * g
        j.h2 += gradient.z * g
        j.h3 += gradient.w * g
        return j
    }

    static func + (a: Jet, b: Jet) -> Jet {
        Jet(value: a.value + b.value, gradient: a.gradient + b.gradient, h0: a.h0 + b.h0, h1: a.h1 + b.h1, h2: a.h2 + b.h2, h3: a.h3 + b.h3)
    }
    static func - (a: Jet, b: Jet) -> Jet {
        Jet(value: a.value - b.value, gradient: a.gradient - b.gradient, h0: a.h0 - b.h0, h1: a.h1 - b.h1, h2: a.h2 - b.h2, h3: a.h3 - b.h3)
    }
    static func * (a: Jet, b: Jet) -> Jet {
        var j = combine(a.value * b.value, b.value, a, a.value, b)
        let g = a.gradient, k = b.gradient
        j.h0 += g.x * k + k.x * g
        j.h1 += g.y * k + k.y * g
        j.h2 += g.z * k + k.z * g
        j.h3 += g.w * k + k.w * g
        return j
    }
    static func / (a: Jet, b: Jet) -> Jet { a * (1 / b) }
    static func + (a: Jet, b: Double) -> Jet { var j = a; j.value += b; return j }
    static func - (a: Jet, b: Double) -> Jet { var j = a; j.value -= b; return j }
    static func * (a: Jet, b: Double) -> Jet { a.scaled(a.value * b, b) }
    static func / (a: Jet, b: Double) -> Jet { a.scaled(a.value / b, 1 / b) }
    static func + (a: Double, b: Jet) -> Jet { b + a }
    static func - (a: Double, b: Jet) -> Jet { b.scaled(a - b.value, -1) }
    static func * (a: Double, b: Jet) -> Jet { b * a }
    static func / (a: Double, b: Jet) -> Jet {
        let r = 1 / b.value
        return b.chained(a * r, -a * r * r, 2 * a * r * r * r)
    }
    static prefix func - (a: Jet) -> Jet { a.scaled(-a.value, -1) }

    func apply(_ value: (Double) -> Double, _ slopes: (Double) -> (first: Double, second: Double)) -> Jet {
        let d = slopes(self.value)
        return chained(value(self.value), d.first, d.second)
    }

    /// The Hessian of the first `n` parameters.
    func hessian(_ n: Int) -> Matrix {
        let columns = [h0, h1, h2, h3]
        var m = Matrix(rows: n, columns: n)
        for i in 0..<n { for j in 0..<n { m[i, j] = columns[i][j] } }
        return m
    }
}

/// Functions of one number that keep their digits where the usual formula loses them.
enum DistributionMath {
    static func softplus(_ x: Double) -> Double { x > 0 ? x + log1p(exp(-x)) : log1p(exp(x)) }
    static func lnOneMinusExp(_ x: Double) -> Double { x < 0.693 ? log(-expm1(-x)) : log1p(-exp(-x)) }

    /// log(1 + u)/u with its first two derivatives, by the power series near 0.
    static func logRatio(_ u: Double) -> (value: Double, first: Double, second: Double) {
        guard abs(u) < 0.2 else {
            let l = log1p(u), d = 1 / (1 + u), value = l / u, first = (d - value) / u
            return (value, first, (-d * d - 2 * first) / u)
        }
        var value = 0.0, first = 0.0, second = 0.0
        for k in stride(from: 26, through: 0, by: -1) {
            let c = (k % 2 == 0 ? 1.0 : -1.0) / Double(k + 1)
            second = second * u + 2 * first
            first = first * u + value
            value = value * u + c
        }
        return (value, first, second)
    }

    /// The nodes and weights of the Gauss–Legendre rule with 64 points on −1 to 1 (DLMF 3.5.v).
    static let legendre: [(x: Double, w: Double)] = {
        let n = 64
        return (1...n).map { i in
            var x = cos(Double.pi * (Double(i) - 0.25) / (Double(n) + 0.5)), slope = 0.0
            for _ in 0..<100 {
                var p = 1.0, q = 0.0
                for k in 1...n { (p, q) = (((2 * Double(k) - 1) * x * p - Double(k - 1) * q) / Double(k), p) }
                slope = Double(n) * (x * p - q) / (x * x - 1)
                let step = p / slope
                x -= step
                if abs(step) < 1e-16 { break }
            }
            return (x, 2 / ((1 - x * x) * slope * slope))
        }
    }()

    static func integral(from a: Double, to b: Double, _ f: (Double) -> Double) -> Double {
        guard b > a else { return 0 }
        let middle = (a + b) / 2, half = (b - a) / 2
        var sum = 0.0
        for node in legendre { sum += node.w * f(middle + half * node.x) }
        return half * sum
    }

    /// P(Z ≤ z) of the skew normal distribution with shape α.
    static func skewNormalLower(_ z: Double, _ alpha: Double) -> Double {
        if z > 0 { return 1 - skewNormalLower(-z, -alpha) }
        if z <= -1 {
            // (1/π) ∫ from α to ∞ of exp(−z²(1 + t²)/2)/(1 + t²): Owen's integral with its complement, so that nothing cancels.
            func f(_ t: Double) -> Double { exp(-z * z * (1 + t * t) / 2) / (1 + t * t) }
            let start = max(alpha, 0), reach = (start * start + 80 / (z * z)).squareRoot()
            let left = alpha < 0 ? integral(from: max(alpha, -reach), to: 0, f) : 0
            return (left + integral(from: start, to: reach, f)) / .pi
        }
        return max(0, Distributions.normalCDF(z) - 2 * owenT(z, alpha))
    }

    /// Owen's T function (Owen 1956).
    static func owenT(_ h: Double, _ a: Double) -> Double {
        if a < 0 { return -owenT(h, -a) }
        let h = abs(h)
        if a > 1 {
            let p = Distributions.normalCDF(h), q = Distributions.normalCDF(a * h)
            return (p + q) / 2 - p * q - owenT(a * h, 1 / a)
        }
        return integral(from: 0, to: atan(a)) { let c = cos($0); return exp(-h * h / (2 * c * c)) } / (2 * .pi)
    }
}
