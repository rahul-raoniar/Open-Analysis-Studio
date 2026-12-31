import Foundation

/// Elementary functions at eight places at once, right to about the last digit.
enum Lanes {
    typealias Eight = SIMD8<Double>

    /// For |y| up to 700.
    @inline(__always)
    static func exp(_ y: Eight) -> Eight {
        let isPositive = y .> 0, small = NormalLanes.exponential(y.replacing(with: -y, where: isPositive))
        return small.replacing(with: 1 / small, where: isPositive)
    }

    /// For positive numbers that are not denormal.
    @inline(__always)
    static func log(_ x: Eight) -> Eight {
        let bits = unsafeBitCast(x, to: SIMD8<Int64>.self)
        // x = 2^k·m with m between √½ and √2.
        let shift = bits &- 0x3FE6A09E667F3BCD, k = shift &>> 52
        let m = unsafeBitCast(bits &- (k &<< 52), to: Eight.self), power = Eight(k)
        // log m = 2·artanh(s)
        let s = (m - 1) / (m + 1), t = s * s
        @inline(__always) func pair(_ low: Double, _ high: Double) -> Eight { Eight(repeating: low).addingProduct(Eight(repeating: high), t) }
        let t2: Eight = t * t, t4: Eight = t2 * t2, t8: Eight = t4 * t4
        let first: Eight = pair(1.0 / 3, 1.0 / 5).addingProduct(pair(1.0 / 7, 1.0 / 9), t2)
        let second: Eight = pair(1.0 / 11, 1.0 / 13).addingProduct(pair(1.0 / 15, 1.0 / 17), t2)
        let third: Eight = pair(1.0 / 19, 1.0 / 21).addingProduct(Eight(repeating: 1.0 / 23), t2)
        let sum: Eight = first.addingProduct(second, t4).addingProduct(third, t8)
        let twice: Eight = s + s, small: Eight = twice.addingProduct(twice * t, sum)
        let low: Eight = small.addingProduct(power, Eight(repeating: 1.90821492927058770002e-10))
        return low.addingProduct(power, Eight(repeating: 0.693147180369123816490))
    }

    /// log(1 + x) for x ≥ 0.
    @inline(__always)
    static func log1p(_ x: Eight) -> Eight {
        let sum = 1 + x
        // What rounding 1 + x loses matters when x is small.
        let lost = (x - (sum - 1)).replacing(with: 0, where: x .> 1)
        return log(sum) + lost / sum
    }
}

/// A row's log-likelihood at eight indices, with its derivatives as in `RowDerivatives`; the extra parameter is a.
struct RowLanes {
    var value = SIMD8<Double>(), index = SIMD8<Double>(), indexIndex = SIMD8<Double>()
    var dA = SIMD8<Double>(), indexA = SIMD8<Double>(), dAA = SIMD8<Double>()
}

/// Count models that can be computed at eight indices at once. The indices are at most 300.
protocol LaneRowEvaluator: RowEvaluator {
    func values(row: Int, _ index: SIMD8<Double>) -> SIMD8<Double>
    func lanes(row: Int, _ index: SIMD8<Double>) -> RowLanes
}

extension PoissonRows: LaneRowEvaluator {
    @inline(__always)
    func values(row i: Int, _ index: SIMD8<Double>) -> SIMD8<Double> { y[i] * index - Lanes.exp(index) - constant[i] }
    @inline(__always)
    func lanes(row i: Int, _ index: SIMD8<Double>) -> RowLanes {
        let mean = Lanes.exp(index)
        return RowLanes(value: y[i] * index - mean - constant[i], index: y[i] - mean, indexIndex: -mean)
    }
}

extension NegativeBinomialRows.Evaluator: LaneRowEvaluator {
    @inline(__always)
    func values(row i: Int, _ index: SIMD8<Double>) -> SIMD8<Double> {
        let all: SIMD8<Double> = Lanes.log1p(alpha * Lanes.exp(index)), own: SIMD8<Double> = y[i] * index
        let known: Double = logs[Int(y[i])] - constant[i], power: Double = y[i] + 1 / alpha
        return own + known - power * all
    }
    @inline(__always)
    func lanes(row i: Int, _ index: SIMD8<Double>) -> RowLanes {
        typealias Eight = SIMD8<Double>
        let y = y[i], k = Int(y), m: Eight = Lanes.exp(index), am: Eight = alpha * m, d: Eight = 1 + am, all: Eight = Lanes.log1p(am)
        let l: Eight = all / alpha, residual: Eight = (y - m) / d, share: Eight = m / d, slope: Eight = alpha * residual * share
        let power: Double = y + 1 / alpha, known: Double = logs[k] - constant[i], more: Double = 1 + alpha * y
        let value: Eight = y * index + known - power * all
        let bend: Eight = -more * share / d
        let dA: Eight = alpha * ratios[k] + l - more * share
        let dAA: Eight = alpha * squares[k] + share - l - slope
        return RowLanes(value: value, index: residual, indexIndex: bend, dA: dA, indexA: -slope, dAA: dAA)
    }
}
