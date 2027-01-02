import Foundation
import OASCore

/// A quantity that changes over time inside a model, such as the volatility, the level or the chance of a regime.
public struct SeriesPath: Sendable, Codable, Identifiable {
    public enum Kind: String, Sendable, Codable { case volatility, level, slope, season, coefficient, probability
        /// The values expected without an intervention, in the units of the series, and its effect on the scale of the model.
        case expected, effect
    }
    public let id: Int
    public let kind: Kind
    /// The predictor or the regime it belongs to. Empty if there is only one of its kind.
    public var name = ""
    /// One for each time of the series. Nil where it has no value.
    public let values: [Double?]
    /// 95% limits, where they are known.
    public var lower: [Double?]?, upper: [Double?]?
    /// After the end of the series.
    public var ahead: [Double] = []
}

/// A number that sums up a model.
public struct SeriesFigure: Sendable, Codable, Identifiable {
    public enum Kind: String, Sendable, Codable {
        /// How much of a shock to the variance is left one step later, the steps until half of it is gone, and the standard deviation in the long run.
        case persistence, halfLife, longRunDeviation
        /// The size of the largest inverse root of a system of equations. Below 1 the system returns to its means.
        case largestRoot
        case threshold, thresholdLow, thresholdHigh, delay, lowerShare
        /// The AICc of the same model with a single regime.
        case plainAICc
        /// The sum of the effects of earlier counts and means, and the variance of the scaled errors, which is about 1 if the distribution suits.
        case memory, dispersion
    }
    public let kind: Kind
    public let value: Double
    public var id: Kind { kind }
}

extension Dual {
    @inline(__always) init(variable v: Double, _ i: Int) { var d = SIMD16<Double>.zero; d[i] = 1; self.init(v, d) }
    @inline(__always) static func + (a: Double, b: Dual) -> Dual { Dual(a + b.v, b.d) }
    @inline(__always) static func - (a: Dual, b: Double) -> Dual { Dual(a.v - b, a.d) }
    @inline(__always) static func += (a: inout Dual, b: Dual) { a.v += b.v; a.d += b.d }
    @inline(__always) var exponential: Dual { let e = exp(v); return Dual(e, e * d) }
    @inline(__always) var size: Dual { v < 0 ? Dual(-v, -d) : self }
    /// log Γ
    var logGamma: Dual { Dual(lgamma(v), Self.digamma(v) * d) }

    /// The derivative of log Γ for x > 0: the recursion up to 10 and then the series of Bernoulli numbers (Abramowitz & Stegun 1972, 6.3.5 and 6.3.18).
    static func digamma(_ x: Double) -> Double {
        var x = x, sum = 0.0
        while x < 10 { sum -= 1 / x; x += 1 }
        let r = 1 / (x * x)
        return sum + log(x) - 0.5 / x - r * (1.0 / 12 - r * (1.0 / 120 - r * (1.0 / 252 - r * (1.0 / 240 - r * (1.0 / 132 - r * (691.0 / 32760 - r / 12))))))
    }
}

/// A function of up to 16 parameters that brings its derivatives with it. Nil outside the region where it has a value.
struct DualObjective: Objective {
    let parameterCount: Int
    let function: @Sendable ([Dual]) -> Dual?
    init(_ count: Int, _ function: @escaping @Sendable ([Dual]) -> Dual?) { (parameterCount, self.function) = (count, function) }

    private func evaluate(_ x: [Double]) -> Dual? { function(x.indices.map { Dual(variable: x[$0], $0) }).flatMap { $0.v.isFinite ? $0 : nil } }
    func value(at x: [Double]) -> Double { evaluate(x)?.v ?? -.infinity }
    func gradient(at x: [Double]) -> [Double] {
        guard let f = evaluate(x) else { return [Double](repeating: .nan, count: parameterCount) }
        return (0..<parameterCount).map { f.d[$0] }
    }

    /// The highest point reached from the best `most` of these starts.
    func climb(_ starts: [[Double]], most: Int, _ method: Optimizer.Method, _ isCancelled: @escaping @Sendable () -> Bool) throws -> OptimizationResult? {
        let ranked = starts.map { ($0, value(at: $0)) }.filter { $0.1.isFinite }.sorted { $0.1 > $1.1 }.prefix(most)
        let ends = Parallel.map(ranked.count, cost: 1_000_000) { Optimizer(method: method, isCancelled: isCancelled).maximize(self, from: ranked[$0].0) }
        if isCancelled() { throw CancellationError() }
        let top = ends.map(\.value).filter(\.isFinite).max() ?? -.infinity
        // A climb that only creeps towards a limit does not count, even if it comes as high.
        return ends.first { $0.converged && $0.value > top - 1e-7 * max(1, abs(top)) }
    }
}
