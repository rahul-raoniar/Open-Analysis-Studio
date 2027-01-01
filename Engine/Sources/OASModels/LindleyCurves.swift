import Foundation
import OASCore
import Synchronization

/// Negative binomial–Lindley rows for models that need the same count at many indices: random effects and random parameters.
///
/// For one count and one α, the logarithm of the row's integral and its derivatives are smooth functions of the index. They are kept as
/// Chebyshev series on short intervals, made when first needed, so that the integral is not computed again for every point.
/// Docs/Maths.md, section 19.
struct LindleyCurveRows: RowLikelihood {
    let y: [Double]
    /// The place of each row's count among the different ones.
    private let places: [Int], counts: [Double]
    private let last = Last()

    init(_ y: [Double]) {
        self.y = y
        counts = Set(y).sorted()
        let order = Dictionary(uniqueKeysWithValues: counts.enumerated().map { ($1, $0) })
        places = y.map { order[$0]! }
    }

    var extraCount: Int { 1 }

    /// The likelihood and its derivatives are asked for at the same α, one after the other.
    private final class Last: @unchecked Sendable {
        let lock = NSLock()
        var logAlpha = Double.nan, curves: LindleyCurves?
    }

    func evaluator(_ extra: [Double]) -> Evaluator? {
        last.lock.lock()
        defer { last.lock.unlock() }
        if last.curves == nil || last.logAlpha != extra[0] {
            guard let direct = NegativeBinomialLindleyRows(counts).evaluator(extra) else { return nil }
            (last.logAlpha, last.curves) = (extra[0], LindleyCurves(direct, count: counts.count))
        }
        return Evaluator(places: places, curves: last.curves!)
    }

    struct Evaluator: RowEvaluator {
        static var cost: Int { 5 }
        let places: [Int], curves: LindleyCurves

        func value(row: Int, index: Double) -> Double { curves.value(places[row], index) }
        func derivatives(row: Int, index: Double) -> RowDerivatives { curves.derivatives(places[row], index) }
    }
}

/// The series for every count at one α.
final class LindleyCurves: @unchecked Sendable {
    private static let width = 0.5, lowest = -40.0, intervals = 160, terms = 12, functions = 6
    private static let nodes = (0..<terms).map { cos(.pi * (Double($0) + 0.5) / Double(terms)) }
    private static let transform: [Double] = (0..<terms).flatMap { k in
        (0..<terms).map { j in (k == 0 ? 1.0 : 2.0) / Double(terms) * cos(.pi * Double(k) * (Double(j) + 0.5) / Double(terms)) }
    }

    private let direct: NegativeBinomialLindleyRows.Evaluator
    private let size: Int
    /// The address of the series of one count and interval, or 0: for each function, its terms. It never changes once it is set,
    /// so threads read it without waiting for each other.
    private let series: UnsafeMutablePointer<Atomic<UInt>>

    init(_ direct: NegativeBinomialLindleyRows.Evaluator, count: Int) {
        self.direct = direct
        size = count * Self.intervals
        series = .allocate(capacity: size)
        for k in 0..<size { (series + k).initialize(to: Atomic(0)) }
    }

    deinit {
        for k in 0..<size { UnsafeMutablePointer<Double>(bitPattern: series[k].load(ordering: .relaxed))?.deallocate() }
        series.deinitialize(count: size)
        series.deallocate()
    }

    /// The series that hold this index, its place in the interval from −1 to 1, and how far the index lies beyond the last interval.
    /// Far out the logarithm of the integral is a straight line in the index, so it is continued as one.
    private func own(_ count: Int, _ index: Double) -> (terms: UnsafeMutablePointer<Double>, t: Double, beyond: Double) {
        let highest = Self.lowest + Double(Self.intervals) * Self.width, inside = index.isNaN ? 0 : min(max(index, Self.lowest), highest)
        let beyond = index - inside
        let k = min(((inside - Self.lowest) / Self.width).rounded(.down), Double(Self.intervals - 1))
        let place = count * Self.intervals + Int(k), low = Self.lowest + k * Self.width
        let t = 2 * (inside - low) / Self.width - 1
        if let known = UnsafeMutablePointer<Double>(bitPattern: series[place].load(ordering: .acquiring)) { return (known, t, beyond) }
        // Two threads can make the same series. Both are equal, and the first one is kept.
        let new = make(count, low)
        let (isFirst, known) = series[place].compareExchange(expected: 0, desired: UInt(bitPattern: new), ordering: .acquiringAndReleasing)
        if isFirst { return (new, t, beyond) }
        new.deallocate()
        return (UnsafeMutablePointer(bitPattern: known)!, t, beyond)
    }

    private func make(_ count: Int, _ low: Double) -> UnsafeMutablePointer<Double> {
        let n = Self.terms, result = UnsafeMutablePointer<Double>.allocate(capacity: n * Self.functions)
        result.initialize(repeating: 0, count: n * Self.functions)
        for j in 0..<n {
            let index = low + Self.width / 2 * (1 + Self.nodes[j])
            let d = direct.derivatives(row: count, index: index)
            let values = (direct.value(row: count, index: index), d.index, d.indexIndex, d.dA, d.indexA, d.dAA)
            for k in 0..<n {
                let w = Self.transform[k * n + j]
                result[k] += w * values.0
                result[n + k] += w * values.1
                result[2 * n + k] += w * values.2
                result[3 * n + k] += w * values.3
                result[4 * n + k] += w * values.4
                result[5 * n + k] += w * values.5
            }
        }
        return result
    }

    /// Clenshaw's sum of the terms.
    private static func sum(_ c: UnsafePointer<Double>, _ t: Double) -> Double {
        var a = 0.0, b = 0.0
        for k in stride(from: terms - 1, to: 0, by: -1) { (a, b) = (2 * t * a - b + c[k], a) }
        return t * a - b + c[0]
    }

    func value(_ count: Int, _ index: Double) -> Double {
        let (c, t, beyond) = own(count, index), value = Self.sum(c, t)
        return beyond == 0 ? value : value + beyond * Self.sum(c + Self.terms, t)
    }

    func derivatives(_ count: Int, _ index: Double) -> RowDerivatives {
        let (c, t, beyond) = own(count, index), n = Self.terms
        let first = Self.sum(c + n, t), mixed = Self.sum(c + 4 * n, t)
        guard beyond == 0 else {
            return RowDerivatives(index: first, indexIndex: 0, a: 0, dA: Self.sum(c + 3 * n, t) + beyond * mixed, indexA: mixed, dAA: Self.sum(c + 5 * n, t))
        }
        return RowDerivatives(index: first, indexIndex: Self.sum(c + 2 * n, t), a: 0, dA: Self.sum(c + 3 * n, t), indexA: mixed,
                              dAA: Self.sum(c + 5 * n, t))
    }
}
