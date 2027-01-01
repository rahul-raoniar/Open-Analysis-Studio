import Foundation
import OASCore

/// CMP rows for models with random parameters: the index is log μ of one draw, and log ν is the second index, which does not depend on
/// the draws. The root and the moments are read off the shared `CMPSurface`. Docs/Maths.md, section 18.
struct CMPDrawRows: RowLikelihood {
    let y: [Double]
    /// The variables of log ν.
    let dispersion: Matrix
    private let curves = Curves()

    init(y: [Double], dispersion: Matrix) { (self.y, self.dispersion) = (y, dispersion) }

    var second: Matrix? { dispersion }
    var extraCount: Int { dispersion.columns }

    /// Those of the last parameters are used again.
    private final class Curves: @unchecked Sendable {
        private let lock = NSLock()
        private var known: [Double: (place: Int, curve: CMPCurve)] = [:]

        /// The curves of the different ν, and the place of each row among them.
        func get(_ nus: [Double]) -> (curves: [CMPCurve], places: [Int]) {
            lock.lock()
            defer { lock.unlock() }
            var new: [Double: (place: Int, curve: CMPCurve)] = [:], curves: [CMPCurve] = []
            let places = nus.map { nu -> Int in
                if let own = new[nu] { return own.place }
                let curve = known[nu]?.curve ?? CMPCurve(nu: nu, readsSurface: true)
                new[nu] = (curves.count, curve)
                curves.append(curve)
                return curves.count - 1
            }
            known = new
            return (curves, places)
        }
    }

    func evaluator(_ extra: [Double]) -> Evaluator? {
        let nus = (0..<dispersion.rows).map { i in exp((0..<dispersion.columns).reduce(0) { $0 + dispersion[i, $1] * extra[$1] }) }
        guard nus.allSatisfy(\.isFinite) else { return nil }
        let (curves, places) = curves.get(nus)
        return Evaluator(y: y, factorials: y.map(CMPTable.logFactorial), curves: curves, places: places, sources: Evaluator.Sources(curves.count))
    }

    struct Evaluator: RowEvaluator {
        static var cost: Int { 10 }
        let y: [Double], factorials: [Double]
        let curves: [CMPCurve], places: [Int]
        let sources: Sources

        /// The distributions of each ν, for one thread.
        final class Sources: @unchecked Sendable {
            private var known: [CMPSource?]
            init(_ count: Int) { known = [CMPSource?](repeating: nil, count: count) }

            func get(_ place: Int, _ curves: [CMPCurve]) -> CMPSource {
                if let source = known[place] { return source }
                let source = CMPSource(nu: curves[place].nu, curve: curves[place])
                known[place] = source
                return source
            }
        }

        func forThread() -> Evaluator { Evaluator(y: y, factorials: factorials, curves: curves, places: places, sources: Sources(curves.count)) }

        func value(row i: Int, index: Double) -> Double {
            let source = sources.get(places[i], curves)
            guard let root = source.root(index) else { return -.infinity }
            return y[i] * root.tau - root.logTotal - source.table.nu * factorials[i]
        }

        func derivatives(row i: Int, index: Double) -> RowDerivatives {
            let source = sources.get(places[i], curves)
            guard let m = source.moments(index) else { return RowDerivatives(index: .nan, indexIndex: .nan) }
            var sums = CMPRowSums()
            (sums.count, sums.y, sums.l) = (1, y[i], factorials[i])
            let d = sums.derivatives(m, source.table.nu)
            return RowDerivatives(index: d.d1, indexIndex: d.d11, a: 0, dA: d.d2, indexA: d.d12, dAA: d.d22)
        }

        /// The second derivative has narrow peaks where ν is large. This is its expected size, without them.
        func bend(row i: Int, index: Double, _ at: RowDerivatives) -> Double {
            let source = sources.get(places[i], curves), mean = exp(index)
            guard let root = source.root(index) else { return max(1, source.table.nu) * mean }
            return min(mean * mean / root.variance, max(1, source.table.nu) * mean)
        }
    }
}
