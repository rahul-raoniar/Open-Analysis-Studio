import Foundation
import OASCore

/// Derivatives of one row's log-likelihood in its index and in at most two extra
/// parameters, `a` and `b` (−1 when unused).
struct RowDerivatives {
    var index = 0.0, indexIndex = 0.0
    var a = -1, dA = 0.0, indexA = 0.0, dAA = 0.0
    var b = -1, dB = 0.0, indexB = 0.0, dBB = 0.0, dAB = 0.0
}

/// A distribution at fixed values of its extra parameters.
protocol RowEvaluator {
    /// The work in one row, as in `Parallel.map`.
    static var cost: Int { get }
    func value(row: Int, index: Double) -> Double
    func derivatives(row: Int, index: Double) -> RowDerivatives
    /// The size of the largest terms inside `value`, where these can be so large that rounding matters.
    func scale(row: Int, index: Double) -> Double
    /// For work on one thread, if the evaluator keeps anything between calls.
    func forThread() -> Self
    /// How strongly the row bends the likelihood downwards at an index with these derivatives, for placing draws.
    func bend(row: Int, index: Double, _ at: RowDerivatives) -> Double
}

extension RowEvaluator {
    static var cost: Int { 1 }
    func scale(row: Int, index: Double) -> Double { 0 }
    func forThread() -> Self { self }
    func bend(row: Int, index: Double, _ at: RowDerivatives) -> Double { max(0, -at.indexIndex) }
}

protocol RowLikelihood {
    associatedtype Evaluator: RowEvaluator
    var extraCount: Int { get }
    /// Nil if the extra parameters are not valid.
    func evaluator(_ extra: [Double]) -> Evaluator?
    /// The variables of a second index, whose coefficients come first among the extra parameters. `RowDerivatives` then has the
    /// derivatives in that index as `a`, and those in a further parameter as `b`.
    var second: Matrix? { get }
}

extension RowLikelihood {
    var second: Matrix? { nil }
}

/// The log-likelihood of any model in which each row depends on one index x′b plus a few
/// parameters shared by all rows. Parameters are b, then the extra ones.
struct IndexLikelihood<Rows: RowLikelihood>: Objective {
    let x: Matrix
    /// Added to the index with no coefficient.
    let offset: [Double]?
    let rows: Rows
    let backend: any LinearAlgebraBackend

    var parameterCount: Int { x.columns + rows.extraCount }

    private func split(_ p: [Double]) -> (index: [Double], evaluator: Rows.Evaluator?) {
        var index = backend.multiply(x, transposeA: false, Matrix(vector: Array(p.prefix(x.columns))),
                                     transposeB: false).storage
        if let offset { for i in index.indices { index[i] += offset[i] } }
        return (index, rows.evaluator(Array(p.dropFirst(x.columns))))
    }

    func value(at p: [Double]) -> Double {
        let (index, evaluator) = split(p)
        guard let evaluator else { return -.infinity }
        var sum = 0.0
        for v in Parallel.map(index.count, cost: Rows.Evaluator.cost, { evaluator.value(row: $0, index: index[$0]) }) { sum += v }
        return sum
    }

    func gradient(at p: [Double]) -> [Double] {
        let (index, evaluator) = split(p)
        guard let evaluator else { return p.map { _ in .nan } }
        var scores = index, extra = [Double](repeating: 0, count: rows.extraCount)
        let all = Parallel.map(index.count, cost: 2 * Rows.Evaluator.cost) { evaluator.derivatives(row: $0, index: index[$0]) }
        for (i, d) in all.enumerated() {
            scores[i] = d.index
            if d.a >= 0 { extra[d.a] += d.dA }
            if d.b >= 0 { extra[d.b] += d.dB }
        }
        return backend.multiply(x, transposeA: true, Matrix(vector: scores), transposeB: false).storage + extra
    }

    func hessian(at p: [Double]) -> Matrix {
        let (index, evaluator) = split(p)
        let k = x.columns, q = rows.extraCount
        guard let evaluator else { return Matrix(rows: k + q, columns: k + q, repeating: .nan) }
        var weights = index
        var cross = [[Double]](repeating: [Double](repeating: 0, count: index.count), count: q)
        var h = Matrix(rows: k + q, columns: k + q)
        let all = Parallel.map(index.count, cost: 2 * Rows.Evaluator.cost) { evaluator.derivatives(row: $0, index: index[$0]) }
        for (i, d) in all.enumerated() {
            weights[i] = d.indexIndex
            if d.a >= 0 {
                cross[d.a][i] = d.indexA
                h[k + d.a, k + d.a] += d.dAA
            }
            if d.b >= 0 {
                cross[d.b][i] = d.indexB
                h[k + d.b, k + d.b] += d.dBB
                h[k + d.a, k + d.b] += d.dAB
                h[k + d.b, k + d.a] += d.dAB
            }
        }
        let main = weightedCrossProduct(x, weights, x, backend)
        for j in 0..<k { for i in 0..<k { h[i, j] = main[i, j] } }
        if q > 0 {
            let side = backend.multiply(x, transposeA: true, Matrix(columns: cross), transposeB: false)
            for j in 0..<q {
                for i in 0..<k {
                    h[i, k + j] = side[i, j]
                    h[k + j, i] = side[i, j]
                }
            }
        }
        return h
    }
}

/// a′·diag(w)·b
func weightedCrossProduct(_ a: Matrix, _ w: [Double], _ b: Matrix, _ backend: any LinearAlgebraBackend) -> Matrix {
    var storage = b.storage
    for j in 0..<b.columns { for i in 0..<b.rows { storage[j * b.rows + i] *= w[i] } }
    return backend.multiply(a, transposeA: true,
                            Matrix(rows: b.rows, columns: b.columns, columnMajor: storage), transposeB: false)
}
