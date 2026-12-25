import Foundation
import OASCore

/// Derivatives of one row's log-likelihood in the index of the main part (1), the index of
/// the second part (2) and one extra parameter (3).
struct TwoPartDerivatives {
    var d1 = 0.0, d2 = 0.0, d3 = 0.0
    var d11 = 0.0, d12 = 0.0, d13 = 0.0, d22 = 0.0, d23 = 0.0, d33 = 0.0
}

protocol TwoPartEvaluator {
    /// The work in one row, as in `Parallel.map`.
    static var cost: Int { get }
    func value(row: Int, _ first: Double, _ second: Double) -> Double
    func derivatives(row: Int, _ first: Double, _ second: Double) -> TwoPartDerivatives
}

protocol TwoPartRows {
    associatedtype Evaluator: TwoPartEvaluator
    /// 0 or 1.
    var extraCount: Int { get }
    /// Nil if the extra parameter is not valid.
    func evaluator(_ extra: Double?) -> Evaluator?
}

/// The log-likelihood of a model whose rows depend on two indices, each with its own
/// explanatory variables, and perhaps one shared parameter. Parameters are the
/// coefficients of the main part, those of the second part, then the shared one.
struct TwoPartLikelihood<Rows: TwoPartRows>: Objective {
    let x: Matrix
    /// Added to the main index with no coefficient.
    let offset: [Double]?
    let z: Matrix
    let rows: Rows
    let backend: any LinearAlgebraBackend

    var parameterCount: Int { x.columns + z.columns + rows.extraCount }

    private func split(_ p: [Double]) -> (first: [Double], second: [Double], evaluator: Rows.Evaluator?) {
        var first = backend.multiply(x, transposeA: false, Matrix(vector: Array(p.prefix(x.columns))), transposeB: false).storage
        if let offset { for i in first.indices { first[i] += offset[i] } }
        let second = backend.multiply(z, transposeA: false, Matrix(vector: Array(p[x.columns..<(x.columns + z.columns)])),
                                      transposeB: false).storage
        return (first, second, rows.evaluator(rows.extraCount == 1 ? p.last : nil))
    }

    private func derivatives(_ evaluator: Rows.Evaluator, _ first: [Double], _ second: [Double]) -> [TwoPartDerivatives] {
        Parallel.map(first.count, cost: 2 * Rows.Evaluator.cost) { evaluator.derivatives(row: $0, first[$0], second[$0]) }
    }

    func value(at p: [Double]) -> Double {
        let (first, second, evaluator) = split(p)
        guard let evaluator else { return -.infinity }
        var sum = 0.0
        for v in Parallel.map(first.count, cost: Rows.Evaluator.cost, { evaluator.value(row: $0, first[$0], second[$0]) }) { sum += v }
        return sum.isNaN ? -.infinity : sum
    }

    func gradient(at p: [Double]) -> [Double] {
        let (first, second, evaluator) = split(p)
        guard let evaluator else { return p.map { _ in .nan } }
        var g1 = first, g2 = first, g3 = 0.0
        for (i, d) in derivatives(evaluator, first, second).enumerated() {
            g1[i] = d.d1
            g2[i] = d.d2
            g3 += d.d3
        }
        return backend.multiply(x, transposeA: true, Matrix(vector: g1), transposeB: false).storage
            + backend.multiply(z, transposeA: true, Matrix(vector: g2), transposeB: false).storage
            + (rows.extraCount == 1 ? [g3] : [])
    }

    func hessian(at p: [Double]) -> Matrix {
        let (first, second, evaluator) = split(p)
        guard let evaluator else { return Matrix(rows: p.count, columns: p.count, repeating: .nan) }
        let n = first.count
        var weights = [[Double]](repeating: [Double](repeating: 0, count: n), count: 6)
        for (i, d) in derivatives(evaluator, first, second).enumerated() {
            for (k, v) in [d.d11, d.d12, d.d22, d.d13, d.d23, d.d33].enumerated() { weights[k][i] = v }
        }
        let ones = Matrix(columns: [[Double](repeating: 1, count: n)])
        let blocks = rows.extraCount == 1 ? [x, z, ones] : [x, z]
        let starts = [0, x.columns, x.columns + z.columns]
        var h = Matrix(rows: p.count, columns: p.count)
        for b in blocks.indices {
            for a in 0...b {
                // Weights are stored as 11, 12, 22, 13, 23, 33.
                let block = weightedCrossProduct(blocks[a], weights[b * (b + 1) / 2 + a], blocks[b], backend)
                for j in 0..<block.columns {
                    for i in 0..<block.rows {
                        h[starts[a] + i, starts[b] + j] = block[i, j]
                        h[starts[b] + j, starts[a] + i] = block[i, j]
                    }
                }
            }
        }
        return h
    }
}

/// Zero-inflated counts (Lambert, 1992; Greene, 1994). With probability π, where
/// logit π is the second index, a row is zero for a separate reason. Otherwise its count
/// follows `Count`, a Poisson or negative binomial, which may still give a zero.
struct ZeroInflatedRows<Count: RowLikelihood>: TwoPartRows {
    let y: [Double]
    let counts: Count

    var extraCount: Int { counts.extraCount }
    func evaluator(_ extra: Double?) -> Evaluator? {
        counts.evaluator(extra.map { [$0] } ?? []).map { Evaluator(y: y, counts: $0) }
    }

    struct Evaluator: TwoPartEvaluator {
        static var cost: Int { 2 }
        let y: [Double]
        let counts: Count.Evaluator

        func value(row i: Int, _ first: Double, _ second: Double) -> Double {
            let count = counts.value(row: i, index: first)
            let logOther = BinaryLink.logit.logLikelihood(second, y: 0)
            guard y[i] == 0 else { return count + logOther }
            // log(π + (1−π)f(0)) = log(1−π) + log(e^second + f(0))
            let high = max(second, count), low = min(second, count)
            return logOther + high + log1p(exp(low - high))
        }

        func derivatives(row i: Int, _ first: Double, _ second: Double) -> TwoPartDerivatives {
            let count = counts.derivatives(row: i, index: first)
            let share = BinaryLink.logit.probability(second), slope = BinaryLink.logit.density(second)
            // The chance that this row's zero comes from the separate process.
            let r = y[i] == 0 ? BinaryLink.logit.probability(second - counts.value(row: i, index: first)) : 0
            let q = 1 - r, spread = r * q
            return TwoPartDerivatives(
                d1: q * count.index, d2: r - share, d3: q * count.dA,
                d11: q * count.indexIndex + spread * count.index * count.index,
                d12: -spread * count.index,
                d13: q * count.indexA + spread * count.index * count.dA,
                d22: spread - slope, d23: -spread * count.dA,
                d33: q * count.dAA + spread * count.dA * count.dA)
        }
    }
}
