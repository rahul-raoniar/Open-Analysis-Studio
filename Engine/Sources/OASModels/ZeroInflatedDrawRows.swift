import Foundation
import OASCore

/// Zero-inflated counts as rows whose main index changes with the draws, while the index of the extra zeros does not. The extra parameters are the
/// coefficients of that second index, then log α if the counts are negative binomial. Docs/Maths.md, section 16, (178) and (179).
struct ZeroInflatedDrawRows: RowLikelihood {
    /// One type for both distributions, so that the sums over draws are compiled for it and not for any type.
    enum Counts: RowEvaluator {
        case poisson(PoissonRows), negativeBinomial(NegativeBinomialRows.Evaluator)

        @inline(__always) func value(row: Int, index: Double) -> Double {
            switch self {
            case .poisson(let rows): rows.value(row: row, index: index)
            case .negativeBinomial(let rows): rows.value(row: row, index: index)
            }
        }
        @inline(__always) func derivatives(row: Int, index: Double) -> RowDerivatives {
            switch self {
            case .poisson(let rows): rows.derivatives(row: row, index: index)
            case .negativeBinomial(let rows): rows.derivatives(row: row, index: index)
            }
        }
    }

    let y: [Double]
    /// The negative binomial rows, or nil if the counts are Poisson.
    let dispersed: NegativeBinomialRows?
    let zeros: Matrix
    private let poisson: PoissonRows

    init(y: [Double], isNegativeBinomial: Bool, zeros: Matrix) {
        self.y = y
        self.zeros = zeros
        dispersed = isNegativeBinomial ? NegativeBinomialRows(y) : nil
        poisson = PoissonRows(y)
    }

    var second: Matrix? { zeros }
    var extraCount: Int { zeros.columns + (dispersed?.extraCount ?? 0) }

    func evaluator(_ extra: [Double]) -> Evaluator? {
        let g = extra.prefix(zeros.columns)
        let counts: Counts? = dispersed.map { $0.evaluator(Array(extra.dropFirst(g.count))).map(Counts.negativeBinomial) } ?? .poisson(poisson)
        return counts.map { counts in
            let index = (0..<zeros.rows).map { i in zip(0..<zeros.columns, g).reduce(0) { $0 + zeros[i, $1.0] * $1.1 } }
            return Evaluator(y: y, counts: counts, index: index, shares: index.map(BinaryLink.logit.probability), slopes: index.map(BinaryLink.logit.density),
                             others: index.map { BinaryLink.logit.logLikelihood($0, y: 0) })
        }
    }

    struct Evaluator: RowEvaluator {
        static var cost: Int { 2 }
        let y: [Double]
        let counts: Counts
        /// ζ of every row, and there π, its slope and log(1 − π).
        let index: [Double], shares: [Double], slopes: [Double], others: [Double]

        func value(row i: Int, index: Double) -> Double {
            let count = counts.value(row: i, index: index)
            guard y[i] == 0 else { return count + others[i] }
            let high = max(self.index[i], count), low = min(self.index[i], count)
            return others[i] + high + log1p(exp(low - high))
        }

        func derivatives(row i: Int, index: Double) -> RowDerivatives {
            // The chance that this row's zero is an extra one.
            let r = y[i] == 0 ? BinaryLink.logit.probability(self.index[i] - counts.value(row: i, index: index)) : 0
            let q = 1 - r, spread = r * q
            // A draw with an enormous expected count says nothing about the counts of such a row.
            guard q > 0 else { return RowDerivatives(a: 0, dA: 1 - shares[i], dAA: -slopes[i]) }
            let count = counts.derivatives(row: i, index: index)
            var result = RowDerivatives(index: q * count.index, indexIndex: q * count.indexIndex + spread * count.index * count.index,
                                        a: 0, dA: r - shares[i], indexA: -spread * count.index, dAA: spread - slopes[i])
            if count.a >= 0 {
                result.b = 1
                result.dB = q * count.dA
                result.indexB = q * count.indexA + spread * count.index * count.dA
                result.dBB = q * count.dAA + spread * count.dA * count.dA
                result.dAB = -spread * count.dA
            }
            return result
        }
    }
}
