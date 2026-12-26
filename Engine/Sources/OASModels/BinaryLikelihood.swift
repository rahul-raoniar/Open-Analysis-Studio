import Foundation
import OASCore

/// The logistic or normal distribution, which turns the index x′b into a probability.
enum BinaryLink: Sendable {
    case logit, probit

    init?(_ family: ModelFamily) {
        switch family {
        case .logit, .orderedLogit: self = .logit
        case .probit, .orderedProbit: self = .probit
        default: return nil
        }
    }

    func probability(_ index: Double) -> Double {
        switch self {
        case .logit: 1 / (1 + exp(-index))
        case .probit: Distributions.normalCDF(index)
        }
    }

    /// Derivative of the probability.
    func density(_ index: Double) -> Double {
        switch self {
        case .logit: 1 / ((1 + exp(-index)) * (1 + exp(index)))
        case .probit: Distributions.normalDensity(index)
        }
    }

    /// Derivative of the density.
    func densitySlope(_ index: Double) -> Double {
        switch self {
        case .logit: -density(index) * tanh(index / 2)
        case .probit: -index * density(index)
        }
    }

    /// log P(observed outcome). Both distributions are symmetric, so the
    /// probability of a 0 at `index` is that of a 1 at −`index`.
    func logLikelihood(_ index: Double, y: Double) -> Double {
        let s = y == 1 ? index : -index
        switch self {
        case .logit: return s > 0 ? -log1p(exp(-s)) : s - log1p(exp(s))
        case .probit: return Distributions.logNormalCDF(s)
        }
    }

    /// First derivative of the log-likelihood in the index, and minus the second.
    func derivatives(_ index: Double, y: Double) -> (score: Double, curvature: Double) {
        let sign = y == 1 ? 1.0 : -1.0, s = sign * index
        switch self {
        case .logit: return (sign / (1 + exp(s)), density(index))
        case .probit:
            let ratio = Distributions.inverseMillsRatio(s)
            return (sign * ratio, max(0, ratio * (ratio + s)))
        }
    }
}

/// Binary outcomes as a row model, for models that add random effects.
struct BinaryRows: RowLikelihood, RowEvaluator {
    let y: [Double]
    let link: BinaryLink

    static var cost: Int { 4 }
    var extraCount: Int { 0 }
    func evaluator(_ extra: [Double]) -> BinaryRows? { self }

    func value(row: Int, index: Double) -> Double { link.logLikelihood(index, y: y[row]) }
    func derivatives(row: Int, index: Double) -> RowDerivatives {
        // `curvature` is minus the second derivative.
        let d = link.derivatives(index, y: y[row])
        return RowDerivatives(index: d.score, indexIndex: -d.curvature)
    }
}

/// Bernoulli log-likelihood (Greene, "Econometric Analysis", ch. 17). The Hessian is
/// the observed one, which for probit differs slightly from the expected information
/// that R's glm() uses.
struct BinaryLikelihood: Objective {
    let x: Matrix
    let y: [Double]
    let link: BinaryLink
    let backend: any LinearAlgebraBackend

    var parameterCount: Int { x.columns }

    func index(_ b: [Double]) -> [Double] {
        backend.multiply(x, transposeA: false, Matrix(vector: b), transposeB: false).storage
    }

    func value(at b: [Double]) -> Double {
        zip(index(b), y).reduce(0) { $0 + link.logLikelihood($1.0, y: $1.1) }
    }

    func gradient(at b: [Double]) -> [Double] {
        let scores = zip(index(b), y).map { link.derivatives($0, y: $1).score }
        return backend.multiply(x, transposeA: true, Matrix(vector: scores), transposeB: false).storage
    }

    func hessian(at b: [Double]) -> Matrix {
        let roots = zip(index(b), y).map { link.derivatives($0, y: $1).curvature.squareRoot() }
        let weighted = Matrix(columns: (0..<x.columns).map { zip(x.column($0), roots).map(*) })
        let information = backend.multiply(weighted, transposeA: true, weighted, transposeB: false)
        return Matrix(rows: x.columns, columns: x.columns, columnMajor: information.storage.map { -$0 })
    }
}
