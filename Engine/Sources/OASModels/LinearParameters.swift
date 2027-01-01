import Foundation
import OASCore

// Linear regression with random parameters. Docs/Maths.md, section 21.

/// Outcomes with a normal error, whose log σ is the extra parameter; (202) and (203).
struct NormalRows: RowLikelihood {
    let y: [Double]

    var extraCount: Int { 1 }
    func evaluator(_ extra: [Double]) -> Evaluator? { Evaluator(y: y, logDeviation: extra[0], precision: exp(-extra[0])) }

    struct Evaluator: RowEvaluator {
        let y: [Double]
        let logDeviation: Double, precision: Double
        private static let halfLogTwoPi = 0.5 * log(2 * Double.pi)

        func value(row i: Int, index: Double) -> Double {
            let e = precision * (y[i] - index)
            return -logDeviation - Self.halfLogTwoPi - e * e / 2
        }
        func derivatives(row i: Int, index: Double) -> RowDerivatives {
            let e = precision * (y[i] - index), squared = e * e
            var d = RowDerivatives(index: precision * e, indexIndex: -precision * precision)
            d.a = 0
            d.dA = squared - 1
            d.indexA = -2 * precision * e
            d.dAA = -2 * squared
            return d
        }
    }
}

extension Estimator {
    /// How much the outcome of a typical row varies around its index, for the size of the spreads. `last` is the last parameter before those of
    /// the random effects.
    func errorUnit(_ last: Double?) -> Double {
        guard let last else { return 1 }
        return family == .linear ? exp(last) : DurationDistribution(family)?.hasShape == true ? exp(-last) : 1
    }

    /// Ordinary linear regression by maximum likelihood.
    func fitLinear(_ x: Matrix) throws -> Result {
        let (b, residuals) = try leastSquares(x), sum = residuals.reduce(0) { $0 + $1 * $1 }
        guard sum > 1e-20 * design.y.reduce(0, { $0 + $1 * $1 }) else { throw ModelError.perfectFit }
        return Result(parameters: b + [0.5 * log(sum / Double(residuals.count))], value: linearLogLikelihood(sum),
                      covariance: Matrix(rows: 0, columns: 0), iterations: 0)
    }

    /// Whether the coefficients of a panel unit leave anything for the error, which would fall to zero otherwise.
    func checkErrorWithinUnits() throws {
        guard family == .linear, let structure = design.randomParameters, let panel = design.panelVariable else { return }
        func dot(_ a: [Double], _ b: [Double]) -> Double { zip(a, b).reduce(0) { $0 + $1.0 * $1.1 } }
        /// `v` without what lies along the directions. The second pass removes what rounding left.
        func cleared(_ v: [Double], of directions: [[Double]]) -> [Double] {
            var v = v
            for _ in 0..<2 {
                for q in directions {
                    let share = dot(q, v)
                    for i in v.indices { v[i] -= share * q[i] }
                }
            }
            return v
        }
        /// The direction that `v` adds to those before it, if it is more than a rounding error.
        func direction(_ v: [Double], beyond length: Double) -> [Double]? {
            let rest = dot(v, v)
            return rest > 1e-20 * length ? v.map { $0 / rest.squareRoot() } : nil
        }
        let random = structure.entries.map { design.x.column($0.column) }, everything = (0..<design.x.columns).map(design.x.column)
        var columns = everything + [try leastSquares(design.x).residuals], freeRows = design.y.count
        for rows in design.unitRows {
            var directions: [[Double]] = []
            for z in random {
                let own = rows.map { z[$0] }
                if let q = direction(cleared(own, of: directions), beyond: dot(own, own)) { directions.append(q) }
            }
            freeRows -= directions.count
            for c in columns.indices {
                for (i, rest) in zip(rows, cleared(rows.map { columns[c][$0] }, of: directions)) { columns[c][i] = rest }
            }
        }
        guard freeRows > 0 else { throw ModelError.noRowsWithinUnits(panel) }
        // What is left of the outcome when the variables are taken out as well.
        var directions: [[Double]] = []
        for (x, rest) in zip(everything, columns) {
            if let q = direction(cleared(rest, of: directions), beyond: dot(x, x)) { directions.append(q) }
        }
        let left = cleared(columns[columns.count - 1], of: directions)
        guard dot(left, left) > 1e-20 * dot(design.y, design.y) else { throw ModelError.noErrorLeft }
    }

    /// Far below this, log σ of the error is on its way to minus infinity.
    var lowestError: Double {
        let n = Double(design.y.count), mean = design.y.reduce(0, +) / n
        return 0.5 * log(design.y.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / n) - 12
    }
}

/// Expected values, which need no draws in a linear model; (207).
extension DrawAverages {
    /// The mean of every coefficient, and its derivatives in the parameters.
    private var means: [(value: Double, gradient: [(Int, Double)])] {
        var means = (0..<layout.columns).map { (value: parameters[$0], gradient: [($0, 1.0)]) }
        let spread = RandomSpread(columns: layout.entries.map(\.column), layout.covariance, parameters), first = layout.columns + extraCount
        for (a, e) in layout.entries.enumerated() where e.distribution.isLognormal {
            let j = layout.places[a]!, (sigma, byEntry) = spread.deviation(a)
            let mean = Estimator.moments(e.distribution, parameters[j], sigma).mean
            means[j] = (mean, [(j, mean)] + byEntry.enumerated().filter { $0.element != 0 }.map { (first + $0.offset, mean * sigma * sigma * $0.element) })
        }
        return means
    }

    func linearFitted(_ design: Design) -> [Double] {
        let means = means.map(\.value)
        return (0..<design.x.rows).map { i in means.indices.reduce(0) { $0 + design.x[i, $1] * means[$1] } }
    }

    func linearPrediction(_ x: [Double], _ covariance: Matrix) -> Prediction {
        var value = 0.0, slope = [Double](repeating: 0, count: parameters.count)
        for (x, mean) in zip(x, means) {
            value += x * mean.value
            for (k, by) in mean.gradient { slope[k] += x * by }
        }
        let margin = Distributions.normalQuantile(0.975) * quadraticForm(slope, covariance).squareRoot()
        return Prediction(value: value, lower: value - margin, upper: value + margin, observation: nil)
    }
}
