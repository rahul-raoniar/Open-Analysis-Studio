import Foundation
import OASCore

/// Ordered logit or probit: P(y ≤ c) = F(κ_c − index) (McCullagh, 1980; Greene, ch. 18).
/// The extra parameters are the cut-points κ. The index has no constant.
struct OrderedRows: RowLikelihood {
    let y: [Double]
    let categoryCount: Int
    let link: BinaryLink

    var extraCount: Int { categoryCount - 1 }

    /// The maximum when there are no explanatory variables.
    var startingCutpoints: [Double] {
        (1..<categoryCount).map { c in
            let share = Double(y.count { $0 < Double(c) }) / Double(y.count)
            return link == .logit ? log(share / (1 - share)) : Distributions.normalQuantile(share)
        }
    }

    func evaluator(_ extra: [Double]) -> Evaluator? {
        zip(extra, extra.dropFirst()).allSatisfy { $0 < $1 }
            ? Evaluator(y: y, cuts: [-.infinity] + extra + [.infinity], link: link) : nil
    }

    struct Evaluator: RowEvaluator {
        let y: [Double], cuts: [Double]
        let link: BinaryLink

        func value(row i: Int, index: Double) -> Double {
            let c = Int(y[i])
            return log(link.probability(from: cuts[c] - index, to: cuts[c + 1] - index))
        }

        func derivatives(row i: Int, index: Double) -> RowDerivatives {
            let c = Int(y[i]), low = cuts[c] - index, high = cuts[c + 1] - index
            let p = link.probability(from: low, to: high)
            // Derivatives of log P in the upper (u) and lower (l) limits.
            let u = link.finiteDensity(high) / p, l = -link.finiteDensity(low) / p
            let uu = link.finiteSlope(high) / p - u * u, ll = -link.finiteSlope(low) / p - l * l
            let ul = -u * l
            var d = RowDerivatives(index: -(u + l), indexIndex: uu + ll + 2 * ul)
            let isTop = c + 2 == cuts.count
            if c > 0 {
                d.a = c - 1
                d.dA = l
                d.indexA = -(ll + ul)
                d.dAA = ll
            } else if !isTop {
                d.a = c
                d.dA = u
                d.indexA = -(uu + ul)
                d.dAA = uu
            }
            if c > 0, !isTop {
                d.b = c
                d.dB = u
                d.indexB = -(uu + ul)
                d.dBB = uu
                d.dAB = ul
            }
            return d
        }
    }
}

extension BinaryLink {
    /// F(high) − F(low), taken in the lower tail where it keeps its accuracy.
    func probability(from low: Double, to high: Double) -> Double {
        low > 0 ? probability(-low) - probability(-high) : probability(high) - probability(low)
    }
    /// Density and its slope, both zero at the infinite outer limits.
    func finiteDensity(_ z: Double) -> Double { z.isFinite ? density(z) : 0 }
    func finiteSlope(_ z: Double) -> Double { z.isFinite ? densitySlope(z) : 0 }
}

/// Multinomial logit (McFadden, 1974; Greene, ch. 18). Category 0 is the base, and the
/// parameters are the coefficients of category 1, then category 2, and so on.
struct MultinomialLikelihood: Objective {
    let x: Matrix
    let y: [Double]
    let categoryCount: Int
    let backend: any LinearAlgebraBackend

    var parameterCount: Int { x.columns * (categoryCount - 1) }

    /// Log-probability of every category (columns) for every row.
    static func logProbabilities(_ x: Matrix, _ b: [Double], _ categoryCount: Int,
                                 _ backend: any LinearAlgebraBackend) -> [[Double]] {
        let index = backend.multiply(x, transposeA: false,
                                     Matrix(rows: x.columns, columns: categoryCount - 1, columnMajor: b), transposeB: false)
        var columns = [[Double](repeating: 0, count: x.rows)] + (0..<(categoryCount - 1)).map(index.column)
        for i in 0..<x.rows {
            var largest = 0.0, sum = 0.0
            for c in 1..<categoryCount { largest = max(largest, columns[c][i]) }
            for c in 0..<categoryCount { sum += exp(columns[c][i] - largest) }
            let total = largest + log(sum)
            for c in 0..<categoryCount { columns[c][i] -= total }
        }
        return columns
    }

    func value(at b: [Double]) -> Double {
        let logs = Self.logProbabilities(x, b, categoryCount, backend)
        return y.indices.reduce(0) { $0 + logs[Int(y[$1])][$1] }
    }

    func gradient(at b: [Double]) -> [Double] {
        let logs = Self.logProbabilities(x, b, categoryCount, backend)
        let residuals = (1..<categoryCount).map { c in
            y.indices.map { (y[$0] == Double(c) ? 1 : 0) - exp(logs[c][$0]) }
        }
        return backend.multiply(x, transposeA: true, Matrix(columns: residuals), transposeB: false).storage
    }

    func hessian(at b: [Double]) -> Matrix {
        let p = Self.logProbabilities(x, b, categoryCount, backend).map { $0.map { exp($0) } }
        let k = x.columns
        var h = Matrix(rows: parameterCount, columns: parameterCount)
        for c in 1..<categoryCount {
            for m in 1...c {
                let weights = y.indices.map { p[c][$0] * (p[m][$0] - (c == m ? 1 : 0)) }
                let block = weightedCrossProduct(x, weights, x, backend)
                for j in 0..<k {
                    for i in 0..<k {
                        h[(c - 1) * k + i, (m - 1) * k + j] = block[i, j]
                        h[(m - 1) * k + j, (c - 1) * k + i] = block[i, j]
                    }
                }
            }
        }
        return h
    }
}

/// Category probabilities, and their derivatives, for the ordered and multinomial models.
struct CategoryResponse {
    let family: ModelFamily
    let count: Int
    /// Columns of the design matrix, including the constant.
    let columns: Int

    init(_ family: ModelFamily, _ design: Design) {
        self.family = family
        count = design.categories.count
        columns = design.x.columns
    }

    /// Probabilities for one row, which starts with the constant's 1, and for each category
    /// the derivative in every parameter.
    func probabilities(_ x: [Double], _ b: [Double]) -> (p: [Double], jacobian: [[Double]]) {
        if family == .multinomial {
            let p = shares(x, b)
            let jacobian = (0..<count).map { c in
                (1..<count).flatMap { m in x.map { $0 * p[c] * ((c == m ? 1 : 0) - p[m]) } }
            }
            return (p, jacobian)
        }
        let link = BinaryLink(family)!, limits = limits(x, b)
        var jacobian = [[Double]](repeating: [Double](repeating: 0, count: b.count), count: count)
        for c in 0..<count {
            let high = link.finiteDensity(limits[c + 1]), low = link.finiteDensity(limits[c])
            for k in 1..<columns { jacobian[c][k - 1] = (low - high) * x[k] }
            if c < count - 1 { jacobian[c][columns - 1 + c] = high }
            if c > 0 { jacobian[c][columns - 2 + c] = -low }
        }
        return ((0..<count).map { link.probability(from: limits[$0], to: limits[$0 + 1]) }, jacobian)
    }

    /// Fitted probabilities for all rows, one array per category.
    func probabilities(_ x: Matrix, _ b: [Double]) -> [[Double]] {
        var result = [[Double]](repeating: [Double](repeating: 0, count: x.rows), count: count)
        for i in 0..<x.rows {
            let row = (0..<columns).map { x[i, $0] }
            let p = family == .multinomial ? shares(row, b) : probabilities(row, b).p
            for c in 0..<count { result[c][i] = p[c] }
        }
        return result
    }

    private func shares(_ x: [Double], _ b: [Double]) -> [Double] {
        var index = [0.0]
        for m in 0..<(count - 1) {
            var sum = 0.0
            for k in 0..<columns { sum += x[k] * b[m * columns + k] }
            index.append(sum)
        }
        let largest = index.max()!, total = index.reduce(0) { $0 + exp($1 - largest) }
        return index.map { exp($0 - largest) / total }
    }

    private func limits(_ x: [Double], _ b: [Double]) -> [Double] {
        var index = 0.0
        for k in 1..<columns { index += x[k] * b[k - 1] }
        return [-.infinity] + b.suffix(count - 1).map { $0 - index } + [.infinity]
    }

    /// Slope of each category's probability in design column `j`, and its derivative in
    /// every parameter.
    func slopes(_ x: [Double], _ b: [Double], column j: Int) -> (value: [Double], jacobian: [[Double]]) {
        var jacobian = [[Double]](repeating: [Double](repeating: 0, count: b.count), count: count)
        if family == .multinomial {
            let p = shares(x, b)
            let effect = [0.0] + (0..<(count - 1)).map { b[$0 * columns + j] }
            let mean = zip(p, effect).reduce(0) { $0 + $1.0 * $1.1 }
            for c in 0..<count {
                for m in 1..<count {
                    let own = c == m ? 1.0 : 0
                    let common = p[c] * ((own - p[m]) * (effect[c] - mean) - p[m] * (effect[m] - mean))
                    for k in 0..<columns { jacobian[c][(m - 1) * columns + k] = common * x[k] }
                    jacobian[c][(m - 1) * columns + j] += p[c] * (own - p[m])
                }
            }
            return ((0..<count).map { p[$0] * (effect[$0] - mean) }, jacobian)
        }
        let link = BinaryLink(family)!, limits = limits(x, b), slope = b[j - 1]
        var value = [Double](repeating: 0, count: count)
        for c in 0..<count {
            let change = link.finiteDensity(limits[c]) - link.finiteDensity(limits[c + 1])
            let high = link.finiteSlope(limits[c + 1]), low = link.finiteSlope(limits[c])
            value[c] = change * slope
            for k in 1..<columns { jacobian[c][k - 1] = (high - low) * x[k] * slope }
            jacobian[c][j - 1] += change
            if c < count - 1 { jacobian[c][columns - 1 + c] = -high * slope }
            if c > 0 { jacobian[c][columns - 2 + c] = low * slope }
        }
        return (value, jacobian)
    }
}

extension FittedModel {
    /// Average marginal effects on the probability of every outcome category.
    static func marginalEffects(_ design: Design, _ response: CategoryResponse, _ b: [Double], _ v: Matrix) -> [Estimate] {
        let n = design.x.rows, count = response.count, columns = response.columns
        return design.terms.flatMap { term in
            term.columns.flatMap { j in
                var effect = [Double](repeating: 0, count: count)
                var jacobian = [[Double]](repeating: [Double](repeating: 0, count: b.count), count: count)
                func add(_ part: ([Double], [[Double]]), sign: Double = 1) {
                    for c in 0..<count {
                        effect[c] += sign * part.0[c]
                        for k in b.indices { jacobian[c][k] += sign * part.1[c][k] }
                    }
                }
                for i in 0..<n {
                    var row = (0..<columns).map { design.x[i, $0] }
                    if term.isNumeric {
                        add(response.slopes(row, b, column: j))
                    } else {
                        for k in term.columns { row[k] = 0 }
                        add(response.probabilities(row, b), sign: -1)
                        row[j] = 1
                        add(response.probabilities(row, b))
                    }
                }
                return (0..<count).map { c in
                    let se = quadraticForm(jacobian[c].map { $0 / Double(n) }, v).squareRoot()
                    return estimate(id: j * count + c, category: design.categories[c], term: term, column: j,
                                    value: effect[c] / Double(n), standardError: se, residualDF: nil)
                }
            }
        }
    }
}
