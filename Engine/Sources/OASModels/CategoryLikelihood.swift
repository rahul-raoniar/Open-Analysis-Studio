import Foundation
import OASCore

/// Ordered logit or probit: P(y ≤ c) = F(κ_c − index) (McCullagh, 1980; Greene, ch. 18).
/// The extra parameters are the cut-points κ. The index has no constant.
struct OrderedRows: RowLikelihood {
    let y: [Double]
    let categoryCount: Int
    let link: BinaryLink
    /// Keeps the likelihood and its derivatives in range where the probability is too small for a
    /// Double. Only a random intercept takes the index that far.
    var reachesTails = false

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
            ? Evaluator(y: y, cuts: [-.infinity] + extra + [.infinity], link: link, reachesTails: reachesTails) : nil
    }

    struct Evaluator: RowEvaluator {
        let y: [Double], cuts: [Double]
        let link: BinaryLink
        let reachesTails: Bool

        func value(row i: Int, index: Double) -> Double {
            let c = Int(y[i]), p = link.probability(from: cuts[c] - index, to: cuts[c + 1] - index)
            return reachesTails && p < 1e-250 ? link.logProbability(from: cuts[c] - index, to: cuts[c + 1] - index) : log(p)
        }

        func derivatives(row i: Int, index: Double) -> RowDerivatives {
            let c = Int(y[i]), low = cuts[c] - index, high = cuts[c + 1] - index
            let p = link.probability(from: low, to: high)
            // Derivatives of log P in the upper (u) and lower (l) limits.
            var u = link.finiteDensity(high) / p, l = -link.finiteDensity(low) / p
            var uu = link.finiteSlope(high) / p - u * u, ll = -link.finiteSlope(low) / p - l * l
            if reachesTails, p < 1e-250 {
                let logP = link.logProbability(from: low, to: high)
                u = high.isFinite ? exp(link.logDensity(high) - logP) : 0
                l = low.isFinite ? -exp(link.logDensity(low) - logP) : 0
                uu = high.isFinite ? u * (link.logDensitySlope(high) - u) : 0
                ll = low.isFinite ? l * (link.logDensitySlope(low) - l) : 0
            }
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
    /// The logarithm of the above, also where the difference is too small for a Double.
    func logProbability(from low: Double, to high: Double) -> Double {
        let (a, b) = low > 0 ? (-high, -low) : (low, high)
        let larger = logLikelihood(b, y: 1)
        return a.isFinite ? larger + log(-expm1(logLikelihood(a, y: 1) - larger)) : larger
    }
    func logDensity(_ z: Double) -> Double {
        switch self {
        case .logit: logLikelihood(z, y: 1) + logLikelihood(z, y: 0)
        case .probit: -z * z / 2 - 0.5 * log(2 * Double.pi)
        }
    }
    /// Derivative of the log density.
    func logDensitySlope(_ z: Double) -> Double { self == .logit ? -tanh(z / 2) : -z }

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
    /// Ordered models with random effects: averages the probabilities over the groups. The entries of Γ are
    /// then the last parameters. Docs/Maths.md, (38), (39) and (57) to (61).
    let spread: RandomSpread?

    init(_ family: ModelFamily, _ design: Design, _ p: [Double]) {
        self.family = family
        spread = design.random.map { RandomSpread($0, p) }
        count = design.categories.count
        columns = design.x.columns
    }

    /// Probabilities for one row, which starts with the constant's 1, and for each category
    /// the derivative in every parameter.
    func probabilities(_ x: [Double], _ b: [Double]) -> (p: [Double], jacobian: [[Double]]) {
        if family == .multinomialProbit {
            let c = count - 1, choice = choice(x, b)
            let jacobian = (0..<count).map { a in (0..<c).flatMap { m in x.map { $0 * choice.first[a * c + m] } } }
            return ((0..<count).map { choice.shares[$0] }, jacobian)
        }
        if family == .multinomial {
            let p = shares(x, b)
            let jacobian = (0..<count).map { c in
                (1..<count).flatMap { m in x.map { $0 * p[c] * ((c == m ? 1 : 0) - p[m]) } }
            }
            return (p, jacobian)
        }
        let link = BinaryLink(family)!, limits = limits(x, b)
        var jacobian = [[Double]](repeating: [Double](repeating: 0, count: b.count), count: count)
        if let spread = spread?.row({ x[$0] }) {
            let at = averages(link, spread.deviation, limits), first = b.count - spread.weights.count
            for c in 0..<count {
                let high = at[c + 1], low = at[c]
                for k in 1..<columns { jacobian[c][k - 1] = (low.slope - high.slope) * x[k] }
                if c < count - 1 { jacobian[c][columns - 1 + c] = high.slope }
                if c > 0 { jacobian[c][columns - 2 + c] = -low.slope }
                for (e, weight) in spread.weights.enumerated() { jacobian[c][first + e] = weight * (high.bend - low.bend) }
            }
            return ((0..<count).map { at[$0 + 1].mean - at[$0].mean }, jacobian)
        }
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
            let p = family.isMultinomial ? shares(row, b) : probabilities(row, b).p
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
        if family == .multinomialProbit {
            let choice = ProbitChoice(equations: count - 1)
            index.withUnsafeBufferPointer { choice.setShares($0.baseAddress! + 1, needsDerivatives: false) }
            return (0..<count).map { choice.shares[$0] }
        }
        let largest = index.max()!, total = index.reduce(0) { $0 + exp($1 - largest) }
        return index.map { exp($0 - largest) / total }
    }

    /// The probabilities of the probit with their derivatives in the indices; (144).
    private func choice(_ x: [Double], _ b: [Double]) -> ProbitChoice {
        let choice = ProbitChoice(equations: count - 1)
        choice.setShares((0..<(count - 1)).map { m in (0..<columns).reduce(0) { $0 + x[$1] * b[m * columns + $1] } })
        return choice
    }

    private func limits(_ x: [Double], _ b: [Double]) -> [Double] {
        var index = 0.0
        for k in 1..<columns { index += x[k] * b[k - 1] }
        return [-.infinity] + b[(columns - 1)..<(columns + count - 2)].map { $0 - index } + [.infinity]
    }

    /// P(y below the limit), averaged over the groups, and its derivatives.
    private func averages(_ link: BinaryLink, _ sigma: Double,
                          _ limits: [Double]) -> [(mean: Double, slope: Double, bend: Double, third: Double, fourth: Double)] {
        limits.map { $0.isFinite ? SingleResponse.averaged(link, sigma: sigma).derivatives($0) : ($0 > 0 ? 1 : 0, 0, 0, 0, 0) }
    }

    /// Slope of each category's probability in design column `j`, and its derivative in
    /// every parameter.
    func slopes(_ x: [Double], _ b: [Double], column j: Int) -> (value: [Double], jacobian: [[Double]]) {
        var jacobian = [[Double]](repeating: [Double](repeating: 0, count: b.count), count: count)
        if family == .multinomialProbit {
            let c = count - 1, choice = choice(x, b), effect = (0..<c).map { b[$0 * columns + j] }
            for a in 0..<count {
                for e in 0..<c {
                    let bend = (0..<c).reduce(0) { $0 + choice.second[(a * c + e) * c + $1] * effect[$1] }
                    for k in 0..<columns { jacobian[a][e * columns + k] = bend * x[k] }
                    jacobian[a][e * columns + j] += choice.first[a * c + e]
                }
            }
            return ((0..<count).map { a in (0..<c).reduce(0) { $0 + choice.first[a * c + $1] * effect[$1] } }, jacobian)
        }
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
        if let spread, case let row = spread.row({ x[$0] }) {
            let at = averages(link, row.deviation, limits), first = b.count - row.weights.count
            // The deviation of the index between groups changes too if the variable has a random slope.
            let growth = spread.growth(row, column: j), g = growth?.value ?? 0
            for c in 0..<count {
                let high = at[c + 1], low = at[c]
                /// The derivative of `value` in the upper and in the lower limit.
                let above = g * high.third - slope * high.bend, below = g * low.third - slope * low.bend
                value[c] = (low.slope - high.slope) * slope + g * (high.bend - low.bend)
                for k in 1..<columns { jacobian[c][k - 1] = (below - above) * x[k] }
                jacobian[c][j - 1] += low.slope - high.slope
                if c < count - 1 { jacobian[c][columns - 1 + c] = above }
                if c > 0 { jacobian[c][columns - 2 + c] = -below }
                for (e, weight) in row.weights.enumerated() {
                    jacobian[c][first + e] = weight * ((low.third - high.third) * slope + g * (high.fourth - low.fourth))
                        + (growth?.byEntry[e] ?? 0) * (high.bend - low.bend)
                }
            }
            return (value, jacobian)
        }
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
