import Foundation
import OASCore

/// How a single index becomes the expected outcome.
enum SingleResponse {
    case binary(BinaryLink), exponential

    init?(_ family: ModelFamily) {
        if family.isBinary { self = .binary(BinaryLink(family)!) }
        else if family.isCount, !family.isZeroInflated { self = .exponential }
        else { return nil }
    }

    func mean(_ index: Double) -> Double {
        switch self {
        case .binary(let link): link.probability(index)
        case .exponential: exp(index)
        }
    }
    func slope(_ index: Double) -> Double {
        switch self {
        case .binary(let link): link.density(index)
        case .exponential: exp(index)
        }
    }
    func bend(_ index: Double) -> Double {
        switch self {
        case .binary(let link): link.densitySlope(index)
        case .exponential: exp(index)
        }
    }
}

extension FittedModel {
    /// Average marginal effects with delta-method standard errors: the mean slope for a
    /// numeric variable, and for a category the mean change in the expected outcome when
    /// every row moves from the reference to that category.
    static func marginalEffects(_ design: Design, _ response: SingleResponse, _ b: [Double],
                                _ v: Matrix, _ index: [Double]) -> [Estimate] {
        let n = index.count, x = design.x
        return design.terms.flatMap { term in
            term.columns.map { j in
                var effect = 0.0
                var jacobian = [Double](repeating: 0, count: x.columns)
                if term.isNumeric {
                    for i in 0..<n {
                        let slope = response.slope(index[i]), bend = response.bend(index[i])
                        effect += slope * b[j]
                        for k in jacobian.indices { jacobian[k] += bend * x[i, k] * b[j] }
                        jacobian[j] += slope
                    }
                } else {
                    for i in 0..<n {
                        let base = index[i] - term.columns.reduce(0) { $0 + x[i, $1] * b[$1] }
                        let moved = base + b[j]
                        effect += response.mean(moved) - response.mean(base)
                        let after = response.slope(moved), before = response.slope(base)
                        for k in jacobian.indices where !term.columns.contains(k) {
                            jacobian[k] += (after - before) * x[i, k]
                        }
                        jacobian[j] += after
                    }
                }
                let se = quadraticForm(jacobian.map { $0 / Double(n) }, v).squareRoot()
                return estimate(id: j, term: term, column: j, value: effect / Double(n),
                                standardError: se, residualDF: nil)
            }
        }
    }
}

/// The expected count of a zero-inflated model, (1−π)·exp(first), and its derivatives.
private struct InflatedMean {
    let value: Double, bySecond: Double, bySecondTwice: Double

    init(_ first: Double, _ second: Double) {
        let mean = exp(first), slope = BinaryLink.logit.density(second)
        value = mean * BinaryLink.logit.probability(-second)
        bySecond = -mean * slope
        bySecondTwice = -mean * BinaryLink.logit.densitySlope(second)
    }
    // exp(first) is its own derivative, so those by the first index repeat the values above.
    var byFirst: Double { value }
}

extension FittedModel {
    /// Average marginal effects on the expected count of a zero-inflated model. A variable
    /// may act through the count, the chance of an extra zero, or both.
    static func inflatedMarginalEffects(_ design: Design, _ p: [Double], _ v: Matrix,
                                        _ index: (first: [Double], second: [Double])) -> [Estimate] {
        let x = design.x, z = design.second!.x, k = x.columns, n = Double(x.rows)
        let main = design.terms, second = design.second!.terms
        let terms = main.map { t in (t, Optional(t), second.first { $0.id == t.id }) }
            + second.filter { t in !main.contains { $0.id == t.id } }.map { ($0, nil, Optional($0)) }
        var id = 0
        return terms.flatMap { term, inMain, inSecond in
            // The matrix column of each level in either part; levels can sit at different places
            // only if the two parts use different references.
            (0..<term.columns.count).map { level in
                let j = inMain.map { $0.columns.lowerBound + level }
                let m = inSecond.map { $0.columns.lowerBound + level }
                let b = j.map { p[$0] } ?? 0, c = m.map { p[k + $0] } ?? 0
                var effect = 0.0, jacobian = [Double](repeating: 0, count: k + z.columns)
                func add(_ i: Int, _ first: Double, _ second: Double, skip: Bool) {
                    for a in 0..<k where !(skip && inMain?.columns.contains(a) == true) { jacobian[a] += first * x[i, a] }
                    for a in 0..<z.columns where !(skip && inSecond?.columns.contains(a) == true) { jacobian[k + a] += second * z[i, a] }
                }
                for i in 0..<x.rows {
                    if term.isNumeric {
                        let e = InflatedMean(index.first[i], index.second[i])
                        effect += e.byFirst * b + e.bySecond * c
                        add(i, e.byFirst * b + e.bySecond * c, e.bySecond * b + e.bySecondTwice * c, skip: false)
                        if let j { jacobian[j] += e.byFirst }
                        if let m { jacobian[k + m] += e.bySecond }
                    } else {
                        let first = index.first[i] - (inMain?.columns.reduce(0) { $0 + x[i, $1] * p[$1] } ?? 0)
                        let second = index.second[i] - (inSecond?.columns.reduce(0) { $0 + z[i, $1] * p[k + $1] } ?? 0)
                        let before = InflatedMean(first, second), after = InflatedMean(first + b, second + c)
                        effect += after.value - before.value
                        add(i, after.byFirst - before.byFirst, after.bySecond - before.bySecond, skip: true)
                        if let j { jacobian[j] += after.byFirst }
                        if let m { jacobian[k + m] += after.bySecond }
                    }
                }
                id += 1
                return estimate(id: id, term: term, column: term.columns.lowerBound + level, value: effect / n,
                                standardError: quadraticForm(jacobian.map { $0 / n }, v).squareRoot(), residualDF: nil)
            }
        }
    }
}
