import Foundation
import OASCore

/// How a single index becomes the expected outcome.
enum SingleResponse {
    case binary(BinaryLink), exponential
    /// Averaged over groups between which the index is normal with this standard deviation.
    case averaged(BinaryLink, sigma: Double), averagedExponential(sigma: Double)

    /// `sigma` is the row's standard deviation between groups, if the model has random effects.
    init?(_ family: ModelFamily, sigma: Double? = nil) {
        if let link = BinaryLink(family), family.isBinary { self = sigma.map { .averaged(link, sigma: $0) } ?? .binary(link) }
        else if family.isCount, !family.isZeroInflated { self = sigma.map { .averagedExponential(sigma: $0) } ?? .exponential }
        else { return nil }
    }

    func mean(_ index: Double) -> Double {
        switch self {
        case .binary(let link): link.probability(index)
        case .exponential: exp(index)
        case .averaged, .averagedExponential: derivatives(index).mean
        }
    }

    /// The mean and its derivatives in the index, with the third and fourth only where random effects need them.
    func derivatives(_ index: Double) -> (mean: Double, slope: Double, bend: Double, third: Double, fourth: Double) {
        switch self {
        case .binary, .exponential: return (mean(index), slope(index), bend(index), 0, 0)
        case .averagedExponential(let sigma):
            // The average is its own derivative; (37).
            let mean = exp(index + sigma * sigma / 2)
            return (mean, mean, mean, mean, mean)
        case .averaged(.probit, let sigma):
            // Φ(aη) with a = 1/√(1 + σ²); Docs/Maths.md, (17).
            let a = 1 / (1 + sigma * sigma).squareRoot(), z = a * index, density = a * Distributions.normalDensity(z)
            return (Distributions.normalCDF(z), density, -a * z * density, a * a * (z * z - 1) * density,
                    a * a * a * (3 * z - z * z * z) * density)
        case .averaged(.logit, let sigma):
            // Trapezoidal rule, halving the step until the sums settle. (17) and (18)
            var step = min(1, 1 / sigma), last = [Double](), sums = [0.0, 0, 0, 0, 0]
            func add(_ v: Double) {
                let w = Distributions.normalDensity(v), z = index + sigma * v
                let p = BinaryLink.logit.probability(z), f = BinaryLink.logit.density(z), bend = BinaryLink.logit.densitySlope(z)
                sums[0] += w * p
                sums[1] += w * f
                sums[2] += w * bend
                sums[3] += w * f * (1 - 6 * f)
                sums[4] += w * bend * (1 - 12 * f)
            }
            var count = Int((9 / step).rounded(.up))
            for k in -count...count { add(Double(k) * step) }
            for _ in 0..<12 {
                last = sums.map { $0 * step }
                for k in -count..<count { add((Double(k) + 0.5) * step) }
                step /= 2
                count *= 2
                if zip(sums, last).allSatisfy({ abs($0 * step - $1) <= 1e-8 }) { break }
            }
            return (sums[0] * step, sums[1] * step, sums[2] * step, sums[3] * step, sums[4] * step)
        }
    }
    func slope(_ index: Double) -> Double {
        switch self {
        case .binary(let link): link.density(index)
        case .exponential: exp(index)
        case .averaged, .averagedExponential: derivatives(index).slope
        }
    }
    func bend(_ index: Double) -> Double {
        switch self {
        case .binary(let link): link.densitySlope(index)
        case .exponential: exp(index)
        case .averaged, .averagedExponential: derivatives(index).bend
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

extension FittedModel {
    /// The same, averaged over groups with random effects. The index of row i is normal between groups with the
    /// mean `index[i]` and a deviation of its own; Docs/Maths.md, (57) to (61). The overdispersion, which comes
    /// between the coefficients and the entries of Γ, does not change the average.
    static func marginalEffects(_ design: Design, _ family: ModelFamily, _ spread: RandomSpread, _ b: [Double],
                                _ v: Matrix, _ index: [Double]) -> [Estimate] {
        let x = design.x, first = b.count - spread.covariance.entries.count
        return design.terms.flatMap { term in
            term.columns.map { j in
                let rows = Parallel.map(index.count, cost: 1000) { i -> (effect: Double, slope: Double, own: Double, byEntry: [Double]) in
                    func at(_ index: Double, _ row: RandomSpread.Row) -> (mean: Double, slope: Double, bend: Double, third: Double, fourth: Double) {
                        SingleResponse(family, sigma: row.deviation)!.derivatives(index)
                    }
                    guard term.isNumeric else {
                        // From the reference to this category: both the index and the deviation change.
                        let base = index[i] - term.columns.reduce(0) { $0 + x[i, $1] * b[$1] }
                        let before = spread.row { term.columns.contains($0) ? 0 : x[i, $0] }
                        let after = spread.row { $0 == j ? 1 : term.columns.contains($0) ? 0 : x[i, $0] }
                        let low = at(base, before), high = at(base + b[j], after)
                        return (high.mean - low.mean, high.slope - low.slope, high.slope,
                                zip(after.weights, before.weights).map { high.bend * $0 - low.bend * $1 })
                    }
                    let row = spread.row { x[i, $0] }, d = at(index[i], row), growth = spread.growth(row, column: j)
                    let g = growth?.value ?? 0
                    let byEntry = row.weights.enumerated().map { e, weight in
                        (b[j] * d.third + g * d.fourth) * weight + d.bend * (growth?.byEntry[e] ?? 0)
                    }
                    return (b[j] * d.slope + g * d.bend, b[j] * d.bend + g * d.third, d.slope, byEntry)
                }
                var effect = 0.0, jacobian = [Double](repeating: 0, count: b.count)
                for (i, row) in rows.enumerated() {
                    effect += row.effect
                    for k in 0..<x.columns where term.isNumeric || !term.columns.contains(k) { jacobian[k] += row.slope * x[i, k] }
                    jacobian[j] += row.own
                    for (e, value) in row.byEntry.enumerated() { jacobian[first + e] += value }
                }
                let n = Double(index.count)
                return estimate(id: j, term: term, column: j, value: effect / n,
                                standardError: quadraticForm(jacobian.map { $0 / n }, v).squareRoot(), residualDF: nil)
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
