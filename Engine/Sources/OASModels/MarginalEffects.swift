import Foundation
import OASCore
import OASData

/// How a single index becomes the expected outcome.
enum SingleResponse {
    case binary(BinaryLink), exponential
    /// Linear regression.
    case identity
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
        case .identity: index
        case .averaged, .averagedExponential: derivatives(index).mean
        }
    }

    /// The mean and its derivatives in the index, with the third and fourth only where random effects need them.
    func derivatives(_ index: Double) -> (mean: Double, slope: Double, bend: Double, third: Double, fourth: Double) {
        switch self {
        case .binary, .exponential, .identity: return (mean(index), slope(index), bend(index), 0, 0)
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
        case .identity: 1
        case .averaged, .averagedExponential: derivatives(index).slope
        }
    }
    func bend(_ index: Double) -> Double {
        switch self {
        case .binary(let link): link.densitySlope(index)
        case .exponential: exp(index)
        case .identity: 0
        case .averaged, .averagedExponential: derivatives(index).bend
        }
    }
    func third(_ index: Double) -> Double {
        switch self {
        case .binary(.logit):
            let density = BinaryLink.logit.density(index)
            return density * (1 - 6 * density)
        case .binary(.probit): return (index * index - 1) * Distributions.normalDensity(index)
        case .exponential: return exp(index)
        case .identity: return 0
        case .averaged, .averagedExponential: return derivatives(index).third
        }
    }
}

extension FittedModel {
    /// Average marginal effects with delta-method standard errors: the mean slope for a numeric variable, and for a category the
    /// mean change in the expected outcome when every row moves from the reference to that category. For a product it is the change
    /// of one variable's effect with the other. Docs/Maths.md, (258) to (263).
    static func marginalEffects(_ design: Design, _ response: SingleResponse, _ b: [Double], _ v: Matrix, _ index: [Double],
                                residualDF: Int? = nil, without left: Set<DataColumn.ID> = []) -> [Estimate] {
        let x = design.x, width = x.columns, n = Double(index.count), products = design.products, unsupported = design.unsupportedColumns
        // Each column of a product with the two columns it multiplies.
        let pairs = products.flatMap { p in p.columns.map { (column: $0, factors: p.factors(of: $0)) } }

        /// `numbers` are the columns to take the derivative in, and `categories` the columns to compare with the reference.
        func average(numbers: [Int], categories: [(columns: Range<Int>, column: Int)]) -> (value: Double, standardError: Double) {
            var total = 0.0, jacobian = [Double](repeating: 0, count: width)
            var row = jacobian
            // The derivatives of the row in each number, and in both.
            var changes = numbers.map { _ in jacobian }
            for (k, j) in numbers.enumerated() { changes[k][j] = 1 }
            let both = numbers.count == 2 ? pairs.first { Set([$0.factors.first, $0.factors.second]) == Set(numbers) }?.column : nil
            for i in index.indices {
                for state in 0..<(1 << categories.count) {
                    for k in 0..<width { row[k] = x[i, k] }
                    var sign = 1.0, eta = index[i]
                    if !categories.isEmpty {
                        for (c, category) in categories.enumerated() {
                            let isMoved = state >> c & 1 == 1
                            if !isMoved { sign = -sign }
                            for k in category.columns { row[k] = isMoved && k == category.column ? 1 : 0 }
                        }
                        design.setProducts(&row)
                        for k in 0..<width { eta += (row[k] - x[i, k]) * b[k] }
                    }
                    for (k, j) in numbers.enumerated() {
                        for pair in pairs {
                            if pair.factors.first == j { changes[k][pair.column] = row[pair.factors.second] }
                            if pair.factors.second == j { changes[k][pair.column] = row[pair.factors.first] }
                        }
                    }
                    func slope(_ k: Int) -> Double { (0..<width).reduce(0) { $0 + changes[k][$1] * b[$1] } }
                    switch numbers.count {
                    case 0:
                        total += sign * response.mean(eta)
                        let weight = sign * response.slope(eta)
                        for k in 0..<width { jacobian[k] += weight * row[k] }
                    case 1:
                        let own = slope(0), first = sign * response.slope(eta), second = sign * response.bend(eta) * own
                        total += first * own
                        for k in 0..<width { jacobian[k] += second * row[k] + first * changes[0][k] }
                    default:
                        let d = slope(0), e = slope(1), joint = both.map { b[$0] } ?? 0
                        let first = response.slope(eta), second = response.bend(eta), third = response.third(eta)
                        total += first * joint + second * d * e
                        for k in 0..<width {
                            jacobian[k] += (second * joint + third * d * e) * row[k] + second * (e * changes[0][k] + d * changes[1][k])
                        }
                        if let both { jacobian[both] += first }
                    }
                }
            }
            return (total / n, quadraticForm(jacobian.map { $0 / n }, v).squareRoot())
        }

        typealias Effect = (column: Int, term: Design.Term?, product: Design.Product?)
        let effects: [Effect] = design.terms.filter { !left.contains($0.id) }.flatMap { t in t.columns.map { ($0, t, nil) } } + products.flatMap { p in p.columns.map { ($0, nil, p) } }
        return Parallel.map(effects.count, cost: index.count * width) { k in
            let (column, term, product) = effects[k]
            let parts = term.map { [($0, column)] } ?? product.map { p in
                let factors = p.factors(of: column)
                return [(p.first, factors.first), (p.second, factors.second)]
            }!
            let result = average(numbers: parts.filter(\.0.isNumeric).map(\.1), categories: parts.filter { !$0.0.isNumeric }.map { ($0.0.columns, $0.1) })
            return estimate(id: column, term: term, product: product, column: column, value: result.value,
                            standardError: unsupported.contains(column) ? .nan : result.standardError, residualDF: residualDF)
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

/// The expected count of a zero-inflated model, (1−π)·exp(first), and its derivatives. With random effects of groups it is averaged
/// over new groups; Docs/Maths.md, (156) to (159) and (174) to (177).
struct InflatedMean {
    /// The random effects of each part, nil in a part without any.
    struct Spread {
        let counts: RandomSpread?, zeros: RandomSpread?
        /// How many parameters they have.
        let count: Int

        init(_ design: Design, _ p: [Double]) {
            guard let random = design.random, let start = random.zeroStart else { (counts, zeros, count) = (nil, nil, 0); return }
            let first = random.columns.filter { !random.isInZeros($0) }, second = random.columns.filter(random.isInZeros).map { $0 - start }
            let ofCounts = RandomCovariance(size: first.count, isCorrelated: random.isCorrelated)
            let ofZeros = RandomCovariance(size: second.count, isCorrelated: random.isCorrelated)
            counts = first.isEmpty ? nil : RandomSpread(columns: first, ofCounts, p.dropLast(ofZeros.entries.count))
            zeros = second.isEmpty ? nil : RandomSpread(columns: second, ofZeros, p)
            count = ofCounts.entries.count + ofZeros.entries.count
        }

        struct Row { let counts: RandomSpread.Row?, zeros: RandomSpread.Row? }

        /// `x` and `z` give the row's values in the columns of the two design matrices.
        func row(_ x: (Int) -> Double, _ z: (Int) -> Double) -> Row { Row(counts: counts?.row(x), zeros: zeros?.row(z)) }
        func row(_ design: Design, _ i: Int) -> Row { row({ design.x[i, $0] }, { design.second!.x[i, $0] }) }

        /// The average chance of an extra zero.
        func extraZero(_ index: Double, _ row: Row) -> Double {
            row.zeros.map { SingleResponse.averaged(.logit, sigma: $0.deviation).derivatives(index).mean } ?? BinaryLink.logit.probability(index)
        }
    }

    let value: Double
    /// Its first four derivatives in the second index. Those above the second are only known with random effects there.
    let bySecond: Double, bySecondTwice: Double, bySecondThrice: Double, bySecondFourTimes: Double
    /// Its changes with the entries of Γ.
    let byEntry: [Double]

    init(_ first: Double, _ second: Double, _ row: Spread.Row) {
        let s = row.counts?.deviation ?? 0, mean = exp(first + s * s / 2)
        if let zeros = row.zeros {
            let m = SingleResponse.averaged(.logit, sigma: zeros.deviation).derivatives(second)
            value = mean * (1 - m.mean)
            (bySecond, bySecondTwice, bySecondThrice, bySecondFourTimes) = (-mean * m.slope, -mean * m.bend, -mean * m.third, -mean * m.fourth)
        } else {
            value = mean * BinaryLink.logit.probability(-second)
            bySecond = -mean * BinaryLink.logit.density(second)
            bySecondTwice = -mean * BinaryLink.logit.densitySlope(second)
            (bySecondThrice, bySecondFourTimes) = (0, 0)
        }
        let average = value, bend = bySecondTwice
        byEntry = (row.counts?.weights.map { $0 * average } ?? []) + (row.zeros?.weights.map { $0 * bend } ?? [])
    }
    // exp(first) is its own derivative, so those by the first index repeat the values above.
    var byFirst: Double { value }
}

extension FittedModel {
    /// Average marginal effects on the expected count of a zero-inflated model. A variable
    /// may act through the count, the chance of an extra zero, or both, and through its random slopes there.
    static func inflatedMarginalEffects(_ design: Design, _ p: [Double], _ v: Matrix,
                                        _ index: (first: [Double], second: [Double])) -> [Estimate] {
        let x = design.x, z = design.second!.x, k = x.columns, n = Double(x.rows)
        let main = design.terms, second = design.second!.terms, spread = InflatedMean.Spread(design, p), atSpread = p.count - spread.count
        // Averages over the groups take time, so they are computed side by side.
        let cost = spread.zeros == nil ? 10 : 1000
        let everywhere = Parallel.map(x.rows, cost: cost) { i -> (InflatedMean, InflatedMean.Spread.Row) in
            let row = spread.row(design, i)
            return (InflatedMean(index.first[i], index.second[i], row), row)
        }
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
                var effect = 0.0, jacobian = [Double](repeating: 0, count: p.count)
                func add(_ i: Int, _ first: Double, _ second: Double, skip: Bool) {
                    for a in 0..<k where !(skip && inMain?.columns.contains(a) == true) { jacobian[a] += first * x[i, a] }
                    for a in 0..<z.columns where !(skip && inSecond?.columns.contains(a) == true) { jacobian[k + a] += second * z[i, a] }
                }
                let changes = Parallel.map(term.isNumeric ? 0 : x.rows, cost: 2 * cost) { i -> (InflatedMean, InflatedMean) in
                    let first = index.first[i] - (inMain?.columns.reduce(0) { $0 + x[i, $1] * p[$1] } ?? 0)
                    let second = index.second[i] - (inSecond?.columns.reduce(0) { $0 + z[i, $1] * p[k + $1] } ?? 0)
                    /// The spreads change with the category too.
                    func row(_ on: Bool) -> InflatedMean.Spread.Row {
                        spread.row({ inMain?.columns.contains($0) == true ? (on && $0 == j ? 1 : 0) : x[i, $0] },
                                   { inSecond?.columns.contains($0) == true ? (on && $0 == m ? 1 : 0) : z[i, $0] })
                    }
                    return (InflatedMean(first, second, row(false)), InflatedMean(first + b, second + c, row(true)))
                }
                for i in 0..<x.rows {
                    if term.isNumeric {
                        // (176) and (177)
                        let (e, row) = everywhere[i]
                        let ofCounts = j.flatMap { j in row.counts.flatMap { spread.counts!.growth($0, column: j) } }
                        let ofZeros = m.flatMap { m in row.zeros.flatMap { spread.zeros!.growth($0, column: m) } }
                        let first = b + (ofCounts?.value ?? 0), kappa = ofZeros?.value ?? 0
                        let own = e.value * first + e.bySecond * c + e.bySecondTwice * kappa
                        effect += own
                        add(i, own, e.bySecond * first + e.bySecondTwice * c + e.bySecondThrice * kappa, skip: false)
                        if let j { jacobian[j] += e.byFirst }
                        if let m { jacobian[k + m] += e.bySecond }
                        let twice = e.bySecondTwice * first + e.bySecondThrice * c + e.bySecondFourTimes * kappa
                        let weights = row.counts?.weights ?? []
                        for (d, weight) in weights.enumerated() { jacobian[atSpread + d] += own * weight + e.value * (ofCounts?.byEntry[d] ?? 0) }
                        for (d, weight) in (row.zeros?.weights ?? []).enumerated() {
                            jacobian[atSpread + weights.count + d] += twice * weight + e.bySecondTwice * (ofZeros?.byEntry[d] ?? 0)
                        }
                    } else {
                        let (before, after) = changes[i]
                        effect += after.value - before.value
                        add(i, after.byFirst - before.byFirst, after.bySecond - before.bySecond, skip: true)
                        if let j { jacobian[j] += after.byFirst }
                        if let m { jacobian[k + m] += after.bySecond }
                        for d in after.byEntry.indices { jacobian[atSpread + d] += after.byEntry[d] - before.byEntry[d] }
                    }
                }
                id += 1
                return estimate(id: id, term: term, column: term.columns.lowerBound + level, value: effect / n,
                                standardError: quadraticForm(jacobian.map { $0 / n }, v).squareRoot(), residualDF: nil)
            }
        }
    }
}
