import Foundation
import OASCore

/// Numbers that a loop over many points adds to, without the checks of an array.
private final class Sums {
    let values: UnsafeMutablePointer<Double>, count: Int

    init(_ count: Int, _ value: Double = 0) {
        self.count = count
        values = .allocate(capacity: max(1, count))
        values.initialize(repeating: value, count: count)
    }
    deinit { values.deallocate() }
    var array: [Double] { Array(UnsafeBufferPointer(start: values, count: count)) }
}

/// Probabilities and marginal effects of the multinomial model averaged over new groups. Docs/Maths.md, (134), with the derivatives (118) to (120).
struct GroupAverages {
    private let parameters: [Double], random: RandomStructure, spread: RandomSpread
    private let width: Int, equations: Int, isProbit: Bool
    /// The category of each random effect, counted from 0 without the base, and its column of the design matrix.
    private let categoryOf: [Int], variableOf: [Int]
    private var size: Int { categoryOf.count }

    init(_ design: Design, _ p: [Double], isProbit: Bool) {
        let random = design.random!
        self.random = random
        parameters = p
        spread = RandomSpread(random, p)
        width = design.x.columns
        equations = design.equations
        self.isProbit = isProbit
        categoryOf = random.columns.map { $0 / design.x.columns }
        variableOf = random.columns.map { $0 % design.x.columns }
    }

    /// Averages for one row: of each probability and, for some variables, of its slope, each with the derivatives in all parameters.
    struct Average {
        var values: [Double], gradients: [[Double]] = [], slopes: [[Double]] = [], slopeGradients: [[[Double]]] = []
    }

    /// Calls `body` with every point of the grid and its weight. The points fill a ball.
    private func walk(_ step: Double, _ body: (UnsafePointer<Double>, Double) -> Void) {
        let d = size, scale = pow(step / (2 * Double.pi).squareRoot(), Double(d))
        var v = [Double](repeating: 0, count: d)
        v.withUnsafeMutableBufferPointer { v in
            func fill(_ k: Int, _ used: Double) {
                let most = Int((max(0, 50 - used)).squareRoot() / step)
                for a in -most...most {
                    v[k] = Double(a) * step
                    let all = used + v[k] * v[k]
                    if k + 1 < d { fill(k + 1, all) } else { body(UnsafePointer(v.baseAddress!), scale * exp(-all / 2)) }
                }
            }
            fill(0, 0)
        }
    }

    /// `x` is a row of the design matrix, `variables` are columns of it.
    func average(_ x: [Double], slopesIn variables: [Int] = [], needsDerivatives: Bool = true) -> Average {
        let d = size, c = equations, count = c + 1
        let middle = (0..<c).map { e in (0..<width).reduce(0) { $0 + x[$1] * parameters[e * width + $1] } }
        var loads = [Double](repeating: 0, count: c * d)
        for k in 0..<d { for m in 0..<d { loads[categoryOf[k] * d + m] += spread.factor[k][m] * x[variableOf[k]] } }
        // (131) with K = I. The place after the last stands for the base.
        var widest = 1.0
        for e in 0..<c {
            for f in (e + 1)..<(c + 1) {
                let gap = (0..<d).reduce(0.0) { sum, m in
                    let part = loads[e * d + m] - (f < c ? loads[f * d + m] : 0)
                    return sum + part * part
                }
                widest = max(widest, gap.squareRoot())
            }
        }
        let shares = Sums(count), p = shares.values, choice = isProbit ? ProbitChoice(equations: c) : nil
        /// Fills `p` with the probabilities, the base first.
        func setShares(_ v: UnsafePointer<Double>, needsDerivatives: Bool = false) {
            for e in 0..<c {
                var index = middle[e]
                for m in 0..<d { index += loads[e * d + m] * v[m] }
                p[e + 1] = index
            }
            if let choice {
                choice.setShares(p + 1, needsDerivatives: needsDerivatives)
                for a in 0..<count { p[a] = choice.shares[a] }
                return
            }
            p[0] = exp(-MultinomialGroupsLikelihood.setProbabilities(p + 1, c))
        }
        func values(_ step: Double) -> [Double] {
            let sums = Sums(count), total = sums.values
            walk(step) { v, weight in
                setShares(v)
                for a in 0..<count { total[a] += weight * p[a] }
            }
            return sums.array
        }
        var step = 1.8 / widest, last = values(step)
        for _ in 0..<8 {
            step /= 2
            let next = values(step), isSettled = zip(next, last).allSatisfy { abs($0 - $1) <= 1e-8 }
            last = next
            if isSettled { break }
        }
        var result = Average(values: last)
        guard needsDerivatives else { return result }

        // Averages by pairs of a category and a factor, where the factors are 1 and the entries of v.
        let f = d + 1, slots = c * f
        let firstSums = Sums(count * slots), slopeSums = Sums(variables.count * count), secondSums = Sums(variables.count * count * slots)
        let betas = Sums(count), ones = Sums(f, 1)
        let first = firstSums.values, slopes = slopeSums.values, second = secondSums.values, beta = betas.values, factors = ones.values
        /// How the coefficient of each variable depends on v.
        let moves = variables.map { j -> [Double] in
            var own = [Double](repeating: 0, count: c * d)
            for k in 0..<d where variableOf[k] == j { for m in 0..<d { own[categoryOf[k] * d + m] += spread.factor[k][m] } }
            return own
        }
        walk(step) { v, weight in
            setShares(v, needsDerivatives: true)
            for m in 0..<d { factors[m + 1] = v[m] }
            for a in 0..<count {
                for e in 0..<c {
                    let own = choice.map { $0.first[a * c + e] } ?? p[a] * ((a == e + 1 ? 1 : 0) - p[e + 1]), part = weight * own, at = first + (a * c + e) * f
                    for m in 0..<f { at[m] += part * factors[m] }
                }
            }
            for (q, j) in variables.enumerated() {
                var mean = 0.0
                for e in 0..<c {
                    var own = parameters[e * width + j]
                    for m in 0..<d { own += moves[q][e * d + m] * v[m] }
                    beta[e + 1] = own
                    mean += p[e + 1] * own
                }
                if let choice {
                    for a in 0..<count {
                        for e in 0..<c {
                            slopes[q * count + a] += weight * choice.first[a * c + e] * beta[e + 1]
                            var bend = 0.0
                            for m in 0..<c { bend += choice.second[(a * c + e) * c + m] * beta[m + 1] }
                            let at = second + ((q * count + a) * c + e) * f
                            for m in 0..<f { at[m] += weight * bend * factors[m] }
                        }
                    }
                    continue
                }
                for a in 0..<count {
                    slopes[q * count + a] += weight * p[a] * (beta[a] - mean)
                    for e in 0..<c {
                        let part = ((a == e + 1 ? 1 : 0) - p[e + 1]) * (beta[a] - mean) - p[e + 1] * (beta[e + 1] - mean)
                        let scaled = weight * p[a] * part, at = second + ((q * count + a) * c + e) * f
                        for m in 0..<f { at[m] += scaled * factors[m] }
                    }
                }
            }
        }
        let entries = spread.covariance.entries
        let inner = entries.map { $0.row == $0.column ? spread.factor[$0.row][$0.row] : 1 }
        /// From pairs of a category and a factor to the parameters.
        func gradient(_ sums: UnsafePointer<Double>) -> [Double] {
            (0..<c).flatMap { e in x.map { $0 * sums[e * f] } } + entries.enumerated().map { e, entry in
                inner[e] * x[variableOf[entry.row]] * sums[categoryOf[entry.row] * f + entry.column + 1]
            }
        }
        result.gradients = (0..<count).map { gradient(first + $0 * slots) }
        result.slopes = variables.indices.map { q in (0..<count).map { slopes[q * count + $0] } }
        result.slopeGradients = variables.enumerated().map { q, j in
            (0..<count).map { a in
                var own = gradient(second + (q * count + a) * slots)
                // The parameters of the coefficients of the variable itself.
                for e in 0..<c { own[e * width + j] += first[(a * c + e) * f] }
                for (e, entry) in entries.enumerated() where variableOf[entry.row] == j {
                    own[c * width + e] += inner[e] * first[(a * c + categoryOf[entry.row]) * f + entry.column + 1]
                }
                return own
            }
        }
        // The numbers above must last until here.
        return withExtendedLifetime([shares, firstSums, slopeSums, secondSums, betas, ones]) { result }
    }

    private var cost: Int { [100, 3000, 60000][size - 1] * equations * (isProbit ? 100 : 1) }

    /// The different rows, how often each occurs, and the place of every row among them.
    private func differentRows(_ x: Matrix, changing: (inout [Double]) -> Void = { _ in }) -> (rows: [[Double]], counts: [Int], places: [Int]) {
        var known: [[Double]: Int] = [:], rows: [[Double]] = [], counts: [Int] = []
        let places = (0..<x.rows).map { i -> Int in
            var row = (0..<x.columns).map { x[i, $0] }
            changing(&row)
            if let place = known[row] {
                counts[place] += 1
                return place
            }
            known[row] = rows.count
            rows.append(row)
            counts.append(1)
            return rows.count - 1
        }
        return (rows, counts, places)
    }

    /// One list for each category.
    func fitted(_ design: Design) -> [[Double]] {
        let (rows, _, places) = differentRows(design.x)
        let shares = Parallel.map(rows.count, cost: cost) { average(rows[$0], needsDerivatives: false).values }
        return (0...equations).map { a in places.map { shares[$0][a] } }
    }

    func marginalEffects(_ design: Design, _ v: Matrix, isCancelled: () -> Bool) throws -> [Estimate] {
        let count = equations + 1, n = Double(design.x.rows)
        func estimates(_ term: Design.Term, _ column: Int, _ effects: [Double], _ gradients: [[Double]]) -> [Estimate] {
            (0..<count).map { a in
                FittedModel.estimate(id: column * count + a, category: design.categories[a], term: term, column: column, value: effects[a] / n,
                                     standardError: quadraticForm(gradients[a].map { $0 / n }, v).squareRoot(), residualDF: nil)
            }
        }
        /// Sums over the rows, each with its number.
        func sums(_ parts: [(Double, [Double], [[Double]])]) -> (effects: [Double], gradients: [[Double]]) {
            var effects = [Double](repeating: 0, count: count), gradients = [[Double]](repeating: [Double](repeating: 0, count: parameters.count), count: count)
            for (times, own, slopes) in parts {
                for a in 0..<count {
                    effects[a] += times * own[a]
                    for k in parameters.indices { gradients[a][k] += times * slopes[a][k] }
                }
            }
            return (effects, gradients)
        }
        // The slopes in all numeric variables come from the same points.
        let numeric = design.terms.filter(\.isNumeric).map(\.columns.lowerBound), different = differentRows(design.x)
        if isCancelled() { throw CancellationError() }
        let slopes = numeric.isEmpty ? [] : Parallel.map(different.rows.count, cost: 4 * cost) { average(different.rows[$0], slopesIn: numeric) }
        return try design.terms.flatMap { term in
            try term.columns.flatMap { column -> [Estimate] in
                if isCancelled() { throw CancellationError() }
                if let q = numeric.firstIndex(of: column) {
                    let total = sums(slopes.enumerated().map { (Double(different.counts[$0]), $1.slopes[q], $1.slopeGradients[q]) })
                    return estimates(term, column, total.effects, total.gradients)
                }
                // From the reference to this category.
                let (rows, counts, _) = differentRows(design.x) { row in for k in term.columns { row[k] = 0 } }
                let parts = Parallel.map(rows.count, cost: 6 * cost) { i -> (Double, [Double], [[Double]]) in
                    var row = rows[i]
                    let before = average(row)
                    row[column] = 1
                    let after = average(row)
                    return (Double(counts[i]), zip(after.values, before.values).map(-), zip(after.gradients, before.gradients).map { zip($0, $1).map(-) })
                }
                let total = sums(parts)
                return estimates(term, column, total.effects, total.gradients)
            }
        }
    }

    func predict(_ x: [Double], _ covariance: Matrix, _ design: Design) -> Prediction {
        let average = average(x), z = Distributions.normalQuantile(0.975)
        var result = Prediction(value: .nan, lower: .nan, upper: .nan, observation: nil)
        result.categories = design.categories.indices.map { a in
            let margin = z * quadraticForm(average.gradients[a], covariance).squareRoot()
            return .init(category: design.categories[a], value: average.values[a], lower: average.values[a] - margin, upper: average.values[a] + margin)
        }
        return result
    }
}

extension Estimator {
    /// The random effects of a multinomial model, each with its test and the expected values of the groups.
    func categoryEffects(_ random: RandomStructure, _ result: Result) -> [CategoryEffect] {
        let p = result.parameters, spread = RandomSpread(random, p), own = randomEffects(random, p), width = design.x.columns
        let first = p.count - random.covariance.entries.count, n = Double(design.x.rows)
        return random.columns.enumerated().map { k, place in
            let j = place % width, deviation = spread.deviation(k), category = place / width, column = design.x.column(j)
            var kept = random
            kept.columns.remove(at: k)
            let test = result.valuesByEffects[Set(kept.columns)].map {
                SignificanceTest(likelihoodRatio: 2 * (result.value - $0), others: random.covariance.entries.count - kept.covariance.entries.count - 1, effects: 1)
            }
            var share: CategoryEffect.Share?
            if j == 0, random.columns.count(where: { $0 / width == category }) == 1 {
                let middle = 2 * log(deviation.value) - (family == .multinomialProbit ? 0 : log(Double.pi * .pi / 3))
                let error = 2 * quadraticForm([Double](repeating: 0, count: first) + deviation.byEntry, result.covariance).squareRoot()
                let margin = Distributions.normalQuantile(0.975) * error
                func logistic(_ z: Double) -> Double { 1 / (1 + exp(-z)) }
                share = .init(value: logistic(middle), lower: logistic(middle - margin), upper: logistic(middle + margin))
            }
            return CategoryEffect(
                id: place, category: design.categories[category + 1], variable: j == 0 ? nil : design.label(j), name: design.effectName(place),
                mean: p[place], deviation: deviation.value, size: deviation.value * (column.reduce(0) { $0 + $1 * $1 } / n).squareRoot(),
                groups: j == 0 ? own[k] : own[k].map { GroupEffect(name: $0.name, rows: $0.rows, value: p[place] + $0.value) },
                test: test, intraclass: share)
        }
    }
}
