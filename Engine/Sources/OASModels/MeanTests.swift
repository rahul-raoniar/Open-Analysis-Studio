import Foundation
import OASCore
import OASData

/// The formulas of the hypothesis tests. Samples must hold finite values; the callers check their sizes.
enum Tests {
    typealias Row = TestResult.Row
    typealias Estimate = TestResult.Estimate

    static func needs(_ condition: Bool, _ message: String) throws { if !condition { throw TestProblem(message) } }
    static func check(_ samples: [Sample], least: Int = 2) throws {
        for s in samples where s.values.count < least { throw TestProblem("“\(s.name)” has \(s.values.count) values. This test needs at least \(least).") }
    }
    private static func normalReach(_ confidence: Double) -> Double { Distributions.normalQuantile(0.5 + confidence / 2) }
    private static func studentReach(_ confidence: Double, _ df: Double) -> Double { Distributions.studentTwoSidedQuantile(1 - confidence, df: df) }

    // MARK: Means

    /// The mean of one sample, or of the differences of pairs. With a known standard deviation this is the z test.
    static func oneMean(_ s: Sample, against m0: Double, known sigma: Double?, _ side: Alternative, _ confidence: Double, isPaired: Bool = false) throws -> TestResult {
        try check([s], least: sigma == nil ? 2 : 1)
        let sd = sigma ?? s.variance.squareRoot(), error = sd / s.n.squareRoot(), t = (s.mean - m0) / error, df = s.n - 1
        try needs(error > 0, "All values are the same, so the test cannot be calculated.")
        var r = TestResult()
        r.observations = s.values.count
        r.rows = [sigma == nil ? Row(symbol: "t", value: t, df: [df], p: Tail.student(t, df, side)) : Row(symbol: "z", value: t, p: Tail.normal(t, side))]
        let reach = (sigma == nil ? studentReach(confidence, df) : normalReach(confidence)) * error
        r.estimates = [Estimate(quantity: isPaired ? .meanDifference : .mean, value: s.mean, lower: s.mean - reach, upper: s.mean + reach), Estimate(quantity: .cohenD, value: (s.mean - m0) / sd)]
        r.groups = [s.summary]
        return r
    }

    static func welchDF(_ a: Sample, _ b: Sample) -> Double {
        let u = a.variance / a.n, v = b.variance / b.n
        return (u + v) * (u + v) / (u * u / (a.n - 1) + v * v / (b.n - 1))
    }

    enum Spread { case known(Double, Double), equal, unequal }
    static func twoMeans(_ a: Sample, _ b: Sample, difference d0: Double, _ spread: Spread, _ side: Alternative, _ confidence: Double) throws -> TestResult {
        if case .known = spread { try check([a, b], least: 1) } else { try check([a, b]) }
        let d = a.mean - b.mean, error: Double, df: Double?, sd: Double
        switch spread {
        case .known(let s, let t): (error, df, sd) = ((s * s / a.n + t * t / b.n).squareRoot(), nil, ((s * s + t * t) / 2).squareRoot())
        case .equal, .unequal:
            let pooled = (a.squares + b.squares) / (a.n + b.n - 2)
            sd = pooled.squareRoot()
            if case .equal = spread { (error, df) = ((pooled * (1 / a.n + 1 / b.n)).squareRoot(), a.n + b.n - 2) }
            else { (error, df) = ((a.variance / a.n + b.variance / b.n).squareRoot(), welchDF(a, b)) }
        }
        try needs(error > 0, "All values within each group are the same, so the test cannot be calculated.")
        let t = (d - d0) / error, reach = (df.map { studentReach(confidence, $0) } ?? normalReach(confidence)) * error
        var r = TestResult()
        r.observations = a.values.count + b.values.count
        r.rows = [df.map { Row(symbol: "t", value: t, df: [$0], p: Tail.student(t, $0, side)) } ?? Row(symbol: "z", value: t, p: Tail.normal(t, side))]
        r.estimates = [Estimate(quantity: .meanDifference, value: d, lower: d - reach, upper: d + reach), Estimate(quantity: .cohenD, value: d / sd)]
        r.groups = [a.summary, b.summary]
        return r
    }

    /// Two one-sided tests (Schuirmann, 1987): is the difference within ± margin?
    static func equivalence(_ a: Sample, _ b: Sample?, margin: Double, isPaired: Bool, against m0: Double = 0) throws -> TestResult {
        try needs(margin > 0, "Enter a margin above 0: the largest difference that would not matter.")
        func test(_ shift: Double, _ side: Alternative) throws -> TestResult {
            if let b { return try twoMeans(a, b, difference: shift, .unequal, side, 0.9) }
            return try oneMean(a, against: m0 + shift, known: nil, side, 0.9, isPaired: isPaired)
        }
        let low = try test(-margin, .greater), high = try test(margin, .less)
        var r = low
        var lower = low.rows[0], upper = high.rows[0]
        lower.term = "Above the lower margin"
        upper.term = "Below the upper margin"
        // The larger p-value is the answer, so its test comes first.
        r.rows = lower.p! >= upper.p! ? [lower, upper] : [upper, lower]
        r.estimates = [low.estimates[0]]
        r.notes = [.equivalence]
        return r
    }

    // MARK: Analysis of variance

    static func anova(_ s: [Sample], _ confidence: Double) throws -> TestResult {
        try check(s)
        let n = s.reduce(0) { $0 + $1.n }, k = Double(s.count), all = Sample(name: "", values: s.flatMap(\.values)), within = s.reduce(0) { $0 + $1.squares }
        let grand = all.mean, between = s.reduce(0) { $0 + $1.n * pow($1.mean - grand, 2) }, error = within / (n - k), f = between / (k - 1) / error
        try needs(within > 0, "All values within each group are the same, so the test cannot be calculated.")
        var r = TestResult()
        r.observations = Int(n)
        r.rows = [Row(term: "Between groups", symbol: "F", value: f, df: [k - 1, n - k], p: Distributions.fUpperP(f, df1: k - 1, df2: n - k), sumOfSquares: between)]
        r.estimates = [Estimate(quantity: .etaSquared, value: between / (between + within)), Estimate(quantity: .omegaSquared, value: max(0, (between - (k - 1) * error) / (between + within + error)))]
        r.groups = s.map(\.summary)
        r.method = .tukey
        // Tukey's test, with Kramer's extension to groups of different size.
        let reach = Distributions.studentizedRangeQuantile(1 - confidence, groups: s.count, df: n - k)
        r.comparisons = pairs(s.count).map { i, j in
            let d = s[i].mean - s[j].mean, e = (error / 2 * (1 / s[i].n + 1 / s[j].n)).squareRoot()
            return .init(first: s[i].name, second: s[j].name, difference: d, lower: d - reach * e, upper: d + reach * e, statistic: abs(d) / e,
                         p: Distributions.studentizedRangeUpperP(abs(d) / e, groups: s.count, df: n - k))
        }
        return r
    }

    /// Welch (1951), with the comparisons of Games & Howell (1976).
    static func welchAnova(_ s: [Sample], _ confidence: Double) throws -> TestResult {
        try check(s)
        try needs(s.allSatisfy { $0.variance > 0 }, "One group has only equal values, so the test cannot be calculated.")
        let k = Double(s.count), w = s.map { $0.n / $0.variance }, total = w.reduce(0, +), mean = zip(w, s).reduce(0) { $0 + $1.0 * $1.1.mean } / total
        let lack = zip(w, s).reduce(0) { $0 + pow(1 - $1.0 / total, 2) / ($1.1.n - 1) }
        let f = zip(w, s).reduce(0) { $0 + $1.0 * pow($1.1.mean - mean, 2) } / (k - 1) / (1 + 2 * (k - 2) / (k * k - 1) * lack), df = (k * k - 1) / (3 * lack)
        var r = TestResult()
        r.observations = s.reduce(0) { $0 + $1.values.count }
        r.rows = [Row(term: "Between groups", symbol: "F", value: f, df: [k - 1, df], p: Distributions.fUpperP(f, df1: k - 1, df2: df))]
        r.groups = s.map(\.summary)
        r.method = .gamesHowell
        r.comparisons = pairs(s.count).map { i, j in
            let d = s[i].mean - s[j].mean, e = ((s[i].variance / s[i].n + s[j].variance / s[j].n) / 2).squareRoot(), df = welchDF(s[i], s[j])
            let reach = Distributions.studentizedRangeQuantile(1 - confidence, groups: s.count, df: df) * e
            return .init(first: s[i].name, second: s[j].name, difference: d, lower: d - reach, upper: d + reach, statistic: abs(d) / e,
                         p: Distributions.studentizedRangeUpperP(abs(d) / e, groups: s.count, df: df))
        }
        return r
    }

    static func pairs(_ k: Int) -> [(Int, Int)] { (0..<k).flatMap { i in ((i + 1)..<max(k, i + 1)).map { (i, $0) } } }

    /// Type II sums of squares, which do not depend on the order of the two factors.
    static func twoWay(_ y: [Double], _ a: [Int], _ b: [Int], names: (String, String), levels: ([String], [String])) throws -> TestResult {
        var cells: [Int: [Double]] = [:]
        let nb = levels.1.count
        for i in y.indices { cells[a[i] * nb + b[i], default: []].append(y[i]) }
        let keys = cells.keys.sorted(), samples = keys.map { Sample(name: "\(levels.0[$0 / nb]), \(levels.1[$0 % nb])", values: cells[$0]!) }
        let within = samples.reduce(0) { $0 + $1.squares }, error = Double(y.count - keys.count), grand = Sample(name: "", values: y).mean
        try needs(error > 0 && within > 0, "The test needs more than one row in the combinations of the two factors, with different values.")
        // Each combination counts as one observation with the weight of its rows.
        let root = samples.map { $0.n.squareRoot() }, target = zip(root, samples).map { $0 * ($1.mean - grand) }
        func residual(_ usesA: Bool, _ usesB: Bool) -> (squares: Double, rank: Int) {
            var basis: [[Double]] = [], rest = target
            func add(_ holds: (Int) -> Bool) {
                var column = keys.indices.map { holds(keys[$0]) ? root[$0] : 0 }
                let size = column.reduce(0) { $0 + $1 * $1 }
                for _ in 0..<2 { for q in basis { let c = zip(q, column).reduce(0) { $0 + $1.0 * $1.1 }; for i in column.indices { column[i] -= c * q[i] } } }
                let left = column.reduce(0) { $0 + $1 * $1 }
                guard size > 0, left > 1e-10 * size else { return }
                let q = column.map { $0 / left.squareRoot() }, c = zip(q, rest).reduce(0) { $0 + $1.0 * $1.1 }
                basis.append(q)
                for i in rest.indices { rest[i] -= c * q[i] }
            }
            add { _ in true }
            if usesA { for l in levels.0.indices { add { $0 / nb == l } } }
            if usesB { for l in 0..<nb { add { $0 % nb == l } } }
            return (rest.reduce(0) { $0 + $1 * $1 }, basis.count)
        }
        let both = residual(true, true), onlyA = residual(true, false), onlyB = residual(false, true)
        var r = TestResult()
        r.observations = y.count
        for (term, squares, df) in [(names.0, onlyB.squares - both.squares, both.rank - onlyB.rank), (names.1, onlyA.squares - both.squares, both.rank - onlyA.rank),
                                    ("\(names.0) × \(names.1)", both.squares, keys.count - both.rank)] where df > 0 {
            let f = squares / Double(df) / (within / error)
            r.rows.append(Row(term: term, symbol: "F", value: f, df: [Double(df), error], p: Distributions.fUpperP(f, df1: Double(df), df2: error), sumOfSquares: squares))
            r.estimates.append(Estimate(quantity: .partialEtaSquared, value: squares / (squares + within), term: term))
        }
        r.groups = samples.map(\.summary)
        return r
    }

    /// One row for each person, one column for each occasion, with the correction of Greenhouse & Geisser (1959) and Mauchly's test.
    static func repeatedAnova(_ rows: [[Double]], _ names: [String]) throws -> TestResult {
        let k = names.count, n = rows.count
        try needs(n > 2 && k > 1, "The test needs at least three complete rows and two columns.")
        let (means, products) = Small.products(rows), grand = means.reduce(0, +) / Double(k), total = products.indices.reduce(0) { $0 + products[$1][$1] }
        let person = rows.reduce(0) { $0 + pow($1.reduce(0, +) / Double(k) - grand, 2) } * Double(k), between = Double(n) * means.reduce(0) { $0 + pow($1 - grand, 2) }
        let error = total - person, d1 = Double(k - 1), d2 = d1 * Double(n - 1), f = between / d1 / (error / d2)
        try needs(error > 1e-12 * total, "The columns differ by the same amount in every row, so the test cannot be calculated.")
        // The covariances after the mean of each row and column is removed.
        let side = products.map { $0.reduce(0, +) / Double(k) }, middle = side.reduce(0, +) / Double(k)
        var trace = 0.0, squares = 0.0
        for i in 0..<k { for j in 0..<k { let c = products[i][j] - side[i] - side[j] + middle; squares += c * c; if i == j { trace += c } } }
        let epsilon = trace * trace / (d1 * squares)
        var r = TestResult()
        r.observations = n
        r.rows = [Row(term: "Between columns", symbol: "F", value: f, df: [epsilon * d1, epsilon * d2], p: Distributions.fUpperP(f, df1: epsilon * d1, df2: epsilon * d2), sumOfSquares: between),
                  Row(term: "Without the correction", symbol: "F", value: f, df: [d1, d2], p: Distributions.fUpperP(f, df1: d1, df2: d2), sumOfSquares: between)]
        if k > 2, let mauchly = mauchly(products, n) { r.rows.append(mauchly) }
        r.estimates = [Estimate(quantity: .partialEtaSquared, value: between / (between + error)), Estimate(quantity: .sphericity, value: epsilon)]
        r.groups = (0..<k).map { j in Sample(name: names[j], values: rows.map { $0[j] }).summary }
        r.notes = [.sphericityCorrected]
        r.method = .pairedHolm
        let tests = pairs(k).map { i, j -> (Int, Int, Double, Double) in
            let d = Sample(name: "", values: rows.map { $0[i] - $0[j] }), t = d.mean / (d.variance / d.n).squareRoot()
            return (i, j, d.mean, t)
        }
        let p = Tail.holm(tests.map { $0.3.isFinite ? Tail.student($0.3, Double(n - 1)) : $0.2 == 0 ? 1 : 0 })
        r.comparisons = zip(tests, p).map { .init(first: names[$0.0], second: names[$0.1], difference: $0.2, statistic: $0.3, p: $1) }
        return r
    }

    /// Mauchly (1940), on orthonormal contrasts of the columns.
    private static func mauchly(_ products: [[Double]], _ n: Int) -> Row? {
        let k = products.count, d = k - 1
        let contrasts = (1..<k).map { m -> [Double] in
            let size = (Double(m) * Double(m + 1)).squareRoot()
            return (0..<k).map { $0 < m ? 1 / size : $0 == m ? -Double(m) / size : 0 }
        }
        let t = contrasts.map { a in contrasts.map { b in (0..<k).reduce(0) { s, i in s + (0..<k).reduce(0) { $0 + a[i] * products[i][$1] * b[$1] } } } }
        guard let log1 = Small.logDeterminant(t) else { return nil }
        let p = Double(d), df = Double(n - 1), logW = log1 - p * log((0..<d).reduce(0) { $0 + t[$1][$1] } / p)
        let rho = 1 - (2 * p * p + p + 2) / (6 * p * df), w2 = (p + 2) * (p - 1) * (p - 2) * (2 * p * p * p + 6 * p * p + 3 * p + 2) / (288 * pow(df * p * rho, 2))
        let z = -df * rho * logW, f = p * (p + 1) / 2 - 1, first = Distributions.chiSquaredUpperP(z, df: f), second = Distributions.chiSquaredUpperP(z, df: f + 4)
        return Row(term: "Mauchly’s test of sphericity", symbol: "W", value: exp(logW), p: first + w2 * (second - first))
    }

    // MARK: Variances

    static func oneVariance(_ s: Sample, against v0: Double, _ side: Alternative, _ confidence: Double) throws -> TestResult {
        try check([s])
        try needs(v0 > 0, "Enter a standard deviation above 0.")
        let df = s.n - 1, x = s.squares / v0, upper = Distributions.chiSquaredUpperP(x, df: df), a = (1 - confidence) / 2
        var r = TestResult()
        r.observations = s.values.count
        r.rows = [Row(symbol: "χ²", value: x, df: [df], p: Tail.p(1 - upper, upper, side))]
        let low = s.squares / Distributions.chiSquaredUpperQuantile(a, df: df), high = s.squares / Distributions.chiSquaredUpperQuantile(1 - a, df: df)
        r.estimates = [Estimate(quantity: .variance, value: s.variance, lower: low, upper: high),
                       Estimate(quantity: .standardDeviation, value: s.variance.squareRoot(), lower: low.squareRoot(), upper: high.squareRoot())]
        r.groups = [s.summary]
        return r
    }

    static func twoVariances(_ a: Sample, _ b: Sample, _ side: Alternative, _ confidence: Double) throws -> TestResult {
        try check([a, b])
        try needs(a.variance > 0 && b.variance > 0, "One group has only equal values, so the test cannot be calculated.")
        let f = a.variance / b.variance, d1 = a.n - 1, d2 = b.n - 1, upper = Distributions.fUpperP(f, df1: d1, df2: d2), t = (1 - confidence) / 2
        var r = TestResult()
        r.observations = a.values.count + b.values.count
        r.rows = [Row(symbol: "F", value: f, df: [d1, d2], p: Tail.p(Distributions.fUpperP(1 / f, df1: d2, df2: d1), upper, side))]
        r.estimates = [Estimate(quantity: .varianceRatio, value: f, lower: f / Distributions.fUpperQuantile(t, df1: d1, df2: d2), upper: f / Distributions.fUpperQuantile(1 - t, df1: d1, df2: d2))]
        r.groups = [a.summary, b.summary]
        return r
    }

    /// Levene (1960) about the means, or Brown & Forsythe (1974) about the medians.
    static func levene(_ s: [Sample], aboutMedian: Bool) throws -> TestResult {
        try check(s)
        let distances = s.map { g in let c = aboutMedian ? g.median : g.mean; return Sample(name: g.name, values: g.values.map { abs($0 - c) }) }
        let n = s.reduce(0) { $0 + $1.n }, k = Double(s.count), grand = Sample(name: "", values: distances.flatMap(\.values)).mean
        let between = distances.reduce(0) { $0 + $1.n * pow($1.mean - grand, 2) }, within = distances.reduce(0) { $0 + $1.squares }, f = between / (k - 1) / (within / (n - k))
        try needs(within > 0, "All values within each group are the same, so the test cannot be calculated.")
        var r = TestResult()
        r.observations = Int(n)
        r.rows = [Row(symbol: "F", value: f, df: [k - 1, n - k], p: Distributions.fUpperP(f, df1: k - 1, df2: n - k))]
        r.groups = s.map(\.summary)
        return r
    }

    static func bartlett(_ s: [Sample]) throws -> TestResult {
        try check(s)
        try needs(s.allSatisfy { $0.variance > 0 }, "One group has only equal values, so the test cannot be calculated.")
        let n = s.reduce(0) { $0 + $1.n }, k = Double(s.count), pooled = s.reduce(0) { $0 + $1.squares } / (n - k)
        let x = ((n - k) * log(pooled) - s.reduce(0) { $0 + ($1.n - 1) * log($1.variance) }) / (1 + (s.reduce(0) { $0 + 1 / ($1.n - 1) } - 1 / (n - k)) / (3 * (k - 1)))
        var r = TestResult()
        r.observations = Int(n)
        r.rows = [Row(symbol: "χ²", value: x, df: [k - 1], p: Distributions.chiSquaredUpperP(x, df: k - 1))]
        r.groups = s.map(\.summary)
        return r
    }

    /// Fligner & Killeen (1976), about the medians as Conover, Johnson & Johnson (1981) advise.
    static func fligner(_ s: [Sample]) throws -> TestResult {
        try check(s)
        let distances = s.flatMap { g in let c = g.median; return g.values.map { abs($0 - c) } }, n = Double(distances.count)
        let scores = PlotStatistics.ranks(distances).map { Distributions.fastNormalQuantile((1 + $0 / (n + 1)) / 2) }
        var r = try rankScores(s, scores)
        r.groups = s.map(\.summary)
        return r
    }

    /// Σ n (mean score − overall mean)² over the variance of the scores.
    private static func rankScores(_ s: [Sample], _ scores: [Double]) throws -> TestResult {
        let all = Sample(name: "", values: scores), mean = all.mean, variance = all.variance
        try needs(variance > 0, "All values are the same, so the test cannot be calculated.")
        var first = 0, sum = 0.0
        for g in s {
            sum += pow(scores[first..<(first + g.values.count)].reduce(0) { $0 + $1 - mean }, 2) / g.n
            first += g.values.count
        }
        let x = sum / variance, df = Double(s.count - 1)
        var r = TestResult()
        r.observations = scores.count
        r.rows = [Row(symbol: "χ²", value: x, df: [df], p: Distributions.chiSquaredUpperP(x, df: df))]
        return r
    }

    /// Two samples compared by the sum of scores given to their ranks. Ansari & Bradley (1960) or Mood (1954); equal values share the average score.
    static func scale(_ a: Sample, _ b: Sample, isMood: Bool, _ side: Alternative) throws -> TestResult {
        try check([a, b])
        let all = a.values + b.values, n = all.count, order = all.indices.sorted { all[$0] < all[$1] }
        var scores = [Double](repeating: 0, count: n), i = 0
        while i < n {
            var j = i
            while j + 1 < n, all[order[j + 1]] == all[order[i]] { j += 1 }
            let average = (i...j).reduce(0.0) { sum, k in
                let rank = Double(k + 1)
                return sum + (isMood ? pow(rank - Double(n + 1) / 2, 2) : min(rank, Double(n) - rank + 1))
            } / Double(j - i + 1)
            for k in i...j { scores[order[k]] = average }
            i = j + 1
        }
        let whole = Sample(name: "", values: scores), sum = scores[..<a.values.count].reduce(0, +)
        let z = (sum - a.n * whole.mean) / (a.n * b.n / Double(n) * whole.variance).squareRoot()
        try needs(z.isFinite, "All values are the same, so the test cannot be calculated.")
        var r = TestResult()
        r.observations = n
        // A small sum in the test of Ansari & Bradley means a larger spread.
        r.rows = [Row(symbol: isMood ? "z" : "AB", value: isMood ? z : sum, p: Tail.normal(isMood ? z : -z, side))]
        r.groups = [a.summary, b.summary]
        r.notes = [.approximate]
        return r
    }

    // MARK: Several outcomes at once

    /// Hotelling's T² (1931) for one sample against given means, or for two samples.
    static func hotelling(_ a: [[Double]], _ b: [[Double]]?, against m0: [Double]) throws -> TestResult {
        let k = m0.count, n = Double(a.count), p = Double(k)
        try needs(a.count > k && (b == nil || a.count + b!.count > k + 1), "The test needs more complete rows than variables.")
        let first = Small.products(a), second = b.map(Small.products), m = Double(b?.count ?? 0), df = b == nil ? n - 1 : n + m - 2
        let covariance = (0..<k).map { i in (0..<k).map { j in (first.matrix[i][j] + (second?.matrix[i][j] ?? 0)) / df } }
        let d = (0..<k).map { first.means[$0] - (second?.means[$0] ?? 0) - m0[$0] }
        guard let x = Small.solve(covariance, d) else { throw TestProblem("Some variables are combinations of the others. Leave one out.") }
        let t = zip(d, x).reduce(0) { $0 + $1.0 * $1.1 } * (b == nil ? n : n * m / (n + m)), f = t * (df - p + 1) / (df * p)
        var r = TestResult()
        r.observations = a.count + (b?.count ?? 0)
        r.rows = [Row(symbol: "F", value: f, df: [p, df - p + 1], p: Distributions.fUpperP(f, df1: p, df2: df - p + 1)), Row(symbol: "T²", value: t)]
        return r
    }

    /// Wilks' lambda with Rao's F (1951), and Pillai's trace (1955).
    static func manova(_ groups: [(name: String, rows: [[Double]])]) throws -> TestResult {
        let all = groups.flatMap(\.rows), k = all.first?.count ?? 0, n = Double(all.count), p = Double(k), h = Double(groups.count - 1), e = n - h - 1
        try needs(groups.allSatisfy { $0.rows.count > 1 } && e >= p, "The test needs more complete rows in the groups.")
        let total = Small.products(all).matrix, parts = groups.map { Small.products($0.rows).matrix }
        let within = (0..<k).map { i in (0..<k).map { j in parts.reduce(0) { $0 + $1[i][j] } } }
        guard let a = Small.logDeterminant(within), let b = Small.logDeterminant(total) else { throw TestProblem("Some variables are combinations of the others. Leave one out.") }
        let wilks = exp(a - b), q = p * p + h * h - 5, s = q > 0 ? ((p * p * h * h - 4) / q).squareRoot() : 1
        let d1 = p * h, d2 = (e - (p - h + 1) / 2) * s - (p * h - 2) / 2, root = pow(wilks, 1 / s), f = (1 - root) / root * d2 / d1
        // The trace of H (H + E)⁻¹ is the number of variables less that of E (H + E)⁻¹.
        let pillai = p - (0..<k).reduce(0.0) { sum, j in sum + Small.solve(total, within.map { $0[j] })![j] }
        let least = min(p, h), m = (abs(p - h) - 1) / 2, half = (e - p - 1) / 2, u1 = least * (2 * m + least + 1), u2 = least * (2 * half + least + 1), g = (2 * half + least + 1) / (2 * m + least + 1) * pillai / (least - pillai)
        var r = TestResult()
        r.observations = all.count
        r.rows = [Row(term: "Pillai’s trace", symbol: "F", value: g, df: [u1, u2], p: Distributions.fUpperP(g, df1: u1, df2: u2)),
                  Row(term: "Wilks’ lambda", symbol: "F", value: f, df: [d1, d2], p: Distributions.fUpperP(f, df1: d1, df2: d2)),
                  Row(term: "Pillai’s trace", symbol: "V", value: pillai), Row(term: "Wilks’ lambda", symbol: "Λ", value: wilks)]
        return r
    }

    /// Box's M (1949) with its chi-squared approximation.
    static func boxM(_ groups: [(name: String, rows: [[Double]])]) throws -> TestResult {
        let k = groups.first?.rows.first?.count ?? 0, p = Double(k), g = Double(groups.count), n = groups.map { Double($0.rows.count) }, df = n.reduce(0, +) - g
        try needs(groups.allSatisfy { $0.rows.count > k }, "Each group needs more complete rows than there are variables.")
        let parts = groups.map { Small.products($0.rows).matrix }
        func scaled(_ m: [[Double]], _ d: Double) -> [[Double]] { m.map { $0.map { $0 / d } } }
        let pooled = scaled((0..<k).map { i in (0..<k).map { j in parts.reduce(0) { $0 + $1[i][j] } } }, df)
        guard let whole = Small.logDeterminant(pooled) else { throw TestProblem("Some variables are combinations of the others. Leave one out.") }
        var m = df * whole
        for (part, size) in zip(parts, n) {
            guard let one = Small.logDeterminant(scaled(part, size - 1)) else { throw TestProblem("Within one group, some variables are combinations of the others.") }
            m -= (size - 1) * one
        }
        let c = (n.reduce(0) { $0 + 1 / ($1 - 1) } - 1 / df) * (2 * p * p + 3 * p - 1) / (6 * (p + 1) * (g - 1)), x = (1 - c) * m, d = p * (p + 1) * (g - 1) / 2
        var r = TestResult()
        r.observations = Int(n.reduce(0, +))
        r.rows = [Row(symbol: "χ²", value: x, df: [d], p: Distributions.chiSquaredUpperP(x, df: d)), Row(symbol: "M", value: m)]
        return r
    }

    /// Bartlett (1951): are the variables uncorrelated?
    static func sphericity(_ rows: [[Double]]) throws -> TestResult {
        let k = rows.first?.count ?? 0, n = Double(rows.count), p = Double(k), m = Small.products(rows).matrix
        var r1 = m
        for i in 0..<k { for j in 0..<k { r1[i][j] = m[i][j] / (m[i][i] * m[j][j]).squareRoot() } }
        guard rows.count > k, let value = Small.logDeterminant(r1) else { throw TestProblem("The test needs more complete rows than variables, and no variable may be a combination of the others.") }
        let x = -(n - 1 - (2 * p + 5) / 6) * value, df = p * (p - 1) / 2
        var r = TestResult()
        r.observations = rows.count
        r.rows = [Row(symbol: "χ²", value: x, df: [df], p: Distributions.chiSquaredUpperP(x, df: df))]
        return r
    }
}
