import Foundation
import OASCore
import OASData

/// Tests of counts, proportions, rates and survival.
extension Tests {
    typealias Table = TestResult.Table

    // MARK: Proportions

    /// The score test, with the limits of Wilson (1927).
    static func oneProportion(_ k: Int, of n: Int, against p0: Double, _ side: Alternative, _ confidence: Double, isExact: Bool) throws -> TestResult {
        try needs(n > 0 && p0 > 0 && p0 < 1, "Enter a proportion between 0 and 1.")
        let m = Double(n), p = Double(k) / m
        var r = TestResult()
        r.observations = n
        if isExact {
            let limits = Tail.binomialLimits(k, n, confidence)
            r.rows = [Row(symbol: "Count", value: Double(k), p: Tail.binomialP(k, n, p0, side))]
            r.estimates = [Estimate(quantity: .proportion, value: p, lower: limits.0, upper: limits.1)]
            r.notes = [.exact]
        } else {
            let z = (p - p0) / (p0 * (1 - p0) / m).squareRoot(), c = Distributions.normalQuantile(0.5 + confidence / 2), c2 = c * c
            let middle = (p + c2 / (2 * m)) / (1 + c2 / m), reach = c * (p * (1 - p) / m + c2 / (4 * m * m)).squareRoot() / (1 + c2 / m)
            r.rows = [Row(symbol: "z", value: z, p: Tail.normal(z, side))]
            r.estimates = [Estimate(quantity: .proportion, value: p, lower: middle - reach, upper: middle + reach)]
            r.notes = m * min(p0, 1 - p0) < 5 ? [.smallExpected] : []
        }
        r.estimates.append(Estimate(quantity: .cohenH, value: 2 * asin(p.squareRoot()) - 2 * asin(p0.squareRoot())))
        return r
    }

    static func twoProportions(_ a: (count: Int, of: Int), _ b: (count: Int, of: Int), names: (String, String), _ side: Alternative, _ confidence: Double) throws -> TestResult {
        let m = Double(a.of), n = Double(b.of)
        try needs(m > 0 && n > 0, "Both groups need rows.")
        let p = Double(a.count) / m, q = Double(b.count) / n, pooled = Double(a.count + b.count) / (m + n), error = (pooled * (1 - pooled) * (1 / m + 1 / n)).squareRoot()
        try needs(error > 0, "Both groups have only one and the same answer, so the test cannot be calculated.")
        let z = (p - q) / error, reach = Distributions.normalQuantile(0.5 + confidence / 2) * (p * (1 - p) / m + q * (1 - q) / n).squareRoot()
        var r = TestResult()
        r.observations = a.of + b.of
        r.rows = [Row(symbol: "z", value: z, p: Tail.normal(z, side))]
        r.estimates = [Estimate(quantity: .proportionDifference, value: p - q, lower: p - q - reach, upper: p - q + reach), Estimate(quantity: .proportion, value: p, term: names.0),
                       Estimate(quantity: .proportion, value: q, term: names.1), Estimate(quantity: .cohenH, value: 2 * asin(p.squareRoot()) - 2 * asin(q.squareRoot()))]
        r.notes = min(m, n) * min(pooled, 1 - pooled) < 5 ? [.smallExpected] : []
        return r
    }

    /// Cochran (1954) and Armitage (1955): does the proportion rise or fall over groups in order?
    static func proportionTrend(_ counts: [Int], of n: [Int], names: [String]) throws -> TestResult {
        let total = Double(n.reduce(0, +)), p = Double(counts.reduce(0, +)) / total, score = n.indices.map { Double($0 + 1) }
        let t = score.indices.reduce(0) { $0 + score[$1] * (Double(counts[$1]) - Double(n[$1]) * p) }, s1 = score.indices.reduce(0) { $0 + score[$1] * Double(n[$1]) }
        let variance = p * (1 - p) * (score.indices.reduce(0) { $0 + score[$1] * score[$1] * Double(n[$1]) } - s1 * s1 / total)
        try needs(variance > 0, "The groups or the answers do not vary, so the test cannot be calculated.")
        var r = TestResult()
        r.observations = Int(total)
        r.rows = [Row(symbol: "χ²", value: t * t / variance, df: [1], p: Distributions.chiSquaredUpperP(t * t / variance, df: 1))]
        r.estimates = n.indices.map { Estimate(quantity: .proportion, value: Double(counts[$0]) / Double(n[$0]), term: names[$0]) }
        return r
    }

    // MARK: Tables

    /// Cramér's V (1946), and with the correction of Bergsma (2013) for its upward bias in small samples.
    static func cramersV(_ t: Table) throws -> TestResult {
        var r = try chiSquared(t, isG: false)
        let n = Double(r.observations), a = Double(t.rows.count), b = Double(t.columns.count)
        let phi = max(0, r.rows[0].value / n - (a - 1) * (b - 1) / (n - 1))
        let least = min(a - (a - 1) * (a - 1) / (n - 1), b - (b - 1) * (b - 1) / (n - 1)) - 1
        if least > 0 { r.estimates.append(Estimate(quantity: .correctedCramerV, value: (phi / least).squareRoot())) }
        return r
    }

    /// The uncertainty coefficient of Theil (1970), with the likelihood ratio test of independence.
    /// Limits use the asymptotic variance of a smooth function of the counts, as in Goodman & Kruskal (1972).
    static func theilsU(_ t: Table, first: String, second: String, _ confidence: Double) throws -> TestResult {
        var r = try chiSquared(t, isG: true)
        guard let u = Association(t.counts) else { throw TestProblem("The test needs at least two categories of each variable.") }
        let z = -Distributions.normalQuantile((1 - confidence) / 2)
        func estimate(_ quantity: TestResult.Quantity, _ value: Double, _ error: Double, _ term: String = "") -> Estimate {
            Estimate(quantity: quantity, value: value, lower: max(0, value - z * error), upper: min(1, value + z * error), term: term)
        }
        r.estimates = [estimate(.theilU, u.symmetricU, u.standardErrors.symmetric),
                       estimate(.uncertaintyExplained, u.rowsExplained, u.standardErrors.rows, "\(second) → \(first)"),
                       estimate(.uncertaintyExplained, u.columnsExplained, u.standardErrors.columns, "\(first) → \(second)")]
        return r
    }

    /// Pearson (1900) without a continuity correction, or the likelihood ratio G.
    static func chiSquared(_ t: Table, isG: Bool) throws -> TestResult {
        let row = t.counts.map { $0.reduce(0, +) }, column = t.columns.indices.map { j in t.counts.reduce(0) { $0 + $1[j] } }, n = row.reduce(0, +)
        try needs(row.count > 1 && column.count > 1 && row.allSatisfy { $0 > 0 } && column.allSatisfy { $0 > 0 }, "The test needs at least two categories of each variable.")
        let expected = row.map { a in column.map { a * $0 / n } }
        func sum(_ f: (Double, Double) -> Double) -> Double { t.counts.indices.reduce(0) { s, i in s + column.indices.reduce(0) { $0 + f(t.counts[i][$1], expected[i][$1]) } } }
        let pearson = sum { ($0 - $1) * ($0 - $1) / $1 }, x = isG ? 2 * sum { $0 > 0 ? $0 * log($0 / $1) : 0 } : pearson, df = Double((row.count - 1) * (column.count - 1))
        var r = TestResult()
        r.observations = Int(n)
        r.rows = [Row(symbol: isG ? "G" : "χ²", value: x, df: [df], p: Distributions.chiSquaredUpperP(x, df: df))]
        r.estimates = [Estimate(quantity: .cramerV, value: (pearson / (n * Double(min(row.count, column.count) - 1))).squareRoot())]
        r.table = Table(rows: t.rows, columns: t.columns, counts: t.counts, expected: expected)
        r.notes = expected.joined().contains { $0 < 5 } ? [.smallExpected] : []
        return r
    }

    static func goodnessOfFit(_ names: [String], _ counts: [Int], shares: [Double]?) throws -> TestResult {
        let n = Double(counts.reduce(0, +)), k = Double(counts.count), share = shares ?? counts.map { _ in 1 / k }, whole = share.reduce(0, +)
        try needs(counts.count > 1 && share.count == counts.count && share.allSatisfy { $0 > 0 }, "Enter an expected share above 0 for every category.")
        let expected = share.map { n * $0 / whole }, x = zip(counts, expected).reduce(0) { $0 + pow(Double($1.0) - $1.1, 2) / $1.1 }
        var r = TestResult()
        r.observations = Int(n)
        r.rows = [Row(symbol: "χ²", value: x, df: [k - 1], p: Distributions.chiSquaredUpperP(x, df: k - 1))]
        r.table = Table(rows: ["Rows"], columns: names, counts: [counts.map(Double.init)], expected: [expected])
        r.notes = expected.contains { $0 < 5 } ? [.smallExpected] : []
        return r
    }

    /// Fisher's exact test (1935) for two by two categories.
    static func fisher(_ t: Table, _ side: Alternative, _ confidence: Double) throws -> TestResult {
        try needs(t.rows.count == 2 && t.columns.count == 2, "Fisher’s exact test needs two variables with two categories each. For more categories, use the chi-squared test.")
        let a = Int(t.counts[0][0]), b = Int(t.counts[0][1]), c = Int(t.counts[1][0]), d = Int(t.counts[1][1]), row = a + b, column = a + c, n = row + c + d
        func choose(_ n: Int, _ k: Int) -> Double { lgamma(Double(n) + 1) - lgamma(Double(k) + 1) - lgamma(Double(n - k) + 1) }
        let low = max(0, row + column - n), high = min(row, column), chance = (low...high).map { exp(choose(row, $0) + choose(n - row, column - $0) - choose(n, column)) }, at = a - low
        let p: Double = switch side {
        case .less: chance[...at].reduce(0, +)
        case .greater: chance[at...].reduce(0, +)
        case .twoSided: chance.filter { $0 <= chance[at] * (1 + 1e-7) }.reduce(0, +)
        }
        var r = TestResult()
        r.observations = n
        r.rows = [Row(symbol: "Count", value: Double(a), p: min(1, p))]
        r.estimates = ratios(t, confidence)
        r.table = t
        r.notes = [.exact]
        return r
    }

    /// The odds ratio with Woolf's limits (1955), and the relative risk with those of Katz (1978).
    private static func ratios(_ t: Table, _ confidence: Double) -> [Estimate] {
        let a = t.counts[0][0], b = t.counts[0][1], c = t.counts[1][0], d = t.counts[1][1], z = Distributions.normalQuantile(0.5 + confidence / 2)
        guard min(a, b, c, d) > 0 else { return [] }
        let odds = a * d / (b * c), u = z * (1 / a + 1 / b + 1 / c + 1 / d).squareRoot(), risk = a / (a + b) / (c / (c + d)), v = z * (1 / a - 1 / (a + b) + 1 / c - 1 / (c + d)).squareRoot()
        return [Estimate(quantity: .oddsRatio, value: odds, lower: odds * exp(-u), upper: odds * exp(u)), Estimate(quantity: .relativeRisk, value: risk, lower: risk * exp(-v), upper: risk * exp(v))]
    }

    /// McNemar (1947) with a continuity correction and exactly; Bowker's extension (1948) to more categories.
    static func symmetry(_ t: Table) throws -> TestResult {
        let k = t.rows.count
        try needs(k > 1 && t.rows == t.columns, "Both variables must have the same categories.")
        let off = pairs(k).map { (t.counts[$0][$1], t.counts[$1][$0]) }.filter { $0.0 + $0.1 > 0 }
        try needs(!off.isEmpty, "Both variables are the same in every row, so there is no change to test.")
        let correction = k == 2 ? 1.0 : 0, x = off.reduce(0) { $0 + pow(max(0, abs($1.0 - $1.1) - correction), 2) / ($1.0 + $1.1) }, df = Double(k * (k - 1) / 2)
        var r = TestResult()
        r.observations = Int(t.counts.joined().reduce(0, +))
        r.rows = [Row(symbol: "χ²", value: x, df: [df], p: Distributions.chiSquaredUpperP(x, df: df))]
        if k == 2 { r.rows.append(Row(term: "Exact", symbol: "Count", value: off[0].0, p: Tail.binomialP(Int(off[0].0), Int(off[0].0 + off[0].1), 0.5, .twoSided))) }
        r.table = t
        return r
    }

    /// Cohen's kappa (1960), with the standard errors of Fleiss, Cohen & Everitt (1969).
    static func kappa(_ t: Table, _ confidence: Double) throws -> TestResult {
        let k = t.rows.count, n = t.counts.joined().reduce(0, +)
        try needs(k > 1 && t.rows == t.columns, "Both variables must have the same categories.")
        let p = t.counts.map { $0.map { $0 / n } }, row = p.map { $0.reduce(0, +) }, column = (0..<k).map { j in p.reduce(0) { $0 + $1[j] } }
        let agreed = (0..<k).reduce(0) { $0 + p[$1][$1] }, chance = (0..<k).reduce(0) { $0 + row[$1] * column[$1] }
        try needs(chance < 1, "Both variables have only one category.")
        let value = (agreed - chance) / (1 - chance)
        let zero = ((chance + chance * chance - (0..<k).reduce(0) { $0 + row[$1] * column[$1] * (row[$1] + column[$1]) }) / n).squareRoot() / (1 - chance)
        var a = 0.0, b = 0.0
        for i in 0..<k { for j in 0..<k { if i == j { a += p[i][i] * pow(1 - (row[i] + column[i]) * (1 - value), 2) } else { b += p[i][j] * pow(column[i] + row[j], 2) } } }
        let error = (max(0, a + (1 - value) * (1 - value) * b - pow(value - chance * (1 - value), 2)) / n).squareRoot() / (1 - chance), reach = error * Distributions.normalQuantile(0.5 + confidence / 2)
        var r = TestResult()
        r.observations = Int(n)
        r.rows = [Row(symbol: "z", value: value / zero, p: Tail.normal(value / zero))]
        r.estimates = [Estimate(quantity: .kappa, value: value, lower: value - reach, upper: value + reach)]
        r.table = t
        return r
    }

    /// Cochran (1954), Mantel & Haenszel (1959), with the limits of Robins, Breslow & Greenland (1986).
    static func mantelHaenszel(_ tables: [Table], _ confidence: Double) throws -> TestResult {
        var distance = 0.0, variance = 0.0, r1 = 0.0, s1 = 0.0, pr = 0.0, ps = 0.0, qs = 0.0, total = 0.0
        for t in tables {
            let a = t.counts[0][0], b = t.counts[0][1], c = t.counts[1][0], d = t.counts[1][1], n = a + b + c + d
            guard n > 1 else { continue }
            total += n
            distance += a - (a + b) * (a + c) / n
            variance += (a + b) * (c + d) * (a + c) * (b + d) / (n * n * (n - 1))
            let p = (a + d) / n, q = (b + c) / n, r = a * d / n, s = b * c / n
            r1 += r; s1 += s; pr += p * r; ps += p * s + q * r; qs += q * s
        }
        try needs(variance > 0, "The test needs both categories of both variables within the strata.")
        // The continuity correction applies only to a difference that is at least as large.
        let x = pow(abs(distance) >= 0.5 ? abs(distance) - 0.5 : distance, 2) / variance
        var r = TestResult()
        r.observations = Int(total)
        r.rows = [Row(symbol: "χ²", value: x, df: [1], p: Distributions.chiSquaredUpperP(x, df: 1))]
        if r1 > 0, s1 > 0 {
            let odds = r1 / s1, reach = Distributions.normalQuantile(0.5 + confidence / 2) * (pr / (2 * r1 * r1) + ps / (2 * r1 * s1) + qs / (2 * s1 * s1)).squareRoot()
            r.estimates = [Estimate(quantity: .oddsRatio, value: odds, lower: odds * exp(-reach), upper: odds * exp(reach))]
        }
        return r
    }

    // MARK: Rates of counts

    /// Exact, on the total of a count over all rows, with the limits of Garwood (1936).
    static func oneRate(_ values: [Double], against rate: Double, _ side: Alternative, _ confidence: Double) throws -> TestResult {
        try needs(values.allSatisfy { $0 >= 0 && $0 == $0.rounded() }, "This test is for counts: whole numbers of 0 or more.")
        try needs(rate > 0 && !values.isEmpty, "Enter a rate above 0.")
        let n = Double(values.count), k = values.reduce(0, +), mean = rate * n, a = (1 - confidence) / 2
        func log(_ j: Double) -> Double { j * Foundation.log(mean) - mean - lgamma(j + 1) }
        // P(X ≤ k) is the upper tail of a chi-squared variable.
        func atMost(_ k: Double) -> Double { k < 0 ? 0 : Distributions.chiSquaredUpperP(2 * mean, df: 2 * (k + 1)) }
        let p: Double
        switch side {
        case .less: p = atMost(k)
        case .greater: p = 1 - atMost(k - 1)
        case .twoSided:
            // All totals that are no more likely than the observed one.
            let own = log(k) + 1e-7, top = mean.rounded(.down)
            if k == mean { p = 1 } else if k < mean {
                var other = max(top, k + 1)
                while log(other) > own { other += 1 }
                p = atMost(k) + 1 - atMost(other - 1)
            } else {
                var other = top
                while other >= 0, log(other) > own { other -= 1 }
                p = atMost(other) + 1 - atMost(k - 1)
            }
        }
        var r = TestResult()
        r.observations = values.count
        r.rows = [Row(symbol: "Count", value: k, p: min(1, p))]
        r.estimates = [Estimate(quantity: .rate, value: k / n, lower: k == 0 ? 0 : Distributions.chiSquaredUpperQuantile(1 - a, df: 2 * k) / 2 / n, upper: Distributions.chiSquaredUpperQuantile(a, df: 2 * k + 2) / 2 / n)]
        r.notes = [.exact]
        return r
    }

    /// Exact, given the total of both groups (Przyborowski & Wilenski, 1940).
    static func twoRates(_ a: Sample, _ b: Sample, _ side: Alternative, _ confidence: Double) throws -> TestResult {
        try check([a, b], least: 1)
        try needs((a.values + b.values).allSatisfy { $0 >= 0 && $0 == $0.rounded() }, "This test is for counts: whole numbers of 0 or more.")
        let x = Int(a.values.reduce(0, +)), y = Int(b.values.reduce(0, +)), share = a.n / (a.n + b.n)
        try needs(x + y > 0, "All counts are 0.")
        let limits = Tail.binomialLimits(x, x + y, confidence)
        func ratio(_ p: Double) -> Double { p / (1 - p) * b.n / a.n }
        var r = TestResult()
        r.observations = a.values.count + b.values.count
        r.rows = [Row(symbol: "Count", value: Double(x), p: Tail.binomialP(x, x + y, share, side))]
        r.estimates = [Estimate(quantity: .rateRatio, value: ratio(Double(x) / Double(x + y)), lower: ratio(limits.0), upper: ratio(limits.1))]
        r.groups = [a.summary, b.summary]
        r.notes = [.exact]
        return r
    }

    // MARK: Survival

    /// Mantel (1966): do events come at the same rate in all groups?
    static func logRank(_ time: [Double], _ happened: [Bool], _ group: [Int], _ names: [String]) throws -> TestResult {
        let k = names.count, order = time.indices.sorted { time[$0] < time[$1] }
        try needs(k > 1 && happened.contains(true), "The test needs at least two groups, and events.")
        var atRisk = [Double](repeating: 0, count: k), distance = atRisk, seen = atRisk, expected = atRisk, v = [[Double]](repeating: atRisk, count: k), i = 0
        for g in group { atRisk[g] += 1 }
        while i < order.count {
            var j = i, events = [Double](repeating: 0, count: k), left = events
            while j < order.count, time[order[j]] == time[order[i]] { left[group[order[j]]] += 1; if happened[order[j]] { events[group[order[j]]] += 1 }; j += 1 }
            let n = atRisk.reduce(0, +), d = events.reduce(0, +)
            if d > 0 {
                for a in 0..<k {
                    seen[a] += events[a]
                    expected[a] += d * atRisk[a] / n
                    if n > 1 { for b in 0..<k { v[a][b] += d * (n - d) / (n - 1) * atRisk[a] / n * ((a == b ? 1 : 0) - atRisk[b] / n) } }
                }
            }
            for a in 0..<k { atRisk[a] -= left[a] }
            i = j
        }
        for a in 0..<k { distance[a] = seen[a] - expected[a] }
        let few = Array(distance.dropLast())
        guard let solved = Small.solve(v.dropLast().map { Array($0.dropLast()) }, few) else { throw TestProblem("One group has no rows left when events happen, so the test cannot be calculated.") }
        let x = zip(few, solved).reduce(0) { $0 + $1.0 * $1.1 }, df = Double(k - 1)
        var r = TestResult()
        r.observations = time.count
        r.rows = [Row(symbol: "χ²", value: x, df: [df], p: Distributions.chiSquaredUpperP(x, df: df))]
        r.table = Table(rows: ["Events"], columns: names, counts: [seen], expected: [expected])
        return r
    }
}
