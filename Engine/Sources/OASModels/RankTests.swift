import Foundation
import OASCore
import OASData

/// Nonparametric tests, mostly on ranks.
extension Tests {
    /// Up to this many values without ties, the exact distribution is used, as in R.
    private static let mostExact = 50

    private static func hasTies(_ x: [Double]) -> Bool { Set(x).count < x.count }

    /// Wilcoxon's signed-rank test (1945).
    static func signedRank(_ name: String, _ differences: [Double], median m0: Double, _ side: Alternative) throws -> TestResult {
        let d = differences.map { $0 - m0 }.filter { $0 != 0 }, n = d.count, zeros = differences.count - n
        try needs(n > 0, "Every value equals the hypothesized median.")
        let ranks = PlotStatistics.ranks(d.map(abs)), v = zip(d, ranks).reduce(0) { $0 + ($1.0 > 0 ? $1.1 : 0) }, m = Double(n), whole = m * (m + 1) / 2
        var r = TestResult()
        r.observations = differences.count
        if n < mostExact, zeros == 0, !hasTies(d.map(abs)) {
            // How many sets of ranks have each sum.
            var ways = [Double](repeating: 0, count: n * (n + 1) / 2 + 1)
            ways[0] = 1
            for rank in 1...n { for s in stride(from: ways.count - 1, through: rank, by: -1) { ways[s] += ways[s - rank] } }
            let total = pow(2, m), at = Int(v)
            r.rows = [Row(symbol: "V", value: v, p: Tail.p(ways[...at].reduce(0, +) / total, ways[at...].reduce(0, +) / total, side))]
            r.notes = [.exact]
        } else {
            let error = (m * (m + 1) * (2 * m + 1) / 24 - Tail.ties(d.map(abs)) / 48).squareRoot()
            r.rows = [Row(symbol: "V", value: v, p: corrected(v - whole / 2, error, side))]
            r.notes = [.approximate]
        }
        if zeros > 0 { r.notes.append(.zerosLeftOut(zeros)) }
        let sample = Sample(name: name, values: differences)
        r.estimates = [Estimate(quantity: .median, value: sample.median), Estimate(quantity: .rankBiserial, value: 2 * v / whole - 1)]
        r.groups = [sample.summary]
        return r
    }

    /// The normal approximation with a continuity correction of one half.
    private static func corrected(_ distance: Double, _ error: Double, _ side: Alternative) -> Double {
        let shift = switch side { case .twoSided: distance == 0 ? 0 : distance > 0 ? 0.5 : -0.5; case .greater: 0.5; case .less: -0.5 }
        return Tail.normal((distance - shift) / error, side)
    }

    static func sign(_ name: String, _ differences: [Double], median m0: Double, _ side: Alternative) throws -> TestResult {
        let above = differences.count { $0 > m0 }, below = differences.count { $0 < m0 }, zeros = differences.count - above - below
        try needs(above + below > 0, "Every value equals the hypothesized median.")
        let sample = Sample(name: name, values: differences)
        var r = TestResult()
        r.observations = differences.count
        r.rows = [Row(symbol: "S", value: Double(above), p: Tail.binomialP(above, above + below, 0.5, side))]
        r.estimates = [Estimate(quantity: .median, value: sample.median)]
        r.groups = [sample.summary]
        r.notes = [.exact] + (zeros > 0 ? [.zerosLeftOut(zeros)] : [])
        return r
    }

    /// Mann & Whitney (1947), also known as Wilcoxon's rank-sum test.
    static func mannWhitney(_ a: Sample, _ b: Sample, _ side: Alternative) throws -> TestResult {
        try check([a, b], least: 1)
        let all = a.values + b.values, ranks = PlotStatistics.ranks(all), na = a.values.count, nb = b.values.count, n = a.n + b.n
        let u = ranks[..<na].reduce(0, +) - a.n * (a.n + 1) / 2
        var r = TestResult()
        r.observations = all.count
        if na < mostExact, nb < mostExact, !hasTies(all) {
            // How many ways of choosing k of the first ranks give each U.
            var ways = [[Double]](repeating: [Double](repeating: 0, count: na * nb + 1), count: na + 1)
            ways[0][0] = 1
            for rank in 1...(na + nb) {
                for k in stride(from: min(rank, na), through: 1, by: -1) {
                    let add = rank - k
                    if add <= nb { for s in stride(from: na * nb, through: add, by: -1) { ways[k][s] += ways[k - 1][s - add] } }
                }
            }
            let w = ways[na], total = w.reduce(0, +), at = Int(u)
            r.rows = [Row(symbol: "U", value: u, p: Tail.p(w[...at].reduce(0, +) / total, w[at...].reduce(0, +) / total, side))]
            r.notes = [.exact]
        } else {
            let error = (a.n * b.n / 12 * (n + 1 - Tail.ties(all) / (n * (n - 1)))).squareRoot()
            try needs(error > 0, "All values are the same, so the test cannot be calculated.")
            r.rows = [Row(symbol: "U", value: u, p: corrected(u - a.n * b.n / 2, error, side))]
            r.notes = [.approximate]
        }
        r.estimates = [Estimate(quantity: .superiority, value: u / (a.n * b.n)), Estimate(quantity: .rankBiserial, value: 2 * u / (a.n * b.n) - 1)]
        r.groups = [a.summary, b.summary]
        return r
    }

    /// Brunner & Munzel (2000): like the test of Mann & Whitney, without assuming equal spread.
    static func brunnerMunzel(_ a: Sample, _ b: Sample, _ side: Alternative) throws -> TestResult {
        try check([a, b])
        let all = PlotStatistics.ranks(a.values + b.values), na = a.values.count, ra = Array(all[..<na]), rb = Array(all[na...])
        func spread(_ together: [Double], _ own: [Double]) -> Double {
            let inside = PlotStatistics.ranks(own)
            return Sample(name: "", values: zip(together, inside).map { $0 - $1 }).variance
        }
        let sa = spread(ra, a.values), sb = spread(rb, b.values), ma = Sample(name: "", values: ra).mean, mb = Sample(name: "", values: rb).mean, n = a.n + b.n
        let u = a.n * sa, v = b.n * sb, t = a.n * b.n * (ma - mb) / (n * (u + v).squareRoot()), df = (u + v) * (u + v) / (u * u / (a.n - 1) + v * v / (b.n - 1))
        try needs(t.isFinite && df.isFinite, "The groups do not overlap at all, so this test cannot be calculated. Use the test of Mann and Whitney.")
        var r = TestResult()
        r.observations = all.count
        r.rows = [Row(symbol: "t", value: t, df: [df], p: Tail.student(t, df, side))]
        r.estimates = [Estimate(quantity: .superiority, value: (ma - mb) / n + 0.5)]
        r.groups = [a.summary, b.summary]
        return r
    }

    /// Smirnov's test (1939). Exact for small samples, also with ties.
    static func kolmogorovSmirnov(_ a: Sample, _ b: Sample) throws -> TestResult {
        try check([a, b], least: 1)
        let x = a.values.sorted(), y = b.values.sorted(), m = x.count, n = y.count
        var i = 0, j = 0, d = 0.0, isEnd = [Bool](repeating: false, count: m + n + 1)
        while i < m || j < n {
            let next = min(i < m ? x[i] : .infinity, j < n ? y[j] : .infinity)
            while i < m, x[i] == next { i += 1 }
            while j < n, y[j] == next { j += 1 }
            isEnd[i + j] = true
            d = max(d, abs(Double(i) / Double(m) - Double(j) / Double(n)))
        }
        var r = TestResult(), p = 0.0
        r.observations = m + n
        if m * n < 10_000 {
            // The chance that the walk through both samples stays below the largest distance.
            func isInside(_ i: Int, _ j: Int) -> Bool { !isEnd[i + j] || abs(Double(i) / Double(m) - Double(j) / Double(n)) < d - 1e-9 }
            var row = [Double](repeating: 0, count: n + 1)
            for i in 0...m {
                for j in 0...n {
                    if i + j == 0 { row[0] = 1; continue }
                    let fromLeft = j > 0 ? row[j - 1] * Double(j) / Double(i + j) : 0, fromBelow = i > 0 ? row[j] * Double(i) / Double(i + j) : 0
                    row[j] = isInside(i, j) ? fromLeft + fromBelow : 0
                }
            }
            p = 1 - row[n]
            r.notes = [.exact]
        } else {
            let z = d * (Double(m) * Double(n) / Double(m + n)).squareRoot()
            if z < 1 {
                // The other form of the series, which converges fast here.
                let c = Double.pi * Double.pi / (8 * z * z)
                var sum = 0.0
                for k in stride(from: 1.0, through: 19, by: 2) { sum += exp(-k * k * c) }
                p = 1 - (2 * Double.pi).squareRoot() / z * sum
            } else {
                for k in 1...20 {
                    let term = 2 * exp(-2 * Double(k * k) * z * z)
                    p += k % 2 == 1 ? term : -term
                }
            }
            r.notes = [.approximate]
        }
        r.rows = [Row(symbol: "D", value: d, p: min(1, max(0, p)))]
        r.groups = [a.summary, b.summary]
        return r
    }

    /// Mood's median test (1954): a chi-squared test of the values above the overall median.
    static func medianTest(_ s: [Sample]) throws -> TestResult {
        try check(s, least: 1)
        let middle = Sample(name: "", values: s.flatMap(\.values)).median
        var r = try chiSquared(.init(rows: ["Above the median", "Not above"], columns: s.map(\.name),
                                     counts: [s.map { Double($0.values.count { $0 > middle }) }, s.map { Double($0.values.count { $0 <= middle }) }]), isG: false)
        r.estimates = []
        r.groups = s.map(\.summary)
        return r
    }

    /// Kruskal & Wallis (1952), with Dunn's comparisons (1964).
    static func kruskalWallis(_ s: [Sample]) throws -> TestResult {
        try check(s, least: 1)
        let all = s.flatMap(\.values), n = Double(all.count), ranks = PlotStatistics.ranks(all), ties = Tail.ties(all)
        try needs(ties < n * n * n - n, "All values are the same, so the test cannot be calculated.")
        var first = 0, means: [Double] = []
        for g in s { means.append(ranks[first..<(first + g.values.count)].reduce(0, +) / g.n); first += g.values.count }
        let h = 12 / (n * (n + 1)) * zip(s, means).reduce(0) { $0 + $1.0.n * pow($1.1 - (n + 1) / 2, 2) } / (1 - ties / (n * n * n - n)), df = Double(s.count - 1)
        var r = TestResult()
        r.observations = all.count
        r.rows = [Row(symbol: "H", value: h, df: [df], p: Distributions.chiSquaredUpperP(h, df: df))]
        r.estimates = [Estimate(quantity: .epsilonSquared, value: h / (n - 1))]
        r.groups = s.map(\.summary)
        r.method = .dunnHolm
        let spread = n * (n + 1) / 12 - ties / (12 * (n - 1))
        let tests = pairs(s.count).map { i, j in (i, j, means[i] - means[j], (means[i] - means[j]) / (spread * (1 / s[i].n + 1 / s[j].n)).squareRoot()) }
        r.comparisons = zip(tests, Tail.holm(tests.map { Tail.normal($0.3) })).map { .init(first: s[$0.0].name, second: s[$0.1].name, difference: $0.2, statistic: $0.3, p: $1) }
        return r
    }

    /// Jonckheere (1954) and Terpstra (1952): do the groups rise, or fall, in their order?
    static func jonckheere(_ s: [Sample], _ side: Alternative) throws -> TestResult {
        try check(s, least: 1)
        let all = s.flatMap(\.values), n = Double(all.count)
        var j = 0.0
        for (a, b) in pairs(s.count) {
            let ranks = PlotStatistics.ranks(s[a].values + s[b].values)
            j += ranks[s[a].values.count...].reduce(0, +) - s[b].n * (s[b].n + 1) / 2
        }
        var ties: [Double: Double] = [:]
        for x in all { ties[x, default: 0] += 1 }
        let sizes = s.map(\.n), t = Array(ties.values)
        func sum(_ v: [Double], _ f: (Double) -> Double) -> Double { v.reduce(0) { $0 + f($1) } }
        let cubic = { (x: Double) in x * (x - 1) * (2 * x + 5) }, triple = { (x: Double) in x * (x - 1) * (x - 2) }, double = { (x: Double) in x * (x - 1) }
        var variance = (cubic(n) - sum(sizes, cubic) - sum(t, cubic)) / 72 + sum(sizes, double) * sum(t, double) / (8 * n * (n - 1))
        if n > 2 { variance += sum(sizes, triple) * sum(t, triple) / (36 * n * (n - 1) * (n - 2)) }
        try needs(variance > 0, "All values are the same, so the test cannot be calculated.")
        let z = (j - (n * n - sum(sizes) { $0 * $0 }) / 4) / variance.squareRoot()
        var r = TestResult()
        r.observations = all.count
        r.rows = [Row(symbol: "z", value: z, p: Tail.normal(z, side)), Row(symbol: "J", value: j)]
        r.groups = s.map(\.summary)
        r.notes = [.approximate]
        return r
    }

    // MARK: Several columns of the same rows

    private static func columns(_ rows: [[Double]], _ names: [String]) -> [TestResult.Group] {
        names.indices.map { j in Sample(name: names[j], values: rows.map { $0[j] }).summary }
    }
    private static func checkRows(_ rows: [[Double]], _ names: [String]) throws {
        try needs(rows.count > 1 && names.count > 1, "The test needs at least two complete rows and two columns.")
    }

    /// Friedman (1937).
    static func friedman(_ rows: [[Double]], _ names: [String]) throws -> TestResult {
        try checkRows(rows, names)
        let k = Double(names.count), n = Double(rows.count), ranks = rows.map(PlotStatistics.ranks), ties = rows.reduce(0) { $0 + Tail.ties($1) }
        let sums = names.indices.map { j in ranks.reduce(0) { $0 + $1[j] } }, spread = n * k * (k + 1) - ties / (k - 1)
        try needs(spread > 0, "All values are the same within every row, so the test cannot be calculated.")
        let x = 12 * sums.reduce(0) { $0 + pow($1 - n * (k + 1) / 2, 2) } / spread
        var r = TestResult()
        r.observations = rows.count
        r.rows = [Row(symbol: "χ²", value: x, df: [k - 1], p: Distributions.chiSquaredUpperP(x, df: k - 1))]
        r.estimates = [Estimate(quantity: .kendallW, value: x / (n * (k - 1)))]
        r.groups = columns(rows, names)
        return r
    }

    /// Quade (1979), which gives more weight to rows whose values differ more.
    static func quade(_ rows: [[Double]], _ names: [String]) throws -> TestResult {
        try checkRows(rows, names)
        let k = Double(names.count), b = Double(rows.count), weight = PlotStatistics.ranks(rows.map { $0.max()! - $0.min()! })
        let s = zip(rows, weight).map { row, q in PlotStatistics.ranks(row).map { q * ($0 - (k + 1) / 2) } }
        let a = s.reduce(0) { $0 + $1.reduce(0) { $0 + $1 * $1 } }, t = names.indices.reduce(0) { sum, j in sum + pow(s.reduce(0) { $0 + $1[j] }, 2) } / b
        try needs(a > t, "The columns have the same order in every row, so the test cannot be calculated.")
        let f = (b - 1) * t / (a - t), d2 = (b - 1) * (k - 1)
        var r = TestResult()
        r.observations = rows.count
        r.rows = [Row(symbol: "F", value: f, df: [k - 1, d2], p: Distributions.fUpperP(f, df1: k - 1, df2: d2))]
        r.groups = columns(rows, names)
        return r
    }

    /// Page (1963): do the columns rise in their order?
    static func page(_ rows: [[Double]], _ names: [String], _ side: Alternative) throws -> TestResult {
        try checkRows(rows, names)
        let k = Double(names.count), n = Double(rows.count), l = rows.reduce(0) { sum, row in sum + PlotStatistics.ranks(row).enumerated().reduce(0) { $0 + Double($1.offset + 1) * $1.element } }
        let z = (l - n * k * (k + 1) * (k + 1) / 4) / (n * k * k * (k + 1) * (k * k - 1) / 144).squareRoot()
        var r = TestResult()
        r.observations = rows.count
        r.rows = [Row(symbol: "z", value: z, p: Tail.normal(z, side)), Row(symbol: "L", value: l)]
        r.groups = columns(rows, names)
        r.notes = [.approximate]
        return r
    }

    /// Cochran (1950), for columns of zeros and ones.
    static func cochranQ(_ rows: [[Double]], _ names: [String]) throws -> TestResult {
        try checkRows(rows, names)
        let k = Double(names.count), row = rows.map { $0.reduce(0, +) }, column = names.indices.map { j in rows.reduce(0) { $0 + $1[j] } }, total = row.reduce(0, +)
        let lower = k * total - row.reduce(0) { $0 + $1 * $1 }
        try needs(lower > 0, "Every row has the same answer in all columns, so the test cannot be calculated.")
        let q = (k - 1) * (k * column.reduce(0) { $0 + $1 * $1 } - total * total) / lower
        var r = TestResult()
        r.observations = rows.count
        r.rows = [Row(symbol: "Q", value: q, df: [k - 1], p: Distributions.chiSquaredUpperP(q, df: k - 1))]
        r.estimates = names.indices.map { Estimate(quantity: .proportion, value: column[$0] / Double(rows.count), term: names[$0]) }
        return r
    }

    /// Wald & Wolfowitz (1940): are the values above and below the median in random order?
    static func runs(_ values: [Double], about m0: Double) throws -> TestResult {
        let sides = values.filter { $0 != m0 }.map { $0 > m0 }, a = Double(sides.count { $0 }), n = Double(sides.count), b = n - a
        try needs(a > 0 && b > 0, "The test needs values above and below the middle value.")
        let count = 1 + zip(sides, sides.dropFirst()).reduce(0.0) { $0 + ($1.0 == $1.1 ? 0 : 1) }
        let expected = 2 * a * b / n + 1, variance = 2 * a * b * (2 * a * b - n) / (n * n * (n - 1)), z = (count - expected) / variance.squareRoot()
        try needs(z.isFinite, "The test needs more values.")
        var r = TestResult()
        r.observations = values.count
        r.rows = [Row(symbol: "z", value: z, p: Tail.normal(z)), Row(symbol: "Runs", value: count)]
        r.notes = [.approximate] + (sides.count < values.count ? [.zerosLeftOut(values.count - sides.count)] : [])
        return r
    }

    /// Ljung & Box (1978): is each value unrelated to the ones before it?
    static func ljungBox(_ s: Sample, lags: Int) throws -> TestResult {
        try needs(lags > 0 && s.values.count > lags + 1 && s.squares > 0, "The test needs more rows than lags, and different values.")
        let m = s.mean, x = s.values.map { $0 - m }, whole = s.squares
        let q = s.n * (s.n + 2) * (1...lags).reduce(0.0) { sum, k in
            let c = (k..<x.count).reduce(0.0) { $0 + x[$1] * x[$1 - k] } / whole
            return sum + c * c / (s.n - Double(k))
        }
        var r = TestResult()
        r.observations = s.values.count
        r.rows = [Row(symbol: "Q", value: q, df: [Double(lags)], p: Distributions.chiSquaredUpperP(q, df: Double(lags)))]
        return r
    }

    // MARK: Relationships

    static func pearson(_ x: [Double], _ y: [Double], _ side: Alternative, _ confidence: Double) throws -> TestResult {
        guard x.count > 2, let c = PlotStatistics.correlation(x, y) else { throw TestProblem("The test needs at least three rows, and both variables must vary.") }
        var r = correlationTest(c, count: x.count, controls: 0, side)
        r.estimates = [correlationEstimate(c, Double(x.count), confidence)]
        return r
    }
    private static func correlationTest(_ c: Double, count: Int, controls: Int, _ side: Alternative) -> TestResult {
        let df = Double(count - 2 - controls), t = c * (df / max(0, 1 - c * c)).squareRoot()
        var r = TestResult()
        r.observations = count
        r.rows = [Row(symbol: "t", value: t, df: [df], p: Tail.student(t, df, side))]
        return r
    }
    /// With Fisher's transformation (1921).
    private static func correlationEstimate(_ c: Double, _ n: Double, _ confidence: Double) -> Estimate {
        guard n > 3, abs(c) < 1 else { return Estimate(quantity: .correlation, value: c) }
        let reach = Distributions.normalQuantile(0.5 + confidence / 2) / (n - 3).squareRoot(), z = atanh(c)
        return Estimate(quantity: .correlation, value: c, lower: tanh(z - reach), upper: tanh(z + reach))
    }

    static func spearman(_ x: [Double], _ y: [Double], _ side: Alternative) throws -> TestResult {
        guard x.count > 2, let c = PlotStatistics.correlation(PlotStatistics.ranks(x), PlotStatistics.ranks(y)) else { throw TestProblem("The test needs at least three rows, and both variables must vary.") }
        var r = correlationTest(c, count: x.count, controls: 0, side)
        r.estimates = [Estimate(quantity: .correlation, value: c)]
        r.notes = [.approximate]
        return r
    }

    /// The correlation of x and y with the same values of the other variables. Each row is x, y and the others.
    static func partial(_ rows: [[Double]], _ side: Alternative, _ confidence: Double) throws -> TestResult {
        let k = rows.first?.count ?? 0
        try needs(rows.count > k + 1, "The test needs more complete rows.")
        let m = Small.products(rows).matrix, size = (0..<k).map { m[$0][$0].squareRoot() }, scaled = m.indices.map { i in m.indices.map { m[i][$0] / (size[i] * size[$0]) } }
        guard let a = Small.solve(scaled, (0..<k).map { $0 == 0 ? 1 : 0 }), let b = Small.solve(scaled, (0..<k).map { $0 == 1 ? 1 : 0 }) else { throw TestProblem("Some variables do not vary or are combinations of the others. Leave one out.") }
        let c = -a[1] / (a[0] * b[1]).squareRoot()
        var r = correlationTest(c, count: rows.count, controls: k - 2, side)
        r.estimates = [correlationEstimate(c, Double(rows.count - k + 2), confidence)]
        return r
    }

    /// Kendall's tau-b (1945).
    static func kendall(_ x: [Double], _ y: [Double], _ side: Alternative) throws -> TestResult {
        let n = x.count, m = Double(n)
        try needs(n > 1 && Set(x).count > 1 && Set(y).count > 1, "Both variables must vary.")
        // Counting the exchanges that sort y, once the rows are sorted by x (Knight, 1966).
        let order = x.indices.sorted { (x[$0], y[$0]) < (x[$1], y[$1]) }
        var values = order.map { y[$0] }, spare = values, swaps = 0.0
        func sort(_ low: Int, _ high: Int) {
            guard high - low > 1 else { return }
            let middle = (low + high) / 2
            sort(low, middle)
            sort(middle, high)
            var i = low, j = middle
            for k in low..<high {
                if j >= high || i < middle && values[i] <= values[j] { spare[k] = values[i]; i += 1 } else { spare[k] = values[j]; j += 1; swaps += Double(middle - i) }
            }
            for k in low..<high { values[k] = spare[k] }
        }
        sort(0, n)
        func groups<T: Hashable>(_ v: [T]) -> [Double] { Dictionary(grouping: v) { $0 }.values.map { Double($0.count) } }
        let tx = groups(x), ty = groups(y), both = groups(zip(x, y).map { [$0, $1] })
        func half(_ t: [Double]) -> Double { t.reduce(0) { $0 + $1 * ($1 - 1) / 2 } }
        let whole = m * (m - 1) / 2, s = whole - half(tx) - half(ty) + half(both) - 2 * swaps
        var r = TestResult()
        r.observations = n
        if n < mostExact, half(tx) == 0, half(ty) == 0 {
            // How many orders have each number of exchanges.
            var ways: [Double] = [1]
            for size in 2...n {
                var next = [Double](repeating: 0, count: ways.count + size - 1)
                for (k, w) in ways.enumerated() { for add in 0..<size { next[k + add] += w } }
                ways = next
            }
            let total = ways.reduce(0, +), at = Int(swaps)
            r.rows = [Row(symbol: "T", value: whole - swaps, p: Tail.p(ways[at...].reduce(0, +) / total, ways[...at].reduce(0, +) / total, side))]
            r.notes = [.exact]
        } else {
            func sum(_ t: [Double], _ f: (Double) -> Double) -> Double { t.reduce(0) { $0 + f($1) } }
            let cubic = { (t: Double) in t * (t - 1) * (2 * t + 5) }, triple = { (t: Double) in t * (t - 1) * (t - 2) }
            var variance = (cubic(m) - sum(tx, cubic) - sum(ty, cubic)) / 18 + 2 * half(tx) * half(ty) / (m * (m - 1))
            if n > 2 { variance += sum(tx, triple) * sum(ty, triple) / (9 * m * (m - 1) * (m - 2)) }
            let z = s / variance.squareRoot()
            r.rows = [Row(symbol: "z", value: z, p: Tail.normal(z, side))]
            r.notes = [.approximate]
        }
        r.estimates = [Estimate(quantity: .correlation, value: s / ((whole - half(tx)) * (whole - half(ty))).squareRoot())]
        return r
    }

    // MARK: Normality

    private static func moments(_ s: Sample) throws -> (n: Double, skewness: Double, kurtosis: Double) {
        let m = s.mean, second = s.squares / s.n
        try needs(second > 0, "All values are the same, so the test cannot be calculated.")
        return (s.n, s.values.reduce(0) { $0 + pow($1 - m, 3) } / s.n / pow(second, 1.5), s.values.reduce(0) { $0 + pow($1 - m, 4) } / s.n / (second * second))
    }

    /// Jarque & Bera (1980).
    static func jarqueBera(_ s: Sample) throws -> TestResult {
        try check([s])
        let (n, a, b) = try moments(s), x = n / 6 * (a * a + (b - 3) * (b - 3) / 4)
        var r = TestResult()
        r.observations = s.values.count
        r.rows = [Row(symbol: "JB", value: x, df: [2], p: Distributions.chiSquaredUpperP(x, df: 2))]
        r.estimates = [Estimate(quantity: .skewness, value: a), Estimate(quantity: .excessKurtosis, value: b - 3)]
        return r
    }

    /// The test of skewness of D'Agostino (1970), that of kurtosis of Anscombe & Glynn (1983), and both together (D'Agostino & Pearson, 1973).
    static func dagostino(_ s: Sample) throws -> TestResult {
        try needs(s.values.count >= 20, "This test needs at least 20 values.")
        let (n, a, b) = try moments(s)
        let y = a * ((n + 1) * (n + 3) / (6 * (n - 2))).squareRoot(), b2 = 3 * (n * n + 27 * n - 70) * (n + 1) * (n + 3) / ((n - 2) * (n + 5) * (n + 7) * (n + 9))
        let w2 = -1 + (2 * (b2 - 1)).squareRoot(), delta = 1 / (0.5 * log(w2)).squareRoot(), alpha = (2 / (w2 - 1)).squareRoot(), z1 = delta * asinh(y / alpha)
        let mean = 3 * (n - 1) / (n + 1), variance = 24 * n * (n - 2) * (n - 3) / ((n + 1) * (n + 1) * (n + 3) * (n + 5)), x = (b - mean) / variance.squareRoot()
        let g = 6 * (n * n - 5 * n + 2) / ((n + 7) * (n + 9)) * (6 * (n + 3) * (n + 5) / (n * (n - 2) * (n - 3))).squareRoot(), c = 6 + 8 / g * (2 / g + (1 + 4 / (g * g)).squareRoot())
        let z2 = (1 - 2 / (9 * c) - cbrt((1 - 2 / c) / (1 + x * (2 / (c - 4)).squareRoot()))) / (2 / (9 * c)).squareRoot(), k = z1 * z1 + z2 * z2
        var r = TestResult()
        r.observations = s.values.count
        r.rows = [Row(term: "Skewness and kurtosis", symbol: "K²", value: k, df: [2], p: Distributions.chiSquaredUpperP(k, df: 2)),
                  Row(term: "Skewness", symbol: "z", value: z1, p: Tail.normal(z1)), Row(term: "Kurtosis", symbol: "z", value: z2, p: Tail.normal(z2))]
        r.estimates = [Estimate(quantity: .skewness, value: a), Estimate(quantity: .excessKurtosis, value: b - 3)]
        return r
    }

    private static func standardized(_ s: Sample) throws -> [Double] {
        try needs(s.values.count > 4 && s.squares > 0, "The test needs at least five values, and they must differ.")
        let m = s.mean, sd = s.variance.squareRoot()
        return s.values.sorted().map { ($0 - m) / sd }
    }

    /// Anderson & Darling (1954), with the p-values of D'Agostino & Stephens (1986, table 4.9).
    static func andersonDarling(_ s: Sample) throws -> TestResult {
        let z = try standardized(s), n = s.n
        let a = -n - z.indices.reduce(0.0) { $0 + Double(2 * $1 + 1) / n * (Distributions.logNormalCDF(z[$1]) + Distributions.logNormalCDF(-z[z.count - 1 - $1])) }
        let b = a * (1 + 0.75 / n + 2.25 / (n * n))
        let p = b < 0.2 ? 1 - exp(-13.436 + 101.14 * b - 223.73 * b * b) : b < 0.34 ? 1 - exp(-8.318 + 42.796 * b - 59.938 * b * b)
            : b < 0.6 ? exp(0.9177 - 4.279 * b - 1.38 * b * b) : b < 13 ? exp(1.2937 - 5.709 * b + 0.0186 * b * b) : 0
        var r = TestResult()
        r.observations = s.values.count
        r.rows = [Row(symbol: "A²", value: a, p: p)]
        r.notes = [.approximate]
        return r
    }

    /// Lilliefors (1967), with the p-value of Dallal & Wilkinson (1986), which holds up to 0.1.
    static func lilliefors(_ s: Sample) throws -> TestResult {
        let z = try standardized(s), n = s.n
        let d = z.indices.reduce(0.0) { let f = Distributions.normalCDF(z[$1]); return max($0, Double($1 + 1) / n - f, f - Double($1) / n) }
        let (e, m) = n > 100 ? (d * pow(n / 100, 0.49), 100) : (d, n)
        let p = exp(-7.01256 * e * e * (m + 2.78019) + 2.99587 * e * (m + 2.78019).squareRoot() - 0.122119 + 0.974598 / m.squareRoot() + 1.67997 / m)
        var r = TestResult()
        r.observations = s.values.count
        r.rows = [Row(symbol: "D", value: d, p: p <= 0.1 ? p : nil)]
        r.notes = p <= 0.1 ? [.approximate] : [.largeP]
        return r
    }

    /// Shapiro & Wilk (1965), with the coefficients and p-values of Royston (1995).
    static func shapiroWilk(_ s: Sample) throws -> TestResult {
        let x = s.values.sorted(), count = x.count, n = s.n
        try needs(count >= 3 && x[count - 1] > x[0], "The test needs at least three values, and they must differ.")
        func polynomial(_ c: [Double], _ u: Double) -> Double { c.reversed().reduce(0) { $0 * u + $1 } }
        let m = (1...count).map { Distributions.fastNormalQuantile((Double($0) - 0.375) / (n + 0.25)) }, squares = m.reduce(0) { $0 + $1 * $1 }, u = 1 / n.squareRoot()
        var a = [Double](repeating: 0, count: count)
        if count == 3 { a = [-0.5.squareRoot(), 0, 0.5.squareRoot()] } else {
            let last = polynomial([m[count - 1] / squares.squareRoot(), 0.221157, -0.147981, -2.07119, 4.434685, -2.706056], u)
            let next = polynomial([m[count - 2] / squares.squareRoot(), 0.042981, -0.293762, -1.752461, 5.682633, -3.582633], u), ends = count > 5 ? 2 : 1
            let phi = ends == 2 ? (squares - 2 * m[count - 1] * m[count - 1] - 2 * m[count - 2] * m[count - 2]) / (1 - 2 * last * last - 2 * next * next)
                : (squares - 2 * m[count - 1] * m[count - 1]) / (1 - 2 * last * last)
            for i in 0..<count { a[i] = m[i] / phi.squareRoot() }
            (a[count - 1], a[0]) = (last, -last)
            if ends == 2 { (a[count - 2], a[1]) = (next, -next) }
        }
        let mean = s.mean, w = min(1, pow(zip(a, x).reduce(0) { $0 + $1.0 * ($1.1 - mean) }, 2) / s.squares)
        let p: Double
        if count == 3 { p = max(0, 6 / Double.pi * (asin(w.squareRoot()) - asin(0.75.squareRoot()))) } else {
            var y = log1p(-w), middle: Double, spread: Double
            if count <= 11 {
                let gamma = -2.273 + 0.459 * n
                y = y >= gamma ? .infinity : -log(gamma - y)
                (middle, spread) = (polynomial([0.544, -0.39978, 0.025054, -6.714e-4], n), exp(polynomial([1.3822, -0.77857, 0.062767, -0.0020322], n)))
            } else {
                let l = log(n)
                (middle, spread) = (polynomial([-1.5861, -0.31082, -0.083751, 0.0038915], l), exp(polynomial([-0.4803, -0.082676, 0.0030302], l)))
            }
            p = Tail.normal((y - middle) / spread, .greater)
        }
        var r = TestResult()
        r.observations = count
        r.rows = [Row(symbol: "W", value: w, p: p)]
        r.notes = count > 5000 ? [.tooManyForShapiro] : [.approximate]
        return r
    }
}
