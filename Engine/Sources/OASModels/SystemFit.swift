import Foundation
import OASCore

/// What a model of several series gives beside the results for the first of them.
public struct SeriesSystem: Sendable, Codable {
    /// Johansen's tests of at most `rank` long-run relations.
    public struct RankTest: Sendable, Codable, Identifiable {
        public let rank: Int, eigenvalue: Double
        /// The trace test and the test of the largest eigenvalue, each with its limits at 10%, 5% and 1%.
        public let trace: Double, traceLimits: [Double], largest: Double, largestLimits: [Double]
        public var id: Int { rank }
    }
    /// Granger (1969): do earlier values of one series help to predict another?
    public struct Influence: Sendable, Codable, Identifiable {
        public let id: Int, cause: Int, effect: Int
        public let statistic: Double, df: Int, errorDF: Int, pValue: Double
    }
    /// What a shock of one standard deviation to one series does to another, from the same time on.
    public struct Response: Sendable, Codable, Identifiable {
        public let id: Int, shock: Int, effect: Int
        public let values: [Double], lower: [Double], upper: [Double]
    }
    public let names: [String]
    /// For error correction the lags of the changes.
    public let lags: Int
    /// The number of long-run relations. Nil for a model of the levels.
    public let rank: Int?
    public let rankTests: [RankTest]
    public let influences: [Influence]
    public let responses: [Response]
    /// The part of the variance of each forecast that comes from the shocks to each series: by series, by steps, by shock.
    public let shares: [[[Double]]]
    /// Between the errors of the same time.
    public let correlations: [[Double]]
    /// Of all series but the first.
    public let forecasts: [[SeriesForecast]]
    public let aicc: Double

    /// Whether every list has the length that the screens count on.
    func fits(_ k: Int, _ horizon: Int) -> Bool {
        names.count == k && forecasts.count == k - 1 && forecasts.allSatisfy { $0.count == horizon } && correlations.count == k && correlations.allSatisfy { $0.count == k } && responses.count == k * k && shares.count == k
            && responses.allSatisfy { (0..<k).contains($0.shock) && (0..<k).contains($0.effect) && $0.values.count == $0.lower.count && $0.values.count == $0.upper.count } && shares.allSatisfy { $0.allSatisfy { $0.count == k } }
            && influences.allSatisfy { (0..<k).contains($0.cause) && (0..<k).contains($0.effect) } && rankTests.allSatisfy { $0.traceLimits.count == 3 && $0.largestLimits.count == 3 }
    }
}

/// Vector autoregression (Sims 1980; Lütkepohl 2005) and vector error correction (Johansen 1995), by least squares and reduced rank regression.
struct SystemFit {
    private static let backend = LinearAlgebra.defaultBackend
    private static func times(_ a: Matrix, _ b: Matrix, flipA: Bool = false, flipB: Bool = false) -> Matrix { backend.multiply(a, transposeA: flipA, b, transposeB: flipB) }

    let names: [String], lags: Int, rank: Int?
    /// By variable.
    let y: [[Double]]
    let first: Int
    let equations: [Tests.LeastSquares]
    /// The coefficients of the levels, one matrix for each lag, and the variance of their columns in units of the errors.
    let constant: [Double], levels: [Matrix], spread: Matrix
    /// Of the errors, divided by the degrees of freedom and by the number of values.
    let sigma: Matrix, likelySigma: Matrix
    let estimates: [SeriesEstimate]
    let rankTests: [SeriesSystem.RankTest]
    let parameterCount: Int
    var isRankDoubtful = false

    var k: Int { y.count }
    var count: Int { y[0].count - first }
    var df: Int { count - equations[0].coefficients.count }
    var logLikelihood: Double { Self.logLikelihood(likelySigma, count) }
    var aicc: Double { Self.aicc(logLikelihood, parameterCount, k, count) }

    private static func logLikelihood(_ s: Matrix, _ n: Int) -> Double {
        guard let l = backend.cholesky(s) else { return .nan }
        let size = (0..<s.rows).reduce(0) { $0 + 2 * log(l[$1, $1]) }
        return -Double(n) / 2 * (Double(s.rows) * (log(2 * .pi) + 1) + size)
    }
    /// Hurvich & Tsai (1993).
    private static func aicc(_ l: Double, _ parameters: Int, _ k: Int, _ n: Int) -> Double {
        let perEquation = (Double(parameters) - Double(k * (k + 1)) / 2) / Double(k), rest = Double(n) - perEquation - Double(k) - 1
        return rest > 0 ? -2 * l + 2 * Double(n) * Double(parameters) / rest : .infinity
    }

    private static func cross(_ e: [[Double]], _ n: Double) -> Matrix {
        var s = Matrix(rows: e.count, columns: e.count)
        for a in e.indices { for b in 0...a { let v = zip(e[a], e[b]).reduce(0) { $0 + $1.0 * $1.1 } / n; s[a, b] = v; s[b, a] = v } }
        return s
    }

    private static func series(_ data: SeriesData) throws -> [[Double]] {
        guard !data.predictors.isEmpty else { throw SeriesProblem("Choose at least one more series.") }
        guard data.predictors.count <= 7 else { throw SeriesProblem("Choose at most 8 series together.") }
        if data.usesLogarithm, let i = data.predictors.firstIndex(where: { $0.contains { $0 <= 0 } }) { throw SeriesProblem("The logarithm needs values above 0, and “\(data.predictorNames[i])” has others.") }
        return [data.values] + (data.usesLogarithm ? data.predictors.map { $0.map { log($0) } } : data.predictors)
    }

    private static func solve(_ x: [[Double]], _ y: [[Double]]) throws -> [Tests.LeastSquares] {
        guard y[0].count > x.count + y.count + 2 else { throw SeriesProblem("The series are too short for this model. Each has \(y[0].count) usable values for \(x.count) coefficients. Use fewer lags or fewer series.") }
        let fits = try y.map { v in
            guard let fit = try? Tests.LeastSquares(x, v) else { throw SeriesProblem("Some of the series, or their earlier values, are exact combinations of the others. Leave one out, or use fewer lags.") }
            return fit
        }
        // No errors, or errors of one series that follow from those of the others.
        var s = cross(fits.map(\.residuals), Double(y[0].count))
        for i in y.indices { guard s[i, i] > 1e-20 * y[i].reduce(0, { max($0, abs($1)) }) else { throw SeriesProblem("The model explains every value exactly, so there is nothing left to estimate.") } }
        let d = y.indices.map { s[$0, $0].squareRoot() }
        for i in y.indices { for j in y.indices { s[i, j] /= d[i] * d[j] } }
        guard let l = backend.cholesky(s), y.indices.allSatisfy({ l[$0, $0] > 1e-5 }) else { throw SeriesProblem("The errors of one series follow exactly from those of the others. Leave one out.") }
        return fits
    }

    private static func rows(_ part: SeriesEstimate.Part, _ group: String, _ names: [String], _ b: [Double], _ se: [Double], df: Int?, from id: Int) -> [SeriesEstimate] {
        let reach = df.map { Distributions.studentTwoSidedQuantile(0.05, df: Double($0)) } ?? Distributions.normalQuantile(0.975)
        return names.indices.map { i in
            let z = b[i] / se[i], p = df.map { Distributions.studentTwoSidedP(z, df: Double($0)) } ?? Distributions.normalTwoSidedP(z)
            return SeriesEstimate(id: id + i, part: part, name: names[i], value: b[i], standardError: se[i], statistic: z, pValue: p, lower: b[i] - reach * se[i], upper: b[i] + reach * se[i], group: group)
        }
    }

    // MARK: Vector autoregression

    private static func past(_ y: [[Double]], _ p: Int, from first: Int) -> [[Double]] {
        let rows = first..<y[0].count
        return [[Double](repeating: 1, count: rows.count)] + (1..<(p + 1)).flatMap { l in y.map { v in rows.map { v[$0 - l] } } }
    }

    init(_ data: SeriesData, lags p: Int) throws {
        guard p >= 1 else { throw SeriesProblem("The model needs at least one lag.") }
        y = try Self.series(data)
        guard p < data.count / 2 else { throw SeriesProblem("The series are too short for this many lags. Each has \(data.count) values.") }
        (names, lags, rank, first, rankTests) = ([data.name] + data.predictorNames, p, nil, p, [])
        let k = y.count, n = data.count - p
        equations = try Self.solve(Self.past(y, p, from: p), y.map { Array($0[p...]) })
        let fits = equations, df = n - k * p - 1
        constant = fits.map { $0.coefficients[0] }
        levels = (0..<p).map { l in
            var a = Matrix(rows: k, columns: k)
            for i in 0..<k { for j in 0..<k { a[i, j] = fits[i].coefficients[1 + l * k + j] } }
            return a
        }
        var q = Matrix(rows: k * p, columns: k * p)
        for i in 0..<(k * p) { for j in 0..<(k * p) { q[i, j] = fits[0].inverse[1 + i][1 + j] } }
        spread = q
        (sigma, likelySigma) = (Self.cross(fits.map(\.residuals), Double(df)), Self.cross(fits.map(\.residuals), Double(n)))
        let all = names, terms = ["Constant"] + (1...p).flatMap { l in all.map { "\($0), lag \(l)" } }
        estimates = fits.enumerated().flatMap { i, f in Self.rows(.regression, all[i], terms, f.coefficients, f.standardErrors, df: df, from: i * terms.count) }
        parameterCount = k * (k * p + 1) + k * (k + 1) / 2
    }

    /// The numbers of lags from `least` up, compared over the same values.
    static func compare(_ data: SeriesData, from least: Int = 1) throws -> [(lags: Int, parameters: Int, aicc: Double)] {
        let y = try series(data), k = y.count
        // At least three values for each coefficient of an equation.
        let most = max(least, min(max(8, (data.suggestedSeason ?? 1) <= 12 ? (data.suggestedSeason ?? 1) + 1 : 8), (data.count - 3) / (3 * k + 1)))
        guard most < data.count / 2 else { throw SeriesProblem("The series are too short for this model. Each has \(data.count) values.") }
        let outcome = y.map { Array($0[most...]) }, n = data.count - most
        let scores = (least...most).compactMap { p -> (Int, Int, Double)? in
            guard let fits = try? solve(past(y, p, from: most), outcome) else { return nil }
            let parameters = k * (k * p + 1) + k * (k + 1) / 2, score = aicc(logLikelihood(cross(fits.map(\.residuals), Double(n)), n), parameters, k, n)
            return score.isFinite ? (p, parameters, score) : nil
        }
        guard !scores.isEmpty else { _ = try solve(past(y, least, from: most), outcome); throw SeriesProblem("The series are too short for this model. Each has \(data.count) values.") }
        return scores.sorted { $0.2 < $1.2 }
    }

    // MARK: Vector error correction

    /// 10%, 5% and 1% limits for 1 to 8 series that are left, with a constant (MacKinnon, Haug & Michelis 1999).
    static let traceLimits: [[Double]] = [[2.7055, 3.8415, 6.6349], [13.4294, 15.4943, 19.9349], [27.0669, 29.7961, 35.4628], [44.4929, 47.8545, 54.6815], [65.8202, 69.8189, 77.8202], [91.109, 95.7542, 104.9637], [120.3673, 125.6185, 135.9825], [153.6341, 159.529, 171.0905]]
    static let largestLimits: [[Double]] = [[2.7055, 3.8415, 6.6349], [12.2971, 14.2639, 18.52], [18.8928, 21.1314, 25.865], [25.1236, 27.5858, 32.7172], [31.2379, 33.8777, 39.3693], [37.2786, 40.0763, 45.8662], [43.2947, 46.2299, 52.3069], [49.2855, 52.3622, 58.6634]]

    /// `lags` changes before the present one, and `rank` long-run relations. Nil for the rank takes the number that the trace test finds at 5%.
    init(_ data: SeriesData, changes lags: Int, rank wanted: Int?) throws {
        guard lags >= 0 else { throw SeriesProblem("The number of lags cannot be below 0.") }
        let y = try Self.series(data), k = y.count, first = lags + 1, rows = first..<max(first, data.count), names = [data.name] + data.predictorNames
        guard first < data.count / 2 else { throw SeriesProblem("The series are too short for this many lags. Each has \(data.count) values.") }
        if let wanted { guard (0..<k).contains(wanted) else { throw SeriesProblem("With \(k) series there can be 0 to \(k - 1) long-run relations.") } }
        let d = y.map { v in rows.map { v[$0] - v[$0 - 1] } }, before = y.map { v in rows.map { v[$0 - 1] } }, n = rows.count
        let short = [[Double](repeating: 1, count: n)] + (1..<first).flatMap { l in y.map { v in rows.map { v[$0 - l] - v[$0 - l - 1] } } }

        // Reduced rank regression (Johansen 1988).
        let r0 = try Self.solve(short, d).map(\.residuals), r1 = try Self.solve(short, before).map(\.residuals)
        func product(_ a: [[Double]], _ b: [[Double]]) -> Matrix {
            var m = Matrix(rows: a.count, columns: b.count)
            for i in a.indices { for j in b.indices { m[i, j] = zip(a[i], b[j]).reduce(0) { $0 + $1.0 * $1.1 } / Double(n) } }
            return m
        }
        let collinear = SeriesProblem("The series are exact combinations of each other. Leave one out.")
        guard let l0 = Self.backend.cholesky(product(r0, r0)), let l1 = Self.backend.cholesky(product(r1, r1)) else { throw collinear }
        // With L the factors of both, the squares of the singular values of L0⁻¹S01L1⁻ᵀ.
        let half = Self.backend.solveTriangular(l0, lower: true, transpose: false, product(r0, r1)), turned = Self.backend.solveTriangular(l1, lower: true, transpose: false, half.transposed)
        let (values, vectors) = try Self.backend.symmetricEigen(Self.times(turned, turned, flipB: true))
        let order = values.indices.sorted { values[$0] > values[$1] }, lambda = order.map { min(max(values[$0], 0), 1 - 1e-15) }
        rankTests = (0..<k).map { r in
            SeriesSystem.RankTest(rank: r, eigenvalue: lambda[r], trace: -Double(n) * lambda[r...].reduce(0) { $0 + log1p(-$1) }, traceLimits: Self.traceLimits[k - r - 1], largest: -Double(n) * log1p(-lambda[r]), largestLimits: Self.largestLimits[k - r - 1])
        }
        let found = rankTests.first { $0.trace < $0.traceLimits[1] }?.rank ?? k, r = wanted ?? min(found, k - 1)
        isRankDoubtful = found == k

        // The relations, with the first series in the first one, and so on.
        var beta = Matrix(rows: k, columns: r)
        if r > 0 {
            let all = Self.backend.solveTriangular(l1, lower: true, transpose: true, vectors)
            let raw = (0..<k).map { i in (0..<r).map { all[i, order[$0]] } }
            guard let inverse = Self.inverse(Array(raw[0..<r])) else { throw SeriesProblem("The long-run relations cannot be solved for the first \(r) series. Put the series in another order.") }
            for i in 0..<k { for j in 0..<r { beta[i, j] = i < r ? (i == j ? 1 : 0) : (0..<r).reduce(0) { $0 + raw[i][$1] * inverse[$1][j] } } }
        }
        let gaps = (0..<r).map { j in (0..<n).map { t in (0..<k).reduce(0) { $0 + beta[$1, j] * before[$1][t] } } }
        let fits = try Self.solve([short[0]] + gaps + short.dropFirst(), d), columns = 1 + r + k * lags, df = n - columns
        equations = fits
        constant = fits.map { $0.coefficients[0] }
        sigma = Self.cross(fits.map(\.residuals), Double(df))
        let likely = Self.cross(fits.map(\.residuals), Double(n))
        likelySigma = likely

        // The same model in levels: every regressor but the constant is a combination of them.
        var mix = Matrix(rows: r + k * lags, columns: k * first)
        for j in 0..<r { for i in 0..<k { mix[j, i] = beta[i, j] } }
        for l in 0..<lags { for i in 0..<k { mix[r + l * k + i, l * k + i] = 1; mix[r + l * k + i, (l + 1) * k + i] = -1 } }
        levels = (0..<first).map { l in
            var a = Matrix(rows: k, columns: k)
            for i in 0..<k { for j in 0..<k { a[i, j] = (l == 0 && i == j ? 1 : 0) + (0..<(columns - 1)).reduce(0) { $0 + fits[i].coefficients[1 + $1] * mix[$1, l * k + j] } } }
            return a
        }
        var q = Matrix(rows: columns - 1, columns: columns - 1)
        for i in 0..<(columns - 1) { for j in 0..<(columns - 1) { q[i, j] = fits[0].inverse[1 + i][1 + j] } }
        spread = columns == 1 ? Matrix(rows: k * first, columns: k * first) : Self.times(Self.times(mix, q, flipA: true), mix)

        var list: [SeriesEstimate] = []
        if r > 0, let l = Self.backend.cholesky(likely) {
            var alpha = Matrix(rows: k, columns: r)
            for i in 0..<k { for j in 0..<r { alpha[i, j] = fits[i].coefficients[1 + j] } }
            let w = Self.backend.solveTriangular(l, lower: true, transpose: false, alpha), rest = Array(r1[r...])
            let size = Self.times(w, w, flipA: true), cross = product(rest, rest)
            guard let a = Self.inverse((0..<r).map { i in (0..<r).map { size[i, $0] } }), let b = Self.inverse((0..<(k - r)).map { i in (0..<(k - r)).map { cross[i, $0] } }) else { throw collinear }
            for j in 0..<r { list += Self.rows(.longRun, names[j], Array(names[r...]), (r..<k).map { -beta[$0, j] }, (0..<(k - r)).map { (a[j][j] * b[$0][$0] / Double(n)).squareRoot() }, df: nil, from: list.count) }
            for i in 0..<k { list += Self.rows(.adjustment, names[i], (0..<r).map { "Gap of \(names[$0])" }, Array(fits[i].coefficients[1..<(1 + r)]), Array(fits[i].standardErrors[1..<(1 + r)]), df: df, from: list.count) }
        }
        let terms = ["Constant"] + (1..<(lags + 1)).flatMap { l in names.map { "Change of \($0), lag \(l)" } }, places = [0] + Array((1 + r)..<max(1 + r, columns))
        for i in 0..<k { list += Self.rows(.shortRun, names[i], terms, places.map { fits[i].coefficients[$0] }, places.map { fits[i].standardErrors[$0] }, df: df, from: list.count) }
        estimates = list
        (self.names, self.lags, rank, self.y, self.first) = (names, lags, r, y, first)
        parameterCount = k * (1 + k * lags) + k * r + (k - r) * r + k * (k + 1) / 2
    }

    /// Gauss–Jordan. Nil if there is none.
    private static func inverse(_ m: [[Double]]) -> [[Double]]? {
        let n = m.count
        var a = m.enumerated().map { i, row in row + (0..<n).map { $0 == i ? 1 : 0 } }
        let size = m.joined().reduce(0) { max($0, abs($1)) }
        for i in 0..<n {
            let pivot = (i..<n).max { abs(a[$0][i]) < abs(a[$1][i]) }!
            a.swapAt(i, pivot)
            guard abs(a[i][i]) > 1e-13 * size else { return nil }
            let f = a[i][i]
            for c in 0..<(2 * n) { a[i][c] /= f }
            for r in 0..<n where r != i { let g = a[r][i]; for c in 0..<(2 * n) { a[r][c] -= g * a[i][c] } }
        }
        return a.map { Array($0[n...]) }
    }

    // MARK: Results

    /// The size of the largest inverse root, from powers of the companion matrix.
    var largestRoot: Double {
        let p = levels.count
        var a = Matrix(rows: k * p, columns: k * p)
        for l in 0..<p { for i in 0..<k { for j in 0..<k { a[i, l * k + j] = levels[l][i, j] } } }
        for i in k..<max(k, k * p) { a[i, i - k] = 1 }
        var size = 0.0, weight = 1.0
        for _ in 0..<60 {
            let m = a.storage.reduce(0) { max($0, abs($1)) }
            guard m > 0 else { return 0 }
            size += weight * log(m)
            for j in 0..<a.columns { for i in 0..<a.rows { a[i, j] /= m } }
            a = Self.times(a, a)
            weight /= 2
        }
        return exp(size)
    }

    /// The effects of errors on the values some steps later.
    private func effects(_ steps: Int) -> [Matrix] {
        var phi = [Matrix.identity(k)]
        for h in 1..<max(2, steps + 1) {
            var m = Matrix(rows: k, columns: k)
            for l in 1...min(h, levels.count) { let t = Self.times(phi[h - l], levels[l - 1]); for i in 0..<k { for j in 0..<k { m[i, j] += t[i, j] } } }
            phi.append(m)
        }
        return phi
    }

    private func responses(_ steps: Int, _ phi: [Matrix], _ theta: [Matrix]) -> [SeriesSystem.Response] {
        let p = levels.count, z = Distributions.normalQuantile(0.975), n = Double(count)
        return (0..<(k * k)).map { id in
            let j = id / k, i = id % k
            // The regressors some steps after the shock: the responses of then and of the steps before.
            let state = (0..<max(1, steps)).map { s in (0..<p).flatMap { l in (0..<k).map { s >= l ? theta[s - l][$0, j] : 0 } } }
            let products = state.map { v in (0..<(k * p)).map { a in (0..<(k * p)).reduce(0) { $0 + spread[a, $1] * v[$1] } } }
            let values = (0...steps).map { theta[$0][i, j] }
            let deviations = (0...steps).map { h -> Double in
                // From the coefficients, and from the factor of the errors (Lütkepohl 2005, proposition 3.6).
                var v = (theta[h][i, j] * theta[h][i, j] / 2 + ((j + 1)..<max(j + 1, k)).reduce(0) { $0 + theta[h][i, $1] * theta[h][i, $1] }) / n
                for a in 0..<h { for b in 0..<h {
                    var middle = 0.0
                    for c in 0..<k { middle += theta[a][i, c] * theta[b][i, c] }
                    v += middle * zip(state[h - 1 - a], products[h - 1 - b]).reduce(0) { $0 + $1.0 * $1.1 }
                } }
                return max(0, v).squareRoot()
            }
            return .init(id: id, shock: j, effect: i, values: values, lower: zip(values, deviations).map { $0 - z * $1 }, upper: zip(values, deviations).map { $0 + z * $1 })
        }
    }

    /// Hosking (1980), with the correction for short series.
    private var portmanteau: SeriesCheck? {
        let e = equations.map(\.residuals), n = count, most = max(lags + 3, min(10, n / 5)), p = levels.count
        guard most < n / 2, let l = Self.backend.cholesky(likelySigma) else { return nil }
        var q = 0.0
        for h in 1...most {
            var c = Matrix(rows: k, columns: k)
            for i in 0..<k { for j in 0..<k { var s = 0.0; for t in h..<n { s += e[i][t] * e[j][t - h] }; c[i, j] = s / Double(n) } }
            // tr(C′Σ⁻¹CΣ⁻¹) is the sum of squares of L⁻¹CL⁻ᵀ.
            let a = Self.backend.solveTriangular(l, lower: true, transpose: false, c), b = Self.backend.solveTriangular(l, lower: true, transpose: false, a.transposed)
            q += Double(n * n) / Double(n - h) * b.storage.reduce(0) { $0 + $1 * $1 }
        }
        let df = rank.map { k * k * (most - p + 1) - k * $0 } ?? k * k * (most - p)
        return SeriesCheck(kind: .relatedErrorsOfAll(lags: most, df: df), statistic: q, pValue: Distributions.chiSquaredUpperP(q, df: Double(df)))
    }

    func parts(_ data: SeriesData, _ horizon: Int) -> SeriesFit.Parts {
        let steps = min(24, max(12, horizon)), phi = effects(max(steps, horizon)), factor = Self.backend.cholesky(sigma)!
        let theta = phi.map { Self.times($0, factor) }
        // The variance of the forecasts of each series, by the series whose shocks they come from.
        var sums = [[Double]](repeating: [Double](repeating: 0, count: k), count: k), variances: [[Double]] = [], shares = [[[Double]]](repeating: [], count: k)
        for h in 0..<max(steps, horizon) {
            for i in 0..<k { for j in 0..<k { sums[i][j] += theta[h][i, j] * theta[h][i, j] } }
            variances.append(sums.map { $0.reduce(0, +) })
            if h < steps { for i in 0..<k { shares[i].append(sums[i].map { $0 / variances[h][i] }) } }
        }
        var path = y
        for _ in 0..<horizon {
            let t = path[0].count
            let next = (0..<k).map { i in levels.enumerated().reduce(constant[i]) { s, a in (0..<k).reduce(s) { $0 + a.element[i, $1] * path[$1][t - 1 - a.offset] } } }
            for i in 0..<k { path[i].append(next[i]) }
        }
        let z80 = Distributions.normalQuantile(0.9), z95 = Distributions.normalQuantile(0.975), back: (Double) -> Double = data.usesLogarithm ? { exp($0) } : { $0 }
        func forecasts(_ i: Int) -> [(mean: Double, deviation: Double)] { (0..<horizon).map { (path[i][data.count + $0], variances[$0][i].squareRoot()) } }
        let others = (1..<k).map { i in
            forecasts(i).enumerated().map { h, f in
                SeriesForecast(id: h + 1, label: data.label(ahead: h + 1), place: data.place(ahead: h + 1), mean: back(f.mean), lower80: back(f.mean - z80 * f.deviation), upper80: back(f.mean + z80 * f.deviation), lower95: back(f.mean - z95 * f.deviation), upper95: back(f.mean + z95 * f.deviation))
            }
        }
        var influences: [SeriesSystem.Influence] = []
        if rank == nil {
            for effect in 0..<k { for cause in 0..<k where cause != effect {
                let at = (0..<lags).map { 1 + $0 * k + cause }, f = equations[effect], b = at.map { f.coefficients[$0] }, s = f.squares / Double(df)
                guard let inverse = Self.inverse(at.map { a in at.map { f.inverse[a][$0] * s } }) else { continue }
                let w = b.indices.reduce(0) { r, i in b.indices.reduce(r) { $0 + b[i] * inverse[i][$1] * b[$1] } } / Double(lags)
                influences.append(.init(id: influences.count, cause: cause, effect: effect, statistic: w, df: lags, errorDF: df, pValue: Distributions.fUpperP(w, df1: Double(lags), df2: Double(df))))
            } }
        }
        let deviations = (0..<k).map { sigma[$0, $0].squareRoot() }
        let system = SeriesSystem(names: names, lags: lags, rank: rank, rankTests: rankTests, influences: influences, responses: responses(steps, phi, theta), shares: shares,
                                  correlations: (0..<k).map { i in (0..<k).map { sigma[i, $0] / deviations[i] / deviations[$0] } }, forecasts: others, aicc: aicc)
        let name = rank.map { $0 == 0 ? "VAR of the changes, \(lags) \(lags == 1 ? "lag" : "lags")" : "VECM, \(lags) \(lags == 1 ? "lag" : "lags"), \($0) \($0 == 1 ? "relation" : "relations")" } ?? "VAR(\(lags))"
        let blank = [Double?](repeating: nil, count: first), e = equations[0], mean = y[0][first...].reduce(0, +) / Double(count), total = y[0][first...].reduce(0) { $0 + ($1 - mean) * ($1 - mean) }
        var parts = SeriesFit.Parts(model: rank.map { .vectorCorrection(lags: lags, rank: $0) } ?? .vectorAutoregression(lags: lags), name: name, estimates: estimates, logLikelihood: logLikelihood, parameterCount: parameterCount, observations: count, variance: sigma[0, 0],
                                    fitted: blank + zip(y[0][first...], e.residuals).map { $0 - $1 }, residuals: blank + e.residuals.map { $0 }, forecasts: forecasts(0), fittedLags: 0, season: data.suggestedSeason ?? 1)
        parts.degreesOfFreedom = df
        parts.rSquared = 1 - e.squares / total
        parts.checks = portmanteau.map { [$0] } ?? []
        parts.system = system
        if rank == nil {
            let root = largestRoot
            parts.figures = [.init(kind: .largestRoot, value: root)]
            if root >= 1 { parts.warnings.append(.systemWanders) }
        } else if isRankDoubtful { parts.warnings.append(.systemStaysAroundLevels) }
        return parts
    }
}
