import Foundation
import OASCore

/// A test of what a model takes for granted: that hazard ratios stay the same over time, or that an effect is the same at every step of an ordered scale.
public struct AssumptionTest: Sendable {
    public enum Kind: Sendable { case proportionalHazards, parallelLines }
    public struct Variable: Sendable, Identifiable {
        public let id: Int
        public let name: String
        public let test: SignificanceTest
    }
    /// A coefficient in separate models for each step of an ordered scale.
    public struct Step: Sendable, Identifiable {
        public let id: Int
        public let name: String
        /// One for each boundary between categories, from the lowest.
        public let values: [Double]
    }
    public let kind: Kind
    public let overall: SignificanceTest
    public let variables: [Variable]
    public var steps: [Step] = []

    /// Nil for models without such an assumption, with random effects or parameters, and where the test cannot be calculated.
    init?(_ design: Design, _ spec: ModelSpecification, _ parameters: [Double], backend: any LinearAlgebraBackend = LinearAlgebra.defaultBackend) {
        guard spec.effects == .none, design.random == nil, design.randomParameters == nil, design.x.columns > 1 else { return nil }
        // The terms count columns with the constant, which neither model has.
        let terms = design.terms.map { (name: $0.name, columns: $0.columns.map { $0 - 1 }) }
        let x = Matrix(columns: (1..<design.x.columns).map(design.x.column), rows: design.x.rows), p = x.columns
        let found: (overall: SignificanceTest, tests: [SignificanceTest], steps: [[Double]])?
        switch spec.family {
        case .cox:
            kind = .proportionalHazards
            found = Self.proportionalHazards(x, design.y, design.events ?? [], Array(parameters.prefix(p)), terms.map(\.columns), backend)
        case .orderedLogit, .orderedProbit:
            guard design.categories.count > 2 else { return nil }
            kind = .parallelLines
            found = Self.parallelLines(design, BinaryLink(spec.family)!, terms.map(\.columns), backend)
        default: return nil
        }
        guard let found else { return nil }
        overall = found.overall
        variables = terms.indices.map { Variable(id: $0, name: terms[$0].name, test: found.tests[$0]) }
        if !found.steps.isEmpty {
            let names = design.terms.flatMap { t in t.levels.isEmpty ? [t.name] : t.levels.map { "\(t.name) = \($0)" } }
            steps = names.indices.map { j in Step(id: j, name: names[j], values: found.steps.map { $0[j] }) }
        }
    }

    /// u′ A⁻¹ u as a χ² with as many degrees of freedom as u has numbers.
    private static func wald(_ u: [Double], _ a: Matrix, df: Int, _ backend: any LinearAlgebraBackend) -> SignificanceTest? {
        guard let inverse = try? LinearAlgebra.inversePositiveDefinite(a, backend: backend) else { return nil }
        var s = 0.0
        for i in u.indices { for j in u.indices { s += u[i] * inverse[i, j] * u[j] } }
        return s.isFinite ? SignificanceTest(likelihoodRatio: s, df: df) : nil
    }

    // MARK: Proportional hazards

    /// The score test of θ = 0 if the effect of a variable is β + θ g(t) (Cox 1972; Grambsch & Therneau 1994), with g(t) = 1 − S(t−), the share of durations that had ended before, by Kaplan & Meier.
    private static func proportionalHazards(_ x: Matrix, _ times: [Double], _ events: [Double], _ b: [Double], _ terms: [[Int]], _ backend: any LinearAlgebraBackend) -> (SignificanceTest, [SignificanceTest], [[Double]])? {
        let n = times.count, p = b.count
        guard events.count == n else { return nil }
        let order = times.indices.sorted { times[$0] < times[$1] }
        var groups: [Range<Int>] = [], start = 0
        while start < n {
            var end = start
            while end < n, times[order[end]] == times[order[start]] { end += 1 }
            groups.append(start..<end)
            start = end
        }
        let counts = groups.map { g in g.count { events[order[$0]] == 1 } }, total = Double(counts.reduce(0, +))
        // The level of g makes no difference, so its mean over the events is taken off for accuracy.
        var share = 1.0
        var g = groups.indices.map { k -> Double in
            defer { share *= 1 - Double(counts[k]) / Double(n - groups[k].lowerBound) }
            return 1 - share
        }
        let mean = zip(g, counts).reduce(0) { $0 + $1.0 * Double($1.1) } / total
        g = g.map { $0 - mean }

        // In units of their spread around the mean, so that no column is too large for the sums.
        let columns = (0..<p).map { j -> [Double] in
            let c = x.column(j), m = c.reduce(0, +) / Double(n), s = (c.reduce(0) { $0 + ($1 - m) * ($1 - m) } / Double(n)).squareRoot()
            return c.map { ($0 - m) / s }
        }
        let index = (0..<n).map { i in (0..<p).reduce(0.0) { $0 + b[$1] * x[i, $1] } }, largest = index.max()!
        var score = [Double](repeating: 0, count: 2 * p), information = Matrix(rows: 2 * p, columns: 2 * p)
        var risk = 0.0, risk1 = [Double](repeating: 0, count: p), risk2 = [Double](repeating: 0, count: p * p)
        for k in groups.indices.reversed() {
            var tied = 0.0, tied1 = [Double](repeating: 0, count: p), tied2 = [Double](repeating: 0, count: p * p)
            for place in groups[k] {
                let i = order[place], w = exp(index[i] - largest), ended = events[i] == 1
                risk += w
                if ended { tied += w }
                for a in 0..<p {
                    let v = w * columns[a][i]
                    risk1[a] += v
                    if ended { tied1[a] += v; score[a] += columns[a][i]; score[p + a] += g[k] * columns[a][i] }
                    for c in 0..<p { let q = v * columns[c][i]; risk2[a * p + c] += q; if ended { tied2[a * p + c] += q } }
                }
            }
            // Efron's share of the tied rows that still count.
            for l in 0..<counts[k] {
                let f = Double(l) / Double(counts[k]), sum = risk - f * tied
                let middle = (0..<p).map { (risk1[$0] - f * tied1[$0]) / sum }
                for a in 0..<p {
                    score[a] -= middle[a]
                    score[p + a] -= g[k] * middle[a]
                    for c in 0..<p {
                        let v = (risk2[a * p + c] - f * tied2[a * p + c]) / sum - middle[a] * middle[c]
                        information[a, c] += v
                        information[p + a, c] += g[k] * v
                        information[a, p + c] += g[k] * v
                        information[p + a, p + c] += g[k] * g[k] * v
                    }
                }
            }
        }
        func test(_ extra: [Int]) -> SignificanceTest? {
            let kept = Array(0..<p) + extra.map { $0 + p }
            return wald(kept.map { score[$0] }, Matrix(columns: kept.map { c in kept.map { information[$0, c] } }, rows: kept.count), df: extra.count, backend)
        }
        let each = terms.compactMap(test)
        guard each.count == terms.count, let all = test(Array(0..<p)) else { return nil }
        return (all, each, [])
    }

    // MARK: Parallel lines

    /// The test of Brant (1990): separate models of y > c for each boundary c, whose coefficients are compared with the covariance between the models.
    private static func parallelLines(_ design: Design, _ link: BinaryLink, _ terms: [[Int]], _ backend: any LinearAlgebraBackend) -> (SignificanceTest, [SignificanceTest], [[Double]])? {
        let n = design.y.count, k = design.x.columns, p = k - 1, models = design.categories.count - 1
        // In units of their size, for accuracy.
        let sizes = (0..<k).map { j in (design.x.column(j).reduce(0) { $0 + $1 * $1 } / Double(n)).squareRoot() }
        let x = Matrix(columns: (0..<k).map { j in design.x.column(j).map { $0 / sizes[j] } }, rows: n)
        var b: [[Double]] = [], chance: [[Double]] = [], factor: [[Double]] = []
        for c in 1...models {
            let y = design.y.map { $0 >= Double(c) ? 1.0 : 0 }
            let found = Optimizer(backend: backend).maximize(BinaryLikelihood(x: x, y: y, link: link, backend: backend), from: [Double](repeating: 0, count: k))
            // One step of the scale may be predicted exactly, and then it has no coefficients.
            guard found.converged else { return nil }
            let index = (0..<n).map { i in (0..<k).reduce(0.0) { $0 + x[i, $1] * found.parameters[$1] } }, share = index.map(link.probability)
            b.append(found.parameters)
            chance.append(share)
            factor.append((0..<n).map { link.density(index[$0]) / (share[$0] * link.probability(-index[$0])) })
        }
        /// X′WX with the expected products of the scores of two models. If y is above the higher boundary, it is above the lower one.
        func products(_ c: Int, _ d: Int) -> Matrix {
            let w = (0..<n).map { i in factor[c][i] * factor[d][i] * chance[max(c, d)][i] * (1 - chance[min(c, d)][i]) }
            return weightedCrossProduct(x, w, x, backend)
        }
        let inverses = (0..<models).compactMap { try? LinearAlgebra.inversePositiveDefinite(products($0, $0), backend: backend) }
        guard inverses.count == models else { return nil }
        // The differences between the later models and the first one.
        var v = [[Matrix]]()
        for c in 0..<models {
            v.append((0..<models).map { d in
                if c == d { return inverses[c] }
                let half = backend.multiply(inverses[c], transposeA: false, products(c, d), transposeB: false)
                return backend.multiply(half, transposeA: false, inverses[d], transposeB: false)
            })
        }
        func test(_ columns: [Int]) -> SignificanceTest? {
            let pairs = (1..<models).flatMap { c in columns.map { (c, $0 + 1) } }
            let u = pairs.map { b[$0.0][$0.1] - b[0][$0.1] }
            let a = Matrix(columns: pairs.map { d, j in pairs.map { c, i in v[c][d][i, j] - v[0][d][i, j] - v[c][0][i, j] + v[0][0][i, j] } }, rows: pairs.count)
            return wald(u, a, df: pairs.count, backend)
        }
        let each = terms.compactMap(test)
        guard each.count == terms.count, let all = test(Array(0..<p)) else { return nil }
        return (all, each, b.map { row in (1..<k).map { row[$0] / sizes[$0] } })
    }
}
