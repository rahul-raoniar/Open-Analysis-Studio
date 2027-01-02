import Foundation
import OASCore
import OASData

/// Something about the clusters that makes standard errors too small.
public enum ClusterWarning: Equatable, Sendable {
    case fewClusters(Int)
    /// A category that occurs in few clusters.
    case fewClustersWith(String, Int)
    /// A category in a single cluster has no standard error.
    case oneCluster(String)
}

/// Covariance that allows for related rows within clusters; Docs/Maths.md, section 32.
enum ClusterCovariance {
    /// c·H⁻¹(Σ s s′)H⁻¹, (264). `scores` has a column for each parameter, and `factor` is c.
    static func matrix(inverse: Matrix, scores: Matrix, clusters: [Int], count: Int, factor: Double, backend: any LinearAlgebraBackend) -> Matrix {
        var sums = Matrix(rows: count, columns: scores.columns)
        for j in 0..<scores.columns { for (i, g) in clusters.enumerated() { sums[g, j] += scores[i, j] } }
        // The product of a matrix with its own transpose stays symmetric.
        let half = backend.multiply(sums, transposeA: false, inverse, transposeB: false)
        let v = backend.multiply(half, transposeA: true, half, transposeB: false)
        return Matrix(rows: v.rows, columns: v.columns, columnMajor: v.storage.map { $0 * factor })
    }

    /// (266): nil if there are more coefficients than G − 1, or if they cannot be told apart.
    static func test(_ places: [Int], _ b: [Double], _ v: Matrix, clusters: Int, backend: any LinearAlgebraBackend) -> SignificanceTest? {
        let h = places.count
        guard h > 0, h < clusters, places.allSatisfy({ v[$0, $0] > 0 }) else { return nil }
        // On the scale of the standard errors, so that the units of the variables do not matter.
        let se = places.map { v[$0, $0].squareRoot() }, z = zip(places, se).map { b[$0] / $1 }
        var r = Matrix(rows: h, columns: h)
        for i in 0..<h { for j in 0..<h { r[i, j] = v[places[i], places[j]] / (se[i] * se[j]) } }
        guard let l = backend.cholesky(r), (0..<h).allSatisfy({ l[$0, $0] > 1e-6 }) else { return nil }
        // z′R⁻¹z is the squared length of L⁻¹z.
        var u = z
        for i in 0..<h {
            for j in 0..<i { u[i] -= l[i, j] * u[j] }
            u[i] /= l[i, i]
        }
        return SignificanceTest(f: u.reduce(0) { $0 + $1 * $1 } / Double(h), df: h, residualDF: clusters - 1)
    }
}

extension Estimator {
    /// The gradient of each row's log-likelihood in every parameter, a row for each.
    func rowScores(_ p: [Double]) -> Matrix {
        let index = index(p), extra = Array(p.dropFirst(design.x.columns))
        func scores(_ rows: some RowLikelihood) -> Matrix {
            let evaluator = rows.evaluator(extra)!
            let all = index.indices.map { evaluator.derivatives(row: $0, index: index[$0]) }
            return Matrix(columns: (0..<design.x.columns).map { j in all.enumerated().map { design.x[$0, j] * $1.index } }
                + (rows.extraCount == 0 ? [] : [all.map(\.dA)]))
        }
        switch family {
        case .logit, .probit: return scores(BinaryRows(y: design.y, link: BinaryLink(family)!))
        case .poisson: return scores(PoissonRows(design.y))
        case .negativeBinomial: return scores(NegativeBinomialRows(design.y))
        default: preconditionFailure("\(family) has no clustered errors")
        }
    }
}

extension Design {
    /// The clusters in which a column is not 0.
    private func clusters(with column: Int) -> Int { Set(clusters.indices.filter { x[$0, column] != 0 }.map { clusters[$0] }).count }

    /// The columns without a usable standard error, because a category is in a single cluster.
    var unsupportedColumns: Set<Int> {
        guard let count = clusterCount else { return [] }
        var result: Set<Int> = []
        for term in terms where !term.isNumeric {
            let alone = term.columns.filter { clusters(with: $0) == 1 }
            result.formUnion(clustersAtReference(term) == 1 && count > 1 ? Array(term.columns) : alone)
        }
        for product in products {
            for column in product.columns {
                let factors = product.factors(of: column)
                let isCategory = !product.first.isNumeric || !product.second.isNumeric
                if result.contains(factors.first) || result.contains(factors.second) || isCategory && clusters(with: column) == 1 { result.insert(column) }
            }
        }
        return result
    }

    private func clustersAtReference(_ term: Term) -> Int {
        Set(clusters.indices.filter { i in term.columns.allSatisfy { x[i, $0] == 0 } }.map { clusters[$0] }).count
    }

    /// How many columns hold the levels of units that lie within one cluster each; (278).
    func nestedColumns(_ units: DataColumn.ID?) -> Int {
        guard let term = terms.first(where: { $0.id == units }), clusterCount != nil else { return 0 }
        // The cluster of each unit, with the reference first.
        var own = [Int?](repeating: nil, count: term.columns.count + 1), unit = [Int](repeating: 0, count: clusters.count)
        for (k, j) in term.columns.enumerated() { for i in clusters.indices where x[i, j] == 1 { unit[i] = k + 1 } }
        for (i, g) in clusters.enumerated() {
            if let old = own[unit[i]], old != g { return 0 }
            own[unit[i]] = g
        }
        return term.columns.count
    }

    /// The fewest clusters that need no warning, and the same for those with a category. From the trials in Docs/Maths.md, section 32.
    public static let enoughClusters = 30, enoughWithCategory = 10

    /// Why the standard errors may be too small. The variable that forms the clusters is left out: its categories each have one.
    public var clusterWarnings: [ClusterWarning] {
        guard let count = clusterCount else { return [] }
        var result: [ClusterWarning] = count < Self.enoughClusters ? [.fewClusters(count)] : []
        for term in terms where !term.isNumeric && term.name != clusterVariable && !comparisonParts.contains(term.id) {
            // The reference counts too: few clusters without an intervention are as bad as few with it.
            let all = [("\(term.name) = \(term.reference!)", clustersAtReference(term))] + term.columns.map { (label($0), clusters(with: $0)) }
            for (name, own) in all where own < Self.enoughWithCategory {
                result.append(own == 1 ? .oneCluster(name) : .fewClustersWith(name, own))
            }
        }
        return result
    }
}
