import Foundation
import OASCore

/// The random effects of a model: which columns of the design matrix have an effect that differs between groups.
struct RandomStructure: Sendable {
    /// Column 0, the constant, stands for the random intercept. In the multinomial model the columns are counted once for each category
    /// but the base, as the coefficients are.
    var columns: [Int]
    let isCorrelated: Bool
    /// Of the multinomial model only: the number of columns of the design matrix.
    var width: Int?
    /// Of the zero-inflated models only: the number of columns of the design matrix. The columns of the extra-zero part are counted on
    /// from there, as its coefficients are.
    var zeroStart: Int?
    var isByPart: Bool { zeroStart != nil }
    func isInZeros(_ column: Int) -> Bool { zeroStart.map { column >= $0 } ?? false }
    /// Random intercepts alone, in either part or in both.
    var hasOnlyIntercepts: Bool { columns.allSatisfy { $0 == 0 || $0 == zeroStart } }

    /// A random intercept alone, in a model with one index.
    var isIntercept: Bool { width == nil && !isByPart && columns == [0] }
    /// Effects of different parts are independent.
    var covariance: RandomCovariance {
        isByPart ? RandomCovariance(parts: columns.map { isInZeros($0) ? 1 : 0 }, isCorrelated: isCorrelated)
            : RandomCovariance(size: columns.count, isCorrelated: isCorrelated)
    }
}

/// The covariance matrix Σ = ΓΓ′ of a group's random effects, by the entries of its Cholesky
/// factor Γ. Docs/Maths.md, (44).
struct RandomCovariance: Sendable {
    /// Number of random effects.
    let size: Int
    /// The estimated entries of Γ, row by row. Independent effects have only those on the diagonal.
    let entries: [(row: Int, column: Int)]

    init(size: Int, isCorrelated: Bool) {
        self.init([Bool](repeating: isCorrelated, count: size))
    }

    /// Only the effects marked true are correlated, with each other.
    init(_ isCorrelated: [Bool]) {
        size = isCorrelated.count
        entries = isCorrelated.indices.flatMap { row in
            (0...row).filter { $0 == row || isCorrelated[row] && isCorrelated[$0] }.map { (row, $0) }
        }
    }

    /// Only effects of the same part are correlated.
    init(parts: [Int], isCorrelated: Bool) {
        size = parts.count
        entries = parts.indices.flatMap { row in (0...row).filter { $0 == row || isCorrelated && parts[$0] == parts[row] }.map { (row, $0) } }
    }

    func position(_ row: Int, _ column: Int) -> Int? { entries.firstIndex { $0.row == row && $0.column == column } }

    /// Γ, whose diagonal is estimated on the log scale.
    func factor(_ p: some Collection<Double>) -> [[Double]] {
        var factor = [[Double]](repeating: [Double](repeating: 0, count: size), count: size)
        for (e, value) in zip(entries, p) { factor[e.row][e.column] = e.row == e.column ? exp(value) : value }
        return factor
    }

    /// The parameters that give this Γ.
    func parameters(_ factor: [[Double]]) -> [Double] {
        entries.map { $0.row == $0.column ? log(factor[$0.row][$0.row]) : factor[$0.row][$0.column] }
    }

    /// The parameters that give this Σ, which may be singular. Independent effects use its diagonal.
    func parameters(covariance s: [[Double]]) -> [Double] {
        var l = [[Double]](repeating: [Double](repeating: 0, count: size), count: size)
        for i in 0..<size {
            for j in 0...i where position(i, j) != nil {
                let rest = s[i][j] - (0..<j).reduce(0) { $0 + l[i][$1] * l[j][$1] }
                if i == j { l[i][i] = rest > 1e-12 * s[i][i] ? rest.squareRoot() : 0 }
                else { l[i][j] = l[j][j] > 0 ? rest / l[j][j] : 0 }
            }
        }
        return parameters(l)
    }

    /// Σ
    static func product(_ factor: [[Double]]) -> [[Double]] {
        factor.map { a in factor.map { b in zip(a, b).reduce(0) { $0 + $1.0 * $1.1 } } }
    }
}

/// How far the random effects spread the index of one row between groups. All averages over the groups
/// depend on the row through its index and `deviation` alone. Docs/Maths.md, (57) to (61).
struct RandomSpread: Sendable {
    let columns: [Int]
    let covariance: RandomCovariance
    let factor: [[Double]]
    /// Σ
    let matrix: [[Double]]

    /// `p` holds all parameters of the model; the entries of Γ come last.
    init(_ structure: RandomStructure, _ p: [Double]) { self.init(columns: structure.columns, structure.covariance, p) }

    init(columns: [Int], _ covariance: RandomCovariance, _ p: [Double]) {
        self.columns = columns
        self.covariance = covariance
        factor = covariance.factor(p.suffix(covariance.entries.count))
        matrix = RandomCovariance.product(factor)
    }

    struct Row {
        /// s
        let deviation: Double
        /// The derivatives of s²/2 in the entries of Γ, with which an average changes by its second derivative in the index.
        let weights: [Double]
        /// The variables with random effects, and c = Γ′z.
        let z: [Double], loads: [Double]
    }

    /// `x` gives the row's value in a column of the design matrix.
    func row(_ x: (Int) -> Double) -> Row {
        let z = columns.map(x), size = z.count
        let loads = (0..<size).map { m in (m..<size).reduce(0) { $0 + factor[$1][m] * z[$1] } }
        let weights = covariance.entries.map { inner($0) * z[$0.row] * loads[$0.column] }
        return Row(deviation: loads.reduce(0) { $0 + $1 * $1 }.squareRoot(), weights: weights, z: z, loads: loads)
    }

    /// The chain rule for the logarithm on the diagonal.
    private func inner(_ entry: (row: Int, column: Int)) -> Double { entry.row == entry.column ? factor[entry.row][entry.row] : 1 }

    /// How fast s²/2 grows with the variable in design column `j`, g in (60), and the derivatives of that
    /// in the entries of Γ. Nil if the variable has no random effect.
    func growth(_ row: Row, column j: Int) -> (value: Double, byEntry: [Double])? {
        guard let k = columns.firstIndex(of: j) else { return nil }
        let value = zip(matrix[k], row.z).reduce(0) { $0 + $1.0 * $1.1 }
        return (value, covariance.entries.map { e in
            inner(e) * ((e.row == k ? row.loads[e.column] : 0) + factor[k][e.column] * row.z[e.row])
        })
    }

    /// σ of each effect and the derivatives of its logarithm in the entries of Γ; (52).
    func deviation(_ k: Int) -> (value: Double, byEntry: [Double]) {
        let variance = matrix[k][k]
        return (variance.squareRoot(), covariance.entries.map { $0.row == k ? inner($0) * factor[k][$0.column] / variance : 0 })
    }

    /// The correlation of two effects and its derivatives; (53).
    func correlation(_ k: Int, _ l: Int) -> (value: Double, byEntry: [Double]) {
        let scale = (matrix[k][k] * matrix[l][l]).squareRoot(), r = matrix[k][l] / scale
        return (r, covariance.entries.map { e in
            guard e.row == k || e.row == l else { return 0 }
            let other = e.row == k ? l : k
            return inner(e) * (factor[other][e.column] / scale - r * factor[e.row][e.column] / matrix[e.row][e.row])
        })
    }
}
