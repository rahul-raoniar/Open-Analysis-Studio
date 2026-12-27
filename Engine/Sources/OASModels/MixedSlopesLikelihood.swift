import Foundation
import OASCore

/// Linear regression with up to three random effects for each group, by maximum likelihood; Docs/Maths.md,
/// section 4. Parameters are b, log σₑ and the entries of Δ = Γ/σₑ, whose diagonal is on the log scale.
///
/// The random effects move the rows of a group only within the space of its random-effect variables, which has
/// at most three dimensions. What lies outside that space is summed over all groups once.
struct MixedSlopesLikelihood: GroupedObjective {
    /// A group's rows seen from inside that space. Fewer than three dimensions are filled up with zeros.
    private struct Group {
        /// R
        var z: Square
        /// F = Q′X, then Q′y.
        var data: [SIMD3<Double>]
    }

    private let k: Int
    private let rowCount: Double
    private let covariance: RandomCovariance
    /// W, the cross-products of (X, y) outside those spaces.
    private let within: [Double]
    private let groups: [Group]
    /// Rows left when each group gives up one for every dimension of its space.
    let freeRows: Int

    var parameterCount: Int { k + 1 + covariance.entries.count }

    /// `z` holds the variables with random effects. `y` should be least-squares residuals, so that b starts near zero.
    init(x: Matrix, z: Matrix, isCorrelated: Bool, y: [Double], groups membership: [Int], count: Int) {
        k = x.columns
        rowCount = Double(y.count)
        covariance = RandomCovariance(size: z.columns, isCorrelated: isCorrelated)
        let m = k + 1, columns = (0..<x.columns).map(x.column) + [y], effects = (0..<z.columns).map(z.column)
        var members = [[Int]](repeating: [], count: count)
        for (i, g) in membership.enumerated() { members[g].append(i) }
        var within = [Double](repeating: 0, count: m * m), dimensions = 0
        groups = members.map { rows in
            // Orthonormal directions, one variable after the other. The second pass removes what rounding left.
            var directions: [[Double]] = []
            for effect in effects {
                var v = rows.map { effect[$0] }
                let length = Self.dot(v, v)
                for _ in 0..<2 {
                    for q in directions {
                        let share = Self.dot(q, v)
                        for i in v.indices { v[i] -= share * q[i] }
                    }
                }
                let rest = Self.dot(v, v)
                if rest > 1e-20 * length { directions.append(v.map { $0 / rest.squareRoot() }) }
            }
            dimensions += directions.count
            var group = Group(z: Square(), data: [])
            for (j, effect) in effects.enumerated() {
                let own = rows.map { effect[$0] }
                for (d, q) in directions.enumerated() { group.z[d, j] = Self.dot(q, own) }
            }
            let outside = columns.map { column in
                var own = rows.map { column[$0] }, inside = SIMD3<Double>.zero
                for _ in 0..<2 {
                    for (d, q) in directions.enumerated() {
                        let share = Self.dot(q, own)
                        inside[d] += share
                        for i in own.indices { own[i] -= share * q[i] }
                    }
                }
                group.data.append(inside)
                return own
            }
            for a in 0..<m { for b in 0...a { within[a * m + b] += Self.dot(outside[a], outside[b]) } }
            return group
        }
        for a in 0..<m { for b in 0..<a { within[b * m + a] = within[a * m + b] } }
        self.within = within
        freeRows = y.count - dimensions
    }

    private static func dot(_ a: [Double], _ b: [Double]) -> Double {
        var sum = 0.0
        for i in a.indices { sum += a[i] * b[i] }
        return sum
    }

    func value(at p: [Double]) -> Double { evaluate(p, derivatives: 0).value }
    func gradient(at p: [Double]) -> [Double] { evaluate(p, derivatives: 1).gradient }
    func hessian(at p: [Double]) -> Matrix { evaluate(p, derivatives: 2).hessian }

    /// Δ, filled up with zeros.
    private func factor(_ entries: some Collection<Double>) -> Square {
        var square = Square()
        for (row, values) in covariance.factor(entries).enumerated() {
            for (column, value) in values.enumerated() { square[row, column] = value }
        }
        return square
    }

    /// B⁻¹ and log |B| of a group; (70).
    private func inverse(_ group: Group, _ psi: Square) -> (matrix: Square, logDeterminant: Double) {
        let (inverse, determinant) = (Square.identity + group.z * psi * group.z.transposed).inverse
        return (inverse, log(determinant))
    }

    /// The best b and log σₑ for these entries of Δ; (76). Nil if they cannot be computed.
    func best(entries: [Double], backend: any LinearAlgebraBackend) -> [Double]? {
        let start = [Double](repeating: 0, count: k + 1) + entries
        let at = evaluate(start, derivatives: 2)
        let information = Matrix(columns: (0..<k).map { j in (0..<k).map { -at.hessian[$0, j] } })
        guard let inverse = try? LinearAlgebra.inversePositiveDefinite(information, backend: backend) else { return nil }
        let b = (0..<k).map { i in (0..<k).reduce(0) { $0 + inverse[i, $1] * at.gradient[$1] } }
        let sum = evaluate(b + [0] + entries, derivatives: 0).squares
        return sum > 0 && sum.isFinite ? b + [0.5 * log(sum / rowCount)] : nil
    }

    /// The variance of b that treats the variance parameters as known; (79).
    func coefficientCovariance(at p: [Double], backend: any LinearAlgebraBackend) throws -> Matrix {
        let h = hessian(at: p)
        return try LinearAlgebra.inversePositiveDefinite(Matrix(columns: (0..<k).map { j in (0..<k).map { -h[$0, j] } }), backend: backend)
    }

    /// (77)
    func effects(at p: [Double]) -> [[Double]] {
        let delta = factor(p.dropFirst(k + 1)), psi = delta * delta.transposed
        return groups.map { group in
            let effect = psi * (group.z.transposed * (inverse(group, psi).matrix * residual(group, p)))
            return (0..<covariance.size).map { effect[$0] }
        }
    }

    /// Whether something is left of y when both the groups and x are taken out; otherwise σₑ would fall to zero.
    func varies(comparedWith outcome: [Double], backend: any LinearAlgebraBackend) -> Bool {
        let m = k + 1, total = Self.dot(outcome, outcome)
        // Variables that do not vary within groups have nothing but rounding errors here, so they are skipped.
        let sizes = (0..<k).map { a in groups.reduce(within[a * m + a]) { $0 + ($1.data[a] * $1.data[a]).sum() } }
        var rest = within
        for a in 0..<k where rest[a * m + a] > 1e-12 * sizes[a] {
            for b in 0..<m where b != a {
                let share = rest[b * m + a] / rest[a * m + a]
                for j in 0..<m { rest[b * m + j] -= share * rest[a * m + j] }
            }
        }
        // The subtractions above are accurate to about 1e-15 of what they start from.
        return rest[k * m + k] > max(1e-20 * total, 1e-12 * within[k * m + k])
    }

    /// How fast the likelihood rises with the variances at zero: the trace of (54) for equal ones.
    func slopeAtZero(_ p: [Double]) -> Double {
        let variance = exp(2 * p[k])
        return groups.reduce(0) { sum, group in
            let u = group.z.transposed * residual(group, p)
            return sum + (u * u).sum() / variance - (group.z.transposed * group.z).trace
        }
    }

    private func residual(_ group: Group, _ p: [Double]) -> SIMD3<Double> {
        var e = group.data[k]
        for a in 0..<k { e -= group.data[a] * p[a] }
        return e
    }

    /// (71) and (73) to (75). `squares` is S.
    private func evaluate(_ p: [Double], derivatives: Int) -> (value: Double, squares: Double, gradient: [Double], hessian: Matrix) {
        let m = k + 1, size = covariance.entries.count, total = parameterCount
        let variance = exp(2 * p[k]), delta = factor(p.dropFirst(m)), psi = delta * delta.transposed
        // Residual = (X, y)·c
        let c = p.prefix(k).map { -$0 } + [1]
        let wc = (0..<m).map { a in (0..<m).reduce(0.0) { $0 + within[a * m + $1] * c[$1] } }
        var squares = zip(wc, c).reduce(0) { $0 + $1.0 * $1.1 }, logs = 0.0
        var gradient = [Double](repeating: 0, count: total)
        let order = derivatives > 1 ? total : 0
        var h = Matrix(rows: order, columns: order)

        // Ψ differentiated once and twice; (72).
        var first: [Square] = [], steps: [Square] = [], second: [Square] = []
        if derivatives > 0 {
            for entry in covariance.entries {
                var step = Square()
                step[entry.row, entry.column] = entry.row == entry.column ? delta[entry.row, entry.row] : 1
                let half = step * delta.transposed
                steps.append(step)
                first.append(half + half.transposed)
            }
        }
        if derivatives > 1 {
            for a in 0..<size {
                for b in 0..<size {
                    let half = steps[a] * steps[b].transposed, entry = covariance.entries[a]
                    second.append(half + half.transposed + (a == b && entry.row == entry.column ? first[a] : Square()))
                }
            }
            for a in 0..<k { for b in 0..<k { h[a, b] = -within[a * m + b] / variance } }
        }
        if derivatives > 0 { for a in 0..<k { gradient[a] = wc[a] / variance } }

        for group in groups {
            let (inverse, logDeterminant) = inverse(group, psi), e = residual(group, p), weighted = inverse * e
            squares += (e * weighted).sum()
            logs += logDeterminant
            guard derivatives > 0 else { continue }
            let u = group.z.transposed * weighted, turned = inverse * group.z, spread = group.z.transposed * turned
            for a in 0..<k { gradient[a] += (group.data[a] * weighted).sum() / variance }
            let moved = first.map { $0 * u }
            for a in 0..<size {
                let own = (u * moved[a]).sum() / variance
                gradient[m + a] += 0.5 * (own - spread.trace(timesSymmetric: first[a]))
                if derivatives > 1 { h[k, m + a] -= own }
            }
            guard derivatives > 1 else { continue }
            for b in 0..<k {
                let column = inverse * group.data[b]
                for a in 0...b { h[a, b] -= (group.data[a] * column).sum() / variance }
            }
            for a in 0..<size {
                let column = turned * moved[a]
                for j in 0..<k { h[j, m + a] -= (group.data[j] * column).sum() / variance }
            }
            let products = first.map { spread * $0 }
            for a in 0..<size {
                for b in a..<size {
                    let both = second[a * size + b]
                    h[m + a, m + b] += 0.5 * ((products[a] * products[b]).trace - spread.trace(timesSymmetric: both))
                        + (0.5 * (u * (both * u)).sum() - (moved[a] * (spread * moved[b])).sum()) / variance
                }
            }
        }
        let value = -0.5 * (rowCount * (log(2 * .pi) + 2 * p[k]) + logs + squares / variance)
        if derivatives > 0 { gradient[k] = squares / variance - rowCount }
        if derivatives > 1 {
            h[k, k] = -2 * squares / variance
            for a in 0..<k { h[a, k] = -2 * gradient[a] }
            for a in 0..<total { for b in 0..<a { h[a, b] = h[b, a] } }
        }
        return (value, squares, gradient, h)
    }

    // MARK: From Δ to Γ

    /// The parameters with the entries of Γ in place of those of Δ, and how they change with the latter; (78).
    static func absolute(_ p: [Double], _ covariance: RandomCovariance) -> (parameters: [Double], jacobian: Matrix) {
        let first = p.count - covariance.entries.count, scale = exp(p[first - 1])
        var all = p, jacobian = Matrix(rows: p.count, columns: p.count)
        for j in 0..<first { jacobian[j, j] = 1 }
        for (e, entry) in covariance.entries.enumerated() {
            let j = first + e, isDiagonal = entry.row == entry.column
            all[j] = isDiagonal ? p[j] + p[first - 1] : p[j] * scale
            jacobian[j, j] = isDiagonal ? 1 : scale
            jacobian[j, first - 1] = isDiagonal ? 1 : all[j]
        }
        return (all, jacobian)
    }

    /// The opposite direction.
    static func relative(_ p: [Double], _ covariance: RandomCovariance) -> [Double] {
        let first = p.count - covariance.entries.count
        var all = p
        for (e, entry) in covariance.entries.enumerated() {
            all[first + e] = entry.row == entry.column ? p[first + e] - p[first - 1] : p[first + e] * exp(-p[first - 1])
        }
        return all
    }
}

/// A 3 by 3 matrix, kept off the heap because there are several for each group.
private struct Square {
    private var first = SIMD3<Double>.zero, second = SIMD3<Double>.zero, third = SIMD3<Double>.zero

    static var identity: Square {
        var one = Square()
        for d in 0..<3 { one[d, d] = 1 }
        return one
    }

    /// One column.
    subscript(_ column: Int) -> SIMD3<Double> {
        get { column == 0 ? first : column == 1 ? second : third }
        set {
            switch column {
            case 0: first = newValue
            case 1: second = newValue
            default: third = newValue
            }
        }
    }

    subscript(_ row: Int, _ column: Int) -> Double {
        get { self[column][row] }
        set { self[column][row] = newValue }
    }

    var transposed: Square {
        var t = Square()
        t.first = SIMD3(first.x, second.x, third.x)
        t.second = SIMD3(first.y, second.y, third.y)
        t.third = SIMD3(first.z, second.z, third.z)
        return t
    }

    var trace: Double { first.x + second.y + third.z }

    /// The trace of the product with a symmetric matrix.
    func trace(timesSymmetric other: Square) -> Double {
        (first * other.first + second * other.second + third * other.third).sum()
    }

    /// The inverse, by cofactors, of a matrix I + a positive semidefinite one, and its determinant.
    var inverse: (Square, Double) {
        func cross(_ a: SIMD3<Double>, _ b: SIMD3<Double>) -> SIMD3<Double> {
            SIMD3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x)
        }
        var rows = Square()
        rows.first = cross(second, third)
        rows.second = cross(third, first)
        rows.third = cross(first, second)
        let determinant = (first * rows.first).sum()
        rows.first /= determinant
        rows.second /= determinant
        rows.third /= determinant
        return (rows.transposed, determinant)
    }

    static func * (a: Square, v: SIMD3<Double>) -> SIMD3<Double> { a.first * v.x + a.second * v.y + a.third * v.z }

    static func * (a: Square, b: Square) -> Square {
        var product = Square()
        product.first = a * b.first
        product.second = a * b.second
        product.third = a * b.third
        return product
    }

    static func + (a: Square, b: Square) -> Square {
        var sum = Square()
        sum.first = a.first + b.first
        sum.second = a.second + b.second
        sum.third = a.third + b.third
        return sum
    }
}
