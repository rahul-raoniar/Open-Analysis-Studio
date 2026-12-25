import Foundation
import OASCore

/// Linear regression with a random intercept for each group, y = Xb + u + e, by maximum
/// likelihood (Laird & Ware, 1982; Pinheiro & Bates, "Mixed-Effects Models in S and S-PLUS",
/// ch. 2). Parameters are b, log σᵤ and log σₑ.
///
/// With v = σₑ² and D = v + nσᵤ² for a group of n rows, the group's log-likelihood splits
/// into parts within and between groups:
///   −½ [n log 2π + (n−1) log v + log D + W/v + B/D]
/// where W is the sum of squared residuals around their group mean and B is n times the
/// squared group mean. Only sums over the rows are needed, so each step is fast.
struct MixedLikelihood: Objective {
    private struct Group {
        var count = 0.0
        /// Means of the columns of X, then of y.
        var means: [Double]
    }

    let parameterCount: Int
    private let groups: [Group]
    private let rowCount: Double
    /// Cross-products of (X, y) around the group means, summed over all rows.
    private let within: [Double]
    private let k: Int
    let groupsVary: Bool

    /// `y` should be least-squares residuals, so that b starts near zero.
    init(_ x: Matrix, _ y: [Double], groups membership: [Int], count: Int) {
        k = x.columns
        parameterCount = k + 2
        rowCount = Double(y.count)
        let m = k + 1, columns = (0..<x.columns).map(x.column) + [y]
        var groups = [Group](repeating: Group(means: [Double](repeating: 0, count: m)), count: count)
        for i in y.indices {
            groups[membership[i]].count += 1
            for j in 0..<m { groups[membership[i]].means[j] += columns[j][i] }
        }
        for g in groups.indices { for j in 0..<m { groups[g].means[j] /= groups[g].count } }
        var within = [Double](repeating: 0, count: m * m), row = [Double](repeating: 0, count: m)
        for i in y.indices {
            for j in 0..<m { row[j] = columns[j][i] - groups[membership[i]].means[j] }
            for a in 0..<m { for b in 0...a { within[a * m + b] += row[a] * row[b] } }
        }
        for a in 0..<m { for b in 0..<a { within[b * m + a] = within[a * m + b] } }
        // The slope of the likelihood in the between-group variance, at zero.
        let variance = y.reduce(0) { $0 + $1 * $1 } / Double(y.count)
        let slope = groups.reduce(0) { sum, g in
            let total = g.count * g.means[m - 1]
            return sum + total * total / variance - g.count
        }
        groupsVary = slope > 0
        self.groups = groups
        self.within = within
    }

    func value(at p: [Double]) -> Double { evaluate(p, derivatives: 0).value }
    func gradient(at p: [Double]) -> [Double] { evaluate(p, derivatives: 1).gradient }
    func hessian(at p: [Double]) -> Matrix { evaluate(p, derivatives: 2).hessian }

    private func evaluate(_ p: [Double], derivatives: Int) -> (value: Double, gradient: [Double], hessian: Matrix) {
        let m = k + 1, t = exp(2 * p[k]), v = exp(2 * p[k + 1])
        // Residual = (X, y)·c
        let c = p.prefix(k).map { -$0 } + [1]
        let wc = (0..<m).map { a in (0..<m).reduce(0.0) { $0 + within[a * m + $1] * c[$1] } }
        let w = zip(wc, c).reduce(0) { $0 + $1.0 * $1.1 }
        let free = rowCount - Double(groups.count)
        var value = -0.5 * (rowCount * log(2 * .pi) + free * log(v) + w / v)
        var gradient = [Double](repeating: 0, count: k + 2)
        var h = Matrix(rows: derivatives > 1 ? k + 2 : 0, columns: derivatives > 1 ? k + 2 : 0)

        // Derivatives in v with D held fixed, then those in D group by group.
        let dv = -0.5 * (free / v - w / (v * v)), dvv = -0.5 * (-free / (v * v) + 2 * w / (v * v * v))
        gradient[k + 1] = dv * 2 * v
        for a in 0..<k { gradient[a] = wc[a] / v }
        if derivatives > 1 {
            h[k + 1, k + 1] = dvv * 4 * v * v + dv * 4 * v
            for a in 0..<k {
                h[a, k + 1] = -2 * wc[a] / v
                for b in 0..<k { h[a, b] = -within[a * m + b] / v }
            }
        }
        for g in groups {
            let n = g.count, d = v + n * t
            let mean = zip(g.means, c).reduce(0) { $0 + $1.0 * $1.1 }, between = n * mean * mean
            value -= 0.5 * (log(d) + between / d)
            guard derivatives > 0 else { continue }
            let dd = -0.5 * (1 / d - between / (d * d)), ddd = -0.5 * (-1 / (d * d) + 2 * between / (d * d * d))
            let du = 2 * n * t, de = 2 * v  // slopes of D in log σᵤ and log σₑ
            gradient[k] += dd * du
            gradient[k + 1] += dd * de
            for a in 0..<k { gradient[a] += n * g.means[a] * mean / d }
            guard derivatives > 1 else { continue }
            h[k, k] += ddd * du * du + dd * 2 * du
            h[k + 1, k + 1] += ddd * de * de + dd * 2 * de
            h[k, k + 1] += ddd * du * de
            for a in 0..<k {
                let cross = -n * g.means[a] * mean / (d * d)
                h[a, k] += cross * du
                h[a, k + 1] += cross * de
                for b in 0..<k { h[a, b] -= n * g.means[a] * g.means[b] / d }
            }
        }
        if derivatives > 1 {
            for a in 0..<k { for b in [k, k + 1] { h[b, a] = h[a, b] } }
            h[k + 1, k] = h[k, k + 1]
        }
        return (value, gradient, h)
    }
}
