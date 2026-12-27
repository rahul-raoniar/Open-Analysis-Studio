import Foundation

/// How strongly two categorical variables go together, from their table of counts.
public struct Association: Sendable {
    /// Cramér's V (1946): 0 without any relation, and 1 if one variable gives the other away.
    public let cramersV: Double
    /// Theil's U (1970): the share of the uncertainty about the rows that knowing the column takes away, and the other way round.
    public let rowsExplained: Double, columnsExplained: Double
    /// The average of both, weighted by their uncertainty.
    public let symmetricU: Double

    private let counts: [[Double]], rowTotals: [Double], columnTotals: [Double], n: Double
    /// Entropies of the rows, of the columns, and of both together.
    private let rowEntropy: Double, columnEntropy: Double, jointEntropy: Double

    /// Empty rows and columns are left out. Nil unless two of each remain.
    public init?(_ all: [[Double]]) {
        let kept = (all.first ?? []).indices.filter { j in all.contains { $0[j] > 0 } }
        let counts = all.map { row in kept.map { row[$0] } }.filter { $0.contains { $0 > 0 } }
        guard counts.count > 1, kept.count > 1 else { return nil }
        let rows = counts.map { $0.reduce(0, +) }, columns = kept.indices.map { j in counts.reduce(0) { $0 + $1[j] } }, n = rows.reduce(0, +)
        func entropy(_ x: [Double]) -> Double { -x.reduce(0) { $1 > 0 ? $0 + $1 / n * log($1 / n) : $0 } }
        var square = 0.0
        for i in rows.indices {
            for j in columns.indices {
                let expected = rows[i] * columns[j] / n, d = counts[i][j] - expected
                square += d * d / expected
            }
        }
        cramersV = min(1, (square / (n * Double(min(rows.count, columns.count) - 1))).squareRoot())
        (rowEntropy, columnEntropy, jointEntropy) = (entropy(rows), entropy(columns), entropy(counts.flatMap { $0 }))
        // Rounding can put the information a little outside its limits.
        let shared = min(rowEntropy, columnEntropy, max(0, rowEntropy + columnEntropy - jointEntropy))
        (rowsExplained, columnsExplained, symmetricU) = (shared / rowEntropy, shared / columnEntropy, 2 * shared / (rowEntropy + columnEntropy))
        (self.counts, rowTotals, columnTotals, self.n) = (counts, rows, columns, n)
    }

    /// From the derivatives of each coefficient by the shares of the cells.
    var standardErrors: (rows: Double, columns: Double, symmetric: Double) {
        let both = rowEntropy + columnEntropy
        var a = 0.0, b = 0.0, c = 0.0
        for i in rowTotals.indices {
            for j in columnTotals.indices where counts[i][j] > 0 {
                let count = counts[i][j], row = log(rowTotals[i] / n), column = log(columnTotals[j] / n), cell = log(count / n)
                let x = rowEntropy * (cell - column) + (columnEntropy - jointEntropy) * row
                let y = columnEntropy * (cell - row) + (rowEntropy - jointEntropy) * column
                let z = jointEntropy * (row + column) - both * cell
                a += count * x * x
                b += count * y * y
                c += count * z * z
            }
        }
        return (a.squareRoot() / (n * rowEntropy * rowEntropy), b.squareRoot() / (n * columnEntropy * columnEntropy), 2 * c.squareRoot() / (n * both * both))
    }
}
