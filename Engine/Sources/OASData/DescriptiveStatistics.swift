import Foundation

/// Statistics of the values that are present in a numeric column.
public struct NumericSummary: Sendable, Equatable {
    public let count: Int
    public let mean: Double
    /// With n − 1 in the denominator; nil for a single value.
    public let standardDeviation: Double?
    public let minimum: Double
    public let lowerQuartile: Double
    public let median: Double
    public let upperQuartile: Double
    public let maximum: Double
    /// Third central moment over the 3/2 power of the second, as Stata reports it.
    /// Nil if every value is the same.
    public let skewness: Double?

    /// Nil if there are no values.
    public init?(_ values: [Double]) {
        guard !values.isEmpty else { return nil }
        let x = values.sorted(), n = Double(x.count), low = x[0], high = x[x.count - 1]
        // Averaging the distance from one value keeps digits when all are large and close together.
        let mean = low + x.reduce(0) { $0 + ($1 - low) } / n
        var squares = 0.0, cubes = 0.0
        for value in x {
            let d = value - mean
            squares += d * d
            cubes += d * d * d
        }
        count = x.count
        self.mean = mean
        standardDeviation = x.count > 1 ? (squares / (n - 1)).squareRoot() : nil
        minimum = low
        lowerQuartile = Self.quantile(0.25, x)
        median = Self.quantile(0.5, x)
        upperQuartile = Self.quantile(0.75, x)
        maximum = high
        skewness = high > low ? cubes / n / pow(squares / n, 1.5) : nil
    }

    /// Linear interpolation between the two nearest values (type 7 of Hyndman & Fan, 1996),
    /// which is the default in R, NumPy and Excel.
    private static func quantile(_ p: Double, _ sorted: [Double]) -> Double {
        let position = p * Double(sorted.count - 1), below = Int(position)
        guard below + 1 < sorted.count else { return sorted[below] }
        return sorted[below] + (position - Double(below)) * (sorted[below + 1] - sorted[below])
    }
}

extension DataColumn {
    /// Nil if the column cannot be read as numbers or has no values.
    public var numericSummary: NumericSummary? {
        numbers.flatMap { NumericSummary($0.compactMap { $0 }) }
    }

    /// Rows in each of `levels`, in the same order.
    public var levelCounts: [Int] {
        var counts = [Int](repeating: 0, count: levels.count)
        for case let index? in levelIndices { counts[index] += 1 }
        return counts
    }
}
