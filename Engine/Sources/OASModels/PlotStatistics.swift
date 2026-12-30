import Foundation
import OASCore
import OASData

/// The numbers behind the plots of the data. Values must be finite.
public enum PlotStatistics {
    public struct Bin: Sendable, Equatable {
        public let lower: Double, upper: Double
        public let count: Int
    }

    /// The bins suggested by Freedman & Diaconis (1981), or by Sturges (1926) if the middle half of the values are equal.
    public static func suggestedBins(_ values: [Double]) -> Int {
        guard let s = NumericSummary(values), s.maximum > s.minimum else { return 1 }
        let width = 2 * (s.upperQuartile - s.lowerQuartile) / cbrt(Double(s.count))
        let bins = width > 0 ? ((s.maximum - s.minimum) / width).rounded(.up) : (log2(Double(s.count)) + 1).rounded(.up)
        return Int(max(1, min(bins, 1e6)))
    }

    /// Bins for whole numbers, with their edges halfway between them, so that every bar stands over its numbers and covers equally many.
    /// Up to 30 numbers get a bin each unless `chosen` asks for fewer bins. There can be fewer than asked for, never more. Nil if a value is not whole.
    public static func wholeNumberBins(_ values: [Double], suggested: Int, chosen: Int? = nil) -> (bins: Int, range: ClosedRange<Double>)? {
        guard let low = values.min(), let high = values.max(), max(abs(low), abs(high)) < 1e15, values.allSatisfy({ $0 == $0.rounded() }) else { return nil }
        let count = high - low + 1
        let width = chosen == nil && count <= 30 ? 1 : (count / Double(max(1, chosen ?? suggested))).rounded(.up), bins = (count / width).rounded(.up)
        return (Int(bins), (low - 0.5)...(low - 0.5 + bins * width))
    }

    /// Bins of equal width. A value on an edge belongs to the bin above it, and the largest value to the last bin.
    public static func histogram(_ values: [Double], bins: Int, over range: ClosedRange<Double>? = nil) -> [Bin] {
        guard bins > 0, let low = range?.lowerBound ?? values.min(), let high = range?.upperBound ?? values.max() else { return [] }
        guard high > low else { return [Bin(lower: low - 0.5, upper: low + 0.5, count: values.count)] }
        let width = (high - low) / Double(bins)
        func edge(_ k: Int) -> Double { k == bins ? high : low + Double(k) * width }
        var counts = [Int](repeating: 0, count: bins)
        for x in values where x >= low && x <= high {
            var k = min(bins - 1, Int((x - low) / width))
            // Rounding can put a value beside its bin.
            if x < edge(k) { k -= 1 } else if k + 1 < bins, x >= edge(k + 1) { k += 1 }
            counts[k] += 1
        }
        return counts.indices.map { Bin(lower: edge($0), upper: edge($0 + 1), count: counts[$0]) }
    }

    /// Silverman's rule of thumb (1986, equation 3.31), the default of R. Nil if all values are the same.
    public static func bandwidth(_ values: [Double]) -> Double? {
        guard let s = NumericSummary(values), let sd = s.standardDeviation, sd > 0 else { return nil }
        let middle = (s.upperQuartile - s.lowerQuartile) / 1.34
        return 0.9 * (middle > 0 ? min(sd, middle) : sd) * pow(Double(s.count), -0.2)
    }

    /// The Gaussian kernel density at each point.
    public static func density(_ values: [Double], bandwidth h: Double, at points: [Double]) -> [Double] {
        let sorted = values.sorted(), scale = 1 / (Double(values.count) * h)
        return Parallel.map(points.count, cost: 10 * values.count) { i in
            // Beyond 39 bandwidths the kernel is below the smallest number there is.
            var k = sorted.partition { $0 >= points[i] - 39 * h }, sum = 0.0
            while k < sorted.count, sorted[k] <= points[i] + 39 * h {
                sum += Distributions.normalDensity((points[i] - sorted[k]) / h)
                k += 1
            }
            return sum * scale
        }
    }

    public struct Box: Sendable, Equatable {
        public let lowerQuartile: Double, median: Double, upperQuartile: Double
        /// The furthest values within 1.5 interquartile ranges of the box (Tukey, 1977).
        public let lowerWhisker: Double, upperWhisker: Double
        public let outliers: [Double]
    }

    public static func box(_ values: [Double]) -> Box? {
        guard let s = NumericSummary(values) else { return nil }
        let reach = 1.5 * (s.upperQuartile - s.lowerQuartile), low = s.lowerQuartile - reach, high = s.upperQuartile + reach
        let inside = values.filter { $0 >= low && $0 <= high }
        return Box(lowerQuartile: s.lowerQuartile, median: s.median, upperQuartile: s.upperQuartile,
                   lowerWhisker: min(inside.min()!, s.lowerQuartile), upperWhisker: max(inside.max()!, s.upperQuartile),
                   outliers: values.filter { $0 < low || $0 > high }.sorted())
    }

    /// The mean with its 95% confidence limits from the t distribution, which are nil for a single value.
    public static func mean(_ values: [Double]) -> (value: Double, limits: ClosedRange<Double>?)? {
        guard let s = NumericSummary(values) else { return nil }
        guard let sd = s.standardDeviation else { return (s.mean, nil) }
        let margin = Distributions.studentTwoSidedQuantile(0.05, df: Double(s.count - 1)) * sd / Double(s.count).squareRoot()
        return (s.mean, (s.mean - margin)...(s.mean + margin))
    }

    public struct Trend: Sendable {
        public let intercept: Double, slope: Double, rSquared: Double, pValue: Double
        let meanX: Double, spreadX: Double, errorVariance: Double, count: Int

        /// The line with the 95% confidence limits of the mean.
        public func value(at x: Double) -> (value: Double, lower: Double, upper: Double) {
            let value = intercept + slope * x, df = Double(count - 2)
            let error = (errorVariance * (1 / Double(count) + (x - meanX) * (x - meanX) / spreadX)).squareRoot()
            let margin = Distributions.studentTwoSidedQuantile(0.05, df: df) * error
            return (value, value - margin, value + margin)
        }
    }

    /// Least squares. Nil with fewer than three points or a single x.
    public static func trend(_ x: [Double], _ y: [Double]) -> Trend? {
        guard x.count > 2, let a = NumericSummary(x), let b = NumericSummary(y), a.maximum > a.minimum else { return nil }
        var xx = 0.0, xy = 0.0, yy = 0.0
        for (u, v) in zip(x, y) {
            xx += (u - a.mean) * (u - a.mean)
            xy += (u - a.mean) * (v - b.mean)
            yy += (v - b.mean) * (v - b.mean)
        }
        let slope = xy / xx, df = Double(x.count - 2)
        let residual = zip(x, y).reduce(0) { sum, p in let e = p.1 - b.mean - slope * (p.0 - a.mean); return sum + e * e }
        let variance = residual / df, t = slope / (variance / xx).squareRoot()
        return Trend(intercept: b.mean - slope * a.mean, slope: slope, rSquared: yy > 0 ? 1 - residual / yy : .nan,
                     pValue: variance > 0 ? Distributions.studentTwoSidedP(t, df: df) : slope == 0 ? .nan : 0,
                     meanX: a.mean, spreadX: xx, errorVariance: variance, count: x.count)
    }

    /// Robust locally weighted regression (Cleveland, 1979) at each different x: a straight line through the nearest `span` of the
    /// points with tricube weights, repeated three times with less weight for outlying points.
    public static func smooth(_ x: [Double], _ y: [Double], span: Double = 2.0 / 3) -> [(x: Double, y: Double)] {
        let order = x.indices.sorted { x[$0] < x[$1] }, u = order.map { x[$0] }, v = order.map { y[$0] }, n = u.count
        guard n > 2, u[n - 1] > u[0] else { return [] }
        let near = min(n, max(2, Int(span * Double(n) + 1e-7)))
        var places: [Int] = [], placeOf = [Int](repeating: 0, count: n)
        for i in 0..<n {
            if i == 0 || u[i] != u[i - 1] { places.append(i) }
            placeOf[i] = places.count - 1
        }
        var trust = [Double](repeating: 1, count: n), fitted: [Double] = []
        for turn in 0...3 {
            let weights = trust
            fitted = Parallel.map(places.count, cost: 20 * near) { k in
                let at = u[places[k]]
                var low = max(0, min(places[k], n - near))
                while low > 0, at - u[low - 1] < u[low + near - 1] - at { low -= 1 }
                while low + near < n, u[low + near] - at < at - u[low] { low += 1 }
                let reach = max(at - u[low], u[low + near - 1] - at)
                var total = 0.0, sumX = 0.0, sumY = 0.0
                var used: [(x: Double, y: Double, w: Double)] = []
                // Points as far away as the furthest have no weight, so ties there do not matter.
                var i = u[..<places[k]].partition { $0 >= at - reach }
                while i < n, u[i] <= at + reach {
                    let d = reach > 0 ? abs(u[i] - at) / reach : 0, c = 1 - d * d * d, w = weights[i] * c * c * c
                    if w > 0 {
                        used.append((u[i] - at, v[i], w))
                        total += w
                        sumX += w * (u[i] - at)
                        sumY += w * v[i]
                    }
                    i += 1
                }
                guard total > 0 else { return .nan }
                let middle = sumX / total, mean = sumY / total
                var xx = 0.0, xy = 0.0
                for p in used {
                    xx += p.w * (p.x - middle) * (p.x - middle)
                    xy += p.w * (p.x - middle) * p.y
                }
                // A line needs some spread in x.
                return (xx / total).squareRoot() > 0.001 * (u[n - 1] - u[0]) ? mean - middle * xy / xx : mean
            }
            if turn == 3 { break }
            let errors = (0..<n).map { abs(v[$0] - fitted[placeOf[$0]]) }, limit = 6 * NumericSummary.quantile(0.5, errors.sorted())
            guard limit > 1e-12 * (v.map(abs).max() ?? 0) else { break }
            trust = errors.map { $0 < limit ? pow(1 - $0 * $0 / (limit * limit), 2) : 0 }
        }
        return zip(places, fitted).filter { $1.isFinite }.map { (u[$0], $1) }
    }

    /// Pearson's correlation. Nil if a variable does not vary.
    public static func correlation(_ x: [Double], _ y: [Double]) -> Double? {
        guard x.count > 1, let a = NumericSummary(x), let b = NumericSummary(y), a.maximum > a.minimum, b.maximum > b.minimum else { return nil }
        var xx = 0.0, xy = 0.0, yy = 0.0
        for (u, v) in zip(x, y) {
            xx += (u - a.mean) * (u - a.mean)
            xy += (u - a.mean) * (v - b.mean)
            yy += (v - b.mean) * (v - b.mean)
        }
        return min(1, max(-1, xy / (xx.squareRoot() * yy.squareRoot())))
    }

    /// Ranks from 1, with their average for equal values. Pearson's correlation of ranks is Spearman's.
    public static func ranks(_ values: [Double]) -> [Double] {
        let order = values.indices.sorted { values[$0] < values[$1] }
        var ranks = [Double](repeating: 0, count: values.count), i = 0
        while i < order.count {
            var j = i
            while j + 1 < order.count, values[order[j + 1]] == values[order[i]] { j += 1 }
            for k in i...j { ranks[order[k]] = Double(i + j) / 2 + 1 }
            i = j + 1
        }
        return ranks
    }

    /// Each value against the normal quantile of its place (k − 0.5) / n, and the line through the quartiles.
    public static func normalQuantiles(_ values: [Double]) -> (points: [(x: Double, y: Double)], intercept: Double, slope: Double)? {
        guard let s = NumericSummary(values), s.maximum > s.minimum else { return nil }
        let n = Double(values.count), quarter = Distributions.normalQuantile(0.75), slope = (s.upperQuartile - s.lowerQuartile) / (2 * quarter)
        let points = values.sorted().enumerated().map { (x: Distributions.normalQuantile((Double($0) + 0.5) / n), y: $1) }
        return (points, (s.upperQuartile + s.lowerQuartile) / 2, slope)
    }
}

private extension RandomAccessCollection where Index == Int {
    /// The first place in a sorted collection where the condition holds.
    func partition(_ holds: (Element) -> Bool) -> Int {
        var low = startIndex, high = endIndex
        while low < high {
            let middle = (low + high) / 2
            if holds(self[middle]) { high = middle } else { low = middle + 1 }
        }
        return low
    }
}
