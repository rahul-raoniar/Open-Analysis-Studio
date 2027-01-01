import Foundation
import OASCore

/// Distributions for durations in the accelerated failure time form, where a positive
/// coefficient means a longer duration: log t = index + W/p (Kalbfleisch & Prentice, "The
/// Statistical Analysis of Failure Time Data", ch. 2 and 3). The distribution of W gives the model
/// its name, and p is 1 for the exponential.
enum DurationDistribution: Sendable {
    case exponential, weibull, logNormal, logLogistic

    init?(_ family: ModelFamily) {
        switch family {
        case .exponential: self = .exponential
        case .weibull: self = .weibull
        case .logNormal: self = .logNormal
        case .logLogistic: self = .logLogistic
        default: return nil
        }
    }

    var hasShape: Bool { self != .exponential }

    /// The median of W.
    var median: Double {
        switch self {
        case .exponential, .weibull: log(log(2.0))
        case .logNormal, .logLogistic: 0
        }
    }

    /// The variance of W.
    var variance: Double {
        switch self {
        case .exponential, .weibull: Double.pi * .pi / 6
        case .logNormal: 1
        case .logLogistic: Double.pi * .pi / 3
        }
    }

    /// How far the median log duration over all groups lies above the index, with a random intercept
    /// of standard deviation `sigma`, and its derivatives in log p and in σ²/2. Docs/Maths.md, (40), (41) and (63).
    func groupMedian(shape p: Double, sigma: Double) -> (shift: Double, byShape: Double, byVariance: Double) {
        guard self == .exponential || self == .weibull else { return (0, 0, 0) }
        let step = min(0.5, 0.5 / (p * sigma))
        /// The averages of P(W > z), g(z), v g(z) and z g(z) for this shift.
        func averages(_ shift: Double) -> [Double] {
            averageOverGroups(step: step) { v in
                let z = p * (shift - sigma * v), density = exp(logDensity(z))
                return [exp(logSurvival(z)), density, v * density, density == 0 ? 0 : z * density]
            }
        }
        // The survival function falls with the shift, whose slope is −p times the average density.
        var shift = median / p, low = -Double.infinity, high = Double.infinity, at = averages(shift)
        for _ in 0..<100 {
            if at[0] > 0.5 { low = shift } else { high = shift }
            var next = shift + (at[0] - 0.5) / (p * at[1])
            if !(next > low && next < high) { next = low.isFinite && high.isFinite ? (low + high) / 2 : shift + (at[0] > 0.5 ? 1 : -1) * (sigma + 1 / p) }
            let moved = abs(next - shift)
            shift = next
            at = averages(shift)
            if moved * p < 1e-10 { break }
        }
        // Below this σ the ratio is lost to rounding, but it has a limit.
        return (shift, -at[3] / (p * at[1]), sigma < 1e-5 ? -p * (1 - log(2)) : at[2] / (at[1] * sigma))
    }

    /// log P(W > z)
    func logSurvival(_ z: Double) -> Double {
        switch self {
        case .exponential, .weibull: -exp(z)
        case .logNormal: Distributions.logNormalCDF(-z)
        case .logLogistic: BinaryLink.logit.logLikelihood(z, y: 0)
        }
    }

    /// log density of W
    func logDensity(_ z: Double) -> Double {
        switch self {
        case .exponential, .weibull: z - exp(z)
        case .logNormal: -z * z / 2 - 0.5 * log(2 * Double.pi)
        case .logLogistic: z + 2 * logSurvival(z)
        }
    }

    /// First and second derivatives in z of the log density, or of log P(W > z) if censored.
    func derivatives(_ z: Double, ended: Bool) -> (Double, Double) {
        switch self {
        case .exponential, .weibull:
            let w = exp(z)
            return ((ended ? 1 : 0) - w, -w)
        case .logNormal:
            if ended { return (-z, -1) }
            let hazard = Distributions.inverseMillsRatio(-z)
            return (-hazard, -hazard * (hazard - z))
        case .logLogistic:
            let share = BinaryLink.logit.probability(z), slope = BinaryLink.logit.density(z)
            return ended ? (1 - 2 * share, -2 * slope) : (-share, -slope)
        }
    }
}

/// Durations with right censoring. The extra parameter, if the distribution has one, is log p.
struct DurationRows: RowLikelihood {
    let distribution: DurationDistribution
    let logTimes: [Double], events: [Double]

    init(_ distribution: DurationDistribution, _ times: [Double], events: [Double]) {
        self.distribution = distribution
        logTimes = times.map { log($0) }
        self.events = events
    }

    var extraCount: Int { distribution.hasShape ? 1 : 0 }
    func evaluator(_ extra: [Double]) -> Evaluator? {
        Evaluator(rows: self, logShape: extra.first ?? 0, shape: exp(extra.first ?? 0))
    }

    struct Evaluator: RowEvaluator {
        let rows: DurationRows
        let logShape: Double, shape: Double

        func value(row i: Int, index: Double) -> Double {
            let z = shape * (rows.logTimes[i] - index)
            return rows.events[i] == 1 ? rows.distribution.logDensity(z) + logShape - rows.logTimes[i]
                : rows.distribution.logSurvival(z)
        }
        func derivatives(row i: Int, index: Double) -> RowDerivatives {
            let z = shape * (rows.logTimes[i] - index)
            let (first, second) = rows.distribution.derivatives(z, ended: rows.events[i] == 1)
            var d = RowDerivatives(index: -shape * first, indexIndex: shape * shape * second)
            if rows.distribution.hasShape {
                d.a = 0
                d.dA = z * first + rows.events[i]
                d.indexA = -shape * (first + z * second)
                d.dAA = z * first + z * z * second
            }
            return d
        }
    }
}

/// Cox partial likelihood (Cox, 1972) with Efron's (1977) treatment of tied durations.
struct CoxLikelihood: Objective {
    /// Rows that end or are censored at the same time.
    private struct Group { let rows: Range<Int>, eventCount: Int }

    let parameterCount: Int
    /// Centred values, row after row, from the longest duration to the shortest.
    private let x: [Double]
    private let events: [Bool]
    private let groups: [Group]

    init(_ x: Matrix, times: [Double], events: [Double]) {
        let order = times.indices.sorted { times[$0] > times[$1] }
        let columns = (0..<x.columns).map { j in
            let c = x.column(j), mean = c.reduce(0, +) / Double(c.count)
            return c.map { $0 - mean }
        }
        parameterCount = x.columns
        self.x = order.flatMap { i in columns.map { $0[i] } }
        self.events = order.map { events[$0] == 1 }
        var groups: [Group] = [], start = 0
        while start < order.count {
            var end = start
            while end < order.count, times[order[end]] == times[order[start]] { end += 1 }
            groups.append(Group(rows: start..<end, eventCount: order[start..<end].count { events[$0] == 1 }))
            start = end
        }
        self.groups = groups
    }

    func value(at b: [Double]) -> Double { sums(at: b, derivatives: 0).value }
    func gradient(at b: [Double]) -> [Double] { sums(at: b, derivatives: 1).gradient }
    func hessian(at b: [Double]) -> Matrix {
        Matrix(rows: b.count, columns: b.count, columnMajor: sums(at: b, derivatives: 2).hessian)
    }

    private func sums(at b: [Double], derivatives: Int) -> (value: Double, gradient: [Double], hessian: [Double]) {
        let p = parameterCount
        var index = [Double](repeating: 0, count: events.count)
        for i in index.indices { for j in 0..<p { index[i] += x[i * p + j] * b[j] } }
        // Subtracting the largest index avoids overflow and cancels in the likelihood.
        let largest = index.max() ?? 0
        let zero = [Double](repeating: 0, count: p), square = [Double](repeating: 0, count: p * p)
        var value = 0.0, gradient = zero, hessian = square
        // Sums over the rows still at risk, and over those whose duration ends at this time.
        var risk = 0.0, risk1 = zero, risk2 = square
        for group in groups {
            var tied = 0.0, tied1 = zero, tied2 = square
            for i in group.rows {
                let weight = exp(index[i] - largest)
                risk += weight
                if events[i] {
                    tied += weight
                    value += index[i] - largest
                }
                guard derivatives > 0 else { continue }
                for j in 0..<p {
                    let v = weight * x[i * p + j]
                    risk1[j] += v
                    if events[i] {
                        tied1[j] += v
                        gradient[j] += x[i * p + j]
                    }
                    guard derivatives > 1 else { continue }
                    for k in 0..<p {
                        risk2[j * p + k] += v * x[i * p + k]
                        if events[i] { tied2[j * p + k] += v * x[i * p + k] }
                    }
                }
            }
            for l in 0..<group.eventCount {
                let share = Double(l) / Double(group.eventCount), total = risk - share * tied
                value -= log(total)
                guard derivatives > 0 else { continue }
                let mean = (0..<p).map { (risk1[$0] - share * tied1[$0]) / total }
                for j in 0..<p {
                    gradient[j] -= mean[j]
                    guard derivatives > 1 else { continue }
                    for k in 0..<p {
                        hessian[j * p + k] -= (risk2[j * p + k] - share * tied2[j * p + k]) / total - mean[j] * mean[k]
                    }
                }
            }
        }
        return (value, gradient, hessian)
    }
}

/// The share of durations still ongoing at each time.
public struct SurvivalCurves: Sendable, Codable {
    public struct Point: Sendable, Codable {
        public let time: Double
        public let share: Double
    }
    /// The Kaplan–Meier estimate: steps at the times when durations ended.
    public let observed: [Point]
    /// The model's survival probability at the same times, averaged over the rows. For Cox
    /// it uses the baseline hazard that goes with Efron's method.
    public let fitted: [Point]

    /// `groupIndex` holds the effect of each row's group in a Cox model with groups.
    /// `deviations` are those of each row's index between groups, over which the fitted share is averaged.
    init(_ design: Design, _ family: ModelFamily, _ b: [Double], events: [Double], deviations: [Double] = [],
         averages: DrawAverages? = nil, groupIndex: [Double] = []) {
        let times = design.y, n = times.count, offset = family == .cox ? 1 : 0
        let index = (0..<n).map { i in
            (offset..<design.x.columns).reduce(groupIndex.isEmpty ? 0.0 : groupIndex[i]) { $0 + design.x[i, $1] * b[$1 - offset] }
        }
        let order = times.indices.sorted { times[$0] < times[$1] }
        var riskFrom = [Double](repeating: 0, count: n + 1)
        for k in order.indices.reversed() { riskFrom[k] = riskFrom[k + 1] + exp(index[order[k]]) }

        var steps: [(time: Double, share: Double, hazard: Double)] = []
        var share = 1.0, hazard = 0.0, start = 0
        while start < n {
            var end = start, count = 0.0, tied = 0.0
            while end < n, times[order[end]] == times[order[start]] {
                if events[order[end]] == 1 { count += 1; tied += exp(index[order[end]]) }
                end += 1
            }
            if count > 0 {
                share *= 1 - count / Double(n - start)
                for l in 0..<Int(count) { hazard += 1 / (riskFrom[start] - Double(l) / count * tied) }
                steps.append((times[order[start]], share, hazard))
            }
            start = end
        }
        observed = steps.map { Point(time: $0.time, share: $0.share) }
        let distribution = DurationDistribution(family)
        let shape = distribution?.hasShape == true ? exp(b[design.x.columns]) : 1
        // Enough points for a smooth line without a cost that grows with rows squared.
        let limit = 200
        let chosen = steps.count <= limit ? steps
            : (0..<limit).map { steps[$0 * (steps.count - 1) / (limit - 1)] }
        if let averages {
            fitted = zip(chosen, averages.survival(design, at: chosen.map(\.time))).map { Point(time: $0.time, share: $1) }
            return
        }
        if let widest = deviations.max(), let distribution {
            // The average over the groups is taken at all times together, one value of v after another.
            let shares = averageOverGroups(step: 1 / (shape * widest)) { v in
                Parallel.map(chosen.count, cost: 4 * n) { k in
                    let time = log(chosen[k].time)
                    return index.indices.reduce(0.0) { $0 + exp(distribution.logSurvival(shape * (time - index[$1] - deviations[$1] * v))) } / Double(n)
                }
            }
            fitted = zip(chosen, shares).map { Point(time: $0.time, share: $1) }
            return
        }
        fitted = chosen.map { step in
            let total = index.reduce(0.0) { sum, eta in
                guard let distribution else { return sum + exp(-step.hazard * exp(eta)) }
                return sum + exp(distribution.logSurvival(shape * (log(step.time) - eta)))
            }
            return Point(time: step.time, share: total / Double(n))
        }
    }
}
