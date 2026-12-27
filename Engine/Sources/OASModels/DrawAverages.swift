import Foundation
import OASCore

/// Probabilities, expected counts, median durations and marginal effects averaged over the random coefficients.
/// Docs/Maths.md, section 5, (98) to (102), with the derivatives (106) for correlated coefficients.
struct DrawAverages: Sendable {
    let family: ModelFamily
    let parameters: [Double]
    let source: HaltonDraws
    let layout: DrawLayout
    private let scales: [Double]?
    /// The unit of each row.
    let unitOf: [Int]
    /// The extra parameters of the model.
    let extraCount: Int
    /// 1 if cut-points take the place of the constant.
    let first: Int
    /// The variable whose lognormal coefficient makes some expected counts infinite; (100).
    let endlessVariable: String?

    init(_ design: Design, _ family: ModelFamily, _ structure: RandomParameterStructure, _ p: [Double], _ source: HaltonDraws) {
        self.family = family
        parameters = p
        self.source = source
        first = family.isOrdered ? 1 : 0
        let columns = design.x.columns - first, first = first
        layout = DrawLayout(columns: columns, places: structure.entries.map { $0.column >= first ? $0.column - first : nil }, structure)
        scales = layout.scales(layout.covariance.factor(p.suffix(layout.spreads.count)))
        extraCount = p.count - layout.loadCount
        var unitOf = [Int](repeating: 0, count: design.x.rows)
        for (u, rows) in design.unitRows.enumerated() { for i in rows { unitOf[i] = u } }
        self.unitOf = unitOf
        endlessVariable = family.isCount ? structure.entries.first { e in
            e.distribution.isLognormal && design.x.column(e.column).contains { $0 * e.distribution.sign > 0 }
        }.map { design.label($0.column) } : nil
    }

    private func coefficients(draws: Int) -> DrawnCoefficients {
        DrawnCoefficients(layout, Array(parameters.prefix(layout.columns)), Array(parameters.suffix(layout.spreads.count)), source, draws: draws)
    }

    /// The variables of a row in the order of `DrawLayout`, from its values in the design matrix.
    private func loads(_ x: [Double]) -> [Double] { Array(x.dropFirst(first)) + layout.spreads.map { x[layout.entries[$0.row].column] } }

    /// Averages of a function v of the index over draws, with its derivatives in every parameter but the extra ones.
    private struct Average {
        var value = 0.0
        /// E[v′c] and, for the slope in one variable, E[v′β] and E[v″βc], by factor.
        var slopes: [Double], effect = 0.0, effectSlopes: [Double]

        init(_ factors: Int) {
            slopes = [Double](repeating: 0, count: factors)
            effectSlopes = slopes
        }
        mutating func add(_ other: Average, weight: Double = 1) {
            value += weight * other.value
            effect += weight * other.effect
            for a in slopes.indices {
                slopes[a] += weight * other.slopes[a]
                effectSlopes[a] += weight * other.effectSlopes[a]
            }
        }
    }

    /// Sums over the draws of the unit where `drawn` is. `slopeIn` is the place of a variable among the coefficients.
    private func sum(_ loads: [Double], offset: Double, _ drawn: DrawnCoefficients, draws: Int, slopeIn j: Int? = nil,
                     _ v: (Double) -> (Double, Double, Double)) -> Average {
        var result = Average(layout.factorCount)
        loads.withUnsafeBufferPointer { loads in
            let index = drawn.index(loads.baseAddress!) + offset, f = layout.factorCount
            drawn.withShifts(loads.baseAddress! + layout.columns) { shifts in
                for d in 0..<draws {
                    let at = v(index + shifts[d]), c = drawn.factors + d * f
                    result.value += at.0
                    for a in 0..<f { result.slopes[a] += at.1 * c[a] }
                    guard let j else { continue }
                    let beta = drawn.coefficient(j, d, parameters)
                    result.effect += at.1 * beta
                    for a in 0..<f { result.effectSlopes[a] += at.2 * beta * c[a] }
                }
            }
        }
        return result
    }

    /// Factors to parameters: the coefficients, zeros for the extra parameters, then those of the random coefficients.
    private func gradient(_ loads: [Double], _ byFactor: [Double]) -> [Double] {
        let all = loads.indices.map { (scales?[$0] ?? 1) * loads[$0] * byFactor[layout.factorOf[$0]] }
        return all.prefix(layout.columns) + [Double](repeating: 0, count: extraCount) + all.dropFirst(layout.columns)
    }

    /// The gradient of the effect of the variable at place `j`; (99).
    private func effectGradient(_ loads: [Double], _ average: Average, _ j: Int) -> [Double] {
        var result = gradient(loads, average.effectSlopes)
        // E[v′ ∂β/∂p] for the parameters p of the coefficient itself.
        result[j] += average.slopes[layout.factorOf[j]]
        if let a = layout.places.firstIndex(of: j) {
            for (s, spread) in layout.spreads.enumerated() where spread.row == a {
                result[layout.columns + extraCount + s] += (scales?[layout.columns + s] ?? 1) * average.slopes[layout.factorOf[layout.columns + s]]
            }
        }
        return result
    }

    /// v and its first two derivatives in the index, for models with one response.
    private func response(_ index: Double) -> (Double, Double, Double) {
        if let link = BinaryLink(family) { return (link.probability(index), link.density(index), link.densitySlope(index)) }
        let mean = exp(index)
        return (mean, mean, mean)
    }
    private var cuts: [Double] { Array(parameters[layout.columns..<(layout.columns + extraCount)]) }

    // MARK: Rows of the data

    /// Probabilities or expected counts of the rows, each averaged over its own draws. For ordered models one list for
    /// each category.
    func fitted(_ design: Design) -> [[Double]] {
        let n = design.x.rows, draws = source.count
        let link = family.isOrdered ? BinaryLink(family) : nil, cuts = link == nil ? [] : cuts
        let rows = byRow(n, draws: draws) { i, drawn -> [Double] in
            let loads = loads(design.x, i), offset = design.exposure.map { log($0[i]) } ?? 0
            guard let link else { return [sum(loads, offset: offset, drawn, draws: draws, response).value / Double(draws)] }
            let below = [0] + cuts.map { cut in sum(loads, offset: 0, drawn, draws: draws) { (link.probability(cut - $0), 0, 0) }.value / Double(draws) } + [1]
            return zip(below.dropFirst(), below).map(-)
        }
        return (0..<(cuts.count + 1)).map { c in rows.map { $0[c] } }
    }

    private func loads(_ x: Matrix, _ i: Int) -> [Double] { loads((0..<x.columns).map { x[i, $0] }) }

    /// `body` for every row, with the coefficients of its unit.
    private func byRow<T>(_ n: Int, draws: Int, cost: Int = 6, _ body: (Int, DrawnCoefficients) -> T) -> [T] {
        let size = 16, pieces = (n + size - 1) / size
        return Parallel.map(pieces, cost: size * draws * cost) { piece in
            let drawn = coefficients(draws: draws)
            return (piece * size..<min(n, (piece + 1) * size)).map { i in
                drawn.move(to: unitOf[i])
                return body(i, drawn)
            }
        }.flatMap { $0 }
    }

    /// Average marginal effects on the probability of the event, the expected count or the probability of each category.
    func marginalEffects(_ design: Design, _ v: Matrix, isCancelled: () -> Bool) throws -> [Estimate] {
        guard endlessVariable == nil else { return [] }
        let n = design.x.rows, draws = source.count, link = family.isOrdered ? BinaryLink(family) : nil
        let cuts = link == nil ? [] : cuts, limits = max(1, cuts.count)
        return try design.terms.flatMap { term in
            try term.columns.flatMap { column -> [Estimate] in
                if isCancelled() { throw CancellationError() }
                let j = column - first
                // For ordered models the effect on the chance of being at or below each cut-point.
                let size = 64, pieces = (n + size - 1) / size
                let sums = Parallel.map(pieces, cost: size * draws * 12 * limits) { piece -> [(effect: Double, gradient: [Double])] in
                    var total = (0..<limits).map { _ in (effect: 0.0, gradient: [Double](repeating: 0, count: parameters.count)) }
                    let drawn = coefficients(draws: draws)
                    for i in (piece * size)..<min(n, (piece + 1) * size) {
                        drawn.move(to: unitOf[i])
                        var x = (0..<design.x.columns).map { design.x[i, $0] }
                        let offset = design.exposure.map { log($0[i]) } ?? 0
                        func add(_ c: Int, _ effect: Double, _ gradient: [Double], _ byCut: Double) {
                            total[c].effect += effect
                            for k in gradient.indices { total[c].gradient[k] += gradient[k] }
                            // The limit is the cut-point minus the index.
                            if link != nil { total[c].gradient[layout.columns + c] -= byCut }
                        }
                        for c in 0..<limits {
                            func at(_ index: Double) -> (Double, Double, Double) {
                                guard let link else { return response(index) }
                                let z = cuts[c] - index
                                return (link.probability(z), -link.density(z), link.densitySlope(z))
                            }
                            if term.isNumeric {
                                let own = loads(x), average = sum(own, offset: offset, drawn, draws: draws, slopeIn: j, at)
                                add(c, average.effect, effectGradient(own, average, j), average.effectSlopes[0])
                            } else {
                                for (value, sign) in [(0.0, -1.0), (1, 1)] {
                                    for k in term.columns { x[k] = 0 }
                                    x[column] = value
                                    let own = loads(x), average = sum(own, offset: offset, drawn, draws: draws, at)
                                    add(c, sign * average.value, gradient(own, average.slopes.map { sign * $0 }), sign * average.slopes[0])
                                }
                                for k in term.columns { x[k] = design.x[i, k] }
                            }
                        }
                    }
                    return total
                }
                let scale = 1 / Double(n * draws)
                var total = sums[0]
                for piece in sums.dropFirst() {
                    for c in 0..<limits {
                        total[c].effect += piece[c].effect
                        for k in parameters.indices { total[c].gradient[k] += piece[c].gradient[k] }
                    }
                }
                func estimate(_ id: Int, _ category: String?, _ effect: Double, _ gradient: [Double]) -> Estimate {
                    FittedModel.estimate(id: id, category: category, term: term, column: column, value: effect * scale,
                                         standardError: quadraticForm(gradient.map { $0 * scale }, v).squareRoot(), residualDF: nil)
                }
                guard link != nil else { return [estimate(column, nil, total[0].effect, total[0].gradient)] }
                let none = (effect: 0.0, gradient: [Double](repeating: 0, count: parameters.count)), below = [none] + total + [none]
                return design.categories.indices.map { c in
                    estimate(column * design.categories.count + c, design.categories[c], below[c + 1].effect - below[c].effect,
                             zip(below[c + 1].gradient, below[c].gradient).map(-))
                }
            }
        }
    }

    /// Averages over rows and draws together, for curves and shares of counts. Many rows need few draws each.
    private func drawsForCurves(_ rows: Int) -> Int { min(source.count, max(1, (500_000 + rows - 1) / rows)) }

    private func averagesOverRows(_ design: Design, _ points: Int, _ body: (Int, Double) -> Double) -> [Double] {
        let n = design.x.rows, draws = drawsForCurves(n)
        let index = byRow(n, draws: draws) { i, drawn -> [Double] in
            loads(design.x, i).withUnsafeBufferPointer { loads in
                let index = drawn.index(loads.baseAddress!) + (design.exposure.map { log($0[i]) } ?? 0)
                return drawn.withShifts(loads.baseAddress! + layout.columns) { $0.map { index + $0 } }
            }
        }
        return Parallel.map(points, cost: 4 * n * draws) { k in
            index.reduce(0) { $0 + $1.reduce(0) { $0 + body(k, $1) } } / Double(n * draws)
        }
    }

    func countShares(_ design: Design, upTo largest: Int) -> [Double] {
        let y = (0...largest).map(Double.init)
        func shares<Rows: RowEvaluator>(_ rows: Rows) -> [Double] { averagesOverRows(design, y.count) { exp(rows.value(row: $0, index: $1)) } }
        return switch family {
        case .negativeBinomial: shares(NegativeBinomialRows(y).evaluator([parameters[layout.columns]])!)
        case .poissonLindley: shares(PoissonLindleyRows(y))
        default: shares(PoissonRows(y))
        }
    }

    /// The share of durations still ongoing at these times.
    func survival(_ design: Design, at times: [Double]) -> [Double] {
        let distribution = DurationDistribution(family)!, shape = distribution.hasShape ? exp(parameters[layout.columns]) : 1
        let logs = times.map { log($0) }
        return averagesOverRows(design, times.count) { exp(distribution.logSurvival(shape * (logs[$0] - $1))) }
    }

    // MARK: Predictions

    /// Averages over all draws of all units.
    private func pooled(_ loads: [Double], offset: Double, _ v: (Double) -> (Double, Double, Double)) -> Average {
        let size = 16, pieces = (source.units + size - 1) / size, draws = source.count
        let parts = Parallel.map(pieces, cost: 6 * size * draws) { piece in
            let drawn = coefficients(draws: draws)
            var total = Average(layout.factorCount)
            for u in (piece * size)..<min(source.units, (piece + 1) * size) {
                drawn.move(to: u)
                total.add(sum(loads, offset: offset, drawn, draws: draws, v))
            }
            return total
        }
        var total = Average(layout.factorCount)
        for part in parts { total.add(part, weight: 1 / Double(source.units * draws)) }
        return total
    }

    func predict(_ x: [Double], offset: Double, _ covariance: Matrix, _ design: Design) throws -> Prediction {
        let loads = loads(x), z = Distributions.normalQuantile(0.975)
        if let name = endlessVariable { throw ModelError.noExpectedCount(name) }
        for e in layout.entries where family.isCount && e.distribution.isLognormal && x[e.column] * e.distribution.sign > 0 {
            throw ModelError.noExpectedCount(design.label(e.column))
        }
        if family.isOrdered {
            let link = BinaryLink(family)!, none = [Double](repeating: 0, count: parameters.count)
            var below: [(Double, [Double])] = [(0, none)]
            for (c, cut) in cuts.enumerated() {
                let average = pooled(loads, offset: 0) { index in (link.probability(cut - index), -link.density(cut - index), 0) }
                var slope = gradient(loads, average.slopes)
                slope[layout.columns + c] = -average.slopes[0]
                below.append((average.value, slope))
            }
            below.append((1, none))
            var result = Prediction(value: .nan, lower: .nan, upper: .nan, observation: nil)
            result.categories = design.categories.indices.map { c in
                let p = below[c + 1].0 - below[c].0
                let margin = z * quadraticForm(zip(below[c + 1].1, below[c].1).map(-), covariance).squareRoot()
                return .init(category: design.categories[c], value: p, lower: p - margin, upper: p + margin)
            }
            return result
        }
        if let distribution = DurationDistribution(family) { return median(loads, distribution, covariance) }
        let average = pooled(loads, offset: offset, response), mean = average.value, slope = gradient(loads, average.slopes)
        func margin(_ scale: Double) -> Double { z * quadraticForm(slope.map { $0 / scale }, covariance).squareRoot() }
        if let link = BinaryLink(family) {
            // Limits on the scale of the link, so that they stay between 0 and 1.
            let middle = link == .logit ? log(mean / (1 - mean)) : Distributions.normalQuantile(mean)
            let margin = margin(link.density(middle))
            return Prediction(value: mean, lower: link.probability(middle - margin), upper: link.probability(middle + margin), observation: nil)
        }
        let margin = margin(mean)
        return Prediction(value: mean, lower: mean * exp(-margin), upper: mean * exp(margin), observation: nil)
    }

    /// The median duration over the population; (101) and (102).
    private func median(_ loads: [Double], _ distribution: DurationDistribution, _ covariance: Matrix) -> Prediction {
        let shape = distribution.hasShape ? exp(parameters[layout.columns]) : 1
        /// The average survival, and that of the density of W with its derivatives, at a log duration.
        func at(_ time: Double) -> Average {
            pooled(loads, offset: 0) { index in
                let z = shape * (time - index)
                return (exp(distribution.logSurvival(z)), exp(distribution.logDensity(z)), 0)
            }
        }
        // The middle of the index of the units, from which Newton's steps stay between the limits found so far.
        var time = pooled(loads, offset: 0) { ($0, 0, 0) }.value + distribution.median / shape
        var low = -Double.infinity, high = Double.infinity, step = 1.0, average = at(time)
        for _ in 0..<200 {
            if average.value > 0.5 { low = time } else { high = time }
            var next = time + (average.value - 0.5) / (shape * average.slopes[0])
            if !(next > low && next < high) || !next.isFinite {
                if low.isFinite, high.isFinite { next = (low + high) / 2 } else {
                    next = average.value > 0.5 ? time + step : time - step
                    step *= 2
                }
            }
            let moved = abs(next - time)
            time = next
            average = at(time)
            if moved * shape < 1e-11 { break }
        }
        var slope = gradient(loads, average.slopes.map { $0 / average.slopes[0] })
        if distribution.hasShape {
            let product = pooled(loads, offset: 0) { index in
                let z = shape * (time - index), density = exp(distribution.logDensity(z))
                return (density == 0 ? 0 : z * density, 0, 0)
            }.value
            slope[layout.columns] = -product / (shape * average.slopes[0])
        }
        let margin = Distributions.normalQuantile(0.975) * quadraticForm(slope, covariance).squareRoot()
        return Prediction(value: exp(time), lower: exp(time - margin), upper: exp(time + margin), observation: nil)
    }
}

/// How the estimates change when the model is fitted again with twice the draws.
public struct StabilityCheck: Sendable {
    public struct Change: Sendable, Identifiable {
        public let id: Int
        public let name: String
        public let before: Double, after: Double
        /// The change divided by the standard error.
        public let inErrors: Double
    }
    public let draws: (before: Int, after: Int)
    public let logLikelihood: (before: Double, after: Double)
    /// The coefficients, then the standard deviations and the other parameters.
    public let changes: [Change]
    public var largest: Double { changes.map { abs($0.inErrors) }.max() ?? 0 }
    /// Above this the draws are too few.
    public static let limit = 0.25
    public var isStable: Bool { !(largest > Self.limit) }

    public init(_ fit: FittedModel, isCancelled: @escaping @Sendable () -> Bool = { false }) throws {
        guard let old = fit.design.randomParameters else { preconditionFailure("the model has no random parameters") }
        let structure = RandomParameterStructure(entries: old.entries, draws: 2 * old.draws, allowsCorrelation: old.allowsCorrelation), backend = LinearAlgebra.defaultBackend
        let estimator = Estimator(family: fit.family, design: fit.design, groupName: "", outcomeName: fit.outcomeName, backend: backend,
                                  method: .newtonRaphson, isCancelled: isCancelled, haltonDraws: HaltonDraws(structure, units: fit.design.unitCount))
        let result = try estimator.climbAgain(structure, from: fit.parameters)
        let coefficients = estimator.estimates(structure, result, ordinary: fit.coefficients.map { e in
            Estimate(id: e.id, category: nil, variable: e.variable, isConstant: e.isConstant, level: e.level, reference: e.reference,
                     value: result.parameters[e.id], standardError: 0, statistic: 0, pValue: 0, lower: 0, upper: 0)
        })
        var changes = zip(fit.coefficients, coefficients).map { a, b in
            Change(id: a.id, name: a.variable + (a.level.map { " = \($0)" } ?? ""), before: a.value, after: b.value,
                   inErrors: (b.value - a.value) / a.standardError)
        }
        for (a, b) in zip(fit.extraParameters, estimator.extraParameters(result)) {
            changes.append(Change(id: 1000 + changes.count, name: a.kind.plainName, before: a.value, after: b.value, inErrors: (b.value - a.value) / a.standardError))
        }
        self.changes = changes
        draws = (old.draws, structure.draws)
        logLikelihood = (fit.logLikelihood, result.value)
    }
}

extension ExtraParameter.Kind {
    /// A short name for tables and files.
    public var plainName: String {
        switch self {
        case .cutpoint(let below, let above): "\(below) | \(above)"
        case .overdispersion: "Overdispersion α"
        case .cmpDispersion: "Dispersion ν"
        case .weibullShape: "Shape p"
        case .durationScale: "Scale σ"
        case .groupDeviation: "SD between groups"
        case .residualDeviation: "SD within groups"
        case .slopeDeviation(let name), .coefficientDeviation(let name): "SD of \(name)"
        case .correlation(let a, let b): "Correlation of \(a.isEmpty ? "intercept" : a) and \(b)"
        case .logMean(let name): "Mean of log \(name)"
        case .logDeviation(let name): "SD of log \(name)"
        case .coefficientCorrelation(let a, let b): "Correlation of \(a) and \(b)"
        case .logCorrelation(let a, let b): "Correlation of \(a) and \(b), logs"
        }
    }
}
