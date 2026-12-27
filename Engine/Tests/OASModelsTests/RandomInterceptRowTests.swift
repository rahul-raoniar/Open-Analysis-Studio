import Foundation
import OASCore
import OASData
import Testing
@testable import OASModels

/// Docs/Maths.md, section 2: a random intercept for counts, ordered categories and durations.
@Suite struct RandomInterceptRowTests {
    private static let n = 60
    private static let x = Matrix(columns: [[Double](repeating: 1, count: n), (0..<n).map { sin(Double($0) * 1.7) }])
    private static let slopes = Matrix(columns: [x.column(1)])
    private static let groups = (0..<n).map { i in [0, 1, 5, 12, 21, 33, 45].lastIndex { $0 <= i }! }
    private static let counts = (0..<n).map { Double($0 * $0 % 7) }
    private static let times = (0..<n).map { exp(1.5 + 0.8 * sin(Double($0 * $0)) + 0.5 * cos(Double(groups[$0]) * 2)) }
    private static let events = (0..<n).map { $0 % 4 == 0 ? 0.0 : 1 }
    private let backend = LinearAlgebra.defaultBackend

    static let all: [ModelFamily] = [.poisson, .negativeBinomial, .poissonLindley, .orderedLogit, .orderedProbit,
                                     .exponential, .weibull, .logNormal, .logLogistic]

    /// The likelihood of a family on the data above, a point, and the same row model on its own.
    private func model(_ family: ModelFamily) -> (likelihood: any GroupedObjective, ordinary: any Objective, point: [Double]) {
        func make(_ rows: some RowLikelihood, _ x: Matrix, _ point: [Double]) -> (any GroupedObjective, any Objective, [Double]) {
            (RandomInterceptLikelihood(x: x, offset: nil, rows: rows, groups: Self.groups, count: 7, backend: backend),
             IndexLikelihood(x: x, offset: nil, rows: rows, backend: backend), point)
        }
        switch family {
        case .poisson: return make(PoissonRows(Self.counts), Self.x, [0.8, 0.2])
        case .negativeBinomial: return make(NegativeBinomialRows(Self.counts), Self.x, [0.8, 0.2, -0.4])
        case .poissonLindley: return make(PoissonLindleyRows(Self.counts), Self.x, [0.8, 0.2])
        case .orderedLogit, .orderedProbit:
            return make(OrderedRows(y: Self.counts.map { min($0, 3) }, categoryCount: 4, link: BinaryLink(family)!, reachesTails: true),
                        Self.slopes, [0.3, -0.8, 0.1, 1.2])
        default:
            let distribution = DurationDistribution(family)!
            return make(DurationRows(distribution, Self.times, events: Self.events), Self.x, [1.4, 0.2] + (distribution.hasShape ? [0.3] : []))
        }
    }

    @Test(arguments: all, [0.05, 1, 4])
    func derivatives(family: ModelFamily, sigma: Double) {
        let (likelihood, _, point) = model(family), p = point + [log(sigma)], gradient = likelihood.gradient(at: p)
        for (a, b) in zip(gradient, NumericalDerivatives.gradient(at: p, value: likelihood.value)) {
            #expect(abs(a - b) < 1e-5 * max(1, abs(a)))
        }
        let exact = likelihood.hessian(at: p), numeric = NumericalDerivatives.hessian(at: p, gradient: likelihood.gradient)
        for (a, b) in zip(exact.storage, numeric.storage) { #expect(abs(a - b) < 1e-6 * max(1, abs(a))) }
    }

    @Test(arguments: all)
    func approachesTheOrdinaryModel(family: ModelFamily) {
        let (likelihood, ordinary, p) = model(family), slope = likelihood.slopeAtZero(p)
        #expect(zip(likelihood.gradient(at: p + [log(1e-6)]), ordinary.gradient(at: p)).allSatisfy { abs($0 - $1) < 1e-7 })
        let sigma = 1e-3, gain = (likelihood.value(at: p + [log(sigma)]) - ordinary.value(at: p)) / (sigma * sigma)
        #expect(abs(gain - slope / 2) < 1e-3 * max(1, abs(slope)))
    }

    /// Without censoring the log-normal model is a linear mixed model for the logarithm, which has a closed form.
    @Test(arguments: [0.1, 0.7, 3])
    func logNormalClosedForm(sigma: Double) {
        let ended = [Double](repeating: 1, count: Self.n), index = [1.4, 0.2], shape = 1.6
        let model = RandomInterceptLikelihood(x: Self.x, offset: nil, rows: DurationRows(.logNormal, Self.times, events: ended),
                                              groups: Self.groups, count: 7, backend: backend)
        var exact = 0.0
        for g in 0..<7 {
            let e = Self.groups.indices.filter { Self.groups[$0] == g }.map { log(Self.times[$0]) - index[0] - index[1] * Self.x[$0, 1] }
            let n = Double(e.count), within = 1 / (shape * shape), total = within + n * sigma * sigma, sum = e.reduce(0, +)
            let squares = e.reduce(0) { $0 + $1 * $1 }
            exact -= 0.5 * (n * log(2 * Double.pi) + (n - 1) * log(within) + log(total) + (squares - sigma * sigma / total * sum * sum) / within)
        }
        exact -= Self.times.reduce(0) { $0 + log($1) }
        #expect(abs(model.value(at: index + [log(shape), log(sigma)]) - exact) < 1e-9)
    }

    /// Far from the data, where the probability of a category is too small for a Double.
    @Test(arguments: [BinaryLink.logit, .probit])
    func orderedTails(link: BinaryLink) {
        let rows = OrderedRows(y: [0, 1, 2], categoryCount: 3, link: link, reachesTails: true).evaluator([-0.5, 0.5])!
        for index in [-2000.0, -60, 60, 2000] {
            for i in 0..<3 {
                let value = rows.value(row: i, index: index), d = rows.derivatives(row: i, index: index), h = 1e-3 * abs(index)
                let slope = (rows.value(row: i, index: index + h) - rows.value(row: i, index: index - h)) / (2 * h)
                #expect(value.isFinite && value <= 0)
                #expect(d.indexIndex <= 1e-6 && d.indexIndex.isFinite)
                #expect(abs(d.index - slope) < 1e-4 * max(1, abs(slope)))
            }
        }
        // Both ways of computing agree where the probability is still in range.
        for (low, high) in [(-3.0, -1.0), (2, 5), (-1, 1), (-Double.infinity, -4), (4, .infinity)] {
            #expect(abs(link.logProbability(from: low, to: high) - log(link.probability(from: low, to: high))) < 1e-12)
        }
    }

    @Test func lindleyLimitsJoin() {
        let rows = PoissonLindleyRows([0, 3])
        for edge in [-115.0, 115] {
            for i in 0..<2 {
                let a = rows.value(row: i, index: edge - 1e-9), b = rows.value(row: i, index: edge + 1e-9)
                #expect(abs(a - b) < 1e-6)
                let c = rows.derivatives(row: i, index: edge - 1e-9).index, d = rows.derivatives(row: i, index: edge + 1e-9).index
                #expect(abs(c - d) < 1e-6)
            }
        }
    }

    /// Counts in the millions, and a constant far below the data, where Newton's method overshoots the peak.
    @Test func hugeCountsSettle() {
        for (count, constant) in [(1e6, 13.0), (1e6, 0), (300, -8), (0, 8)] {
            let y = [Double](repeating: count, count: 40), x = Matrix(columns: [[Double](repeating: 1, count: 40)])
            for sigma in [0.05, 2, 10] {
                let model = RandomInterceptLikelihood(x: x, offset: nil, rows: PoissonRows(y), groups: y.map { _ in 0 }, count: 1, backend: backend)
                let value = model.value(at: [constant, log(sigma)])
                #expect(value.isFinite, "\(count) \(constant) \(sigma)")
                #expect(!model.hessian(at: [constant, log(sigma)]).storage.contains { !$0.isFinite })
            }
        }
    }

    @Test(arguments: [DurationDistribution.exponential, .weibull], [0.01, 0.8, 5])
    func medianOverGroups(distribution: DurationDistribution, sigma: Double) {
        let p = distribution == .exponential ? 1 : 1.7, at = distribution.groupMedian(shape: p, sigma: sigma), h = 1e-5
        let below = averageOverGroups(step: 0.2 / (p * sigma)) { [exp(distribution.logSurvival(p * (at.shift - sigma * $0)))] }[0]
        #expect(abs(below - 0.5) < 1e-9)
        func shift(_ a: Double, _ b: Double) -> Double { distribution.groupMedian(shape: p * exp(a), sigma: sigma * exp(b)).shift }
        #expect(abs((shift(h, 0) - shift(-h, 0)) / (2 * h) - at.byShape) < 1e-5)
        #expect(abs((shift(0, h) - shift(0, -h)) / (2 * h) - sigma * sigma * at.byVariance) < 1e-5)
        if sigma == 0.01 { #expect(abs(at.shift - distribution.median / p) < 1e-3) }
    }

    // MARK: Whole models

    private func fit(_ family: ModelFamily, _ count: Int = 400, groups: Int = 20, method: Optimizer.Method = .newtonRaphson,
                     effects: RandomEffects = .mixed, y: ((Int) -> Double)? = nil) throws -> FittedModel {
        // Reproducible noise between 0 and 1, and groups that clearly differ.
        func noise(_ i: Int) -> Double { let v = sin(Double(i) * 12.9898) * 43758.5453; return min(0.999, max(0.001, v - v.rounded(.down))) }
        func value(_ i: Int) -> Double {
            let index = 0.8 + 0.4 * sin(Double(i) * 1.3) + 0.8 * cos(Double(i % groups) * 2), u = noise(i)
            if family.isCount { return (exp(index) * -log(u)).rounded(.down) }
            if family.isOrdered { return Double([0.0, 1, 2].count { index + log(u / (1 - u)) > $0 }) }
            return exp(index) * pow(-log(u), 0.6)
        }
        let outcome = (0..<count).map { y?($0) ?? value($0) }
        var x = DataColumn(id: 1, name: "x", cells: (0..<count).map { .number(sin(Double($0) * 1.3)) })
        x.setKind(.numeric)
        var first = DataColumn(id: 0, name: "y", cells: outcome.map { family.isOrdered ? .text("L\(Int($0))") : .number($0) })
        if !family.isOrdered { first.setKind(.numeric) }
        var spec = ModelSpecification(family: family, outcome: 0, order: (0...3).map { "L\($0)" }, group: 2, predictors: [.init(column: 1)])
        spec.effects = effects
        return try FittedModel(spec, columns: [first, x, DataColumn(id: 2, name: "g", cells: (0..<count).map { .text("g\($0 % groups)") })], method: method)
    }

    @Test(arguments: all)
    func resultsAreComplete(family: ModelFamily) throws {
        let model = try fit(family), ordinary = try fit(family, effects: .none)
        #expect(model.parameterCount == ordinary.parameterCount + 1)
        #expect(model.logLikelihood > ordinary.logLikelihood + 5)
        #expect(model.extraParameters.map(\.kind) == ordinary.extraParameters.map(\.kind) + [.groupDeviation])
        #expect(model.groupEffects.count == 20 && model.pseudoRSquared == nil && model.pearsonDispersion == nil)
        #expect((model.intraclassCorrelation == nil) == family.isCount && (model.intraclassLimits == nil) == family.isCount)
        let test = try #require(model.extraTest)
        #expect(abs(test.statistic - 2 * (model.logLikelihood - ordinary.logLikelihood)) < 1e-7)
        #expect(model.diagnostics[0].test.pValue < 0.05)
        let p = try model.predict([1: .number(0.3)])
        if family.isOrdered {
            #expect(abs(p.categories.reduce(0) { $0 + $1.value } - 1) < 1e-8)
            #expect(p.categories.allSatisfy { $0.lower < $0.value && $0.value < $0.upper })
            // The averages of the fitted probabilities are close to the observed shares.
            for c in 0..<4 {
                let observed = Double(model.design.y.count { $0 == Double(c) }) / 400
                #expect(abs(model.categoryProbabilities[c].reduce(0, +) / 400 - observed) < 0.05)
            }
        } else {
            #expect(p.lower < p.value && p.value < p.upper && p.lower > 0)
        }
        if family.isCount {
            let shares = model.countShares(upTo: 400)
            #expect(abs(shares.reduce(0, +) - 1) < 1e-3)
        }
        if let curve = model.survival?.fitted { #expect(zip(curve, curve.dropFirst()).allSatisfy { $0.share >= $1.share }) }
        // The other method ends at the same place.
        let other = try fit(family, method: .bfgs)
        #expect(zip(model.parameters, other.parameters).allSatisfy { abs($0 - $1) < 1e-6 })
    }

    @Test func groupProblemsAreExplained() throws {
        for family in [ModelFamily.poisson, .orderedLogit, .weibull, .exponential] {
            // The same outcomes in every group.
            #expect(throws: ModelError.noGroupVariation("g", useInstead: family)) {
                try fit(family) { Double($0 / 20 % 4) + (family.isAcceleratedTime ? 1 : 0) }
            }
        }
        #expect(throws: ModelError.noVariationWithinGroups(group: "g", outcome: "y")) { try fit(.orderedLogit) { Double($0 % 20 % 4) } }
        #expect(throws: ModelError.sameDurationsWithinGroups(group: "g", outcome: "y")) { try fit(.weibull) { Double($0 % 20 + 1) } }
        // The groups explain all the overdispersion.
        #expect(throws: ModelError.noOverdispersionWithinGroups) {
            try fit(.negativeBinomial) { ($0 % 20 < 10 ? 2.0 : 12) + Double($0 / 20 % 3) }
        }
        #expect(throws: ModelError.unsupportedEffects) { try fit(.negativeBinomialLindley) }
    }
}
