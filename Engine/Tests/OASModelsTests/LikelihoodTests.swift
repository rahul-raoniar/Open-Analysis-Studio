import Foundation
import OASCore
import OASData
import Synchronization
import Testing
@testable import OASModels

/// Checks the hand-derived gradient and Hessian of every likelihood against numerical
/// differentiation, away from the maximum where errors cannot hide.
@Suite struct LikelihoodDerivativeTests {
    static let n = 40
    static let x = Matrix(columns: [
        [Double](repeating: 1, count: n), (0..<n).map { sin(Double($0) * 1.7) }, (0..<n).map { Double($0 * 7 % 5) - 2 },
    ])
    static let slopes = Matrix(columns: [x.column(1), x.column(2)])
    let backend = LinearAlgebra.defaultBackend

    private func check(_ objective: some Objective, at p: [Double]) {
        let gradient = objective.gradient(at: p)
        for (a, b) in zip(gradient, NumericalDerivatives.gradient(at: p, value: objective.value)) {
            #expect(abs(a - b) < 1e-5 * max(1, abs(a)))
        }
        let exact = objective.hessian(at: p), numeric = NumericalDerivatives.hessian(at: p, gradient: objective.gradient)
        for (a, b) in zip(exact.storage, numeric.storage) { #expect(abs(a - b) < 1e-6 * max(1, abs(a))) }
    }

    @Test func counts() {
        let y = (0..<Self.n).map { Double($0 * $0 % 6) }, offset = (0..<Self.n).map { Double($0 % 3) / 4 }
        check(IndexLikelihood(x: Self.x, offset: offset, rows: PoissonRows(y), backend: backend), at: [0.4, 0.2, -0.1])
        // Means below, around and above 1, where θ is computed in two ways.
        for constant in [-3, 0, 4.0] {
            check(IndexLikelihood(x: Self.x, offset: offset, rows: PoissonLindleyRows(y), backend: backend), at: [constant, 0.2, -0.1])
        }
        for logAlpha in [-6.0, 0.3, 2] {
            check(IndexLikelihood(x: Self.x, offset: offset, rows: NegativeBinomialRows(y), backend: backend),
                  at: [0.4, 0.2, -0.1, logAlpha])
        }
    }

    @Test func twoPartCounts() {
        let y = (0..<Self.n).map { Double(max(0, $0 * $0 % 9 - 3)) }, offset = (0..<Self.n).map { Double($0 % 3) / 4 }
        let z = Matrix(columns: [Self.x.column(0), Self.x.column(2)])
        check(TwoPartLikelihood(x: Self.x, offset: offset, z: z, rows: ZeroInflatedRows(y: y, counts: PoissonRows(y)),
                                backend: backend), at: [0.4, 0.2, -0.1, -0.5, 0.3])
        check(TwoPartLikelihood(x: Self.x, offset: offset, z: z, rows: ZeroInflatedRows(y: y, counts: NegativeBinomialRows(y)),
                                backend: backend), at: [0.4, 0.2, -0.1, -0.5, 0.3, -0.4])
        for nu in [-1.2, 0, 1.1] {
            check(TwoPartLikelihood(x: Self.x, offset: offset, z: z, rows: CMPRows(y), backend: backend),
                  at: [0.4, 0.2, -0.1, nu, 0.15])
        }
    }

    @Test func negativeBinomialLindley() {
        let y = (0..<Self.n).map { (i: Int) -> Double in
            let size = i % 11 == 0 ? 90 : 1
            return Double(i * i % 6 * size)
        }
        for logAlpha in [-3.0, -0.5, 1] {
            check(IndexLikelihood(x: Self.x, offset: nil, rows: NegativeBinomialLindleyRows(y), backend: backend),
                  at: [0.4, 0.2, -0.1, logAlpha])
        }
        // Probabilities sum to 1, with the mean and variance the formulas give.
        let counts = NegativeBinomialLindleyRows((0..<6000).map(Double.init)), v = NegativeBinomialLindleyRows.spread
        for (mean, alpha) in [(0.01, 0.5), (1, 0.05), (4, 0.3), (30, 0.1)] {
            let rows = counts.evaluator([log(alpha)])!
            let p = counts.y.indices.map { exp(rows.value(row: $0, index: log(mean))) }
            func average(_ f: (Double) -> Double) -> Double { zip(p, counts.y).reduce(0) { $0 + $1.0 * f($1.1) } }
            #expect(abs(average { _ in 1 } - 1) < 1e-11)
            #expect(abs(average { $0 } / mean - 1) < 1e-11)
            #expect(abs(average { ($0 - mean) * ($0 - mean) } / (mean + mean * mean * (alpha * (1 + v) + v)) - 1) < 1e-10)
        }
    }

    @Test func poissonLindleyDistribution() {
        let counts = PoissonLindleyRows((0..<40_000).map(Double.init))
        for mean in [0.001, 0.5, 1, 1.5, 40, 900] {
            let p = counts.y.indices.map { exp(counts.value(row: $0, index: log(mean))) }
            #expect(abs(p.reduce(0, +) - 1) < 1e-10)
            #expect(abs(zip(p, counts.y).reduce(0) { $0 + $1.0 * $1.1 } / mean - 1) < 1e-10)
        }
    }

    @Test func cmpDistribution() throws {
        for mean in [0.01, 0.7, 4, 60, 900] {
            for nu in [0.15, 0.6, 1, 2.5, 20] {
                let d = try #require(CMPDistribution(mean: mean, nu: nu))
                let p = (0..<20_000).map { exp(d.logProbability(Double($0))) }
                #expect(abs(p.reduce(0, +) - 1) < 1e-9)
                #expect(abs(p.enumerated().reduce(0) { $0 + Double($1.offset) * $1.element } / mean - 1) < 1e-9)
                if nu == 1 { #expect(abs(d.logProbability(3) - (3 * log(mean) - mean - log(6))) < 1e-9 * max(1, mean)) }
            }
        }
    }

    @Test func categories() {
        let y = (0..<Self.n).map { Double($0 * $0 % 7 % 4) }
        for link in [BinaryLink.logit, .probit] {
            check(IndexLikelihood(x: Self.slopes, offset: nil, rows: OrderedRows(y: y, categoryCount: 4, link: link), backend: backend),
                  at: [0.3, -0.2, -0.8, 0.1, 1.2])
        }
        check(MultinomialLikelihood(x: Self.x, y: y, categoryCount: 4, backend: backend),
              at: [0.1, 0.4, -0.3, 0.2, -0.5, 0.1, -0.2, 0.3, 0.25])
    }

    @Test func durations() {
        let times = (0..<Self.n).map { Double($0 * 13 % 11 + 1) }, events = (0..<Self.n).map { $0 % 4 == 0 ? 0.0 : 1 }
        for distribution in [DurationDistribution.exponential, .weibull, .logNormal, .logLogistic] {
            check(IndexLikelihood(x: Self.x, offset: nil, rows: DurationRows(distribution, times, events: events), backend: backend),
                  at: [1.6, 0.2, -0.1] + (distribution.hasShape ? [0.3] : []))
        }
        check(CoxLikelihood(Self.slopes, times: times, events: events), at: [0.4, -0.3])
    }

    @Test func groups() {
        let y = (0..<Self.n).map { cos(Double($0)) + Double($0 % 6) }
        check(MixedLikelihood(Self.x, y, groups: (0..<Self.n).map { $0 % 6 }, count: 6), at: [2, 0.3, -0.2, 0.2, -0.1])
    }
}

@Suite struct NewModelTests {
    private let n = 60
    private func number(_ id: Int, _ name: String, _ f: (Int) -> Double) -> DataColumn {
        var c = DataColumn(id: id, name: name, cells: (0..<n).map { .number(f($0)) })
        c.setKind(.numeric)
        return c
    }
    private func label(_ id: Int, _ name: String, _ f: (Int) -> String) -> DataColumn {
        DataColumn(id: id, name: name, cells: (0..<n).map { .text(f($0)) })
    }
    private func fit(_ family: ModelFamily, _ columns: [DataColumn], predictors: [Int] = [1],
                     change: (inout ModelSpecification) -> Void = { _ in }) throws -> FittedModel {
        var spec = ModelSpecification(family: family, outcome: 0, predictors: predictors.map { .init(column: $0) })
        change(&spec)
        return try FittedModel(spec, columns: columns)
    }
    private var x: DataColumn { number(1, "x") { Double($0 * 7 % 13) } }

    @Test func comparedModelsUseTheSameRows() throws {
        let y = number(0, "y") { Double($0 * $0 % 7 * ($0 % 5 == 0 ? 4 : $0 % 3)) }
        // Only the zero-inflated models use z, but its missing rows are left out of every model.
        let z = DataColumn(id: 2, name: "z", cells: (0..<n).map { $0 % 10 == 3 ? .empty : .number(Double($0 * 3 % 8) / 2) })
        let families = [ModelFamily.poisson, .negativeBinomial, .zeroInflatedPoisson]
        let base = ModelSpecification(family: .poisson, outcome: 0, predictors: [.init(column: 1)], secondPredictors: [.init(column: 2)])
        let fits = try ModelComparison.specifications(base, families: families).map { try FittedModel($0, columns: [y, x, z]) }
        #expect(fits.map(\.family) == families)
        #expect(fits.allSatisfy { $0.observations == 54 })
        for criterion in [ModelComparison.Criterion.aic, .bic] {
            let values = ModelComparison.ranking(fits, by: criterion).map { criterion.value(fits[$0])! }
            #expect(values.count == 3 && values == values.sorted())
        }
        let likelihoods = ModelComparison.ranking(fits, by: .logLikelihood).map { fits[$0].logLikelihood }
        #expect(likelihoods == likelihoods.sorted(by: >))
        #expect(ModelComparison.ranking(fits, by: .areaUnderROC).isEmpty)
    }

    /// Stops after the first question, a few steps in, and later in the tests of each variable.
    @Test(arguments: [0, 3, 12]) func fittingCanBeStopped(after questions: Int) throws {
        let y = number(0, "y") { Double($0 * $0 % 7 * ($0 % 5 == 0 ? 4 : $0 % 3)) }
        let spec = ModelSpecification(family: .negativeBinomial, outcome: 0, predictors: [.init(column: 1)])
        for method in [Optimizer.Method.newtonRaphson, .bfgs] {
            let asked = Mutex(0)
            #expect(throws: CancellationError.self) {
                try FittedModel(spec, columns: [y, x], method: method, isCancelled: {
                    asked.withLock { $0 += 1; return $0 > questions }
                })
            }
            // It ends soon after it is told to.
            #expect(asked.withLock { $0 } <= questions + 5)
        }
    }

    @Test func coxIsNotRanked() throws {
        let y = number(0, "y") { Double($0 * 13 % 11 + 1) }
        let base = ModelSpecification(family: .cox, outcome: 0, predictors: [.init(column: 1)])
        let fits = try ModelComparison.specifications(base, families: [.cox, .weibull]).map { try FittedModel($0, columns: [y, x]) }
        #expect(ModelComparison.ranking(fits, by: .aic) == [1])
    }

    @Test func reversingTheOrderFlipsTheSigns() throws {
        let columns = [label(0, "y") { ["a", "b", "c"][($0 * 7 % 13 + $0 % 5) % 3] }, x]
        let up = try fit(.orderedLogit, columns) { $0.order = ["b", "a", "c"] }
        let down = try fit(.orderedLogit, columns) { $0.order = ["c", "a", "b"] }
        #expect(abs(up.logLikelihood - down.logLikelihood) < 1e-10)
        #expect(abs(up.coefficients[0].value + down.coefficients[0].value) < 1e-9)
        #expect(throws: ModelError.needsOrder("y")) { try fit(.orderedLogit, columns) }
        #expect(throws: ModelError.needsOrder("y")) { try fit(.orderedLogit, columns) { $0.order = ["a", "b"] } }
        #expect(throws: ModelError.needsBaseOutcome("y")) { try fit(.multinomial, columns) }
    }

    @Test func probabilitiesAndEffectsAddUp() throws {
        let columns = [label(0, "y") { ["a", "b", "c"][($0 * 7 % 13 + $0 % 5) % 3] }, x]
        for family in [ModelFamily.orderedProbit, .multinomial] {
            let model = try fit(family, columns) { $0.order = ["a", "b", "c"]; $0.baseOutcome = "b" }
            #expect(abs(model.marginalEffects.reduce(0) { $0 + $1.value }) < 1e-12)
            #expect(abs(try model.predict([1: .number(4)]).categories.reduce(0) { $0 + $1.value } - 1) < 1e-12)
        }
    }

    @Test func countProblemsAreExplained() throws {
        // Every count is close to 3, so there is less variation than Poisson expects.
        let steady = number(0, "y") { Double(2 + $0 % 3) }
        #expect(throws: ModelError.noOverdispersion(useInstead: .poisson)) { try fit(.negativeBinomial, [steady, x]) }
        // More variation than Poisson has, but less than the Lindley part alone implies.
        let mild = number(0, "y") { Double([1, 2, 3, 4, 7, 9, 2, 5][$0 * 5 % 8]) }
        #expect(throws: Never.self) { try fit(.negativeBinomial, [mild, x]) }
        for counts in [steady, mild] {
            #expect(throws: ModelError.noVariationBeyondLindley) { try fit(.negativeBinomialLindley, [counts, x]) }
        }
        #expect(throws: ModelError.notCounts("y")) { try fit(.poisson, [number(0, "y") { Double($0) + 0.5 }, x]) }
        #expect(throws: ModelError.notCounts("y")) { try fit(.poisson, [number(0, "y") { Double($0) - 1 }, x]) }
        #expect(throws: ModelError.unsuitableExposure("e")) {
            try fit(.poisson, [steady, x, number(2, "e") { Double($0) }]) { $0.exposure = 2 }
        }
        #expect(throws: ModelError.usedTwice("x")) { try fit(.poisson, [steady, x]) { $0.exposure = 1 } }
        let never = label(2, "g") { $0 < 20 ? "none" : "some" }
        let zeros = number(0, "y") { $0 < 20 ? 0 : Double($0 % 4) }
        #expect(throws: ModelError.noFiniteEstimate(["g = none"])) {
            try fit(.poisson, [zeros, x, never], predictors: [1, 2]) { $0.predictors[1].reference = "some" }
        }
    }

    @Test func secondPartProblemsAreExplained() throws {
        let steady = number(0, "y") { Double(2 + $0 % 3) }
        #expect(throws: ModelError.noExcessZeros(useInstead: .poisson)) { try fit(.zeroInflatedPoisson, [steady, x]) }
        #expect(throws: ModelError.needsDispersionPredictors) { try fit(.heterogeneousCMP, [steady, x]) }
        // The second part has variables, collinearity and missing rows of its own.
        let z = number(2, "z") { Double($0 % 4) }, twice = number(3, "twice") { Double($0 % 4) * 2 }
        let counts = number(0, "y") { $0 % 3 == 0 ? 0 : Double($0 * 7 % 5 + 1) }
        #expect(throws: ModelError.collinear(["twice"])) {
            try fit(.zeroInflatedPoisson, [counts, x, z, twice]) { $0.secondPredictors = [.init(column: 2), .init(column: 3)] }
        }
        #expect(throws: ModelError.usedTwice("z")) {
            try fit(.zeroInflatedPoisson, [counts, x, z]) { $0.exposure = 2; $0.secondPredictors = [.init(column: 2)] }
        }
        let model = try fit(.zeroInflatedPoisson, [counts, x, z]) { $0.secondPredictors = [.init(column: 2)] }
        #expect(model.coefficients.map(\.variable).contains("x") && model.secondCoefficients.map(\.variable).contains("z"))
        #expect(model.marginalEffects.map(\.variable) == ["x", "z"])
    }

    /// R's glmmTMB finds the same estimate with the exposure, and none in the other two cases.
    @Test func cmpSaysWhenCountsVaryTooMuch() throws {
        let table = try TextTable.read(contentsOf: dataFolder.appending(path: "segments.csv"))
        func id(_ name: String) -> Int { table[name]!.id }
        var spec = ModelSpecification(family: .cmp, outcome: id("crashes"), predictors: ["aadt_thousands", "curvature", "surface", "shoulder"].map {
            .init(column: id($0), reference: table[$0]!.kind == .numeric ? nil : table[$0]!.levels[0])
        })
        #expect(throws: ModelError.tooDispersed) { try FittedModel(spec, columns: table.columns) }
        spec.exposure = id("length_km")
        #expect(abs(try FittedModel(spec, columns: table.columns).logLikelihood + 881.1629) < 1e-4)
        spec.family = .heterogeneousCMP
        spec.secondPredictors = [.init(column: id("curvature")), .init(column: id("shoulder"), reference: "No")]
        #expect(throws: ModelError.tooDispersedInPart) { try FittedModel(spec, columns: table.columns) }
    }

    /// R gives 0.731969045; many rows here share a fitted probability.
    @Test func rocAreaCountsTiesAsHalf() throws {
        let table = try TextTable.read(contentsOf: dataFolder.appending(path: "crashes.csv"))
        func id(_ name: String) -> Int { table[name]!.id }
        var spec = ModelSpecification(family: .logit, outcome: id("injury"), predictors: [
            .init(column: id("speed_limit")), .init(column: id("helmet"), reference: "No"),
            .init(column: id("severity"), reference: "Fatal")])
        spec.event = "1"
        #expect(abs(try FittedModel(spec, columns: table.columns).areaUnderROC! - 0.731969045) < 1e-8)
    }

    /// This likelihood has several peaks. The highest were found by climbing from 300 random
    /// starts in Python, and R's glmmTMB agrees on the full model when started near it.
    @Test(arguments: [Optimizer.Method.newtonRaphson, .bfgs]) func zeroInflationFindsTheHighestPeak(method: Optimizer.Method) throws {
        let table = try TextTable.read(contentsOf: dataFolder.appending(path: "segments.csv"))
        func id(_ name: String) -> Int { table[name]!.id }
        var spec = ModelSpecification(family: .zeroInflatedNegativeBinomial, outcome: id("crashes"), predictors: ["aadt_thousands", "curvature", "surface", "shoulder"].map {
            .init(column: id($0), reference: table[$0]!.kind == .numeric ? nil : table[$0]!.levels[0])
        })
        spec.exposure = id("length_km")
        spec.secondPredictors = [.init(column: id("curvature")), .init(column: id("shoulder"), reference: "No")]
        let model = try FittedModel(spec, columns: table.columns, method: method)
        #expect(abs(model.logLikelihood + 878.8919) < 1e-3)
        #expect(abs(model.nullLogLikelihood + 930.1395) < 1e-3)
        #expect(abs(model.diagnostics[1].test.statistic - 13.918) < 2e-3)
        #expect(abs(model.diagnostics[2].test.statistic - 19.931) < 2e-3)
    }

    @Test func cmpCopesWithLessVariationThanPoisson() throws {
        let model = try fit(.cmp, [number(0, "y") { Double(2 + $0 % 3) }, x])
        #expect(model.extraParameters[0].lower > 1)
        #expect(abs(model.fitted.reduce(0, +) / 60 - 3) < 0.02)
    }

    @Test func durationProblemsAreExplained() throws {
        let time = number(0, "t") { Double($0 % 9 + 1) }
        let ended = label(2, "ended") { $0 % 3 == 0 ? "No" : "Yes" }
        for family in ModelFamily.allCases where family.isSurvival {
            #expect(throws: ModelError.notDurations("t")) { try fit(family, [number(0, "t") { Double($0) }, x]) }
            #expect(throws: ModelError.needsEvent("ended")) { try fit(family, [time, x, ended]) { $0.status = 2 } }
            let all = try fit(family, [time, x]), some = try fit(family, [time, x, ended]) { $0.status = 2; $0.event = "Yes" }
            #expect(all.design.events!.reduce(0, +) == 60 && some.design.events!.reduce(0, +) == 40)
        }
    }

    @Test func groupProblemsAreExplained() throws {
        let y = number(0, "y") { sin(Double($0 * $0)) }
        // Groups that each hold the same mix of values have no variation between them.
        let same = number(0, "y") { Double($0 / 6 % 5) + Double($0 % 6) * 1e-3 }
        let group = label(2, "g") { "g\($0 % 6)" }
        #expect(throws: ModelError.noGroupVariation("g", useInstead: .linear)) { try fit(.mixed, [same, x, group]) { $0.group = 2 } }
        #expect(throws: ModelError.needsGroup) { try fit(.mixed, [y, x, group]) }
        #expect(throws: ModelError.unsuitableGroup("id")) {
            try fit(.mixed, [y, x, label(2, "id") { "r\($0)" }]) { $0.group = 2 }
        }
    }
}
