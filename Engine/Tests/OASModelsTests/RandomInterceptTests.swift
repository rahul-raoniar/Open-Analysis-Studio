import Foundation
import OASCore
import OASData
import Testing
@testable import OASModels

/// Docs/Maths.md, sections 1 and 2. The comparison with R and Python is in ReferenceTests.
@Suite struct RandomInterceptTests {
    private static let n = 60
    private static let x = Matrix(columns: [
        [Double](repeating: 1, count: n), (0..<n).map { sin(Double($0) * 1.7) }, (0..<n).map { Double($0 * 7 % 5) - 2 },
    ])
    /// Seven groups of different size, the first with a single row.
    private static let groups = (0..<n).map { i in [0, 1, 5, 12, 21, 33, 45].lastIndex { $0 <= i }! }
    private static let y = (0..<n).map { i in sin(Double(i * i)) + 0.8 * cos(Double(groups[i]) * 2) > 0 ? 1.0 : 0 }
    private let backend = LinearAlgebra.defaultBackend

    private func likelihood(_ link: BinaryLink, _ y: [Double] = Self.y, _ x: Matrix = Self.x, _ groups: [Int] = Self.groups,
                            backend: any LinearAlgebraBackend = LinearAlgebra.defaultBackend) -> RandomInterceptLikelihood<BinaryRows> {
        RandomInterceptLikelihood(x: x, offset: nil, rows: BinaryRows(y: y, link: link), groups: groups,
                                  count: groups.max()! + 1, backend: backend)
    }

    private func check(_ objective: some Objective, at p: [Double]) {
        let gradient = objective.gradient(at: p)
        for (a, b) in zip(gradient, NumericalDerivatives.gradient(at: p, value: objective.value)) {
            #expect(abs(a - b) < 1e-5 * max(1, abs(a)))
        }
        let exact = objective.hessian(at: p), numeric = NumericalDerivatives.hessian(at: p, gradient: objective.gradient)
        for (a, b) in zip(exact.storage, numeric.storage) { #expect(abs(a - b) < 1e-6 * max(1, abs(a))) }
    }

    // MARK: Likelihood

    @Test(arguments: [0.05, 0.6, 1, 4])
    func derivatives(sigma: Double) {
        for link in [BinaryLink.logit, .probit] { check(likelihood(link), at: [0.2, 0.5, -0.3, log(sigma)]) }
        let counts = (0..<Self.n).map { Double($0 * $0 % 7) }, offset = (0..<Self.n).map { cos(Double($0)) }
        // One extra parameter, with an offset.
        check(RandomInterceptLikelihood(x: Self.x, offset: offset, rows: NegativeBinomialRows(counts), groups: Self.groups,
                                        count: 7, backend: backend), at: [0.6, 0.2, 0.1, -0.4, log(sigma)])
        // Two in the same row: the cut-points of an ordered outcome.
        let slopes = Matrix(columns: [Self.x.column(1), Self.x.column(2)])
        check(RandomInterceptLikelihood(x: slopes, offset: nil, rows: OrderedRows(y: counts.map { min($0, 3) }, categoryCount: 4, link: .logit),
                                        groups: Self.groups, count: 7, backend: backend), at: [0.3, -0.2, -0.8, 0.1, 1.2, log(sigma)])
    }

    /// A plain sum over a very fine grid, group by group.
    private func bruteForce(_ link: BinaryLink, _ y: [Double], _ index: [Double], sigma: Double) -> Double {
        let step = 2e-3, logs = (-6000...6000).map { k in
            let v = Double(k) * step
            return zip(index, y).reduce(-0.5 * v * v) { $0 + link.logLikelihood($1.0 + sigma * v, y: $1.1) }
        }
        let largest = logs.max()!
        return largest + log(logs.reduce(0) { $0 + exp($1 - largest) } * step / (2 * Double.pi).squareRoot())
    }

    @Test(arguments: [BinaryLink.logit, .probit])
    func extremeGroups(link: BinaryLink) {
        for (rows, ones) in [(1, 1), (200, 200), (200, 0), (200, 1), (30, 15)] {
            let y = (0..<rows).map { $0 < ones ? 1.0 : 0 }, x = Matrix(columns: [(0..<rows).map { 1 + 0.5 * sin(Double($0)) }])
            for sigma in [0.01, 1, 8, 40] {
                let model = likelihood(link, y, x, [Int](repeating: 0, count: rows)), exact = bruteForce(link, y, x.column(0), sigma: sigma)
                #expect(abs(model.value(at: [1, log(sigma)]) - exact) < 1e-9 * max(1, abs(exact)), "\(rows) \(ones) \(sigma)")
                #expect(!model.hessian(at: [1, log(sigma)]).storage.contains { !$0.isFinite })
            }
        }
    }

    /// The search can try any σ, and must get an answer at once.
    @Test func hugeDeviationsEnd() {
        for sigma in [1e3, 1e8, 1e200, .infinity] { _ = likelihood(.logit).value(at: [0.2, 0.5, -0.3, log(sigma)]) }
        #expect(likelihood(.logit).value(at: [0.2, 0.5, -0.3, log(1e8)]).isNaN)
    }

    @Test func integrationSettles() {
        for link in [BinaryLink.logit, .probit] {
            var model = likelihood(link)
            let p = [0.2, 0.5, -0.3, log(3)]
            model.tolerance = 1e-13
            let exact = model.value(at: p), slope = model.gradient(at: p)
            var last = Double.infinity
            for tolerance in [1.0, 1e-2, 1e-5, 1e-8] {
                model.tolerance = tolerance
                let error = abs(model.value(at: p) - exact)
                #expect(error <= last + 1e-12)
                last = error
            }
            #expect(last < 1e-11)
            #expect(zip(model.gradient(at: p), slope).allSatisfy { abs($0 - $1) < 1e-9 })
        }
    }

    @Test(arguments: [BinaryLink.logit, .probit])
    func approachesTheOrdinaryModel(link: BinaryLink) {
        let model = likelihood(link), ordinary = BinaryLikelihood(x: Self.x, y: Self.y, link: link, backend: backend)
        let b = [0.2, 0.5, -0.3], slope = model.slopeAtZero(b)
        let small = model.gradient(at: b + [log(1e-6)]), plain = ordinary.gradient(at: b)
        #expect(zip(small, plain).allSatisfy { abs($0 - $1) < 1e-8 })
        // The gain grows as σ²T/2.
        for sigma in [1e-2, 1e-3] {
            let gain = (model.value(at: b + [log(sigma)]) - ordinary.value(at: b)) / (sigma * sigma)
            #expect(abs(gain - slope / 2) < 1e5 * sigma * sigma)
        }
        let response = SingleResponse.averaged(link, sigma: 1e-9), alone = SingleResponse.binary(link)
        for index in [-6.0, -0.4, 0, 3] {
            let a = response.derivatives(index), b = alone.derivatives(index)
            #expect(abs(a.mean - b.mean) < 1e-12 && abs(a.slope - b.slope) < 1e-12 && abs(a.bend - b.bend) < 1e-12)
        }
    }

    // MARK: Whole models

    private func columns(_ y: (Int) -> Bool, group: (Int) -> Int, count: Int) -> [DataColumn] {
        var x = DataColumn(id: 1, name: "x", cells: (0..<count).map { .number(sin(Double($0) * 1.3)) })
        x.setKind(.numeric)
        return [DataColumn(id: 0, name: "y", cells: (0..<count).map { .text(y($0) ? "Yes" : "No") }), x,
                DataColumn(id: 2, name: "g", cells: (0..<count).map { .text("g\(group($0))") })]
    }
    private func fit(_ family: ModelFamily, _ columns: [DataColumn], method: Optimizer.Method = .newtonRaphson,
                     backend: any LinearAlgebraBackend = LinearAlgebra.defaultBackend,
                     change: (inout ModelSpecification) -> Void = { _ in }) throws -> FittedModel {
        var spec = ModelSpecification(family: family, outcome: 0, event: "Yes", group: 2, predictors: [.init(column: 1)])
        spec.effects = .mixed
        change(&spec)
        return try FittedModel(spec, columns: columns, backend: backend, method: method)
    }
    /// 300 rows in 20 groups that clearly differ.
    private var varied: [DataColumn] {
        columns({ sin(Double($0 * $0)) + cos(Double($0 % 20) * 2) + 0.5 * sin(Double($0) * 1.3) > 0 }, group: { $0 % 20 }, count: 300)
    }

    @Test(arguments: [ModelFamily.logit, .probit])
    func resultsAreComplete(family: ModelFamily) throws {
        let model = try fit(family, varied), ordinary = try fit(family, varied) { $0.effects = .none }
        #expect(model.parameterCount == ordinary.parameterCount + 1)
        #expect(model.logLikelihood > ordinary.logLikelihood)
        #expect(model.extraParameters.map(\.kind) == [.groupDeviation])
        #expect(model.design.groupSizes == [Int](repeating: 15, count: 20) && model.groupEffects.count == 20)
        #expect(model.pseudoRSquared == nil && ordinary.pseudoRSquared != nil)
        #expect(ordinary.intraclassCorrelation == nil && ordinary.groupEffects.isEmpty)
        let limits = try #require(model.intraclassLimits), share = try #require(model.intraclassCorrelation)
        #expect(limits.lower < share && share < limits.upper)
        let test = try #require(model.extraTest)
        #expect(abs(test.statistic - 2 * (model.logLikelihood - ordinary.logLikelihood)) < 1e-9)
        #expect(abs(test.pValue - Distributions.chiSquaredUpperP(test.statistic, df: 1) / 2) < 1e-15)
        // The averaged effect is close to the ordinary model's; the coefficient is larger.
        #expect(abs(model.coefficients[1].value) > abs(ordinary.coefficients[1].value))
        #expect(abs(model.marginalEffects[0].value / ordinary.marginalEffects[0].value - 1) < 0.15)
    }

    @Test(arguments: [ModelFamily.logit, .probit])
    func methodsAndBackendsAgree(family: ModelFamily) throws {
        let first = try fit(family, varied)
        for method in [Optimizer.Method.newtonRaphson, .bfgs] {
            for backend in [LinearAlgebra.defaultBackend, PureSwiftBackend()] {
                let other = try fit(family, varied, method: method, backend: backend)
                #expect(zip(first.parameters, other.parameters).allSatisfy { abs($0 - $1) < 1e-7 })
                #expect(zip(first.covariance.storage, other.covariance.storage).allSatisfy { abs($0 - $1) < 1e-7 })
            }
        }
    }

    @Test(arguments: [ModelFamily.logit, .probit])
    func groupProblemsAreExplained(family: ModelFamily) throws {
        // Every group holds the same mix of outcomes.
        let same = columns({ $0 / 6 % 2 == 0 }, group: { $0 % 6 }, count: 120)
        let error = ModelError.noGroupVariation("g", useInstead: family)
        #expect(throws: error) { try fit(family, same) }
        #expect(error.localizedDescription.contains("without random effects"))
        // Every row of a group has the same outcome.
        let constant = columns({ $0 % 10 < 5 }, group: { $0 % 10 }, count: 100)
        #expect(throws: ModelError.noVariationWithinGroups(group: "g", outcome: "y")) { try fit(family, constant) }
        #expect(throws: ModelError.unsuitableGroup("g")) { try fit(family, columns({ $0 % 3 == 0 }, group: { $0 }, count: 60)) }
        #expect(throws: ModelError.unsuitableGroup("g")) { try fit(family, columns({ $0 % 3 == 0 }, group: { _ in 1 }, count: 60)) }
        #expect(throws: ModelError.needsGroup) { try fit(family, varied) { $0.group = nil } }
        #expect(throws: ModelError.usedTwice("x")) { try fit(family, varied) { $0.group = 1 } }
        #expect(throws: ModelError.needsRandomParameter) { try fit(family, varied) { $0.effects = .randomParameters } }
    }

    @Test func comparisonKeepsTheGroups() {
        var base = ModelSpecification(family: .logit, outcome: 0, event: "Yes", group: 2, predictors: [.init(column: 1)])
        #expect(ModelComparison.specifications(base, families: [.logit, .probit]).allSatisfy { $0.alsoComplete == [1] })
        base.effects = .mixed
        let all = ModelComparison.specifications(base, families: [.logit, .probit])
        #expect(all.allSatisfy { $0.effects == .mixed && $0.alsoComplete == [1, 2] })
        #expect(ModelComparison.specifications(base, families: [.linear])[0].effects == .none)
        #expect(ModelComparison.specifications(base, families: [.negativeBinomialLindley])[0].effects == .mixed)
        #expect(ModelComparison.specifications(base, families: [.cox])[0].effects == .mixed)
        #expect(ModelComparison.specifications(base, families: [.cmp])[0].effects == .mixed)
        #expect(ModelComparison.specifications(base, families: [.zeroInflatedPoisson])[0].effects == .mixed)
        base.randomCategoryEffects = [.init(variable: nil, category: "B")]
        let multinomial = ModelComparison.specifications(base, families: [.multinomial])[0]
        #expect(multinomial.effects == .mixed && multinomial.randomCategoryEffects == base.randomCategoryEffects)
    }
}
