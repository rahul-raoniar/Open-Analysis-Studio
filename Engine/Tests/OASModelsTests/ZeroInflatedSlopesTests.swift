import Foundation
import Testing
@testable import OASCore
@testable import OASData
@testable import OASModels

/// Zero-inflated counts with random slopes. Docs/Maths.md, section 15. The comparison with R and Python is in ReferenceTests.
struct ZeroInflatedSlopesTests {
    typealias Base = ZeroInflatedGroupsTests

    /// Columns with random effects in each part, 0 for the intercept, and whether those of a part are correlated.
    static let structures: [(counts: [Int], zeros: [Int], isCorrelated: Bool)] = [([0, 1], [], true), ([], [0, 1], true), ([1], [1], true), ([0, 1], [], false), ([0, 1], [0], true), ([0], [0, 1], true)]

    static func model<Rows: RowLikelihood>(_ counts: Rows, _ s: (counts: [Int], zeros: [Int], isCorrelated: Bool)) -> ZeroInflatedSlopesLikelihood<Rows>
    where Rows.Evaluator: LaneRowEvaluator {
        let structure = RandomStructure(columns: s.counts + s.zeros.map { $0 + 2 }, isCorrelated: s.isCorrelated, zeroStart: 2)
        return ZeroInflatedSlopesLikelihood(x: Base.x, offset: (0..<Base.n).map { 0.1 * cos(Double($0)) }, z: Base.z, y: Base.y, counts: counts,
                                            u: s.counts.map { Base.x.column($0) },
                                            w: s.zeros.map { Base.z.column($0) },
                                            covariance: structure.covariance, groups: Base.groups, count: 7, backend: LinearAlgebra.defaultBackend)
    }

    static func parameters(_ counts: some RowLikelihood, _ covariance: RandomCovariance) -> [Double] {
        [0.6, 0.3, -0.7, 0.4] + (counts.extraCount == 1 ? [-0.5] : []) + covariance.entries.enumerated().map { $1.row == $1.column ? -0.4 + 0.3 * Double($0) : 0.25 }
    }

    @Test(arguments: 0..<6) func derivatives(_ k: Int) {
        func check<Rows: RowLikelihood>(_ counts: Rows) where Rows.Evaluator: LaneRowEvaluator {
            let model = Self.model(counts, Self.structures[k]), p = Self.parameters(counts, model.covariance)
            for (a, b) in zip(model.gradient(at: p), NumericalDerivatives.gradient(at: p, value: model.value)) { #expect(abs(a - b) < 1e-5 * max(1, abs(a))) }
            let numeric = NumericalDerivatives.hessian(at: p, gradient: model.gradient)
            for (a, b) in zip(model.hessian(at: p).storage, numeric.storage) { #expect(abs(a - b) < 2e-6 * max(1, abs(a))) }
        }
        check(PoissonRows(Base.y))
        check(NegativeBinomialRows(Base.y))
    }

    /// With a slope that hardly differs, this is the model with random intercepts only, which has its own integration.
    @Test func withoutSlopesItHasInterceptsOnly() {
        for counts in [0, 1] {
            func check<Rows: RowLikelihood>(_ rows: Rows) where Rows.Evaluator: LaneRowEvaluator {
                let head = [0.6, 0.3, -0.7, 0.4] + (rows.extraCount == 1 ? [-0.5] : [])
                let both = Self.model(rows, ([0, 1], [0], false)).value(at: head + [-0.3, -14, 0.2])
                #expect(abs(both - Base.model(rows, (true, true)).value(at: head + [-0.3, 0.2])) < 1e-7)
                let zeros = Self.model(rows, ([], [0, 1], true)).value(at: head + [0.2, 0, -14])
                #expect(abs(zeros - Base.model(rows, (false, true)).value(at: head + [0.2])) < 1e-7)
            }
            if counts == 0 { check(PoissonRows(Base.y)) } else { check(NegativeBinomialRows(Base.y)) }
        }
    }

    /// Eight places at once give the numbers of one place at a time.
    @Test func lanes() {
        let at = SIMD8<Double>(-700, -80, -3.3, -1e-9, 0, 2.7, 60, 290)
        let exponentials = Lanes.exp(at), arguments = SIMD8<Double>(0, 1e-18, 3e-9, 0.02, 0.9, 1.1, 700, 1e200), logs = Lanes.log1p(arguments)
        for k in 0..<8 {
            #expect(abs(exponentials[k] / exp(at[k]) - 1) < 1e-15 * max(4, abs(at[k])))
            let near: Double = log1p(arguments[k]), far: Double = log(at[k] + 701)
            #expect(abs(logs[k] - near) <= 1e-15 * abs(near))
            #expect(abs(Lanes.log(at + 701)[k] - far) < 2e-15 * max(1, abs(far)))
        }
        func check(_ rows: some LaneRowEvaluator, _ row: Int) {
            let index = SIMD8<Double>(-30, -4, -1, 0, 0.5, 2, 5, 12), lanes = rows.lanes(row: row, index), values = rows.values(row: row, index)
            for k in 0..<8 {
                let one = rows.derivatives(row: row, index: index[k]), value = rows.value(row: row, index: index[k])
                for (a, b) in [(values[k], value), (lanes.value[k], value), (lanes.index[k], one.index), (lanes.indexIndex[k], one.indexIndex),
                               (lanes.dA[k], one.dA), (lanes.indexA[k], one.indexA), (lanes.dAA[k], one.dAA)] { #expect(abs(a - b) < 1e-11 * max(1, abs(b))) }
            }
        }
        for row in [0, 1, 4, 5] {
            check(PoissonRows(Base.y), row)
            check(NegativeBinomialRows(Base.y).evaluator([-0.5])!, row)
        }
    }

    // MARK: Whole models

    /// 60 sites with 15 rows each. The effect of x on the count differs between sites, and so does that of w on the extra zeros.
    static let columns: [DataColumn] = {
        var state: UInt64 = 5
        func uniform() -> Double {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            return (Double((state ^ state >> 29) >> 12) + 0.5) / 4503599627370496
        }
        func normal() -> Double { (-2 * log(uniform())).squareRoot() * cos(2 * .pi * uniform()) }
        var x: [Double] = [], w = x, count = x, constant = x
        for site in 0..<60 {
            let a = 0.4 * normal(), b = 0.4 * normal(), c = normal(), d = 0.9 * normal()
            for _ in 0..<15 {
                x.append(normal())
                w.append(normal())
                constant.append(Double(site % 4))
                let mean = exp(1 + a + (0.3 + b) * x.last!), isExtra = uniform() < 1 / (1 + exp(0.8 - c - (0.5 + d) * w.last!)), draw = uniform()
                var k = 0.0, term = exp(-mean), sum = term
                while sum < draw, k < 500 { k += 1; term *= mean / k; sum += term }
                count.append(isExtra ? 0 : k)
            }
        }
        let cells: [(String, [Cell])] = [("site", (0..<900).map { .text("S\($0 / 15)") }), ("x", x.map { .number($0) }), ("w", w.map { .number($0) }),
                                         ("count", count.map { .number($0) }), ("size", constant.map { .number($0) })]
        return cells.enumerated().map { DataColumn(id: $0, name: $1.0, cells: $1.1) }
    }()

    static func specification(_ parts: (Bool, Bool), slopes: Set<Int> = [], zeroSlopes: Set<Int> = [], isCorrelated: Bool = true, second: [Int] = [2]) -> ModelSpecification {
        var spec = ModelSpecification(family: .zeroInflatedPoisson, outcome: 3, group: 0, predictors: [.init(column: 1), .init(column: 2)], secondPredictors: second.map { .init(column: $0) })
        spec.effects = .mixed
        (spec.hasRandomIntercept, spec.hasRandomZeroIntercept) = parts
        (spec.randomSlopes, spec.randomZeroSlopes, spec.correlatesRandomEffects) = (slopes, zeroSlopes, isCorrelated)
        return spec
    }

    @Test func slopesOfBothParts() throws {
        let fit = try FittedModel(Self.specification((false, false), slopes: [1], zeroSlopes: [2]), columns: Self.columns)
        #expect(fit.extraParameters.map(\.kind) == [.slopeDeviation("x"), .extraZeroSlopeDeviation("w")])
        #expect(fit.randomSlopes.map(\.name) == ["x"] && fit.zeroRandomSlopes.map(\.name) == ["w"])
        #expect(fit.randomSlopes[0].groups.count == 60 && fit.zeroRandomSlopes[0].groups.count == 60 && fit.groupEffects.isEmpty && fit.zeroGroupEffects.isEmpty)
        #expect(fit.slopeTests[1]!.pValue < 0.001 && fit.zeroSlopeTests[2]!.pValue < 0.05)
        // Each test compares with the model that lacks the slope.
        let without = try FittedModel(Self.specification((false, false), slopes: [1]), columns: Self.columns)
        #expect(abs(fit.zeroSlopeTests[2]!.statistic - 2 * (fit.logLikelihood - without.logLikelihood)) < 1e-6)
        // A row with a steep slope can have an average of several hundred, so the shares are added up far.
        let total = fit.countShares(upTo: 3000).reduce(0, +)
        #expect(abs(total - 1) < 1e-6)
        let first = try fit.predict([1: .number(fit.design.x[0, 1]), 2: .number(fit.design.x[0, 2])])
        #expect(abs(first.value - fit.fitted[0]) < 1e-10 && first.lower < first.value && first.value < first.upper)

        let copy = try #require(try SavedModels(try SavedModels(dataName: "Sites", models: [.init(name: "A", fit: fit, columns: Self.columns)]).encoded()).models[0].fit)
        #expect(copy.specification == fit.specification && copy.zeroRandomSlopes.map(\.deviation) == fit.zeroRandomSlopes.map(\.deviation))
        #expect(copy.zeroSlopeTests[2]?.statistic == fit.zeroSlopeTests[2]?.statistic)
    }

    @Test func methodsAgree() throws {
        let spec = Self.specification((true, false), slopes: [1])
        let a = try FittedModel(spec, columns: Self.columns, method: .newtonRaphson), b = try FittedModel(spec, columns: Self.columns, method: .bfgs)
        #expect(a.extraParameters.map(\.kind) == [.groupDeviation, .slopeDeviation("x"), .correlation("", "x")])
        #expect(abs(a.logLikelihood - b.logLikelihood) < 1e-8)
        for (a, b) in zip(a.coefficients + a.secondCoefficients, b.coefficients + b.secondCoefficients) { #expect(abs(a.value - b.value) < 1e-6 && abs(a.standardError - b.standardError) < 1e-6) }
    }

    @Test func refusals() {
        func attempt(_ spec: ModelSpecification) throws { _ = try FittedModel(spec, columns: Self.columns) }
        #expect(throws: ModelError.self) { try attempt(Self.specification((true, true), slopes: [1, 2])) }
        #expect(throws: ModelError.needsRandomEffect) { try attempt(Self.specification((false, false))) }
        // The slope of a variable that is not in the part does nothing.
        #expect(throws: ModelError.needsRandomEffect) { try attempt(Self.specification((false, false), zeroSlopes: [1])) }
    }
}
