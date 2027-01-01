import Foundation
import Testing
@testable import OASCore
@testable import OASData
@testable import OASModels

/// Zero-inflated counts with random intercepts. Docs/Maths.md, section 13. The comparison with R and Python is in ReferenceTests.
struct ZeroInflatedGroupsTests {
    static let n = 40
    static let x = Matrix(columns: [[Double](repeating: 1, count: n), (0..<n).map { sin(Double($0) * 1.7) }])
    static let z = Matrix(columns: [[Double](repeating: 1, count: n), (0..<n).map { Double($0 * 7 % 5) / 2 - 1 }])
    static let y = (0..<n).map { $0 % 3 == 0 ? 0 : Double($0 * $0 % 7) }
    /// Seven groups of different size, the first with a single row.
    static let groups = (0..<n).map { i in [0, 1, 4, 9, 16, 24, 31].lastIndex { $0 <= i }! }
    static let parts = [(true, false), (false, true), (true, true)]

    static func model<Rows: RowLikelihood>(_ counts: Rows, _ parts: (Bool, Bool)) -> ZeroInflatedGroupsLikelihood<Rows> {
        ZeroInflatedGroupsLikelihood(x: x, offset: (0..<n).map { 0.1 * cos(Double($0)) }, z: z, y: y, counts: counts, inCounts: parts.0, inZeros: parts.1,
                                     groups: groups, count: 7, backend: LinearAlgebra.defaultBackend)
    }

    @Test func derivatives() {
        func check<Rows: RowLikelihood>(_ counts: Rows) {
            for parts in Self.parts {
                let model = Self.model(counts, parts)
                let p = [0.6, 0.3, -0.7, 0.4] + (counts.extraCount == 1 ? [-0.5] : []) + (parts.0 ? [-0.3] : []) + (parts.1 ? [0.2] : [])
                for (a, b) in zip(model.gradient(at: p), NumericalDerivatives.gradient(at: p, value: model.value)) { #expect(abs(a - b) < 1e-5 * max(1, abs(a))) }
                let numeric = NumericalDerivatives.hessian(at: p, gradient: model.gradient)
                for (a, b) in zip(model.hessian(at: p).storage, numeric.storage) { #expect(abs(a - b) < 2e-6 * max(1, abs(a))) }
            }
        }
        check(PoissonRows(Self.y))
        check(NegativeBinomialRows(Self.y))
    }

    /// Without spread this is the ordinary zero-inflated model, and without extra zeros the count model with a random intercept.
    @Test func limits() {
        let head = [0.6, 0.3, -0.7, 0.4], counts = PoissonRows(Self.y), offset = (0..<Self.n).map { 0.1 * cos(Double($0)) }
        let ordinary = TwoPartLikelihood(x: Self.x, offset: offset, z: Self.z, rows: ZeroInflatedRows(y: Self.y, counts: counts), backend: LinearAlgebra.defaultBackend)
        for parts in Self.parts {
            let small = Self.model(counts, parts).value(at: head + (parts.0 && parts.1 ? [-12, -12] : [-12]))
            #expect(abs(small - ordinary.value(at: head)) < 1e-6)
        }
        let grouped = RandomInterceptLikelihood(x: Self.x, offset: offset, rows: counts, groups: Self.groups, count: 7, backend: LinearAlgebra.defaultBackend)
        #expect(abs(Self.model(counts, (true, false)).value(at: [0.6, 0.3, -40, 0, -0.3]) - grouped.value(at: [0.6, 0.3, -0.3])) < 1e-7)
    }

    /// 200 zeros and eight counts of 19: two peaks with a deep valley between them. The reference is a plain fine sum.
    @Test func findsBothPeaks() {
        let y = [Double](repeating: 0, count: 200) + [Double](repeating: 19, count: 8), ones = Matrix(columns: [[Double](repeating: 1, count: 208)])
        let model = ZeroInflatedGroupsLikelihood(x: ones, offset: nil, z: ones, y: y, counts: PoissonRows(y), inCounts: true, inZeros: false,
                                                 groups: [Int](repeating: 0, count: 208), count: 1, backend: LinearAlgebra.defaultBackend)
        let share = 0.1, step = 0.001
        let heights = (-9000...9000).map { k -> Double in
            let v = Double(k) * step, mu = exp(2 * v), zero = log(share + (1 - share) * exp(-mu))
            return 200 * zero + 8 * (log(1 - share) + 19 * 2 * v - mu - lgamma(20)) - v * v / 2
        }
        let top = heights.max()!, reference = top + log(heights.reduce(0) { $0 + exp($1 - top) } * step) - 0.5 * log(2 * .pi)
        #expect(abs(model.value(at: [0, log(share / (1 - share)), log(2)]) - reference) < 1e-8)
    }

    /// A search can step to absurd values, with endless counts and hardly any spread. This group came from one, and one of its boxes was halved forever. That happens only with all digits.
    @Test func absurdValuesEnd() {
        let y: [Double] = [0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 3, 1, 2, 5, 3, 1, 2, 6], n = y.count
        let index = [147.69167268926427, 160.47290844869767, 148.71275138118918, 144.55215987627298, 152.11754651807192, 157.9447408461363, 131.07773282234368, 153.85826328172183, 140.17811690332363,
                     145.86652339453178, 132.15102315114424, 152.05005337067564, 137.60910496436088, 125.23507015867673, 147.7006736202714, 142.2990551962279, 170.9588215884999, 126.42370240386867]
        let zeros = [2241.5128843768766, -252.73638325424824, 1869.299867859983, 2656.64503447766, 1495.4745816025652, -103.79389832242241, 1353.867363097955, 1612.3572403460382, -1005.9551376796535,
                     1722.6480616651133, 597.1867374329196, 240.27493257466082, 632.2645286961621, 1992.0689929395032, 157.5993693813321, -569.6688721638809, 1878.2294568577304, 688.7915947004453]
        let model = ZeroInflatedGroupsLikelihood(x: Matrix(columns: [[Double](repeating: 1, count: n)]), offset: index, z: Matrix(columns: [zeros]), y: y,
                                                 counts: PoissonRows(y), inCounts: true, inZeros: false, groups: [Int](repeating: 0, count: n), count: 1,
                                                 backend: LinearAlgebra.defaultBackend)
        #expect(!(model.value(at: [0, 1, log(2.338122818031638e-37)]) > -1e20))  // very low, or not a number
    }

    // MARK: Whole models

    static func wave(_ i: Int, _ a: Double) -> Double { let x = sin(Double(i + 1) * a) * 43758.5453; return x - x.rounded(.down) }
    /// 50 sites with 10 rows each.
    static let columns: [DataColumn] = {
        let rows = 0..<500, site = rows.map { $0 / 10 }, x = rows.map { 2 * wave($0, 12.9898) - 1 }
        func poisson(_ mean: Double, _ draw: Double) -> Double {
            var k = 0.0, term = exp(-mean), sum = term
            while sum < draw, k < 200 { k += 1; term *= mean / k; sum += term }
            return k
        }
        let count = rows.map { i -> Double in
            let a = 2 * (wave(site[i], 3.17) - 0.5), b = 4 * (wave(site[i], 7.77) - 0.5)
            return wave(i, 78.233) < 1 / (1 + exp(1 - b)) ? 0 : poisson(exp(1 + a + 0.5 * x[i]), wave(i, 39.425))
        }
        let cells: [(String, [Cell])] = [
            ("site", site.map { .text("S\($0)") }), ("x", x.map { .number($0) }), ("count", count.map { .number($0) }),
            ("split", rows.map { .number(site[$0] < 15 ? 0 : count[$0] + 1) }),
// The same counts at every site, and sites that differ with hardly any variation inside them.
            ("equal", rows.map { .number([0, 0, 0, 3, 2, 4, 3, 5, 1, 3][$0 % 10]) }),
            ("steady", rows.map { .number($0 % 10 < 3 ? 0 : Double(3 + 6 * (site[$0] % 2) + $0 % 2)) }),
        ]
        return cells.enumerated().map { DataColumn(id: $0, name: $1.0, cells: $1.1) }
    }()
    static func fit(_ parts: (Bool, Bool), outcome: Int = 2, family: ModelFamily = .zeroInflatedPoisson, method: Optimizer.Method = .newtonRaphson) throws -> FittedModel {
        var spec = ModelSpecification(family: family, outcome: outcome, group: 0, predictors: [.init(column: 1)], secondPredictors: [.init(column: 1)])
        spec.effects = .mixed
        (spec.hasRandomIntercept, spec.hasRandomZeroIntercept) = parts
        return try FittedModel(spec, columns: columns, method: method)
    }

    @Test func bothPartsDiffer() throws {
        let fit = try Self.fit((true, true)), one = try Self.fit((true, false)), other = try Self.fit((false, true))
        #expect(fit.extraParameters.map(\.kind) == [.groupDeviation, .extraZeroDeviation])
        #expect(fit.groupEffects.count == 50 && fit.zeroGroupEffects.count == 50 && fit.warnings.isEmpty)
        #expect(abs(fit.interceptTests[.extraZeroDeviation]!.statistic - 2 * (fit.logLikelihood - one.logLikelihood)) < 1e-6)
        #expect(abs(fit.interceptTests[.groupDeviation]!.statistic - 2 * (fit.logLikelihood - other.logLikelihood)) < 1e-6)
        #expect(one.interceptTests.isEmpty && one.zeroGroupEffects.isEmpty && other.groupEffects.isEmpty)
        #expect(abs(fit.countShares(upTo: 200).reduce(0, +) - 1) < 1e-6)
        // The average of the predictions for the rows is that of the fitted values.
        let first = try fit.predict([1: .number(fit.design.x[0, 1])])
        #expect(abs(first.value - fit.fitted[0]) < 1e-10 && first.lower < first.value && first.value < first.upper)
    }

    @Test func savesAndOpens() throws {
        let fit = try Self.fit((true, true))
        let file = try SavedModels(dataName: "Sites", models: [.init(name: "A", fit: fit, columns: Self.columns)]).encoded()
        let copy = try #require(try SavedModels(file).models[0].fit)
        #expect(copy.specification == fit.specification && copy.zeroGroupEffects.map(\.value) == fit.zeroGroupEffects.map(\.value))
        #expect(copy.interceptTests[.groupDeviation]?.statistic == fit.interceptTests[.groupDeviation]?.statistic)
        #expect(try copy.predict([1: .number(0.3)]).value == fit.predict([1: .number(0.3)]).value)
    }

    @Test func refusals() {
        #expect(throws: ModelError.needsRandomEffect) { try Self.fit((false, false)) }
        #expect(throws: ModelError.zerosDoNotVaryWithinGroups(group: "site", outcome: "split")) { try Self.fit((false, true), outcome: 3) }
        #expect(throws: ModelError.noGroupVariation("site", useInstead: .zeroInflatedPoisson)) { try Self.fit((true, false), outcome: 4) }
        #expect(throws: ModelError.noOverdispersionBesidesGroups) { try Self.fit((true, false), outcome: 5, family: .zeroInflatedNegativeBinomial) }
        #expect(ModelFamily.zeroInflatedPoisson.supportsRandomSlopes && ModelFamily.zeroInflatedPoisson.supports(.randomParameters))
    }
}
