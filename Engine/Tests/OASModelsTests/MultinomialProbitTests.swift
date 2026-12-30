import Foundation
import Testing
@testable import OASCore
@testable import OASData
@testable import OASModels

/// The multinomial probit. Docs/Maths.md, section 12. The comparison with R and Python is in ReferenceTests.
struct MultinomialProbitTests {
    /// Indices without the base, the outcome and log P from 40-digit integration.
    static let known: [([Double], Int, Double)] = [
        ([0.4, -0.3], 0, -1.2621852635204496),
        ([0.4, -0.3], 1, -0.5796269565348075),
        ([2.5, -6], 2, -42.863376512894662),
        ([-9, 12.5, 3], 1, -237.66295508065466),
        ([30, -25, 4], 2, -1520.5829689513328),
        ([1.2, -0.4, 0.3, 0.9, -2.2], 0, -3.1221450647747974),
        ([1.2, -0.4, 0.3, 0.9, -2.2], 5, -11.903410924231283),
        ([0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5], 3, -1.9855560801219103),
    ]

    @Test func probabilities() {
        for (index, category, value) in Self.known {
            let choice = ProbitChoice(equations: index.count)
            #expect(abs(choice.logProbability(index, category) - value) < 1e-10 * max(1, abs(value)))
            #expect(abs(choice.setDerivatives(index, category) - value) < 1e-10 * max(1, abs(value)))
            choice.setShares(index, needsDerivatives: false)
            #expect(abs((0...index.count).reduce(0) { $0 + choice.shares[$1] } - 1) < 1e-10)
        }
        #expect(ProbitChoice(equations: 2).logProbability([.nan, 0], 1).isNaN)
        #expect(ProbitChoice(equations: 2).logProbability([.infinity, 0], 0).isNaN)
    }

    @Test func normalLanes() {
        // Φ(z) and φ(z)/Φ(z) from 40-digit arithmetic.
        let known: [(Double, Double, Double)] = [
            (-37, 5.7255712225245768e-300, 37.02698768612699),
            (-30.5, 1.3029379131780764e-204, 30.532716770660158),
            (-20, 2.7536241186062337e-89, 20.049753068527851),
            (-8.25, 7.9197263146424773e-17, 8.3678869605835899),
            (-3, 0.0013498980316300945, 3.2830986549304365),
            (-1, 0.15865525393145705, 1.5251352761609812),
            (-0.125, 0.45026177516988711, 0.87912789575663399),
            (0, 0.5, 0.79788456080286536),
            (0.5, 0.6914624612740131, 0.50916043383703349),
            (3, 0.99865010196836991, 0.0044378390421256638),
            (8.75, 1.0, 9.4531038819028525e-18),
        ]
        for (z, below, ratio) in known {
            let own = NormalLanes.normal(SIMD8(repeating: z))
            #expect(abs(own.below[0] / below - 1) < 1e-13 && abs(own.ratio[3] / ratio - 1) < 1e-13)
        }
        #expect(NormalLanes.normal(SIMD8(repeating: -1000)).below[0] == 0)
        #expect(abs(NormalLanes.normal(SIMD8(repeating: -1000)).ratio[0] - Distributions.inverseMillsRatio(-1000)) < 1e-9)
    }

    @Test func derivativesInTheIndices() {
        for (index, category, _) in Self.known where index.allSatisfy({ abs($0) < 10 }) {
            let c = index.count, choice = ProbitChoice(equations: c)
            func gradient(_ p: [Double]) -> [Double] {
                _ = choice.setDerivatives(p, category)
                return (0..<c).map { choice.gradient[$0] }
            }
            let numeric = NumericalDerivatives.gradient(at: index) { choice.logProbability($0, category) }
            for (a, b) in zip(gradient(index), numeric) { #expect(abs(a - b) < 1e-6 * max(1, abs(a))) }
            let bends = NumericalDerivatives.hessian(at: index, gradient: gradient)
            _ = choice.setDerivatives(index, category)
            for (k, b) in bends.storage.enumerated() { #expect(abs(choice.curvature[k] - b) < 1e-6 * max(1, abs(b))) }
        }
    }

    private static func expectDerivatives(_ model: some Objective, _ p: [Double]) {
        for (a, b) in zip(model.gradient(at: p), NumericalDerivatives.gradient(at: p, value: model.value)) { #expect(abs(a - b) < 1e-5 * max(1, abs(a))) }
        let numeric = NumericalDerivatives.hessian(at: p, gradient: model.gradient)
        for (a, b) in zip(model.hessian(at: p).storage, numeric.storage) { #expect(abs(a - b) < 3e-6 * max(1, abs(a))) }
    }

    @Test func ordinaryDerivatives() {
        let x = MultinomialGroupsTests.x
        for c in [1, 2, 4] {
            let model = MultinomialProbitLikelihood(x: x, y: (0..<x.rows).map { $0 * $0 % 11 % (c + 1) }, equations: c, backend: LinearAlgebra.defaultBackend)
            Self.expectDerivatives(model, (0..<model.parameterCount).map { 0.6 * sin(1.7 * Double($0) + 0.4) })
        }
    }

    @Test(arguments: [false, true], [false, true])
    func simulatedDerivatives(hasPanel: Bool, isCorrelated: Bool) {
        for (categories, entries): (Int, [(Int, CoefficientDistribution)]) in [
            (3, [(0, .normal), (3, .normal), (4, .negativeLognormal)]), (4, [(1, .normal), (4, .triangular), (7, .lognormal)]),
        ] {
            let model = MultinomialParametersTests.model(entries, categories: categories, hasPanel: hasPanel, isCorrelated: isCorrelated, isProbit: true)
            Self.expectDerivatives(model, (0..<model.parameterCount).map { 0.5 * sin(1.7 * Double($0) + 0.4) - ($0 >= 3 * (categories - 1) ? 0.3 : 0) })
        }
    }

    @Test(arguments: [false, true])
    func groupedDerivatives(isCorrelated: Bool) {
        for (categories, effects): (Int, [(Int, Int)]) in [(3, [(0, 1)]), (3, [(0, 0), (1, 0)]), (4, [(1, 0), (2, 2)]), (3, [(0, 0), (0, 1), (1, 1)])] {
            let model = MultinomialGroupsTests.model(effects, categories: categories, isCorrelated: isCorrelated, isProbit: true)
            Self.expectDerivatives(model, MultinomialGroupsTests.point(model))
        }
    }

    /// With two categories every form is the binary probit.
    @Test func twoCategoriesAreBinary() {
        let x = MultinomialGroupsTests.x, y = (0..<x.rows).map { $0 * $0 % 11 % 2 }, backend = LinearAlgebra.defaultBackend
        let ordinary = MultinomialProbitLikelihood(x: x, y: y, equations: 1, backend: backend), b = [0.3, -0.6, 0.2]
        let plain = BinaryLikelihood(x: x, y: y.map(Double.init), link: .probit, backend: backend)
        #expect(abs(ordinary.value(at: b) - plain.value(at: b)) < 1e-9)
        for (a, b) in zip(ordinary.gradient(at: b), plain.gradient(at: b)) { #expect(abs(a - b) < 1e-8) }
        for (a, b) in zip(ordinary.hessian(at: b).storage, plain.hessian(at: b).storage) { #expect(abs(a - b) < 1e-7) }

        let grouped = MultinomialGroupsTests.model([(0, 0), (1, 0)], categories: 2, isProbit: true), p = MultinomialGroupsTests.point(grouped)
        let binary = RandomSlopesLikelihood(x: x, z: Matrix(columns: [x.column(0), x.column(1)]), isCorrelated: true, offset: nil,
                                            rows: BinaryRows(y: grouped.y.map(Double.init), link: .probit), groups: MultinomialGroupsTests.groups, count: 7, backend: backend)
        #expect(abs(grouped.value(at: p) - binary.value(at: p)) < 1e-7)
        for (a, b) in zip(grouped.gradient(at: p), binary.gradient(at: p)) { #expect(abs(a - b) < 1e-6) }
        for (a, b) in zip(grouped.effects(at: p).joined(), binary.effects(at: p).joined()) { #expect(abs(a - b) < 1e-6) }
        #expect(abs(grouped.slopeAtZero(b) - binary.slopeAtZero(b)) < 1e-7)
    }

    /// 60 people with 8 rows each, and every form of the model.
    @Test func fits() throws {
        let columns = MultinomialParametersTests.data(rows: 480)
        func fit(_ change: (inout ModelSpecification) -> Void) throws -> FittedModel {
            var spec = ModelSpecification(family: .multinomialProbit, outcome: 0, baseOutcome: "a", predictors: [.init(column: 1), .init(column: 2, reference: "No")])
            change(&spec)
            return try FittedModel(spec, columns: columns)
        }
        let plain = try fit { _ in }
        // The effects on the probabilities add up to nothing.
        for effects in Dictionary(grouping: plain.marginalEffects as [Estimate], by: { $0.id / 3 }).values where effects.count == 3 {
            #expect(abs(effects.reduce(0) { $0 + $1.value }) < 1e-9)
        }
        let grouped = try fit {
            $0.effects = .mixed
            $0.group = 3
            $0.randomCategoryEffects = [.init(variable: nil, category: "b"), .init(variable: nil, category: "c")]
        }
        #expect(grouped.logLikelihood > plain.logLikelihood)
        let share = grouped.categoryEffects[0].intraclass!.value, deviation = grouped.categoryEffects[0].deviation
        #expect(abs(share - deviation * deviation / (1 + deviation * deviation)) < 1e-9)
    }
}
