import Foundation
import Testing
@testable import OASCore
@testable import OASData
@testable import OASModels

/// Negative binomial–Lindley counts with random effects and random parameters. Docs/Maths.md, section 19. The comparison with R and Python is in ReferenceTests.
struct LindleyGroupsTests {
    private static let base = CMPGroupsTests.self

    /// The series give the numbers of the integral itself, and far out the straight line that it becomes.
    @Test(arguments: [-9, -2, 0.3, 2]) func series(logAlpha: Double) throws {
        let y = [0, 1, 4, 30, 400.0]
        let quick = try #require(LindleyCurveRows(y).evaluator([logAlpha])), direct = try #require(NegativeBinomialLindleyRows(y).evaluator([logAlpha]))
        for row in y.indices {
            for index in stride(from: -13.0, through: 13, by: 0.37) {
                let a = quick.value(row: row, index: index), b = direct.value(row: row, index: index)
                #expect(abs(a - b) < 1e-10 * max(1, abs(b)))
                let c = quick.derivatives(row: row, index: index), d = direct.derivatives(row: row, index: index)
                for (s, t) in [(c.index, d.index), (c.indexIndex, d.indexIndex), (c.dA, d.dA), (c.indexA, d.indexA), (c.dAA, d.dAA)] {
                    #expect(abs(s - t) < 1e-8 * max(1, abs(t)))
                }
                // One peak: the logarithm bends down everywhere.
                #expect(c.indexIndex < 0)
            }
            let far = quick.value(row: row, index: -60), exact = direct.value(row: row, index: -60)
            #expect(abs(far - exact) < 1e-9 * max(1, abs(exact)))
            #expect(quick.value(row: row, index: 300).isFinite && quick.value(row: row, index: -900).isFinite)
        }
    }

    /// Steps that a climb can try for a moment must come to an end.
    @Test func wildSteps() {
        let rows = NegativeBinomialLindleyRows([0, 3, 2000])
        #expect(rows.evaluator([60]) == nil && LindleyCurveRows([0, 3, 2000]).evaluator([800]) == nil)
        for logAlpha in [-700.0, -40, 0, 49] {
            let one = rows.evaluator([logAlpha])!
            for row in 0..<3 { for index in [-800.0, -300, -40, 40, 300, 690, 800] { _ = one.value(row: row, index: index); _ = one.derivatives(row: row, index: index) } }
        }
    }

    @Test func derivatives() {
        let rows = LindleyCurveRows(Self.base.y), count = 7, backend = LinearAlgebra.defaultBackend
        let intercept = RandomInterceptLikelihood(x: Self.base.x, offset: Self.base.offset, rows: rows, groups: Self.base.groups, count: count, backend: backend)
        let slopes = RandomSlopesLikelihood(x: Self.base.x, z: Self.base.x, isCorrelated: true, offset: Self.base.offset, rows: rows, groups: Self.base.groups, count: count, backend: backend)
        let structure = RandomParameterStructure(entries: [.init(column: 0, distribution: .normal, position: 0), .init(column: 1, distribution: .triangular, position: 1)], draws: 60)
        let members = (0..<count).map { g in (0..<Self.base.n).filter { Self.base.groups[$0] == g } }
        let simulated = SimulatedLikelihood(x: Self.base.x, z: Self.base.x, places: [0, 1], structure, offset: Self.base.offset, rows: rows, members: members,
                                            source: HaltonDraws(structure, units: count), draws: 60)
        let cases: [(any Objective, [Double])] = [(intercept, [0.6, 0.3, -0.7, -0.4]), (slopes, [0.6, 0.3, -0.7, -0.4, 0.2, -0.9]), (simulated, [0.6, 0.3, -0.7, -0.4, -0.9])]
        for (model, p) in cases {
            for (a, b) in zip(model.gradient(at: p), NumericalDerivatives.gradient(at: p, value: model.value)) { #expect(abs(a - b) < 1e-5 * max(1, abs(a))) }
            let numeric = NumericalDerivatives.hessian(at: p, gradient: model.gradient)
            for (a, b) in zip(model.hessian(at: p).storage, numeric.storage) { #expect(abs(a - b) < 5e-6 * max(1, abs(a))) }
        }
    }

    // MARK: Whole models, with simulated counts of 60 sites

    /// The same numbers in every run (SplitMix64).
    private struct Numbers {
        var state: UInt64 = 11
        mutating func uniform() -> Double {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return (Double((z ^ (z >> 31)) >> 11) + 0.5) / 9_007_199_254_740_992
        }
        mutating func normal() -> Double { Distributions.normalQuantile(uniform()) }
    }

    private static let columns: [DataColumn] = {
        var random = Numbers(), cells = [[Cell]](repeating: [], count: 4)
        for site in 0..<60 {
            let own = 0.6 * random.normal()
            for _ in 0..<12 {
                let x = random.normal()
                var factor = -log(random.uniform())
                if random.uniform() > 0.5857864376269049 { factor -= log(random.uniform()) }
                // An exponential variable of mean 1 is the gamma variable for α = 1.
                let level: Double = exp(0.8 + 0.4 * x + own) * factor / 2.0.squareRoot()
                let mean: Double = level * -log(random.uniform())
                var left = mean, count = 0.0
                while true { left += log(random.uniform()); if left < 0 { break }; count += 1 }
                for (k, cell) in [Cell.text("S\(site)"), .number(x), .number(count), .number(1)].enumerated() { cells[k].append(cell) }
            }
        }
        return ["site", "x", "y", "one"].enumerated().map { DataColumn(id: $0, name: $1, cells: cells[$0]) }
    }()

    private static func fit(_ change: (inout ModelSpecification) -> Void = { _ in }, method: Optimizer.Method = .newtonRaphson) throws -> FittedModel {
        var spec = ModelSpecification(family: .negativeBinomialLindley, outcome: 2, group: 0, predictors: [.init(column: 1)])
        spec.effects = .mixed
        change(&spec)
        return try FittedModel(spec, columns: columns, method: method)
    }

    private static func parameters(_ spec: inout ModelSpecification) {
        (spec.effects, spec.group, spec.panel, spec.randomConstant, spec.draws, spec.drawKind) = (.randomParameters, nil, 0, .normal, 512, .placed)
    }

    @Test func wholeModel() throws {
        let exact = try Self.fit(), other = try Self.fit(method: .bfgs), drawn = try Self.fit(Self.parameters)
        #expect(abs(exact.logLikelihood - other.logLikelihood) < 1e-8 && zip(exact.parameters, other.parameters).allSatisfy { abs($0 - $1) < 1e-6 })
        #expect(abs(exact.logLikelihood - drawn.logLikelihood) < 0.05)
        for (a, b) in zip(drawn.coefficients, exact.coefficients) { #expect(abs(a.value - b.value) < 0.05 * b.standardError) }
        for fit in [exact, drawn] {
            #expect(abs(fit.countShares(upTo: 3000).reduce(0, +) - 1) < 2e-3)
            let own = try fit.predict([1: .number(0.4)])
            #expect(own.lower < own.value && own.value < own.upper)
            let copy = try #require(try SavedModels(try SavedModels(dataName: "Sites", models: [.init(name: "A", fit: fit, columns: Self.columns)]).encoded()).models[0].fit)
            #expect(copy.specification == fit.specification && copy.countShares(upTo: 5) == fit.countShares(upTo: 5))
        }
        for (a, b) in zip(drawn.countShares(upTo: 6), exact.countShares(upTo: 6)) { #expect(abs(a - b) < 0.005) }
    }

    @Test func refusals() {
        // Single rows with a random constant would have three terms for the same variation.
        #expect { try Self.fit { Self.parameters(&$0); $0.panel = nil } } throws: { if case .randomConstantNeedsPanel = $0 as? ModelError { true } else { false } }
        // The counts of CMPGroupsTests vary far less than the Lindley part alone.
        var spec = ModelSpecification(family: .negativeBinomialLindley, outcome: 2, group: 0, predictors: [.init(column: 1)])
        spec.effects = .mixed
        #expect(throws: ModelError.self) { try FittedModel(spec, columns: CMPGroupsTests.columns) }
    }
}
