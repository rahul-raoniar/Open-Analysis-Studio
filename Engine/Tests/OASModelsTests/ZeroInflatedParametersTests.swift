import Foundation
import Testing
@testable import OASCore
@testable import OASData
@testable import OASModels

/// Zero-inflated counts with random parameters. Docs/Maths.md, section 16. The comparison with R and Python is in ReferenceTests.
struct ZeroInflatedParametersTests {
    private static let n = 48
    private static let x = Matrix(columns: [[Double](repeating: 1, count: n), (0..<n).map { sin(Double($0) * 1.7) }])
    private static let t = Matrix(columns: [[Double](repeating: 1, count: n), (0..<n).map { cos(Double($0) * 0.9) }])
    private static let y = (0..<n).map { Double($0 * $0 % 5) }
    private static let single = (0..<n).map { [$0] }
    private static let panel = [0, 1, 3, 8, 13, 20, 29, 38]
        .enumerated().map { k, start in Array(start..<[1, 3, 8, 13, 20, 29, 38, 48][k]) }

    private static func model(_ rows: some RowLikelihood, _ kinds: [CoefficientDistribution], _ members: [[Int]], isCorrelated: Bool = false, draws: Int = 60) -> any Objective {
        let structure = RandomParameterStructure(entries: kinds.enumerated().map { .init(column: $0, distribution: $1, position: $0) }, draws: draws, allowsCorrelation: isCorrelated)
        return SimulatedLikelihood(x: x, z: Matrix(columns: kinds.indices.map(x.column)), places: Array(kinds.indices), structure, offset: (0..<n).map { 0.1 * cos(Double($0)) },
                                   rows: rows, members: members, source: HaltonDraws(structure, units: members.count), draws: draws)
    }

    /// (178) as a plain sum over the draws.
    @Test func likelihood() {
        let model = Self.model(ZeroInflatedDrawRows(y: Self.y, isNegativeBinomial: false, zeros: Self.t), [.normal, .uniform], Self.panel)
        var exact = 0.0
        for (u, rows) in Self.panel.enumerated() {
            var sum = 0.0
            for r in 1...60 {
                let own = [0, 1].map { HaltonDraws.element($0, 100 + u * 60 + r) }
                sum += rows.reduce(1) { product, i in
                    let mean = exp(0.4 + 0.5 * Distributions.normalQuantile(own[0]) + Self.x[i, 1] * (0.3 + 0.6 * 3.0.squareRoot() * (2 * own[1] - 1)) + 0.1 * cos(Double(i)))
                    let share = 1 / (1 + exp(0.7 - 0.4 * Self.t[i, 1])), count = exp(-mean) * pow(mean, Self.y[i]) / tgamma(Self.y[i] + 1)
                    return product * ((Self.y[i] == 0 ? share : 0) + (1 - share) * count)
                }
            }
            exact += log(sum / 60)
        }
        #expect(abs(model.value(at: [0.4, 0.3, -0.7, 0.4, log(0.5), log(0.6)]) - exact) < 1e-11)
    }

    @Test(arguments: [false, true], [false, true]) func derivatives(isNB: Bool, hasPanel: Bool) {
        let rows = ZeroInflatedDrawRows(y: Self.y, isNegativeBinomial: isNB, zeros: Self.t), head = [0.4, 0.3, -0.7, 0.4] + (isNB ? [-0.5] : [])
        for (kinds, isCorrelated) in [([CoefficientDistribution.normal, .uniform], false), ([.normal, .normal], true), ([.triangular, .lognormal], false), ([.normal], false)] {
            let model = Self.model(rows, kinds, hasPanel ? Self.panel : Self.single, isCorrelated: isCorrelated)
            let p = head + (isCorrelated ? [-0.6, 0.2, -0.4] : kinds.map { _ in -0.6 })
            for (a, b) in zip(model.gradient(at: p), NumericalDerivatives.gradient(at: p, value: model.value)) { #expect(abs(a - b) < 1e-6 * max(1, abs(a))) }
            let numeric = NumericalDerivatives.hessian(at: p, gradient: model.gradient)
            for (a, b) in zip(model.hessian(at: p).storage, numeric.storage) { #expect(abs(a - b) < 2e-6 * max(1, abs(a))) }
        }
    }

    /// A draw can have an expected count beyond any number, which is certain not to be a zero.
    @Test func enormousCounts() {
        for isNB in [false, true] {
            let rows = ZeroInflatedDrawRows(y: [0, 3], isNegativeBinomial: isNB, zeros: Matrix(columns: [[1, 1]])).evaluator([-1] + (isNB ? [-0.5] : []))!
            let zero = rows.derivatives(row: 0, index: 800)
            #expect(rows.value(row: 0, index: 800).isFinite && [zero.index, zero.indexIndex, zero.dA, zero.dAA, zero.indexA].allSatisfy(\.isFinite))
            // Without any chance of a count of zero, the zero is an extra one.
            if !isNB { #expect(abs(rows.value(row: 0, index: 800) - log(1 / (1 + exp(1)))) < 1e-14) }
        }
    }

    // MARK: Whole models, for the data of the random slopes: 60 sites with 15 rows each

    static let columns = ZeroInflatedSlopesTests.columns

    static func specification(_ random: [Int: CoefficientDistribution] = [1: .normal], constant: CoefficientDistribution? = .normal, second: [Int] = [2],
                              family: ModelFamily = .zeroInflatedPoisson, hasPanel: Bool = true, draws: Int = 512, kind: DrawKind = .placed) -> ModelSpecification {
        var spec = ModelSpecification(family: family, outcome: 3, predictors: [.init(column: 1), .init(column: 2)], secondPredictors: second.map { .init(column: $0) })
        spec.effects = .randomParameters
        (spec.randomCoefficients, spec.randomConstant, spec.panel) = (random, constant, hasPanel ? 0 : nil)
        (spec.draws, spec.drawKind) = (draws, kind)
        return spec
    }

    @Test func wholeModel() throws {
        let fit = try FittedModel(Self.specification(), columns: Self.columns)
        #expect(fit.extraParameters.map(\.kind) == [.coefficientDeviation("Constant"), .coefficientDeviation("x")])
        #expect(fit.secondCoefficients.count == 2 && fit.secondDiagnostics.count == 1 && fit.randomCoefficients.count == 2)
        // The same model integrated without draws, apart from the correlation, is that of random slopes.
        var mixed = ZeroInflatedSlopesTests.specification((true, false), slopes: [1], isCorrelated: false)
        mixed.family = .zeroInflatedPoisson
        let exact = try FittedModel(mixed, columns: Self.columns)
        #expect(abs(fit.logLikelihood - exact.logLikelihood) < 0.05)
        for (a, b) in zip(fit.coefficients + fit.secondCoefficients, exact.coefficients + exact.secondCoefficients) { #expect(abs(a.value - b.value) < 0.05 * b.standardError) }
        // Each test compares with the model that lacks it.
        let fewer = try FittedModel(Self.specification(second: []), columns: Self.columns)
        #expect(abs(fit.secondDiagnostics[0].test.statistic - 2 * (fit.logLikelihood - fewer.logLikelihood)) < 1e-5)
        let constant = try FittedModel(Self.specification([:]), columns: Self.columns)
        #expect(abs(fit.slopeTests[1]!.statistic - 2 * (fit.logLikelihood - constant.logLikelihood)) < 1e-5)
        // The chances of all counts add up, and the average of the expected counts is near that of the data.
        let chances: Double = fit.countShares(upTo: 3000).reduce(0, +)
        let expected: Double = fit.fitted.reduce(0, +), counted: Double = fit.design.y.reduce(0, +)
        #expect(abs(chances - 1) < 1e-4)
        #expect(abs(expected / counted - 1) < 0.1)
        #expect(fit.marginalEffects.map(\.variable) == ["x", "w"] && fit.marginalEffects.allSatisfy { $0.standardError > 0 })
        let one = try fit.predict([1: .number(0.4), 2: .number(-0.2)])
        #expect(one.lower < one.value && one.value < one.upper)

        let copy = try #require(try SavedModels(try SavedModels(dataName: "Sites", models: [.init(name: "A", fit: fit, columns: Self.columns)]).encoded()).models[0].fit)
        #expect(copy.specification == fit.specification && copy.marginalEffects.map(\.value) == fit.marginalEffects.map(\.value))
        #expect(try copy.predict([1: .number(0.4), 2: .number(-0.2)]).value == one.value && copy.fitted == fit.fitted)
        let check = try StabilityCheck(fit)
        #expect(check.largest < 1)
    }

    /// Marginal effects against differences of the average expected count, (184), for a variable of both parts and one of the counts only.
    @Test func marginalEffects() throws {
        let fit = try FittedModel(Self.specification(), columns: Self.columns)
        func average(_ j: Int, _ h: Double) throws -> Double {
            var moved = Self.columns
            moved[j] = DataColumn(id: j, name: moved[j].name, cells: moved[j].cells.map { if case .number(let v) = $0 { .number(v + h) } else { $0 } })
            // `fitted` has the chances of an extra zero of the original data.
            let design = try Design(fit.specification, columns: moved), g = fit.secondCoefficients.map(\.value), z = design.second!.x
            let own = zip(fit.averages!.fitted(design)[0], fit.averages!.extraZeros!).map { $0 / (1 - $1) }
            return own.indices.reduce(0) { $0 + own[$1] / (1 + exp(g[0] + g[1] * z[$1, 1])) } / Double(own.count)
        }
        for e in fit.marginalEffects {
            let j = e.variable == "x" ? 1 : 2, h = 1e-4
            let above: Double = try average(j, h), below: Double = try average(j, -h)
            let slope: Double = (above - below) / (2 * h)
            #expect(abs(e.value - slope) < 1e-5 * max(1, abs(e.value)))
        }
    }

    @Test(arguments: [ModelFamily.zeroInflatedPoisson, .zeroInflatedNegativeBinomial]) func methodsAgree(family: ModelFamily) throws {
        let spec = Self.specification([1: .normal], constant: nil, family: family, draws: 200, kind: .halton)
        let a = try FittedModel(spec, columns: Self.columns), b = try FittedModel(spec, columns: Self.columns, method: .bfgs)
        #expect(abs(a.logLikelihood - b.logLikelihood) < 1e-8 && zip(a.parameters, b.parameters).allSatisfy { abs($0 - $1) < 1e-6 })
    }

    @Test func refusals() throws {
        func attempt(_ spec: ModelSpecification) throws { _ = try FittedModel(spec, columns: Self.columns) }
        #expect(throws: ModelError.self) { try attempt(Self.specification([:], constant: nil)) }
        // Counts without a single zero have no extra ones.
        let whole = Self.columns.map { $0.id == 3 ? DataColumn(id: 3, name: $0.name, cells: $0.cells.map { if case .number(let v) = $0 { .number(v + 1) } else { $0 } }) : $0 }
        #expect(throws: ModelError.self) { _ = try FittedModel(Self.specification([1: .normal], constant: nil, draws: 200, kind: .halton), columns: whole) }
    }
}
