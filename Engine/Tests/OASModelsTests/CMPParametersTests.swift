import Foundation
import Testing
@testable import OASCore
@testable import OASData
@testable import OASModels

/// Conway–Maxwell–Poisson counts with random parameters. Docs/Maths.md, section 18. The comparison with R and Python is in ReferenceTests.
struct CMPParametersTests {
    private static let base = CMPGroupsTests.self
    private static let single = (0..<base.n).map { [$0] }
    private static let panel = (0..<7).map { g in (0..<base.n).filter { base.groups[$0] == g } }

    private static func model(_ z: Matrix, _ kinds: [CoefficientDistribution], _ members: [[Int]], isCorrelated: Bool = false) -> any Objective {
        let structure = RandomParameterStructure(entries: kinds.enumerated().map { .init(column: $0, distribution: $1, position: $0) }, draws: 60, allowsCorrelation: isCorrelated)
        return SimulatedLikelihood(x: base.x, z: Matrix(columns: kinds.indices.map(base.x.column)), places: Array(kinds.indices), structure, offset: base.offset,
                                   rows: CMPDrawRows(y: base.y, dispersion: z), members: members, source: HaltonDraws(structure, units: members.count), draws: 60)
    }

    /// The simulated likelihood as a plain sum over the draws, with the distribution summed term by term.
    @Test func likelihood() throws {
        var exact = 0.0
        for (u, rows) in Self.panel.enumerated() {
            var sum = 0.0
            for r in 1...60 {
                let own = Distributions.normalQuantile(HaltonDraws.element(0, 100 + u * 60 + r))
                var product = 1.0
                for i in rows {
                    let index: Double = 0.6 + 0.5 * own + 0.3 * Self.base.x[i, 1] + Self.base.offset[i]
                    let mean = exp(index), nu = exp(0.4 + 0.2 * Self.base.z[i, 1])
                    product *= exp(try #require(CMPDistribution(mean: mean, nu: nu)).logProbability(Self.base.y[i]))
                }
                sum += product
            }
            exact += log(sum / 60)
        }
        #expect(abs(Self.model(Self.base.z, [.normal], Self.panel).value(at: [0.6, 0.3, 0.4, 0.2, log(0.5)]) - exact) < 1e-8)
    }

    @Test(arguments: [-1.1, 0.7], [false, true]) func derivatives(dispersion: Double, hasPanel: Bool) {
        for (z, second) in [(Self.base.ones, [dispersion]), (Self.base.z, [dispersion, 0.3])] {
            for (kinds, isCorrelated) in [([CoefficientDistribution.normal, .uniform], false), ([.normal, .normal], true), ([.triangular, .lognormal], false)] {
                let model = Self.model(z, kinds, hasPanel ? Self.panel : Self.single, isCorrelated: isCorrelated)
                let p = [0.6, 0.3] + second + (isCorrelated ? [-0.6, 0.2, -0.4] : [-0.6, -0.8])
                for (a, b) in zip(model.gradient(at: p), NumericalDerivatives.gradient(at: p, value: model.value)) { #expect(abs(a - b) < 1e-5 * max(1, abs(a))) }
                let numeric = NumericalDerivatives.hessian(at: p, gradient: model.gradient)
                for (a, b) in zip(model.hessian(at: p).storage, numeric.storage) { #expect(abs(a - b) < 5e-6 * max(1, abs(a))) }
            }
        }
    }

    // MARK: Whole models, for the 40 sites of CMPGroupsTests

    private static func fit(_ family: ModelFamily = .cmp, outcome: Int = 2, constant: CoefficientDistribution? = .normal, slope: CoefficientDistribution? = nil,
                            draws: Int = 512, kind: DrawKind = .placed, method: Optimizer.Method = .newtonRaphson) throws -> FittedModel {
        var spec = ModelSpecification(family: family, outcome: outcome, predictors: [.init(column: 1)], secondPredictors: family == .heterogeneousCMP ? [.init(column: 1)] : [])
        spec.effects = .randomParameters
        spec.randomConstant = constant
        if let slope { spec.randomCoefficients = [1: slope] }
        (spec.panel, spec.draws, spec.drawKind) = (0, draws, kind)
        return try FittedModel(spec, columns: base.columns, method: method)
    }

    @Test(arguments: [ModelFamily.cmp, .heterogeneousCMP]) func wholeModel(family: ModelFamily) throws {
        let fit = try Self.fit(family), exact = try Self.base.fit(family), simpler = try Self.fit(family == .cmp ? .poisson : .cmp)
        #expect(abs(fit.logLikelihood - exact.logLikelihood) < 0.05)
        for (a, b) in zip(fit.coefficients + fit.secondCoefficients, exact.coefficients + exact.secondCoefficients) { #expect(abs(a.value - b.value) < 0.05 * b.standardError) }
        #expect(abs(fit.interceptTests[.cmpDispersion]!.statistic - 2 * (fit.logLikelihood - simpler.logLikelihood)) < 1e-4)
        // The shares and the predictions are averages over the draws, and the variables of the dispersion do not change the expected count.
        #expect(abs(fit.countShares(upTo: 100).reduce(0, +) - 1) < 1e-6)
        for (a, b) in zip(fit.countShares(upTo: 6), exact.countShares(upTo: 6)) { #expect(abs(a - b) < 0.005) }
        let own = try fit.predict([1: .number(0.4)]), other = try exact.predict([1: .number(0.4)])
        #expect(abs(own.value / other.value - 1) < 0.01)
        #expect(abs(own.lower / other.lower - 1) < 0.02)
        #expect(abs(own.upper / other.upper - 1) < 0.02)
        #expect(abs(fit.marginalEffects[0].value / exact.marginalEffects[0].value - 1) < 0.01)

        let copy = try #require(try SavedModels(try SavedModels(dataName: "Sites", models: [.init(name: "A", fit: fit, columns: Self.base.columns)]).encoded()).models[0].fit)
        #expect(copy.specification == fit.specification && copy.countShares(upTo: 5) == fit.countShares(upTo: 5))
        #expect(try copy.predict([1: .number(0.4)]).value == own.value)
    }

    @Test func methodsAgree() throws {
        let a = try Self.fit(draws: 200, kind: .halton), b = try Self.fit(draws: 200, kind: .halton, method: .bfgs)
        #expect(abs(a.logLikelihood - b.logLikelihood) < 1e-8 && zip(a.parameters, b.parameters).allSatisfy { abs($0 - $1) < 1e-6 })
    }

    @Test func refusals() {
        // The same counts at every site, and far more variation than a CMP model can have.
        #expect(throws: ModelError.self) { try Self.fit(outcome: 3) }
        #expect(throws: ModelError.self) { try Self.fit(outcome: 4) }
    }
}
