import Foundation
import Testing
@testable import OASCore
@testable import OASData
@testable import OASModels

/// Linear regression with random parameters. Docs/Maths.md, section 21. The comparison with R and Python is in ReferenceTests.
struct LinearParametersTests {
    private static func normal(_ k: Int, _ i: Int) -> Double { Distributions.normalQuantile(HaltonDraws.element(k, 101 + i)) }

    /// Units of several rows, with their own constant and effect of x. The columns are y, x, z and the unit.
    private static func data(units: Int = 60, perUnit: Int = 6, scale: Double = 1, error: Double = 1, constant: Double = 1.5) -> [DataColumn] {
        var y: [Cell] = [], x: [Cell] = [], z: [Cell] = [], id: [Cell] = []
        for i in 0..<units * perUnit {
            let unit = i / perUnit, value = 4 * HaltonDraws.element(0, i + 1) - 2, yes = HaltonDraws.element(1, i + 1) > 0.5
            let own: Double = 5 + constant * normal(2, unit) + (2 + 0.8 * normal(3, unit)) * value
            y.append(.number(scale * (own + (yes ? 1 : 0) + error * normal(4, i))))
            x.append(.number(value))
            z.append(.text(yes ? "Yes" : "No"))
            id.append(.text("u\(unit)"))
        }
        return [("y", y), ("x", x), ("z", z), ("id", id)].enumerated().map { DataColumn(id: $0, name: $1.0, cells: $1.1) }
    }

    private static func specification(_ slope: CoefficientDistribution? = .normal, constant: CoefficientDistribution? = .normal, hasPanel: Bool = true,
                                      isCorrelated: Bool = false, kind: DrawKind = .placed) -> ModelSpecification {
        var spec = ModelSpecification(family: .linear, outcome: 0, predictors: [.init(column: 1), .init(column: 2, reference: "No")])
        spec.effects = .randomParameters
        spec.randomConstant = constant
        if let slope { spec.randomCoefficients = [1: slope] }
        spec.correlatesRandomParameters = isCorrelated
        (spec.panel, spec.draws, spec.drawKind) = (hasPanel ? 3 : nil, 512, kind)
        return spec
    }

    private static let values: [Int: FittedModel.Value] = [1: .number(0.7), 2: .level("Yes")]

    @Test(arguments: [false, true]) func derivatives(isCorrelated: Bool) {
        let n = 48, x = Matrix(columns: [[Double](repeating: 1, count: n), (0..<n).map { sin(Double($0) * 1.7) }])
        let y = (0..<n).map { 3 + 2 * cos(Double($0)) }, members = (0..<8).map { u in Array(6 * u..<6 * u + 6) }
        let structure = RandomParameterStructure(entries: [.init(column: 0, distribution: .normal, position: 0), .init(column: 1, distribution: .lognormal, position: 1)],
                                                 draws: 60, allowsCorrelation: isCorrelated)
        let model = SimulatedLikelihood(x: x, z: x, places: [0, 1], structure, offset: nil, rows: NormalRows(y: y), members: members,
                                        source: HaltonDraws(structure, units: 8), draws: 60)
        let p = [2.5, 0.2, 0.4] + (isCorrelated ? [-0.4, 0.2, -0.7] : [-0.4, -0.7])
        for (a, b) in zip(model.gradient(at: p), NumericalDerivatives.gradient(at: p, value: model.value)) { #expect(abs(a - b) < 1e-6 * max(1, abs(a))) }
        let numeric = NumericalDerivatives.hessian(at: p, gradient: model.gradient)
        for (a, b) in zip(model.hessian(at: p).storage, numeric.storage) { #expect(abs(a - b) < 5e-6 * max(1, abs(a))) }
    }

    /// With normal coefficients this is the linear model with random effects, which needs no draws.
    @Test(arguments: [false, true]) func matchesTheExactModel(isCorrelated: Bool) throws {
        let columns = Self.data(), fit = try FittedModel(Self.specification(isCorrelated: isCorrelated), columns: columns)
        var spec = ModelSpecification(family: .mixed, outcome: 0, group: 3, predictors: [.init(column: 1), .init(column: 2, reference: "No")])
        (spec.randomSlopes, spec.correlatesRandomEffects) = ([1], isCorrelated)
        let exact = try FittedModel(spec, columns: columns)
        #expect(abs(fit.logLikelihood - exact.logLikelihood) < 0.02)
        #expect(abs(fit.nullLogLikelihood - exact.nullLogLikelihood) < 200)
        for (a, b) in zip(fit.coefficients, exact.coefficients) { #expect(abs(a.value - b.value) < 0.02 * b.standardError && abs(a.standardError / b.standardError - 1) < 0.05) }
        let error = try #require(fit.extraParameters.first { $0.kind == .errorDeviation }), within = try #require(exact.extraParameters.first { $0.kind == .residualDeviation })
        #expect(abs(error.value / within.value - 1) < 0.002 && abs(error.standardError / within.standardError - 1) < 0.02)
        #expect(abs(fit.randomCoefficients[1].deviation / exact.randomSlopes[0].deviation - 1) < 0.005)
        #expect(fit.rSquared == nil && fit.pseudoRSquared == nil && fit.marginalEffects.isEmpty && fit.warnings.isEmpty)
        #expect(fit.overallTest!.residualDF == nil)
        let a = try fit.predict(Self.values), b = try exact.predict(Self.values)
        #expect(abs(a.value - b.value) < 0.005 && abs(a.lower - b.lower) < 0.01 && a.observation == nil)
        #expect(a.value == fit.coefficients[0].value + 0.7 * fit.coefficients[1].value + fit.coefficients[2].value)
    }

    /// The log-normal model of exp(y), all of it ended, has the same likelihood but for the sum of y.
    @Test func matchesTheLogNormalModel() throws {
        let columns = Self.data(), fit = try FittedModel(Self.specification(.lognormal), columns: columns), y = columns[0].numbers!.map { $0! }
        var spec = Self.specification(.lognormal), times = columns
        spec.family = .logNormal
        times[0] = DataColumn(id: 0, name: "y", cells: y.map { .number(exp($0)) })
        let other = try FittedModel(spec, columns: times)
        #expect(abs(fit.logLikelihood - other.logLikelihood - y.reduce(0, +)) < 1e-6)
        for (a, b) in zip(fit.coefficients, other.coefficients) { #expect(abs(a.value - b.value) < 1e-6 && abs(a.standardError - b.standardError) < 1e-6) }
        for (a, b) in zip(fit.diagnostics, other.diagnostics) where a.test.statistic.isFinite { #expect(abs(a.test.statistic - b.test.statistic) < 1e-5) }
        #expect(abs(fit.slopeTests[1]!.statistic - other.slopeTests[1]!.statistic) < 1e-5)
    }

    /// Another unit of measurement changes the numbers by its factor and nothing else.
    @Test(arguments: [1e-5, 1e5]) func unitsDoNotMatter(scale: Double) throws {
        let fit = try FittedModel(Self.specification(), columns: Self.data()), scaled = try FittedModel(Self.specification(), columns: Self.data(scale: scale))
        #expect(abs(scaled.logLikelihood + 360 * log(scale) - fit.logLikelihood) < 1e-5)
        for (a, b) in zip(fit.coefficients, scaled.coefficients) { #expect(abs(b.value / scale - a.value) < 1e-5 && abs(b.statistic / a.statistic - 1) < 1e-5) }
        for (a, b) in zip(fit.extraParameters, scaled.extraParameters) { #expect(abs(b.value / scale / a.value - 1) < 1e-5) }
        #expect(scaled.warnings == fit.warnings)
    }

    @Test(arguments: [(CoefficientDistribution.normal, CoefficientDistribution.uniform), (.uniform, .triangular), (.triangular, .lognormal)])
    func methodsAgree(constant: CoefficientDistribution, slope: CoefficientDistribution) throws {
        let columns = Self.data(), spec = Self.specification(slope, constant: constant)
        let a = try FittedModel(spec, columns: columns), b = try FittedModel(spec, columns: columns, method: .bfgs)
        #expect(abs(a.logLikelihood - b.logLikelihood) < 1e-7 && zip(a.parameters, b.parameters).allSatisfy { abs($0 - $1) < 1e-6 })
        #expect(a.fitted.count == 360 && a.extraTest!.pValue < 1e-6)
    }

    @Test func savedAndSteady() throws {
        let columns = Self.data(), fit = try FittedModel(Self.specification(.lognormal), columns: columns)
        let copy = try #require(try SavedModels(try SavedModels(dataName: "Units", models: [.init(name: "A", fit: fit, columns: columns)]).encoded()).models[0].fit)
        #expect(copy.specification == fit.specification && copy.parameters == fit.parameters && copy.fitted == fit.fitted)
        #expect(try copy.predict(Self.values).upper == fit.predict(Self.values).upper)
        #expect(try StabilityCheck(fit, isCancelled: { false }).isStable)
    }

    @Test func singleRows() throws {
        let fit = try FittedModel(Self.specification(constant: nil, hasPanel: false), columns: Self.data(units: 1500, perUnit: 1, constant: 0))
        #expect(abs(fit.randomCoefficients[0].deviation - 0.8) < 0.2 && abs(fit.residualStandardError! - 1) < 0.15)
        #expect(fit.warnings.contains(.likeUnequalErrors("x")))
    }

    @Test func fewUnitsAreReported() throws {
        let fit = try FittedModel(Self.specification(constant: nil), columns: Self.data(units: 12, perUnit: 8, constant: 0))
        #expect(fit.warnings.contains(.fewPanelUnits(12)))
    }

    /// More than three random coefficients, where the check of the rows within units once failed.
    @Test func manyCoefficients() throws {
        var columns = Self.data(units: 80, perUnit: 8), spec = Self.specification()
        for k in 0..<3 {
            let values = (0..<640).map { Self.normal(2 + k, 5000 + $0) }
            columns.append(DataColumn(id: 4 + k, name: "v\(k)", cells: values.map { .number($0) }))
            spec.predictors.append(.init(column: 4 + k))
            spec.randomCoefficients[4 + k] = .normal
            let y = columns[0].numbers!
            columns[0] = DataColumn(id: 0, name: "y", cells: y.indices.map { .number(y[$0]! + (1 + Self.normal(2 + k, 3000 + $0 / 8)) * values[$0]) })
        }
        spec.skipsVariableTests = true
        let fit = try FittedModel(spec, columns: columns)
        #expect(fit.randomCoefficients.count == 5 && fit.randomCoefficients.allSatisfy { $0.deviation > 0.5 && $0.deviation < 2 })
    }

    @Test func refusals() {
        #expect(throws: ModelError.linearNeedsPlacedDraws) { try FittedModel(Self.specification(kind: .halton), columns: Self.data()) }
        #expect(throws: ModelError.inseparableRandomParameters(["constant"])) { try FittedModel(Self.specification(nil, hasPanel: false), columns: Self.data()) }
        // Two rows for each unit and two random coefficients leave nothing for the error.
        #expect(throws: ModelError.noRowsWithinUnits("id")) { try FittedModel(Self.specification(), columns: Self.data(perUnit: 2)) }
        #expect(throws: ModelError.noErrorLeft) { try FittedModel(Self.specification(), columns: Self.data(error: 0)) }
        // No spread at all.
        #expect(throws: ModelError.self) { try FittedModel(Self.specification(.normal, constant: nil), columns: Self.data(error: 0, constant: 0).enumerated().map { k, c in
            k == 0 ? DataColumn(id: 0, name: "y", cells: (0..<360).map { .number(4 * HaltonDraws.element(0, $0 + 1)) }) : c
        }) }
    }
}
