import Foundation
import Testing
@testable import OASCore
@testable import OASData
@testable import OASModels

/// SplitMix64 (Steele, Lea & Flood, 2014), so that a seed always gives the same data. Halton numbers would not do: outcomes and
/// coefficients taken from them are not independent.
private struct SeededNumbers {
    var state: UInt64

    mutating func uniform() -> Double {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return (Double((z ^ (z >> 31)) >> 11) + 0.5) / 9007199254740992
    }
}

/// The multinomial logit with random parameters. Docs/Maths.md, section 7.
struct MultinomialParametersTests {
    static let n = 24
    static let x = Matrix(columns: [[Double](repeating: 1, count: n), (0..<n).map { sin(Double($0)) }, (0..<n).map { Double($0 % 3 == 0 ? 1 : 0) }])
    static let panel = (0..<6).map { u in (0..<4).map { u * 4 + $0 } }

    static func structure(_ entries: [(Int, CoefficientDistribution)], isCorrelated: Bool = false, draws: Int = 60) -> RandomParameterStructure {
        RandomParameterStructure(entries: entries.enumerated().map { .init(column: $1.0, distribution: $1.1, position: $0) }, draws: draws, allowsCorrelation: isCorrelated)
    }
    static func model(_ entries: [(Int, CoefficientDistribution)], categories: Int, hasPanel: Bool, isCorrelated: Bool = false, isProbit: Bool = false) -> SimulatedMultinomial {
        let members = hasPanel ? panel : (0..<n).map { [$0] }, own = structure(entries, isCorrelated: isCorrelated)
        return SimulatedMultinomial(x: x, y: (0..<n).map { Double($0 * $0 % 7 % categories) }, places: Array(0..<(3 * (categories - 1))), equations: categories - 1,
                                    isProbit: isProbit, own, members: members, source: HaltonDraws(own, units: members.count), draws: own.draws)
    }

    @Test(arguments: [false, true], [false, true])
    func derivatives(hasPanel: Bool, isCorrelated: Bool) {
        // Places 0 to 2 belong to category 1, 3 to 5 to category 2, and so on.
        for (categories, entries): (Int, [(Int, CoefficientDistribution)]) in [
            (2, [(0, .normal), (1, .lognormal)]), (3, [(0, .normal), (3, .normal), (4, .negativeLognormal)]),
            (3, [(1, .lognormal), (2, .uniform), (4, .normal), (5, .normal)]), (4, [(1, .normal), (4, .triangular), (7, .lognormal)]),
        ] {
            let model = Self.model(entries, categories: categories, hasPanel: hasPanel, isCorrelated: isCorrelated)
            let p = (0..<model.parameterCount).map { 0.6 * sin(1.7 * Double($0) + 0.4) - ($0 >= 3 * (categories - 1) ? 0.3 : 0) }
            for (a, b) in zip(model.gradient(at: p), NumericalDerivatives.gradient(at: p, value: model.value)) { #expect(abs(a - b) < 1e-6 * max(1, abs(a))) }
            let numeric = NumericalDerivatives.hessian(at: p, gradient: model.gradient)
            for (a, b) in zip(model.hessian(at: p).storage, numeric.storage) { #expect(abs(a - b) < 2e-6 * max(1, abs(a))) }
        }
    }

    /// With two categories this is the binary logit of sections 5 and 6.
    @Test(arguments: [false, true], [false, true])
    func twoCategoriesAreBinary(hasPanel: Bool, isCorrelated: Bool) {
        let entries: [(Int, CoefficientDistribution)] = [(0, .normal), (1, .lognormal), (2, .normal)], own = Self.structure(entries, isCorrelated: isCorrelated)
        let model = Self.model(entries, categories: 2, hasPanel: hasPanel, isCorrelated: isCorrelated)
        let binary = SimulatedLikelihood(x: Self.x, z: Self.x, places: [0, 1, 2], own, offset: nil, rows: BinaryRows(y: model.y.map(Double.init), link: .logit),
                                         members: model.members, source: model.source, draws: own.draws)
        let p = [0.2, -0.7, 0.4, -0.5, 0.3, -0.8] + (isCorrelated ? [0.2, -0.1, -0.6] : [])
        #expect(p.count == model.parameterCount && abs(model.value(at: p) - binary.value(at: p)) < 1e-12)
        for (a, b) in zip(model.gradient(at: p), binary.gradient(at: p)) { #expect(abs(a - b) < 1e-11) }
        for (a, b) in zip(model.hessian(at: p).storage, binary.hessian(at: p).storage) { #expect(abs(a - b) < 1e-10) }
        for (a, b) in zip(model.effectiveDraws(at: p), binary.effectiveDraws(at: p)) { #expect(abs(a - b) < 1e-9) }
    }

    /// Indices far beyond the largest exponential.
    @Test func extremeIndices() {
        let model = Self.model([(1, .normal), (4, .normal)], categories: 3, hasPanel: true)
        for p in [[900.0, 5, 0, -900, 3, 0, 0, 1], [-2000, 0, 0, -1500, 0, 0, 3, 3]] {
            #expect(model.value(at: p).isFinite && model.gradient(at: p).allSatisfy(\.isFinite) && model.hessian(at: p).storage.allSatisfy(\.isFinite))
        }
    }

    // MARK: Fits

    /// The outcome is a, b or c, with random constants and effects of x that differ between units.
    static func data(rows n: Int = 1200, perUnit: Int = 8, spread: Double = 1, level: Double = 1, seed: Int = 1) -> [DataColumn] {
        var y: [Cell] = [], x: [Cell] = [], z: [Cell] = [], id: [Cell] = [], random = SeededNumbers(state: UInt64(seed)), w = [0.0, 0, 0]
        for i in 0..<n {
            let unit = i / perUnit
            if i % perUnit == 0 { w = w.map { _ in Distributions.normalQuantile(random.uniform()) } }
            let value = 2 * random.uniform() - 1, yes = random.uniform() > 0.5
            let b = 0.3 + level * w[0] + (0.8 + spread * w[1]) * value + (yes ? 0.5 : 0), c = -0.2 + level * w[2] - 0.5 * value
            let e = random.uniform() * (1 + exp(b) + exp(c))
            y.append(.text(e < 1 ? "a" : e < 1 + exp(b) ? "b" : "c"))
            x.append(.number(value))
            z.append(.text(yes ? "Yes" : "No"))
            id.append(.text("u\(unit)"))
        }
        return [("y", y), ("x", x), ("z", z), ("id", id)].enumerated().map { DataColumn(id: $0, name: $1.0, cells: $1.1) }
    }
    static func specification(_ random: [(Int?, String, CoefficientDistribution)], hasPanel: Bool = true, isCorrelated: Bool = false, base: String = "a",
                              draws: Int = 200) -> ModelSpecification {
        var spec = ModelSpecification(family: .multinomial, outcome: 0, baseOutcome: base, predictors: [.init(column: 1), .init(column: 2, reference: "No")])
        spec.effects = .randomParameters
        spec.randomCategoryCoefficients = Dictionary(uniqueKeysWithValues: random.map { (.init(variable: $0.0, category: $0.1), $0.2) })
        spec.correlatesRandomParameters = isCorrelated
        spec.panel = hasPanel ? 3 : nil
        spec.draws = draws
        return spec
    }

    @Test func fitsAndTests() throws {
        let columns = Self.data(), spec = Self.specification([(nil, "b", .normal), (nil, "c", .normal), (1, "b", .normal)])
        let fit = try FittedModel(spec, columns: columns), other = try FittedModel(spec, columns: columns, method: .bfgs)
        #expect(abs(fit.logLikelihood - other.logLikelihood) < 1e-8 && zip(fit.parameters, other.parameters).allSatisfy { abs($0 - $1) < 1e-6 })
        #expect(fit.randomCoefficients.map(\.name) == ["b: Constant", "b: x", "c: Constant"] && fit.randomCoefficients.map(\.id) == [0, 1, 3])
        #expect(fit.randomCoefficients.allSatisfy { abs($0.deviation - 1) < 0.35 }, "\(fit.randomCoefficients.map(\.deviation))")
        #expect(fit.parameterCount == 9 && fit.coefficients.count == 6 && fit.coefficients.map(\.category) == ["b", "b", "b", "c", "c", "c"])
        let ordinary = try FittedModel({ var s = spec; s.effects = .none; return s }(), columns: columns)
        #expect(abs(fit.extraTest!.statistic - 2 * (fit.logLikelihood - ordinary.logLikelihood)) < 1e-9 && fit.extraTest!.df == 3)
        // Both coefficients of x go, with one standard deviation; those of z without any.
        #expect(fit.diagnostics.map(\.test.df) == [3, 2] && fit.overallTest!.df == 5)
        #expect(fit.slopeTests[1]!.df == 1 && fit.slopeTests[1]!.reference == .mixture && fit.randomConstantTest!.df == 2 && fit.randomConstantTest!.reference == .upperBound)
        #expect(fit.slopeTests[2] == nil && fit.pseudoRSquared == nil && fit.fitted.isEmpty && fit.shareCorrect! > 0.4)
        for i in 0..<1200 { #expect(abs(fit.categoryProbabilities.reduce(0) { $0 + $1[i] } - 1) < 1e-12) }
        for j in 0..<2 { #expect(abs(fit.marginalEffects[(j * 3)..<(j * 3 + 3)].reduce(0) { $0 + $1.value }) < 1e-12) }
        #expect(abs(try fit.predict([1: .number(0.4), 2: .level("Yes")]).categories.reduce(0) { $0 + $1.value } - 1) < 1e-12)
        let check = try StabilityCheck(fit)
        #expect(check.draws == (200, 400) && check.largest < 1 && check.changes.count == 9 && check.changes[3].name == "c: Constant")
        #expect(fit.design.categoryCounts.reduce(0) { $0 + $1.rows } == 1200 && fit.design.categoryCounts.allSatisfy { $0.units <= 150 && $0.units > 0 })
    }

    /// Correlated constants for all categories give the same model with any base; (114). The draws differ, so only roughly here.
    @Test func baseMakesNoDifferenceIfCorrelated() throws {
        let columns = Self.data()
        let one = try FittedModel(Self.specification([(nil, "b", .normal), (nil, "c", .normal)], isCorrelated: true, draws: 1000), columns: columns)
        let two = try FittedModel(Self.specification([(nil, "a", .normal), (nil, "b", .normal)], isCorrelated: true, base: "c", draws: 1000), columns: columns)
        #expect(abs(one.logLikelihood - two.logLikelihood) < 0.2 && one.correlationTest?.df == 1)
        func value(_ fit: FittedModel, _ kind: ExtraParameter.Kind) -> Double { fit.extraParameters.first { $0.kind == kind }!.value }
        let b = value(one, .coefficientDeviation("b: Constant")), c = value(one, .coefficientDeviation("c: Constant"))
        let r = value(one, .coefficientCorrelation("b: Constant", "c: Constant"))
        #expect(abs(value(two, .coefficientDeviation("a: Constant")) - c) < 0.05)
        #expect(abs(value(two, .coefficientDeviation("b: Constant")) - (b * b + c * c - 2 * r * b * c).squareRoot()) < 0.05)
        for (p, q) in zip(one.categoryProbabilities, [two.categoryProbabilities[1], two.categoryProbabilities[2], two.categoryProbabilities[0]]) {
            #expect(zip(p, q).allSatisfy { abs($0 - $1) < 0.01 })
        }
    }

    /// The delta method of every average, against numerical derivatives.
    @Test(arguments: [false, true])
    func gradientsOfAverages(isCorrelated: Bool) throws {
        let spec = Self.specification([(1, "b", .normal), (2, "b", .uniform), (nil, "c", .normal), (1, "c", .negativeLognormal)], isCorrelated: isCorrelated)
        let design = try Design(spec, columns: Self.data(rows: 160)), structure = try #require(design.randomParameters)
        let source = HaltonDraws(structure, units: design.unitCount)
        let p = [0.2, 0.6, -0.3, -0.1, -0.7, 0.4] + (isCorrelated ? [-0.4, -0.2, 0.2, -0.5, 0.1, -0.3, -0.6] : [-0.4, -0.2, -0.5, -0.6])
        try #require(p.count == 6 + structure.covariance.entries.count)
        func values(_ p: [Double], _ v: Matrix) throws -> [(value: Double, error: Double)] {
            let averages = DrawAverages(design, .multinomial, structure, p, source)
            return try averages.marginalEffects(design, v) { false }.map { ($0.value, $0.standardError) }
                + averages.predict([1, 0.4, 1], offset: 0, v, design).categories.map { ($0.value, ($0.upper - $0.value) / Distributions.normalQuantile(0.975)) }
        }
        for k in p.indices {
            var v = Matrix(rows: p.count, columns: p.count), up = p, down = p
            v[k, k] = 1
            up[k] += 1e-5
            down[k] -= 1e-5
            let at = try values(p, v), high = try values(up, v), low = try values(down, v)
            for i in at.indices { #expect(abs(at[i].error - abs(high[i].value - low[i].value) / 2e-5) < 1e-6, "parameter \(k), quantity \(i)") }
        }
    }

    // MARK: Limits

    @Test func constantsNeedPanel() {
        let columns = Self.data()
        #expect(throws: ModelError.randomConstantsNeedPanel) { try Design(Self.specification([(nil, "b", .normal)], hasPanel: false), columns: columns) }
        #expect(throws: ModelError.needsRandomParameter) { try Design(Self.specification([]), columns: columns) }
        #expect(throws: ModelError.manyRandomParametersNeedPlacedDraws(6)) {
            try Design(Self.specification([nil, 1, 2].flatMap { v in ["b", "c"].map { (v, $0, .normal) } }), columns: columns)
        }
    }

    @Test func variablesWithoutPanelAreAllowedWithWarning() throws {
        let fit = try FittedModel(Self.specification([(1, "b", .normal)], hasPanel: false), columns: Self.data(rows: 3000, perUnit: 1, spread: 2, level: 0))
        #expect(fit.warnings.contains(.weakSpreads) && fit.design.panelVariable == nil)
    }

    /// The table of what can be told without a panel; Docs/Maths.md, (115).
    @Test func indistinguishable() throws {
        func design(_ random: [(Int?, String, CoefficientDistribution)], isCorrelated: Bool = true, _ columns: [DataColumn]) -> ModelError? {
            var spec = Self.specification(random, hasPanel: false, isCorrelated: isCorrelated)
            spec.predictors[1].reference = columns[2].kind == .numeric ? nil : columns[2].levels[0]
            do { _ = try Design(spec, columns: columns); return nil } catch { return error as? ModelError }
        }
        let columns = Self.data()
        var kinds = columns, coded = columns
        kinds[2] = DataColumn(id: 2, name: "kind", cells: (0..<1200).map { .text(["p", "q", "r"][$0 * $0 % 7 % 3]) })
        // The squares of these two are the same in every row, but not the variables.
        coded[1] = DataColumn(id: 1, name: "x", cells: (0..<1200).map { .number([-1.0, 0, 1][$0 % 3]) })
        coded[2] = DataColumn(id: 2, name: "coded", cells: (0..<1200).map { .number([-2.0, 0, 2][$0 % 3] * ($0 % 2 == 0 ? 1 : -1)) })
        // Two categories of a variable never meet in a row, whichever outcome they belong to.
        #expect(design([(2, "b", .normal)], kinds) == .inseparableCorrelations(["b: kind = q", "b: kind = r"]))
        #expect(design([(2, "b", .normal)], isCorrelated: false, kinds) == nil)
        #expect(design([(2, "b", .lognormal)], kinds) == .inseparableCorrelations(["b: kind = q", "b: kind = r"]))
        #expect(design([(1, "b", .normal), (2, "b", .normal)], isCorrelated: false, coded) == .inseparableSpreads(["b: x", "b: coded"]))
        #expect(design([(1, "b", .normal), (2, "c", .normal)], isCorrelated: false, coded) == nil)
        #expect(design([(1, "b", .normal), (2, "b", .uniform)], isCorrelated: false, coded) == nil)
        // One number for two outcomes, and a number with a 0/1 variable.
        #expect(design([(1, "b", .normal), (1, "c", .normal)], columns) == nil)
        #expect(design([(1, "b", .normal), (2, "c", .normal)], columns) == nil)
        // Few different rows can determine few parameters.
        var few = columns
        few[1] = DataColumn(id: 1, name: "x", cells: (0..<1200).map { .number(Double($0 / 2 % 2)) })
        few[2] = DataColumn(id: 2, name: "z", cells: (0..<1200).map { .text($0 % 2 == 0 ? "No" : "Yes") })
        var spec = Self.specification([(2, "b", .normal), (2, "c", .normal)], hasPanel: false)
        spec.predictors[0].reference = few[1].kind == .numeric ? nil : few[1].levels[0]
        #expect(throws: Never.self) { try Design(spec, columns: few) }  // 8 shares, 8 parameters
        spec.correlatesRandomParameters = true
        #expect(throws: ModelError.moreParametersThanShares(parameters: 9, shares: 8)) { try Design(spec, columns: few) }
    }

    /// No unit mixes c with another category.
    @Test func categoryNeverChanges() throws {
        var columns = Self.data()
        let cells = columns[0].cells.enumerated().map { i, cell -> Cell in i / 8 % 4 == 0 ? .text("c") : cell == .text("c") ? .text("a") : cell }
        columns[0] = DataColumn(id: 0, name: "y", cells: cells)
        #expect(throws: ModelError.categoryNeverChanges(panel: "id", outcome: "y", category: "c")) {
            try Design(Self.specification([(nil, "b", .normal), (nil, "c", .normal)]), columns: columns)
        }
        #expect(throws: Never.self) { try Design(Self.specification([(nil, "b", .normal)]), columns: columns) }
        // The same category as the base matters only if all constants are correlated.
        let base = Self.specification([(nil, "a", .normal), (nil, "b", .normal)], isCorrelated: true, base: "c")
        #expect(throws: ModelError.categoryNeverChanges(panel: "id", outcome: "y", category: "c")) { try Design(base, columns: columns) }
        var independent = base
        independent.correlatesRandomParameters = false
        #expect(throws: Never.self) { try Design(independent, columns: columns) }
    }

    @Test func lognormal() throws {
        let fit = try FittedModel(Self.specification([(1, "b", .lognormal)]), columns: Self.data(spread: 0.3, level: 0))
        let c = try #require(fit.randomCoefficients.first), shown = fit.coefficients[1]
        #expect(c.sharePositive == 1 && shown.value == c.mean && shown.pValue.isNaN && shown.lower > 0 && shown.category == "b")
        #expect(fit.diagnostics[0].test.reference == .unknown && fit.diagnostics[1].test.reference == .usual && fit.marginalEffects.count == 6)
    }

    @Test func repeatedRunsAreIdentical() throws {
        let columns = Self.data(rows: 600), spec = Self.specification([(nil, "b", .normal), (1, "b", .triangular)])
        let fits = try (0..<3).map { _ in try FittedModel(spec, columns: columns) }
        #expect(fits.allSatisfy { $0.parameters == fits[0].parameters && $0.logLikelihood == fits[0].logLikelihood })
    }
}
