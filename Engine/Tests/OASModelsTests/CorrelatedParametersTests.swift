import Foundation
import OASCore
import OASData
import Testing
@testable import OASModels

/// Docs/Maths.md, section 6. The comparison with R and Python is in ReferenceTests.
@Suite struct CorrelatedParametersTests {
    typealias Entries = [(Int, CoefficientDistribution)]
    private static let n = 48
    private static let x = Matrix(columns: [
        [Double](repeating: 1, count: n), (0..<n).map { sin(Double($0) * 1.7) }, (0..<n).map { Double($0 * 7 % 3 == 0 ? 1 : 0) },
    ])
    private static let single = (0..<n).map { [$0] }
    private static let panel: [[Int]] = {
        let starts = [0, 1, 3, 8, 13, 20, 29, 38, 48]
        return zip(starts, starts.dropFirst()).map { Array($0..<$1) }
    }()

    private static func structure(_ entries: Entries, draws: Int, isCorrelated: Bool = true) -> RandomParameterStructure {
        RandomParameterStructure(entries: entries.enumerated().map { .init(column: $1.0, distribution: $1.1, position: $0) }, draws: draws, allowsCorrelation: isCorrelated)
    }
    private static func model(_ rows: some RowLikelihood, _ entries: Entries, _ members: [[Int]], draws: Int = 60, isOrdered: Bool = false,
                              isCorrelated: Bool = true) -> any Objective {
        let used = structure(entries, draws: draws, isCorrelated: isCorrelated), first = isOrdered ? 1 : 0
        return SimulatedLikelihood(x: Matrix(columns: (first..<3).map(x.column)), z: Matrix(columns: used.entries.map { x.column($0.column) }),
                                   places: used.entries.map { $0.column >= first ? $0.column - first : nil }, used, offset: nil, rows: rows,
                                   members: members, source: HaltonDraws(used, units: members.count), draws: draws)
    }

    /// (83) with (104) as a plain sum. The uniform coefficient between the two correlated ones stays independent.
    @Test func likelihood() {
        let y = (0..<Self.n).map { $0 % 3 == 0 ? 1.0 : 0 }
        let model = Self.model(BinaryRows(y: y, link: .logit), [(0, .normal), (1, .uniform), (2, .negativeLognormal)], Self.panel)
        var exact = 0.0
        for (u, rows) in Self.panel.enumerated() {
            var sum = 0.0
            for r in 1...60 {
                let u = [0, 1, 2].map { HaltonDraws.element($0, 100 + u * 60 + r) }
                let w = [Distributions.normalQuantile(u[0]), 3.0.squareRoot() * (2 * u[1] - 1), Distributions.normalQuantile(u[2])]
                sum += rows.reduce(1) { product, i in
                    let index = 0.2 + 0.7 * w[0] + Self.x[i, 1] * (0.4 + 0.5 * w[1]) - Self.x[i, 2] * exp(-0.5 - 0.3 * w[0] + 0.6 * w[2])
                    return product / (1 + exp(y[i] == 1 ? -index : index))
                }
            }
            exact += log(sum / 60)
        }
        #expect(abs(model.value(at: [0.2, 0.4, -0.5, log(0.7), log(0.5), -0.3, log(0.6)]) - exact) < 1e-11)
    }

    @Test(arguments: [0, 1, 2], [false, true])
    func derivatives(kind: Int, hasPanel: Bool) {
        let members = hasPanel ? Self.panel : Self.single, counts = (0..<Self.n).map { Double($0 * $0 % 5) }
        for (entries, spreads): (Entries, [Double]) in [
            ([(0, .normal), (1, .normal), (2, .normal)], [-0.6, 0.3, -0.4, -0.2, 0.25, -0.9]),
            ([(1, .lognormal), (2, .negativeLognormal)], [-0.6, 0.3, -0.4]),
            ([(0, .normal), (1, .lognormal), (2, .uniform)], [-0.6, -0.3, -0.4, -0.8]),
            ([(0, .triangular), (1, .lognormal), (2, .normal)], [-0.6, -0.4, 0.35, -0.8]),
        ] {
            let model: any Objective = switch kind {
            case 0: Self.model(BinaryRows(y: counts.map { min($0, 1) }, link: .probit), entries, members)
            case 1: Self.model(NegativeBinomialRows(counts), entries, members)
            default: Self.model(OrderedRows(y: counts.map { min($0, 3) }, categoryCount: 4, link: .logit), entries, members, isOrdered: true)
            }
            let p = [[0.1, 0.3, -0.4], [0.1, 0.3, -0.4, -0.7], [0.3, -0.4, -1, 0.2, 0.9]][kind] + spreads
            #expect(p.count == model.parameterCount)
            for (a, b) in zip(model.gradient(at: p), NumericalDerivatives.gradient(at: p, value: model.value)) { #expect(abs(a - b) < 1e-6 * max(1, abs(a))) }
            let numeric = NumericalDerivatives.hessian(at: p, gradient: model.gradient)
            for (a, b) in zip(model.hessian(at: p).storage, numeric.storage) { #expect(abs(a - b) < 2e-6 * max(1, abs(a))) }
        }
    }

    @Test func containsTheIndependentModel() {
        let rows = PoissonRows((0..<Self.n).map { Double($0 * $0 % 5) }), entries: Entries = [(0, .normal), (1, .normal), (2, .lognormal)]
        let correlated = Self.model(rows, entries, Self.panel), independent = Self.model(rows, entries, Self.panel, isCorrelated: false)
        #expect(abs(correlated.value(at: [0.1, 0.3, -0.4, -0.5, 0, -0.7, 0, 0, -0.9]) - independent.value(at: [0.1, 0.3, -0.4, -0.5, -0.7, -0.9])) < 1e-12)
    }

    // MARK: Fits

    private static func fit(_ spec: ModelSpecification, _ columns: [DataColumn], method: Optimizer.Method = .newtonRaphson) throws -> FittedModel {
        var spec = spec
        spec.correlatesRandomParameters = true
        return try FittedModel(spec, columns: columns, method: method)
    }

    /// The model of section 3 with correlated effects, whose integral is exact.
    @Test(arguments: [ModelFamily.logit, .weibull, .orderedLogit])
    func approachesTheExactIntegral(family: ModelFamily) throws {
        let isDuration = family == .weibull
        let columns = RandomParametersTests.data(family, rows: 600, spread: isDuration ? 0.5 : 1.2, level: isDuration ? 0.4 : 0.8)
        var spec = RandomParametersTests.specification(family, [1: .normal], constant: .normal, draws: 5000)
        let fit = try Self.fit(spec, columns)
        (spec.effects, spec.group, spec.randomSlopes) = (.mixed, 3, [1])
        let exact = try FittedModel(spec, columns: columns)
        #expect(abs(fit.logLikelihood - exact.logLikelihood) < 0.06 && fit.parameterCount == exact.parameterCount)
        for (a, b) in zip(fit.coefficients, exact.coefficients) {
            #expect(abs(a.value - b.value) < 0.03 * b.standardError && abs(a.standardError / b.standardError - 1) < 0.02)
        }
        let a = try #require(fit.extraParameters.last), b = try #require(exact.extraParameters.last)
        #expect(a.kind == .coefficientCorrelation("Constant", "x") && b.kind == .correlation("", "x"))
        #expect(abs(a.value - b.value) < 0.06 * b.standardError && abs(a.standardError / b.standardError - 1) < 0.05)
        #expect(abs(a.lower - b.lower) < 0.03 && abs(a.upper - b.upper) < 0.03)
    }

    @Test(arguments: [ModelFamily.logit, .poisson, .weibull])
    func methodsAgreeAndTestsAreCounted(family: ModelFamily) throws {
        let columns = RandomParametersTests.data(family, spread: 0.6, level: 0.5)
        let spec = RandomParametersTests.specification(family, [1: .normal], constant: .normal)
        let fit = try Self.fit(spec, columns), other = try Self.fit(spec, columns, method: .bfgs), independent = try FittedModel(spec, columns: columns)
        #expect(abs(fit.logLikelihood - other.logLikelihood) < 1e-8 && zip(fit.parameters, other.parameters).allSatisfy { abs($0 - $1) < 1e-5 })
        let test = try #require(fit.correlationTest)
        #expect(test.df == 1 && test.reference == .usual && abs(test.statistic - 2 * (fit.logLikelihood - independent.logLikelihood)) < 1e-6)
        #expect(independent.correlationTest == nil && fit.parameterCount == independent.parameterCount + 1)
        // One mean, one variance and one covariance; without the mean; and all three variances and covariances.
        #expect(fit.diagnostics[0].test.df == 3 && fit.slopeTests[1]?.df == 2 && fit.randomConstantTest?.df == 2 && fit.extraTest?.df == 3)
        #expect(fit.slopeTests[1]?.reference == .mixture && fit.extraTest?.reference == .upperBound && fit.diagnostics[1].test.df == 1)
        let check = try StabilityCheck(fit)
        #expect(check.draws == (200, 400) && check.changes.count == fit.coefficients.count + fit.extraParameters.count)
    }

    /// One coefficient has nothing to be correlated with, and a uniform one stays independent.
    @Test func nothingToCorrelate() throws {
        let columns = RandomParametersTests.data(.logit, level: 0.8)
        for constant in [nil, CoefficientDistribution.uniform] {
            let spec = RandomParametersTests.specification(.logit, [1: .normal], constant: constant)
            let fit = try Self.fit(spec, columns), other = try FittedModel(spec, columns: columns)
            #expect(fit.parameters == other.parameters && fit.logLikelihood == other.logLikelihood && fit.correlationTest == nil)
        }
    }

    /// The delta method of every average and of the correlations, against a numerical derivative through the parameters.
    @Test(arguments: [ModelFamily.logit, .poisson, .orderedLogit, .weibull])
    func gradientsOfAverages(family: ModelFamily) throws {
        let columns = RandomParametersTests.data(family, rows: 240)
        for random: [Int: CoefficientDistribution] in [[1: .normal, 2: .negativeLognormal], [1: .negativeLognormal, 2: .negativeLognormal]] {
            if family == .poisson, random[1] != .normal { continue }  // no expected count
            var spec = RandomParametersTests.specification(family, random)
            spec.correlatesRandomParameters = true
            let design = try Design(spec, columns: columns), structure = try #require(design.randomParameters), source = HaltonDraws(structure, units: design.unitCount)
            let estimator = Estimator(family: family, design: design, groupName: "", outcomeName: "y", backend: LinearAlgebra.defaultBackend, method: .newtonRaphson,
                                      isCancelled: { false }, haltonDraws: source)
            let extra: [Double] = family == .orderedLogit ? [-0.5, 0.8] : family == .weibull ? [0.4] : []
            let p = (family == .orderedLogit ? [] : [0.2]) + [0.6, -0.7] + extra + [-0.3, 0.45, -0.6]
            func values(_ p: [Double], _ v: Matrix) throws -> [(value: Double, error: Double)] {
                let z = Distributions.normalQuantile(0.975), averages = DrawAverages(design, family, structure, p, source)
                let parameters = estimator.randomParameters(structure, Estimator.Result(parameters: p, value: 0, covariance: v, iterations: 0)).extra
                let own = parameters.map { ($0.value, $0.standardError) }
                let effects = family == .weibull ? [] : try averages.marginalEffects(design, v) { false }.map { ($0.value, $0.standardError) }
                let at = try averages.predict([1, 0.4, 1], offset: 0, v, design)
                if family == .orderedLogit { return own + effects + at.categories.map { ($0.value, ($0.upper - $0.value) / z) } }
                let link = family == .logit
                return own + effects + [(link ? log(at.value / (1 - at.value)) : log(at.value),
                                         (link ? log(at.upper / (1 - at.upper)) - log(at.value / (1 - at.value)) : log(at.upper / at.value)) / z)]
            }
            for k in p.indices {
                var v = Matrix(rows: p.count, columns: p.count), up = p, down = p
                v[k, k] = 1
                up[k] += 1e-5
                down[k] -= 1e-5
                let at = try values(p, v), high = try values(up, v), low = try values(down, v)
                for i in at.indices { #expect(abs(at[i].error - abs(high[i].value - low[i].value) / 2e-5) < 1e-6, "\(family) parameter \(k), quantity \(i)") }
            }
        }
    }

    /// Where a variable has its zero must not matter; (56). With draws that holds nearly.
    @Test func shiftedVariable() throws {
        var columns = RandomParametersTests.data(.logit, rows: 600, spread: 1.2, level: 0.8)
        let spec = RandomParametersTests.specification(.logit, [1: .normal], constant: .normal, draws: 3000), fit = try Self.fit(spec, columns)
        columns[1] = DataColumn(id: 1, name: "x", cells: columns[1].numbers!.map { .number($0! + 2) })
        let moved = try Self.fit(spec, columns)
        #expect(abs(fit.logLikelihood - moved.logLikelihood) < 0.1)
        #expect(abs(fit.randomCoefficients[1].deviation - moved.randomCoefficients[1].deviation) < 0.02)
        #expect(moved.randomCoefficients[0].deviation > 1.5 * fit.randomCoefficients[0].deviation)
    }

    // MARK: Limits

    /// (109) and the table under it.
    @Test func correlationsThatHaveNoEffect() throws {
        var columns = RandomParametersTests.data(.poisson, rows: 600)
        columns.append(DataColumn(id: 4, name: "kind", cells: (0..<600).map { .text(["a", "b", "c"][$0 * 7 % 3]) }))
        columns.append(DataColumn(id: 5, name: "year", cells: (0..<600).map { .number(Double(2015 + $0 * 5 % 7)) }))
        columns.append(DataColumn(id: 6, name: "fixed", cells: (0..<600).map { .text($0 / 6 % 2 == 0 ? "Yes" : "No") }))
        func design(_ family: ModelFamily, _ random: [Int: CoefficientDistribution], constant: CoefficientDistribution? = nil, hasPanel: Bool = false,
                    _ more: [ModelSpecification.Predictor] = []) -> ModelError? {
            var spec = RandomParametersTests.specification(family, random, constant: constant, hasPanel: hasPanel)
            spec.correlatesRandomParameters = true
            spec.predictors += more
            do { _ = try Design(spec, columns: columns) } catch { return error as? ModelError }
            return nil
        }
        typealias Predictor = ModelSpecification.Predictor
        let kind = Predictor(column: 4, reference: "a"), year = Predictor(column: 5), fixed = Predictor(column: 6, reference: "No")
        #expect(design(.poisson, [1: .normal], constant: .normal) == nil)
        #expect(design(.poisson, [2: .normal], constant: .normal) == .inseparableCorrelations(["constant", "z = Yes"]))
        #expect(design(.poisson, [2: .normal], constant: .normal, hasPanel: true) == nil)
        #expect(design(.poisson, [4: .normal], [kind]) == .inseparableCorrelations(["kind = b", "kind = c"]))
        #expect(design(.poisson, [4: .normal], hasPanel: true, [kind]) == nil)
        // Constant within units, so that a panel does not help.
        #expect(design(.poisson, [6: .normal], constant: .normal, hasPanel: true, [fixed]) == .inseparableCorrelations(["constant", "fixed = Yes"]))
        // A year is far from zero, but its variation counts all the same.
        #expect(design(.poisson, [5: .normal], constant: .normal, [year]) == nil)
        #expect(design(.poisson, [1: .normal, 5: .normal], constant: .normal, hasPanel: true, [year]) == nil)
        #expect(design(.poisson, [4: .lognormal], [kind]) == .inseparableCorrelations(["kind = b", "kind = c"]))
        #expect(design(.poisson, [1: .normal, 2: .lognormal]) == nil)
        #expect(design(.poisson, [2: .uniform], constant: .normal) == nil)
    }

    /// The same number seen twice with opposite effects: the correlation is −1.
    @Test func perfectCorrelation() throws {
        let columns = RandomParametersTests.data(.logit, rows: 1200, spread: 0)
        func value(_ i: Int) -> Double { columns[1].numbers![i]! }
        // y depends on own·(x − 0.5): the constant's part is −0.5 times that of x.
        let y = (0..<1200).map { i -> Cell in
            let own = Distributions.normalQuantile(HaltonDraws.element(2, 100 + i / 6)), e = HaltonDraws.element(3, 5 * i + 3)
            return .text(log(e / (1 - e)) < 0.3 + 2.5 * own * (value(i) - 0.5) ? "Yes" : "No")
        }
        let all = [DataColumn(id: 0, name: "y", cells: y)] + columns.dropFirst()
        do {
            let fit = try Self.fit(RandomParametersTests.specification(.logit, [1: .normal], constant: .normal), all)
            let correlation = try #require(fit.extraParameters.last?.value)
            #expect(correlation < -0.9 && (correlation > -0.95 || fit.warnings.contains(.nearlyPerfect("Constant", "x"))))
        } catch { #expect(error as? ModelError == .randomParametersOverlap) }
    }

    /// Without any variation the search must end with a clear message or a small spread, and never fit worse than the independent model.
    @Test func noVariation() throws {
        var refused = 0
        for seed in 1...8 {
            let columns = RandomParametersTests.data(.logit, rows: 600, spread: 0, seed: seed)
            do {
                let fit = try Self.fit(RandomParametersTests.specification(.logit, [1: .normal], constant: .normal), columns)
                #expect(try #require(fit.correlationTest).statistic >= 0)
            } catch let error as ModelError {
                refused += 1
                let isExpected = switch error {
                case .randomParametersAreFixed, .randomParametersOverlap: true
                default: false
                }
                #expect(isExpected, "\(error)")
            }
        }
        #expect(refused > 0)
    }

    @Test func withoutPanelTheAppWarns() throws {
        let columns = RandomParametersTests.data(.poisson, rows: 1500, perUnit: 1, spread: 0.8, level: 0.6)
        let fit = try Self.fit(RandomParametersTests.specification(.poisson, [1: .normal], constant: .normal, hasPanel: false), columns)
        #expect(fit.warnings.contains(.weakCorrelations))
    }

    /// The likelihood of this model has several peaks. Climbing only from the simpler models ends on a lower one, at 0.20.
    @Test func findsTheHighestOfSeveralPeaks() throws {
        let table = try TextTable.read(contentsOf: dataFolder.appending(path: "trips.csv"))
        func id(_ name: String) throws -> DataColumn.ID { try #require(table[name]).id }
        var spec = ModelSpecification(family: .poisson, outcome: try id("alerts"), exposure: try id("hours"), predictors: try [
            .init(column: id("curvature")), .init(column: id("grade")), .init(column: id("visibility")), .init(column: id("weather"), reference: "Clear"),
        ])
        (spec.effects, spec.panel, spec.randomConstant) = (.randomParameters, try id("driver"), .normal)
        spec.randomCoefficients = [try id("curvature"): .normal]
        spec.correlatesRandomParameters = true
        let fit = try FittedModel(spec, columns: table.columns)
        #expect(fit.logLikelihood > -2252.8051)
        let range = fit.warnings.compactMap { if case .severalCorrelations(_, _, let low, let high) = $0 { (low, high) } else { nil } }.first
        let (low, high) = try #require(range)
        #expect(low < 0.25 && high > 0.55)
    }

    @Test func canBeStopped() {
        let start = Date.now
        #expect(throws: CancellationError.self) {
            var spec = RandomParametersTests.specification(.logit, [1: .normal], constant: .normal)
            spec.correlatesRandomParameters = true
            _ = try FittedModel(spec, columns: RandomParametersTests.data(.logit), isCancelled: { Date.now > start + 0.1 })
        }
    }
}
