import Foundation
import OASCore
import OASData
import Testing
@testable import OASModels

/// Docs/Maths.md, section 5. The comparison with R and Python is in ReferenceTests.
@Suite struct RandomParametersTests {
    private static let n = 48
    private static let x = Matrix(columns: [
        [Double](repeating: 1, count: n), (0..<n).map { sin(Double($0) * 1.7) }, (0..<n).map { Double($0 * 7 % 3 == 0 ? 1 : 0) },
    ])
    /// Single rows, and units of 1 to 9 rows.
    private static let single = (0..<n).map { [$0] }
    private static let panel: [[Int]] = {
        let starts = [0, 1, 3, 8, 13, 20, 29, 38, 48]
        return zip(starts, starts.dropFirst()).map { Array($0..<$1) }
    }()

    private static func model(_ rows: some RowLikelihood, _ entries: [(Int, CoefficientDistribution)], _ members: [[Int]], draws: Int = 60,
                              isOrdered: Bool = false, dropping dropped: Int? = nil) -> any Objective {
        let structure = RandomParameterStructure(entries: entries.enumerated().map { .init(column: $1.0, distribution: $1.1, position: $0) }, draws: draws)
        let source = HaltonDraws(structure, units: members.count), first = isOrdered ? 1 : 0
        let used = dropped.map { d in RandomParameterStructure(entries: structure.entries.filter { $0.column != d }, draws: draws) } ?? structure
        return SimulatedLikelihood(x: Matrix(columns: (first..<3).map(x.column)), z: Matrix(columns: used.entries.map { x.column($0.column) }),
                                   places: used.entries.map { $0.column >= first ? $0.column - first : nil }, used,
                                   offset: nil, rows: rows, members: members, source: source, draws: draws)
    }

    @Test func sequence() {
        // Train (2009), pp. 222 and 224.
        #expect((1...9).map { HaltonDraws.element(0, $0) } == [0.5, 0.25, 0.75, 0.125, 0.625, 0.375, 0.875, 0.0625, 0.5625])
        for (t, value) in zip(10..., [10.0, 19, 4, 13, 22, 7, 16, 25, 2, 11]) { #expect(abs(HaltonDraws.element(1, t) - value / 27) < 1e-15) }
    }

    @Test func quantiles() {
        for p in [1e-12, 1e-6, 0.001, 0.02, 0.3, 0.499999, 0.5, 0.7, 0.99, 1 - 1e-9] {
            let exact = Distributions.normalQuantile(p)
            #expect(abs(Distributions.fastNormalQuantile(p) - exact) < 1e-13 * max(1, abs(exact)))
        }
    }

    /// Equation 83 as a plain sum, for a logit with a panel.
    @Test func likelihood() {
        let y = (0..<Self.n).map { $0 % 3 == 0 ? 1.0 : 0 }, model = Self.model(BinaryRows(y: y, link: .logit), [(1, .normal), (2, .negativeLognormal)], Self.panel)
        var exact = 0.0
        for (u, rows) in Self.panel.enumerated() {
            var sum = 0.0
            for r in 1...60 {
                let w = [0, 1].map { Distributions.normalQuantile(HaltonDraws.element($0, 100 + u * 60 + r)) }
                sum += rows.reduce(1) { product, i in
                    let index = 0.2 + Self.x[i, 1] * (0.4 + 0.7 * w[0]) - Self.x[i, 2] * exp(-0.5 + 0.6 * w[1])
                    return product / (1 + exp(y[i] == 1 ? -index : index))
                }
            }
            exact += log(sum / 60)
        }
        #expect(abs(model.value(at: [0.2, 0.4, -0.5, log(0.7), log(0.6)]) - exact) < 1e-11)
    }

    /// Without a panel, with one, and with every distribution, for models with none, one and several extra parameters.
    @Test(arguments: [0, 1, 2], [false, true])
    func derivatives(kind: Int, hasPanel: Bool) {
        let members = hasPanel ? Self.panel : Self.single, counts = (0..<Self.n).map { Double($0 * $0 % 5) }
        for entries: [(Int, CoefficientDistribution)] in [
            [(0, .normal), (1, .uniform)], [(1, .lognormal), (2, .triangular)], [(1, .normal), (2, .negativeLognormal)],
        ] {
            let model: any Objective = switch kind {
            case 0: Self.model(BinaryRows(y: counts.map { min($0, 1) }, link: .probit), entries, members)
            case 1: Self.model(NegativeBinomialRows(counts), entries, members)
            default: Self.model(OrderedRows(y: counts.map { min($0, 3) }, categoryCount: 4, link: .logit), entries, members, isOrdered: true)
            }
            let head = [[0.1, 0.3, -0.4], [0.1, 0.3, -0.4, -0.7], [0.3, -0.4, -1, 0.2, 0.9]][kind], p = head + [-0.6, -0.4]
            for (a, b) in zip(model.gradient(at: p), NumericalDerivatives.gradient(at: p, value: model.value)) { #expect(abs(a - b) < 1e-6 * max(1, abs(a))) }
            let numeric = NumericalDerivatives.hessian(at: p, gradient: model.gradient)
            for (a, b) in zip(model.hessian(at: p).storage, numeric.storage) { #expect(abs(a - b) < 2e-6 * max(1, abs(a))) }
        }
    }

    /// σ = 0 gives exactly the simulated likelihood of the model without that random coefficient, because the draws are the same.
    @Test func reducedModelsAreNested() {
        let rows = PoissonRows((0..<Self.n).map { Double($0 * $0 % 5) }), entries: [(Int, CoefficientDistribution)] = [(0, .normal), (1, .normal)]
        let full = Self.model(rows, entries, Self.panel), reduced = Self.model(rows, entries, Self.panel, dropping: 0)
        #expect(full.value(at: [0.1, 0.3, -0.4, -.infinity, -0.5]) == reduced.value(at: [0.1, 0.3, -0.4, -0.5]))
    }

    // MARK: Fits

    /// Binary, count, ordered and duration outcomes with a random effect of x and, if asked, units of several rows.
    static func data(_ family: ModelFamily, rows n: Int = 1200, perUnit: Int = 6, spread: Double = 0.8, level: Double = 0, seed: Int = 1) -> [DataColumn] {
        func u(_ k: Int, _ i: Int) -> Double { HaltonDraws.element(k, 1000 * seed + 7 * i + 1) }
        var y: [Cell] = [], x: [Cell] = [], z: [Cell] = [], id: [Cell] = []
        for i in 0..<n {
            let unit = i / perUnit, own = Distributions.normalQuantile(HaltonDraws.element(2, 100 + unit)), value = 2 * u(0, i) - 1, yes = u(1, i) > 0.5
            let index = 0.2 + level * Distributions.normalQuantile(HaltonDraws.element(4, 200 + unit)) + (0.6 + spread * own) * value + (yes ? 0.5 : 0), e = HaltonDraws.element(3, 5 * i + 3)
            switch family {
            case .poisson:
                var count = 0.0, p = exp(-exp(index)), left = e
                while left > p, count < 100 { left -= p; count += 1; p *= exp(index) / count }
                y.append(.number(count))
            case .orderedLogit: let t = index + log(e / (1 - e)); y.append(.text(t < -0.5 ? "a" : t < 0.8 ? "b" : "c"))
            case .weibull: y.append(.number(exp(index + log(-log(e)) / 1.5)))
            default: y.append(.text(log(e / (1 - e)) < index ? "Yes" : "No"))
            }
            x.append(.number(value))
            z.append(.text(yes ? "Yes" : "No"))
            id.append(.text("u\(unit)"))
        }
        return [("y", y), ("x", x), ("z", z), ("id", id)].enumerated().map { DataColumn(id: $0, name: $1.0, cells: $1.1) }
    }
    static func specification(_ family: ModelFamily, _ random: [Int: CoefficientDistribution], constant: CoefficientDistribution? = nil,
                              hasPanel: Bool = true, draws: Int = 200) -> ModelSpecification {
        var spec = ModelSpecification(family: family, outcome: 0, event: "Yes", order: ["a", "b", "c"], predictors: [.init(column: 1), .init(column: 2, reference: "No")])
        spec.effects = .randomParameters
        spec.randomCoefficients = random
        spec.randomConstant = constant
        spec.panel = hasPanel ? 3 : nil
        spec.draws = draws
        return spec
    }

    @Test(arguments: [ModelFamily.logit, .poisson, .orderedLogit, .weibull])
    func methodsAgreeAndTestsAreSensible(family: ModelFamily) throws {
        let spread = family == .poisson ? 0.6 : 1.5
        let columns = Self.data(family, spread: spread), spec = Self.specification(family, [1: .normal])
        let fit = try FittedModel(spec, columns: columns), other = try FittedModel(spec, columns: columns, method: .bfgs)
        #expect(abs(fit.logLikelihood - other.logLikelihood) < 1e-8)
        #expect(zip(fit.parameters, other.parameters).allSatisfy { abs($0 - $1) < 1e-6 })
        let random = try #require(fit.randomCoefficients.first)
        #expect(abs(random.deviation - spread) < 0.4 && abs(random.mean - 0.6) < 0.3)
        // The only random coefficient, so both compare with the ordinary model.
        let test = try #require(fit.slopeTests[1]), ordinary = try FittedModel({ var s = spec; s.effects = .none; return s }(), columns: columns)
        #expect(abs(test.statistic - 2 * (fit.logLikelihood - ordinary.logLikelihood)) < 1e-9)
        #expect(test.pValue < 0.01 && fit.extraTest?.statistic == test.statistic)
        #expect(fit.diagnostics.allSatisfy { $0.test.statistic > 0 } && fit.diagnostics[0].test.df == 2 && fit.diagnostics[1].test.df == 1)
        // With 500 draws a few units of the Poisson and Weibull data rest on few of them, which the app says.
        #expect(fit.warnings.allSatisfy { if case .fewDraws = $0 { true } else { false } })
        // Averages of the probabilities add up.
        if family == .orderedLogit { #expect((0..<1200).allSatisfy { i in abs(fit.categoryProbabilities.reduce(0) { $0 + $1[i] } - 1) < 1e-12 }) }
        let check = try StabilityCheck(fit)
        #expect(check.draws == (200, 400) && check.largest < 1 && check.changes.count == fit.coefficients.count + fit.extraParameters.count)
    }

    /// The delta method of every average, against a numerical derivative through the parameters.
    @Test(arguments: [ModelFamily.logit, .poisson, .orderedLogit, .weibull])
    func gradientsOfAverages(family: ModelFamily) throws {
        let columns = Self.data(family, rows: 240), spec = Self.specification(family, [1: .normal, 2: .negativeLognormal], hasPanel: false)
        let design = try Design(spec, columns: columns), structure = try #require(design.randomParameters)
        let source = HaltonDraws(structure, units: design.unitCount)
        let p: [Double] = switch family {
        case .orderedLogit: [0.6, -0.7, -0.5, 0.8, -0.3, -0.6]
        case .weibull: [0.2, 0.6, -0.7, 0.4, -0.3, -0.6]
        default: [0.2, 0.6, -0.7, -0.3, -0.6]
        }
        // With a covariance matrix that has a single 1 on the diagonal, the standard error is the size of one derivative.
        func averages(_ p: [Double]) -> DrawAverages { DrawAverages(design, family, structure, p, source) }
        func values(_ p: [Double], _ v: Matrix) throws -> [(value: Double, error: Double)] {
            let z = Distributions.normalQuantile(0.975)
            let effects = family == .weibull ? [] : try averages(p).marginalEffects(design, v) { false }.map { ($0.value, $0.standardError) }
            let at = try averages(p).predict([1, 0.4, 1], offset: 0, v, design)
            if family == .orderedLogit { return effects + at.categories.map { ($0.value, ($0.upper - $0.value) / z) } }
            let link = family == .logit
            return effects + [(link ? log(at.value / (1 - at.value)) : log(at.value),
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

    /// With normal coefficients and a panel this is the model of section 3 with independent effects, whose integral is exact.
    @Test(arguments: [ModelFamily.logit, .weibull, .orderedLogit])
    func approachesTheExactIntegral(family: ModelFamily) throws {
        let isDuration = family == .weibull  // a duration says more about its unit, so it needs smaller differences
        let columns = Self.data(family, rows: 600, spread: isDuration ? 0.5 : 1.2, level: isDuration ? 0.4 : 0.8)
        var spec = Self.specification(family, [1: .normal], constant: .normal)
        let own = try FittedModel(spec, columns: columns)
        var slopes = spec
        slopes.effects = .mixed
        slopes.group = 3
        slopes.randomSlopes = [1]
        slopes.correlatesRandomEffects = false
        let exact = try FittedModel(slopes, columns: columns)
        spec.draws = 5000
        let more = try FittedModel(spec, columns: columns)
        #expect(abs(own.logLikelihood - exact.logLikelihood) < 0.5)
        #expect(abs(more.logLikelihood - exact.logLikelihood) < 0.06)
        for (a, b) in zip(more.coefficients, exact.coefficients) {
            #expect(abs(a.value - b.value) < 0.03 * b.standardError && abs(a.standardError / b.standardError - 1) < 0.02)
        }
        #expect(abs(more.randomCoefficients[1].deviation - exact.randomSlopes[0].deviation) < 0.01)
    }

    @Test func panelNeedsRepeatedValues() {
        var columns = Self.data(.poisson, rows: 300)
        columns[3] = DataColumn(id: 3, name: "id", cells: (0..<300).map { .number(Double($0)) })
        #expect(throws: ModelError.unsuitableGroup("id")) { try FittedModel(Self.specification(.poisson, [1: .normal]), columns: columns) }
    }

    /// The likelihood of a large unit in which everything, or nothing, happened is far below the smallest number.
    @Test func extremeUnits() {
        let rows = 6000, x = Matrix(columns: [[Double](repeating: 1, count: rows), (0..<rows).map { sin(Double($0)) }])
        let y = (0..<rows).map { $0 < 2500 ? 1.0 : $0 < 5000 ? 0 : Double($0 % 2) }
        let members = [Array(0..<2500), Array(2500..<5000), Array(5000..<rows)]
        let structure = RandomParameterStructure(entries: [.init(column: 0, distribution: .normal, position: 0)], draws: 200)
        let model = SimulatedLikelihood(x: x, z: Matrix(columns: [x.column(0)]), places: [0], structure, offset: nil, rows: BinaryRows(y: y, link: .probit),
                                        members: members, source: HaltonDraws(structure, units: 3), draws: 200)
        for p in [[0.0, 0, 0], [3, 0.5, -5], [-20, 1, 2]] {
            let gradient = model.gradient(at: p)
            #expect(model.value(at: p) < -700 && model.value(at: p).isFinite && gradient.allSatisfy(\.isFinite))
            for (a, b) in zip(gradient, NumericalDerivatives.gradient(at: p, value: model.value)) { #expect(abs(a - b) < 1e-5 * max(1, abs(a))) }
        }
    }

    @Test func canBeStopped() {
        let start = Date.now
        #expect(throws: CancellationError.self) {
            try FittedModel(Self.specification(.logit, [1: .normal]), columns: Self.data(.logit), isCancelled: { Date.now > start + 0.05 })
        }
    }

    /// The sums are added in a fixed order, so repeated runs on many threads give the same bits.
    @Test func repeatedRunsAreIdentical() throws {
        let columns = Self.data(.logit), spec = Self.specification(.logit, [1: .triangular], hasPanel: true)
        let fits = try (0..<3).map { _ in try FittedModel(spec, columns: columns) }
        #expect(fits.allSatisfy { $0.parameters == fits[0].parameters && $0.logLikelihood == fits[0].logLikelihood })
    }

    /// Uneven counts under a Poisson model rest on a few draws each, which gives false peaks. The search must notice.
    @Test func falsePeaksAreReported() throws {
        let table = try TextTable.read(contentsOf: dataFolder.appending(path: "routes.csv"))
        func fit(_ family: ModelFamily) throws -> FittedModel {
            var spec = ModelSpecification(family: family, outcome: table["crashes"]!.id, exposure: table["length_km"]!.id,
                                          predictors: [.init(column: table["curvature"]!.id), .init(column: table["median"]!.id, reference: "No")])
            spec.effects = .randomParameters
            spec.randomConstant = .normal
            spec.randomCoefficients = [table["curvature"]!.id: .normal]
            spec.panel = table["route"]!.id
            return try FittedModel(spec, columns: table.columns)
        }
        #expect(try fit(.poisson).warnings.contains(.severalPeaks))
        #expect(try !fit(.negativeBinomial).warnings.contains(.severalPeaks))
    }

    /// With 500 draws a few routes rest on less than 15 of them, and the standard error comes out too small. More draws agree with exact integration.
    @Test func fewDrawsAreReported() throws {
        let table = try TextTable.read(contentsOf: dataFolder.appending(path: "routes.csv")), curvature = table["curvature"]!.id
        func fit(_ draws: Int?) throws -> FittedModel {
            var spec = ModelSpecification(family: .weibull, outcome: table["clearance_min"]!.id, event: "Yes", status: table["cleared"]!.id,
                                          predictors: [.init(column: curvature), .init(column: table["median"]!.id, reference: "No")])
            if let draws {
                (spec.effects, spec.randomConstant, spec.randomCoefficients, spec.panel, spec.draws) = (.randomParameters, .normal, [curvature: .normal], table["route"]!.id, draws)
            } else {
                (spec.effects, spec.randomSlopes, spec.correlatesRandomEffects, spec.group) = (.mixed, [curvature], false, table["route"]!.id)
            }
            return try FittedModel(spec, columns: table.columns)
        }
        func constant(_ fit: FittedModel) -> ExtraParameter { fit.extraParameters.first { $0.kind == .groupDeviation || $0.kind == .coefficientDeviation("constant") || $0.kind == .coefficientDeviation("Constant") }! }
        let few = try fit(500), many = try fit(5000), exact = try fit(nil)
        #expect(few.warnings == [.fewDraws(units: 3, fewest: 7)])
        #expect(many.warnings.isEmpty)
        #expect(constant(few).standardError < 0.85 * constant(exact).standardError)
        #expect(abs(constant(many).standardError / constant(exact).standardError - 1) < 0.05)
        #expect(abs(constant(many).value - constant(exact).value) < 0.1 * constant(exact).standardError)
    }

    // MARK: Limits

    /// Without any variation, the best standard deviation is exactly zero in about half of all data sets.
    @Test func noVariation() throws {
        var zeros = 0
        for seed in 1...10 {
            do {
                let fit = try FittedModel(Self.specification(.logit, [1: .normal]), columns: Self.data(.logit, spread: 0, seed: seed))
                #expect(fit.slopeTests[1]!.pValue > 0.001)
            } catch ModelError.randomParametersAreFixed(["x"], useInstead: .logit) { zeros += 1 }
        }
        #expect((2...8).contains(zeros))
    }

    @Test func wrongSign() {
        #expect(throws: ModelError.lognormalSignDoesNotFit(["x"])) {
            try FittedModel(Self.specification(.logit, [1: .negativeLognormal]), columns: Self.data(.logit, spread: 0.1))
        }
    }

    @Test func inseparable() throws {
        let columns = Self.data(.logit)
        #expect(throws: ModelError.inseparableRandomParameters(["constant"])) {
            try FittedModel(Self.specification(.probit, [:], constant: .normal, hasPanel: false), columns: columns)
        }
        // Coded −1 and 1, the variable has the same square in every row.
        var coded = columns
        coded[1] = DataColumn(id: 1, name: "x", cells: columns[1].numbers!.map { .number($0! > 0 ? 1 : -1) })
        var spec = Self.specification(.probit, [1: .normal], hasPanel: false)
        if coded[1].kind != .numeric { spec.predictors[0].reference = coded[1].levels[0] } else {
            #expect(throws: ModelError.inseparableRandomParameters(["x"])) { try FittedModel(spec, columns: coded) }
        }
        _ = try Design(Self.specification(.probit, [:], constant: .normal), columns: columns)
    }

    @Test func choicesAreChecked() {
        let columns = Self.data(.logit)
        #expect(throws: ModelError.needsRandomParameter) { try FittedModel(Self.specification(.logit, [:]), columns: columns) }
        var spec = Self.specification(.logit, [1: .normal])
        spec.panel = 0
        #expect(throws: ModelError.usedTwice("y")) { try FittedModel(spec, columns: columns) }
        spec.family = .cox
        #expect(throws: ModelError.unsupportedEffects) { try FittedModel(spec, columns: columns) }
    }

    /// A lognormal coefficient has no average count above zero, but its likelihood and limits are fine.
    @Test func lognormal() throws {
        let columns = Self.data(.poisson, spread: 0.2), fit = try FittedModel(Self.specification(.poisson, [1: .lognormal]), columns: columns)
        let c = try #require(fit.randomCoefficients.first), shown = fit.coefficients[1]
        #expect(c.mean > 0 && c.sharePositive == 1 && shown.value == c.mean && shown.pValue.isNaN && shown.lower > 0)
        #expect(fit.warnings.contains(.noExpectedCount("x")) && fit.marginalEffects.isEmpty && fit.fitted.isEmpty)
        #expect(throws: ModelError.noExpectedCount("x")) { try fit.predict([1: .number(0.5), 2: .level("No")]) }
        #expect(fit.diagnostics[0].test.reference == .unknown && fit.diagnostics[0].test.pValue.isNaN && fit.slopeTests[1] != nil)
        #expect(abs(fit.countShares(upTo: 60).reduce(0, +) - 1) < 1e-3)
    }
}
