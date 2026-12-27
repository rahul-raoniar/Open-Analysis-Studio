import Foundation
import OASCore
import OASData
import Testing
@testable import OASModels

/// Docs/Maths.md, section 3: a random intercept and slopes. The comparison with R and Python is in ReferenceTests.
@Suite struct RandomSlopesTests {
    private static let n = 60
    private static let x = Matrix(columns: [
        [Double](repeating: 1, count: n), (0..<n).map { sin(Double($0) * 1.7) }, (0..<n).map { Double($0 * 7 % 5) - 2 },
    ])
    private static let slopes = Matrix(columns: [x.column(1), x.column(2)])
    /// Seven groups of different size, the first with a single row.
    private static let groups = (0..<n).map { i in [0, 1, 5, 12, 21, 33, 45].lastIndex { $0 <= i }! }
    private static let counts = (0..<n).map { Double($0 * $0 % 7) }
    private static let times = (0..<n).map { exp(1.5 + 0.8 * sin(Double($0 * $0)) + 0.5 * cos(Double(groups[$0]) * 2)) }
    private static let events = (0..<n).map { $0 % 4 == 0 ? 0.0 : 1 }
    private let backend = LinearAlgebra.defaultBackend

    static let all: [ModelFamily] = [.logit, .probit] + RandomInterceptRowTests.all

    private func make<Rows: RowLikelihood>(_ rows: Rows, _ x: Matrix, random columns: [Int], isCorrelated: Bool = true) -> RandomSlopesLikelihood<Rows> {
        RandomSlopesLikelihood(x: x, z: Matrix(columns: columns.map(Self.x.column)), isCorrelated: isCorrelated, offset: nil,
                               rows: rows, groups: Self.groups, count: 7, backend: backend)
    }

    /// The likelihood of a family on the data above, and a point without the parameters of Γ.
    private func model(_ family: ModelFamily, random columns: [Int], isCorrelated: Bool = true) -> (any GroupedObjective, [Double]) {
        func model(_ rows: some RowLikelihood, _ point: [Double], _ x: Matrix = Self.x) -> (any GroupedObjective, [Double]) {
            (make(rows, x, random: columns, isCorrelated: isCorrelated), point)
        }
        switch family {
        case .logit, .probit: return model(BinaryRows(y: Self.counts.map { $0 > 2 ? 1 : 0 }, link: BinaryLink(family)!), [0.2, 0.5, -0.3])
        case .poisson: return model(PoissonRows(Self.counts), [0.8, 0.2, 0.1])
        case .negativeBinomial: return model(NegativeBinomialRows(Self.counts), [0.8, 0.2, 0.1, -0.4])
        case .poissonLindley: return model(PoissonLindleyRows(Self.counts), [0.8, 0.2, 0.1])
        case .orderedLogit, .orderedProbit:
            return model(OrderedRows(y: Self.counts.map { min($0, 3) }, categoryCount: 4, link: BinaryLink(family)!, reachesTails: true),
                         [0.3, -0.1, -0.8, 0.1, 1.2], Self.slopes)
        default:
            let distribution = DurationDistribution(family)!
            return model(DurationRows(distribution, Self.times, events: Self.events), [1.4, 0.2, 0.1] + (distribution.hasShape ? [0.3] : []))
        }
    }

    private func check(_ objective: any Objective, at p: [Double], _ note: String = "") {
        let gradient = objective.gradient(at: p)
        for (a, b) in zip(gradient, NumericalDerivatives.gradient(at: p, value: objective.value)) {
            #expect(abs(a - b) < 1e-5 * max(1, abs(a)), "\(note)")
        }
        let exact = objective.hessian(at: p), numeric = NumericalDerivatives.hessian(at: p, gradient: objective.gradient)
        for (a, b) in zip(exact.storage, numeric.storage) { #expect(abs(a - b) < 2e-6 * max(1, abs(a)), "\(note)") }
    }

    // MARK: Likelihood

    @Test(arguments: all)
    func derivatives(family: ModelFamily) {
        for (columns, isCorrelated, tail) in [([0, 1], true, [-0.3, 0.4, -0.9]), ([0, 2], false, [0.2, -1]), ([1], true, [0.1])] {
            let (likelihood, point) = model(family, random: columns, isCorrelated: isCorrelated)
            check(likelihood, at: point + tail, "\(columns)")
        }
    }

    @Test func derivativesOfThreeEffects() {
        let (likelihood, point) = model(.logit, random: [0, 1, 2])
        check(likelihood, at: point + [-0.3, 0.4, -0.9, -0.2, 0.1, -1.2])
        let (independent, start) = model(.poisson, random: [0, 1, 2], isCorrelated: false)
        check(independent, at: start + [-0.5, -0.9, -1.5])
    }

    /// With a random intercept alone this is the engine of sections 1 and 2.
    @Test(arguments: all, [0.05, 0.8, 3])
    func oneEffectIsTheRandomIntercept(family: ModelFamily, sigma: Double) {
        let (likelihood, point) = model(family, random: [0]), p = point + [log(sigma)]
        func old(_ rows: some RowLikelihood, _ x: Matrix = Self.x) -> any GroupedObjective {
            RandomInterceptLikelihood(x: x, offset: nil, rows: rows, groups: Self.groups, count: 7, backend: backend)
        }
        let other: any GroupedObjective = switch family {
        case .logit, .probit: old(BinaryRows(y: Self.counts.map { $0 > 2 ? 1 : 0 }, link: BinaryLink(family)!))
        case .poisson: old(PoissonRows(Self.counts))
        case .negativeBinomial: old(NegativeBinomialRows(Self.counts))
        case .poissonLindley: old(PoissonLindleyRows(Self.counts))
        case .orderedLogit, .orderedProbit: old(OrderedRows(y: Self.counts.map { min($0, 3) }, categoryCount: 4, link: BinaryLink(family)!, reachesTails: true), Self.slopes)
        default: old(DurationRows(DurationDistribution(family)!, Self.times, events: Self.events))
        }
        #expect(abs(likelihood.value(at: p) - other.value(at: p)) < 1e-8)
        #expect(zip(likelihood.gradient(at: p), other.gradient(at: p)).allSatisfy { abs($0 - $1) < 1e-7 })
        #expect(zip(likelihood.hessian(at: p).storage, other.hessian(at: p).storage).allSatisfy { abs($0 - $1) < 1e-6 })
        #expect(zip(likelihood.effects(at: p), other.effects(at: p)).allSatisfy { abs($0[0] - $1[0]) < 1e-8 })
        #expect(abs(likelihood.slopeAtZero(point) - other.slopeAtZero(point)) < 1e-9)
    }

    /// Plain sums over a very fine grid, for groups of every size and outcome.
    @Test(arguments: [0.05, 1, 5])
    func bruteForce(scale: Double) {
        for (n, ones) in [(1, 1), (6, 6), (40, 11), (150, 150)] {
            let y = (0..<n).map { $0 < ones ? 1.0 : 0 }, slope = (0..<n).map { cos(Double($0) * 2.1) }
            let ones = [Double](repeating: 1, count: n), x = Matrix(columns: [ones]), factor = [[0.8 * scale, 0], [-0.5 * scale, 0.6 * scale]]
            let model = RandomSlopesLikelihood(x: x, z: Matrix(columns: [ones, slope]), isCorrelated: true, offset: nil,
                                               rows: BinaryRows(y: y, link: .logit), groups: y.map { _ in 0 }, count: 1, backend: backend)
            let step = 0.025, width = 400
            var logs: [Double] = []
            for a in -width...width {
                for b in -width...width {
                    let v = Double(a) * step, w = Double(b) * step
                    logs.append(slope.indices.reduce(-0.5 * (v * v + w * w)) {
                        let shift = factor[0][0] * v + slope[$1] * (factor[1][0] * v + factor[1][1] * w)
                        return $0 + BinaryLink.logit.logLikelihood(0.3 + shift, y: y[$1])
                    })
                }
            }
            let top = logs.max()!, exact = top + log(logs.reduce(0) { $0 + exp($1 - top) } * step * step / (2 * Double.pi))
            #expect(abs(model.value(at: [0.3] + model.covariance.parameters(factor)) - exact) < 1e-7, "\(n) \(ones.count) \(scale)")
        }
    }

    /// Without censoring the log-normal model is a linear mixed model for the logarithm: each group's
    /// logarithms are normal with covariance ZΣZ′ + I/p².
    @Test(arguments: [[0, 1], [0, 1, 2]])
    func logNormalClosedForm(columns: [Int]) throws {
        let ended = [Double](repeating: 1, count: Self.n), b = [1.4, 0.2, 0.1], shape = 1.6
        let model = make(DurationRows(.logNormal, Self.times, events: ended), Self.x, random: columns)
        let tail = Array([-0.3, 0.4, -0.9, -0.2, 0.1, -1.2].prefix(columns.count * (columns.count + 1) / 2))
        let sigma = RandomCovariance.product(model.covariance.factor(tail))
        var exact = -Self.times.reduce(0) { $0 + log($1) }
        for g in 0..<7 {
            let own = Self.groups.indices.filter { Self.groups[$0] == g }
            let e = own.map { i in log(Self.times[i]) - (0..<3).reduce(0) { $0 + b[$1] * Self.x[i, $1] } }
            var v = Matrix(rows: own.count, columns: own.count)
            for (r, i) in own.enumerated() {
                for (c, j) in own.enumerated() {
                    v[r, c] = r == c ? 1 / (shape * shape) : 0
                    for (k, a) in columns.enumerated() { for (l, d) in columns.enumerated() { v[r, c] += Self.x[i, a] * sigma[k][l] * Self.x[j, d] } }
                }
            }
            let l = try #require(backend.cholesky(v))
            let u = backend.solveTriangular(l, lower: true, transpose: false, Matrix(vector: e)).storage
            exact -= l.diagonal.reduce(0) { $0 + log($1) } + 0.5 * u.reduce(0) { $0 + $1 * $1 } + Double(own.count) / 2 * log(2 * Double.pi)
        }
        #expect(abs(model.value(at: b + [log(shape)] + tail) - exact) < 1e-8)
    }

    /// A small Σ changes the likelihood by tr(ΣT)/2; (54).
    @Test(arguments: all)
    func approachesTheOrdinaryModel(family: ModelFamily) {
        let (likelihood, point) = model(family, random: [1]), zero = likelihood.value(at: point + [-.infinity])
        let gain = (likelihood.value(at: point + [log(1e-3)]) - zero) / 1e-6, slope = likelihood.slopeAtZero(point)
        #expect(abs(gain - slope / 2) < 2e-3 * max(1, abs(slope)))
        #expect(!likelihood.hessian(at: point + [-.infinity]).storage.contains { !$0.isFinite })
    }

    @Test func covarianceParameters() {
        let covariance = RandomCovariance(size: 3, isCorrelated: true), p = [-0.3, 0.4, -0.9, -0.2, 0.1, -1.2]
        let factor = covariance.factor(p), back = covariance.parameters(covariance: RandomCovariance.product(factor))
        #expect(zip(p, back).allSatisfy { abs($0 - $1) < 1e-10 })
        #expect(RandomCovariance(size: 3, isCorrelated: false).entries.map(\.row) == [0, 1, 2])
        // An effect without variance.
        #expect(covariance.parameters(covariance: [[1, 0, 0], [0, 0, 0], [0, 0, 4]]) == [0, 0, -.infinity, 0, 0, log(2)])
    }

    /// The search can try any Γ, and must get an answer.
    @Test func hugeDeviationsEnd() {
        let (likelihood, point) = model(.logit, random: [0, 1])
        for sigma in [1e3, 1e8, .infinity] {
            let start = Date()
            _ = likelihood.value(at: point + [log(sigma), 0, log(sigma)])
            #expect(Date().timeIntervalSince(start) < 20)
        }
    }

    // MARK: Whole models

    /// 480 rows in 24 groups whose level and whose effect of x clearly differ, with an outcome for every family.
    /// Column 0 is the outcome, 1 is x, 2 a variable with three categories, 3 the group, 4 constant within groups.
    private func table(_ family: ModelFamily, shift: Double = 0, spread: Double = 1) -> [DataColumn] {
        let n = 480
        func noise(_ i: Int) -> Double { let u = sin(Double(i) * 12.9898 + 4.1) * 43758.5453; return min(max(u - u.rounded(.down), 1e-9), 1 - 1e-9) }
        let index = (0..<n).map { i -> Double in
            let g = i % 24, level = Distributions.normalQuantile(noise(1000 + g)), tilt = Distributions.normalQuantile(noise(2000 + g))
            let x = 2 * noise(3000 + i) - 1
            return 0.3 + spread * 0.8 * level + (0.6 + spread * 0.9 * tilt) * x
        }
        let outcome: [Cell] = (0..<n).map { i in
            let u = noise(5000 + i), v = noise(9000 + i)
            if family.isBinary { return .text(log(u / (1 - u)) < index[i] ? "Yes" : "No") }
            if family.isOrdered { return .text("L\([-0.8, 0.5, 1.6].count { index[i] + log(u / (1 - u)) > $0 })") }
            if family.isCount { return .number((exp(index[i]) * -log(u) * (0.5 + v)).rounded()) }
            return .number(exp(index[i] + 0.6 * log(-log(u))))
        }
        var x = DataColumn(id: 1, name: "x", cells: (0..<n).map { .number(2 * noise(3000 + $0) - 1 + shift) })
        x.setKind(.numeric)
        return [DataColumn(id: 0, name: "y", cells: outcome), x,
                DataColumn(id: 2, name: "c", cells: (0..<n).map { .text(["a", "b", "c"][Int(3 * noise(7000 + $0))]) }),
                DataColumn(id: 3, name: "g", cells: (0..<n).map { .text("g\($0 % 24)") }),
                DataColumn(id: 4, name: "w", cells: (0..<n).map { .text($0 % 2 == 0 ? "No" : "Yes") })]
    }

    private func fit(_ family: ModelFamily, _ columns: [DataColumn], method: Optimizer.Method = .newtonRaphson,
                     backend: any LinearAlgebraBackend = LinearAlgebra.defaultBackend,
                     change: (inout ModelSpecification) -> Void = { _ in }) throws -> FittedModel {
        var spec = ModelSpecification(family: family, outcome: 0, event: "Yes", order: (0...3).map { "L\($0)" }, group: 3,
                                      predictors: [.init(column: 1), .init(column: 2, reference: "a")])
        spec.effects = .mixed
        spec.randomSlopes = [1]
        change(&spec)
        return try FittedModel(spec, columns: columns, backend: backend, method: method)
    }

    @Test(arguments: all)
    func resultsAreComplete(family: ModelFamily) throws {
        let data = table(family), model = try fit(family, data), simple = try fit(family, data) { $0.randomSlopes = [] }
        #expect(model.parameterCount == simple.parameterCount + 2)
        #expect(model.logLikelihood > simple.logLikelihood)
        #expect(model.extraParameters.map(\.kind).suffix(3) == [.groupDeviation, .slopeDeviation("x"), .correlation("", "x")])
        #expect(model.extraParameters.allSatisfy { $0.lower < $0.value && $0.value < $0.upper && $0.standardError > 0 })
        #expect(model.intraclassCorrelation == nil && model.design.groupsWithVariation == [1: 24])
        let slope = try #require(model.randomSlopes.first)
        #expect(model.randomSlopes.count == 1 && slope.groups.count == 24 && model.groupEffects.count == 24)
        #expect(slope.mean == model.coefficients.first { $0.variable == "x" }?.value)
        // One random effect against two: a mixture of one and two degrees of freedom.
        let test = try #require(model.slopeTests[1])
        #expect(test.reference == .mixture && test.df == 2)
        #expect(abs(test.statistic - 2 * (model.logLikelihood - simple.logLikelihood)) < 1e-6)
        // All random effects: two variances and a covariance.
        #expect(model.extraTest?.reference == .upperBound && model.extraTest?.df == 3)
        // x goes with its coefficient, its variance and the covariance; c only with its two coefficients.
        #expect(model.diagnostics.map(\.test.df) == [3, 2])
        #expect(model.diagnostics.map(\.test.reference) == [.mixture, .usual])
        let bfgs = try fit(family, data, method: .bfgs, backend: PureSwiftBackend())
        #expect(abs(bfgs.logLikelihood - model.logLikelihood) < 1e-7)
        #expect(zip(bfgs.coefficients, model.coefficients).allSatisfy { abs($0.value - $1.value) < 1e-6 && abs($0.standardError - $1.standardError) < 1e-6 })
    }

    /// Equation 56: with correlated effects, moving the zero of x changes only the constant and the random intercept.
    @Test func correlatedFitDoesNotDependOnTheZero() throws {
        let a = try fit(.logit, table(.logit)), b = try fit(.logit, table(.logit, shift: 3))
        #expect(abs(a.logLikelihood - b.logLikelihood) < 1e-7)
        #expect(abs(a.coefficients[1].value - b.coefficients[1].value) < 1e-6)
        #expect(abs(a.randomSlopes[0].deviation - b.randomSlopes[0].deviation) < 1e-6)
        #expect(abs(a.extraParameters[0].value - b.extraParameters[0].value) > 0.1)
        #expect(zip(a.marginalEffects, b.marginalEffects).allSatisfy { abs($0.value - $1.value) < 1e-6 })
        let c = try fit(.logit, table(.logit)) { $0.correlatesRandomEffects = false }
        let d = try fit(.logit, table(.logit, shift: 3)) { $0.correlatesRandomEffects = false }
        #expect(abs(c.logLikelihood - d.logLikelihood) > 0.01)
    }

    @Test func refusals() {
        let data = table(.logit)
        #expect(throws: ModelError.needsRandomEffect) { try fit(.logit, data) { $0.randomSlopes = []; $0.hasRandomIntercept = false } }
        #expect(throws: ModelError.tooManyRandomEffects(4)) { try fit(.logit, data) { $0.randomSlopes = [1, 2] } }
        func withConstant(_ spec: inout ModelSpecification) {
            spec.predictors.append(.init(column: 4, reference: "No"))
            spec.randomSlopes = [4]
        }
        #expect(throws: ModelError.inseparableSlope("w")) { try fit(.logit, data) { withConstant(&$0) } }
        // No differences at all, and slopes that do not differ.
        #expect {
            try fit(.logit, table(.logit, spread: 0))
        } throws: { error in
            switch error as? ModelError {
            case .noGroupVariation, .randomEffectsAreZero, .randomEffectsOverlap: true
            default: false
            }
        }
    }

    @Test func slopeWithoutIntercept() throws {
        let model = try fit(.poisson, table(.poisson)) { $0.hasRandomIntercept = false }
        #expect(model.groupEffects.isEmpty && model.randomSlopes.count == 1)
        #expect(model.extraParameters.map(\.kind) == [.slopeDeviation("x")])
        #expect(model.extraTest?.reference == .mixture && model.extraTest?.df == 1)
    }

    /// Comparisons pass the random slopes on to every model.
    @Test func comparisonKeepsSlopes() {
        var spec = ModelSpecification(family: .poisson, outcome: 0, group: 3, predictors: [.init(column: 1)])
        spec.effects = .mixed
        spec.randomSlopes = [1]
        spec.correlatesRandomEffects = false
        for one in ModelComparison.specifications(spec, families: [.poisson, .negativeBinomial]) {
            #expect(one.randomSlopes == [1] && !one.correlatesRandomEffects && one.effects == .mixed && one.group == 3)
        }
    }
}
