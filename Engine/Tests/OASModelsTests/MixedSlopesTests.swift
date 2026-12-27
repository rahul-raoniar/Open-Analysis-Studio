import Foundation
import OASCore
import OASData
import Testing
@testable import OASModels

/// Docs/Maths.md, section 4: linear regression with random slopes. The comparison with R and Python is in ReferenceTests.
@Suite struct MixedSlopesTests {
    private static let n = 60
    /// The last variable does not vary within the first four groups.
    private static let x = Matrix(columns: [
        [Double](repeating: 1, count: n), (0..<n).map { sin(Double($0) * 1.7) }, (0..<n).map { $0 < 21 ? 1 : Double($0 * 7 % 5) - 2 },
    ])
    /// Seven groups of different size, the first with a single row.
    private static let groups = (0..<n).map { i in [0, 1, 5, 12, 21, 33, 45].lastIndex { $0 <= i }! }
    private static let y = (0..<n).map { (i: Int) -> Double in
        let group = cos(Double(groups[i]) * 2), row = 1 + sin(Double(i) * 1.7)
        return 0.4 * sin(Double(i * i)) + 0.6 * group * row
    }
    private let backend = LinearAlgebra.defaultBackend
    static let structures: [([Int], Bool, [Double])] = [
        ([0], true, [-0.2]), ([1], true, [0.1]), ([0, 1], true, [-0.3, 0.4, -0.9]), ([0, 2], false, [0.2, -1]),
        ([0, 1, 2], true, [-0.3, 0.4, -0.9, -0.2, 0.1, -1.2]), ([0, 1, 2], false, [-0.5, 0.9, -1.5]),
    ]

    private func model(_ columns: [Int], _ isCorrelated: Bool) -> MixedSlopesLikelihood {
        MixedSlopesLikelihood(x: Self.x, z: Matrix(columns: columns.map(Self.x.column)), isCorrelated: isCorrelated,
                              y: Self.y, groups: Self.groups, count: 7)
    }

    // MARK: Likelihood

    /// Equation 67, from the covariance matrix of each group's rows.
    @Test(arguments: structures)
    func likelihood(columns: [Int], isCorrelated: Bool, tail: [Double]) throws {
        let model = model(columns, isCorrelated), b = [0.1, 0.2, -0.1], logError = -0.4
        let covariance = RandomCovariance(size: columns.count, isCorrelated: isCorrelated)
        let absolute = MixedSlopesLikelihood.absolute(b + [logError] + tail, covariance).parameters
        let sigma = RandomCovariance.product(covariance.factor(absolute.dropFirst(4)))
        var exact = 0.0
        for g in 0..<7 {
            let own = Self.groups.indices.filter { Self.groups[$0] == g }
            let e = own.map { i in Self.y[i] - (0..<3).reduce(0) { $0 + b[$1] * Self.x[i, $1] } }
            var v = Matrix(rows: own.count, columns: own.count)
            for (r, i) in own.enumerated() {
                for (c, j) in own.enumerated() {
                    v[r, c] = r == c ? exp(2 * logError) : 0
                    for (k, a) in columns.enumerated() { for (l, d) in columns.enumerated() { v[r, c] += Self.x[i, a] * sigma[k][l] * Self.x[j, d] } }
                }
            }
            let l = try #require(backend.cholesky(v))
            let u = backend.solveTriangular(l, lower: true, transpose: false, Matrix(vector: e)).storage
            let squares: Double = u.reduce(0) { $0 + $1 * $1 }, logs: Double = own.indices.reduce(0) { $0 + log(l[$1, $1]) }
            exact -= 0.5 * (Double(own.count) * log(2 * Double.pi) + squares) + logs
        }
        #expect(abs(model.value(at: b + [logError] + tail) - exact) < 1e-10)
    }

    @Test(arguments: structures)
    func derivatives(columns: [Int], isCorrelated: Bool, tail: [Double]) {
        let model = model(columns, isCorrelated), p = [0.1, 0.2, -0.1, -0.4] + tail
        for (a, b) in zip(model.gradient(at: p), NumericalDerivatives.gradient(at: p, value: model.value)) {
            #expect(abs(a - b) < 1e-5 * max(1, abs(a)))
        }
        let numeric = NumericalDerivatives.hessian(at: p, gradient: model.gradient)
        for (a, b) in zip(model.hessian(at: p).storage, numeric.storage) { #expect(abs(a - b) < 2e-6 * max(1, abs(a))) }
        // Entries of Δ that are exactly zero must work too.
        #expect(!model.hessian(at: Array(p.dropLast()) + [-.infinity]).storage.contains { !$0.isFinite })
    }

    /// With a random intercept alone this is the model the app already had.
    @Test func oneEffectIsTheRandomIntercept() {
        let new = model([0], true), old = MixedLikelihood(Self.x, Self.y, groups: Self.groups, count: 7), b = [0.1, 0.2, -0.1]
        for logRatio in [-3, 0, 2.0] {
            #expect(abs(new.value(at: b + [-0.4, logRatio]) - old.value(at: b + [logRatio - 0.4, -0.4])) < 1e-10)
        }
    }

    /// Equation 76 gives the best b and σₑ for any Δ.
    @Test(arguments: structures)
    func closedForm(columns: [Int], isCorrelated: Bool, tail: [Double]) throws {
        let model = model(columns, isCorrelated), best = try #require(model.best(entries: tail, backend: backend))
        #expect(model.gradient(at: best + tail).prefix(4).allSatisfy { abs($0) < 1e-9 })
    }

    @Test func parametersOfGamma() {
        let covariance = RandomCovariance(size: 3, isCorrelated: true), p = [0.1, 0.7, -0.3, 0.4, -0.9, -0.2, 0.1, -1.2]
        let (absolute, jacobian) = MixedSlopesLikelihood.absolute(p, covariance)
        #expect(zip(p, MixedSlopesLikelihood.relative(absolute, covariance)).allSatisfy { abs($0 - $1) < 1e-14 })
        for i in p.indices {
            let numeric = NumericalDerivatives.gradient(at: p) { MixedSlopesLikelihood.absolute($0, covariance).parameters[i] }
            for j in p.indices { #expect(abs(jacobian[i, j] - numeric[j]) < 1e-7) }
        }
    }

    // MARK: Whole models

    /// 20 rows in each of 24 groups whose level and effect of x differ. Column 0 is the outcome, 1 is x, 2 a variable with three
    /// categories, 3 the group, 4 constant within groups, 5 the exponential of the outcome.
    private func table(shift: Double = 0, spread: Double = 1, error: Double = 0.6, offset: Double = 0, rows: Int = 480) -> [DataColumn] {
        func noise(_ i: Int) -> Double { let u = sin(Double(i) * 12.9898 + 4.1) * 43758.5453; return min(max(u - u.rounded(.down), 1e-9), 1 - 1e-9) }
        func normal(_ i: Int) -> Double { Distributions.normalQuantile(noise(i)) }
        let x = (0..<rows).map { 2 * noise(3000 + $0) - 1 }
        let y = x.indices.map { i -> Double in
            let g = i % 24
            return 0.3 + spread * 0.8 * normal(1000 + g) + (0.6 + spread * 0.9 * normal(2000 + g)) * x[i] + error * normal(5000 + i)
        }
        func numbers(_ id: Int, _ name: String, _ values: [Double]) -> DataColumn {
            var column = DataColumn(id: id, name: name, cells: values.map { .number($0) })
            column.setKind(.numeric)
            return column
        }
        return [numbers(0, "y", y.map { $0 + offset }), numbers(1, "x", x.map { $0 + shift }),
                DataColumn(id: 2, name: "c", cells: x.indices.map { .text(["a", "b", "c"][Int(3 * noise(7000 + $0))]) }),
                DataColumn(id: 3, name: "g", cells: x.indices.map { .text("g\($0 % 24)") }),
                DataColumn(id: 4, name: "w", cells: x.indices.map { .text($0 % 2 == 0 ? "No" : "Yes") }),
                numbers(5, "time", y.map { exp($0) })]
    }

    private func fit(_ columns: [DataColumn], method: Optimizer.Method = .newtonRaphson, backend: any LinearAlgebraBackend = LinearAlgebra.defaultBackend,
                     change: (inout ModelSpecification) -> Void = { _ in }) throws -> FittedModel {
        var spec = ModelSpecification(family: .mixed, outcome: 0, group: 3, predictors: [.init(column: 1), .init(column: 2, reference: "a")])
        spec.randomSlopes = [1]
        change(&spec)
        return try FittedModel(spec, columns: columns, backend: backend, method: method)
    }

    @Test func resultsAreComplete() throws {
        let data = table(), model = try fit(data), simple = try fit(data) { $0.randomSlopes = [] }
        #expect(model.parameterCount == simple.parameterCount + 2)
        #expect(simple.extraParameters.map(\.kind) == [.groupDeviation, .residualDeviation] && simple.randomSlopes.isEmpty)
        #expect(model.extraParameters.map(\.kind) == [.groupDeviation, .slopeDeviation("x"), .correlation("", "x"), .residualDeviation])
        #expect(model.extraParameters.allSatisfy { $0.lower < $0.value && $0.value < $0.upper && $0.standardError > 0 })
        #expect(model.residualStandardError == model.extraParameters.last?.value)
        #expect(simple.intraclassCorrelation != nil && model.intraclassCorrelation == nil && model.marginalEffects.isEmpty)
        #expect(model.groupEffects.count == 24 && model.randomSlopes.first?.groups.count == 24)
        let test = try #require(model.slopeTests[1])
        #expect(test.reference == .mixture && test.df == 2)
        #expect(abs(test.statistic - 2 * (model.logLikelihood - simple.logLikelihood)) < 1e-7)
        #expect(model.extraTest?.reference == .upperBound && model.extraTest?.df == 3)
        #expect(model.diagnostics.map(\.test.df) == [3, 2])
        // Fitted values include each group's own intercept and slope.
        let x = data[1].numbers!, c = data[2].cells, b = model.coefficients.map(\.value)
        for i in [0, 100, 479] {
            let own = model.groupEffects[i % 24].value + (model.randomSlopes[0].groups[i % 24].value - b[1]) * x[i]!
            let category = c[i] == .text("b") ? b[2] : c[i] == .text("c") ? b[3] : 0
            #expect(model.groupEffects[i % 24].name == "g\(i % 24)")
            #expect(abs(model.fitted[i] - (b[0] + b[1] * x[i]! + category + own)) < 1e-10)
        }
        let bfgs = try fit(data, method: .bfgs, backend: PureSwiftBackend())
        #expect(abs(bfgs.logLikelihood - model.logLikelihood) < 1e-8)
        #expect(zip(bfgs.extraParameters, model.extraParameters).allSatisfy { abs($0.value - $1.value) < 1e-6 && abs($0.standardError - $1.standardError) < 1e-6 })
    }

    /// The log-normal model for durations that all ended is this model for their logarithm, but it is integrated over a grid.
    @Test func agreesWithTheLogNormalModel() throws {
        // The grid is slow in a debug build, so with half of the rows.
        let data = table(rows: 240), linear = try fit(data), duration = try fit(data) { $0.family = .logNormal; $0.outcome = 5; $0.effects = .mixed }
        #expect(abs(linear.logLikelihood - data[0].numbers!.reduce(0) { $0 + $1! } - duration.logLikelihood) < 1e-6)
        #expect(zip(linear.coefficients, duration.coefficients).allSatisfy { abs($0.value - $1.value) < 1e-6 })
        for e in linear.extraParameters {
            let other = try #require(duration.extraParameters.first { $0.kind == (e.kind == .residualDeviation ? .durationScale : e.kind) })
            #expect(abs(e.value - other.value) < 1e-6 && abs(e.standardError - other.standardError) < 1e-6)
        }
        #expect(zip(linear.randomSlopes[0].groups, duration.randomSlopes[0].groups).allSatisfy { abs($0.value - $1.value) < 1e-6 })
    }

    /// Moving the zero of x changes only the constant and the intercept's spread, and moving y only the constant.
    @Test func zerosDoNotMatter() throws {
        let a = try fit(table()), b = try fit(table(shift: 3)), c = try fit(table(offset: 1e6))
        #expect(abs(a.logLikelihood - b.logLikelihood) < 1e-8 && abs(a.logLikelihood - c.logLikelihood) < 1e-6)
        #expect(abs(a.randomSlopes[0].deviation - b.randomSlopes[0].deviation) < 1e-7)
        #expect(abs(a.extraParameters[0].value - b.extraParameters[0].value) > 0.1)
        #expect(zip(a.extraParameters, c.extraParameters).allSatisfy { abs($0.value - $1.value) < 1e-6 })
    }

    @Test func slopeWithoutIntercept() throws {
        let model = try fit(table()) { $0.hasRandomIntercept = false }
        #expect(model.groupEffects.isEmpty && model.extraParameters.map(\.kind) == [.slopeDeviation("x"), .residualDeviation])
        #expect(model.extraTest?.reference == .mixture && model.extraTest?.df == 1)
    }

    @Test func refusals() {
        #expect(throws: ModelError.needsRandomEffect) { try fit(table()) { $0.randomSlopes = []; $0.hasRandomIntercept = false } }
        #expect(throws: ModelError.tooManyRandomEffects(4)) { try fit(table()) { $0.randomSlopes = [1, 2] } }
        #expect(throws: ModelError.inseparableSlope("w")) {
            try fit(table()) { $0.predictors.append(.init(column: 4, reference: "No")); $0.randomSlopes = [4] }
        }
        #expect(throws: ModelError.perfectFit) { try fit(table(spread: 0, error: 0)) }
        #expect(throws: ModelError.perfectFit) { try fit(table(error: 0)) }
        // Two rows in every group and two random effects.
        #expect(throws: ModelError.noRowsWithinGroups("g")) {
            var data = table()
            data[3] = DataColumn(id: 3, name: "g", cells: (0..<480).map { .text("g\($0 / 2)") })
            return try fit(data)
        }
        #expect {
            try fit(table(spread: 0))
        } throws: { error in
            switch error as? ModelError {
            case .noGroupVariation(_, .linear), .randomEffectsAreZero, .randomEffectsOverlap: true
            default: false
            }
        }
    }

    /// Next to linear regression, the slopes belong to the mixed-effects model only.
    @Test func comparisonWithLinearRegression() throws {
        var spec = ModelSpecification(family: .mixed, outcome: 0, group: 3, predictors: [.init(column: 1)])
        spec.randomSlopes = [1]
        let fits = try ModelComparison.specifications(spec, families: [.linear, .mixed]).map { try FittedModel($0, columns: table()) }
        #expect(fits[0].randomSlopes.isEmpty && fits[1].randomSlopes.count == 1 && fits[1].aic < fits[0].aic)
    }
}
