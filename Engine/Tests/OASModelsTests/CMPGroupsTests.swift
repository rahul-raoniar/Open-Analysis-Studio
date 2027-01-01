import Foundation
import Testing
@testable import OASCore
@testable import OASData
@testable import OASModels

/// Conway–Maxwell–Poisson counts with a random intercept. Docs/Maths.md, section 14. The comparison with R and Python is in ReferenceTests.
struct CMPGroupsTests {
    static let n = 40
    static let x = Matrix(columns: [[Double](repeating: 1, count: n), (0..<n).map { sin(Double($0) * 1.7) }])
    static let ones = Matrix(columns: [[Double](repeating: 1, count: n)])
    static let z = Matrix(columns: [[Double](repeating: 1, count: n), (0..<n).map { Double($0 * 7 % 5) / 2 - 1 }])
    static let y = (0..<n).map { Double($0 * $0 % 7) }
    static let offset = (0..<n).map { 0.1 * cos(Double($0)) }
    /// Seven groups of different size, the first with a single row.
    static let groups = (0..<n).map { i in [0, 1, 4, 9, 16, 24, 31].lastIndex { $0 <= i }! }

    static func model(_ z: Matrix) -> CMPGroupsLikelihood {
        CMPGroupsLikelihood(x: x, offset: offset, z: z, y: y, groups: groups, count: 7, backend: LinearAlgebra.defaultBackend)
    }

    @Test(arguments: [-1.2, 0, 1.1]) func derivatives(dispersion: Double) {
        for (z, second) in [(Self.ones, [dispersion]), (Self.z, [dispersion, 0.3])] {
            let model = Self.model(z), p = [0.6, 0.3] + second + [-0.3]
            let gradient = NumericalDerivatives.gradient(at: p, value: model.value)
            for (a, b) in zip(model.gradient(at: p), gradient) { #expect(abs(a - b) < 1e-5 * max(1, abs(a))) }
            let numeric = NumericalDerivatives.hessian(at: p, gradient: model.gradient)
            for (a, b) in zip(model.hessian(at: p).storage, numeric.storage) { #expect(abs(a - b) < 2e-6 * max(1, abs(a))) }
        }
    }

    /// Without spread this is the ordinary CMP model, and with ν = 1 the Poisson model with a random intercept.
    @Test func limits() {
        let ordinary = TwoPartLikelihood(x: Self.x, offset: Self.offset, z: Self.z, rows: CMPRows(Self.y), backend: LinearAlgebra.defaultBackend)
        let p = [0.6, 0.3, 0.4, 0.2]
        #expect(abs(Self.model(Self.z).value(at: p + [-12]) - ordinary.value(at: p)) < 1e-6)
        let poisson = RandomInterceptLikelihood(x: Self.x, offset: Self.offset, rows: PoissonRows(Self.y), groups: Self.groups, count: 7, backend: LinearAlgebra.defaultBackend)
        #expect(abs(Self.model(Self.ones).value(at: [0.6, 0.3, 0, -0.3]) - poisson.value(at: [0.6, 0.3, -0.3])) < 1e-8)
    }

    /// The series that save time give the same numbers as the sums themselves.
    @Test(arguments: [0.05, 0.4, 1, 2.5, 20]) func series(nu: Double) throws {
        let quick = CMPSource(nu: nu, curve: CMPCurve(nu: nu)), direct = CMPSource(nu: nu, curve: nil)
        for eta in [-6, -1.3, 0.2, 1.9, 3.7] {
            let a = try #require(quick.root(eta)), b = try #require(direct.root(eta))
            #expect(abs(a.tau - b.tau) < 1e-11 * max(1, abs(b.tau)))
            #expect(abs(a.logTotal - b.logTotal) < 1e-11 * max(1, abs(b.logTotal)))
            let c = try #require(quick.moments(eta, a)), d = try #require(direct.moments(eta, b))
            #expect(abs(c.V - d.V) < 1e-8 * max(1, abs(d.V)))
            #expect(abs(c.C - d.C) < 1e-8 * max(1, abs(d.C)))
        }
    }

    // MARK: Random slopes. Docs/Maths.md, section 17.

    /// The series over both the mean and ν, against direct sums at many places.
    @Test func surface() throws {
        var worst = [Double](repeating: 0, count: 9), places = [String](repeating: "", count: 9), missing = 0
        for k in 1...4_000 {
            // Even steps by irrational numbers reach every part.
            let first = (Double(k) * 0.754877666).truncatingRemainder(dividingBy: 1), second = (Double(k) * 0.569840291).truncatingRemainder(dividingBy: 1)
            let zeta = -3.9 + 6.8 * first, eta = -12 + 20 * second, nu = exp(zeta)
            guard let place = CMPCurve.place(eta), let cell = CMPSurface.shared.cell(place, zeta)?.holding(eta) else { missing += 1; continue }
            let table = CMPTable(nu: nu), root = try #require(table.root(mean: exp(eta))), q = try #require(table.moments(root))
            let r = cell.root(eta), m = cell.moments(eta)
            for (k, pair) in [(r.tau, root.tau), (r.logTotal, root.logTotal), (m.V, q.V), (m.C, q.C), (m.L, q.L), (m.W, q.W), (m.k30, q.k30), (m.k21, q.k21), (m.k12, q.k12)].enumerated() {
                let error = abs(pair.0 - pair.1) / max(1, abs(pair.1))
                if error > worst[k] { (worst[k], places[k]) = (error, "zeta \(zeta) eta \(eta): \(pair)") }
            }
        }
        for k in worst.indices { #expect(worst[k] < 1e-10, "function \(k): \(worst[k]) at \(places[k])") }
        #expect(missing < 200, "\(missing) without a series")
    }

    static func slopes(_ d: Int, isCorrelated: Bool) -> CMPSlopesLikelihood {
        let u = [[Double](repeating: 1, count: n), x.column(1), (0..<n).map { $0 % 2 == 0 ? 1 : 0 }]
        return CMPSlopesLikelihood(x: x, offset: offset, z: z, u: Array(u.prefix(d)), covariance: RandomCovariance(size: d, isCorrelated: isCorrelated), y: y,
                                   groups: groups, count: 7, backend: LinearAlgebra.defaultBackend)
    }

    /// The independent effects of three variables have three entries in Γ, two correlated ones have three as well.
    @Test(arguments: [(2, true), (3, false)]) func slopeDerivatives(d: Int, isCorrelated: Bool) {
        let model = Self.slopes(d, isCorrelated: isCorrelated), p = [0.6, 0.3, 0.5, 0.3] + (isCorrelated ? [-0.6, 0.2, -0.9] : [-0.6, -0.9, -0.7])
        let gradient = NumericalDerivatives.gradient(at: p, value: model.value)
        for (a, b) in zip(model.gradient(at: p), gradient) { #expect(abs(a - b) < 1e-5 * max(1, abs(a))) }
        let numeric = NumericalDerivatives.hessian(at: p, gradient: model.gradient)
        for (a, b) in zip(model.hessian(at: p).storage, numeric.storage) { #expect(abs(a - b) < 2e-6 * max(1, abs(a))) }
    }

    /// One effect is the model with a random intercept, and slopes without spread change nothing.
    @Test func slopeLimits() {
        let p = [0.6, 0.3, 0.5, 0.3, -0.6], expected = Self.model(Self.z).value(at: p)
        #expect(abs(Self.slopes(1, isCorrelated: true).value(at: p) - expected) < 1e-7)
        #expect(abs(Self.slopes(2, isCorrelated: false).value(at: p + [-14]) - expected) < 1e-7)
        #expect(abs(Self.slopes(3, isCorrelated: false).value(at: p + [-14, -14]) - expected) < 1e-7)
    }

    // MARK: Whole models

    /// 40 sites with 10 rows each. Counts of a site are binomial, so they vary less than Poisson.
    static let columns: [DataColumn] = {
        let rows = 0..<400, site = rows.map { $0 / 10 }
        func wave(_ i: Int, _ a: Double) -> Double { ZeroInflatedGroupsTests.wave(i, a) }
        let x = rows.map { 2 * wave($0, 12.9898) - 1 }
        let count = rows.map { i -> Double in
            let level: Double = 0.8 * (wave(site[i], 3.17) - 0.5)
            let mean = exp(1 + level + 0.3 * x[i])
            return Double((0..<12).count { wave(12 * i + $0, 39.425) < mean / 12 })
        }
        let cells: [(String, [Cell])] = [
            ("site", site.map { .text("S\($0)") }), ("x", x.map { .number($0) }), ("count", count.map { .number($0) }),
            // The same counts at every site.
            ("equal", rows.map { .number([2, 3, 4, 3, 2, 4, 3, 5, 3, 3][$0 % 10]) }),
            // Far more variation than a CMP model can have.
            ("wild", rows.map { .number($0 % 10 == 3 ? 400 + Double(site[$0]) : 0) }),
        ]
        return cells.enumerated().map { DataColumn(id: $0, name: $1.0, cells: $1.1) }
    }()

    static func fit(_ family: ModelFamily = .cmp, outcome: Int = 2, effects: RandomEffects = .mixed, method: Optimizer.Method = .newtonRaphson) throws -> FittedModel {
        var spec = ModelSpecification(family: family, outcome: outcome, group: effects == .mixed ? 0 : nil, predictors: [.init(column: 1)],
                                      secondPredictors: family == .heterogeneousCMP ? [.init(column: 1)] : [])
        spec.effects = effects
        return try FittedModel(spec, columns: columns, method: method)
    }

    @Test func wholeModel() throws {
        let fit = try Self.fit(), ordinary = try Self.fit(effects: .none), poisson = try Self.fit(.poisson), other = try Self.fit(method: .bfgs)
        #expect(fit.extraParameters.map(\.kind) == [.cmpDispersion, .groupDeviation])
        #expect(fit.extraParameters[0].value > 1 && fit.groupEffects.count == 40 && fit.warnings.isEmpty)
        #expect(abs(fit.extraTest!.statistic - 2 * (fit.logLikelihood - ordinary.logLikelihood)) < 1e-6)
        #expect(abs(fit.interceptTests[.cmpDispersion]!.statistic - 2 * (fit.logLikelihood - poisson.logLikelihood)) < 1e-6)
        #expect(abs(fit.logLikelihood - other.logLikelihood) < 1e-8)
        #expect(abs(fit.countShares(upTo: 100).reduce(0, +) - 1) < 1e-6)
        let first = try fit.predict([1: .number(fit.design.x[0, 1])])
        #expect(abs(first.value - fit.fitted[0]) < 1e-10 && first.lower < first.value && first.value < first.upper)
    }

    @Test func savesAndOpens() throws {
        let fit = try Self.fit(.heterogeneousCMP)
        let file = try SavedModels(dataName: "Sites", models: [.init(name: "A", fit: fit, columns: Self.columns)]).encoded()
        let copy = try #require(try SavedModels(file).models[0].fit)
        #expect(copy.specification == fit.specification && copy.groupEffects.map(\.value) == fit.groupEffects.map(\.value))
        #expect(copy.interceptTests[.cmpDispersion]?.statistic == fit.interceptTests[.cmpDispersion]?.statistic)
        #expect(copy.countShares(upTo: 5) == fit.countShares(upTo: 5))
    }

    @Test func refusals() {
        #expect(throws: ModelError.noGroupVariation("site", useInstead: .cmp)) { try Self.fit(outcome: 3) }
        #expect(throws: ModelError.self) { try Self.fit(outcome: 4) }
    }
}
