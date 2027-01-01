import Foundation
import Testing
@testable import OASCore
@testable import OASData
@testable import OASModels

/// The Cox model with a normal random intercept. Docs/Maths.md, section 20. The comparison with R and Python is in ReferenceTests.
struct CoxFrailtyTests {
    /// 40 groups of 8 rows whose rates of ending differ by `spread`, some of them equal to others.
    private static func columns(spread: Double, seed: UInt64 = 5, rounds: Bool = false) -> [DataColumn] {
        var state = seed
        func uniform() -> Double {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return (Double((z ^ (z >> 31)) >> 11) + 0.5) / 9_007_199_254_740_992
        }
        var cells = [[Cell]](repeating: [], count: 5)
        for group in 0..<40 {
            let own = spread * Distributions.normalQuantile(uniform())
            for _ in 0..<8 {
                let x = Distributions.normalQuantile(uniform()), isB = uniform() < 0.5
                let index = 0.5 * x - (isB ? 0.4 : 0) + own
                let time = -log(uniform()) * exp(-index), limit = 2 + uniform()
                var shown = min(time, limit)
                if rounds { shown = (shown * 4).rounded(.up) / 4 }
                let row: [Cell] = [.text("G\(group)"), .number(x), .text(isB ? "b" : "a"), .number(shown), .text(time <= limit ? "Yes" : "No")]
                for (k, cell) in row.enumerated() { cells[k].append(cell) }
            }
        }
        return ["group", "x", "kind", "time", "ended"].enumerated().map { DataColumn(id: $0, name: $1, cells: cells[$0]) }
    }

    private static func fit(_ columns: [DataColumn], predictors: [ModelSpecification.Predictor] = [.init(column: 1), .init(column: 2, reference: "a")],
                            backend: any LinearAlgebraBackend = LinearAlgebra.defaultBackend, _ change: (inout ModelSpecification) -> Void = { _ in }) throws -> FittedModel {
        var spec = ModelSpecification(family: .cox, outcome: 3, event: "Yes", status: 4, group: 0, predictors: predictors)
        spec.effects = .mixed
        change(&spec)
        return try FittedModel(spec, columns: columns, backend: backend)
    }

    /// The value at the peak is the largest for any small change, and the approximation has its top at the estimate.
    @Test(arguments: [false, true]) func isMaximum(rounds: Bool) throws {
        let fit = try Self.fit(Self.columns(spread: 0.8, rounds: rounds)), design = fit.design
        let slopes = Matrix(columns: (1..<design.x.columns).map(design.x.column))
        let model = CoxFrailty(slopes, times: design.y, events: design.events!, groups: design.groups, count: design.groupNames.count, backend: LinearAlgebra.defaultBackend)
        let start = CoxFrailty.Peak(b: [0, 0], u: [Double](repeating: 0, count: model.q), sigma: 1, value: 0, covariance: Matrix.identity(2))
        let place = fit.parameters.last!
        func value(_ s: Double) throws -> Double { try #require(model.peak(sigma: exp(s), from: start)).value }
        let top = try value(place)
        #expect(abs(top - fit.logLikelihood) < 1e-9)
        #expect(try value(place - 0.05) < top)
        #expect(try value(place + 0.05) < top)
        // Error of log σ from a wide difference.
        let h = 0.02, before: Double = try value(place - h), after: Double = try value(place + h)
        let bend: Double = (before - 2 * top + after) / (h * h)
        #expect(abs((-1 / bend).squareRoot() - fit.covariance[2, 2].squareRoot()) < 1e-3)
        // The penalized likelihood balances the group effects, which add up to zero.
        #expect(abs(fit.groupEffects.reduce(0) { $0 + $1.value }) < 1e-7)
    }

    /// With a very small σ the model is the ordinary Cox model.
    @Test func ordinaryModelIsTheLimit() throws {
        let columns = Self.columns(spread: 0.8, rounds: true), ordinary = try Self.fit(columns) { $0.effects = .none }, design = try Self.fit(columns).design
        let slopes = Matrix(columns: (1..<design.x.columns).map(design.x.column))
        let model = CoxFrailty(slopes, times: design.y, events: design.events!, groups: design.groups, count: design.groupNames.count, backend: LinearAlgebra.defaultBackend)
        let start = CoxFrailty.Peak(b: [0, 0], u: [Double](repeating: 0, count: model.q), sigma: 1, value: 0, covariance: Matrix.identity(2))
        let peak = try #require(model.peak(sigma: 1e-5, from: start))
        #expect(abs(peak.value - ordinary.logLikelihood) < 1e-6)
        for j in 0..<2 {
            #expect(abs(peak.b[j] - ordinary.parameters[j]) < 1e-7)
            #expect(abs(peak.covariance[j, j] - ordinary.covariance[j, j]) < 1e-7)
        }
        // The rise with σ² at zero.
        let small = 1e-3, near = try #require(model.peak(sigma: small, from: start))
        #expect(abs((near.value - ordinary.logLikelihood) / (small * small) - model.slopeAtZero(ordinary.parameters)) < 1e-2)
    }

    @Test func wholeModel() throws {
        let columns = Self.columns(spread: 0.8), fit = try Self.fit(columns), plain = try Self.fit(columns, backend: PureSwiftBackend())
        #expect(zip(fit.parameters, plain.parameters).allSatisfy { abs($0 - $1) < 1e-8 })
        #expect(fit.parameterCount == 3 && fit.randomSlopes.isEmpty && fit.intraclassCorrelation == nil && fit.marginalEffects.isEmpty)
        #expect(try #require(fit.extraTest).pValue < 1e-6)
        let own = try fit.predict([1: .number(0.4), 2: .level("b")])
        #expect(own.lower < own.value && own.value < own.upper)
        let curves = try #require(fit.survival)
        #expect(zip(curves.fitted, curves.fitted.dropFirst()).allSatisfy { $0.share >= $1.share })
        let copy = try #require(try SavedModels(try SavedModels(dataName: "Repairs", models: [.init(name: "A", fit: fit, columns: columns)]).encoded()).models[0].fit)
        #expect(copy.specification == fit.specification && copy.groupEffects.map(\.value) == fit.groupEffects.map(\.value))
        #expect(try copy.predict([1: .number(0.4), 2: .level("b")]).upper == own.upper)
        // Without variables, and with choices that belong to other families.
        #expect(try Self.fit(columns, predictors: []).logLikelihood < fit.logLikelihood)
        let other = try Self.fit(columns) { ($0.randomSlopes, $0.hasRandomIntercept) = ([1], false) }
        #expect(other.logLikelihood == fit.logLikelihood)
    }

    @Test func equalGroups() {
        #expect(!ModelFamily.cox.supports(.randomParameters) && !ModelFamily.cox.supportsRandomSlopes)
        var refused = 0
        for seed in 1...12 as ClosedRange<UInt64> {
            do { _ = try Self.fit(Self.columns(spread: 0, seed: seed)) } catch {
                if case .noGroupVariation(_, useInstead: .cox) = error as? ModelError { refused += 1 } else { Issue.record("\(error)") }
            }
        }
        #expect(refused > 2)
    }
}
