import Foundation
import OASData
@testable import OASModels
import Testing

/// The checks of proportional hazards and of parallel lines. Validation compares their numbers with R and Python.
@Suite struct AssumptionTests {
    private func noise(_ i: Int, _ a: Double) -> Double { let x = sin(Double(i + 1) * a) * 43758.5453; return x - x.rounded(.down) }

    /// Durations whose hazard ratio of x is the same at all times, or turns around at 0.5.
    private func durations(turns: Bool) throws -> FittedModel {
        let x = (0..<600).map { Double($0 % 3) / 2 }
        let time = x.indices.map { i -> Double in
            let e = -log(noise(i, 12.9898)), early = exp(x[i])
            guard turns else { return e / early }
            // The hazard is e^x before 0.5 and e^-x after it.
            return e < early / 2 ? e / early : 0.5 + (e - early / 2) * early
        }
        return try FittedModel(.init(family: .cox, outcome: 1, predictors: [.init(column: 0)]), columns: [.init(id: 0, name: "x", cells: x.map { .number($0) }), .init(id: 1, name: "t", cells: time.map { .number($0) })])
    }

    @Test func proportionalHazards() throws {
        let steady = try #require(try durations(turns: false).assumption), turning = try #require(try durations(turns: true).assumption)
        #expect(steady.kind == .proportionalHazards && steady.overall.pValue > 0.01 && turning.overall.pValue < 1e-6)
        // With one variable its own test is the whole test.
        #expect(abs(turning.overall.statistic - turning.variables[0].test.statistic) < 1e-9 && turning.overall.df == 1)
    }

    /// The same effect at every step, or an effect on the last step only.
    private func ordered(_ family: ModelFamily, differs: Bool) throws -> FittedModel {
        let rows = 0..<900, x = rows.map { 2 * noise($0, 78.233) - 1 }
        let level = rows.map { i -> String in
            let u = noise(i, 39.425), f = { (v: Double) in 1 / (1 + exp(-v)) }
            let high = f(-1 + (differs ? 3 : 1) * x[i]), middle = max(high, f(1 + (differs ? 0 : 1) * x[i]))
            return u < high ? "c" : u < middle ? "b" : "a"
        }
        var spec = ModelSpecification(family: family, outcome: 1, predictors: [.init(column: 0)])
        spec.order = ["a", "b", "c"]
        return try FittedModel(spec, columns: [.init(id: 0, name: "x", cells: x.map { .number($0) }), .init(id: 1, name: "level", cells: level.map { .text($0) })])
    }

    @Test(arguments: [ModelFamily.orderedLogit, .orderedProbit])
    func parallelLines(_ family: ModelFamily) throws {
        let same = try #require(try ordered(family, differs: false).assumption), other = try #require(try ordered(family, differs: true).assumption)
        #expect(same.kind == .parallelLines && same.overall.pValue > 0.01 && other.overall.pValue < 1e-6)
        #expect(other.steps.count == 1 && other.steps[0].values.count == 2 && other.steps[0].values[1] > other.steps[0].values[0] + 1)
        #expect(other.overall.df == 1)
    }

    @Test func onlyWhereItApplies() throws {
        let columns = SavedModelsTests.columns
        #expect(try FittedModel(.init(family: .poisson, outcome: 4, predictors: SavedModelsTests.predictors), columns: columns).assumption == nil)
        #expect(try FittedModel(.init(family: .cox, outcome: 5, predictors: SavedModelsTests.predictors), columns: columns).assumption?.variables.count == 2)
    }
}
