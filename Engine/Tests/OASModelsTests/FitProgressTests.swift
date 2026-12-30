import Foundation
import OASData
import Testing
@testable import OASModels

/// Progress is only for the eyes: it must match what is done and change nothing.
struct FitProgressTests {
    /// Fits with and without progress, and checks the plan against the models that were reported.
    private func check(_ spec: ModelSpecification, _ columns: [DataColumn], _ planned: [FitProgress.Stage: Int]) throws {
        let progress = FitProgress(), plain = try FittedModel(spec, columns: columns), told = try FittedModel(spec, columns: columns, progress: progress)
        #expect(plain.parameters == told.parameters && plain.logLikelihood == told.logLikelihood && plain.covariance.storage == told.covariance.storage)
        let end = progress.snapshot
        #expect(end.planned == planned)
        #expect(end.finished == end.planned && end.stage == nil && end.climb.isEmpty)
        #expect(end.steps > 0 && end.finishedCount == planned.values.reduce(0, +))
        // The search for a model without random coefficients is a single model and not counted on the way.
        for (stage, count) in planned where stage != .model || spec.effects == .randomParameters {
            #expect(progress.reported.withLock { $0[stage] } == count, "\(stage)")
        }
    }

    @Test func ordinary() throws {
        var spec = RandomParametersTests.specification(.poisson, [:])
        spec.effects = .none
        spec.panel = nil
        try check(spec, RandomParametersTests.data(.poisson), [.model: 1, .tests: 3])
    }

    @Test(arguments: [1, 3])
    func independent(random: Int) throws {
        var spec = PlacedDrawsTests.specification(random: random)
        spec.skipsVariableTests = random == 3
        try check(spec, PlacedDrawsTests.data(units: 100, random: 3), random == 3 ? [.model: 4, .effects: 7] : [.model: 1, .tests: 8, .effects: 7])
    }

    @Test func correlated() throws {
        var spec = RandomParametersTests.specification(.logit, [1: .normal], constant: .normal)
        spec.correlatesRandomParameters = true
        try check(spec, RandomParametersTests.data(.logit, rows: 900, spread: 1.2, level: 0.8), [.model: 6, .tests: 3, .effects: 2])
    }

    /// More than five correlated coefficients: the model, and one without each spread for its test.
    @Test func manyCorrelated() throws {
        var spec = PlacedDrawsTests.specification(random: 6)
        spec.correlatesRandomParameters = true
        try check(spec, PlacedDrawsTests.data(units: 400, random: 6), [.model: 7, .effects: 7])
    }

    @Test func climbs() {
        let progress = FitProgress()
        progress.plan([.model: 2, .tests: 0, .effects: 1])
        #expect(progress.snapshot.stages == [.model, .effects] && progress.snapshot.stage == .model)
        for k in 0..<200 { progress.step(Double(k)) }
        progress.step(nil)
        progress.step(.infinity)
        #expect(progress.snapshot.steps == 202 && progress.snapshot.climb.count == FitProgress.longestClimb && progress.snapshot.climb.last == 199)
        for _ in 0..<5 { progress.finish(.model) }
        #expect(progress.snapshot.finished == [.model: 2] && progress.snapshot.stage == .effects)
        progress.startClimb()
        #expect(progress.snapshot.climb.isEmpty)
    }
}
