import Foundation
import OASCore
import OASData
@testable import OASModels
import Testing

@Suite struct VolatilityTests {
    static let markets = try! TextTable.read(contentsOf: dataFolder.appending(path: "markets.csv")).columns

    private func fit(_ model: SeriesModel, _ value: String = "returns", factor: Double = 1, shift: Double = 0, horizon: Int = 12) throws -> SeriesFit {
        let columns = Self.markets.map { c in DataColumn(id: c.id, name: c.name, cells: c.name != value ? c.cells : c.cells.map { if case .number(let x) = $0 { .number(shift + factor * x) } else { $0 } }) }
        var spec = SeriesSpecification(data: SeriesChoice(value: columns.first { $0.name == value }!.id, time: columns.first { $0.name == "day" }!.id), model: model)
        spec.horizon = horizon
        return try SeriesFit.fit(spec, columns: columns)
    }

    /// Other units change the estimates as they should, and nothing else.
    @Test(arguments: VolatilityForm.Kind.allCases)
    func unitsDoNotMatter(_ kind: VolatilityForm.Kind) throws {
        let model = SeriesModel.volatility(.init(kind, lags: 1, hasHeavyTails: true)), a = try fit(model), b = try fit(model, factor: 100, shift: 40)
        #expect(abs(a.logLikelihood - b.logLikelihood - Double(a.observations) * log(100)) < 1e-6)
        for (x, y) in zip(a.estimates, b.estimates) where x.id > 2 {
            #expect(abs(x.value - y.value) < 1e-5 && abs(x.standardError! - y.standardError!) < 1e-5, "\(x.name)")
        }
        for (x, y) in zip(a.paths[0].values, b.paths[0].values) { if let x, let y { #expect(abs(100 * x - y) < 1e-3) } }
        #expect(abs(40 + 100 * a.forecasts[5].upper95 - b.forecasts[5].upper95) < 1e-2)
    }

    @Test func forecastsReturnToTheLongRun() throws {
        let fit = try fit(.volatility(.init(.gjr)), horizon: 400), long = try #require(fit.figures.first { $0.kind == .longRunDeviation }?.value)
        #expect(abs(fit.paths[0].ahead[399] - long) < 1e-6)
        #expect(fit.paths[0].ahead.count == 400 && fit.warnings.isEmpty)
    }

    /// The digamma function at points with known values.
    @Test func digamma() {
        let euler = 0.5772156649015329
        #expect(abs(Dual.digamma(1) + euler) < 1e-14 && abs(Dual.digamma(0.5) + euler + 2 * log(2)) < 1e-14)
        #expect(abs(Dual.digamma(20.5) - Dual.digamma(19.5) - 1 / 19.5) < 1e-14)
    }

    /// A series without changing variance gets an explanation or a harmless model, never a wrong one.
    @Test func impossibleModelsAreExplained() throws {
        #expect(throws: SeriesProblem.self) { try fit(.volatility(.init(.garch, errors: 9, variances: 9))) }
        #expect(throws: SeriesProblem.self) { try fit(.volatility(.init(.garch, errors: 0))) }
        let flat = [DataColumn(id: 0, name: "x", cells: (0..<200).map { .number($0 % 2 == 0 ? 1 : -1) })]
        #expect(throws: SeriesProblem.self) { try SeriesFit.fit(SeriesSpecification(data: SeriesChoice(value: 0), model: .volatility(.init(.garch))), columns: flat) }
        let few = [DataColumn(id: 0, name: "x", cells: (0..<12).map { .number(sin(Double($0 * $0))) })]
        #expect(throws: SeriesProblem.self) { try SeriesFit.fit(SeriesSpecification(data: SeriesChoice(value: 0), model: .automaticVolatility(lags: 0)), columns: few) }
    }
}
