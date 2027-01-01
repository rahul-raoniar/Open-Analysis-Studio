import Foundation
import OASCore
import OASData
@testable import OASModels
import Testing

@Suite struct SystemTests {
    static let table = try! TextTable.read(contentsOf: dataFolder.appending(path: "system.csv")).columns

    private func fit(_ model: SeriesModel, _ names: [String], columns: [DataColumn] = table, horizon: Int = 12, _ change: (inout SeriesChoice) -> Void = { _ in }) throws -> SeriesFit {
        func at(_ name: String) -> Int { columns.first { $0.name == name }!.id }
        var choice = SeriesChoice(value: at(names[0]), time: at("month"))
        choice.predictors = names.dropFirst().map(at)
        change(&choice)
        var spec = SeriesSpecification(data: choice, model: model)
        spec.horizon = horizon
        return try SeriesFit.fit(spec, columns: columns)
    }

    /// The order of the series changes who is hit first by a shock, and nothing else.
    @Test func orderMattersForShocksOnly() throws {
        let a = try fit(.vectorAutoregression(lags: 2), ["output", "prices"]), b = try fit(.vectorAutoregression(lags: 2), ["prices", "output"])
        #expect(abs(a.logLikelihood - b.logLikelihood) < 1e-8 && abs(a.aicc - b.aicc) < 1e-8)
        for (x, y) in zip(a.forecasts, b.system!.forecasts[0]) { #expect(abs(x.mean - y.mean) < 1e-9 && abs(x.upper95 - y.upper95) < 1e-9) }
        func atOnce(_ f: SeriesFit, _ shock: Int, _ effect: Int) -> Double { f.system!.responses.first { $0.shock == shock && $0.effect == effect }!.values[0] }
        #expect(atOnce(a, 1, 0) == 0 && atOnce(b, 1, 0) == 0 && atOnce(a, 0, 1) != 0)
        for shares in a.system!.shares.joined() { #expect(abs(shares.reduce(0, +) - 1) < 1e-12) }
    }

    /// With every relation that is possible less one, and with lags to match, the error correction model is a VAR of the levels with one restriction, so it cannot fit better.
    @Test func errorCorrectionIsARestrictedVAR() throws {
        let names = ["wages", "rents", "fares"], levels = try fit(.vectorAutoregression(lags: 2), names)
        let ranks = try (0...2).map { try fit(.vectorCorrection(lags: 1, rank: $0), names) }
        #expect(ranks[0].logLikelihood < ranks[1].logLikelihood && ranks[1].logLikelihood < ranks[2].logLikelihood && ranks[2].logLikelihood < levels.logLikelihood)
        // Twice the gaps are the statistics of Johansen.
        let tests = ranks[0].system!.rankTests
        #expect(abs(2 * (levels.logLikelihood - ranks[1].logLikelihood) - tests[1].trace) < 1e-6 && abs(2 * (ranks[1].logLikelihood - ranks[0].logLikelihood) - tests[0].largest) < 1e-6)
    }

    @Test func wandersAndWarnings() throws {
        #expect(try fit(.vectorAutoregression(lags: 2), ["output", "prices", "interest"]).warnings.isEmpty)
        // A series that grows faster and faster.
        let columns = [DataColumn(id: 0, name: "month", cells: (0..<80).map { .number(Double($0)) }), DataColumn(id: 1, name: "a", cells: (0..<80).map { .number(pow(1.08, Double($0)) + sin(Double($0 * $0))) }), DataColumn(id: 2, name: "b", cells: (0..<80).map { .number(cos(Double(3 * $0 * $0))) })]
        #expect(try fit(.vectorAutoregression(lags: 1), ["a", "b"], columns: columns).warnings.contains(.systemWanders))
    }

    @Test func impossibleSystemsAreExplained() throws {
        #expect(throws: SeriesProblem.self) { try fit(.vectorAutoregression(lags: 1), ["output"]) }
        #expect(throws: SeriesProblem.self) { try fit(.vectorAutoregression(lags: 0), ["output", "prices"]) }
        #expect(throws: SeriesProblem.self) { try fit(.vectorAutoregression(lags: 90), ["output", "prices"]) }
        #expect(throws: SeriesProblem.self) { try fit(.vectorCorrection(lags: 1, rank: 2), ["output", "prices"]) }
        var columns = Self.table
        columns.append(DataColumn(id: columns.count, name: "double", cells: columns.first { $0.name == "output" }!.cells.map { if case .number(let x) = $0 { .number(2 * x + 1) } else { $0 } }))
        for model in [SeriesModel.vectorAutoregression(lags: nil), .vectorCorrection(lags: nil, rank: nil), .vectorCorrection(lags: 1, rank: 1)] { #expect(throws: SeriesProblem.self) { try fit(model, ["output", "double"], columns: columns) } }
    }
}
