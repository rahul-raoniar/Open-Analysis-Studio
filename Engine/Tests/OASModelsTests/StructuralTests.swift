import Foundation
import OASCore
import OASData
@testable import OASModels
import Testing

@Suite struct StructuralTests {
    static let table = try! TextTable.read(contentsOf: dataFolder.appending(path: "series.csv")).columns

    private func fit(_ form: StructuralForm, _ value: String, _ predictors: [String] = [], columns: [DataColumn] = table, _ change: (inout SeriesSpecification) -> Void = { _ in }) throws -> SeriesFit {
        func at(_ name: String) -> Int { columns.first { $0.name == name }!.id }
        var choice = SeriesChoice(value: at(value), time: at("month"))
        choice.predictors = predictors.map(at)
        var spec = SeriesSpecification(data: choice, model: .structural(form))
        change(&spec)
        return try SeriesFit.fit(spec, columns: columns)
    }
    private func changed(_ name: String, _ f: (Double) -> Double) -> [DataColumn] {
        Self.table.map { c in c.name == name ? DataColumn(id: c.id, name: c.name, cells: c.cells.map { if case .number(let x) = $0 { .number(f(x)) } else { $0 } }) : c }
    }

    /// Other units and another zero change nothing but the units.
    @Test func unitsDoNotMatter() throws {
        let a = try fit(.init(.slope), "walk", ["stable"]), n = Double(a.observations)
        let b = try fit(.init(.slope), "walk", ["stable"], columns: changed("walk") { 1e6 + 1000 * $0 })
        #expect(abs(b.logLikelihood - (a.logLikelihood - (n - 3) * log(1000))) < 1e-6)
        for (x, y) in zip(a.estimates, b.estimates) { #expect(abs(1000 * x.value + (x.name == "Level" && x.part == .finish ? 1e6 : 0) - y.value) < 1e-4 * max(1, abs(1000 * x.value))) }
        for (x, y) in zip(a.forecasts, b.forecasts) { #expect(abs(1e6 + 1000 * x.upper95 - y.upper95) < 1e-2) }
        let c = try fit(.init(.slope), "walk", ["stable"], columns: changed("stable") { $0 / 50 })
        #expect(abs(c.estimates[0].value - 50 * a.estimates[0].value) < 1e-5 * abs(c.estimates[0].value) && abs(c.forecasts[3].mean - a.forecasts[3].mean) < 1e-6)
    }

    /// The level, the season and the effect of a series that is made of exactly these, with a little noise.
    @Test func partsAreFound() throws {
        let wave = [4.0, -1, -5, 2]
        let x = (0..<80).map { sin(Double($0 * $0)) }
        let y: [Double] = (0..<80).map { t in
            let level = 10 + 0.5 * Double(t), noise = 0.01 * cos(Double(7 * t * t))
            return level + wave[t % 4] + 3 * x[t] + noise
        }
        func column(_ i: Int, _ name: String, _ v: [Double]) -> DataColumn { DataColumn(id: i, name: name, cells: v.map { .number($0) }) }
        let columns = [column(0, "month", (0..<80).map(Double.init)), column(1, "y", y), column(2, "x", x)]
        let f = try fit(.init(.slope, season: 4), "y", ["x"], columns: columns)
        func value(_ part: SeriesEstimate.Part, _ name: String) -> Double { f.estimates.first { $0.part == part && $0.name == name }!.value }
        #expect(abs(value(.regression, "x") - 3) < 0.02 && abs(value(.finish, "Level") - 49.5) < 0.05 && abs(value(.finish, "Slope") - 0.5) < 0.01 && abs(value(.finish, "Season") - 2) < 0.05)
        let kinds: [SeriesPath.Kind] = f.paths.map(\.kind), season = f.paths[2].values.map { $0! }
        #expect(kinds == [.level, .slope, .season])
        for (t, v) in season.enumerated() { #expect(abs(v - wave[t % 4]) < 0.1) }
    }

    @Test func impossibleModelsAreExplained() throws {
        #expect(throws: SeriesProblem.self) { try fit(.init(.level, changesCoefficients: true), "walk") }
        #expect(throws: SeriesProblem.self) { try fit(.init(.slope, season: 61), "walk") }
        #expect(throws: SeriesProblem.self) { try fit(.init(.level), "walk", columns: changed("walk") { _ in 5 }) }
        // A constant predictor is part of the level, and a straight line is part of a slope.
        #expect(throws: SeriesProblem.self) { try fit(.init(.level), "walk", ["stable"], columns: changed("stable") { _ in 5 }) }
        var columns = Self.table
        columns.append(DataColumn(id: columns.count, name: "line", cells: columns.first { $0.name == "month" }!.cells))
        #expect(throws: SeriesProblem.self) { try fit(.init(.slope), "walk", ["line"], columns: columns) }
        #expect(try fit(.init(.level), "walk", ["line"], columns: columns).estimates[0].part == .regression)
    }
}
