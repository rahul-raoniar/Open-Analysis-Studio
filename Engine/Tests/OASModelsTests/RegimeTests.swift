import Foundation
import OASCore
import OASData
@testable import OASModels
import Testing

@Suite struct RegimeTests {
    static let table = try! TextTable.read(contentsOf: dataFolder.appending(path: "markets.csv")).columns

    private func fit(_ model: SeriesModel, _ value: String, _ predictors: [String] = [], columns: [DataColumn] = table, _ change: (inout SeriesSpecification) -> Void = { _ in }) throws -> SeriesFit {
        func at(_ name: String) -> Int { columns.first { $0.name == name }!.id }
        var choice = SeriesChoice(value: at(value), time: at("day"))
        choice.predictors = predictors.map(at)
        var spec = SeriesSpecification(data: choice, model: model)
        change(&spec)
        return try SeriesFit.fit(spec, columns: columns)
    }
    private func changed(_ name: String, _ f: (Double) -> Double) -> [DataColumn] {
        Self.table.map { c in c.name == name ? DataColumn(id: c.id, name: c.name, cells: c.cells.map { if case .number(let x) = $0 { .number(f(x)) } else { $0 } }) : c }
    }
    private func series(_ y: [Double]) -> [DataColumn] {
        [DataColumn(id: 0, name: "day", cells: y.indices.map { .number(Double($0)) }), DataColumn(id: 1, name: "y", cells: y.map { .number($0) })]
    }

    /// Other units change the coefficients and limits as they should, and nothing else.
    @Test(arguments: [(SeriesModel.regimes(.init(switchesCoefficients: true)), "pulse"), (.threshold(.init(lags: 2)), "turn")]) func unitsDoNotMatter(_ model: SeriesModel, _ name: String) throws {
        let a = try fit(model, name), b = try fit(model, name, columns: changed(name) { 500 + 20 * $0 })
        #expect(abs(b.logLikelihood - (a.logLikelihood - Double(a.observations) * log(20))) < 1e-6)
        for (x, y) in zip(a.estimates, b.estimates) where x.name.hasPrefix("Lag") || x.part == .transition {
            #expect(abs(x.value - y.value) < 1e-6 && abs(x.standardError! - y.standardError!) < 1e-6)
        }
        for (x, y) in zip(a.forecasts, b.forecasts) { #expect(abs(500 + 20 * x.mean - y.mean) < 1e-4 && abs(500 + 20 * x.lower95 - y.lower95) < 1e-4) }
    }

    /// Low for 40 steps and high for 40, four times over.
    @Test func regimesAreFound() throws {
        let y: [Double] = (0..<320).map { t in
            let level: Double = t / 40 % 2 == 0 ? 2 : 9
            return level + sin(Double(t * t))
        }
        let f = try fit(.regimes(.init(lags: 0)), "y", columns: series(y)), chance = f.paths[1].values.map { $0! }
        for t in y.indices { #expect(abs(chance[t] - (t / 40 % 2 == 0 ? 0 : 1)) < 1e-3) }
        #expect(abs(f.estimates[0].value - 2) < 0.1 && abs(f.estimates[1].value - 9) < 0.1 && f.figures[0].value > f.aicc + 100)
        // The regime of the last value goes on for a while, and the chances of all regimes add up to 1.
        #expect(f.forecasts[0].mean > 8 && f.forecasts[11].lower95 < 4)
        for h in 0..<12 { #expect(abs(f.paths[0].ahead[h] + f.paths[1].ahead[h] - 1) < 1e-12) }
    }

    @Test func aChangeThatNeverHappens() throws {
        let f = try fit(.regimes(.init(regimes: 3, lags: 0, switchesVariance: false)), "pulse"), never = f.estimates.filter { $0.part == .transition && $0.value == 0 }
        #expect(never.map(\.name) == ["From regime 1 to 3"] && never[0].standardError == nil)
        for r in 1...3 { #expect(abs(f.estimates.filter { $0.name == "Stay in regime \(r)" || $0.name.hasPrefix("From regime \(r)") }.reduce(0) { $0 + $1.value } - 1) < 1e-12) }
    }

    @Test func thresholdIsFound() throws {
        // Rises up to 8 and then falls back.
        var y = [3.0]
        for t in 1..<300 { y.append((y[t - 1] > 8 ? 1 : 1.5 + y[t - 1]) + 0.2 * sin(Double(t * t))) }
        let f = try fit(.threshold(.init()), "y", columns: series(y))
        let threshold = f.figures.first { $0.kind == .threshold }!.value
        #expect(threshold <= 8 && threshold > 6.5 && f.checks[0].pValue == 0)
        #expect(abs(f.estimates[1].value - 1) < 0.02 && abs(f.estimates[3].value) < 0.2)
        // Of noise alone the test makes nothing.
        var random = SeriesRandom()
        #expect(try fit(.threshold(.init(lags: 2)), "y", columns: series((0..<300).map { _ in random.normal() })).checks[0].pValue! > 0.05)
    }

    @Test func countsStayCounts() throws {
        for isLog in [true, false] {
            let f = try fit(.counts(.init(isLog: isLog)), "arrivals")
            for x in f.forecasts { #expect(x.lower95 >= 0 && x.lower95 == x.lower95.rounded() && x.upper95 == x.upper95.rounded() && x.lower80 <= x.mean && x.mean <= x.upper80) }
        }
    }

    @Test func impossibleModelsAreExplained() throws {
        #expect(throws: SeriesProblem.self) { try fit(.regimes(.init(regimes: 3, lags: 4, switchesCoefficients: true)), "pulse") }
        #expect(throws: SeriesProblem.self) { try fit(.regimes(.init()), "pulse", ["heat"], columns: changed("heat") { _ in 3 }) }
        #expect(throws: SeriesProblem.self) { try fit(.regimes(.init()), "pulse", columns: changed("pulse") { _ in 3 }) }
        #expect(throws: SeriesProblem.self) { try fit(.threshold(.init(lags: 1)), "pulse", columns: changed("pulse") { $0 > 0 ? 1 : 0 }) }
        #expect(throws: SeriesProblem.self) { try fit(.counts(.init()), "pulse") }
        #expect(throws: SeriesProblem.self) { try fit(.counts(.init()), "arrivals", columns: changed("arrivals") { _ in 0 }) }
        #expect(throws: SeriesProblem.self) { try fit(.counts(.init()), "arrivals") { $0.data.usesLogarithm = true } }
        // These counts vary less than Poisson.
        #expect(throws: SeriesProblem.self) { try fit(.counts(.init()), "arrivals", columns: changed("arrivals") { 20 + $0.truncatingRemainder(dividingBy: 3) }) }
    }
}
