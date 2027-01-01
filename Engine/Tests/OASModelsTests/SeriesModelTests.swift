import Foundation
import OASCore
import OASData
@testable import OASModels
import Testing

@Suite struct SeriesModelTests {
    static let demand = try! TextTable.read(contentsOf: dataFolder.appending(path: "demand.csv")).columns
    static let series = try! TextTable.read(contentsOf: dataFolder.appending(path: "series.csv")).columns

    private func choice(_ columns: [DataColumn], _ value: String, _ predictors: [String] = []) -> SeriesChoice {
        func at(_ name: String) -> Int { columns.first { $0.name == name }!.id }
        var c = SeriesChoice(value: at(value), time: at("month"))
        c.predictors = predictors.map(at)
        return c
    }

    private func table(_ headers: [String], _ rows: [[String]]) throws -> [DataColumn] {
        try TextTable.read(Data(([headers] + rows).map { $0.joined(separator: ",") }.joined(separator: "\n").utf8), name: "t.csv").columns
    }

    // MARK: Derivatives

    @Test(arguments: [ARIMAOrders(1, 0, 1), ARIMAOrders(2, 0, 0), ARIMAOrders(0, 0, 2), ARIMAOrders(1, 0, 1, seasonal: (1, 0, 1), season: 4), ARIMAOrders(0, 0, 1, seasonal: (1, 0, 0), season: 12)])
    func armaGradient(orders: ARIMAOrders) throws {
        let y = try SeriesData(choice(Self.series, "stable"), columns: Self.series).values
        let objective = ARMAObjective(orders: orders, y: y, x: [[Double](repeating: 1, count: y.count), y.indices.map { sin(Double($0)) }])
        let p = (0..<orders.parameterCount).map { [0.35, -0.2, 0.25, 0.3][$0] } + [9.7, 0.4]
        for (a, b) in zip(objective.gradient(at: p), NumericalDerivatives.gradient(at: p, value: objective.value)) { #expect(abs(a - b) < 1e-5 * max(1, abs(b))) }
    }

    /// The banded factor against the normal density with the whole covariance matrix.
    @Test func armaLikelihoodIsExact() throws {
        let y = (0..<14).map { sin(Double($0) * 1.3) + Double($0 % 3) }, phi = 0.6, theta = 0.4, n = y.count
        let g0 = (1 + 2 * phi * theta + theta * theta) / (1 - phi * phi), g1 = (1 + phi * theta) * (phi + theta) / (1 - phi * phi)
        func gamma(_ k: Int) -> Double { k == 0 ? g0 : g1 * pow(phi, Double(k - 1)) }
        var v = Matrix(rows: n, columns: n)
        for i in 0..<n { for j in 0..<n { v[i, j] = gamma(abs(i - j)) } }
        let l = try #require(PureSwiftBackend().cholesky(v)), u = PureSwiftBackend().solveTriangular(l, lower: true, transpose: false, Matrix(vector: y)).column(0)
        let s = u.reduce(0) { $0 + $1 * $1 } / Double(n), expected = -Double(n) / 2 * (log(2 * .pi * s) + 1) - l.diagonal.reduce(0) { $0 + log($1) }
        #expect(abs(ARMAObjective(orders: ARIMAOrders(1, 0, 1), y: y, x: []).value(at: [phi, theta]) - expected) < 1e-10)
    }

    @Test func smoothingGradient() throws {
        let y = Array(try SeriesData(choice(Self.demand, "sales"), columns: Self.demand).values.prefix(40))
        for form in SmoothingFit.forms(season: 4, isPositive: true) {
            for face in [SmoothingFit.Face(), .init(beta: .high, gamma: .high), .init(beta: .low, gamma: .low, phi: .high)] {
                let objective = SmoothingFit.Objective(form: form, y: y, face: face)
                let start = SmoothingFit.State(level: 200, slope: form.trend == .none ? 0 : 1.5, seasonal: form.seasonal == .none ? [] : form.seasonal == .additive ? [5, -3, 2, -4] : [1.1, 0.9, 1.05, 0.95])
                let p = objective.parameters(.init(alpha: 0.4, beta: 0.1, gamma: 0.2, phi: 0.9), start)
                for (a, b) in zip(objective.gradient(at: p), NumericalDerivatives.gradient(at: p, value: objective.value)) { #expect(abs(a - b) < 2e-5 * max(1, abs(b)), "\(form.text)") }
            }
        }
    }

    /// In this series there is a lower peak where the season changes, at −416.26.
    @Test func smoothingFindsTheHighestPeak() throws {
        var s = SeriesSpecification(data: choice(Self.demand, "sales"), model: .smoothing(SmoothingForm(relativeErrors: true, trend: .additive, seasonal: .additive, season: 12)))
        s.horizon = 3
        #expect(try SeriesFit.fit(s, columns: Self.demand).logLikelihood > -414.21)
    }

    // MARK: Automatic choice, compared with the package forecast

    @Test func automaticChoices() throws {
        func fit(_ c: [DataColumn], _ v: String, _ m: SeriesModel) throws -> SeriesFit { try SeriesFit.fit(SeriesSpecification(data: choice(c, v), model: m), columns: c) }
        let sales = try fit(Self.demand, "sales", .automaticARIMA(season: 12))
        #expect(sales.model == .arima(ARIMAOrders(0, 1, 1, seasonal: (0, 1, 1), season: 12), hasConstant: false))
        #expect(try fit(Self.series, "walk", .automaticARIMA(season: 1)).model == .arima(ARIMAOrders(0, 1, 0), hasConstant: true))
        #expect(try fit(Self.series, "stable", .automaticARIMA(season: 1)).model == .arima(ARIMAOrders(1, 0, 0), hasConstant: true))
        #expect(try fit(Self.series, "effect", .automaticARIMA(season: 1)).model == .arima(ARIMAOrders(0, 0, 1), hasConstant: true))
        let smooth = try fit(Self.demand, "sales", .automaticSmoothing(season: 12))
        #expect(smooth.logLikelihood >= -405.3172 - 1e-3 || smooth.aicc <= 853.41)
        #expect(smooth.candidates.first?.name == smooth.name)
    }

    // MARK: Data

    @Test func monthsAreFoundAndFutureRowsUsed() throws {
        let data = try SeriesData(choice(Self.demand, "sales", ["price"]), columns: Self.demand)
        #expect(data.count == 120 && data.period == .month && data.suggestedSeason == 12 && data.futurePredictors[0].count == 6)
        #expect(data.labels[0] == "2015-01" && data.label(ahead: 1) == "2025-01" && data.label(ahead: 13) == "2026-01")
    }

    @Test func gapsAreRefusedOrFilled() throws {
        let c = try table(["year", "x"], [["2001", "1.5"], ["2002", "2"], ["2004", "4"], ["2005", "3.5"], ["2006", "6.5"]])
        var choice = SeriesChoice(value: 1, time: 0)
        #expect(throws: SeriesProblem.self) { try SeriesData(choice, columns: c) }
        choice.fillsGaps = true
        let data = try SeriesData(choice, columns: c)
        #expect(data.values == [1.5, 2, 3, 4, 3.5, 6.5] && data.filled == 1 && data.labels[2] == "2003" && data.label(ahead: 1) == "2007")
        choice.fillsGaps = false
        choice.spacing = .rows
        #expect(try SeriesData(choice, columns: c).count == 5)
    }

    @Test func rowsOfAPeriodArePutTogether() throws {
        let c = try table(["day", "x"], [["2024-01-03", "1"], ["2024-01-20", "3"], ["2024-02-02", "5"], ["2024-03-09", "8"], ["2024-03-10", "2"]])
        var choice = SeriesChoice(value: 1, time: 0)
        choice.spacing = .period(.month)
        #expect(try SeriesData(choice, columns: c).values == [2, 5, 5])
        choice.measure = .sum
        #expect(try SeriesData(choice, columns: c).values == [4, 5, 10])
        choice.measure = .count
        #expect(try SeriesData(choice, columns: c).values == [2, 1, 2])
    }

    @Test func impossibleModelsAreExplained() throws {
        let short = try table(["x"], (0..<8).map { ["\($0 * $0 % 7).5"] })
        #expect(throws: SeriesProblem.self) { try SeriesFit.fit(SeriesSpecification(data: SeriesChoice(value: 0), model: .arima(ARIMAOrders(3, 1, 2), hasConstant: true)), columns: short) }
        #expect(throws: SeriesProblem.self) { try SeriesFit.fit(SeriesSpecification(data: SeriesChoice(value: 0), model: .smoothing(SmoothingForm(seasonal: .additive, season: 12))), columns: short) }
        #expect(throws: SeriesProblem.self) { try SeriesFit.fit(SeriesSpecification(data: SeriesChoice(value: 0), model: .arima(ARIMAOrders(0, 2, 0), hasConstant: true)), columns: short) }
    }

    /// Forecast limits of a random walk widen with the square root of the steps.
    @Test func randomWalkForecasts() throws {
        let fit = try SeriesFit.fit(SeriesSpecification(data: choice(Self.series, "walk"), model: .arima(ARIMAOrders(0, 1, 0), hasConstant: false)), columns: Self.series)
        let last = fit.data.values.last!, s = fit.variance.squareRoot()
        for f in fit.forecasts { #expect(abs(f.mean - last) < 1e-9 && abs(f.upper95 - last - Distributions.normalQuantile(0.975) * s * Double(f.id).squareRoot()) < 1e-9) }
    }
}
