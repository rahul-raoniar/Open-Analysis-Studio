import Foundation
import OASCore
import OASData
@testable import OASModels
import Testing

/// Docs/Maths.md, section 33.
@Suite struct InterruptedTests {
    static let programme = try! TextTable.read(contentsOf: dataFolder.appending(path: "programme.csv")).columns
    private static let july = TimePeriod.month.start(of: 12 * 2020 + 6)
    /// Packs of cigarettes sold per head in California, 1970 to 2000 (Abadie, Diamond & Hainmueller 2010). Proposition 99 took effect in 1989.
    private static let packs = [123, 121, 123.5, 124.4, 126.7, 127.1, 128, 126.4, 126.1, 121.9, 120.2, 118.6, 115.4, 110.8, 104.8, 102.8, 99.7, 97.5, 90.1,
                                82.4, 77.8, 68.7, 67.5, 63.4, 58.6, 56.4, 54.5, 53.8, 52.3, 47.2, 41.6]

    private func table(_ headers: [String], _ rows: [[Double]]) throws -> [DataColumn] {
        try TextTable.read(Data(([headers.joined(separator: ",")] + rows.map { $0.map { "\($0)" }.joined(separator: ",") }).joined(separator: "\n").utf8), name: "t.csv").columns
    }

    private func fit(_ columns: [DataColumn], _ value: String = "admissions", _ time: String = "month", start: Double = july, comparison: String? = nil, _ set: (inout InterventionForm) -> Void = { _ in },
                     choice change: (inout SeriesChoice) -> Void = { _ in }) throws -> SeriesFit {
        func at(_ name: String) -> Int { columns.first { $0.name == name }!.id }
        var choice = SeriesChoice(value: at(value), time: at(time)), form = InterventionForm(start: start)
        choice.comparison = comparison.map(at)
        change(&choice)
        set(&form)
        return try SeriesFit.fit(SeriesSpecification(data: choice, model: .interrupted(form)), columns: columns)
    }

    private func estimate(_ fit: SeriesFit, _ name: String, _ part: SeriesEstimate.Part = .regression) -> SeriesEstimate { fit.estimates.first { $0.part == part && $0.name == name }! }

    private func message(_ run: () throws -> SeriesFit) -> String? {
        do { _ = try run(); return nil } catch { return (error as? SeriesProblem)?.message ?? "\(error)" }
    }

    /// The example printed in Linden (2015), pp. 489–490.
    @Test func publishedExample() throws {
        let columns = try table(["year", "packs"], Self.packs.enumerated().map { [Double(1970 + $0), $1] })
        let f = try fit(columns, "packs", "year", start: 1989) { ($0.errors, $0.lags) = (.neweyWest, 1) }
        let printed: [(String, SeriesEstimate.Part, Double, Double)] = [("Trend before", .regression, -1.779474, 0.3834188), ("Change in level", .regression, -20.0581, 4.724395), ("Change in slope", .regression, -1.494652, 0.4368201)]
        for (name, part, b, se) in printed {
            let e = estimate(f, name, part)
            #expect(abs(e.value - b) < 1e-5 && abs(e.standardError! - se) < 1e-6)
        }
        let after = estimate(f, "Trend after", .effect)
        #expect(abs(after.value + 3.2741) < 5e-5 && abs(after.standardError! - 0.2688) < 5e-5)
        #expect(abs(estimate(f, "Constant").value - 134.0053) < 5e-5)
    }

    @Test(arguments: InterventionForm.Errors.allCases) func effectsFollowFromTheCoefficients(_ errors: InterventionForm.Errors) throws {
        let f = try fit(Self.programme) { ($0.errors, $0.season) = (errors, 12) }, level = estimate(f, "Change in level"), slope = estimate(f, "Change in slope")
        let first = estimate(f, "Effect at 2020-07", .effect), last = estimate(f, "Effect at 2023-12", .effect), mean = estimate(f, "Average effect, 2020-07 to 2023-12", .effect)
        #expect(abs(first.value - level.value) < 1e-10 && abs(first.standardError! - level.standardError!) < 1e-10)
        #expect(abs(last.value - level.value - 41 * slope.value) < 1e-9 && abs(mean.value - (first.value + last.value) / 2) < 1e-9)
        #expect(f.paths.map(\.kind) == [.expected, .effect])
        #expect(f.paths[0].values.prefix(54).allSatisfy { $0 == nil } && abs(f.paths[1].values[95]! - last.value) < 1e-10)
        // What was expected and the effect make up the fitted value.
        #expect(abs(f.paths[0].values[95]! + f.paths[1].values[95]! - f.fitted[95]!) < 1e-9)
    }

    /// A time that is being introduced has an indicator of its own, which in least squares is the same as leaving it out.
    @Test func transitionLeavesTimesOut() throws {
        let f = try fit(Self.programme) { ($0.errors, $0.transition) = (.independent, 3) }, y = f.data.values, kept = (0..<96).filter { !(54..<57).contains($0) }
        let x: [[Double]] = [kept.map { _ in 1 }, kept.map { Double($0 + 1) }, kept.map { $0 >= 57 ? 1 : 0 }, kept.map { Double(max(0, $0 - 57)) }]
        let by = try Tests.LeastSquares(x, kept.map { y[$0] })
        for i in 0..<4 { #expect(abs(f.estimates[i].value - by.coefficients[i]) < 1e-8 && abs(f.estimates[i].standardError! - by.standardErrors[i]) < 1e-8) }
        #expect((54..<57).allSatisfy { abs(f.residuals[$0]!) < 1e-8 })
    }

    @Test(arguments: InterventionForm.Errors.allCases) func unitsDoNotMatter(_ errors: InterventionForm.Errors) throws {
        let plain = try fit(Self.programme) { $0.errors = errors }, rows = plain.data.values.enumerated().map { [Double($0), 1e6 * $1 + 3e8] }
        let scaled = try fit(table(["t", "y"], rows), "y", "t", start: 54) { $0.errors = errors }
        for (a, b) in zip(plain.estimates, scaled.estimates) where a.part == .regression && a.name != "Constant" {
            #expect(abs(b.value / 1e6 - a.value) < 1e-7 * max(1, abs(a.value)))
            #expect(abs(b.pValue! - a.pValue!) < 1e-6)
        }
    }

    @Test func comparisonIsTheDifference() throws {
        let f = try fit(Self.programme, comparison: "elsewhere") { $0.errors = .independent }
        let a = try fit(Self.programme) { $0.errors = .independent }, b = try fit(Self.programme, "elsewhere") { $0.errors = .independent }
        for i in 0..<4 { #expect(abs(f.estimates[i].value - a.estimates[i].value + b.estimates[i].value) < 1e-9) }
        #expect(!f.estimates.contains { $0.part == .share } && f.paths[0].lower == nil)
        // The fitted values are those of the series itself.
        #expect(abs(zip(f.fitted, f.data.original).reduce(0) { $0 + $1.0! - $1.1 }) < 1e-7)
        // As a ratio with logarithms.
        #expect(try fit(Self.programme, comparison: "elsewhere", choice: { $0.usesLogarithm = true }).estimates.contains { $0.part == .share })
    }

    @Test func aDateInsideThePeriodCounts() throws {
        let a = try fit(Self.programme), b = try fit(Self.programme, start: Self.july + 14)
        #expect(a.estimates.map(\.value) == b.estimates.map(\.value))
    }

    @Test func refusals() throws {
        #expect(message { try fit(Self.programme, start: 99_999) }?.contains("after the last value") == true)
        #expect(message { try fit(Self.programme, start: TimePeriod.month.start(of: 12 * 2016 + 1)) }?.contains("at least two values before") == true)
        #expect(message { try fit(Self.programme) { $0.transition = 41 } }?.contains("two after") == true)
        #expect(message { try fit(Self.programme, comparison: "admissions") }?.contains("another comparison") == true)
        #expect(message { try fit(Self.programme) { $0.season = 60 } }?.contains("two whole seasons") == true)
        #expect(message { try fit(Self.programme) { ($0.errors, $0.lags) = (.neweyWest, 500) } }?.contains("too short") == true)
        let exact = try table(["t", "y"], (0..<20).map { t -> [Double] in
            let jump: Double = t >= 10 ? 5 : 0
            return [Double(t), Double(t) * 2 + jump]
        })
        #expect(message { try fit(exact, "y", "t", start: 10) }?.contains("exactly") == true)
        #expect(message {
            var choice = SeriesChoice(value: 1, time: 0), form = InterventionForm(start: Self.july)
            (choice.comparison, form.errors) = (2, .related)
            var spec = SeriesSpecification(data: choice, model: .interrupted(form))
            spec.holdout = 5
            return try SeriesFit.fit(spec, columns: Self.programme)
        }?.contains("does not forecast") == true)
    }

    /// Errors that hardly return to zero stay inside the allowed range and give a warning.
    @Test func wanderingErrors() throws {
        // Steps of 1 up or down in an order without a pattern.
        var state: UInt64 = 8, level = 0.0
        let rows = (0..<80).map { i -> [Double] in
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            level += state >> 63 == 1 ? 1 : -1
            return [Double(i), level]
        }
        let f = try fit(table(["t", "y"], rows), "y", "t", start: 40), rho = estimate(f, "Autocorrelation ρ", .arma)
        #expect(rho.value <= 0.999 && rho.value > 0.6)
        #expect(f.estimates.allSatisfy { $0.value.isFinite && ($0.degreesOfFreedom ?? 2) >= 2 })
        #expect((rho.value > 0.95) == f.warnings.contains(.autoregressionNearLimit))
    }
}
