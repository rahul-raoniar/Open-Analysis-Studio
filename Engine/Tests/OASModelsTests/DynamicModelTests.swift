import Foundation
import OASCore
import OASData
@testable import OASModels
import Testing

@Suite struct DynamicModelTests {
    static let demand = try! TextTable.read(contentsOf: dataFolder.appending(path: "demand.csv")).columns
    static let series = try! TextTable.read(contentsOf: dataFolder.appending(path: "series.csv")).columns

    private func fit(_ columns: [DataColumn], _ value: String, _ predictors: [String], _ model: SeriesModel, horizon: Int = 12, holdout: Int = 0) throws -> SeriesFit {
        func at(_ name: String) -> Int { columns.first { $0.name == name }!.id }
        var c = SeriesChoice(value: at(value), time: at("month"))
        c.predictors = predictors.map(at)
        var s = SeriesSpecification(data: c, model: model)
        (s.horizon, s.holdout) = (horizon, holdout)
        return try SeriesFit.fit(s, columns: columns)
    }

    private func table(_ headers: [String], _ rows: [[Double]]) throws -> [DataColumn] {
        try TextTable.read(Data(([headers.joined(separator: ",")] + rows.map { $0.map { "\($0)" }.joined(separator: ",") }).joined(separator: "\n").utf8), name: "t.csv").columns
    }

    /// Without lags these are the standard errors of White (1980) with a correction for n − k.
    @Test func neweyWestWithoutLagsIsWhite() throws {
        let f = try fit(Self.series, "effect", ["stable"], .neweyWest(lags: 0)), x = f.data.predictors[0], n = Double(x.count), mean = x.reduce(0, +) / n
        let spread = x.reduce(0) { $0 + ($1 - mean) * ($1 - mean) }, e = f.residuals.map { $0! }
        let v = zip(x, e).reduce(0) { $0 + pow(($1.0 - mean) * $1.1, 2) } / (spread * spread) * n / (n - 2)
        #expect(abs(f.estimates[1].standardError! - v.squareRoot()) < 1e-12)
        #expect(f.forecasts.isEmpty)
        #expect(f.warnings.isEmpty)
    }

    /// An error correction model is an ARDL model in other words, so both fit equally well if the long-run relation is estimated freely.
    @Test func longRunEffectsSolveTheModel() throws {
        let f = try fit(Self.demand, "trips", ["price", "warmth"], .ardl(p: 1, q: [0, 0]), horizon: 200)
        let b = f.estimates.filter { $0.part == .regression }.map(\.value), long = f.estimates.filter { $0.part == .longRun }.map(\.value)
        for i in 0..<3 { #expect(abs(long[i] - b[i == 0 ? 0 : i + 1] / (1 - b[1])) < 1e-9 * abs(long[i])) }
        // Far ahead, with the predictors held, the forecast is the long-run relation.
        let x = (0..<2).map { f.data.predictor($0, at: 1000) }
        #expect(abs(f.forecasts.last!.mean - (long[0] + long[1] * x[0] + long[2] * x[1])) < 1e-8)
    }

    @Test func automaticChoiceIsTheBestOfAll() throws {
        let f = try fit(Self.series, "effect", ["stable"], .automaticARDL(most: 2))
        #expect(f.tried == 6)
        #expect(f.candidates.map(\.aicc) == f.candidates.map(\.aicc).sorted())
        guard case .ardl(let p, let q) = f.model else { Issue.record("not an ARDL model"); return }
        #expect(f.candidates[0].name == "ARDL(\(p), \(q[0]))")
    }

    /// One exact step: y closes half of the gap to 2 + 3x each time, and the errors are tiny.
    @Test func errorCorrectionFindsTheRelation() throws {
        var x = 10.0, y = 32.0, rows: [[Double]] = []
        for t in 1...120 {
            rows.append([Double(t), y, x])
            let gap = y - 2 - 3 * x, noise = 0.01 * sin(Double(t * t) * 1.7)
            x += sin(Double(t) * 2.3) + 0.5 * cos(Double(t) * 0.7)
            y += -0.5 * gap + noise
        }
        let f = try fit(try table(["month", "y", "x"], rows), "y", ["x"], .errorCorrection(lags: 0))
        let pull = try #require(f.estimates.first { $0.part == .adjustment })
        #expect(abs(pull.value + 0.5) < 0.1)
        #expect(f.forecasts.count == 12)
    }

    /// Published limits for one series more than the predictors, and the order of the limits.
    @Test func boundsRise() throws {
        #expect(DynamicFit.bounds.count == 10)
        for row in DynamicFit.bounds {
            #expect(row.allSatisfy { $0.0 < $0.1 })
            #expect(row[0].0 < row[1].0 && row[1].0 < row[2].0 && row[0].1 < row[1].1 && row[1].1 < row[2].1)
        }
        let check = try #require(try fit(Self.series, "effect", ["stable"], .ardl(p: 1, q: [2])).checks.first { $0.kind == .bounds })
        #expect(check.limits.count == 3)
        #expect(check.limits[1].level == 0.05 && check.limits[1].integrated == 5.722)
    }

    @Test func problemsAreExplained() throws {
        func message(_ work: () throws -> SeriesFit) -> String? { do { _ = try work(); return nil } catch { return (error as? SeriesProblem)?.message } }
        #expect(message { try fit(Self.series, "effect", [], .neweyWest(lags: nil)) }?.contains("at least one predictor") == true)
        #expect(message { try fit(Self.series, "effect", ["stable"], .neweyWest(lags: nil), holdout: 5) }?.contains("does not forecast") == true)
        #expect(message { try fit(Self.series, "effect", ["stable"], .neweyWest(lags: 500)) }?.contains("too short") == true)
        #expect(message { try fit(Self.series, "effect", ["stable"], .ardl(p: 90, q: [90])) }?.contains("too short") == true)
        #expect(message { try fit(Self.series, "effect", ["stable"], .ardl(p: 200, q: [0])) }?.contains("too short") == true)
        #expect(message { try fit(Self.series, "effect", ["stable"], .errorCorrection(lags: 400)) }?.contains("too short") == true)
        #expect(message { try fit(Self.series, "effect", ["stable", "walk", "rising", "bursts", "follower", "count"], .automaticARDL(most: 8)) }?.contains("fewer lags") == true)
        let same = try table(["month", "y", "a", "b"], (1...40).map { let t = Double($0); return [t, sin(t * 1.3) + 5, cos(t), 2 * cos(t)] })
        #expect(message { try fit(same, "y", ["a", "b"], .ardl(p: 1, q: [0, 0])) }?.contains("exact combinations") == true)
        let exact = try table(["month", "y", "a"], (1...40).map { let t = Double($0); return [t, 3 * t, t] })
        #expect(message { try fit(exact, "y", ["a"], .neweyWest(lags: nil)) }?.contains("exactly") == true)
    }
}
