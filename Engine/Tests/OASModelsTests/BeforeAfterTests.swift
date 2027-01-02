import Foundation
import OASCore
import OASData
@testable import OASModels
import Testing

/// Docs/Maths.md, section 34.
@Suite struct BeforeAfterTests {
    static let zones = try! TextTable.read(contentsOf: dataFolder.appending(path: "zones.csv")).columns
    private static let july = TimePeriod.month.start(of: 12 * 2022 + 6)

    private func table(_ headers: [String], _ rows: [[String]]) throws -> [DataColumn] {
        try TextTable.read(Data(([headers] + rows).map { $0.joined(separator: ",") }.joined(separator: "\n").utf8), name: "t.csv").columns
    }

    private func specification(_ family: ModelFamily = .linear, _ outcome: String = "speed", _ columns: [DataColumn] = zones, _ set: (inout BeforeAfterForm) -> Void = { _ in }) -> ModelSpecification {
        func at(_ name: String) -> Int { columns.first { $0.name == name }!.id }
        var spec = ModelSpecification(family: family, outcome: at(outcome), event: family.isBinary ? "yes" : nil, predictors: []), form = BeforeAfterForm(group: at("cameras"), treated: "yes", time: at("quarter"))
        (form.start, form.unit, spec.cluster) = (Self.july, at("zone"), at("zone"))
        set(&form)
        spec.beforeAfter = form
        return spec
    }

    private func problem(_ run: () throws -> Void) -> BeforeAfterProblem? {
        do { try run(); return nil } catch ModelError.beforeAfter(let p) { return p } catch { return nil }
    }

    /// Without other variables the effect is the difference of the differences of the four means.
    @Test func fourMeans() throws {
        let r = try FittedModel(specification(), columns: Self.zones).beforeAfter!
        func mean(_ t: Bool, _ a: Bool) -> Double { r.cells.first { $0.isTreated == t && $0.isAfter == a }!.mean }
        #expect(abs(r.effect.value - (mean(true, true) - mean(true, false) - mean(false, true) + mean(false, false))) < 1e-10)
        #expect(abs(r.expected + r.effect.value - mean(true, true)) < 1e-10)
        #expect(r.treatedUnits == 12 && r.otherUnits == 18 && r.periodsBefore == 6 && r.periods.count == 10 && r.periods[6].label == "2022 Q3")
        let counts = try FittedModel(specification(.poisson, "crashes"), columns: Self.zones).beforeAfter!
        func count(_ t: Bool, _ a: Bool) -> Double { counts.cells.first { $0.isTreated == t && $0.isAfter == a }!.mean }
        #expect(abs(counts.ratio!.value - count(true, true) / count(true, false) / (count(false, true) / count(false, false))) < 1e-9)
    }

    /// With the same periods for all units, levels for units and periods leave the effect as it is.
    @Test func levelsKeepTheEffectOfAFullPanel() throws {
        let rows = (0..<12).flatMap { u in (0..<6).map { t in [u, t] } }.map { p -> [String] in
            let (u, t) = (p[0], p[1]), y = Double((u * 7 + t * 5 + u * t) % 11) + (u < 5 && t >= 3 ? 2 : 0)
            return ["u\(u)", u < 5 ? "yes" : "no", "\(t)", "\(y)"]
        }
        let columns = try table(["zone", "cameras", "quarter", "speed"], rows)
        let plain = try FittedModel(specification(.linear, "speed", columns) { $0.start = 3 }, columns: columns).beforeAfter!
        let levels = try FittedModel(specification(.linear, "speed", columns) { ($0.start, $0.hasPeriodEffects, $0.hasUnitEffects) = (3, true, true) }, columns: columns)
        #expect(abs(plain.effect.value - levels.beforeAfter!.effect.value) < 1e-10)
        // The levels of units that lie within their clusters do not count, so the errors differ only by the periods: k = 4 against 7.
        #expect(abs(levels.beforeAfter!.effect.standardError / plain.effect.standardError - (68.0 / 65).squareRoot()) < 1e-9)
        #expect(levels.coefficients.count { levels.isUnitLevel($0) } == 11)
        #expect(levels.coefficients.allSatisfy { $0.isConstant || levels.isComparisonPart($0) })
    }

    @Test func aTimeWithTwoValues() throws {
        let period = Self.zones.first { $0.name == "period" }!.id
        let a = try FittedModel(specification(.logit, "injury"), columns: Self.zones).beforeAfter!
        let b = try FittedModel(specification(.logit, "injury") { ($0.time, $0.start, $0.after) = (period, nil, "after") }, columns: Self.zones).beforeAfter!
        #expect(abs(a.effect.value - b.effect.value) < 1e-10 && abs(a.effect.standardError - b.effect.standardError) < 1e-10)
        #expect(b.periods.count == 2 && b.gapTest == nil && b.gapTrend == nil && a.gapTest != nil && !a.canTrustGapTest)
    }

    @Test func refusals() throws {
        #expect(problem { _ = try FittedModel(specification { $0.start = nil }, columns: Self.zones) } == .noStart("quarter"))
        #expect(problem { _ = try FittedModel(specification { $0.start = 0 }, columns: Self.zones) } == .nothing(inGroup: "cameras = yes", isAfter: false))
        #expect(problem { _ = try FittedModel(specification(.logit, "injury") { $0.hasUnitEffects = true }, columns: Self.zones) } == .noUnitEffects)
        #expect(problem { _ = try FittedModel(specification { ($0.hasUnitEffects, $0.unit) = (true, nil) }, columns: Self.zones) } == .needsUnit)
        var mixed = specification()
        (mixed.cluster, mixed.effects) = (nil, .randomParameters)
        #expect(problem { _ = try FittedModel(mixed, columns: Self.zones) } == .unsupported)
        // Units that start at different dates, with a group that says whether they have started.
        let rows = (0..<8).flatMap { u in (0..<6).map { t -> [String] in
            let has = t >= 2 + u && u < 4, y = Double((u * 3 + t * t) % 7)
            return ["u\(u)", has ? "yes" : "no", "\(t)", "\(y)"]
        } }
        let columns = try table(["zone", "cameras", "quarter", "speed"], rows)
        #expect(problem { _ = try FittedModel(specification(.linear, "speed", columns) { $0.start = 3 }, columns: columns) } == .groupChanges(group: "cameras", unit: "zone", example: "u0"))
        #expect(throws: ModelError.usedTwice("traffic")) {
            var spec = specification()
            spec.predictors = [.init(column: Self.zones.first { $0.name == "traffic" }!.id)]
            spec.beforeAfter!.time = spec.predictors[0].column
            _ = try FittedModel(spec, columns: Self.zones)
        }
    }

    /// Zone 18 has no crash in any quarter.
    @Test func unitsWithoutEvents() throws {
        let fit = try FittedModel(specification(.poisson, "crashes") { ($0.hasUnitEffects, $0.hasPeriodEffects) = (true, true) }, columns: Self.zones)
        #expect(fit.beforeAfter!.unitsWithoutEvents == 1 && fit.beforeAfter!.treatedUnits! + fit.beforeAfter!.otherUnits! == 29)
        #expect(fit.marginalEffects.isEmpty)
    }

    /// Many dates are put together for the plot, but the start stays where it is.
    @Test func manyDates() throws {
        let rows = (0..<12).flatMap { u in (0..<200).map { d -> [String] in
            let day = ExcelDate(serial: Double(44_927 + d)).description, y = (u * 7 + d * 3 + u * d) % 13
            return ["u\(u)", u < 6 ? "yes" : "no", day, "\(y)"]
        } }
        let columns = try table(["zone", "cameras", "quarter", "speed"], rows)
        let fit = try FittedModel(specification(.linear, "speed", columns) { $0.start = 44_927 + 100 }, columns: columns)
        #expect(fit.beforeAfter!.periods.count <= 60 && fit.beforeAfter!.cells[0].rows == 600 && fit.beforeAfter!.cells[1].rows == 600)
        let starts = BeforeAfterForm.starts(columns[2])
        #expect(starts.count <= 60 && starts.first!.label < starts.last!.label)
    }

    @Test(arguments: [ModelFamily.linear, .poisson]) func opensUnchanged(_ family: ModelFamily) throws {
        let fit = try FittedModel(specification(family, family == .linear ? "speed" : "crashes") { $0.hasUnitEffects = true }, columns: Self.zones)
        let data = try SavedModels(dataName: "zones.csv", models: [.init(name: "One", fit: fit, columns: Self.zones)]).encoded()
        let copy = try #require(SavedModels(data).models[0].fit)
        #expect(copy.beforeAfter!.effect.value == fit.beforeAfter!.effect.value && copy.beforeAfter!.periods.map(\.expected) == fit.beforeAfter!.periods.map(\.expected))
        #expect(copy.coefficients.map(\.value) == fit.coefficients.map(\.value) && copy.specification == fit.specification)
        #expect(copy.design.x.storage == fit.design.x.storage)
    }
}
