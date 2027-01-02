import Foundation
import OASCore
import OASData
@testable import OASModels
import Testing

/// Docs/Maths.md, sections 35 and 36.
@Suite struct CountStudyTests {
    static let sites = try! TextTable.read(contentsOf: dataFolder.appending(path: "programme_sites.csv")).columns

    private func table(_ headers: [String], _ rows: [[String]]) throws -> [DataColumn] {
        try TextTable.read(Data(([headers] + rows).map { $0.joined(separator: ",") }.joined(separator: "\n").utf8), name: "t.csv").columns
    }

    private func form(_ method: CountStudyForm.Method, _ columns: [DataColumn] = sites, _ set: (inout CountStudyForm) -> Void = { _ in }) -> CountStudyForm {
        func at(_ name: String) -> Int { columns.first { $0.name == name }!.id }
        var form = CountStudyForm(method, outcome: at("crashes"), time: at("year"))
        (form.start, form.group, form.treated, form.unit) = (2022, at("programme"), "yes", at("site"))
        set(&form)
        return form
    }

    private func at(_ name: String) -> Int { Self.sites.first { $0.name == name }!.id }

    private func message(_ run: () throws -> Void) -> String? { do { try run(); return nil } catch { return error.localizedDescription } }

    /// 84 and 61 events, and 240 and 262 in the comparison group, by hand.
    @Test func fourCounts() throws {
        let data = try table(["site", "year", "programme", "crashes"], [["A", "2020", "yes", "84"], ["A", "2023", "yes", "61"], ["B", "2020", "no", "240"], ["B", "2023", "no", "262"]])
        let r = try CountStudy(form(.comparison, data) { $0.start = nil; $0.after = "2023"; $0.unit = nil }, columns: data)
        let expected: Double = 84.0 * 262 / 241
        let v: Double = 1 / 84.0 + 1 / 240.0 + 1 / 262.0
        #expect(abs(r.expected - expected) < 1e-12 && abs(r.expectedVariance - v * expected * expected) < 1e-10)
        #expect(abs(r.effect.ratio - 61 / expected / (1 + v)) < 1e-14)
        #expect(abs(r.effect.upper / r.effect.ratio - exp(1.959963984540054 * (1 / 61.0 + v).squareRoot())) < 1e-12)
        #expect(r.warnings == [.driftUnknown] && r.comparison?.drift == nil)
        // On their own, only the units with the intervention count, or every row if no variable names them.
        let first = try CountStudy(form(.totals, data) { $0.start = nil; $0.after = "2023"; $0.unit = nil }, columns: data)
        #expect(first.before == 84 && first.after == 61 && first.expected == 84 && first.comparison == nil && first.rows == 2)
        #expect(first.periods.allSatisfy { $0.others == nil })
        let all = try CountStudy(form(.totals, data) { $0.start = nil; $0.after = "2023"; $0.unit = nil; $0.group = nil }, columns: data)
        #expect(all.before == 324 && all.after == 323 && all.rows == 4)
    }

    /// The two forms of the variance differ by one factor, and the ratio does not.
    @Test func varianceForms() throws {
        let a = try CountStudy(form(.comparison), columns: Self.sites), b = try CountStudy(form(.comparison) { $0.variance = .manual }, columns: Self.sites)
        #expect(a.effect.ratio == b.effect.ratio)
        let v = a.expectedVariance / (a.expected * a.expected)
        #expect(abs(b.effect.standardError / a.effect.standardError - (1 + v).squareRoot()) < 1e-12)
        #expect(a.effect.lower == b.effect.lower)
    }

    /// A weak model leaves the count, and a certain one leaves the model.
    @Test func weights() throws {
        func run(_ alpha: Double) throws -> CountStudy { try CountStudy(form(.empiricalBayes) { $0.source = .given(expected: at("expected"), alpha: alpha, length: nil) }, columns: Self.sites) }
        let model = try run(1e-12), count = try run(1e12), between = try run(0.4)
        for u in model.units { #expect(abs(u.estimate! / u.modelBefore! - 1) < 1e-9) }
        for u in count.units { #expect(abs(u.estimate! - u.before) < 1e-6) }
        for u in between.units { #expect(u.estimate! >= min(u.before, u.modelBefore!) - 1e-12 && u.estimate! <= max(u.before, u.modelBefore!) + 1e-12) }
        #expect(between.warnings.contains(.withoutModelError) && between.modelVariance == nil && between.model == nil)
    }

    /// (291) against the change of the expected total when the parameters of the reference model move.
    @Test func modelError() throws {
        let source = CountStudyForm.Source.fitted(predictors: [.init(column: at("log_volume"))], hasPeriodLevels: false, hasModelError: true)
        let r = try CountStudy(form(.empiricalBayes) { $0.source = source }, columns: Self.sites), fit = r.model!
        let p = fit.parameters, volume = Self.sites[at("log_volume")].numbers!, years = Self.sites[at("year")].numbers!, counts = Self.sites[at("crashes")].numbers!, sites = Self.sites[at("site")].levelIndices
        func total(_ p: [Double]) -> Double {
            r.units.reduce(0) { sum, u in
                let own = volume.indices.filter { sites[$0] == u.id && counts[$0] != nil }
                func mean(_ after: Bool) -> Double { own.filter { (years[$0]! >= 2022) == after }.reduce(0) { $0 + exp(p[0] + p[1] * volume[$1]! + (after ? p[2] : 0)) } }
                let shape = exp(-p[3])
                return sum + mean(true) * (shape + u.before) / (shape + mean(false))
            }
        }
        #expect(abs(total(p) / r.expected - 1) < 1e-10)
        let g = p.indices.map { j in
            var high = p, low = p
            high[j] += 1e-5; low[j] -= 1e-5
            return (total(high) - total(low)) / 2e-5
        }
        #expect(abs(quadraticForm(g, fit.covariance) / r.modelVariance! - 1) < 1e-6)
        let usual = try CountStudy(form(.empiricalBayes) { $0.source = .fitted(predictors: [.init(column: at("log_volume"))], hasPeriodLevels: false, hasModelError: false) }, columns: Self.sites)
        #expect(abs(usual.expectedVariance + r.modelVariance! - r.expectedVariance) < 1e-8 * r.expectedVariance && usual.expected == r.expected)
    }

    private func early(_ names: [String] = ["log_volume"], error: Bool = true) -> CountStudyForm.Source { .fittedBefore(predictors: names.map { .init(column: at($0)) }, hasModelError: error) }

    /// (292) to (294) against totals and numerical slopes from the parameters of the model.
    @Test func rowsBeforeTheStart() throws {
        let r = try CountStudy(form(.empiricalBayes) { $0.source = early() }, columns: Self.sites), fit = r.model!, trend = try #require(r.trend)
        let volume = Self.sites[at("log_volume")].numbers!, years = Self.sites[at("year")].numbers!, counts = Self.sites[at("crashes")].numbers!
        let sites = Self.sites[at("site")].levelIndices, programme = Self.sites[at("programme")]
        let complete = volume.indices.filter { counts[$0] != nil }, treated = Set(r.units.map(\.id))
        #expect(fit.coefficients.count == 2)
        // The expected number of a group without the trend, and the variance behind it.
        func usual(_ p: [Double], isTreated: Bool) -> (total: Double, variance: Double) {
            let rows = Dictionary(grouping: complete.filter { (programme.text(row: $0) == "yes") == isTreated }) { sites[$0]! }
            let shape = exp(-p[2])
            return rows.reduce((0, 0)) { sum, unit in
                if isTreated, !treated.contains(unit.key) { return sum }
                let early = unit.value.filter { years[$0]! < 2022 }, late = unit.value.filter { years[$0]! >= 2022 }
                if early.isEmpty { return sum }
                func mean(_ rows: [Int]) -> Double { rows.reduce(0) { $0 + exp(p[0] + p[1] * volume[$1]!) } }
                let level = (shape + early.reduce(0) { $0 + counts[$1]! }) / (shape + mean(early))
                return (sum.0 + mean(late) * level, sum.1 + mean(late) * mean(late) * level / (shape + mean(early)))
            }
        }
        let p = fit.parameters, own = usual(p, isTreated: true), others = usual(p, isTreated: false)
        #expect(abs(trend.usual / others.total - 1) < 1e-10)
        #expect(abs(r.expected / (trend.after / others.total * own.total) - 1) < 1e-10)
        #expect(abs(r.units.reduce(0) { $0 + $1.expected } / r.expected - 1) < 1e-12)
        let h = p.indices.map { j in
            var high = p, low = p
            high[j] += 1e-5; low[j] -= 1e-5
            func ratio(_ p: [Double]) -> Double { log(usual(p, isTreated: true).total / usual(p, isTreated: false).total) }
            return (ratio(high) - ratio(low)) / 2e-5
        }
        let model = quadraticForm(h, fit.covariance), v = own.variance / (own.total * own.total) + 1 / trend.after + others.variance / (others.total * others.total)
        #expect(abs(r.modelVariance! / (r.expected * r.expected) / model - 1) < 1e-5)
        #expect(abs(r.expectedVariance / (r.expected * r.expected) / (v + model) - 1) < 1e-6)
        let exact = try CountStudy(form(.empiricalBayes) { $0.source = early(error: false) }, columns: Self.sites)
        #expect(exact.expected == r.expected && exact.modelVariance == nil && exact.warnings.contains(.withoutModelError))
        #expect(abs(exact.expectedVariance / (r.expected * r.expected) / v - 1) < 1e-9)
    }

    /// Whatever changes the counts of everybody else after the start goes straight into the expected number, and the model does not see it.
    @Test func commonTrend() throws {
        let years = Self.sites[at("year")].numbers!, programme = Self.sites[at("programme")]
        let doubled = Self.sites.map { c in
            guard c.name == "crashes" else { return c }
            var d = DataColumn(id: c.id, name: c.name, cells: c.cells.indices.map { i in
                guard let x = c.numbers![i], years[i]! >= 2022, programme.text(row: i) != "yes" else { return c.cells[i] }
                return .number(2 * x)
            })
            d.setKind(c.kind)
            return d
        }
        let form = form(.empiricalBayes) { $0.source = early() }
        let a = try CountStudy(form, columns: Self.sites), b = try CountStudy(form, columns: doubled)
        #expect(a.model!.parameters == b.model!.parameters)
        #expect(abs(b.expected / a.expected - 2) < 1e-12)
    }

    /// Units seen on one side only are left out, except as reference.
    @Test func incompleteUnits() throws {
        #expect(try CountStudy(form(.comparison), columns: Self.sites).unitsLeftOut == 2)
        // The one without the intervention is not part of the study here.
        let alone = try CountStudy(form(.totals), columns: Self.sites)
        #expect(alone.unitsLeftOut == 1 && alone.units.count == 19)
        let r = try CountStudy(form(.empiricalBayes) { $0.source = .fitted(predictors: [], hasPeriodLevels: true, hasModelError: true) }, columns: Self.sites)
        #expect(r.unitsLeftOut == 1 && r.units.count == 19 && r.rowsLeftOut == 2)
        #expect(r.periods.count == 7 && r.periods[4].isAfter && !r.periods[3].isAfter)
    }

    @Test func problems() throws {
        #expect(message { _ = try CountStudy(form(.empiricalBayes), columns: Self.sites) }?.contains("expected numbers") == true)
        #expect(message { _ = try CountStudy(form(.comparison) { $0.outcome = at("expected") }, columns: Self.sites) }?.contains("whole numbers") == true)
        #expect(message { _ = try CountStudy(form(.comparison) { $0.exposure = at("crashes") }, columns: Self.sites) } != nil)
        #expect(message { _ = try CountStudy(form(.comparison) { $0.start = 2018 }, columns: Self.sites) }?.contains("before") == true)
        #expect(message { _ = try CountStudy(form(.empiricalBayes) { $0.source = .given(expected: at("expected"), alpha: 0, length: nil) }, columns: Self.sites) }?.contains("above 0") == true)
        let none = try table(["site", "year", "programme", "crashes"], [["A", "2020", "yes", "4"], ["A", "2023", "yes", "0"], ["B", "2020", "no", "4"], ["B", "2023", "no", "6"]])
        #expect(message { _ = try CountStudy(form(.comparison, none) { $0.start = nil; $0.after = "2023" }, columns: none) }?.contains("no events after") == true)
        // Nothing after the start among the others, so there is no trend.
        let silent = try table(["site", "year", "programme", "crashes"], (0..<40).flatMap { i in
            [2020, 2023].map { y in ["S\(i)", "\(y)", i < 5 ? "yes" : "no", "\(y == 2023 && i >= 5 ? 0 : (i * i) % 11)"] }
        })
        #expect(message { _ = try CountStudy(form(.empiricalBayes, silent) { $0.start = nil; $0.after = "2023"; $0.source = .fittedBefore(predictors: [], hasModelError: true) }, columns: silent) }?.contains("no general trend") == true)
        // A category that no reference unit has.
        let odd = try table(["site", "year", "programme", "crashes", "kind"], (0..<40).flatMap { i in
            [2020, 2023].map { y in ["S\(i)", "\(y)", i < 5 ? "yes" : "no", "\((i * 7 + y) % 11)", i == 0 ? "x" : i % 2 == 0 ? "y" : "z"] }
        })
        let source = CountStudyForm.Source.fitted(predictors: [.init(column: 4, reference: "y")], hasPeriodLevels: false, hasModelError: true)
        #expect(message { _ = try CountStudy(form(.empiricalBayes, odd) { $0.start = nil; $0.after = "2023"; $0.source = source }, columns: odd) }?.contains("No reference unit has kind = x") == true)
    }
}
