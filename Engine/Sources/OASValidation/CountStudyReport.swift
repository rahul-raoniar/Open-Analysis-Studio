import Foundation
import OASCore
import OASData
import OASModels

/// Counts before and after, in Validation/validate_count_studies.R and validate_count_studies.py.
func countStudyReport(_ folder: URL, _ method: Optimizer.Method, _ backend: any LinearAlgebraBackend, _ out: (String, Double) -> Void) throws {
    let columns = try TextTable.read(contentsOf: folder.appending(path: "programme_sites.csv")).columns
    func at(_ name: String) -> Int { columns.first { $0.name == name }!.id }
    func report(_ name: String, _ kind: CountStudyForm.Method, exposure: Bool = true, units: Bool = true, isManual: Bool = false, isNormal: Bool = false, confidence: Double = 0.95, _ source: CountStudyForm.Source? = nil) throws {
        var form = CountStudyForm(kind, outcome: at("crashes"), time: at("year"))
        (form.start, form.group, form.treated, form.source, form.confidence) = (2022, at("programme"), "yes", source, confidence)
        if exposure { form.exposure = at("months") }
        if units { form.unit = at("site") }
        if isManual { form.variance = .manual }
        if isNormal { form.limits = .normal }
        // Without a comparison group only the sites with the programme belong in the data.
        let programme = columns[at("programme")]
        let own = kind != .totals ? columns : columns.map { c in
            var d = DataColumn(id: c.id, name: c.name, cells: c.cells.indices.filter { programme.text(row: $0) == "yes" }.map { c.cells[$0] })
            d.setKind(c.kind)
            return d
        }
        let r = try CountStudy(form, columns: own, backend: backend, method: method)
        func put(_ key: String, _ x: Double?) { if let x { out("\(name).\(key)", x) } }
        if kind == .empiricalBayes {
            let site = r.units.first { $0.name == "S13" } ?? r.units[1]
            put("constant", r.model?.coefficients[0].value); put("constant.se", r.model?.coefficients[0].standardError)
            put("site.before", site.modelBefore); put("site.ahead", site.modelAfter); put("site.weight", site.weight); put("site.estimate", site.estimate); put("site.expected", site.expected)
            put("extra", r.modelVariance ?? 0); put("alpha", r.alpha)
            put("expected[2018]", r.periods[0].expected); put("expected[2023]", r.periods[5].expected)
        }
        if let t = r.trend { put("trend", t.change); put("usual", t.usual) }
        if let c = r.comparison { put("change", c.change); put("odds", c.drift?.mean); put("odds.lower", c.drift?.lower); put("drift", c.drift?.variance) }
        put("observed", r.after); put("count", r.before); put("total", r.expected); put("variance", r.expectedVariance)
        put("ratio", r.effect.ratio); put("ratio.se", r.effect.standardError); put("lower", r.effect.lower); put("upper", r.effect.upper); put("p", r.effect.pValue)
        put("rate[2018]", r.periods[0].treated)
    }
    func fitted(_ more: [(String, String?)], years: Bool = false, error: Bool = true) -> CountStudyForm.Source {
        .fitted(predictors: more.map { .init(column: at($0.0), reference: $0.1) }, hasPeriodLevels: years, hasModelError: error)
    }
    try report("totals", .totals)
    try report("totals.together", .totals, exposure: false, units: false, isNormal: true)
    try report("comparison", .comparison)
    try report("comparison.manual", .comparison, exposure: false, isManual: true, isNormal: true, confidence: 0.9)
    try report("comparison.together", .comparison, units: false)
    try report("bayes", .empiricalBayes, fitted([("log_volume", nil), ("terrain", "flat"), ("length", nil)]))
    try report("bayes.years", .empiricalBayes, isNormal: true, fitted([("log_volume", nil)], years: true))
    try report("bayes.usual", .empiricalBayes, exposure: false, fitted([("log_volume", nil)], error: false))
    func early(_ more: [(String, String?)], error: Bool = true) -> CountStudyForm.Source { .fittedBefore(predictors: more.map { .init(column: at($0.0), reference: $0.1) }, hasModelError: error) }
    try report("bayes.early", .empiricalBayes, early([("log_volume", nil), ("terrain", "flat"), ("length", nil)]))
    try report("bayes.early.usual", .empiricalBayes, exposure: false, isManual: true, isNormal: true, early([("log_volume", nil)], error: false))
    try report("bayes.given", .empiricalBayes, .given(expected: at("expected"), alpha: 0.4, length: nil))
    try report("bayes.length", .empiricalBayes, isManual: true, isNormal: true, .given(expected: at("expected"), alpha: 0.5, length: at("length")))
}
