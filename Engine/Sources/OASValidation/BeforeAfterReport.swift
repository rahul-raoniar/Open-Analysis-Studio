import Foundation
import OASCore
import OASData
import OASModels

/// Difference-in-differences, in Validation/validate_before_after.R and validate_before_after.py.
func beforeAfterReport(_ folder: URL, _ method: Optimizer.Method, _ backend: any LinearAlgebraBackend, _ out: (String, Double) -> Void) throws {
    let columns = try TextTable.read(contentsOf: folder.appending(path: "zones.csv")).columns
    func at(_ name: String) -> Int { columns.first { $0.name == name }!.id }
    func report(_ name: String, _ family: ModelFamily, _ outcome: String, _ more: [String] = [], periods: Bool = false, zones: Bool = false, cluster: String? = "zone", exposure: String? = nil,
                isTwoPeriods: Bool = false) throws {
        var spec = ModelSpecification(family: family, outcome: at(outcome), event: family.isBinary ? "yes" : nil, exposure: exposure.map(at), predictors: more.map { .init(column: at($0)) })
        var form = BeforeAfterForm(group: at("cameras"), treated: "yes", time: at(isTwoPeriods ? "period" : "quarter"))
        if isTwoPeriods { form.after = "after" } else { form.start = TimePeriod.month.start(of: 12 * 2022 + 6) }
        (form.unit, form.hasPeriodEffects, form.hasUnitEffects) = (at("zone"), periods, zones)
        (spec.beforeAfter, spec.cluster) = (form, cluster.map(at))
        let fit = try FittedModel(spec, columns: columns, backend: backend, method: method), result = fit.beforeAfter!
        func put(_ key: String, _ x: Double?) { if let x { out("\(name).\(key)", x) } }
        func show(_ key: String, _ e: BeforeAfterResult.Effect?) {
            guard let e else { return }
            put(key, e.value); put(key + ".se", e.standardError); put(key + ".p", e.pValue); put(key + ".lower", e.lower); put(key + ".upper", e.upper)
        }
        show("coefficient", result.coefficient)
        for v in more { put("se[\(v)]", fit.coefficients.first { $0.variable == v }?.standardError) }
        show("effect", result.effect)
        show("ratio", result.ratio)
        put("expected", result.expected)
        for c in result.cells {
            let key = "[\(c.isTreated ? 1 : 0)\(c.isAfter ? 1 : 0)]"
            put("rows" + key, Double(c.rows))
            put("mean" + key, c.mean)
        }
        guard !isTwoPeriods else { return }
        for q in [1, 7, 10] {
            let p = result.periods[q - 1]
            put("treated[\(q)]", p.treated); put("others[\(q)]", p.others); put("expected[\(q)]", p.expected)
        }
        show("trend", result.gapTrend)
        put("gap", result.gapTest?.statistic)
        put("gap.p", result.gapTest?.pValue)
    }
    try report("linear", .linear, "speed", ["traffic"])
    try report("linear.simple", .linear, "speed")
    try report("linear.both", .linear, "speed", ["traffic"], periods: true, zones: true)
    try report("linear.district", .linear, "speed", ["traffic"], zones: true, cluster: "district")
    try report("linear.independent", .linear, "speed", ["traffic"], periods: true, cluster: nil)
    try report("logit", .logit, "injury", ["traffic"], periods: true)
    try report("probit", .probit, "injury", ["traffic"])
    try report("poisson", .poisson, "crashes", ["traffic"], exposure: "length")
    try report("poisson.both", .poisson, "crashes", ["traffic"], periods: true, zones: true)
    try report("poisson.independent", .poisson, "crashes", cluster: nil, exposure: "length")
    try report("negativeBinomial", .negativeBinomial, "crashes", ["traffic"], periods: true, exposure: "length")
}
