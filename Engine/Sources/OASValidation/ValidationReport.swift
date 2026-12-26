import Foundation
import OASCore
import OASData
import OASModels

/// Every engine quantity that is compared with R and Python, as key-value pairs.
/// The same analyses are written independently in Validation/validate.R and validate.py.
public func validationReport(
    dataFolder: URL, method: Optimizer.Method, backend: any LinearAlgebraBackend
) throws -> [(key: String, value: Double)] {
    var results: [(key: String, value: Double)] = []
    func out(_ key: String, _ value: Double) { results.append((key, value)) }
    func load(_ name: String) throws -> DataTable {
        let workbook = try ExcelWorkbook(contentsOf: dataFolder.appending(path: name))
        return try DataTable(workbook: workbook, sheet: workbook.sheets[0])
    }
    let table = try load("crashes.xlsx")

    // Data summary
    out("data.rows", Double(table.rowCount))
    for column in table.columns {
        out("data.\(column.name).missing", Double(column.missingCount))
        if let numbers = column.numbers {
            let x = numbers.compactMap { $0 }, n = Double(x.count)
            let mean = x.reduce(0, +) / n
            out("data.\(column.name).mean", mean)
            out("data.\(column.name).sd", (x.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / (n - 1)).squareRoot())
        } else if column.kind == .date {
            out("data.\(column.name).sum", column.cells.reduce(0) {
                if case .date(let date) = $1 { $0 + date.serial } else { $0 }
            })
        } else {
            for (i, level) in column.levels.enumerated() {
                out("data.\(column.name).n[\(level)]", Double(column.levelIndices.count { $0 == i }))
            }
        }
    }

    // Descriptive statistics
    for name in ["crashes", "segments", "incidents", "intersections", "longley"] {
        for column in try load("\(name).xlsx").columns where column.kind != .date {
            func put(_ key: String, _ value: Double) { out("describe.\(name).\(column.name).\(key)", value) }
            guard let summary = column.numericSummary else {
                for (level, count) in zip(column.levels, column.levelCounts) { put("n[\(level)]", Double(count)) }
                continue
            }
            put("n", Double(summary.count))
            put("mean", summary.mean)
            put("sd", summary.standardDeviation!)
            put("min", summary.minimum)
            put("q1", summary.lowerQuartile)
            put("median", summary.median)
            put("q3", summary.upperQuartile)
            put("max", summary.maximum)
            put("skewness", summary.skewness!)
        }
    }

    // Matrix layer
    let hilbert = Matrix(columns: (0..<6).map { j in (0..<6).map { i in 1 / Double(i + j + 1) } })
    let inverse = try LinearAlgebra.inversePositiveDefinite(hilbert, backend: backend)
    let eigenvalues = try backend.symmetricEigen(hilbert).values
    let factor = backend.cholesky(hilbert)!
    for i in 0..<6 {
        out("matrix.eigenvalue[\(i + 1)]", eigenvalues[i])
        out("matrix.cholesky[\(i + 1);\(i + 1)]", factor[i, i])
        out("matrix.inverse[\(i + 1);\(i + 1)]", inverse[i, i])
    }
    let t = (1...20).map(Double.init)
    let powers = Matrix(columns: (0..<6).map { j in t.map { pow($0 / 10, Double(j)) } })
    guard case .solved(let ls) = try LinearAlgebra.leastSquares(
        x: powers, y: t.map { sin($0) + $0 / 10 }, backend: backend) else { fatalError("collinear") }
    for j in 0..<6 {
        out("matrix.leastsquares.coef[\(j)]", ls.coefficients[j])
        out("matrix.leastsquares.xtxinv[\(j)]", ls.inverseCrossProduct[j, j])
    }

    // Models
    func report(_ name: String, _ table: DataTable, _ family: ModelFamily, outcome: String, event: String? = nil,
                order: [String] = [], base: String? = nil, status: String? = nil, group: String? = nil, effects: RandomEffects = .none, exposure: String? = nil,
                second: [(name: String, reference: String?, at: FittedModel.Value)] = [],
                _ predictors: [(name: String, reference: String?, at: FittedModel.Value)]) throws {
        func put(_ key: String, _ value: Double) { out("\(name).\(key)", value) }
        var spec = ModelSpecification(
            family: family, outcome: table[outcome]!.id, event: event,
            order: order, baseOutcome: base, status: status.map { table[$0]!.id },
            group: group.map { table[$0]!.id }, exposure: exposure.map { table[$0]!.id },
            predictors: predictors.map { .init(column: table[$0.name]!.id, reference: $0.reference) },
            secondPredictors: second.map { .init(column: table[$0.name]!.id, reference: $0.reference) })
        spec.effects = effects
        let fit = try FittedModel(spec, columns: table.columns, backend: backend, method: method)
        put("n", Double(fit.observations))
        put("loglik", fit.logLikelihood)
        put("loglik.null", fit.nullLogLikelihood)
        put("aic", fit.aic)
        put("bic", fit.bic)
        put("overall.stat", fit.overallTest!.statistic)
        put("overall.p", fit.overallTest!.pValue)
        if let r = fit.pseudoRSquared { put("pseudo.r2", r) }
        if let area = fit.areaUnderROC { put("auc", area) }
        if let ratio = fit.pearsonDispersion { put("pearson", ratio) }
        if family.isLeastSquares {
            put("r2", fit.rSquared!)
            put("adj.r2", fit.adjustedRSquared!)
            put("sigma", fit.residualStandardError!)
        }
        if let share = fit.shareCorrect { put("share.correct", share) }
        for (count, share) in fit.countShares(upTo: 3).enumerated() { put("count.share[\(count)]", share) }
        if let share = fit.intraclassCorrelation {
            put("icc", share)
            if let limits = fit.intraclassLimits {
                put("icc.lower", limits.lower)
                put("icc.upper", limits.upper)
            }
        }
        for g in fit.groupEffects.prefix(5) { put("group[\(g.name)]", g.value) }
        if let curves = fit.survival {
            for time in [10.0, 30, 60] {
                put("km[\(Int(time))]", curves.observed.last { $0.time <= time }!.share)
                put("survival[\(Int(time))]", curves.fitted.last { $0.time <= time }!.share)
            }
        }
        func label(_ e: Estimate) -> String {
            "[" + (e.category.map { "\($0):" } ?? "") + e.variable + (e.level.map { "=\($0)" } ?? "") + "]"
        }
        for e in fit.coefficients {
            put("coef" + label(e), e.value)
            put("se" + label(e), e.standardError)
            put("stat" + label(e), e.statistic)
            put("p" + label(e), e.pValue)
            put("lower" + label(e), e.lower)
            put("upper" + label(e), e.upper)
        }
        for e in fit.secondCoefficients {
            put("second.coef" + label(e), e.value)
            put("second.se" + label(e), e.standardError)
        }
        for d in fit.secondDiagnostics {
            put("second.test.stat[\(d.name)]", d.test.statistic)
            put("second.test.p[\(d.name)]", d.test.pValue)
        }
        if let share = fit.extraZeroShare { put("extra.zeros", share) }
        for e in fit.extraParameters {
            let kind = switch e.kind {
            case .cutpoint(let below, let above): "\(below)|\(above)"
            default: "\(e.kind)"
            }
            put("extra[\(kind)]", e.value)
            put("extra.se[\(kind)]", e.standardError)
            put("extra.lower[\(kind)]", e.lower)
            put("extra.upper[\(kind)]", e.upper)
        }
        if let test = fit.extraTest {
            put("extra.stat", test.statistic)
            put("extra.p", test.pValue)
        }
        for d in fit.diagnostics {
            put("test.stat[\(d.name)]", d.test.statistic)
            put("test.p[\(d.name)]", d.test.pValue)
            put("vif[\(d.name)]", d.vif!)
        }
        for e in fit.marginalEffects {
            put("ame" + label(e), e.value)
            put("ame.se" + label(e), e.standardError)
        }
        var values = Dictionary((predictors + second).map { (table[$0.name]!.id, $0.at) }, uniquingKeysWith: { a, _ in a })
        if let exposure { values[table[exposure]!.id] = .number(2) }
        let p = try fit.predict(values)
        for c in p.categories {
            put("predict[\(c.category)]", c.value)
            put("predict.lower[\(c.category)]", c.lower)
            put("predict.upper[\(c.category)]", c.upper)
        }
        guard p.categories.isEmpty else { return }
        put("predict", p.value)
        put("predict.lower", p.lower)
        put("predict.upper", p.upper)
        if let observation = p.observation {
            put("predict.new.lower", observation.lowerBound)
            put("predict.new.upper", observation.upperBound)
        }
    }

    try report("linear.speeds", load("speeds.xlsx"), .linear, outcome: "speed85", [
        ("speed_limit", nil, .number(80)), ("lane_width", nil, .number(3.5)), ("heavy_share", nil, .number(10)),
        ("road_type", "Rural", .level("Urban")), ("median", "No", .level("Yes")),
    ])
    let longley = try load("longley.xlsx")
    try report("linear.longley", longley, .linear, outcome: "Employed",
               longley.columns.filter { $0.name != "Employed" }.map { ($0.name, nil, .number($0.numbers![15]!)) })
    for family in [ModelFamily.logit, .probit] {
        try report("\(family.rawValue).injury", table, family, outcome: "injury", event: "1", [
            ("speed_limit", nil, .number(80)), ("aadt", nil, .number(20000)), ("lane_width", nil, .number(3.5)),
            ("lighting", "Daylight", .level("Dark - unlit")), ("helmet", "No", .level("Yes")),
        ])
        // Few distinct values, so that many rows share a probability.
        try report("\(family.rawValue).ties", table, family, outcome: "injury", event: "1", [
            ("speed_limit", nil, .number(80)), ("helmet", "No", .level("Yes")),
            ("severity", "Fatal", .level("Serious")),
        ])
    }
    let segments = try load("segments.xlsx")
    for (name, family) in [("poisson", ModelFamily.poisson), ("nb", .negativeBinomial), ("lindley", .poissonLindley)] {
        for (suffix, exposure) in [("exposure", "length_km"), ("plain", nil)] {
            try report("\(name).\(suffix)", segments, family, outcome: "crashes", exposure: exposure, [
                ("aadt_thousands", nil, .number(8)), ("curvature", nil, .number(3)),
                ("surface", "Dry", .level("Poor")), ("shoulder", "No", .level("Yes")),
            ])
        }
    }
    for (name, family) in [("ologit", ModelFamily.orderedLogit), ("oprobit", .orderedProbit), ("mlogit", .multinomial)] {
        try report("\(name).severity", table, family, outcome: "severity",
                   order: ["No injury", "Minor", "Serious", "Fatal"], base: "No injury", [
            ("speed_limit", nil, .number(80)), ("aadt", nil, .number(20000)),
            ("lighting", "Daylight", .level("Dark - unlit")), ("helmet", "No", .level("Yes")),
        ])
    }
    let incidents = try load("incidents.xlsx")
    for family in [ModelFamily.exponential, .weibull, .logNormal, .logLogistic, .cox] {
        try report("\(family.rawValue).incidents", incidents, family, outcome: "duration_min", event: "Yes", status: "cleared", [
            ("lanes_blocked", nil, .number(2)), ("response_min", nil, .number(15)),
            ("incident_type", "Breakdown", .level("Crash")), ("truck_involved", "No", .level("Yes")),
        ])
    }
    try report("mixed.sites", load("sites.xlsx"), .mixed, outcome: "speed", group: "site", [
        ("headway_s", nil, .number(4)), ("vehicle_type", "Car", .level("Truck")),
        ("speed_limit", nil, .number(80)), ("camera", "No", .level("Yes")),
    ])
    for family in [ModelFamily.logit, .probit] {
        try report("\(family.rawValue).crossings", load("crossings.xlsx"), family, outcome: "yielded", event: "Yes",
                   group: "crossing", effects: .mixed, [
            ("approach_speed", nil, .number(50)), ("gap_s", nil, .number(6)),
            ("vehicle_type", "Car", .level("Truck")), ("raised", "No", .level("Yes")),
        ])
    }
    let corridors = try load("corridors.xlsx")
    for family in [ModelFamily.poisson, .negativeBinomial, .poissonLindley, .orderedLogit, .orderedProbit, .exponential, .weibull,
                   .logNormal, .logLogistic] {
        try report("\(family.rawValue).corridors", corridors, family,
                   outcome: family.isCount ? "crashes" : family.isOrdered ? "comfort" : "clearance_min", event: "Yes",
                   order: ["Low", "Medium", "High", "Very high"], status: "cleared", group: "corridor", effects: .mixed,
                   exposure: family.isCount ? "length_km" : nil, [
            ("traffic_thousands", nil, .number(12)), ("curvature", nil, .number(3)),
            ("surface", "Good", .level("Poor")), ("median", "No", .level("Yes")),
        ])
    }
    let intersections = try load("intersections.xlsx")
    typealias Choice = (name: String, reference: String?, at: FittedModel.Value)
    let vehicles: Choice = ("vehicles_thousands", nil, .number(20)), signal: Choice = ("signal", "No", .level("Yes"))
    let common: [Choice] = [vehicles, ("approach_speed", nil, .number(60)), ("lighting", "Good", .level("Poor"))]
    for (name, family) in [("zip", ModelFamily.zeroInflatedPoisson), ("zinb", .zeroInflatedNegativeBinomial)] {
        for (suffix, second) in [("plain", []), ("second", [vehicles, signal])] {
            try report("\(name).\(suffix)", intersections, family, outcome: "angle_crashes", exposure: "years",
                       second: second, common)
        }
    }
    try report("nblindley.exposure", intersections, .negativeBinomialLindley, outcome: "angle_crashes", exposure: "years", common)
    try report("nblindley.plain", intersections, .negativeBinomialLindley, outcome: "angle_crashes", common)
    try report("cmp.plain", intersections, .cmp, outcome: "near_misses", common + [signal])
    try report("cmp.exposure", intersections, .cmp, outcome: "near_misses", exposure: "years", common + [signal])
    try report("hcmp.second", intersections, .heterogeneousCMP, outcome: "near_misses", second: [vehicles, signal], common + [signal])
    return results
}
