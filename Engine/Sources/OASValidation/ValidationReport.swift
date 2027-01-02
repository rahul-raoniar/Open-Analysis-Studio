import Foundation
import OASCore
import OASData
import OASModels

/// The parts of the comparison, which can run side by side.
public enum ValidationPart: CaseIterable, Sendable {
    /// The numbers behind the plots of the data, in Validation/validate_plots.R and validate_plots.py.
    case plots
    /// The hypothesis tests, in Validation/validate_tests.R and validate_tests.py.
    case tests
    /// The time series tests, in Validation/validate_series.R and validate_series.py.
    case series
    /// Time series models, in Validation/validate_series_models.R and validate_series_models.py.
    case seriesModels
    /// Regressions of time series, in Validation/validate_dynamic_models.R and validate_dynamic_models.py.
    case dynamicModels, volatility, systems, structural, regimes, interrupted, beforeAfter, countStudies
    /// Written independently in Validation/validate.R and validate.py.
    case ordinary
    /// Models with interactions of two variables and with standard errors for related rows, in Validation/validate_interactions.R and validate_interactions.py.
    case interactions
    /// Models with random slopes, in Validation/validate_slopes.R and validate_slopes.py.
    case randomSlopes
    /// Models with random parameters, in Validation/validate_random.R and validate_random.py.
    case randomParameters
    /// The same scripts with correlated coefficients.
    case correlatedParameters
    /// The multinomial logit with random parameters, in Validation/validate_multinomial.R and validate_multinomial.py.
    case multinomialParameters
    /// The multinomial logit with random intercepts and slopes, in Validation/validate_multinomial_groups.R and validate_multinomial_groups.py.
    case multinomialGroups
    /// Placed draws and more than five random parameters, in Validation/validate_placed.R and validate_placed.py.
    case placedDraws
    /// The multinomial probit with random parameters or groups: the models named probit in the scripts of the multinomial logit.
    case multinomialProbit
    /// Zero-inflated counts with random intercepts, in Validation/validate_zero_inflated_groups.R and validate_zero_inflated_groups.py.
    case zeroInflatedGroups
    /// Zero-inflated counts with random slopes, in Validation/validate_zero_inflated_slopes.R and validate_zero_inflated_slopes.py.
    case zeroInflatedSlopes
    /// Zero-inflated counts with random parameters, in Validation/validate_random.R (inflated) and validate_zero_inflated_parameters.py.
    case zeroInflatedParameters
    /// Conway–Maxwell–Poisson counts with a random intercept, in Validation/validate_cmp_groups.R and validate_cmp_groups.py.
    case cmpGroups
    /// The same with random slopes, in Validation/validate_cmp_slopes.R and validate_cmp_groups.py.
    case cmpSlopes
    /// CMP models with random parameters, in Validation/validate_random.R and validate_cmp_parameters.py.
    case cmpParameters
    /// Negative binomial–Lindley models with random effects and random parameters, in Validation/validate_slopes.R, validate_random.R and validate_lindley.py.
    case lindley
    case frailty
    /// Linear regression with random parameters, in Validation/validate_random.R (linear) and validate_linear_parameters.py.
    case linearParameters
    /// Distributions of one variable, in Validation/validate_distributions.R and validate_distributions.py.
    case distributions
}

/// Every engine quantity that is compared with R and Python, as key-value pairs.
public func validationReport(
    _ part: ValidationPart, dataFolder: URL, method: Optimizer.Method, backend: any LinearAlgebraBackend
) throws -> [(key: String, value: Double)] {
    var results: [(key: String, value: Double)] = []
    func out(_ key: String, _ value: Double) { results.append((key, value)) }
    func load(_ name: String) throws -> DataTable {
        let workbook = try ExcelWorkbook(contentsOf: dataFolder.appending(path: name))
        return try DataTable(workbook: workbook, sheet: workbook.sheets[0])
    }
    if part == .tests {
        try testReport(TextTable.read(contentsOf: dataFolder.appending(path: "tests.csv")), out)
        return results
    }
    if part == .distributions {
        try distributionReport(TextTable.read(contentsOf: dataFolder.appending(path: "distributions.csv")), out)
        return results
    }
    if part == .series {
        try seriesReport(TextTable.read(contentsOf: dataFolder.appending(path: "series.csv")), out)
        return results
    }
    if part == .dynamicModels {
        try dynamicModelsReport(dataFolder, method: method, out)
        return results
    }
    if part == .beforeAfter {
        try beforeAfterReport(dataFolder, method, backend, out)
        return results
    }
    if part == .countStudies {
        try countStudyReport(dataFolder, method, backend, out)
        return results
    }
    if part == .interrupted {
        try interruptedReport(dataFolder, out)
        return results
    }
    if part == .regimes {
        try regimesReport(dataFolder, method: method, out)
        return results
    }
    if part == .structural {
        try structuralReport(dataFolder, method: method, out)
        return results
    }
    if part == .systems {
        try systemsReport(dataFolder, method: method, out)
        return results
    }
    if part == .volatility {
        try volatilityReport(dataFolder, method: method, out)
        return results
    }
    if part == .seriesModels {
        try seriesModelsReport(dataFolder, method: method, out)
        return results
    }
    if part == .plots {
        try plotReport(load("trips.xlsx"), out)
        return results
    }
    // Models
    func report(_ name: String, _ table: DataTable, _ family: ModelFamily, outcome: String, event: String? = nil,
                order: [String] = [], base: String? = nil, status: String? = nil, group: String? = nil, effects: RandomEffects = .none,
                slopes: [String] = [], intercept: Bool = true, zeroIntercept: Bool = false, zeroSlopes: [String] = [], isCorrelated: Bool = true, exposure: String? = nil,
                random: [String: CoefficientDistribution] = [:], constant: CoefficientDistribution? = nil,
                byCategory: [(variable: String?, category: String, CoefficientDistribution)] = [], groupEffects: [(variable: String?, category: String)] = [], panel: String? = nil, hasCorrelations: Bool = false, draws: Int = 500, kind: DrawKind = .halton,
                second: [(name: String, reference: String?, at: FittedModel.Value)] = [], interactions: [(String, String)] = [], cluster: String? = nil,
                _ predictors: [(name: String, reference: String?, at: FittedModel.Value)]) throws {
        // What has no value, such as the p-value of a lognormal coefficient, is not compared.
        func put(_ key: String, _ value: Double) { if !value.isNaN { out("\(name).\(key)".replacingOccurrences(of: " × ", with: ":"), value) } }
        func plain(_ label: String) -> String { label.replacingOccurrences(of: " = ", with: "=") }
        var spec = ModelSpecification(
            family: family, outcome: table[outcome]!.id, event: event,
            order: order, baseOutcome: base, status: status.map { table[$0]!.id },
            group: group.map { table[$0]!.id }, exposure: exposure.map { table[$0]!.id },
            predictors: predictors.map { .init(column: table[$0.name]!.id, reference: $0.reference) },
            secondPredictors: second.map { .init(column: table[$0.name]!.id, reference: $0.reference) })
        spec.interactions = interactions.map { .init(table[$0]!.id, table[$1]!.id) }
        spec.cluster = cluster.map { table[$0]!.id }
        spec.effects = effects
        spec.randomSlopes = Set(slopes.map { table[$0]!.id })
        spec.hasRandomIntercept = intercept
        spec.hasRandomZeroIntercept = zeroIntercept
        spec.randomZeroSlopes = Set(zeroSlopes.map { table[$0]!.id })
        spec.correlatesRandomEffects = isCorrelated
        spec.randomCoefficients = Dictionary(uniqueKeysWithValues: random.map { (table[$0]!.id, $1) })
        spec.randomConstant = constant
        spec.randomCategoryCoefficients = Dictionary(uniqueKeysWithValues: byCategory.map {
            (.init(variable: $0.variable.map { table[$0]!.id }, category: $0.category), $0.2)
        })
        spec.randomCategoryEffects = Set(groupEffects.map { .init(variable: $0.variable.map { table[$0]!.id }, category: $0.category) })
        spec.panel = panel.map { table[$0]!.id }
        spec.draws = draws
        spec.drawKind = kind
        spec.correlatesRandomParameters = hasCorrelations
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
        if spec.isLeastSquares {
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
        for g in fit.zeroGroupEffects.prefix(5) { put("group.zeros[\(g.name)]", g.value) }
        for (kind, test) in fit.interceptTests {
            put("intercept.stat[\(kind)]", test.statistic)
            put("intercept.p[\(kind)]", test.pValue)
        }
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
            case .slopeDeviation(let name): "sd \(plain(name))"
            case .coefficientDeviation(let name): "sd \(plain(name))"
            case .logMean(let name): "log mean \(plain(name))"
            case .logDeviation(let name): "log sd \(plain(name))"
            case .correlation(let a, let b): "cor \(a.isEmpty ? "intercept" : plain(a));\(plain(b))"
            case .coefficientCorrelation(let a, let b): "cor \(plain(a));\(plain(b))"
            case .logCorrelation(let a, let b): "cor log \(plain(a));\(plain(b))"
            case .extraZeroSlopeDeviation(let name): "zeros sd \(plain(name))"
            case .extraZeroCorrelation(let a, let b): "zeros cor \(a.isEmpty ? "intercept" : plain(a));\(plain(b))"
            default: "\(e.kind)"
            }
            put("extra[\(kind)]", e.value)
            put("extra.se[\(kind)]", e.standardError)
            put("extra.lower[\(kind)]", e.lower)
            put("extra.upper[\(kind)]", e.upper)
        }
        for slope in fit.randomSlopes {
            put("slope.positive[\(plain(slope.name))]", slope.sharePositive)
            for g in slope.groups.prefix(5) { put("slope.group[\(plain(slope.name));\(g.name)]", g.value) }
        }
        for slope in fit.zeroRandomSlopes {
            put("zeros.slope.positive[\(plain(slope.name))]", slope.sharePositive)
            for g in slope.groups.prefix(5) { put("zeros.slope.group[\(plain(slope.name));\(g.name)]", g.value) }
        }
        for d in fit.secondDiagnostics {
            guard let test = fit.zeroSlopeTests[d.id] else { continue }
            put("zeros.slope.stat[\(d.name)]", test.statistic)
            put("zeros.slope.p[\(d.name)]", test.pValue)
        }
        for e in fit.categoryEffects {
            let name = plain(e.name)
            if e.variable != nil { put("effect.positive[\(name)]", e.sharePositive) }
            if let test = e.test {
                put("effect.stat[\(name)]", test.statistic)
                put("effect.p[\(name)]", test.pValue)
            }
            if let share = e.intraclass {
                put("icc[\(name)]", share.value)
                put("icc.lower[\(name)]", share.lower)
                put("icc.upper[\(name)]", share.upper)
            }
            for g in e.groups.prefix(5) { put("effect.group[\(name);\(g.name)]", g.value) }
        }
        for c in fit.randomCoefficients {
            put("random.mean[\(plain(c.name))]", c.mean)
            put("random.sd[\(plain(c.name))]", c.deviation)
            put("random.positive[\(plain(c.name))]", c.sharePositive)
        }
        if let test = fit.randomConstantTest {
            put("slope.stat[Constant]", test.statistic)
            put("slope.p[Constant]", test.pValue)
        }
        for d in fit.diagnostics {
            guard let test = fit.slopeTests[d.id] else { continue }
            put("slope.stat[\(d.name)]", test.statistic)
            put("slope.p[\(d.name)]", test.pValue)
        }
        if let test = fit.correlationTest {
            put("correlation.stat", test.statistic)
            put("correlation.p", test.pValue)
        }
        if let check = fit.assumption {
            put("assumption.stat", check.overall.statistic)
            put("assumption.p", check.overall.pValue)
            for v in check.variables {
                put("assumption.stat[\(v.name)]", v.test.statistic)
                put("assumption.p[\(v.name)]", v.test.pValue)
            }
            for s in check.steps { for (c, b) in s.values.enumerated() { put("step[\(plain(s.name));\(c + 1)]", b) } }
        }
        if let test = fit.extraTest {
            put("extra.stat", test.statistic)
            put("extra.p", test.pValue)
        }
        for d in fit.diagnostics {
            put("test.stat[\(d.name)]", d.test.statistic)
            put("test.p[\(d.name)]", d.test.pValue)
            if let vif = d.vif { put("vif[\(d.name)]", vif) }
        }
        for e in fit.marginalEffects {
            put("ame" + label(e), e.value)
            put("ame.se" + label(e), e.standardError)
        }
        var values = Dictionary((predictors + second).map { (table[$0.name]!.id, $0.at) }, uniquingKeysWith: { a, _ in a })
        if let exposure { values[table[exposure]!.id] = .number(2) }
        if fit.warnings.contains(where: { if case .noExpectedCount = $0 { true } else { false } }) { return }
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

    if part == .interactions {
        try report("linear.speeds", load("speeds.xlsx"), .linear, outcome: "speed85",
                   interactions: [("speed_limit", "heavy_share"), ("lane_width", "median"), ("road_type", "median")], [
            ("speed_limit", nil, .number(80)), ("lane_width", nil, .number(3.5)), ("heavy_share", nil, .number(10)),
            ("road_type", "Rural", .level("Urban")), ("median", "No", .level("Yes")),
        ])
        for family in [ModelFamily.logit, .probit] {
            try report("\(family.rawValue).crashes", load("crashes.xlsx"), family, outcome: "injury", event: "1",
                       interactions: [("speed_limit", "aadt"), ("helmet", "speed_limit"), ("lighting", "helmet")], [
                ("speed_limit", nil, .number(70)), ("aadt", nil, .number(9000)), ("lighting", "Daylight", .level("Dark - unlit")),
                ("helmet", "No", .level("Yes")), ("vehicles", nil, .number(2)),
            ])
        }
        // The rows of a route are related.
        for family in [ModelFamily.linear, .logit, .probit, .poisson, .negativeBinomial] {
            try report("\(family.rawValue).routes", load("routes.xlsx"), family, outcome: family == .linear ? "traffic_thousands" : family.isCount ? "crashes" : "speeding",
                       event: "Yes", exposure: family.isCount ? "length_km" : nil, interactions: [("curvature", "median")], cluster: "route", [
                ("curvature", nil, .number(2)), ("surface", "Good", .level("Poor")), ("median", "No", .level("Yes")),
            ])
        }
        for family in [ModelFamily.poisson, .negativeBinomial] {
            try report("\(family.rawValue).segments", load("segments.xlsx"), family, outcome: "crashes", exposure: "length_km",
                       interactions: [("aadt_thousands", "curvature"), ("curvature", "surface"), ("surface", "shoulder")], [
                ("aadt_thousands", nil, .number(8)), ("curvature", nil, .number(2)), ("surface", "Dry", .level("Wet")), ("shoulder", "No", .level("Yes")),
            ])
        }
        return results
    }
    if part == .randomSlopes {
        let routes = try load("routes.xlsx")
        func routesReport(_ family: ModelFamily, _ suffix: String = "", slopes: [String] = ["curvature"], intercept: Bool = true,
                          isCorrelated: Bool = true) throws {
            try report("\(family.rawValue).routes\(suffix)", routes, family,
                       outcome: family.isBinary ? "speeding" : family.isCount ? "crashes" : family.isOrdered ? "comfort" : "clearance_min",
                       event: "Yes", order: ["Low", "Medium", "High", "Very high"], status: "cleared", group: "route", effects: .mixed,
                       slopes: slopes, intercept: intercept, isCorrelated: isCorrelated, exposure: family.isCount ? "length_km" : nil, [
                ("traffic_thousands", nil, .number(12)), ("curvature", nil, .number(3)),
                ("surface", "Good", .level("Poor")), ("median", "No", .level("Yes")),
            ])
        }
        for family in ModelFamily.allCases where family.supports(.mixed) && family.supportsRandomSlopes && !family.isMultinomial && !family.isCMP && family != .negativeBinomialLindley && !family.isZeroInflated { try routesReport(family) }
        try routesReport(.logit, ".independent", isCorrelated: false)
        try routesReport(.poisson, ".alone", intercept: false)
        try routesReport(.orderedLogit, ".category", slopes: ["surface"])
        try routesReport(.weibull, ".three", slopes: ["traffic_thousands", "curvature"], isCorrelated: false)
        // The linear mixed-effects model, for the same durations taken as plain measurements.
        for (suffix, slopes, intercept, isCorrelated) in [
            ("", ["curvature"], true, true), (".independent", ["curvature"], true, false),
            (".alone", ["curvature"], false, true), (".three", ["curvature", "surface"], false, true),
        ] {
            try report("mixed.routes\(suffix)", routes, .mixed, outcome: "clearance_min", group: "route",
                       slopes: slopes, intercept: intercept, isCorrelated: isCorrelated, [
                ("traffic_thousands", nil, .number(12)), ("curvature", nil, .number(3)),
                ("surface", "Good", .level("Poor")), ("median", "No", .level("Yes")),
            ])
        }
        return results
    }

    if part == .zeroInflatedGroups {
        let schools = try TextTable.read(contentsOf: dataFolder.appending(path: "schools.csv"))
        func schoolsReport(_ name: String, _ family: ModelFamily, _ intercept: Bool, _ zeroIntercept: Bool, hasSecond: Bool = true) throws {
            guard name.isWanted else { return }
            try report(name, schools, family, outcome: "days_absent", group: "school", effects: .mixed,
                       intercept: intercept, zeroIntercept: zeroIntercept, exposure: "months",
                       second: hasSecond ? [("distance_km", nil, .number(4)), ("club", "No", .level("Yes"))] : [], [
                ("distance_km", nil, .number(4)), ("age", nil, .number(12)), ("travel", "Walk", .level("Bus")),
            ])
        }
        for (name, family) in [("zip", ModelFamily.zeroInflatedPoisson), ("zinb", .zeroInflatedNegativeBinomial)] {
            try schoolsReport("\(name).schools.count", family, true, false)
            try schoolsReport("\(name).schools.zeros", family, false, true)
            try schoolsReport("\(name).schools.both", family, true, true)
        }
        try schoolsReport("zip.schools.plain", .zeroInflatedPoisson, true, false, hasSecond: false)
        return results
    }

    if part == .cmpSlopes {
        let kitchens = try TextTable.read(contentsOf: dataFolder.appending(path: "kitchens.csv"))
        func kitchensReport(_ name: String, _ outcome: String, _ slopes: [String] = ["demand_score"], intercept: Bool = true, isCorrelated: Bool = true, hasSecond: Bool = false) throws {
            guard name.isWanted else { return }
            try report(name, kitchens, hasSecond ? .heterogeneousCMP : .cmp, outcome: outcome, group: "kitchen", effects: .mixed, slopes: slopes, intercept: intercept,
                       isCorrelated: isCorrelated, exposure: "days", second: hasSecond ? [("helper", "No", .level("Yes"))] : [],
                       [("demand_score", nil, .number(1.2)), ("helper", "No", .level("Yes"))])
        }
        try kitchensReport("cmp.kitchens.meals", "meals")
        try kitchensReport("cmp.kitchens.spills", "spills")
        try kitchensReport("cmp.kitchens.independent", "meals", isCorrelated: false)
        try kitchensReport("cmp.kitchens.slope", "spills", intercept: false)
        try kitchensReport("hcmp.kitchens.meals", "meals", hasSecond: true)
        try kitchensReport("cmp.kitchens.three", "spills", ["demand_score", "helper"], isCorrelated: false)
        return results
    }

    if part == .frailty {
        let corridors = try TextTable.read(contentsOf: dataFolder.appending(path: "corridors.csv")), clinics = try TextTable.read(contentsOf: dataFolder.appending(path: "routes.csv"))
        for (name, table, group, slope) in [("cox.corridors", corridors, "corridor", 3.0), ("cox.routes", clinics, "route", 2)] {
            try report(name, table, .cox, outcome: "clearance_min", event: "Yes", status: "cleared", group: group, effects: .mixed, [
                ("traffic_thousands", nil, .number(12)), ("curvature", nil, .number(slope)), ("surface", "Good", .level("Poor")), ("median", "No", .level("Yes")),
            ])
        }
        // Many equal durations, for Efron's method.
        var tied = corridors
        let k = tied.columns.firstIndex { $0.name == "clearance_min" }!, column = tied.columns[k]
        tied.columns[k] = DataColumn(id: column.id, name: "steps", cells: column.numbers!.map { $0.map { .number(($0 / 15).rounded(.up)) } ?? .empty })
        try report("cox.tied", tied, .cox, outcome: "steps", event: "Yes", status: "cleared", group: "corridor", effects: .mixed, [("traffic_thousands", nil, .number(12)), ("curvature", nil, .number(3))])
        return results
    }
    if part == .lindley {
        let clinics = try TextTable.read(contentsOf: dataFolder.appending(path: "clinic_visits.csv"))
        let predictors: [(name: String, reference: String?, at: FittedModel.Value)] = [("age_score", nil, .number(0.5)), ("plan", "Basic", .level("Plus"))]
        let family = ModelFamily.negativeBinomialLindley
        func effectsReport(_ name: String, slopes: [String] = ["age_score"], intercept: Bool = true, isCorrelated: Bool = true) throws {
            guard name.isWanted else { return }
            try report(name, clinics, family, outcome: "visits", group: "clinic", effects: .mixed, slopes: slopes, intercept: intercept,
                       isCorrelated: isCorrelated, exposure: "months", predictors)
        }
        func parametersReport(_ name: String, constant: CoefficientDistribution? = .normal, slope: CoefficientDistribution? = .normal,
                              hasPanel: Bool = true, draws: Int = 512, isCorrelated: Bool = false) throws {
            guard name.isWanted else { return }
            try report(name, clinics, family, outcome: "visits", effects: .randomParameters, exposure: "months", random: slope.map { ["age_score": $0] } ?? [:],
                       constant: constant, panel: hasPanel ? "clinic" : nil, hasCorrelations: isCorrelated, draws: draws, kind: draws == 512 ? .placed : .halton, predictors)
        }
        try effectsReport("nblindley.clinics", slopes: [])
        try effectsReport("nblindley.clinics.slope")
        try effectsReport("nblindley.clinics.independent", isCorrelated: false)
        try effectsReport("nblindley.clinics.alone", intercept: false)
        try parametersReport("nblindley.clinics.parameters")
        try parametersReport("nblindley.clinics.correlated", isCorrelated: true)
        try parametersReport("nblindley.clinics.bounded", constant: .uniform, slope: .triangular)
        try parametersReport("nblindley.clinics.single", constant: nil, hasPanel: false)
        try parametersReport("nblindley.clinics.halton", slope: nil, draws: 500)
        return results
    }

    if part == .cmpParameters {
        let kitchens = try TextTable.read(contentsOf: dataFolder.appending(path: "kitchens.csv"))
        func kitchensReport(_ name: String, _ outcome: String, _ random: [String: CoefficientDistribution], constant: CoefficientDistribution? = .normal,
                            hasPanel: Bool = true, draws: Int = 512, isCorrelated: Bool = false, hasSecond: Bool = false) throws {
            guard name.isWanted else { return }
            try report(name, kitchens, hasSecond ? .heterogeneousCMP : .cmp, outcome: outcome, effects: .randomParameters, exposure: "days", random: random, constant: constant,
                       panel: hasPanel ? "kitchen" : nil, hasCorrelations: isCorrelated, draws: draws, kind: draws == 512 ? .placed : .halton,
                       second: hasSecond ? [("helper", "No", .level("Yes"))] : [],
                       [("demand_score", nil, .number(1.2)), ("helper", "No", .level("Yes"))])
        }
        let normal = ["demand_score": CoefficientDistribution.normal]
        try kitchensReport("cmp.meals.parameters", "meals", normal)
        try kitchensReport("cmp.meals.correlated", "meals", normal, isCorrelated: true)
        try kitchensReport("cmp.spills.parameters", "spills", normal)
        try kitchensReport("hcmp.meals.parameters", "meals", normal, hasSecond: true)
        try kitchensReport("cmp.meals.bounded", "meals", ["demand_score": .triangular], constant: .uniform)
        try kitchensReport("cmp.meals.lognormal", "meals", ["demand_score": .lognormal])
        try kitchensReport("cmp.meals.single", "meals", normal, constant: nil, hasPanel: false)
        try kitchensReport("cmp.spills.halton", "spills", [:], draws: 500)
        return results
    }

    if part == .cmpGroups {
        let workshops = try TextTable.read(contentsOf: dataFolder.appending(path: "workshops.csv"))
        let experience = ("experience", String?.none, FittedModel.Value.number(5)), trained = ("trained", Optional("No"), FittedModel.Value.level("Yes"))
        for outcome in ["boxes", "faults"] {
            for family in [ModelFamily.cmp, .heterogeneousCMP] {
                let isPlain = family == .cmp, name = (isPlain ? "cmp" : "hcmp") + ".workshops.\(outcome)"
                guard name.isWanted else { continue }
                try report(name, workshops, family, outcome: outcome, group: "workshop", effects: .mixed, exposure: "hours",
                           second: isPlain ? [] : outcome == "boxes" ? [experience, trained] : [trained],
                           [experience, ("shift", "Day", .level("Night")), trained])
            }
        }
        return results
    }

    if part == .zeroInflatedSlopes {
        let clinics = try TextTable.read(contentsOf: dataFolder.appending(path: "clinic_visits.csv"))
        func clinicsReport(_ name: String, _ family: ModelFamily, _ intercept: Bool, _ slope: Bool, _ zeroIntercept: Bool, _ zeroSlope: Bool, isCorrelated: Bool = true) throws {
            guard name.isWanted else { return }
            try report(name, clinics, family, outcome: "visits", group: "clinic", effects: .mixed,
                       slopes: slope ? ["age_score"] : [], intercept: intercept, zeroIntercept: zeroIntercept, zeroSlopes: zeroSlope ? ["distance_score"] : [],
                       isCorrelated: isCorrelated, exposure: "months", second: [("distance_score", nil, .number(1))], [
                ("age_score", nil, .number(0.5)), ("plan", "Basic", .level("Plus")),
            ])
        }
        for (name, family) in [("zip", ModelFamily.zeroInflatedPoisson), ("zinb", .zeroInflatedNegativeBinomial)] {
            try clinicsReport("\(name).clinics.count", family, true, true, false, false)
            try clinicsReport("\(name).clinics.zeros", family, false, false, true, true)
        }
        try clinicsReport("zip.clinics.each", .zeroInflatedPoisson, false, true, false, true)
        try clinicsReport("zip.clinics.independent", .zeroInflatedPoisson, true, true, false, false, isCorrelated: false)
        try clinicsReport("zip.clinics.three", .zeroInflatedPoisson, true, false, true, true)
        try clinicsReport("zinb.clinics.three", .zeroInflatedNegativeBinomial, true, true, true, false)
        return results
    }

    if part == .zeroInflatedParameters {
        let clinics = try TextTable.read(contentsOf: dataFolder.appending(path: "clinic_visits.csv"))
        let ages: (name: String, reference: String?, at: FittedModel.Value) = ("age_score", nil, .number(0.5)), distance = ("distance_score", String?.none, FittedModel.Value.number(1))
        let plan: (name: String, reference: String?, at: FittedModel.Value) = ("plan", "Basic", .level("Plus"))
        func clinicsReport(_ name: String, _ family: ModelFamily, hasPanel: Bool = true, draws: Int = 512, constant: CoefficientDistribution? = .normal,
                           random: [String: CoefficientDistribution] = ["age_score": .normal], isCorrelated: Bool = false,
                           second: [(name: String, reference: String?, at: FittedModel.Value)],
                           _ predictors: [(name: String, reference: String?, at: FittedModel.Value)]) throws {
            guard name.isWanted else { return }
            try report(name, clinics, family, outcome: "visits", effects: .randomParameters, exposure: "months", random: random, constant: constant,
                       panel: hasPanel ? "clinic" : nil, hasCorrelations: isCorrelated, draws: draws, kind: draws == 512 ? .placed : .halton, second: second, predictors)
        }
        let poisson = ModelFamily.zeroInflatedPoisson, negativeBinomial = ModelFamily.zeroInflatedNegativeBinomial
        for (name, family) in [("zip", poisson), ("zinb", negativeBinomial)] {
            try clinicsReport("\(name).clinics", family, second: [distance], [ages, plan])
            try clinicsReport("\(name).clinics.correlated", family, isCorrelated: true, second: [distance], [ages, plan])
        }
        try clinicsReport("zip.clinics.bounded", poisson, constant: .uniform, random: ["age_score": .triangular, "plan": .lognormal], second: [distance], [ages, plan])
        try clinicsReport("zip.clinics.single", poisson, hasPanel: false, constant: nil, second: [distance], [ages, plan])
        try clinicsReport("zinb.clinics.halton", negativeBinomial, draws: 500, random: [:], second: [distance, plan], [ages, plan])
        try clinicsReport("zinb.clinics.single", negativeBinomial, hasPanel: false, draws: 500, constant: nil, second: [distance], [ages, distance, plan])
        try clinicsReport("zip.clinics.plain", poisson, draws: 500, second: [], [ages, plan])
        return results
    }

    if part == .linearParameters {
        let routes = try load("routes.xlsx"), scores = try TextTable.read(contentsOf: dataFolder.appending(path: "scores.csv"))
        typealias Variables = [(name: String, reference: String?, at: FittedModel.Value)]
        func linearReport(_ name: String, _ table: DataTable, _ outcome: String, _ constant: CoefficientDistribution?, _ random: [String: CoefficientDistribution],
                          panel: String?, isCorrelated: Bool = false, _ variables: Variables) throws {
            guard name.isWanted else { return }
            try report(name, table, .linear, outcome: outcome, effects: .randomParameters, random: random, constant: constant, panel: panel,
                       hasCorrelations: isCorrelated, draws: 512, kind: .placed, variables)
        }
        let road: Variables = [("traffic_thousands", nil, .number(12)), ("curvature", nil, .number(3)), ("surface", "Good", .level("Poor")), ("median", "No", .level("Yes"))]
        func routesReport(_ suffix: String, _ constant: CoefficientDistribution, _ random: [String: CoefficientDistribution], isCorrelated: Bool = false) throws {
            try linearReport("linear.routes\(suffix)", routes, "clearance_min", constant, random, panel: "route", isCorrelated: isCorrelated, road)
        }
        try routesReport("", .normal, ["curvature": .normal])
        try routesReport(".correlated", .normal, ["curvature": .normal], isCorrelated: true)
        try routesReport(".bounded", .uniform, ["curvature": .triangular])
        try routesReport(".category", .normal, ["surface": .normal])
        try linearReport("linear.trips", load("trips.xlsx"), "minutes", nil, ["curvature": .normal, "grade": .normal], panel: nil, [
            ("curvature", nil, .number(3)), ("grade", nil, .number(-1.5)), ("visibility", nil, .number(2)), ("weather", "Clear", .level("Fog")),
        ])
        let test: Variables = [("practice", nil, .number(1)), ("sleep", nil, .number(0.5)), ("noise", nil, .number(-1)), ("breaks", nil, .number(0.5)),
                               ("difficulty", nil, .number(1)), ("tutor", "No", .level("Yes"))]
        let normal: [String: CoefficientDistribution] = ["practice": .normal, "sleep": .normal, "noise": .normal, "breaks": .normal, "difficulty": .normal]
        try linearReport("linear.scores.six", scores, "score", .normal, normal, panel: "student", test)
        let mixed = normal.merging(["practice": .triangular, "sleep": .lognormal, "noise": .uniform]) { $1 }
        try linearReport("linear.scores.mixed", scores, "score", .normal, mixed, panel: "student", isCorrelated: true, test)
        return results
    }

    if part == .placedDraws {
        let visits = try TextTable.read(contentsOf: dataFolder.appending(path: "visits.csv"))
        let six = ["price_change", "distance_km", "wait_10min", "discount", "crowding"], ten = six + ["temperature", "music", "light", "noise"]
        let at: [String: Double] = ["price_change": 0.5, "distance_km": 1, "wait_10min": 0.5, "discount": 1, "crowding": -0.5, "temperature": 0.5, "music": 1, "light": -1, "noise": 0.5]
        func visitsReport(_ name: String, _ family: ModelFamily, _ variables: [String], draws: Int = 512, count: String = "items",
                          random: [String: CoefficientDistribution]? = nil, byCategory: [(variable: String?, category: String, CoefficientDistribution)] = [],
                          isCorrelated: Bool = false) throws {
            guard name.isWanted else { return }
            var predictors: [(name: String, reference: String?, at: FittedModel.Value)] = variables.map { ($0, nil, .number(at[$0]!)) }
            if variables.count < 6 { predictors.append(("weekend", "No", .level("Yes"))) }
            let isChoice = family == .multinomial
            let normal = Dictionary(uniqueKeysWithValues: variables.map { ($0, CoefficientDistribution.normal) })
            try report(name, visits, family, outcome: family.isBinary ? "bought" : family.isCount ? count : family.isOrdered ? "comfort" : isChoice ? "paid" : "minutes",
                       event: "Yes", order: ["Low", "Medium", "High", "Very high"], base: isChoice ? "Till" : nil, status: "finished", effects: .randomParameters,
                       exposure: family.isCount ? "hours" : nil, random: isChoice ? [:] : random ?? normal, constant: isChoice ? nil : .normal, byCategory: byCategory,
                       panel: "customer", hasCorrelations: isCorrelated, draws: draws, kind: .placed, predictors)
        }
        try visitsReport("logit.visits.six", .logit, six)
        try visitsReport("logit.visits.ten", .logit, ten)
        try visitsReport("poisson.visits.correlated", .poisson, six, isCorrelated: true)
        try visitsReport("negativeBinomial.visits.six", .negativeBinomial, six, count: "messages")
        try visitsReport("orderedLogit.visits.six", .orderedLogit, six)
        try visitsReport("weibull.visits.mixed", .weibull, six, random: [
            "price_change": .triangular, "distance_km": .negativeLognormal, "wait_10min": .uniform, "discount": .normal, "crowding": .normal,
        ], isCorrelated: true)
        try visitsReport("multinomial.paid.six", .multinomial, six, byCategory: ["Phone", "Kiosk"].flatMap { c in
            [nil, "price_change", "discount"].map { ($0, c, .normal) }
        })
        guard "probit.trips.placed".isWanted else { return results }
        try report("probit.trips.placed", load("trips.xlsx"), .probit, outcome: "braked", event: "Yes", effects: .randomParameters,
                   random: ["curvature": .normal, "grade": .normal], draws: 1024, kind: .placed, [
            ("curvature", nil, .number(3)), ("grade", nil, .number(-1.5)), ("visibility", nil, .number(2)), ("weather", "Clear", .level("Fog")),
        ])
        return results
    }

    if part == .multinomialProbit {
        typealias Choice = (name: String, reference: String?, at: FittedModel.Value)
        let commutes = try load("commutes.xlsx"), family = ModelFamily.multinomialProbit
        let trip: [Choice] = [("distance_km", nil, .number(12)), ("income_thousands", nil, .number(40)),
                              ("weather", "Clear", .level("Snow")), ("travel_card", "No", .level("Yes"))]
        func parameters(_ name: String, _ random: [(variable: String?, category: String, CoefficientDistribution)], isCorrelated: Bool = false) throws {
            guard name.isWanted else { return }
            let isMode = name.hasPrefix("probit.mode")
            try report("multinomial.\(name)", commutes, family, outcome: isMode ? "mode" : "road", base: isMode ? "Car" : "Highway", effects: .randomParameters,
                       byCategory: random, panel: isMode ? "person" : nil, hasCorrelations: isCorrelated, draws: 200, trip)
        }
        try parameters("probit.mode", [(nil, "Bus", .normal), (nil, "Train", .normal), ("distance_km", "Train", .normal)])
        try parameters("probit.mode.correlated", [(nil, "Bus", .normal), (nil, "Train", .normal)], isCorrelated: true)
        try parameters("probit.mode.correlated.lognormal", [(nil, "Bus", .normal), ("distance_km", "Train", .lognormal)], isCorrelated: true)
        try parameters("probit.mode.bounded", [(nil, "Bus", .uniform), (nil, "Train", .normal), ("distance_km", "Train", .triangular)])
        try parameters("probit.road", [("distance_km", "Arterial", .normal), ("distance_km", "Local", .normal)])
        if "probit.paid".isWanted {
            let visits = try TextTable.read(contentsOf: dataFolder.appending(path: "visits.csv"))
            try report("multinomial.probit.paid", visits, family, outcome: "paid", base: "Till", effects: .randomParameters,
                       byCategory: [(nil, "Kiosk", .normal), (nil, "Phone", .normal), ("price_change", "Phone", .normal)],
                       panel: "customer", draws: 512, kind: .placed, [
                ("price_change", nil, .number(0.5)), ("discount", nil, .number(1)), ("weekend", "No", .level("Yes")),
            ])
        }
        func groups(_ name: String, _ random: [(variable: String?, category: String)], isCorrelated: Bool = true) throws {
            guard name.isWanted else { return }
            try report("multinomial.\(name)", commutes, family, outcome: "mode", base: "Car", group: "person", effects: .mixed,
                       isCorrelated: isCorrelated, groupEffects: random, trip)
        }
        try groups("probit.groups", [(nil, "Bus"), (nil, "Train")])
        try groups("probit.groups.one", [(nil, "Train")])
        try groups("probit.groups.slopes", [("distance_km", "Bus"), ("distance_km", "Train")], isCorrelated: false)
        try groups("probit.groups.category", [(nil, "Train"), ("travel_card", "Bus")], isCorrelated: false)
        guard "probit.groups.four".isWanted else { return results }
        let clinics = try TextTable.read(contentsOf: dataFolder.appending(path: "clinics.csv"))
        try report("multinomial.probit.groups.four", clinics, family, outcome: "treatment", base: "Advice", group: "clinic", effects: .mixed,
                   isCorrelated: true, groupEffects: [(nil, "Exercise"), (nil, "Surgery")], [
            ("severity", nil, .number(0.5)), ("age", nil, .number(45)), ("insured", "No", .level("Yes")),
        ])
        return results
    }

    if part == .multinomialGroups {
        let commutes = try load("commutes.xlsx")
        func commutesReport(_ name: String, _ random: [(variable: String?, category: String)], isCorrelated: Bool = true) throws {
            guard name.isWanted else { return }
            try report("multinomial.\(name)", commutes, .multinomial, outcome: "mode", base: "Car", group: "person", effects: .mixed,
                       isCorrelated: isCorrelated, groupEffects: random, [
                ("distance_km", nil, .number(12)), ("income_thousands", nil, .number(40)),
                ("weather", "Clear", .level("Snow")), ("travel_card", "No", .level("Yes")),
            ])
        }
        try commutesReport("groups", [(nil, "Bus"), (nil, "Train")])
        try commutesReport("groups.independent", [(nil, "Bus"), (nil, "Train")], isCorrelated: false)
        try commutesReport("groups.one", [(nil, "Train")])
        try commutesReport("groups.slopes", [("distance_km", "Bus"), ("distance_km", "Train")], isCorrelated: false)
        try commutesReport("groups.category", [(nil, "Train"), ("travel_card", "Bus")], isCorrelated: false)
        let clinics = try TextTable.read(contentsOf: dataFolder.appending(path: "clinics.csv"))
        func clinicsReport(_ name: String, _ random: [(variable: String?, category: String)], isCorrelated: Bool = true) throws {
            guard name.isWanted else { return }
            try report("multinomial.\(name)", clinics, .multinomial, outcome: "treatment", base: "Advice", group: "clinic", effects: .mixed,
                       isCorrelated: isCorrelated, groupEffects: random, [
                ("severity", nil, .number(0.5)), ("age", nil, .number(45)), ("insured", "No", .level("Yes")),
            ])
        }
        try clinicsReport("groups.four", [(nil, "Exercise"), (nil, "Medicine"), (nil, "Surgery")])
        try clinicsReport("groups.slope", [(nil, "Exercise"), (nil, "Surgery"), ("severity", "Surgery")], isCorrelated: false)
        return results
    }

    if part == .multinomialParameters {
        let commutes = try load("commutes.xlsx")
        func commutesReport(_ name: String, _ random: [(variable: String?, category: String, CoefficientDistribution)], isCorrelated: Bool = false) throws {
            let isMode = name.hasPrefix("mode")
            try report("multinomial.\(name)", commutes, .multinomial, outcome: isMode ? "mode" : "road", base: isMode ? "Car" : "Highway", effects: .randomParameters,
                       byCategory: random, panel: isMode ? "person" : nil, hasCorrelations: isCorrelated, [
                ("distance_km", nil, .number(12)), ("income_thousands", nil, .number(40)),
                ("weather", "Clear", .level("Snow")), ("travel_card", "No", .level("Yes")),
            ])
        }
        try commutesReport("mode", [(nil, "Bus", .normal), (nil, "Train", .normal), ("distance_km", "Train", .normal)])
        try commutesReport("mode.correlated", [(nil, "Bus", .normal), (nil, "Train", .normal)], isCorrelated: true)
        try commutesReport("mode.correlated.three", [(nil, "Bus", .normal), ("distance_km", "Bus", .normal), ("distance_km", "Train", .normal)], isCorrelated: true)
        try commutesReport("mode.correlated.lognormal", [(nil, "Bus", .normal), ("distance_km", "Train", .lognormal)], isCorrelated: true)
        try commutesReport("mode.bounded", [(nil, "Bus", .uniform), (nil, "Train", .normal), ("distance_km", "Train", .triangular)])
        try commutesReport("mode.category", [(nil, "Train", .normal), ("travel_card", "Bus", .normal)])
        try commutesReport("road", [("distance_km", "Arterial", .normal), ("distance_km", "Local", .normal)])
        try commutesReport("road.correlated", [("distance_km", "Arterial", .normal), ("distance_km", "Local", .normal)], isCorrelated: true)
        try commutesReport("road.lognormal", [("distance_km", "Local", .negativeLognormal)])
        return results
    }

    if part == .randomParameters || part == .correlatedParameters {
        let hasCorrelations = part == .correlatedParameters
        let routes = try load("routes.xlsx"), trips = try load("trips.xlsx")
        func routesReport(_ family: ModelFamily, _ suffix: String = "", constant: CoefficientDistribution? = .normal,
                          _ random: [String: CoefficientDistribution] = ["curvature": .normal]) throws {
            try report("\(family.rawValue).routes\(suffix)", routes, family,
                       outcome: family.isBinary ? "speeding" : family.isCount ? "crashes" : family.isOrdered ? "comfort" : "clearance_min",
                       event: "Yes", order: ["Low", "Medium", "High", "Very high"], status: "cleared", effects: .randomParameters,
                       exposure: family.isCount ? "length_km" : nil, random: random, constant: constant, panel: "route", hasCorrelations: hasCorrelations, [
                ("traffic_thousands", nil, .number(12)), ("curvature", nil, .number(3)),
                ("surface", "Good", .level("Poor")), ("median", "No", .level("Yes")),
            ])
        }
        func tripsReport(_ family: ModelFamily, _ suffix: String = "",
                         _ random: [String: CoefficientDistribution] = ["curvature": .normal, "grade": .normal]) throws {
            try report("\(family.rawValue).trips\(suffix)", trips, family,
                       outcome: family.isBinary ? "braked" : family == .poisson ? "stops" : family.isCount ? "warnings" : family.isOrdered ? "comfort" : "minutes",
                       event: "Yes", order: ["Low", "Medium", "High", "Very high"], status: "arrived", effects: .randomParameters,
                       exposure: family.isCount ? "hours" : nil, random: random, hasCorrelations: hasCorrelations, [
                ("curvature", nil, .number(3)), ("grade", nil, .number(-1.5)),
                ("visibility", nil, .number(2)), ("weather", "Clear", .level("Fog")),
            ])
        }
        func driversReport(_ suffix: String = "") throws {
            try report("poisson.drivers\(suffix)", trips, .poisson, outcome: "alerts", effects: .randomParameters, exposure: "hours",
                       random: ["curvature": .normal], constant: .normal, panel: "driver", hasCorrelations: hasCorrelations, [
                ("curvature", nil, .number(3)), ("grade", nil, .number(-1.5)),
                ("visibility", nil, .number(2)), ("weather", "Clear", .level("Fog")),
            ])
        }
        if hasCorrelations {
            for family in ModelFamily.allCases where family.supports(.randomParameters) && family != .linear && family != .poisson && !family.isCMP && family != .negativeBinomialLindley && !family.isMultinomial && !family.isZeroInflated { try routesReport(family, ".correlated") }
            try driversReport(".correlated")
            try tripsReport(.negativeBinomial, ".correlated")
            try tripsReport(.logit, ".correlated", ["curvature": .lognormal, "visibility": .negativeLognormal])
            try tripsReport(.poisson, ".correlated", ["grade": .normal, "visibility": .negativeLognormal])
            try routesReport(.weibull, ".correlated.three", ["traffic_thousands": .normal, "curvature": .normal])
            try routesReport(.logNormal, ".correlated.uniform", ["traffic_thousands": .uniform, "curvature": .normal])
            try routesReport(.logLogistic, ".correlated.category", constant: nil, ["curvature": .normal, "surface": .normal])
            return results
        }
        for family in ModelFamily.allCases where family.supports(.randomParameters) && family != .linear && !family.isCMP && family != .negativeBinomialLindley && !family.isMultinomial && !family.isZeroInflated {
            // The counts of the routes have extra variation, for which the simulated likelihood of Poisson has many false peaks.
            if family != .poisson { try routesReport(family) }
            try tripsReport(family)
        }
        try driversReport()
        try routesReport(.orderedLogit, ".category", constant: nil, ["surface": .normal])
        try routesReport(.weibull, ".bounded", constant: .uniform, ["curvature": .triangular])
        try tripsReport(.logit, ".bounded", ["curvature": .uniform, "grade": .triangular])
        try tripsReport(.logit, ".lognormal", ["curvature": .lognormal, "visibility": .negativeLognormal])
        try tripsReport(.poisson, ".lognormal", ["curvature": .lognormal, "grade": .normal])
        try tripsReport(.poisson, ".negative", ["visibility": .negativeLognormal, "grade": .normal])
        try tripsReport(.logNormal, ".three", ["curvature": .triangular, "grade": .uniform, "visibility": .negativeLognormal])
        return results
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
    for (name, family) in [("ologit", ModelFamily.orderedLogit), ("oprobit", .orderedProbit), ("mlogit", .multinomial), ("mprobit", .multinomialProbit)] {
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

private func plotReport(_ table: DataTable, _ out: (String, Double) -> Void) throws {
    func numbers(_ name: String) -> [Double?] { table.columns.first { $0.name == name }!.numbers! }
    for name in ["hours", "minutes", "curvature", "warnings"] {
        let x = numbers(name).compactMap { $0 }, key = "plots.\(name)", bins = PlotStatistics.suggestedBins(x)
        out("\(key).bins", Double(bins))
        for (k, bin) in PlotStatistics.histogram(x, bins: 12).enumerated() { out("\(key).histogram[\(k)]", Double(bin.count)) }
        let h = PlotStatistics.bandwidth(x)!, low = x.min()!, high = x.max()!, at = (0..<7).map { low + (high - low) * Double($0) / 6 }
        out("\(key).bandwidth", h)
        for (k, d) in PlotStatistics.density(x, bandwidth: h, at: at).enumerated() { out("\(key).density[\(k)]", d) }
        let box = PlotStatistics.box(x)!, mean = PlotStatistics.mean(x)!
        for (part, value) in [("q1", box.lowerQuartile), ("median", box.median), ("q3", box.upperQuartile), ("low", box.lowerWhisker), ("high", box.upperWhisker),
                              ("outliers", Double(box.outliers.count)), ("outlier.sum", box.outliers.reduce(0, +)),
                              ("mean", mean.value), ("mean.lower", mean.limits!.lowerBound), ("mean.upper", mean.limits!.upperBound)] { out("\(key).\(part)", value) }
        let q = PlotStatistics.normalQuantiles(x)!
        out("\(key).qq.intercept", q.intercept)
        out("\(key).qq.slope", q.slope)
        for k in [0, 99, 1000] {
            out("\(key).qq.x[\(k)]", q.points[k].x)
            out("\(key).qq.y[\(k)]", q.points[k].y)
        }
    }
    for (a, b) in [("curvature", "minutes"), ("hours", "warnings"), ("visibility", "curvature")] {
        let pairs = zip(numbers(a), numbers(b)).compactMap { x, y in x.flatMap { x in y.map { (x, $0) } } }, x = pairs.map(\.0), y = pairs.map(\.1)
        let key = "plots.\(a).\(b)", trend = PlotStatistics.trend(x, y)!
        for (part, value) in [("intercept", trend.intercept), ("slope", trend.slope), ("r2", trend.rSquared), ("p", trend.pValue),
                              ("pearson", PlotStatistics.correlation(x, y)!),
                              ("spearman", PlotStatistics.correlation(PlotStatistics.ranks(x), PlotStatistics.ranks(y))!)] { out("\(key).\(part)", value) }
        for at in [0.5, 2] {
            let line = trend.value(at: at)
            out("\(key).line[\(at)]", line.value)
            out("\(key).line.lower[\(at)]", line.lower)
            out("\(key).line.upper[\(at)]", line.upper)
        }
        let smooth = PlotStatistics.smooth(x, y)
        out("\(key).smooth.points", Double(smooth.count))
        for k in stride(from: 0, to: smooth.count, by: 20) { out("\(key).smooth[\(k)]", smooth[k].y) }
    }
}

private func seriesReport(_ table: DataTable, _ out: (String, Double) -> Void) throws {
    for size in ["all", "small"] {
        // The sheet is not in the order of time, so the time column has to order it.
        let time = table.columns.first { $0.name == "month" }!.numbers!, rows = time.indices.filter { size == "all" || time[$0]! <= 40 }
        let columns = table.columns.map { c in DataColumn(id: c.id, name: c.name, cells: rows.map { c.cells[$0] }) }
        func at(_ name: String) -> Int { columns.first { $0.name == name }!.id }
        func report(_ test: HypothesisTest, _ variable: String, _ second: String? = nil, lags: Int? = nil, trend: Bool = false) throws {
            for (side, word) in [(Alternative.twoSided, "two.sided"), (.less, "less"), (.greater, "greater")] where side == .twoSided || test.hasDirection {
                var c = TestChoice(test)
                (c.variable, c.second, c.time, c.lags, c.hasTrend, c.alternative) = (at(variable), second.map(at), at("month"), lags, trend, side)
                let result = try c.run(columns), base = "series.\(size).\(test.rawValue).\(variable)\(second.map { "." + $0 } ?? "").\(lags.map(String.init) ?? "auto")\(trend ? ".trend" : "")"
                for (i, row) in result.rows.enumerated() {
                    out("\(base)[\(word)].stat\(i)", row.value)
                    for (j, df) in row.df.enumerated() { out("\(base)[\(word)].df\(i).\(j + 1)", df) }
                    if let p = row.p { out("\(base)[\(word)].p\(i)", p) }
                }
                guard side == .twoSided else { continue }
                for (i, e) in result.estimates.enumerated() { out("\(base).est\(i)", e.value) }
            }
        }
        for v in ["walk", "stable", "rising", "bursts"] {
            for trend in [false, true] { for lags in [nil, 0, 3] { for test in [HypothesisTest.dickeyFuller, .phillipsPerron, .kpss] { try report(test, v, lags: lags, trend: trend) } } }
            for test in [HypothesisTest.mannKendall, .pettitt, .durbinWatson, .runs] { try report(test, v) }
            for lags in [1, 5] { for test in [HypothesisTest.ljungBox, .archEffect] { try report(test, v, lags: lags) } }
        }
        try report(.mannKendall, "count")
        try report(.pettitt, "count")
        for (a, b) in [("walk", "follower"), ("stable", "effect"), ("rising", "walk")] {
            for lags in [1, 3] { try report(.granger, a, b, lags: lags) }
            for trend in [false, true] { for lags in [nil, 1] { try report(.cointegration, b, a, lags: lags, trend: trend) } }
        }
    }
}

private func testReport(_ table: DataTable, _ out: (String, Double) -> Void) throws {
    for size in ["all", "small"] {
        let columns = size == "all" ? table.columns : table.columns.map { DataColumn(id: $0.id, name: $0.name, cells: Array($0.cells.prefix(40))) }
        func at(_ name: String) -> Int { columns.first { $0.name == name }!.id }
        func report(_ test: HypothesisTest, _ name: String = "", _ change: (inout TestChoice) -> Void) throws {
            for (side, word) in [(Alternative.twoSided, "two.sided"), (.less, "less"), (.greater, "greater")] where side == .twoSided || test.hasDirection {
                var choice = TestChoice(test)
                choice.alternative = side
                change(&choice)
                let result = try choice.run(columns), base = "tests.\(size).\(test.rawValue)\(name)", key = "\(base)[\(word)]"
                for (i, row) in result.rows.enumerated() {
                    out("\(key).stat\(i)", row.value)
                    for (j, df) in row.df.enumerated() { out("\(key).df\(i).\(j + 1)", df) }
                    if let p = row.p { out("\(key).p\(i)", p) }
                }
                guard side == .twoSided else { continue }
                for (i, e) in result.estimates.enumerated() {
                    out("\(base).est\(i)", e.value)
                    if let lower = e.lower, let upper = e.upper {
                        out("\(base).lower\(i)", lower)
                        out("\(base).upper\(i)", upper)
                    }
                }
                for (i, c) in result.comparisons.enumerated() {
                    out("\(base).cmp\(i).diff", c.difference)
                    out("\(base).cmp\(i).stat", c.statistic)
                    out("\(base).cmp\(i).p", c.p)
                    if let lower = c.lower, let upper = c.upper {
                        out("\(base).cmp\(i).lower", lower)
                        out("\(base).cmp\(i).upper", upper)
                    }
                }
            }
        }
        for test in HypothesisTest.allCases where test.family != .timeSeries || test == .runs || test == .ljungBox {
            try report(test) { c in
                c.variable = at("after")
                c.group = at("group")
                if test == .ljungBox { c.lags = 5 }
                switch test {
                case .oneSampleZ, .oneSampleT, .oneSampleEquivalence, .signedRank, .signTest: (c.reference, c.knownDeviation, c.margin) = (53, 7, 3)
                case .oneVariance: c.reference = 7
                case .oneRate: (c.variable, c.reference) = (at("visits"), 1.6)
                case .oneProportion, .binomial: (c.variable, c.level, c.reference) = (at("answer_1"), "Yes", 0.4)
                case .goodnessOfFit: (c.variable, c.shares) = (at("site"), ["S1": 0.3, "S2": 0.3, "S3": 0.4])
                case .twoSampleZ: (c.knownDeviation, c.secondDeviation) = (6, 7)
                case .twoSampleEquivalence: c.margin = 3
                case .twoRates: c.variable = at("visits")
                case .pairedT, .pairedEquivalence, .pairedSignedRank, .pairedSign, .pearson, .spearman, .kendall: (c.variable, c.second, c.margin) = (at("before"), at("after"), 3)
                case .partialCorrelation: (c.variable, c.second, c.columns) = (at("before"), at("after"), [at("other"), at("visits")])
                case .twoProportions: (c.variable, c.group, c.firstGroup) = (at("answer_1"), at("sex"), "F")
                case .severalProportions, .proportionTrend: c.variable = at("answer_1")
                case .mcNemar: (c.variable, c.second) = (at("answer_1"), at("answer_2"))
                case .kappa: (c.variable, c.second) = (at("rater_1"), at("rater_2"))
                case .twoWayAnova: c.factor = at("sex")
                case .repeatedAnova, .friedman, .quade, .page: c.columns = [at("before"), at("after"), at("later")]
                case .cochranQ: c.columns = [at("answer_1"), at("answer_2"), at("answer_3")]
                case .chiSquared, .gTest, .cramersV, .theilsU: c.variable = at("site")
                case .fisherExact: (c.variable, c.group) = (at("sex"), at("answer_1"))
                case .mantelHaenszel: (c.variable, c.group, c.factor) = (at("sex"), at("answer_1"), at("site"))
                case .hotellingOne: (c.columns, c.references) = ([at("before"), at("after"), at("other")], [at("before"): 50, at("after"): 53, at("other"): 20])
                case .hotellingTwo, .manova, .boxM, .bartlettSphericity: c.columns = [at("before"), at("after"), at("other")]
                case .logRank: (c.variable, c.second) = (at("months"), at("relapse"))
                default: break
                }
            }
        }
        // With equal values, or far from normal.
        try report(.kendall, "Ties") { ($0.variable, $0.second) = (at("before"), at("visits")) }
        try report(.kruskalWallis, "Ties") { ($0.variable, $0.group) = (at("visits"), at("group")) }
        try report(.mannWhitney, "Ties") { ($0.variable, $0.group) = (at("visits"), at("group")) }
        try report(.signedRank, "Ties") { ($0.variable, $0.reference) = (at("visits"), 1) }
        try report(.mcNemar, "Bowker") { ($0.variable, $0.second) = (at("rater_1"), at("rater_2")) }
        for test in [HypothesisTest.cramersV, .theilsU] { try report(test, "Strong") { ($0.variable, $0.group) = (at("rater_1"), at("rater_2")) } }
        for test in [HypothesisTest.andersonDarling, .lilliefors, .jarqueBera, .dagostino] { try report(test, "Skewed") { $0.variable = at("months") } }
    }
}

extension String {
    /// Whether this model is to be compared. OAS_MODELS can name some of them, separated by commas, so that slow ones can run side by side.
    fileprivate var isWanted: Bool {
        ProcessInfo.processInfo.environment["OAS_MODELS"].map { $0.split(separator: ",").contains { $0 == self } } ?? true
    }
}
