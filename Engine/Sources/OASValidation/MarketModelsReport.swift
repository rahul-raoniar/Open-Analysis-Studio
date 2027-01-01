import Foundation
import OASCore
import OASData
import OASModels

/// Writes what the newer time series models give, under names that the R and Python scripts use too.
struct SeriesReporter {
    let table: DataTable, time: String, method: Optimizer.Method
    let out: (String, Double) -> Void

    @discardableResult func callAsFunction(_ name: String, _ value: String, _ model: SeriesModel, with predictors: [String] = [], horizon: Int = 12, holdout: Int = 0) throws -> SeriesFit {
        func at(_ name: String) -> Int { table.columns.first { $0.name == name }!.id }
        var choice = SeriesChoice(value: at(value), time: at(time))
        choice.predictors = predictors.map(at)
        var spec = SeriesSpecification(data: choice, model: model)
        (spec.horizon, spec.holdout) = (horizon, holdout)
        let fit = try SeriesFit.fit(spec, columns: table.columns, method: method)
        func put(_ key: String, _ x: Double?) { if let x { out("\(name).\(key)", x) } }
        for e in fit.estimates {
            // The keys are fields of a file with commas.
            let label = ((e.group.map { $0 + ": " } ?? "") + e.name).replacing(", ", with: " ")
            put("\(e.part.rawValue)[\(label)]", e.value)
            put("\(e.part.rawValue).se[\(label)]", e.standardError)
            if let p = e.pValue, p > 1e-30 { put("\(e.part.rawValue).p[\(label)]", p) }
            put("\(e.part.rawValue).upper[\(label)]", e.upper)
        }
        put("loglik", fit.logLikelihood)
        put("aicc", fit.aicc)
        put("bic", fit.bic)
        for f in fit.figures { put(f.kind.rawValue, f.value) }
        if let test = fit.ljungBox { put("ljung", test.statistic); put("ljung.p", test.pValue) }
        for check in fit.checks { if case .unevenErrors(let lags) = check.kind { put("arch.lags", Double(lags)); put("arch", check.statistic); put("arch.p", check.pValue) } }
        for check in fit.checks { if case .linearity = check.kind { put("linearity", check.statistic); put("linearity.p", check.pValue) } }
        if let system = fit.system {
            for check in fit.checks { if case .relatedErrorsOfAll(let lags, let df) = check.kind { put("portmanteau.lags", Double(lags)); put("portmanteau.df", Double(df)); put("portmanteau", check.statistic); put("portmanteau.p", check.pValue) } }
            for t in system.rankTests { put("rank.trace[\(t.rank)]", t.trace); put("rank.largest[\(t.rank)]", t.largest); put("rank.limit[\(t.rank)]", t.traceLimits[1]); put("rank.largest.limit[\(t.rank)]", t.largestLimits[2]) }
            put("relations", system.rank.map(Double.init))
            for g in system.influences { put("granger[\(system.names[g.cause]) to \(system.names[g.effect])]", g.statistic); if g.pValue > 1e-30 { put("granger.p[\(system.names[g.cause]) to \(system.names[g.effect])]", g.pValue) } }
            for r in system.responses { for h in [0, 1, 4, 12] { put("response[\(system.names[r.shock]) to \(system.names[r.effect]);\(h)]", r.values[h]); put("response.upper[\(system.names[r.shock]) to \(system.names[r.effect]);\(h)]", r.upper[h]) } }
            for (i, steps) in system.shares.enumerated() { for h in [1, 5, 12] { for (j, x) in steps[h - 1].enumerated() { put("share[\(system.names[i]) from \(system.names[j]);\(h)]", x) } } }
            put("correlation", system.correlations[1][0])
            for (i, f) in system.forecasts.enumerated() { for h in [1, 12] { put("ahead[\(system.names[i + 1]);\(h)].mean", f[h - 1].mean); put("ahead[\(system.names[i + 1]);\(h)].upper95", f[h - 1].upper95) } }
        }
        for path in fit.paths {
            let label = path.kind.rawValue + (path.name.isEmpty ? "" : "[\(path.name)]")
            for t in [20, 60, fit.data.count] { put("\(label).\(t)", path.values[t - 1]); put("\(label).upper.\(t)", path.upper?[t - 1]) }
            for h in [1, 12] where h <= path.ahead.count { put("\(label).ahead\(h)", path.ahead[h - 1]) }
        }
        for h in [1, 2, 6, 12] where h <= fit.forecasts.count {
            put("ahead[\(h)].mean", fit.forecasts[h - 1].mean)
            put("ahead[\(h)].lower80", fit.forecasts[h - 1].lower80)
            put("ahead[\(h)].upper95", fit.forecasts[h - 1].upper95)
        }
        put("kept.rmse", fit.holdoutAccuracy?.rootMeanSquare)
        put("fitted[40]", fit.fitted[39])
        put("tried", fit.tried > 0 ? Double(fit.tried) : nil)
        for c in fit.candidates.prefix(3) { put("rank[\(c.id + 1)]", c.aicc) }
        return fit
    }
}

/// Models of volatility, in Validation/validate_volatility.R and validate_volatility.py.
func volatilityReport(_ folder: URL, method: Optimizer.Method, _ out: @escaping (String, Double) -> Void) throws {
    let report = SeriesReporter(table: try TextTable.read(contentsOf: folder.appending(path: "markets.csv")), time: "day", method: method, out: out)
    try report("arch", "calm", .volatility(.init(.garch, errors: 2, variances: 0)))
    try report("garch", "calm", .volatility(.init(.garch)))
    try report("garch.t", "returns", .volatility(.init(.garch, hasHeavyTails: true)))
    try report("garch.ar", "returns", .volatility(.init(.garch, lags: 2)))
    try report("gjr", "returns", .volatility(.init(.gjr)))
    try report("gjr.t", "returns", .volatility(.init(.gjr, lags: 1, hasHeavyTails: true)), holdout: 12)
    try report("egarch", "returns", .volatility(.init(.egarch)))
    try report("egarch.t", "returns", .volatility(.init(.egarch, hasHeavyTails: true)))
    try report("volatility.automatic", "returns", .automaticVolatility(lags: 0))
}

/// Models of several series, in Validation/validate_systems.R and validate_systems.py.
func systemsReport(_ folder: URL, method: Optimizer.Method, _ out: @escaping (String, Double) -> Void) throws {
    let report = SeriesReporter(table: try TextTable.read(contentsOf: folder.appending(path: "system.csv")), time: "month", method: method, out: out)
    try report("var", "output", .vectorAutoregression(lags: 2), with: ["prices", "interest"])
    try report("var.automatic", "prices", .vectorAutoregression(lags: nil), with: ["output"], holdout: 12)
    try report("vecm", "wages", .vectorCorrection(lags: 1, rank: nil), with: ["rents", "fares"])
    try report("vecm.one", "fares", .vectorCorrection(lags: 2, rank: 1), with: ["wages", "rents"])
    try report("vecm.none", "fares", .vectorCorrection(lags: 0, rank: 0), with: ["rents"])
    try report("vecm.automatic", "rents", .vectorCorrection(lags: nil, rank: nil), with: ["wages"])
}

/// Structural models, in Validation/validate_structural.R and validate_structural.py.
func structuralReport(_ folder: URL, method: Optimizer.Method, _ out: @escaping (String, Double) -> Void) throws {
    let demand = SeriesReporter(table: try TextTable.read(contentsOf: folder.appending(path: "demand.csv")), time: "month", method: method, out: out)
    let series = SeriesReporter(table: try TextTable.read(contentsOf: folder.appending(path: "series.csv")), time: "month", method: method, out: out)
    try series("level", "stable", .structural(.init(.level)))
    try series("level.effect", "effect", .structural(.init(.level)), with: ["stable"])
    try series("trend", "walk", .structural(.init(.slope)))
    try series("trend.changing", "effect", .structural(.init(.level, changesCoefficients: true)), with: ["stable", "walk"])
    try demand("seasonal", "sales", .structural(.init(.slope, season: 12)), holdout: 12)
    try demand("seasonal.smooth", "trips", .structural(.init(.smooth, season: 12)), with: ["price"])
}

/// Models with regimes and models of counts, in Validation/validate_regimes.R and validate_regimes.py.
func regimesReport(_ folder: URL, method: Optimizer.Method, _ out: @escaping (String, Double) -> Void) throws {
    let report = SeriesReporter(table: try TextTable.read(contentsOf: folder.appending(path: "markets.csv")), time: "day", method: method, out: out)
    try report("switching", "pulse", .regimes(.init()))
    try report("switching.all", "pulse", .regimes(.init(lags: 1, switchesCoefficients: true)), with: ["heat"], holdout: 12)
    try report("switching.three", "pulse", .regimes(.init(regimes: 3, lags: 0, switchesVariance: false)))
    try report("threshold", "turn", .threshold(.init(lags: 2)))
    try report("threshold.set", "turn", .threshold(.init(lags: 1, delay: 2)), holdout: 12)
    try report("threshold.ties", "arrivals", .threshold(.init(lags: 1)))
    try report("threshold.none", "returns", .threshold(.init(lags: 3)))
    try report("counts", "arrivals", .counts(.init()), with: ["heat"])
    try report("counts.linear", "arrivals", .counts(.init(isLog: false)), with: ["heat"], holdout: 12)
    try report("counts.poisson", "arrivals", .counts(.init(counts: 2, means: 0, isNegativeBinomial: false)))
    try report("counts.linear.poisson", "arrivals", .counts(.init(isLog: false, isNegativeBinomial: false)))
}
