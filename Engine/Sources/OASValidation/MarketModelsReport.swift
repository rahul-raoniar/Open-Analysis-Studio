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
