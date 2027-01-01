import Foundation
import OASCore
import OASData
import OASModels

/// Regressions of time series, in Validation/validate_dynamic_models.R and validate_dynamic_models.py.
func dynamicModelsReport(_ folder: URL, method: Optimizer.Method, _ out: (String, Double) -> Void) throws {
    let demand = try TextTable.read(contentsOf: folder.appending(path: "demand.csv")), series = try TextTable.read(contentsOf: folder.appending(path: "series.csv"))

    func report(_ name: String, _ table: DataTable, _ value: String, _ predictors: [String], _ model: SeriesModel, holdout: Int = 0) throws {
        func at(_ name: String) -> Int { table.columns.first { $0.name == name }!.id }
        var choice = SeriesChoice(value: at(value), time: at("month"))
        choice.predictors = predictors.map(at)
        var spec = SeriesSpecification(data: choice, model: model)
        (spec.horizon, spec.holdout) = (12, holdout)
        let fit = try SeriesFit.fit(spec, columns: table.columns, method: method)
        func put(_ key: String, _ x: Double?) { if let x { out("\(name).\(key)", x) } }
        for e in fit.estimates {
            // The keys are fields of a file with commas.
            let name = e.name.replacing(", ", with: " ")
            let part = switch e.part { case .longRun: "long"; case .adjustment: "pull"; case .shortRun: "short"; default: "coef" }
            put("\(part)[\(name)]", e.value)
            put("\(part).se[\(name)]", e.standardError)
            if let p = e.pValue, p > 1e-30 { put("\(part).p[\(name)]", p) }
            put("\(part).upper[\(name)]", e.upper)
        }
        put("loglik", fit.logLikelihood)
        put("aicc", fit.aicc)
        put("bic", fit.bic)
        put("variance", fit.variance)
        put("r2", fit.rSquared)
        for check in fit.checks {
            switch check.kind {
            case .relatedErrors(let lags): put("bg.lags", Double(lags)); put("bg", check.statistic); put("bg.p", check.pValue)
            case .bounds: put("bounds", check.statistic)
            case .cointegration(let lags): put("adf.lags", Double(lags)); put("adf", check.statistic); put("adf.p", check.pValue)
            case .unevenErrors: break
            }
        }
        for h in [1, 2, 6, 12] where h <= fit.forecasts.count {
            put("ahead[\(h)].mean", fit.forecasts[h - 1].mean)
            put("ahead[\(h)].upper95", fit.forecasts[h - 1].upper95)
        }
        put("kept.rmse", fit.holdoutAccuracy?.rootMeanSquare)
        put("fitted[40]", fit.fitted[39])
        put("tried", fit.tried > 0 ? Double(fit.tried) : nil)
        for c in fit.candidates.prefix(3) { put("rank[\(c.id + 1)]", c.aicc) }
        switch fit.model {
        case .ardl(let p, let q): for (i, v) in ([p] + q).enumerated() { put("lags[\(i)]", Double(v)) }
        case .errorCorrection(let lags), .neweyWest(let lags): put("lags", lags.map(Double.init))
        default: break
        }
    }

    try report("neweywest", demand, "trips", ["price", "warmth"], .neweyWest(lags: nil))
    try report("neweywest.9", demand, "trips", ["price", "warmth"], .neweyWest(lags: 9))
    try report("neweywest.0", series, "effect", ["stable"], .neweyWest(lags: 0))
    try report("related.ar", demand, "trips", ["price", "warmth"], .arima(ARIMAOrders(1, 0, 0), hasConstant: true))
    try report("related.arma", series, "effect", ["stable"], .arima(ARIMAOrders(1, 0, 1), hasConstant: true))
    try report("ardl", series, "effect", ["stable"], .ardl(p: 1, q: [2]))
    try report("ardl.two", demand, "trips", ["price", "warmth"], .ardl(p: 2, q: [1, 0]))
    try report("ardl.kept", series, "follower", ["walk"], .ardl(p: 2, q: [2]), holdout: 12)
    try report("ardl.automatic", demand, "trips", ["price", "warmth"], .automaticARDL(most: 3))
    try report("correction", series, "follower", ["walk"], .errorCorrection(lags: nil))
    try report("correction.0", series, "follower", ["walk"], .errorCorrection(lags: 0))
    try report("correction.two", demand, "trips", ["price", "warmth"], .errorCorrection(lags: 2), holdout: 12)
}
