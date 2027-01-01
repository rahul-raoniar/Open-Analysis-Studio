import Foundation
import OASCore
import OASData
import OASModels

/// Time series models, in Validation/validate_series_models.R and validate_series_models.py.
func seriesModelsReport(_ folder: URL, method: Optimizer.Method, _ out: (String, Double) -> Void) throws {
    let demand = try TextTable.read(contentsOf: folder.appending(path: "demand.csv")), series = try TextTable.read(contentsOf: folder.appending(path: "series.csv"))

    func report(_ name: String, _ table: DataTable, _ value: String, _ model: SeriesModel, predictors: [String] = [], log: Bool = false, holdout: Int = 0) throws {
        func at(_ name: String) -> Int { table.columns.first { $0.name == name }!.id }
        var choice = SeriesChoice(value: at(value), time: at("month"))
        choice.predictors = predictors.map(at)
        choice.usesLogarithm = log
        var spec = SeriesSpecification(data: choice, model: model)
        (spec.horizon, spec.holdout) = (24, holdout)
        let fit = try SeriesFit.fit(spec, columns: table.columns, method: method)
        func put(_ key: String, _ x: Double?) { if let x { out("\(name).\(key)", x) } }
        for e in fit.estimates {
            put("coef[\(e.name)]", e.value)
            put("se[\(e.name)]", e.standardError)
            // Far smaller ones say more about the last digit of the estimate than about the formula.
            if let p = e.pValue, p > 1e-30 { put("p[\(e.name)]", p) }
        }
        put("loglik", fit.logLikelihood)
        put("aic", fit.aic)
        put("aicc", fit.aicc)
        put("bic", fit.bic)
        put("variance", fit.variance)
        for h in [1, 2, 6, 12, 13, 24] where h <= fit.forecasts.count {
            let f = fit.forecasts[h - 1]
            put("ahead[\(h)].mean", f.mean)
            put("ahead[\(h)].lower80", f.lower80)
            put("ahead[\(h)].upper95", f.upper95)
        }
        for t in [30, 31, 100] { put("fitted[\(t)]", fit.fitted[t - 1]); put("residual[\(t)]", fit.residuals[t - 1]) }
        put("box", fit.ljungBox?.statistic)
        put("box.p", fit.ljungBox?.pValue)
        put("rmse", fit.accuracy?.rootMeanSquare)
        put("mae", fit.accuracy?.meanAbsolute)
        put("mape", fit.accuracy?.meanAbsolutePercent)
        put("mase", fit.accuracy?.scaled)
        put("kept.rmse", fit.holdoutAccuracy?.rootMeanSquare)
        put("kept.mase", fit.holdoutAccuracy?.scaled)
    }

    func arima(_ name: String, _ table: DataTable, _ value: String, _ orders: ARIMAOrders, constant: Bool = false, predictors: [String] = [], log: Bool = false, holdout: Int = 0) throws {
        try report("arima.\(name)", table, value, .arima(orders, hasConstant: constant), predictors: predictors, log: log, holdout: holdout)
    }
    try arima("ar", series, "stable", ARIMAOrders(1, 0, 0), constant: true)
    try arima("arma", series, "effect", ARIMAOrders(2, 0, 1), constant: true)
    try arima("drift", series, "walk", ARIMAOrders(0, 1, 1), constant: true)
    try arima("walk", series, "walk", ARIMAOrders(0, 1, 0))
    try arima("seasonal", demand, "sales", ARIMAOrders(0, 1, 1, seasonal: (0, 1, 1), season: 12))
    try arima("airline", demand, "sales", ARIMAOrders(1, 1, 1, seasonal: (1, 1, 0), season: 12), log: true, holdout: 12)
    try arima("predictors", demand, "trips", ARIMAOrders(1, 0, 0), constant: true, predictors: ["price", "warmth"])
    try arima("predictors.difference", demand, "trips", ARIMAOrders(1, 1, 1), constant: true, predictors: ["price", "warmth"])

    func smoothing(_ name: String, _ table: DataTable, _ value: String, _ form: SmoothingForm) throws { try report("smoothing.\(name)", table, value, .smoothing(form)) }
    try smoothing("ANN", series, "walk", SmoothingForm())
    try smoothing("MNN", series, "walk", SmoothingForm(relativeErrors: true))
    try smoothing("AAN", series, "walk", SmoothingForm(trend: .additive))
    try smoothing("MAdN", demand, "sales", SmoothingForm(relativeErrors: true, trend: .damped))
    try smoothing("ANA", demand, "sales", SmoothingForm(seasonal: .additive, season: 12))
    try smoothing("AAdA", demand, "sales", SmoothingForm(trend: .damped, seasonal: .additive, season: 12))
    try smoothing("MAA", demand, "sales", SmoothingForm(relativeErrors: true, trend: .additive, seasonal: .additive, season: 12))
    try smoothing("MNM", demand, "sales", SmoothingForm(relativeErrors: true, seasonal: .multiplicative, season: 12))
    try smoothing("MAdM", demand, "sales", SmoothingForm(relativeErrors: true, trend: .damped, seasonal: .multiplicative, season: 12))
    try smoothing("MAM", demand, "sales", SmoothingForm(relativeErrors: true, trend: .additive, seasonal: .multiplicative, season: 12))
}
