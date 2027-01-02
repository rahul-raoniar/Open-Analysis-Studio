import Foundation
import OASCore
import OASData
import OASModels

/// Interrupted time series, in Validation/validate_interrupted.R and validate_interrupted.py.
func interruptedReport(_ folder: URL, _ out: (String, Double) -> Void) throws {
    let table = try TextTable.read(contentsOf: folder.appending(path: "programme.csv"))
    func report(_ name: String, _ change: InterventionForm.Change, _ errors: InterventionForm.Errors, lags: Int? = nil, transition: Int = 0, season: Int? = nil,
                predictors: [String] = [], comparison: String? = nil, usesLogarithm: Bool = false) throws {
        func at(_ name: String) -> Int { table.columns.first { $0.name == name }!.id }
        var choice = SeriesChoice(value: at("admissions"), time: at("month"))
        (choice.predictors, choice.comparison, choice.usesLogarithm) = (predictors.map(at), comparison.map(at), usesLogarithm)
        // July 2020.
        var form = InterventionForm(start: TimePeriod.month.start(of: 12 * 2020 + 6))
        (form.change, form.errors, form.lags, form.transition, form.season) = (change, errors, lags, transition, season)
        let fit = try SeriesFit.fit(SeriesSpecification(data: choice, model: .interrupted(form)), columns: table.columns)
        func put(_ key: String, _ x: Double?) { if let x { out("\(name).\(key)", x) } }
        for e in fit.estimates {
            // The keys are fields of a file with commas.
            let key = "[" + e.name.replacing(", ", with: " ") + "]", part = switch e.part { case .effect: "effect"; case .share: "share"; case .arma: "rho"; default: "coef" }
            put(part + key, e.value)
            put("\(part).se\(key)", e.standardError)
            if let p = e.pValue, p > 1e-30 { put("\(part).p\(key)", p) }
            put("\(part).lower\(key)", e.lower)
            put("\(part).df\(key)", e.degreesOfFreedom)
        }
        put("loglik", fit.logLikelihood)
        put("variance", fit.variance)
        put("r2", fit.rSquared)
        for t in [1, 60, 96] { put("fitted[\(t)]", fit.fitted[t - 1]); put("residual[\(t)]", fit.residuals[t - 1]) }
        for t in [60, 96] {
            put("expected[\(t)]", fit.paths[0].values[t - 1])
            put("expected.lower[\(t)]", fit.paths[0].lower?[t - 1])
            put("path[\(t)]", fit.paths[1].values[t - 1])
            put("path.upper[\(t)]", fit.paths[1].upper?[t - 1])
        }
        if case .interrupted(let f) = fit.model { put("lags", f.lags.map(Double.init)) }
    }
    try report("plain", .levelAndSlope, .related)
    try report("season", .levelAndSlope, .related, season: 12, predictors: ["temperature"])
    try report("transition", .level, .related, transition: 3, predictors: ["temperature"])
    try report("newey", .levelAndSlope, .neweyWest, season: 12)
    try report("newey.7", .levelAndSlope, .neweyWest, lags: 7, transition: 2)
    try report("independent", .slope, .independent, season: 4)
    try report("log", .levelAndSlope, .related, season: 12, usesLogarithm: true)
    try report("log.comparison", .levelAndSlope, .related, comparison: "elsewhere", usesLogarithm: true)
    try report("comparison", .levelAndSlope, .neweyWest, comparison: "elsewhere")
    try report("comparison.related", .slope, .related, comparison: "elsewhere")
}
