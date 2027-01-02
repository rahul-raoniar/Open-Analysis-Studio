import Foundation
import OASData

/// A fitted time series model in a file of saved models. The series itself is made again from the data and the choices.
struct StoredSeries: Codable {
    let specification: SeriesSpecification
    let model: SeriesModel
    let name: String
    let estimates: [SeriesEstimate]
    let logLikelihood: Double
    let parameterCount, observations, season, tried: Int
    let variance: Double
    let fitted, residuals: [Double?]
    let forecasts: [SeriesForecast]
    let candidates: [SeriesFit.Candidate]
    let warnings: [SeriesFit.Warning]
    let ljungBox: SeriesFit.LjungBox?
    let degreesOfFreedom: Int?
    let rSquared: Double?
    let checks: [SeriesCheck]
    let accuracy, holdoutAccuracy: SeriesAccuracy?
    let autoregressiveRoots, movingAverageRoots: [SIMD2<Double>]
    /// Missing in files of version 0.9.0.
    let paths: [SeriesPath]?
    let figures: [SeriesFigure]?
    let system: SeriesSystem?

    init(_ fit: SeriesFit) {
        (specification, model, name, estimates) = (fit.specification, fit.model, fit.name, fit.estimates)
        (logLikelihood, parameterCount, observations, season, tried, variance) = (fit.logLikelihood, fit.parameterCount, fit.observations, fit.season, fit.tried, fit.variance)
        (fitted, residuals, forecasts, candidates, warnings) = (fit.fitted, fit.residuals, fit.forecasts, fit.candidates, fit.warnings)
        (ljungBox, degreesOfFreedom, rSquared, checks) = (fit.ljungBox, fit.degreesOfFreedom, fit.rSquared, fit.checks)
        (accuracy, holdoutAccuracy) = (fit.accuracy, fit.holdoutAccuracy)
        (autoregressiveRoots, movingAverageRoots) = (fit.roots.autoregressive, fit.roots.movingAverage)
        (paths, figures) = (fit.paths.isEmpty ? nil : fit.paths, fit.figures.isEmpty ? nil : fit.figures)
        system = fit.system
    }
}

extension SeriesFit {
    /// Throws `SavedModels.Problem.damaged` if the results cannot belong to these data.
    init(_ stored: StoredSeries, columns: [DataColumn]) throws {
        let damaged = SavedModels.Problem.damaged, spec = stored.specification, choice = spec.data
        guard ([choice.value] + [choice.time, choice.comparison].compactMap { $0 } + choice.predictors).allSatisfy(columns.indices.contains),
              let whole = try? SeriesData(choice, columns: columns), spec.holdout >= 0, spec.holdout <= whole.count / 2 else { throw damaged }
        let data = spec.holdout == 0 ? whole : whole.withoutLast(spec.holdout)
        let steps = spec.model.isExplanation ? 0 : spec.holdout > 0 ? spec.holdout : spec.horizon
        guard stored.fitted.count == data.count, stored.residuals.count == data.count, stored.forecasts.count == steps, stored.season >= 1,
              stored.observations > 0, stored.observations <= data.count, (stored.holdoutAccuracy != nil) == (spec.holdout > 0),
              stored.forecasts.allSatisfy({ ($0.observed != nil) == (spec.holdout > 0) }) else { throw damaged }

        (specification, model, name, self.data, estimates) = (spec, stored.model, stored.name, data, stored.estimates)
        (logLikelihood, parameterCount, observations, variance) = (stored.logLikelihood, stored.parameterCount, stored.observations, stored.variance)
        (fitted, residuals, forecasts) = (stored.fitted, stored.residuals, stored.forecasts)
        (ljungBox, degreesOfFreedom, rSquared, checks, accuracy, season) = (stored.ljungBox, stored.degreesOfFreedom, stored.rSquared, stored.checks, stored.accuracy, stored.season)
        (candidates, tried, warnings, holdoutAccuracy) = (stored.candidates, stored.tried, stored.warnings, stored.holdoutAccuracy)
        (paths, figures, system) = (stored.paths ?? [], stored.figures ?? [], stored.system)
        guard (system != nil) == model.isSystem, system?.fits(data.predictors.count + 1, steps) ?? true else { throw damaged }
        guard paths.allSatisfy({ p in [p.values, p.lower ?? p.values, p.upper ?? p.values].allSatisfy { $0.count == data.count } && [0, steps].contains(p.ahead.count) }) else { throw damaged }
        roots = (stored.autoregressiveRoots, stored.movingAverageRoots)
    }
}
