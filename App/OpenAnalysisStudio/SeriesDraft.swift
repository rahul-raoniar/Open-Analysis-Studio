import OASData
import OASModels
import SwiftUI

/// The time series models as people look for them. Several of them are the same model with other settings.
enum SeriesKind: String, CaseIterable, Identifiable {
    case automaticARIMA, autoregressive, movingAverage, arma, arima, seasonalARIMA, arimax
    case automaticSmoothing, simpleSmoothing, holt, holtWinters, ets

    enum Group: CaseIterable {
        case arima, smoothing

        var title: LocalizedStringResource {
            switch self {
            case .arima: "ARIMA models"
            case .smoothing: "Exponential smoothing"
            }
        }
        var use: LocalizedStringResource {
            switch self {
            case .arima: "Each value depends on earlier values and earlier errors."
            case .smoothing: "A level, a trend and a season that move with every new value."
            }
        }
        var color: Color { self == .arima ? .blue : .teal }
        var kinds: [SeriesKind] { SeriesKind.allCases.filter { $0.group == self } }
    }

    var id: Self { self }
    var group: Group {
        switch self {
        case .automaticARIMA, .autoregressive, .movingAverage, .arma, .arima, .seasonalARIMA, .arimax: .arima
        case .automaticSmoothing, .simpleSmoothing, .holt, .holtWinters, .ets: .smoothing
        }
    }
    var symbol: String { group == .arima ? "waveform.path.ecg" : "chart.line.uptrend.xyaxis" }

    var title: LocalizedStringResource {
        switch self {
        case .automaticARIMA: "Automatic ARIMA"
        case .autoregressive: "Autoregressive (AR)"
        case .movingAverage: "Moving average (MA)"
        case .arma: "ARMA"
        case .arima: "ARIMA"
        case .seasonalARIMA: "Seasonal ARIMA"
        case .arimax: "ARIMA with predictors (ARIMAX)"
        case .automaticSmoothing: "Automatic smoothing (ETS)"
        case .simpleSmoothing: "Simple exponential smoothing"
        case .holt: "Holt’s trend"
        case .holtWinters: "Holt–Winters"
        case .ets: "ETS, every part chosen by you"
        }
    }

    var use: LocalizedStringResource {
        switch self {
        case .automaticARIMA: "Tries many ARIMA models and keeps the one with the lowest AICc. A good first choice."
        case .autoregressive: "For a series that varies around a fixed level, where high values tend to follow high ones."
        case .movingAverage: "For a series that varies around a fixed level, where a surprise is still felt a few steps later."
        case .arma: "Both an autoregressive and a moving average part, for a series around a fixed level."
        case .arima: "For a series that wanders or has a trend. Differences between neighboring values are modelled."
        case .seasonalARIMA: "For a pattern that returns every year, week or day, on top of what ARIMA describes."
        case .arimax: "A regression on other variables whose errors follow an ARIMA model."
        case .automaticSmoothing: "Tries every suitable form of exponential smoothing and keeps the one with the lowest AICc."
        case .simpleSmoothing: "For a level that shifts slowly, without trend or season. Every forecast is the last level."
        case .holt: "For a level with a trend, which may fade out."
        case .holtWinters: "For a level with a trend and a season."
        case .ets: "You choose the kind of error, trend and season."
        }
    }

    var hasP: Bool { [.autoregressive, .arma, .arima, .seasonalARIMA, .arimax].contains(self) }
    var hasQ: Bool { [.movingAverage, .arma, .arima, .seasonalARIMA, .arimax].contains(self) }
    var hasDifferences: Bool { [.arima, .seasonalARIMA, .arimax].contains(self) }
    var takesPredictors: Bool { self == .arimax || self == .automaticARIMA }
    var isAutomatic: Bool { self == .automaticARIMA || self == .automaticSmoothing }
}

/// The choices on the Time Series screen. What a model does not use stays here for the next one that does.
struct SeriesDraft: Equatable {
    var kind = SeriesKind.automaticARIMA
    var value: Int?
    var time: Int?
    var spacing = SeriesChoice.Spacing.automatic
    var measure = TimeSeries.Measure.mean
    var fillsGaps = false
    var usesLogarithm = false
    var predictors: [Int] = []
    var p = 1, d = 1, q = 1, seasonalP = 0, seasonalD = 1, seasonalQ = 1
    /// A regression can have a seasonal part, and need not.
    var hasSeasonalPart = false
    var hasConstant = true
    /// Nil takes the usual one for the dates.
    var season: Int?
    var hasRelativeErrors = false
    var trend = SmoothingForm.Trend.additive
    var seasonal = SmoothingForm.Season.additive
    var isDamped = false
    var horizon = 12
    var holdout = 0

    var usesSeason: Bool {
        switch kind {
        case .automaticARIMA, .automaticSmoothing, .seasonalARIMA, .holtWinters: true
        case .arimax: hasSeasonalPart
        case .ets: seasonal != .none
        default: false
        }
    }

    /// Nil until a variable is chosen.
    var choice: SeriesChoice? {
        guard let value else { return nil }
        var c = SeriesChoice(value: value, time: time)
        (c.spacing, c.measure, c.fillsGaps, c.usesLogarithm) = (spacing, measure, fillsGaps, usesLogarithm)
        c.predictors = kind.takesPredictors ? predictors : []
        return c
    }

    func season(_ suggested: Int?) -> Int? { season ?? suggested ?? (kind.isAutomatic ? 1 : nil) }

    /// The differences of both kinds. With two or more there is no constant.
    var differences: Int { (kind.hasDifferences ? d : 0) + (usesSeason && kind.group == .arima ? seasonalD : 0) }

    func specification(suggestedSeason: Int?) -> SeriesSpecification? {
        guard let choice, missing(suggestedSeason: suggestedSeason) == nil else { return nil }
        let m = season(suggestedSeason) ?? 1
        let model: SeriesModel = switch kind {
        case .automaticARIMA: .automaticARIMA(season: m)
        case .automaticSmoothing: .automaticSmoothing(season: m)
        case .autoregressive, .movingAverage, .arma, .arima, .seasonalARIMA, .arimax:
            .arima(ARIMAOrders(kind.hasP ? p : 0, kind.hasDifferences ? d : 0, kind.hasQ ? q : 0, seasonal: usesSeason ? (seasonalP, seasonalD, seasonalQ) : (0, 0, 0), season: usesSeason ? m : 1),
                   hasConstant: hasConstant && differences < 2)
        case .simpleSmoothing: .smoothing(SmoothingForm(relativeErrors: hasRelativeErrors))
        case .holt: .smoothing(SmoothingForm(relativeErrors: hasRelativeErrors, trend: isDamped ? .damped : .additive))
        case .holtWinters: .smoothing(SmoothingForm(relativeErrors: hasRelativeErrors || seasonal == .multiplicative, trend: isDamped ? .damped : .additive, seasonal: seasonal == .multiplicative ? .multiplicative : .additive, season: m))
        case .ets: .smoothing(SmoothingForm(relativeErrors: hasRelativeErrors || seasonal == .multiplicative, trend: trend, seasonal: seasonal, season: seasonal == .none ? 1 : m))
        }
        var s = SeriesSpecification(data: choice, model: model)
        (s.horizon, s.holdout) = (horizon, holdout)
        return s
    }

    /// What still has to be chosen.
    func missing(suggestedSeason: Int?) -> LocalizedStringResource? {
        if value == nil { return "Choose the variable to forecast." }
        if kind == .arimax, predictors.isEmpty { return "Choose at least one predictor." }
        if usesSeason, !kind.isAutomatic, (season(suggestedSeason) ?? 1) < 2 { return "Enter the length of the season, such as 12 for months." }
        return nil
    }

    /// Leaves out variables that do not suit, and fills in the first choices.
    mutating func makeSuitable(_ variables: [Variable]) {
        func isNumeric(_ i: Int) -> Bool { variables.indices.contains(i) && variables[i].column.kind == .numeric }
        if let t = time, !variables.indices.contains(t) || ![.date, .numeric].contains(variables[t].column.kind) { time = nil }
        if let v = value, !isNumeric(v) { value = nil }
        if value == nil {
            // A first visit: the first date is almost certainly the time.
            if time == nil { time = variables.first { $0.column.kind == .date }?.id }
            value = variables.first { $0.column.kind == .numeric && $0.id != time && !$0.column.hints.contains(.looksLikeIdentifier) }?.id
        }
        if time == value { time = nil }
        predictors = predictors.filter { isNumeric($0) && $0 != value && $0 != time }
    }
}
