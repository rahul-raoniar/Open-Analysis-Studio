import Foundation
import OASCore
import OASData

/// A time series model with its settings.
public enum SeriesModel: Equatable, Sendable, Codable {
    /// With regressors this is a regression with ARIMA errors. The constant is the mean without differences and the drift with one.
    case arima(ARIMAOrders, hasConstant: Bool)
    /// The ARIMA model with the lowest AICc.
    case automaticARIMA(season: Int)
    case smoothing(SmoothingForm)
    /// The smoothing model with the lowest AICc.
    case automaticSmoothing(season: Int)
    /// Least squares whose standard errors allow for related errors. Nil takes the usual number of lags.
    case neweyWest(lags: Int?)
    /// The lags of the series, at least 1, and of each predictor, from 0.
    case ardl(p: Int, q: [Int])
    /// The ARDL model with the lowest AICc, with up to this many lags of each variable.
    case automaticARDL(most: Int)
    /// Nil takes the number of lags with the lowest AICc.
    case errorCorrection(lags: Int?)
    case volatility(VolatilityForm)
    /// The volatility model with the lowest AICc, with this many earlier values in the mean.
    case automaticVolatility(lags: Int)
    /// The series and its predictors explain each other. Nil takes the number of lags with the lowest AICc.
    case vectorAutoregression(lags: Int?)
    /// The same for series that wander, with lags of the changes and a number of long-run relations. Nil takes the number that Johansen's trace test finds.
    case vectorCorrection(lags: Int?, rank: Int?)
    /// A level, a trend, a season and effects that can each change over time.
    case structural(StructuralForm)
    case regimes(RegimeForm)
    case threshold(ThresholdForm)
    case counts(CountForm)
    /// A level and a trend that may change when something is introduced.
    case interrupted(InterventionForm)

    public var isInterrupted: Bool { if case .interrupted = self { true } else { false } }
    /// Explains the series, and forecasts nothing.
    public var isExplanation: Bool {
        switch self {
        case .neweyWest, .interrupted: true
        default: false
        }
    }
    /// The predictors are forecast too, so none of their later values are needed.
    public var isSystem: Bool {
        switch self {
        case .vectorAutoregression, .vectorCorrection: true
        default: false
        }
    }
}

/// What to fit and how far to look ahead.
public struct SeriesSpecification: Equatable, Sendable, Codable {
    public var data: SeriesChoice
    public var model: SeriesModel
    public var horizon = 12
    /// The last values that are kept aside to see how good the forecasts are.
    public var holdout = 0
    public init(data: SeriesChoice, model: SeriesModel) { (self.data, self.model) = (data, model) }
}

public struct SeriesEstimate: Sendable, Codable, Identifiable {
    public enum Part: String, Sendable, Codable { case regression, arma, smoothing, start, longRun, adjustment, shortRun, variance, finish, deviation, spread, transition, dispersion, effect, share }
    public let id: Int
    public let part: Part
    public let name: String
    public let value: Double
    public var standardError: Double?
    public var statistic: Double?
    public var pValue: Double?
    public var lower: Double?, upper: Double?
    /// The equation or the regime it belongs to, in models with several.
    public var group: String?
    /// Of t, where each estimate has its own number.
    public var degreesOfFreedom: Double?
}

public struct SeriesForecast: Sendable, Codable, Identifiable {
    public let id: Int
    public let label: String
    public let place: Double
    public let mean: Double
    public let lower80: Double, upper80: Double, lower95: Double, upper95: Double
    /// The value that was kept aside, if this time has one.
    public var observed: Double?
}

/// How far forecasts are from the values.
public struct SeriesAccuracy: Sendable, Codable {
    public let rootMeanSquare: Double, meanAbsolute: Double
    /// Nil if a value is 0.
    public let meanAbsolutePercent: Double?
    /// Against repeating the value of the season before (Hyndman & Koehler 2006). Below 1 is better than that.
    public let scaled: Double?

    init?(_ pairs: [(value: Double, forecast: Double)], history: [Double], season: Int) {
        guard !pairs.isEmpty else { return nil }
        let n = Double(pairs.count), e = pairs.map { $0.value - $0.forecast }
        rootMeanSquare = (e.reduce(0) { $0 + $1 * $1 } / n).squareRoot()
        let absolute = e.reduce(0) { $0 + abs($1) } / n
        meanAbsolute = absolute
        meanAbsolutePercent = pairs.contains { $0.value == 0 } ? nil : pairs.reduce(0) { $0 + abs(($1.value - $1.forecast) / $1.value) } / n
        let steps = zip(history.dropFirst(season), history).map { abs($0 - $1) }, naive = steps.reduce(0, +) / Double(max(1, steps.count))
        scaled = naive > 0 ? absolute / naive : nil
    }
}

public struct SeriesFit: Sendable {
    public enum Warning: Sendable, Equatable, Codable {
        /// A root of the moving average lies on the unit circle.
        case movingAverageAtLimit
        case autoregressionNearLimit
        /// The errors still depend on each other.
        case relatedErrors
        /// Values of the predictors after the end were not in the data, and the last ones are used instead.
        case predictorsHeld(steps: Int)
        case fewValues
        /// Shocks to the variance do not fade.
        case volatilityNeverSettles
        /// A model of levels that do not return to a mean, and a model of changes for series that do.
        case systemWanders, systemStaysAroundLevels
        /// The effects of earlier counts and means add up to 1 or more.
        case countsNeverSettle
    }
    public struct Candidate: Sendable, Codable, Identifiable {
        public let id: Int
        public let name: String
        public let parameters: Int
        public let aicc: Double
    }

    public let specification: SeriesSpecification
    /// The model with the orders or the form that were used, also if the app chose them.
    public let model: SeriesModel
    /// As papers write it.
    public let name: String
    public let data: SeriesData
    public let estimates: [SeriesEstimate]
    public let logLikelihood: Double
    /// All parameters, with the variance.
    public let parameterCount: Int
    /// The values the likelihood is made of, fewer than the series if differences were taken.
    public let observations: Int
    public let variance: Double
    /// In the units of the series. Nil at the start, where differences have no value.
    public let fitted: [Double?]
    /// Errors of the one-step forecasts on a common scale.
    public let residuals: [Double?]
    public let forecasts: [SeriesForecast]
    /// The best models of an automatic choice, and how many were tried.
    public internal(set) var candidates: [Candidate] = []
    public internal(set) var tried = 0
    public internal(set) var warnings: [Warning] = []
    public let ljungBox: LjungBox?
    /// Nil where tests use the normal distribution.
    public let degreesOfFreedom: Int?
    public let rSquared: Double?
    public let checks: [SeriesCheck]
    public let accuracy: SeriesAccuracy?
    public internal(set) var holdoutAccuracy: SeriesAccuracy?
    /// Roots of the two polynomials, each turned into its inverse, which lies inside the unit circle.
    public internal(set) var roots: (autoregressive: [SIMD2<Double>], movingAverage: [SIMD2<Double>]) = ([], [])

    /// What changes over time inside the model, and numbers that sum it up.
    public let paths: [SeriesPath]
    public let figures: [SeriesFigure]
    /// Of a model of several series.
    public let system: SeriesSystem?

    public var aic: Double { -2 * logLikelihood + 2 * Double(parameterCount) }
    public var aicc: Double { system?.aicc ?? Self.aicc(logLikelihood, parameterCount, observations) }
    public var bic: Double { -2 * logLikelihood + log(Double(observations)) * Double(parameterCount) }
    static func aicc(_ l: Double, _ k: Int, _ n: Int) -> Double {
        n - k - 1 > 0 ? -2 * l + 2 * Double(k) + 2 * Double(k * (k + 1)) / Double(n - k - 1) : .infinity
    }

    public struct LjungBox: Sendable, Codable { public let statistic: Double, lags: Int, df: Int, pValue: Double }

    /// What a fit of one model gives, before it is described.
    struct Parts {
        var model: SeriesModel, name: String, estimates: [SeriesEstimate], logLikelihood: Double, parameterCount: Int, observations: Int, variance: Double
        /// On the scale of the model.
        var fitted: [Double?], residuals: [Double?], forecasts: [(mean: Double, deviation: Double)]
        /// Coefficients that use up degrees of freedom of the errors.
        var fittedLags: Int, season: Int
        var warnings: [Warning] = [], roots: (autoregressive: [SIMD2<Double>], movingAverage: [SIMD2<Double>]) = ([], [])
        /// Of a regression by least squares.
        var degreesOfFreedom: Int?, rSquared: Double?, checks: [SeriesCheck] = []
        /// How many standard deviations the intervals of 80% and 95% reach, if the errors are not normal.
        var reach: (Double, Double)?
        /// The intervals themselves, if they come from simulated futures.
        var limits: [(low80: Double, high80: Double, low95: Double, high95: Double)]?
        /// The model takes the errors as independent, or as depending on the one before.
        var isAboutTime: Bool { if case .interrupted(let form) = model { form.errors != .neweyWest } else { false } }
        var paths: [SeriesPath] = [], figures: [SeriesFigure] = [], system: SeriesSystem?
    }

    public static func fit(_ specification: SeriesSpecification, columns: [DataColumn], method: Optimizer.Method = .newtonRaphson, isCancelled: @escaping @Sendable () -> Bool = { false }) throws -> SeriesFit {
        let all = try SeriesData(specification.data, columns: columns), kept = specification.holdout
        guard specification.horizon > 0, specification.horizon <= 1000 else { throw SeriesProblem("Choose between 1 and 1,000 forecasts.") }
        if kept > 0, specification.model.isExplanation { throw SeriesProblem("This model explains a series and does not forecast it, so no values can be kept aside.") }
        guard kept == 0 else {
            guard kept > 0, kept <= all.count / 2 else { throw SeriesProblem("At most half of the series can be kept aside.") }
            let early = all.withoutLast(kept)
            var fit = try fit(specification, early, horizon: kept, observed: Array(all.original[(all.count - kept)...]), method, isCancelled)
            fit.holdoutAccuracy = SeriesAccuracy(fit.forecasts.map { ($0.observed!, $0.mean) }, history: early.original, season: fit.season)
            return fit
        }
        return try fit(specification, all, horizon: specification.horizon, observed: [], method, isCancelled)
    }

    private static func fit(_ specification: SeriesSpecification, _ data: SeriesData, horizon: Int, observed: [Double], _ method: Optimizer.Method, _ isCancelled: @escaping @Sendable () -> Bool) throws -> SeriesFit {
        switch specification.model {
        case .arima(let orders, let hasConstant):
            return SeriesFit(specification, data, try ARIMAFit(orders, hasConstant: hasConstant, data, method: method, isCancelled).parts(data, horizon), observed)
        case .automaticARIMA(let season):
            let (best, candidates, tried) = try ARIMAFit.best(data, season: season, isCancelled)
            var fit = SeriesFit(specification, data, best.parts(data, horizon), observed)
            (fit.candidates, fit.tried) = (candidates, tried)
            return fit
        case .smoothing(let form):
            return SeriesFit(specification, data, try SmoothingFit(form, data, method: method, isCancelled).parts(data, horizon), observed)
        case .automaticSmoothing(let season):
            let (best, candidates, tried) = try SmoothingFit.best(data, season: season, isCancelled)
            var fit = SeriesFit(specification, data, best.parts(data, horizon), observed)
            (fit.candidates, fit.tried) = (candidates, tried)
            return fit
        case .neweyWest(let lags): return SeriesFit(specification, data, try DynamicFit.neweyWest(data, lags: lags).parts(data, 0), observed)
        case .ardl(let p, let q): return SeriesFit(specification, data, try DynamicFit.ardl(data, p: p, q: q).parts(data, horizon), observed)
        case .automaticARDL(let most):
            let (best, candidates, tried) = try DynamicFit.bestARDL(data, most: most, isCancelled)
            var fit = SeriesFit(specification, data, best.parts(data, horizon), observed)
            (fit.candidates, fit.tried) = (candidates, tried)
            return fit
        case .errorCorrection(let lags): return SeriesFit(specification, data, try DynamicFit.errorCorrection(data, lags: lags).parts(data, horizon), observed)
        case .volatility(let form): return SeriesFit(specification, data, try VolatilityFit(form, data, method: method, isCancelled).parts(data, horizon), observed)
        case .automaticVolatility(let lags):
            let (best, candidates, tried) = try VolatilityFit.best(data, lags: lags, isCancelled)
            var fit = SeriesFit(specification, data, best.parts(data, horizon), observed)
            (fit.candidates, fit.tried) = (candidates, tried)
            return fit
        case .regimes(let form): return SeriesFit(specification, data, try RegimeFit(form, data, method: method, isCancelled).parts(data, horizon), observed)
        case .threshold(let form): return SeriesFit(specification, data, try ThresholdFit(form, data, isCancelled).parts(data, horizon), observed)
        case .interrupted(let form): return SeriesFit(specification, data, try InterruptedFit(form, data).parts(data), observed)
        case .counts(let form): return SeriesFit(specification, data, try CountFit(form, data, method: method, isCancelled).parts(data, horizon), observed)
        case .structural(let form): return SeriesFit(specification, data, try StructuralFit(form, data, method: method, isCancelled).parts(data, horizon), observed)
        case .vectorAutoregression(let lags?): return SeriesFit(specification, data, try SystemFit(data, lags: lags).parts(data, horizon), observed)
        case .vectorCorrection(let lags?, let rank): return SeriesFit(specification, data, try SystemFit(data, changes: lags, rank: rank).parts(data, horizon), observed)
        case .vectorAutoregression(nil), .vectorCorrection(nil, _):
            let scores = try SystemFit.compare(data), best = scores[0].lags
            let system = if case .vectorCorrection(_, let rank) = specification.model { try SystemFit(data, changes: best - 1, rank: rank) } else { try SystemFit(data, lags: best) }
            var fit = SeriesFit(specification, data, system.parts(data, horizon), observed)
            (fit.candidates, fit.tried) = (scores.prefix(8).enumerated().map { .init(id: $0, name: "VAR(\($1.lags))", parameters: $1.parameters, aicc: $1.aicc) }, scores.count)
            return fit
        }
    }

    /// The length of the season of the model, or 1.
    public let season: Int

    private init(_ specification: SeriesSpecification, _ data: SeriesData, _ p: Parts, _ observed: [Double]) {
        (self.specification, self.data, model, name, estimates) = (specification, data, p.model, p.name, p.estimates)
        (logLikelihood, parameterCount, observations, variance, residuals, season) = (p.logLikelihood, p.parameterCount, p.observations, p.variance, p.residuals, p.season)
        let back: (Double) -> Double = data.usesLogarithm ? { exp($0) } : { $0 }
        let fitted = p.fitted.map { $0.map(back) }
        self.fitted = fitted
        let (z80, z95) = p.reach ?? (Distributions.normalQuantile(0.9), Distributions.normalQuantile(0.975))
        forecasts = p.forecasts.enumerated().map { i, f in
            let l: (low80: Double, high80: Double, low95: Double, high95: Double) = p.limits?[i] ?? (f.mean - z80 * f.deviation, f.mean + z80 * f.deviation, f.mean - z95 * f.deviation, f.mean + z95 * f.deviation)
            return SeriesForecast(id: i + 1, label: data.label(ahead: i + 1), place: data.place(ahead: i + 1), mean: back(f.mean), lower80: back(l.low80), upper80: back(l.high80),
                                  lower95: back(l.low95), upper95: back(l.high95), observed: i < observed.count ? observed[i] : nil)
        }
        roots = p.roots
        (paths, figures, system) = (p.paths, p.figures, p.system)
        (degreesOfFreedom, rSquared, checks) = (p.degreesOfFreedom, p.rSquared, p.checks)
        let errors = p.residuals.compactMap { $0 }
        // With earlier values among the regressors this test is not valid, and that of Breusch and Godfrey takes its place.
        ljungBox = p.degreesOfFreedom == nil ? Self.ljungBox(errors, fitted: p.fittedLags, season: p.season) : nil
        accuracy = SeriesAccuracy(zip(data.original, fitted).compactMap { y, f in f.map { (y, $0) } }, history: data.original, season: p.season)
        warnings = p.warnings
        if !p.model.isExplanation || p.isAboutTime, let chance = ljungBox?.pValue ?? checks.first(where: { $0.kind.isAboutRelatedErrors })?.pValue, chance < 0.05 { warnings.append(.relatedErrors) }
        if !p.model.isSystem, !data.predictors.isEmpty, data.futurePredictors[0].count < p.forecasts.count { warnings.append(.predictorsHeld(steps: p.forecasts.count - data.futurePredictors[0].count)) }
        if p.observations < 30 { warnings.append(.fewValues) }
    }

    /// Ljung & Box (1978), with the degrees of freedom less the number of fitted lags.
    static func ljungBox(_ e: [Double], fitted k: Int, season m: Int) -> LjungBox? {
        let n = e.count, lags = max(k + 3, m > 1 ? min(2 * m, n / 5) : min(10, n / 5))
        guard lags < n, lags > k else { return nil }
        let r = SeriesCorrelation.autocorrelations(e, lags: lags)
        let q = Double(n * (n + 2)) * r.enumerated().reduce(0) { $0 + $1.element * $1.element / Double(n - $1.offset - 1) }
        return LjungBox(statistic: q, lags: lags, df: lags - k, pValue: Distributions.chiSquaredUpperP(q, df: Double(lags - k)))
    }
}

/// How the values of a series depend on earlier ones.
public enum SeriesCorrelation {
    /// For the lags 1…`lags`, with the sum of squares of the whole series below.
    public static func autocorrelations(_ x: [Double], lags: Int) -> [Double] {
        let n = x.count, m = x.reduce(0, +) / Double(max(1, n)), d = x.map { $0 - m }, s = d.reduce(0) { $0 + $1 * $1 }
        guard s > 0, lags > 0 else { return [] }
        return (1...lags).map { k in k < n ? (k..<n).reduce(0) { $0 + d[$1] * d[$1 - k] } / s : 0 }
    }

    /// From the autocorrelations by the recursion of Durbin (1960).
    public static func partial(_ r: [Double]) -> [Double] {
        var phi: [Double] = [], result: [Double] = []
        for k in r.indices {
            var above = r[k], below = 1.0
            for j in 0..<k { above -= phi[j] * r[k - 1 - j]; below -= phi[j] * r[j] }
            guard below > 1e-12 else { break }
            let a = above / below
            phi = (0..<k).map { phi[$0] - a * phi[k - 1 - $0] } + [a]
            result.append(a)
        }
        return result
    }
}
