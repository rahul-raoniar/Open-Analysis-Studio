import OASData
import OASModels
import SwiftUI

/// A fitted time series model in words and tables.
struct SeriesReport: Identifiable {
    /// New for every fit, so that the screen moves to it.
    let id = UUID()
    let fit: SeriesFit
    let kind: SeriesKind

    var title: String { String(localized: "\(fit.data.name): \(fit.name)") }

    var sentences: [String] {
        var s: [String] = []
        let data = fit.data
        if let first = fit.forecasts.first, let last = fit.forecasts.last {
            s.append(String(localized: "The forecast of \(data.name) for \(first.label) is \(Format.number(first.mean)), with a 95% interval from \(Format.number(first.lower95)) to \(Format.number(first.upper95))."))
            if last.id != first.id { s.append(String(localized: "For \(last.label), \(last.id) steps ahead, it is \(Format.number(last.mean)), from \(Format.number(last.lower95)) to \(Format.number(last.upper95)).")) }
        }
        if fit.tried > 0 { s.append(String(localized: "\(fit.tried) models were tried, and \(fit.name) has the lowest AICc.")) }
        for e in fit.estimates where e.part == .regression && data.predictorNames.contains(e.name) {
            guard let p = e.pValue, p < 0.05 else { continue }
            s.append(e.value > 0 ? String(localized: "\(data.name) is higher when \(e.name) is higher (coefficient \(Format.number(e.value)), p \(Self.p(p))).")
                     : String(localized: "\(data.name) is lower when \(e.name) is higher (coefficient \(Format.number(e.value)), p \(Self.p(p)))."))
        }
        if let test = fit.holdoutAccuracy, let scaled = test.scaled {
            let step = fit.season > 1 ? String(localized: "the average change from one season to the next") : String(localized: "the average change from one value to the next")
            s.append(scaled < 1 ? String(localized: "On the \(fit.forecasts.count) values that were kept aside, the forecasts miss by \(Format.number(test.meanAbsolute)) on average. That is less than \(step) (MASE \(Format.number(scaled))).")
                     : String(localized: "On the \(fit.forecasts.count) values that were kept aside, the forecasts miss by \(Format.number(test.meanAbsolute)) on average. That is no better than \(step) (MASE \(Format.number(scaled)))."))
        }
        if let box = fit.ljungBox, box.pValue >= 0.05 { s.append(String(localized: "There is no clear sign of structure left in the residuals (Ljung–Box p \(Self.p(box.pValue))).")) }
        return s
    }

    private static func p(_ p: Double) -> String { p < 0.001 ? "< 0.001" : "= \(Format.p(p))" }

    var warnings: [String] { fit.warnings.map(Self.text) }

    static func text(_ warning: SeriesFit.Warning) -> String {
        switch warning {
        case .movingAverageAtLimit: String(localized: "A moving average coefficient is at its limit. One difference too many is a common reason: try a smaller d or D.")
        case .autoregressionNearLimit: String(localized: "The autoregressive part is close to a random walk. Consider one more difference.")
        case .relatedErrors: String(localized: "The residuals still depend on each other (Ljung–Box test, p < 0.05). The intervals may be too narrow. Try another model.")
        case .predictorsHeld(let steps): String(localized: "For \(steps) forecasts the data hold no values of the predictors. Their last values were used. To use other values, add rows after the end with the predictors only.")
        case .fewValues: String(localized: "There are fewer than 30 values, so the estimates are uncertain.")
        }
    }

    var tables: [ExportTable] { shownTables + [forecasts, values] }

    /// Without the long lists of forecasts and values.
    var shownTables: [ExportTable] { ([model, estimates(.regression), estimates(.arma), estimates(.smoothing), estimates(.start), accuracy, candidates] as [ExportTable?]).compactMap { $0 } }

    private typealias V = ExportTable.Value
    private static func optional(_ x: Double?) -> V { x.map(V.number) ?? .text("") }

    private var model: ExportTable {
        let d = fit.data
        var rows: [[V]] = [[.text(String(localized: "Model")), .text(fit.name)], [.text(String(localized: "Variable")), .text(d.usesLogarithm ? String(localized: "logarithm of \(d.name)") : d.name)],
                           [.text(String(localized: "Values")), .text(String(localized: "\(d.count), from \(d.labels[0]) to \(d.labels[d.count - 1])"))]]
        func add(_ name: String, _ x: Double) { rows.append([.text(name), .number(x)]) }
        add(String(localized: "Values in the likelihood"), Double(fit.observations))
        add(String(localized: "Parameters, with the variance"), Double(fit.parameterCount))
        add(String(localized: "Log-likelihood"), fit.logLikelihood)
        add("AIC", fit.aic); add("AICc", fit.aicc); add("BIC", fit.bic)
        add(String(localized: "Variance of the errors"), fit.variance)
        if let box = fit.ljungBox {
            add(String(localized: "Ljung–Box Q, \(box.lags) lags, \(box.df) df"), box.statistic)
            rows.append([.text(String(localized: "Ljung–Box p-value")), .text(Format.p(box.pValue))])
        }
        var notes: [String] = []
        if d.filled > 0 { notes.append(String(localized: "\(d.filled) missing values were filled in along a straight line.")) }
        if d.leftOut > 0 { notes.append(String(localized: "\(d.leftOut) rows at the start or end without a value were left out.")) }
        if d.usesLogarithm { notes.append(String(localized: "Forecasts are turned back from logarithms. They are medians, not means.")) }
        return ExportTable(title: String(localized: "Model"), headers: [String(localized: "Item"), String(localized: "Value")], rows: rows, notes: notes)
    }

    private func estimates(_ part: SeriesEstimate.Part) -> ExportTable? {
        let list = fit.estimates.filter { $0.part == part }
        guard !list.isEmpty else { return nil }
        let title = switch part {
        case .regression: String(localized: "Regression")
        case .arma: String(localized: "ARMA coefficients")
        case .smoothing: String(localized: "Smoothing parameters")
        case .start: String(localized: "First state")
        }
        let name = String(localized: "Parameter"), estimate = String(localized: "Estimate")
        guard list.contains(where: { $0.standardError != nil }) else {
            return ExportTable(title: title, headers: [name, estimate], rows: list.map { [.text($0.name), .number($0.value)] },
                               notes: part == .smoothing ? [String(localized: "Near 0 a part hardly changes over time, and near 1 it follows the latest value.")] : [])
        }
        return ExportTable(title: title, headers: [name, estimate, String(localized: "Std. error"), "z", String(localized: "p-value"), String(localized: "95% low"), String(localized: "95% high")],
                           rows: list.map { [.text($0.name), .number($0.value), Self.optional($0.standardError), Self.optional($0.statistic), Self.optional($0.pValue), Self.optional($0.lower), Self.optional($0.upper)] }, notes: [])
    }

    private var accuracy: ExportTable? {
        let rows = [(String(localized: "One step ahead, within the series"), fit.accuracy), (String(localized: "Values kept aside"), fit.holdoutAccuracy)]
            .compactMap { name, a in a.map { [V.text(name), .number($0.rootMeanSquare), .number($0.meanAbsolute), $0.meanAbsolutePercent.map { .text(Format.percent($0)) } ?? .text("–"), Self.optional($0.scaled)] } }
        guard !rows.isEmpty else { return nil }
        return ExportTable(title: String(localized: "Accuracy"), headers: [String(localized: "Forecasts"), "RMSE", "MAE", "MAPE", "MASE"], rows: rows,
                           notes: [fit.season > 1 ? String(localized: "MASE compares with repeating the value of \(fit.season) steps before. Below 1 is better than that.") : String(localized: "MASE compares with repeating the last value. Below 1 is better than that.")])
    }

    private var candidates: ExportTable? {
        guard !fit.candidates.isEmpty else { return nil }
        return ExportTable(title: String(localized: "Best models tried"), headers: [String(localized: "Model"), String(localized: "Parameters"), "AICc", String(localized: "Difference")],
                           rows: fit.candidates.map { [.text($0.name), .number(Double($0.parameters)), .number($0.aicc), .number($0.aicc - fit.candidates[0].aicc)] },
                           notes: [String(localized: "Models within about 2 of the best one describe the series almost as well.")])
    }

    var forecasts: ExportTable {
        let kept = fit.forecasts.contains { $0.observed != nil }
        let headers = [fit.data.timeName ?? String(localized: "Time"), String(localized: "Forecast"), String(localized: "80% low"), String(localized: "80% high"), String(localized: "95% low"), String(localized: "95% high")]
        return ExportTable(title: String(localized: "Forecasts"), headers: headers + (kept ? [String(localized: "Observed")] : []),
                           rows: fit.forecasts.map { f in [.text(f.label), .number(f.mean), .number(f.lower80), .number(f.upper80), .number(f.lower95), .number(f.upper95)] + (kept ? [Self.optional(f.observed)] : []) },
                           notes: [String(localized: "The intervals take the estimates as known, so they are a little too narrow for short series.")])
    }

    private var values: ExportTable {
        let d = fit.data
        return ExportTable(title: String(localized: "Fitted values"), headers: [d.timeName ?? String(localized: "Time"), d.name, String(localized: "Fitted"), String(localized: "Residual")],
                           rows: d.original.indices.map { [.text(d.labels[$0]), .number(d.original[$0]), Self.optional(fit.fitted[$0]), Self.optional(fit.residuals[$0])] }, notes: [])
    }

    var residualCorrelations: [Double] {
        let e = fit.residuals.compactMap { $0 }
        return SeriesCorrelation.autocorrelations(e, lags: Self.lags(e.count, fit.season))
    }

    /// As many lags as are useful to see: two seasons, if the series is long enough for them.
    static func lags(_ count: Int, _ season: Int) -> Int { max(1, min(count / 3, max(season > 1 ? 2 * season : 0, Int(10 * log10(Double(max(2, count))))))) }
}

extension ReportDocument {
    init(_ report: SeriesReport) {
        var options = PlotOptions()
        (options.width, options.height, options.dotsPerInch) = (440, 260, 200)
        let plots: [(String, AnyView)] = [(String(localized: "Forecast"), AnyView(ForecastPlot(data: report.fit.data, fit: report.fit))), (String(localized: "Residuals over time"), AnyView(SeriesResidualPlot(fit: report.fit))),
                                          (String(localized: "Autocorrelations of the residuals"), AnyView(CorrelationPlot(values: report.residualCorrelations, count: report.fit.observations, y: "Autocorrelation")))]
        var parts = [ReportContent.Part.heading(String(localized: "In plain words"))] + (report.sentences + report.warnings).map(ReportContent.Part.paragraph) + Self.parts(report.shownTables + [report.forecasts])
        parts.append(.heading(String(localized: "Plots")))
        for (title, plot) in plots {
            if let data = PlotImage.png(plot, options) { parts += [.paragraph(title), .image(data, width: options.width, height: options.height, description: title)] }
        }
        self.init(title: report.title, parts: parts)
    }
}
