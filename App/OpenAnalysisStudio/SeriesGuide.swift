import OASData
import OASModels
import SwiftUI

extension SeriesKind {
    /// What search finds.
    var entry: HelpEntry { HelpEntry(title, "\(String(localized: use)) \(String(localized: explanation))") }

    var explanation: LocalizedStringResource {
        switch self {
        case .automaticARIMA: "A unit root test (KPSS) decides how many differences the series needs, and the strength of the season decides about a seasonal difference. All models with up to three lags of each kind, and one seasonal lag of each, are then fitted and ranked by AICc. AICc rewards a close fit and charges for every parameter."
        case .autoregressive: "AR(p) predicts a value from the p values before it. With p = 1 and a coefficient of 0.6, a value 10 above the mean is followed on average by one 6 above it, then 3.6, and so on. The forecasts return to the mean."
        case .movingAverage: "MA(q) predicts a value from the last q errors. What happened more than q steps ago no longer matters, so all forecasts beyond q steps are the mean."
        case .arma: "ARMA(p, q) joins both parts. It often describes a series with fewer coefficients than either part alone."
        case .arima: "With d = 1 the model describes the changes from one value to the next instead of the values. Its forecasts start from the latest value, and the intervals widen with every step. A drift adds the same amount at each step."
        case .seasonalARIMA: "Written (p, d, q)(P, D, Q)[m]. The second group works like the first, but on values that are m steps apart: this January and last January. D = 1 takes the change from the same time one season earlier."
        case .arimax: "Each predictor has a coefficient that reads as in linear regression, and the ARMA part takes care of errors that depend on each other, so that the standard errors are right. To forecast, the model needs later values of the predictors. Put them in rows after the end, with the variable left empty. Without them, the last known values are used."
        case .automaticSmoothing: "Every combination of errors, trend and season that suits the data is fitted by maximum likelihood, and the one with the lowest AICc is kept. Multiplied parts are tried only if all values are above 0."
        case .simpleSmoothing: "The level moves toward each new value by a share α of the difference. Near 1 it follows the latest value; near 0 it is almost a mean of all of them."
        case .holt: "The level and the slope both move with new values, by the shares α and β. A trend that fades out (φ below 1) usually gives safer forecasts far ahead."
        case .holtWinters: "The level, the slope and the figure of each season move with new values, by the shares α, β and γ. Choose a multiplied season if the swings grow as the level rises."
        case .ets: "ETS stands for errors, trend and season. A, M, N and Ad mean added, multiplied, none and damped. ETS(M, Ad, M) has errors and a season that grow with the level, and a trend that fades out."
        }
    }

    var reading: LocalizedStringResource {
        switch group {
        case .arima: "AR, MA and seasonal coefficients have standard errors and p-values, but their size matters less than the forecasts and the residuals. The residuals should look like noise: a Ljung–Box p-value below 0.05 says that the model missed something."
        case .smoothing: "The smoothing parameters say how fast each part changes. The first state is where the level, slope and season start. They have no standard errors here. A Ljung–Box p-value below 0.05 says that the residuals still hold a pattern."
        }
    }

    /// The choices of the guide, for its data sheet.
    func exampleDraft(_ columns: [DataColumn]) -> SeriesDraft {
        func id(_ name: String) -> Int? { columns.first { $0.name == name }?.id }
        var d = SeriesDraft()
        (d.kind, d.time) = (self, id("month"))
        d.value = id([.autoregressive, .movingAverage, .arma, .simpleSmoothing].contains(self) ? "returns" : "sales")
        if self == .arimax { (d.predictors, d.hasSeasonalPart, d.horizon) = ([id("price")].compactMap { $0 }, true, 6) }
        if [.seasonalARIMA, .arimax].contains(self) { (d.p, d.hasConstant) = (0, false) }
        if self == .holtWinters || self == .ets { d.seasonal = .multiplicative }
        if self == .ets { d.trend = .damped }
        return d
    }
}

extension ExampleSheet {
    /// Ten years of a made-up shop, and half a year in which only the price is known.
    static func shop() -> ExampleSheet {
        var random = ExampleNumbers(19), level = 200.0, last = 0.0
        let season = [0.88, 0.86, 0.95, 1.0, 1.06, 1.12, 1.15, 1.1, 1.0, 0.96, 0.9, 1.02]
        let rows: [[ExportTable.Value]] = (0..<126).map { i in
            let price = random.rounded(12 + 0.02 * Double(i) + 0.9 * random.normal(), 2)
            level += 1.1 + 2.5 * random.normal()
            last = 0.6 * last + 4 * random.normal()
            let sales = random.rounded((level - 5 * (price - 12)) * season[i % 12] * (1 + 0.015 * random.normal()), 1), returns = random.rounded(50 + last, 1), isKnown = i < 120
            return [.text(String(format: "%d-%02d-01", 2015 + i / 12, i % 12 + 1)), isKnown ? .number(sales) : .text(""), isKnown ? .number(returns) : .text(""), .number(price)]
        }
        return ExampleSheet(fileName: "Example Time series", story: "Each row is one month of a made-up shop. In the last six rows only the price is known.", columns: [
            .init(name: "month", meaning: "The first day of the month. It puts the rows in order."),
            .init(name: "sales", meaning: "What was sold. It rises over the years and has a season."),
            .init(name: "returns", meaning: "What was brought back. It varies around a fixed level."),
            .init(name: "price", meaning: "The average price, also planned for the six months to come."),
        ], rows: rows, family: .linear, outcome: "", predictors: [], hasDates: true)
    }
}

struct SeriesGuidePage: View {
    let kind: SeriesKind
    private let sheet = ExampleSheet.shop()
    @State private var isShowingSheet = false

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(kind.title).font(.largeTitle.bold())
            Text(kind.group.title).foregroundStyle(.secondary)
        }
        TryExampleBox(example: .series(kind))
        section("When to use it", kind.use)
        section("How it works", kind.explanation)
        section("How to read the result", kind.reading)
        VStack(alignment: .leading, spacing: 10) {
            Text("Example data sheet").font(.headline)
            Text(sheet.story)
            ExampleWarning()
            Button { isShowingSheet = true } label: { ExamplePreview(sheet: sheet) }.buttonStyle(.plain).help("Click to see the whole sheet").accessibilityLabel("View the whole example sheet")
            HStack {
                Button("View All \(sheet.rows.count) Rows", systemImage: "tablecells") { isShowingSheet = true }
                ExampleSaveMenu(sheet: sheet)
            }
            Grid(alignment: .topLeading, horizontalSpacing: 16, verticalSpacing: 6) {
                ForEach(sheet.columns, id: \.name) { c in GridRow { Text(c.name).fontWeight(.medium); Text(c.meaning).fixedSize(horizontal: false, vertical: true) } }
            }
        }
        .sheet(isPresented: $isShowingSheet) { ExampleWindow(sheet: sheet, data: (try? sheet.data) ?? []) }
    }

    private func section(_ title: LocalizedStringKey, _ text: LocalizedStringResource) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(title).font(.headline)
            Text(text).lineSpacing(3).fixedSize(horizontal: false, vertical: true)
        }
    }
}

extension HelpEntry {
    static let series = [
        HelpEntry("What these models need", "One numeric variable, measured at regular times: every month, every day, every hour. Put each time in its own row. Ordinary regression treats rows as unrelated; these models use the order."),
        HelpEntry("Set the time", "Choose a date at **Time**. The app finds out whether the dates are days, weeks, months, quarters or years. To turn daily rows into months, choose **Month** at **One value per**, and a sum or a mean. Without dates, a column of numbers or the order of the sheet works too."),
        HelpEntry("Gaps", "A missing month would shift everything after it, so the app stops and tells you which value is missing. **Fill gaps along a straight line** draws a line between the neighbors instead. Use it for a few gaps only."),
        HelpEntry("Which model", "Start with **Automatic ARIMA** and **Automatic smoothing**, and keep some values aside to see which forecasts better. Use **ARIMA with predictors** if you also want to know what moves the series."),
        HelpEntry("Season", "A pattern that returns after a fixed number of steps: 12 for months, 4 for quarters, 7 for days. The app fills this in from the dates. The series should cover at least three seasons."),
        HelpEntry("Differences", "ARMA models suit a series that stays around one level. If it wanders or has a trend, model its changes instead: d = 1. More than two differences in all are hardly ever needed. The unit root tests under **Hypothesis Tests** help to decide."),
        HelpEntry("Logarithm", "Use it if the ups and downs grow with the level. Forecasts are turned back to the original units, where they are medians and their intervals are not symmetric."),
        HelpEntry("Autocorrelations", "Open **Autocorrelations of the series** to see how strongly values depend on those some steps before. In an AR(p) series the partial autocorrelations stop after lag p, and in an MA(q) series the autocorrelations stop after lag q."),
        HelpEntry("Check the forecasts", "**Keep the last values aside** fits the model without them and compares its forecasts with what happened. That says more than how well the model fits the past. MASE below 1 means better than simply repeating the last value, or the last season."),
        HelpEntry("Forecast intervals", "The value should fall inside the 95% interval 19 times in 20, if the series goes on as before. They cannot know about changes that never happened in the data."),
        HelpEntry("Comparing AICc", "Lower is better, but only among models of the same series with the same differences and the same scale. Do not compare the AICc of ARIMA with that of exponential smoothing. Use values kept aside for that."),
    ]
}
