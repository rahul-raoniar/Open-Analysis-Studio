import Charts
import OASModels
import SwiftUI

/// A point of a line over time.
struct SeriesPoint: Identifiable {
    let id: Int, x: Double, y: Double

    static func list(_ x: [Double], _ y: [Double?]) -> [SeriesPoint] { zip(x, y).enumerated().compactMap { i, p in p.1.map { SeriesPoint(id: i, x: p.0, y: $0) } } }
}

extension SeriesData {
    /// About six names along the axis of time, which goes on for `ahead` steps.
    func ticks(from first: Int = 0, ahead: Int = 0) -> [PlotContent.Tick] {
        let end = count + ahead, step = max(1, Int((Double(end - first) / 6).rounded(.up)))
        return stride(from: first, to: end, by: step).map { i in
            i < count ? .init(value: places[i], name: labels[i]) : .init(value: place(ahead: i - count + 1), name: label(ahead: i - count + 1))
        }
    }
}

/// The series, the one-step forecasts within it, and the forecasts after its end.
struct ForecastPlot: View {
    let data: SeriesData
    var fit: SeriesFit?
    /// Shows only the last part, in which the forecasts can be seen better.
    var isNear = false

    var body: some View {
        let ahead = fit?.forecasts ?? [], first = isNear && !ahead.isEmpty ? max(0, data.count - max(4 * ahead.count, 24)) : 0
        let places = Array(data.places[first...]), values = Array(data.original[first...])
        let last = SeriesPoint(id: -1, x: places.last!, y: values.last!)
        Chart {
            ForEach(ahead) { f in
                AreaMark(x: .value("Time", f.place), yStart: .value("Lower", f.lower95), yEnd: .value("Upper", f.upper95), series: .value("Interval", "95%")).foregroundStyle(.orange.opacity(0.16))
            }
            ForEach(ahead) { f in
                AreaMark(x: .value("Time", f.place), yStart: .value("Lower", f.lower80), yEnd: .value("Upper", f.upper80), series: .value("Interval", "80%")).foregroundStyle(.orange.opacity(0.24))
            }
            LinePlot(SeriesPoint.list(places, values), x: .value("Time", \.x), y: .value("Value", \.y)).foregroundStyle(by: .value("Line", String(localized: "Observed"))).lineStyle(StrokeStyle(lineWidth: 1.5))
            if let fit {
                ForEach(SeriesPoint.list(places, Array(fit.fitted[first...]))) { p in
                    LineMark(x: .value("Time", p.x), y: .value("Value", p.y), series: .value("Line", "fitted")).foregroundStyle(by: .value("Line", String(localized: "Fitted"))).lineStyle(StrokeStyle(lineWidth: 1, dash: [3, 2]))
                }
                ForEach(ahead.isEmpty ? [] : [last] + ahead.map { SeriesPoint(id: $0.id, x: $0.place, y: $0.mean) }) { p in
                    LineMark(x: .value("Time", p.x), y: .value("Value", p.y), series: .value("Line", "forecast")).foregroundStyle(by: .value("Line", String(localized: "Forecast"))).lineStyle(StrokeStyle(lineWidth: 2))
                }
                ForEach(ahead.filter { $0.observed != nil }) { f in
                    PointMark(x: .value("Time", f.place), y: .value("Value", f.observed!)).foregroundStyle(by: .value("Line", String(localized: "Kept aside"))).symbolSize(26)
                }
            }
        }
        .chartForegroundStyleScale(domain: names, range: colors)
        .chartLegend(fit == nil ? .hidden : .visible)
        .chartXScale(domain: places[0]...(ahead.last?.place ?? max(places.last!, places[0] + 1)))
        .chartYScale(domain: .automatic(includesZero: false))
        .plotAxes(x: "\(data.timeName ?? String(localized: "Time"))", y: "\(data.name)", height: fit == nil ? 220 : 340, ticks: .places(data.ticks(from: first, ahead: ahead.count)))
    }

    private var names: [String] {
        var n = [String(localized: "Observed")]
        if let fit {
            n.append(String(localized: "Fitted"))
            if !fit.forecasts.isEmpty { n.append(String(localized: "Forecast")) }
            if fit.forecasts.contains(where: { $0.observed != nil }) { n.append(String(localized: "Kept aside")) }
        }
        return n
    }
    private var colors: [Color] { Array([.blue, .secondary, .orange, .green].prefix(names.count)) }
}

/// Autocorrelations with the limits that 95% of them would keep if the values did not depend on each other.
struct CorrelationPlot: View {
    let values: [Double]
    let count: Int
    let y: LocalizedStringResource

    var body: some View {
        let limit = 1.96 / Double(max(1, count)).squareRoot()
        Chart {
            ForEach(values.indices, id: \.self) { i in
                RuleMark(x: .value("Lag", Double(i + 1)), yStart: .value("Zero", 0), yEnd: .value("Correlation", values[i])).foregroundStyle(.blue).lineStyle(StrokeStyle(lineWidth: 3))
            }
            RuleMark(y: .value("Zero", 0)).foregroundStyle(.secondary).lineStyle(StrokeStyle(lineWidth: 1))
            ForEach([-limit, limit], id: \.self) { RuleMark(y: .value("Limit", $0)).foregroundStyle(.orange).lineStyle(StrokeStyle(lineWidth: 1, dash: [4, 4])) }
        }
        .chartXScale(domain: 0...Double(values.count + 1))
        .plotAxes(x: "Lag", y: y, height: 190)
    }
}

/// The errors of the one-step forecasts in the order of time.
struct SeriesResidualPlot: View {
    let fit: SeriesFit

    var body: some View {
        Chart {
            LinePlot(SeriesPoint.list(fit.data.places, fit.residuals), x: .value("Time", \.x), y: .value("Residual", \.y)).foregroundStyle(.blue).lineStyle(StrokeStyle(lineWidth: 1))
            RuleMark(y: .value("Zero", 0)).foregroundStyle(.secondary).lineStyle(StrokeStyle(lineWidth: 1, dash: [4, 4]))
        }
        .chartXScale(domain: fit.data.places[0]...max(fit.data.places.last!, fit.data.places[0] + 1))
        .plotAxes(x: "\(fit.data.timeName ?? String(localized: "Time"))", y: "Residual", height: 190, ticks: .places(fit.data.ticks()))
    }
}
