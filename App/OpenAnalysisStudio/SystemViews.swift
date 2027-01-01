import Charts
import OASData
import OASModels
import SwiftUI

/// What a shock to one series does to each of them.
struct ResponsePlot: View {
    let system: SeriesSystem
    let shock: Int

    private struct Point: Identifiable { let id: Int, value: Double, lower: Double, upper: Double }

    var body: some View {
        let all = system.responses.filter { $0.shock == shock }, rows = stride(from: 0, to: all.count, by: 2).map { Array(all[$0..<min($0 + 2, all.count)]) }
        Grid(horizontalSpacing: 20, verticalSpacing: 14) {
            ForEach(rows.indices, id: \.self) { r in
                GridRow {
                    ForEach(rows[r]) { response in panel(response).gridCellColumns(rows[r].count == 1 && all.count == 1 ? 2 : 1) }
                }
            }
        }
    }

    private func panel(_ r: SeriesSystem.Response) -> some View {
        let points = r.values.indices.map { Point(id: $0, value: r.values[$0], lower: r.lower[$0], upper: r.upper[$0]) }
        return Chart {
            ForEach(points) { AreaMark(x: .value("Step", Double($0.id)), yStart: .value("Lower", $0.lower), yEnd: .value("Upper", $0.upper)).foregroundStyle(.blue.opacity(0.16)) }
            RuleMark(y: .value("Zero", 0)).foregroundStyle(.secondary).lineStyle(StrokeStyle(lineWidth: 1))
            ForEach(points) { LineMark(x: .value("Step", Double($0.id)), y: .value("Response", $0.value)).foregroundStyle(.blue).lineStyle(StrokeStyle(lineWidth: 2)) }
        }
        .chartXScale(domain: 0...Double(max(1, points.count - 1)))
        .plotAxes(x: "Steps after the shock", y: "\(system.names[r.effect])", height: 180)
    }
}

/// Where the uncertainty of the forecasts of one series comes from.
struct SharePlot: View {
    let system: SeriesSystem
    let series: Int

    private struct Part: Identifiable { let id: Int, step: Int, name: String, share: Double }

    var body: some View {
        let parts = system.shares[series].enumerated().flatMap { h, shares in shares.enumerated().map { Part(id: h * shares.count + $0, step: h + 1, name: system.names[$0], share: 100 * $1) } }
        Chart(parts) { BarMark(x: .value("Steps ahead", Double($0.step)), y: .value("Share", $0.share), width: .fixed(18)).foregroundStyle(by: .value("Shock to", $0.name)) }
            .chartForegroundStyleScale(domain: system.names, range: Array([Color.blue, .orange, .green, .purple, .pink, .teal, .brown, .gray].prefix(system.names.count)))
            .chartXScale(domain: 0.3...Double(system.shares[series].count) + 0.7)
            .chartYScale(domain: 0...100)
            .plotAxes(x: "Steps ahead", y: "Share of the variance, %", height: 220)
    }
}

/// A series of the system that is not the first one, with its forecasts.
struct OtherForecastPlot: View {
    let fit: SeriesFit
    let series: Int

    var body: some View {
        if let system = fit.system {
            let data = fit.data, ahead = system.forecasts[series - 1], first = max(0, data.count - max(4 * ahead.count, 24)), places = Array(data.places[first...]), values = Array(data.predictors[series - 1][first...])
            Chart {
                ForEach(ahead) { AreaMark(x: .value("Time", $0.place), yStart: .value("Lower", $0.lower95), yEnd: .value("Upper", $0.upper95), series: .value("Interval", "95%")).foregroundStyle(.orange.opacity(0.16)) }
                ForEach(ahead) { AreaMark(x: .value("Time", $0.place), yStart: .value("Lower", $0.lower80), yEnd: .value("Upper", $0.upper80), series: .value("Interval", "80%")).foregroundStyle(.orange.opacity(0.24)) }
                ForEach(SeriesPoint.list(places, values)) { LineMark(x: .value("Time", $0.x), y: .value("Value", $0.y), series: .value("Line", "observed")).foregroundStyle(.blue).lineStyle(StrokeStyle(lineWidth: 1.5)) }
                ForEach([SeriesPoint(id: -1, x: places.last!, y: values.last!)] + ahead.map { SeriesPoint(id: $0.id, x: $0.place, y: $0.mean) }) { LineMark(x: .value("Time", $0.x), y: .value("Value", $0.y), series: .value("Line", "forecast")).foregroundStyle(.orange).lineStyle(StrokeStyle(lineWidth: 2)) }
            }
            .chartXScale(domain: places[0]...(ahead.last?.place ?? places.last! + 1))
            .chartYScale(domain: .automatic(includesZero: false))
            .plotAxes(x: "\(data.timeName ?? String(localized: "Time"))", y: "\(system.names[series])", height: 240, ticks: .places(data.ticks(from: first, ahead: ahead.count)))
        }
    }
}

/// The cards for everything that a model of several series gives beside its first series.
struct SystemCards: View {
    let fit: SeriesFit
    let system: SeriesSystem
    @State private var shock = 0
    @State private var explained = 0
    @State private var other = 1

    var body: some View {
        PlotCard(title: "What a shock does", fileName: "Responses to \(system.names[shock])", plot: ResponsePlot(system: system, shock: shock)) {
            picker("Shock to", $shock, system.names.indices)
        } below: {
            Text("A surprise of one standard deviation in \(system.names[shock]) at step 0, and what follows in each series. The band is the 95% interval. Series react at once only to shocks of those before them in the order \(system.names.formatted(.list(type: .and, width: .narrow))).").font(.note).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }
        PlotCard(title: "Where the uncertainty comes from", fileName: "Variance decomposition of \(system.names[explained])", plot: SharePlot(system: system, series: explained)) {
            picker("Forecast of", $explained, system.names.indices)
        } below: {
            Text("How much of the variance of the forecast errors comes from shocks to each series.").font(.note).foregroundStyle(.secondary)
        }
        if !system.forecasts.isEmpty, !system.forecasts[0].isEmpty {
            PlotCard(title: "Forecasts of the other series", fileName: "Forecast of \(system.names[other])", plot: OtherForecastPlot(fit: fit, series: other)) {
                if system.names.count > 2 { picker("Series", $other, 1..<system.names.count) }
            } below: { EmptyView() }
        }
    }

    private func picker(_ title: LocalizedStringKey, _ selection: Binding<Int>, _ range: Range<Int>) -> some View {
        Picker(title, selection: selection) { ForEach(range, id: \.self) { Text(verbatim: system.names[$0]).tag($0) } }.fixedSize()
    }
}

extension SeriesReport {
    private typealias V = ExportTable.Value

    /// What the series have to do with each other.
    func sentences(_ system: SeriesSystem) -> [String] {
        var s: [String] = []
        func p(_ p: Double) -> String { p < 0.001 ? "< 0.001" : "= \(Format.p(p))" }
        if let rank = system.rank {
            let found = system.rankTests.first { $0.trace < $0.traceLimits[1] }?.rank ?? system.names.count
            s.append(found == 0 ? String(localized: "The trace test finds no long-run relation between the series at the 5% level.")
                     : found == 1 ? String(localized: "The trace test finds 1 long-run relation between the series at the 5% level.") : String(localized: "The trace test finds \(found) long-run relations between the series at the 5% level."))
            if rank == 0 { s.append(String(localized: "The model therefore describes the changes of the series, without a pull back to a common path.")) }
            for e in fit.estimates where e.part == .longRun { if let q = e.pValue, q < 0.05 {
                s.append(e.value > 0 ? String(localized: "In the long run \(e.group ?? "") rises by \(Format.number(e.value)) if \(e.name) rises by 1.") : String(localized: "In the long run \(e.group ?? "") falls by \(Format.number(-e.value)) if \(e.name) rises by 1."))
            } }
        }
        let clear = system.influences.filter { $0.pValue < 0.05 }
        for g in clear.prefix(6) { s.append(String(localized: "Earlier values of \(system.names[g.cause]) help to predict \(system.names[g.effect]) (Granger test p \(p(g.pValue))).")) }
        if system.rank == nil, clear.isEmpty { s.append(String(localized: "No series clearly helps to predict another (Granger tests, all p above 0.05).")) }
        if let last = system.shares[0].last, let most = last.indices.dropFirst().max(by: { last[$0] < last[$1] }) {
            s.append(String(localized: "Of the uncertainty about \(system.names[0]) \(system.shares[0].count) steps ahead, \(Format.percent(last[0])) comes from its own shocks and \(Format.percent(last[most])) from those of \(system.names[most])."))
        }
        return s
    }

    /// Without the forecasts of the other series.
    func tables(_ system: SeriesSystem) -> [ExportTable] {
        var all: [ExportTable] = []
        let names = system.names
        if !system.rankTests.isEmpty {
            all.append(ExportTable(title: String(localized: "Johansen tests for long-run relations"), headers: [String(localized: "At most"), String(localized: "Eigenvalue"), String(localized: "Trace"), "10%", "5%", "1%", String(localized: "Largest eigenvalue"), "10%", "5%", "1%"],
                                   rows: system.rankTests.map { t -> [V] in
                                       let first: [V] = [.text("\(t.rank)"), .number(t.eigenvalue), .number(t.trace)], limits = t.traceLimits.map(V.number), largest = t.largestLimits.map(V.number)
                                       return first + limits + [V.number(t.largest)] + largest
                                   },
                                   notes: [String(localized: "Read from the top. The first row whose trace is below its 5% limit gives the number of long-run relations.")]))
        }
        if !system.influences.isEmpty {
            all.append(ExportTable(title: String(localized: "Granger tests"), headers: [String(localized: "Earlier values of"), String(localized: "help to predict"), "F", "df", String(localized: "p-value")],
                                   rows: system.influences.map { [.text(names[$0.cause]), .text(names[$0.effect]), .number($0.statistic), .text("\($0.df), \($0.errorDF)"), .text(Format.p($0.pValue))] },
                                   notes: [String(localized: "To help predict is not the same as to cause. Both series can follow a third one.")]))
        }
        for (i, steps) in system.shares.enumerated() {
            all.append(ExportTable(title: String(localized: "Variance of the forecasts of \(names[i])"), headers: [String(localized: "Steps ahead")] + names, rows: [1, 2, 4, 8, 12, 18, 24].filter { $0 <= steps.count }.map { h -> [V] in [V.text("\(h)")] + steps[h - 1].map { V.text(Format.percent($0)) } },
                                   notes: [String(localized: "The share that comes from shocks to each series.")]))
        }
        all.append(ExportTable(title: String(localized: "Correlations of the errors"), headers: [String(localized: "Series")] + names, rows: names.indices.map { i -> [V] in [V.text(names[i])] + system.correlations[i].map(V.number) }, notes: []))
        return all
    }

    /// For files, where the plots cannot be asked for one by one.
    func longTables(_ system: SeriesSystem) -> [ExportTable] {
        let limits = [String(localized: "95% low"), String(localized: "95% high")]
        var all: [ExportTable] = []
        for (i, list) in system.forecasts.enumerated() where !list.isEmpty {
            let rows = list.map { f -> [V] in [.text(f.label), .number(f.mean), .number(f.lower80), .number(f.upper80), .number(f.lower95), .number(f.upper95)] }
            all.append(ExportTable(title: String(localized: "Forecasts of \(system.names[i + 1])"), headers: [fit.data.timeName ?? String(localized: "Time"), String(localized: "Forecast"), String(localized: "80% low"), String(localized: "80% high")] + limits, rows: rows, notes: []))
        }
        var rows: [[V]] = []
        for r in system.responses { for h in r.values.indices { rows.append([.text(system.names[r.shock]), .text(system.names[r.effect]), .number(Double(h)), .number(r.values[h]), .number(r.lower[h]), .number(r.upper[h])]) } }
        all.append(ExportTable(title: String(localized: "Responses to shocks"), headers: [String(localized: "Shock to"), String(localized: "Series"), String(localized: "Steps"), String(localized: "Response")] + limits, rows: rows, notes: []))
        return all
    }
}
