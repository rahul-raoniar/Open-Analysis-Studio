import Charts
import OASDistributions
import OASModels
import SwiftUI

/// The numbers behind the plots of one comparison and the fit that is shown.
struct DistributionPlotData: Sendable {
    struct Curve: Identifiable, Sendable {
        let kind: DistributionKind
        let points: [ModelResult.Point]
        var id: DistributionKind { kind }
    }

    var bins: [PlotStatistics.Bin] = []
    /// The height of a bar is its share of all values divided by its width, as of a density.
    var heights: [Double] = []
    var curves: [Curve] = []
    var counts: [ModelResult.CountShare] = []
    var quantiles: [ModelResult.Point] = []
    var probabilities: [ModelResult.Point] = []
    var observed: [ModelResult.Point] = []
    var cumulative: [ModelResult.Point] = []
    /// Values too far out to draw.
    var hidden = 0

    /// `fits` begins with the one that is shown.
    init(_ sorted: [Double], _ fits: [FittedDistribution]) {
        guard let fit = fits.first, let low = sorted.first, let high = sorted.last else { return }
        let n = Double(sorted.count)
        if fit.kind.isCount {
            let first = max(0, Int(low) - 1), last = min(Int(high) + 1, first + 40), expected = fit.density((first...last).map(Double.init))
            var seen: [Double: Int] = [:]
            for x in sorted { seen[x, default: 0] += 1 }
            for (i, k) in (first...last).enumerated() {
                counts.append(.init(count: k, share: Double(seen[Double(k)] ?? 0) / n, isObserved: true))
                counts.append(.init(count: k, share: expected[i], isObserved: false))
            }
            hidden = sorted.count { $0 > Double(last) }
            return
        }
        // A few extreme values would squeeze all others into one bar.
        let q1 = sorted[sorted.count / 4], q3 = sorted[sorted.count * 3 / 4], reach = 6 * (q3 - q1)
        let from = reach > 0 ? max(low, q1 - reach) : low, to = reach > 0 ? min(high, q3 + reach) : high
        let inside = sorted.filter { $0 >= from && $0 <= to }
        hidden = sorted.count - inside.count
        let suggested = min(60, max(5, PlotStatistics.suggestedBins(inside)))
        if let whole = PlotStatistics.wholeNumberBins(inside, suggested: suggested) { bins = PlotStatistics.histogram(inside, bins: whole.bins, over: whole.range) }
        else { bins = PlotStatistics.histogram(inside, bins: suggested) }
        heights = bins.map { Double($0.count) / n / ($0.upper - $0.lower) }
        let start = bins.first!.lower, end = bins.last!.upper, x = (0...300).map { start + (end - start) * (Double($0) + 0.5) / 301 }
        // A density can be infinite at the end of its range.
        let ceiling = 1.6 * (heights.max() ?? 1)
        curves = fits.map { f in
            Curve(kind: f.kind, points: zip(x, f.density(x)).enumerated().compactMap { i, p in p.1.isFinite && p.1 <= ceiling ? .init(id: i, x: p.0, y: p.1) : nil })
        }
        cumulative = zip(x, fit.cumulative(x)).enumerated().map { .init(id: $0, x: $1.0, y: $1.1) }
        // Every value of a small sample, and evenly chosen ones of a large sample.
        let count = min(400, sorted.count), places = (0..<count).map { count == 1 ? 0 : $0 * (sorted.count - 1) / (count - 1) }
        let shares = places.map { (Double($0) + 0.5) / n }, values = places.map { sorted[$0] }
        quantiles = zip(fit.quantiles(shares), values).enumerated().compactMap { i, p in p.0.isFinite && p.1 >= from && p.1 <= to ? .init(id: i, x: p.0, y: p.1) : nil }
        probabilities = zip(fit.cumulative(values), shares).enumerated().map { .init(id: $0, x: $1.0, y: $1.1) }
        observed = zip(values, shares).enumerated().compactMap { i, p in p.0 >= from && p.0 <= to ? .init(id: i, x: p.0, y: p.1) : nil }
    }
}

/// The histogram of the values with the fitted densities.
struct DensityPlot: View {
    let data: DistributionPlotData
    let name: String

    var body: some View {
        let titles = data.curves.map { String(localized: $0.kind.title) }
        Chart {
            ForEach(data.bins.indices, id: \.self) { i in
                RectangleMark(xStart: .value("From", data.bins[i].lower), xEnd: .value("To", data.bins[i].upper), yStart: .value("Zero", 0), yEnd: .value("Density", data.heights[i]))
                    .foregroundStyle(.gray.opacity(0.3))
            }
            ForEach(data.curves) { curve in
                let title = String(localized: curve.kind.title), isShown = curve.kind == data.curves.first?.kind
                ForEach(curve.points) { p in
                    LineMark(x: .value("Value", p.x), y: .value("Density", p.y), series: .value("Distribution", title))
                        .foregroundStyle(by: .value("Distribution", title))
                        .lineStyle(StrokeStyle(lineWidth: isShown ? 2.5 : 1.5, dash: isShown ? [] : [5, 3]))
                }
            }
        }
        .chartForegroundStyleScale(domain: titles, range: Array([Color.blue, .orange, .green, .purple].prefix(titles.count)))
        .chartXScale(domain: (data.bins.first?.lower ?? 0)...(data.bins.last?.upper ?? 1))
        .plotAxes(x: "\(name)", y: "Density", height: 320)
    }
}

/// Points that should lie on the diagonal. Both axes have the same meaning, so the line goes from corner to corner.
struct AgreementPlot: View {
    let points: [ModelResult.Point]
    let x: LocalizedStringResource
    let y: LocalizedStringResource

    var body: some View {
        let low = points.map(\.y).min() ?? 0, high = points.map(\.y).max() ?? 1
        Chart {
            ForEach([low, high], id: \.self) { LineMark(x: .value("x", $0), y: .value("Reference", $0)) }
                .foregroundStyle(.secondary).lineStyle(StrokeStyle(lineWidth: 1, dash: [4, 4]))
            PointPlot(points, x: .value("x", \.x), y: .value("y", \.y)).foregroundStyle(.tint.opacity(0.55)).symbolSize(18)
        }
        .chartXScale(domain: .automatic(includesZero: false))
        .chartYScale(domain: .automatic(includesZero: false))
        .plotAxes(x: x, y: y, height: 280)
    }
}

/// The share of values up to each point, observed and fitted.
struct CumulativePlot: View {
    let data: DistributionPlotData
    let name: String

    var body: some View {
        let observed = String(localized: "Observed"), fitted = String(localized: "Fitted")
        Chart {
            ForEach(data.observed) { p in
                LineMark(x: .value("Value", p.x), y: .value("Share", p.y), series: .value("Line", observed)).interpolationMethod(.stepEnd).foregroundStyle(by: .value("Line", observed))
            }
            ForEach(data.cumulative) { p in
                LineMark(x: .value("Value", p.x), y: .value("Share", p.y), series: .value("Line", fitted)).foregroundStyle(by: .value("Line", fitted))
            }
        }
        .chartForegroundStyleScale(domain: [observed, fitted], range: [Color.secondary, .blue])
        .chartYScale(domain: 0...1)
        .plotAxes(x: "\(name)", y: "Share of values up to here", height: 280)
    }
}
