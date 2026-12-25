import Charts
import OASModels
import SwiftUI

struct PlotGrid: View {
    let result: ModelResult

    var body: some View {
        HStack(alignment: .top, spacing: 18) {
            if result.fit.family.isBinary {
                Card(title: "ROC curve") {
                    CurvePlot(points: result.roc, showsPoints: false,
                              x: "False positive rate", y: "True positive rate")
                    PlotNote("Further above the dashed line is better. The area is \(Format.number(result.fit.areaUnderROC ?? .nan)).")
                }
                Card(title: "Predicted and observed") {
                    CurvePlot(points: result.calibration, showsPoints: true,
                              x: "Mean predicted probability", y: "Observed share")
                    PlotNote("Rows in ten equal groups by predicted probability. Points near the dashed line mean good calibration.")
                }
            } else {
                Card(title: "Residuals and fitted values") {
                    ScatterPlot(points: result.residuals, line: .zero, x: "Fitted value", y: "Residual")
                    PlotNote("Look for an even band around zero. A curve or funnel suggests a problem.")
                }
                Card(title: "Normal Q–Q") {
                    ScatterPlot(points: result.quantiles, line: .diagonal,
                                x: "Normal quantile", y: "Standardised residual")
                    PlotNote("Points near the dashed line mean the residuals are close to normal.")
                }
            }
        }
        if result.isThinned {
            Text("Showing \(result.residuals.count) of \(result.fit.observations) points.")
                .font(.caption).foregroundStyle(.secondary)
        }
    }
}

struct PlotNote: View {
    let text: LocalizedStringKey
    init(_ text: LocalizedStringKey) { self.text = text }

    var body: some View {
        Text(text).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
    }
}

struct CurvePlot: View {
    let points: [ModelResult.Point]
    let showsPoints: Bool
    let x: LocalizedStringKey
    let y: LocalizedStringKey

    var body: some View {
        Chart {
            LinePlot(x: "x", y: "Reference") { $0 }
                .foregroundStyle(.secondary)
                .lineStyle(StrokeStyle(lineWidth: 1, dash: [4, 4]))
            ForEach(points) { point in
                LineMark(x: .value("x", point.x), y: .value("y", point.y))
                    .foregroundStyle(.tint)
                if showsPoints {
                    PointMark(x: .value("x", point.x), y: .value("y", point.y)).foregroundStyle(.tint)
                }
            }
        }
        .chartXScale(domain: 0...1)
        .chartYScale(domain: 0...1)
        .chartXAxisLabel(x, alignment: .center)
        .chartYAxisLabel(y)
        .frame(height: 280)
    }
}

struct ScatterPlot: View {
    enum Line { case zero, diagonal }

    let points: [ModelResult.Point]
    let line: Line
    let x: LocalizedStringKey
    let y: LocalizedStringKey

    var body: some View {
        Chart {
            PointPlot(points, x: .value("x", \.x), y: .value("y", \.y))
                .foregroundStyle(.tint.opacity(0.55))
                .symbolSize(18)
            switch line {
            case .zero:
                RuleMark(y: .value("Zero", 0)).foregroundStyle(.secondary)
                    .lineStyle(StrokeStyle(lineWidth: 1, dash: [4, 4]))
            case .diagonal:
                LinePlot(x: "x", y: "Reference") { $0 }.foregroundStyle(.secondary)
                    .lineStyle(StrokeStyle(lineWidth: 1, dash: [4, 4]))
            }
        }
        .chartXScale(domain: .automatic(includesZero: false))
        .chartXAxisLabel(x, alignment: .center)
        .chartYAxisLabel(y)
        .frame(height: 280)
    }
}
