import Charts
import OASModels
import SwiftUI

struct PlotGrid: View {
    let result: ModelResult

    var body: some View {
        HStack(alignment: .top, spacing: 18) {
            if result.fit.family.isBinary {
                PlotCard(title: "ROC curve", fileName: String(localized: "ROC curve"),
                         plot: CurvePlot(points: result.roc, showsPoints: false, x: "False positive rate", y: "True positive rate")) {
                    PlotNote("Further above the dashed line is better. The area is \(Format.number(result.fit.areaUnderROC ?? .nan)).")
                }
                PlotCard(title: "Predicted and observed", fileName: String(localized: "Predicted and observed"),
                         plot: CurvePlot(points: result.calibration, showsPoints: true, x: "Mean predicted probability", y: "Observed share")) {
                    PlotNote("Rows in ten equal groups by predicted probability. Points near the dashed line mean good calibration.")
                }
            } else if result.fit.family.isCount {
                PlotCard(title: "Observed and fitted counts", fileName: String(localized: "Observed and fitted counts"),
                         plot: CountPlot(shares: result.countShares)) {
                    PlotNote("The share of rows with each count. Bars of similar height mean the model fits. A Poisson model often predicts too few zeros and too few large counts.")
                }
            } else if result.fit.family.isCategorical {
                EffectPlot(fit: result.fit)
            } else if let curves = result.fit.survival {
                let isCox = result.fit.family == .cox
                PlotCard(title: "Share still ongoing", fileName: String(localized: "Share still ongoing"),
                         plot: SurvivalPlot(curves: curves, fittedInSteps: isCox)) {
                    PlotNote(isCox
                             ? "Observed is the Kaplan–Meier estimate. Fitted is the model, averaged over the rows. Cox takes its shape over time from the data, so the lines are close even when the model is poor."
                             : "Observed is the Kaplan–Meier estimate. Fitted is the model, averaged over the rows. Close lines mean this model's shape over time suits the data.")
                }
            } else {
                PlotCard(title: "Residuals and fitted values", fileName: String(localized: "Residuals and fitted values"),
                         plot: ScatterPlot(points: result.residuals, line: .zero, x: "Fitted value", y: "Residual")) {
                    PlotNote(result.quantiles.isEmpty
                             ? "The difference between each row and the mean that the model expects. It holds the random parameters as well as the error, so the band may widen where a variable with a random coefficient is far from zero. A curve suggests a problem."
                             : "Look for an even band around zero. A curve or funnel suggests a problem.")
                }
                if !result.quantiles.isEmpty { PlotCard(title: "Normal Q–Q", fileName: String(localized: "Normal Q–Q"),
                         plot: ScatterPlot(points: result.quantiles, line: .diagonal, x: "Normal quantile", y: "Standardised residual")) {
                    PlotNote("Points near the dashed line mean the residuals are close to normal.")
                } }
            }
        }
        if !result.fit.randomCoefficients.isEmpty {
            LazyVGrid(columns: [GridItem(.adaptive(minimum: 380), spacing: 18, alignment: .top)], spacing: 18) {
                ForEach(result.fit.randomCoefficients) { c in
                    PlotCard(title: "How the coefficient of \(c.name) differs", fileName: String(localized: "Coefficient of \(c.name)"), plot: DistributionPlot(coefficient: c)) {
                        PlotNote("\(Text(c.distribution.title)) distribution, as estimated, over the \(result.fit.design.panelVariable == nil ? "rows" : "units"). The dashed line is the mean.")
                    }
                }
            }
        }
        if !result.fit.groupEffects.isEmpty { GroupEffectPlot(effects: result.fit.groupEffects, intercept: result.fit.family.isZeroInflated ? String(localized: "expected count") : nil, isWhereSlopesAreZero: !result.fit.randomSlopes.isEmpty) }
        if !result.fit.zeroGroupEffects.isEmpty { GroupEffectPlot(effects: result.fit.zeroGroupEffects, intercept: String(localized: "extra zeros"), isWhereSlopesAreZero: !result.fit.zeroRandomSlopes.isEmpty) }
        ForEach(result.fit.randomSlopes) { GroupEffectPlot(effects: $0.groups, slope: ($0.name, $0.mean)) }
        ForEach(result.fit.zeroRandomSlopes) { GroupEffectPlot(effects: $0.groups, slope: (String(localized: "\($0.name) on the extra zeros"), $0.mean)) }
        ForEach(result.fit.categoryEffects) { e in
            if e.variable == nil {
                GroupEffectPlot(effects: e.groups, intercept: e.name, isWhereSlopesAreZero: result.fit.categoryEffects.contains { $0.category == e.category && $0.variable != nil })
            } else {
                GroupEffectPlot(effects: e.groups, slope: (e.name, e.mean))
            }
        }
        if result.isThinned {
            Text("Showing \(result.residuals.count.formatted()) of \(result.fit.observations.formatted()) points.")
                .font(.note).foregroundStyle(.secondary)
        }
    }
}

struct PlotNote: View {
    let text: LocalizedStringKey
    init(_ text: LocalizedStringKey) { self.text = text }

    var body: some View {
        Text(text).font(.note).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
    }
}

struct CurvePlot: View {
    let points: [ModelResult.Point]
    let showsPoints: Bool
    let x: LocalizedStringResource
    let y: LocalizedStringResource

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
        .plotAxes(x: x, y: y, height: 280)
    }
}

struct ScatterPlot: View {
    enum Line { case zero, diagonal }

    let points: [ModelResult.Point]
    let line: Line
    let x: LocalizedStringResource
    let y: LocalizedStringResource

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
        .plotAxes(x: x, y: y, height: 280)
    }
}

struct CountPlot: View {
    let shares: [ModelResult.CountShare]

    var body: some View {
        Chart(shares) { item in
            let series = item.isObserved ? String(localized: "Observed") : String(localized: "Fitted")
            BarMark(x: .value("Count", "\(item.count)"), y: .value("Share of rows", item.share))
                .foregroundStyle(by: .value("Series", series))
                .position(by: .value("Series", series))
        }
        .chartForegroundStyleScale(range: [Color.secondary.opacity(0.5), Color.accentColor])
        .plotAxes(x: "Count", y: "Share of rows", height: 300, ticks: .categories)
    }
}

struct SurvivalPlot: View {
    let curves: SurvivalCurves
    let fittedInSteps: Bool

    private struct Point: Identifiable {
        let id: Int
        let time: Double
        let share: Double
    }

    private func points(_ curve: [SurvivalCurves.Point]) -> [Point] {
        [Point(id: 0, time: 0, share: 1)] + curve.enumerated().map { Point(id: $0 + 1, time: $1.time, share: $1.share) }
    }

    var body: some View {
        let observed = String(localized: "Observed"), fitted = String(localized: "Fitted")
        Chart {
            ForEach(points(curves.observed)) { p in
                LineMark(x: .value("Time", p.time), y: .value("Share", p.share), series: .value("Series", observed))
                    .interpolationMethod(.stepEnd)
                    .foregroundStyle(by: .value("Series", observed))
            }
            ForEach(points(curves.fitted)) { p in
                LineMark(x: .value("Time", p.time), y: .value("Share", p.share), series: .value("Series", fitted))
                    .interpolationMethod(fittedInSteps ? .stepEnd : .linear)
                    .foregroundStyle(by: .value("Series", fitted))
            }
        }
        .chartForegroundStyleScale([observed: Color.secondary, fitted: Color.accentColor])
        .chartYScale(domain: 0...1)
        .plotAxes(x: "Duration", y: "Share still ongoing", height: 320)
    }
}

/// How the probability of each outcome category changes along one numeric variable.
struct EffectPlot: View {
    let fit: FittedModel
    @State private var chosen: Int?
    /// Calculated off the main thread, because averages over many draws can take a moment.
    @State private var points: [Point] = []

    private struct Point: Identifiable, Sendable {
        let id: Int
        let x: Double
        let category: String
        let probability: Double
    }

    var body: some View {
        let inputs = fit.design.terms.map { PredictionForm.Input($0, fit.design.x) }
        let numeric = inputs.filter(\.term.isNumeric)
        if let input = numeric.first(where: { $0.id == chosen }) ?? numeric.first {
            PlotCard(title: "Predicted probabilities", fileName: String(localized: "Predicted probabilities, \(input.term.name)"), plot: plot(input)) {
                if numeric.count > 1 {
                    Picker("Along", selection: Binding(get: { input.id }, set: { chosen = $0 })) {
                        ForEach(numeric) { Text($0.term.name).tag($0.id) }
                    }
                    .fixedSize()
                }
            } below: {
                PlotNote("Over the range in your data, with other numeric variables at their mean and categories at their reference.")
            }
            .task(id: input.id) {
                let fit = fit, start = Dictionary(uniqueKeysWithValues: inputs.map { ($0.id, $0.start) }), id = input.id, range = input.range
                points = await Task.detached { Self.points(fit, along: id, over: range, start) }.value
            }
        } else {
            Card(title: "Predicted probabilities") {
                Text("This plot needs a numeric explanatory variable.").foregroundStyle(.secondary)
            }
        }
    }

    private func plot(_ input: PredictionForm.Input) -> some View {
        Chart(points) { p in
            LineMark(x: .value(input.term.name, p.x), y: .value("Probability", p.probability))
                .foregroundStyle(by: .value("Outcome", p.category))
        }
        .chartForegroundStyleScale(domain: fit.design.categories)
        .chartXScale(domain: input.range)
        .chartYScale(domain: 0...1)
        .plotAxes(x: "\(input.term.name)", y: "Probability", height: 320)
    }

    private nonisolated static func points(_ fit: FittedModel, along id: Int, over range: ClosedRange<Double>, _ start: [Int: FittedModel.Value]) -> [Point] {
        var values = start
        let steps = 60, categories = fit.design.categories.count
        return (0...steps).flatMap { i -> [Point] in
            let x = range.lowerBound + (range.upperBound - range.lowerBound) * Double(i) / Double(steps)
            values[id] = .number(x)
            let result = (try? fit.predict(values).categories) ?? []
            return result.enumerated().map {
                Point(id: i * categories + $0, x: x, category: $1.category, probability: $1.value)
            }
        }
    }
}

/// The estimated group effects from lowest to highest.
struct GroupEffectPlot: View {
    let effects: [GroupEffect]
    /// Set when these are each group's own effect of a variable, and not its intercept.
    var slope: (name: String, mean: Double)?
    /// Which intercept, in a model with several.
    var intercept: String?
    var isWhereSlopesAreZero = false
    private static let maximum = 60

    var body: some View {
        // With many groups, the lowest and highest are the ones worth seeing.
        let sorted = effects.sorted { $0.value < $1.value }
        let half = Self.maximum / 2
        let shown = sorted.count > Self.maximum ? Array(sorted.prefix(half) + sorted.suffix(half)) : sorted
        PlotCard(title: slope.map { "Effect of \($0.name) in each group" } ?? intercept.map { "Group effects, \($0)" } ?? "Group effects",
                 fileName: slope.map { String(localized: "Effect of \($0.name) in each group") } ?? intercept.map { String(localized: "Group effects, \($0)") } ?? String(localized: "Group effects"), plot: plot(shown)) {
            if isWhereSlopesAreZero { PlotNote("These differences hold where the variables with random slopes are 0.") }
            PlotNote(slope != nil
                     ? "Each group's own coefficient. The dashed line is the average. Estimates for groups with little information are pulled towards it."
                     : sorted.count > Self.maximum
                     ? "The \(half) lowest and \(half) highest of \(sorted.count.formatted()) groups. Estimates for small groups are pulled towards zero."
                     : "How far each group lies from the average, given its explanatory variables. Estimates for small groups are pulled towards zero.")
        }
    }

    private func plot(_ shown: [GroupEffect]) -> some View {
        Chart {
            ForEach(shown) { effect in
                if slope == nil {
                    BarMark(x: .value("Group", effect.name), y: .value("Effect", effect.value)).foregroundStyle(.tint)
                } else {
                    PointMark(x: .value("Group", effect.name), y: .value("Effect", effect.value)).foregroundStyle(.tint)
                }
            }
            if let slope {
                RuleMark(y: .value("Average", slope.mean)).foregroundStyle(.secondary).lineStyle(StrokeStyle(lineWidth: 1, dash: [4, 3]))
            }
        }
        .chartXScale(domain: shown.map(\.name))
        .plotAxes(x: "", y: slope == nil ? "Difference from the average group" : "Coefficient", height: 260, ticks: .names)
    }
}
