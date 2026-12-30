import Charts
import OASModels
import SwiftUI

/// The choices for the plot of the average marginal effects.
struct MarginalEffectDesign {
    enum Marks { case points, bars }

    var marks = Marks.points
    var isSorted = false
    var showsValues = false
    var palette = PlotPalette.standard
    /// For models with one table of effects. Nil takes the first of the palette.
    var color: Color?
    /// Rows and outcome categories that are left out.
    var hiddenRows: Set<String> = [], hiddenCategories: Set<String> = []
}

struct MarginalEffectCard: View {
    let fit: FittedModel
    @Binding var design: MarginalEffectDesign

    var body: some View {
        let categories = MarginalEffectPlot.categories(fit), rows = MarginalEffectPlot.rows(fit)
        PlotCard(title: "Plot of the marginal effects", fileName: String(localized: "Marginal effects"), plot: MarginalEffectPlot(fit: fit, design: design)) {
            HStack(spacing: 14) {
                Picker("Show as", selection: $design.marks) {
                    Text("Points").tag(MarginalEffectDesign.Marks.points)
                    Text("Bars").tag(MarginalEffectDesign.Marks.bars)
                }
                .fixedSize()
                if rows.count > 1 { choice("Variables", rows, $design.hiddenRows) }
                if categories.count > 1 {
                    choice("Outcomes", categories, $design.hiddenCategories)
                    Picker("Colors", selection: $design.palette) { ForEach(PlotPalette.allCases, id: \.self) { Text($0.title).tag($0) } }.fixedSize()
                } else {
                    ColorPicker("Color", selection: Binding { design.color ?? design.palette.color(0) } set: { design.color = $0 }, supportsOpacity: false)
                }
                Spacer(minLength: 0)
            }
            HStack(spacing: 14) {
                if rows.count > 1 { Toggle("Largest effect first", isOn: $design.isSorted) }
                Toggle("Show values", isOn: $design.showsValues)
            }
        } below: {
            PlotNote("The lines are 95% intervals. An interval that crosses the dashed line at 0 means that the direction of the effect is not clear. The effect of a number is for one unit more of it, so its size depends on the unit.")
        }
    }

    /// A menu that leaves out some of the names, but never all.
    private func choice(_ title: LocalizedStringKey, _ names: [String], _ hidden: Binding<Set<String>>) -> some View {
        Menu(title) {
            ForEach(names, id: \.self) { name in
                let isShown = !hidden.wrappedValue.contains(name)
                Toggle(name.replacing("\n", with: " "), isOn: Binding { isShown } set: { if $0 { hidden.wrappedValue.remove(name) } else { hidden.wrappedValue.insert(name) } })
                    .disabled(isShown && names.count { !hidden.wrappedValue.contains($0) } == 1)
            }
            Divider()
            Button("Show All") { hidden.wrappedValue = [] }.disabled(hidden.wrappedValue.isEmpty)
        }
        .fixedSize()
    }
}

/// The average marginal effects with their 95% intervals, one row for each and one colour for each outcome category.
struct MarginalEffectPlot: View {
    let fit: FittedModel
    var design = MarginalEffectDesign()
    @Environment(\.plotOptions) private var options

    static func categories(_ fit: FittedModel) -> [String] { EstimateGroup.split(fit.marginalEffects).compactMap(\.category) }

    static func rows(_ fit: FittedModel) -> [String] {
        var names: [String] = []
        for name in fit.marginalEffects.map(name) where !names.contains(name) { names.append(name) }
        return names
    }

    private static func name(_ e: Estimate) -> String {
        guard let level = e.level else { return e.variable }
        return "\(e.variable): \(level)" + (e.reference.map { "\n" + String(localized: "compared with \($0)") } ?? "")
    }

    private struct Item: Identifiable {
        let id: Int
        let category: String
        let color: Color
        let value: Double, lower: Double, upper: Double
        /// The middle and the height of its place. The first row is at 0 and the next ones below it.
        let y: Double, height: Double
    }

    var body: some View {
        let all = Self.categories(fit), shown = all.filter { !design.hiddenCategories.contains($0) }
        let effects = fit.marginalEffects.filter { $0.value.isFinite && !design.hiddenRows.contains(Self.name($0)) && !design.hiddenCategories.contains($0.category ?? "") }
        let names = names(effects), items = items(effects, names, shown, all)
        Chart {
            RuleMark(x: .value("No effect", 0)).foregroundStyle(Color.secondary).lineStyle(StrokeStyle(lineWidth: 1, dash: [4, 3]))
            ForEach(items) { item in
                if design.marks == .bars {
                    RectangleMark(xStart: .value("Effect", 0), xEnd: .value("Effect", item.value), yStart: .value("Variable", item.y - item.height / 2), yEnd: .value("Variable", item.y + item.height / 2))
                        .foregroundStyle(item.color.opacity(0.6))
                }
                if item.lower.isFinite, item.upper.isFinite {
                    RuleMark(xStart: .value("Effect", item.lower), xEnd: .value("Effect", item.upper), y: .value("Variable", item.y))
                        .foregroundStyle(design.marks == .points ? item.color : options == nil ? .primary : .black).lineStyle(StrokeStyle(lineWidth: design.marks == .points ? 2 : 1.5))
                }
                PointMark(x: .value("Effect", item.value), y: .value("Variable", item.y))
                    .foregroundStyle(item.color)
                    .symbolSize(design.marks == .bars ? 0 : 50)
                    .annotation(position: .top, spacing: design.marks == .bars ? 4 : 1) {
                        if design.showsValues { Text(Format.number(item.value)).font(.caption).foregroundStyle(options == nil ? Color.primary : .black) }
                    }
            }
        }
        .chartYScale(domain: -(Double(max(names.count, 1)) - 0.5)...0.5)
        .chartForegroundStyleScale(domain: shown, range: shown.map { color($0, all) })
        .chartLegend(all.isEmpty ? .hidden : .visible)
        .plotAxes(x: fit.family.isCount ? "Average change in the expected count" : "Average change in the probability", y: "",
                  height: 70 + CGFloat(names.count) * max(44, CGFloat(shown.count) * (design.showsValues ? 30 : 18) + 8), rows: names)
        .accessibilityLabel("Average marginal effects with 95% intervals")
    }

    private func names(_ effects: [Estimate]) -> [String] {
        let names = Self.rows(fit).filter { !design.hiddenRows.contains($0) }
        guard design.isSorted else { return names }
        var size: [String: Double] = [:]
        for e in effects { size[Self.name(e), default: 0] = max(size[Self.name(e), default: 0], abs(e.value)) }
        return names.sorted { size[$0, default: 0] > size[$1, default: 0] }
    }

    private func color(_ category: String?, _ all: [String]) -> Color {
        guard let category, let i = all.firstIndex(of: category) else { return design.color ?? design.palette.color(0) }
        return design.palette.color(i)
    }

    private func items(_ effects: [Estimate], _ names: [String], _ shown: [String], _ all: [String]) -> [Item] {
        let height = 0.76 / Double(max(shown.count, 1))
        return effects.compactMap { e in
            guard let row = names.firstIndex(of: Self.name(e)) else { return nil }
            let place = e.category.flatMap(shown.firstIndex) ?? 0
            let y = -Double(row) + 0.38 - (Double(place) + 0.5) * height
            return Item(id: e.id, category: e.category ?? "", color: color(e.category, all), value: e.value, lower: e.lower, upper: e.upper, y: y, height: height * 0.86)
        }
    }
}
