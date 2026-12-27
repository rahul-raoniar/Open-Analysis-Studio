import OASData
import OASModels
import SwiftUI

struct VisualizeScreen: View {
    @Bindable var model: AppModel
    @State private var content: PlotContent?

    /// Everything the plot depends on.
    private struct Request: Equatable {
        let design: PlotDesign
        let kinds: [ColumnKind]
        let file: String
    }

    var body: some View {
        if let file = model.file {
            let problem = model.plot.problem(file.variables)
            HStack(spacing: 0) {
                ScrollView {
                    VStack(alignment: .leading, spacing: 18) {
                        PlotKindChooser(design: $model.plot, variables: file.variables)
                        if let problem {
                            Card(title: "Plot", symbol: "chart.bar", tint: .gray) { Text(problem).foregroundStyle(.secondary) }
                        } else if let content {
                            PlotCard(title: "Plot", fileName: name(file.variables), plot: DataPlot(content: content, design: model.plot), symbol: model.plot.kind.symbol, tint: .indigo) {
                                if content.panels.allSatisfy(\.isEmpty) { Text("There are no rows to draw. Check the variables, or the logarithmic axes.").foregroundStyle(.secondary) }
                                ForEach(content.notes, id: \.self) { Text(verbatim: $0).font(.system(size: 13.5)).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true) }
                            }
                        } else {
                            ProgressView().frame(maxWidth: .infinity, minHeight: 300)
                        }
                    }
                    .largeText()
                    .frame(maxWidth: 1200)
                    .padding(24)
                    .frame(maxWidth: .infinity)
                }
                Divider()
                PlotOptionsForm(design: $model.plot, variables: file.variables)
                    .frame(width: 320)
            }
            .navigationTitle("Visualize")
            .onAppear { model.plot.makeSuitable(file.variables) }
            .task(id: Request(design: model.plot, kinds: file.variables.map(\.column.kind), file: file.name)) {
                guard problem == nil else { return }
                // Typing and sliders change the plot many times a second.
                if content != nil { try? await Task.sleep(for: .milliseconds(120)) }
                guard !Task.isCancelled else { return }
                let design = model.plot, columns = file.variables.map(\.column)
                let new = await Task.detached(priority: .userInitiated) { PlotContent(design, columns) }.value
                if !Task.isCancelled { content = new }
            }
        } else {
            NoData(model: model).navigationTitle("Visualize")
        }
    }

    private func name(_ variables: [Variable]) -> String {
        let names = model.plot.kind.roles.compactMap { model.plot[$0.role] }.map { variables[$0].column.name }
        return ([String(localized: model.plot.kind.title)] + names).joined(separator: " ")
    }
}

private struct PlotKindChooser: View {
    @Binding var design: PlotDesign
    let variables: [Variable]

    var body: some View {
        Card(title: "Kind of plot", symbol: "chart.xyaxis.line", tint: design.kind.purpose.color) {
            ViewThatFits(in: .horizontal) {
                VStack(spacing: 12) {
                    row([.distribution, .groups])
                    row([.categories, .time, .relationships])
                }
                .frame(minWidth: 860)
                VStack(spacing: 10) {
                    row([.distribution, .categories])
                    row([.groups, .time])
                    panel(.relationships)
                }
            }
            Text(design.kind.use)
        }
    }

    /// Panels side by side, as wide as their numbers of plots.
    private func row(_ purposes: [PlotKind.Purpose]) -> some View {
        ShareLayout(shares: purposes.map { CGFloat(count($0)) }, spacing: 10) { ForEach(purposes, id: \.self) { panel($0) } }
    }

    private func count(_ purpose: PlotKind.Purpose) -> Int { PlotKind.allCases.count { $0.purpose == purpose } }

    private func panel(_ purpose: PlotKind.Purpose) -> some View {
        VStack(alignment: .leading, spacing: 9) {
            Text(purpose.title).font(.system(size: 16, weight: .semibold)).foregroundStyle(purpose.color).brightness(-0.12).accessibilityAddTraits(.isHeader)
            LazyVGrid(columns: [GridItem](repeating: GridItem(.flexible(), spacing: 9), count: count(purpose)), spacing: 9) {
                ForEach(PlotKind.allCases.filter { $0.purpose == purpose }) { button($0) }
            }
        }
        .padding(12)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .background(.background.opacity(0.75), in: .rect(cornerRadius: 13))
        .overlay { RoundedRectangle(cornerRadius: 13).strokeBorder(purpose.color.opacity(0.3)) }
    }

    private func button(_ kind: PlotKind) -> some View {
        let isChosen = design.kind == kind, color = kind.purpose.color
        return Button { design.use(kind, variables) } label: {
            VStack(spacing: 4) {
                Image(systemName: kind.symbol).font(.system(size: 19)).foregroundStyle(isChosen ? .white : color).frame(height: 23)
                Text(kind.title).font(.system(size: 13.5, weight: isChosen ? .semibold : .regular)).foregroundStyle(isChosen ? .white : .primary).lineLimit(2, reservesSpace: false).multilineTextAlignment(.center).minimumScaleFactor(0.85)
            }
            .padding(.horizontal, 4).frame(maxWidth: .infinity, minHeight: 64)
            .background(isChosen ? AnyShapeStyle(color.gradient) : AnyShapeStyle(color.opacity(0.08)), in: .rect(cornerRadius: 11))
            .overlay { RoundedRectangle(cornerRadius: 11).strokeBorder(color.opacity(0.35)) }
            .contentShape(.rect)
        }
        .buttonStyle(.plain)
        .help(Text(kind.use))
        .accessibilityAddTraits(isChosen ? .isSelected : [])
    }
}

/// Divides the width in fixed shares, with equal heights.
private struct ShareLayout: Layout {
    let shares: [CGFloat]
    let spacing: CGFloat

    private func widths(_ total: CGFloat) -> [CGFloat] {
        let free = max(0, total - spacing * CGFloat(shares.count - 1)), sum = shares.reduce(0, +)
        return shares.map { free * $0 / sum }
    }

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let width = proposal.replacingUnspecifiedDimensions(by: CGSize(width: 500, height: 100)).width
        let heights = zip(subviews, widths(width)).map { $0.sizeThatFits(ProposedViewSize(width: $1, height: nil)).height }
        return CGSize(width: width, height: heights.max() ?? 0)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        var x = bounds.minX
        for (view, width) in zip(subviews, widths(bounds.width)) {
            view.place(at: CGPoint(x: x, y: bounds.minY), proposal: ProposedViewSize(width: width, height: bounds.height))
            x += width + spacing
        }
    }
}

private struct PlotOptionsForm: View {
    @Binding var design: PlotDesign
    let variables: [Variable]

    var body: some View {
        let kind = design.kind
        Form {
            Section {
                ForEach(kind.roles, id: \.role) { role, isRequired in
                    Picker(title(role), selection: $design[role]) {
                        if !isRequired { Text("None").tag(Int?.none) }
                        ForEach(variables.filter { kind.accepts($0.column.kind, as: role) }) { Text(verbatim: $0.column.name).tag(Int?.some($0.id)) }
                    }
                }
                if kind.isMatrix { chosenVariables }
            } header: { header("Variables", "tablecells", .blue) }
            Section { plotChoices } header: { header("Plot", "chart.bar", .purple) }
            if kind != .pie, !kind.isMatrix { Section { axes } header: { header("Axes", "ruler", .orange) } }
            Section { style } header: { header("Style", "paintpalette", .pink) }
            Section { Button("Reset Style and Axes") { reset() } }
        }
        .formStyle(.grouped)
        .font(.system(size: 14))
    }

    private func header(_ title: LocalizedStringKey, _ symbol: String, _ color: Color) -> some View {
        Label { Text(title) } icon: { Image(systemName: symbol) }.font(.system(size: 16, weight: .semibold)).foregroundStyle(color)
    }

    private func title(_ role: PlotKind.Role) -> LocalizedStringKey {
        switch role {
        case .x: design.kind.hasGroupsOnAxis ? (design.kind == .bar ? "Categories" : "Groups") : design.kind == .timeSeries ? "Date or time" : [.scatter, .bubble, .line, .heatmap].contains(design.kind) ? "X" : "Variable"
        case .y: design.kind.hasGroupsOnAxis ? "Variable" : design.kind == .timeSeries ? "Values" : "Y"
        case .group: "Color by"
        case .size: "Size by"
        case .facet: "One panel per"
        }
    }

    @ViewBuilder private var chosenVariables: some View {
        ForEach(variables.filter { design.suitable($0.column) }) { variable in
            Toggle(isOn: Binding {
                design.isInMatrix(variable.column)
            } set: { isOn in
                var chosen = Set(design.matrix(variables.map(\.column)).map(\.id))
                if isOn { chosen.insert(variable.id) } else { chosen.remove(variable.id) }
                if design.kind == .correlation { design.chosen = chosen } else { design.chosenCategories = chosen }
            }) { Text(verbatim: variable.column.name) }
        }
    }

    @ViewBuilder private var plotChoices: some View {
        let kind = design.kind
        if kind == .histogram || kind == .heatmap {
            Toggle("Choose bins automatically", isOn: Binding { design.bins == nil } set: { design.bins = $0 ? nil : 20 })
            if let bins = design.bins { Stepper("Bins: \(bins)", value: Binding { bins } set: { design.bins = $0 }, in: 1...PlotContent.mostBins) }
        }
        if kind == .histogram || kind == .bar {
            Picker("Show", selection: $design.measure) {
                Text("Rows").tag(PlotDesign.Measure.rows)
                Text("Percent of all rows").tag(PlotDesign.Measure.percent)
                if kind == .bar, design.group != nil { Text("Percent in each category").tag(PlotDesign.Measure.percentWithin) }
            }
        }
        if kind == .bar, design.group != nil {
            Picker("Bars", selection: $design.arrangement) {
                Text("Side by side").tag(PlotDesign.Arrangement.sideBySide)
                Text("Stacked").tag(PlotDesign.Arrangement.stacked)
            }
        }
        if kind == .scatter || kind == .bubble {
            Picker("Trend", selection: $design.trend) {
                Text("None").tag(PlotDesign.Trend.none)
                Text("Straight line").tag(PlotDesign.Trend.line)
                Text("Smooth curve").tag(PlotDesign.Trend.smooth)
            }
        }
        if kind == .timeSeries {
            if let x = design.x, variables.indices.contains(x), variables[x].column.kind == .date {
                Picker("Group by", selection: $design.period) {
                    Text("Automatic").tag(TimePeriod?.none)
                    Text("Hour").tag(TimePeriod?.some(.hour))
                    Text("Day").tag(TimePeriod?.some(.day))
                    Text("Week").tag(TimePeriod?.some(.week))
                    Text("Month").tag(TimePeriod?.some(.month))
                    Text("Quarter").tag(TimePeriod?.some(.quarter))
                    Text("Year").tag(TimePeriod?.some(.year))
                }
            }
            if design.y != nil {
                Picker("Show", selection: $design.timeMeasure) {
                    Text("Number of rows").tag(TimeSeries.Measure.count)
                    Text("Sum").tag(TimeSeries.Measure.sum)
                    Text("Mean").tag(TimeSeries.Measure.mean)
                }
            }
            Stepper(design.movingAverage > 1 ? "Moving average: \(design.movingAverage)" : "Moving average: none", value: $design.movingAverage, in: 1...60)
                .help("The mean of each point and the ones before it, to show the trend behind the ups and downs")
        }
        if kind == .correlation {
            Picker("Correlation", selection: $design.usesRanks) {
                Text("Pearson").tag(false)
                Text("Spearman").tag(true)
            }
        }
        if [.box, .violin, .line, .timeSeries].contains(kind) { Toggle("Show points", isOn: $design.showsPoints) }
        if kind.hasBars {
            Picker("Bar labels", selection: $design.barLabel) { ForEach(PlotDesign.BarLabel.allCases, id: \.self) { Text($0.title).tag($0) } }
            if design.barLabel != .none {
                Picker("Label position", selection: $design.barLabelPlace) { ForEach(PlotDesign.BarLabelPlace.allCases, id: \.self) { Text($0.title).tag($0) } }
            }
        }
        if [.pie, .heatmap].contains(kind) || kind.isMatrix { Toggle("Show numbers", isOn: $design.showsValues) }
        if kind.hasGroupsOnAxis { Toggle("Most frequent first", isOn: $design.isSorted) }
        if kind.hasGroupsOnAxis || kind == .histogram { Toggle("Horizontal", isOn: $design.isHorizontal) }
        Toggle("Show values on hover", isOn: $design.showsHover)
            .help("Point at the plot to see its values, click to keep them, and drag to sum up a part of it. Saved images do not show this.")
        TextField("Title", text: $design.title, prompt: Text("None"))
    }

    @ViewBuilder private var axes: some View {
        TextField("X label", text: $design.xLabel, prompt: Text("Automatic"))
        TextField("Y label", text: $design.yLabel, prompt: Text("Automatic"))
        limits("X from", $design.xLow, $design.xHigh)
        limits("Y from", $design.yLow, $design.yHigh)
        if [.scatter, .bubble, .line].contains(design.kind) { Toggle("Logarithmic X", isOn: $design.xIsLogarithmic) }
        if design.kind.allowsLogarithm { Toggle("Logarithmic Y", isOn: $design.yIsLogarithmic) }
        Toggle("Grid lines", isOn: $design.showsGrid)
    }

    private func limits(_ title: LocalizedStringKey, _ low: Binding<Double?>, _ high: Binding<Double?>) -> some View {
        LabeledContent(title) {
            HStack(spacing: 6) {
                TextField("Lowest", value: low, format: .number, prompt: Text("Auto")).labelsHidden()
                Text("to").foregroundStyle(.secondary)
                TextField("Highest", value: high, format: .number, prompt: Text("Auto")).labelsHidden()
            }
        }
    }

    @ViewBuilder private var style: some View {
        let kind = design.kind, usesSeries = design.group != nil && kind.roles.contains { $0.role == .group } || kind == .pie
        Picker("Colors", selection: $design.palette) { ForEach(PlotPalette.allCases, id: \.self) { Text($0.title).tag($0) } }
        if !usesSeries { ColorPicker("Color", selection: Binding { design.color ?? design.palette.color(0) } set: { design.color = $0 }, supportsOpacity: false) }
        LabeledContent("Opacity") { Slider(value: $design.opacity, in: 0.1...1) }
        if kind.hasPoints || design.showsPoints { LabeledContent("Point size") { Slider(value: $design.pointSize, in: 4...150) } }
        if kind.hasLines { LabeledContent("Line width") { Slider(value: $design.lineWidth, in: 0.5...6) } }
        if usesSeries { Toggle("Legend", isOn: $design.showsLegend) }
        LabeledContent("Height") { Slider(value: $design.height, in: 240...900) }
    }

    /// Keeps the plot and its variables.
    private func reset() {
        var new = PlotDesign()
        (new.kind, new.x, new.y, new.group, new.size, new.facet, new.chosen, new.chosenCategories) = (design.kind, design.x, design.y, design.group, design.size, design.facet, design.chosen, design.chosenCategories)
        design = new
    }
}
