import OASData
import OASModels
import SwiftUI

struct SeriesScreen: View {
    @Bindable var model: AppModel
    @Binding var help: HelpState
    @Environment(\.openWindow) private var openWindow
    @State private var preview: Result<SeriesData, SeriesProblem>?
    @State private var isNear = true
    private static let resultsPlace = "results"

    private struct Request: Equatable {
        let choice: SeriesChoice?
        let kinds: [ColumnKind]
    }

    private var data: SeriesData? { if case .success(let d) = preview { d } else { nil } }

    var body: some View {
        if let file = model.file {
            let specification = data == nil ? nil : model.series.specification(suggestedSeason: data?.suggestedSeason)
            ScrollViewReader { reader in ScrollView {
                VStack(alignment: .leading, spacing: 18) {
                    SeriesKindChooser(kind: $model.series.kind, isOpen: $model.isChoosingSeries)
                    setup(file)
                    if let report = model.seriesReport { results(report, isCurrent: report.fit.specification == specification) }
                }
                .largeText()
                .frame(maxWidth: 1000)
                .padding(24)
                .frame(maxWidth: .infinity)
            }
            .onChange(of: model.seriesReport?.id) { _, new in if new != nil { withAnimation { reader.scrollTo(Self.resultsPlace, anchor: .top) } } }
            }
            .safeAreaInset(edge: .bottom, spacing: 0) {
                FitBar(title: "Fit Model", isReady: specification != nil, summary: data.map { String(localized: "\(String(localized: model.series.kind.title)) for \($0.name), \($0.count) values") },
                       hint: model.series.missing(suggestedSeason: data?.suggestedSeason) ?? "Forecasts come with 80% and 95% intervals.",
                       error: model.seriesError, model: model, activity: model.series.kind.isAutomatic ? "Fitting and comparing models…" : "Fitting the model…", fit: { if let specification { model.fitSeries(specification) } }, stop: model.stopFitting)
            }
            .navigationTitle("Time Series")
            .toolbar {
                if let report = model.seriesReport {
                    ToolbarItem { ReportMenu(name: report.title, isExample: file.isExample) { ReportDocument(report) } tables: { report.tables } }
                }
            }
            .onAppear { model.series.makeSuitable(file.variables) }
            .task(id: Request(choice: model.series.choice, kinds: file.variables.map(\.column.kind))) {
                guard let choice = model.series.choice else { preview = nil; return }
                let columns = file.variables.map(\.column)
                let new = await Task.detached(priority: .userInitiated) { () -> Result<SeriesData, SeriesProblem> in
                    do { return .success(try SeriesData(choice, columns: columns)) } catch { return .failure(error as? SeriesProblem ?? SeriesProblem(error.localizedDescription)) }
                }.value
                if !Task.isCancelled { preview = new }
            }
        } else {
            NoData(model: model).navigationTitle("Time Series")
        }
    }

    // MARK: Choices

    @ViewBuilder private func setup(_ file: LoadedFile) -> some View {
        Card(title: "Series", symbol: "calendar", tint: .indigo) {
            SeriesSetup(draft: $model.series, variables: file.variables, data: data)
            switch preview {
            case .success(let data):
                ForecastPlot(data: data)
                let n = data.values.count, r = SeriesCorrelation.autocorrelations(data.values, lags: SeriesReport.lags(n, data.suggestedSeason ?? 1))
                if !r.isEmpty {
                    DisclosureGroup("Autocorrelations of the series") {
                        HStack(spacing: 18) {
                            CorrelationPlot(values: r, count: n, y: "Autocorrelation")
                            CorrelationPlot(values: SeriesCorrelation.partial(r), count: n, y: "Partial autocorrelation")
                        }
                        .padding(.top, 8)
                    }
                }
            case .failure(let problem): Label(problem.message, systemImage: "exclamationmark.triangle").foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            case nil: EmptyView()
            }
        }
        Card(title: "\(Text(model.series.kind.title))", symbol: "slider.horizontal.3", tint: model.series.kind.group.color) {
            HStack(alignment: .firstTextBaseline) {
                Text(model.series.kind.use).fixedSize(horizontal: false, vertical: true)
                Spacer()
                Button("Guide", systemImage: "questionmark.circle") {
                    help.show(.series(model.series.kind))
                    openWindow(id: HelpWindow.id)
                }
                .buttonStyle(.borderless)
            }
            SeriesModelSetup(draft: $model.series, variables: file.variables, data: data)
        }
    }

    // MARK: Results

    @ViewBuilder private func results(_ report: SeriesReport, isCurrent: Bool) -> some View {
        Card(title: "In plain words", symbol: "text.quote", tint: .orange) {
            if !isCurrent { Label("These results belong to earlier choices. Click **Fit Model** to update them.", systemImage: "clock.arrow.circlepath").foregroundStyle(.secondary) }
            Text(verbatim: report.fit.name).fontWeight(.semibold)
            ForEach(report.sentences, id: \.self) { Text(verbatim: $0).fixedSize(horizontal: false, vertical: true) }
            ForEach(report.warnings, id: \.self) { text in
                Label { Text(verbatim: text).fixedSize(horizontal: false, vertical: true) } icon: { Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.orange) }
            }
        }
        .textSelection(.enabled)
        .id(Self.resultsPlace)
        PlotCard(title: "Forecast", fileName: "Forecast of \(report.fit.data.name)", plot: ForecastPlot(data: report.fit.data, fit: report.fit, isNear: isNear), symbol: "chart.line.uptrend.xyaxis", tint: .orange) {
            Toggle("Show only the last part of the series", isOn: $isNear)
            Text("The darker band is the 80% interval and the lighter one the 95% interval.").font(.system(size: 13.5)).foregroundStyle(.secondary)
        }
        card(report.forecasts)
        ForEach(report.shownTables, id: \.title) { card($0) }
        PlotCard(title: "Residuals over time", fileName: "Residuals of \(report.fit.data.name)", plot: SeriesResidualPlot(fit: report.fit), symbol: "waveform.path", tint: .cyan) {
            Text("They should vary around zero by about the same amount everywhere, without a pattern.").font(.system(size: 13.5)).foregroundStyle(.secondary)
        }
        PlotCard(title: "Autocorrelations of the residuals", fileName: "Residual autocorrelations of \(report.fit.data.name)", plot: CorrelationPlot(values: report.residualCorrelations, count: report.fit.observations, y: "Autocorrelation"), symbol: "chart.bar", tint: .cyan) {
            Text("About 19 in 20 should stay between the dashed lines.").font(.system(size: 13.5)).foregroundStyle(.secondary)
        }
    }

    private func card(_ table: ExportTable) -> some View {
        Card(title: "\(table.title)", symbol: "tablecells", tint: .cyan) {
            ViewThatFits(in: .horizontal) {
                ExportTableView(table: table)
                ScrollView(.horizontal) { ExportTableView(table: table) }
            }
            ForEach(table.notes, id: \.self) { Text(verbatim: $0).font(.system(size: 13.5)).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true) }
        }
    }
}

private struct SeriesKindChooser: View {
    @Binding var kind: SeriesKind
    @Binding var isOpen: Bool

    var body: some View {
        if isOpen {
            Card(title: "Choose a model", symbol: "clock", tint: kind.group.color) {
                ForEach(SeriesKind.Group.allCases, id: \.self) { group in
                    VStack(alignment: .leading, spacing: 10) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(group.title).font(.system(size: 16, weight: .semibold)).accessibilityAddTraits(.isHeader)
                            Text(group.use).foregroundStyle(.secondary)
                        }
                        LazyVGrid(columns: [GridItem(.adaptive(minimum: 300), spacing: 10)], spacing: 10) { ForEach(group.kinds) { row($0) } }
                    }
                    .padding(14)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(.background.opacity(0.75), in: .rect(cornerRadius: 13))
                    .overlay { RoundedRectangle(cornerRadius: 13).strokeBorder(group.color.opacity(0.28)) }
                }
            }
        } else {
            Card(title: "Model", symbol: "clock", tint: kind.group.color) {
                HStack(spacing: 10) {
                    Text(kind.title).fontWeight(.semibold)
                    Text(kind.group.title).foregroundStyle(.secondary)
                    Spacer()
                    Button("Change") { withAnimation(.snappy) { isOpen = true } }
                }
            }
        }
    }

    private func row(_ k: SeriesKind) -> some View {
        let isChosen = k == kind, color = k.group.color
        return Button {
            kind = k
            withAnimation(.snappy) { isOpen = false }
        } label: {
            HStack(spacing: 9) {
                Image(systemName: isChosen ? "largecircle.fill.circle" : "circle").foregroundStyle(isChosen ? AnyShapeStyle(color) : AnyShapeStyle(.tertiary))
                Text(k.title).fontWeight(isChosen ? .semibold : .regular).multilineTextAlignment(.leading)
                Spacer(minLength: 4)
            }
            .padding(.horizontal, 11).padding(.vertical, 8)
            .frame(maxWidth: .infinity, minHeight: 44)
            .background(color.opacity(isChosen ? 0.17 : 0.045), in: .rect(cornerRadius: 10))
            .overlay { RoundedRectangle(cornerRadius: 10).strokeBorder(color.opacity(isChosen ? 0.9 : 0.2), lineWidth: isChosen ? 1.5 : 1) }
            .contentShape(.rect)
        }
        .buttonStyle(.plain)
        .help(Text(k.use))
        .accessibilityAddTraits(isChosen ? .isSelected : [])
    }
}

/// The variable, its time, and how rows become a series.
private struct SeriesSetup: View {
    @Binding var draft: SeriesDraft
    let variables: [Variable]
    let data: SeriesData?

    var body: some View {
        Grid(alignment: .leadingFirstTextBaseline, horizontalSpacing: 14, verticalSpacing: 10) {
            GridRow {
                Text("Variable")
                Picker("Variable", selection: $draft.value) {
                    if draft.value == nil { Text("Choose…").tag(Int?.none) }
                    ForEach(variables.filter { $0.column.kind == .numeric && $0.id != draft.time }) { Text(verbatim: $0.column.name).tag(Int?.some($0.id)) }
                }
                .labelsHidden().fixedSize()
            }
            GridRow {
                Text("Time")
                Picker("Time", selection: $draft.time) {
                    Text("Order of the sheet").tag(Int?.none)
                    ForEach(variables.filter { [.date, .numeric].contains($0.column.kind) && $0.id != draft.value }) { Text(verbatim: $0.column.name).tag(Int?.some($0.id)) }
                }
                .labelsHidden().fixedSize()
            }
            if let t = draft.time, variables.indices.contains(t), variables[t].column.kind == .date {
                GridRow {
                    Text("One value per")
                    HStack {
                        Picker("One value per", selection: $draft.spacing) {
                            Text("Found from the dates").tag(SeriesChoice.Spacing.automatic)
                            Text("Row").tag(SeriesChoice.Spacing.rows)
                            ForEach(TimePeriod.allCases, id: \.self) { Text($0.title).tag(SeriesChoice.Spacing.period($0)) }
                        }
                        .labelsHidden().fixedSize()
                        if draft.spacing == .automatic, let period = data?.period { Text(period.title).foregroundStyle(.secondary) }
                    }
                }
                if case .period = draft.spacing {
                    GridRow {
                        Text("Rows put together by")
                        Picker("Rows put together by", selection: $draft.measure) {
                            Text("Mean").tag(TimeSeries.Measure.mean)
                            Text("Sum").tag(TimeSeries.Measure.sum)
                            Text("Count of rows").tag(TimeSeries.Measure.count)
                        }
                        .labelsHidden().fixedSize()
                    }
                }
            }
            GridRow { Text("Missing values"); Toggle("Fill gaps along a straight line", isOn: $draft.fillsGaps) }
            GridRow { Text("Scale"); Toggle("Use the logarithm", isOn: $draft.usesLogarithm).help("For a series whose ups and downs grow with its level. All values must be above 0. Forecasts are turned back.") }
        }
    }
}

extension TimePeriod {
    var title: LocalizedStringResource {
        switch self {
        case .hour: "Hour"
        case .day: "Day"
        case .week: "Week"
        case .month: "Month"
        case .quarter: "Quarter"
        case .year: "Year"
        }
    }
}

private struct SeriesModelSetup: View {
    @Binding var draft: SeriesDraft
    let variables: [Variable]
    let data: SeriesData?

    var body: some View {
        let kind = draft.kind
        Grid(alignment: .leadingFirstTextBaseline, horizontalSpacing: 14, verticalSpacing: 10) {
            if kind.takesPredictors { predictors }
            if kind.hasP { number("Autoregressive order, p", $draft.p, 0...8) }
            if kind.hasDifferences { number("Differences, d", $draft.d, 0...2) }
            if kind.hasQ { number("Moving average order, q", $draft.q, 0...8) }
            if kind == .arimax { GridRow { Text("Season"); Toggle("Add a seasonal part", isOn: $draft.hasSeasonalPart) } }
            if kind.group == .arima, draft.usesSeason, !kind.isAutomatic {
                number("Seasonal autoregressive, P", $draft.seasonalP, 0...2)
                number("Seasonal differences, D", $draft.seasonalD, 0...1)
                number("Seasonal moving average, Q", $draft.seasonalQ, 0...2)
            }
            if kind.group == .arima, !kind.isAutomatic, draft.differences < 2 {
                GridRow { Text("Constant"); Toggle(draft.differences == 0 ? "Estimate the mean" : "Estimate a steady drift", isOn: $draft.hasConstant) }
            }
            if kind.group == .smoothing, !kind.isAutomatic { smoothing }
            if draft.usesSeason { season }
            Divider()
            number("Forecasts ahead", $draft.horizon, 1...120).disabled(draft.holdout > 0)
            GridRow {
                Text("Check the forecasts")
                HStack {
                    Toggle("Keep the last values aside", isOn: Binding { draft.holdout > 0 } set: { draft.holdout = $0 ? max(1, min(draft.horizon, (data?.count ?? 10) / 5)) : 0 })
                    if draft.holdout > 0 { Stepper("\(draft.holdout)", value: $draft.holdout, in: 1...max(1, (data?.count ?? 2) / 2)).fixedSize() }
                }
                .help("The model is fitted without these values, and its forecasts are compared with them.")
            }
        }
    }

    private func number(_ title: LocalizedStringKey, _ value: Binding<Int>, _ range: ClosedRange<Int>) -> some View {
        GridRow { Text(title); Stepper("\(value.wrappedValue)", value: value, in: range).fixedSize().accessibilityLabel(title) }
    }

    private var predictors: some View {
        GridRow {
            Text(draft.kind == .arimax ? "Predictors" : "Predictors, optional")
            FlowRow(spacing: 8) {
                ForEach(variables.filter { $0.column.kind == .numeric && $0.id != draft.value && $0.id != draft.time }) { v in
                    let isChosen = draft.predictors.contains(v.id)
                    Button { if isChosen { draft.predictors.removeAll { $0 == v.id } } else { draft.predictors.append(v.id) } } label: {
                        Label { Text(verbatim: v.column.name) } icon: { if isChosen { Image(systemName: "checkmark") } }
                            .padding(.horizontal, 9).padding(.vertical, 4)
                            .background(isChosen ? AnyShapeStyle(.tint.opacity(0.18)) : AnyShapeStyle(.quaternary.opacity(0.6)), in: .capsule)
                            .contentShape(.capsule)
                    }
                    .buttonStyle(.plain)
                    .accessibilityAddTraits(isChosen ? .isSelected : [])
                }
            }
        }
    }

    @ViewBuilder private var smoothing: some View {
        if draft.kind == .ets {
            GridRow {
                Text("Trend")
                Picker("Trend", selection: $draft.trend) {
                    Text("None").tag(SmoothingForm.Trend.none)
                    Text("Straight").tag(SmoothingForm.Trend.additive)
                    Text("Fades out").tag(SmoothingForm.Trend.damped)
                }
                .labelsHidden().fixedSize()
            }
        } else if draft.kind != .simpleSmoothing { GridRow { Text("Trend"); Toggle("Let the trend fade out", isOn: $draft.isDamped) } }
        if draft.kind == .ets || draft.kind == .holtWinters {
            GridRow {
                Text("Season")
                Picker("Season", selection: $draft.seasonal) {
                    if draft.kind == .ets { Text("None").tag(SmoothingForm.Season.none) }
                    Text("Added: always the same size").tag(SmoothingForm.Season.additive)
                    Text("Multiplied: grows with the level").tag(SmoothingForm.Season.multiplicative)
                }
                .labelsHidden().fixedSize()
                .onAppear { if draft.kind == .holtWinters, draft.seasonal == .none { draft.seasonal = .additive } }
            }
        }
        if draft.seasonal != .multiplicative || (draft.kind != .ets && draft.kind != .holtWinters) {
            GridRow { Text("Errors"); Toggle("Grow with the level", isOn: $draft.hasRelativeErrors) }
        }
    }

    private var season: some View {
        GridRow {
            Text("Length of the season")
            HStack {
                TextField("Length of the season", value: $draft.season, format: .number.grouping(.never), prompt: Text(draft.season(data?.suggestedSeason).map { "\($0)" } ?? String(localized: "Required"))).labelsHidden().textFieldStyle(.roundedBorder).frame(width: 90)
                Text(draft.kind.isAutomatic ? "12 for months, 4 for quarters, 7 for days. 1 means no season." : "12 for months, 4 for quarters, 7 for days.").foregroundStyle(.secondary)
            }
        }
    }
}
