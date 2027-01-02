import OASData
import OASDistributions
import OASModels
import SwiftUI

struct DistributionScreen: View {
    let model: AppModel
    @State private var plots: DistributionPlotData?

    private struct PlotRequest: Equatable {
        let values: [Double]
        let kinds: [DistributionKind]
    }

    var body: some View {
        if let file = model.file {
            let fitter = model.distributions
            ScrollView {
                VStack(alignment: .leading, spacing: 18) {
                    DistributionSetup(fitter: fitter, variables: file.variables)
                    if let problem = fitter.problem {
                        Card(title: "Result", symbol: "info", tint: .gray) { Label { Text(problem) } icon: { Image(systemName: "info.circle") }.foregroundStyle(.secondary) }
                    }
                    if let report = fitter.report { results(fitter, report) }
                }
                .largeText()
                .frame(maxWidth: 1000)
                .padding(24)
                .frame(maxWidth: .infinity)
            }
            .navigationTitle("Distribution Fitter")
            .toolbar {
                if let report = fitter.report {
                    ToolbarItem {
                        ReportMenu(name: String(localized: "Distributions of \(report.name)"), isExample: file.isExample) { ReportDocument(fitter, plots) } tables: { fitter.tables }
                    }
                }
            }
            .onAppear { fitter.makeSuitable(file.variables) }
        } else {
            NoData(model: model).navigationTitle("Distribution Fitter")
        }
    }

    @ViewBuilder private func results(_ fitter: DistributionFitter, _ report: DistributionFitter.Report) -> some View {
        let comparison = report.comparison
        Card(title: "In plain words", symbol: "text.quote", tint: .blue) {
            ForEach(fitter.sentences, id: \.self) { Text(verbatim: $0).fixedSize(horizontal: false, vertical: true) }
            Text("\(comparison.values.count) values of \(report.name), \(report.missing) missing.").font(.note).foregroundStyle(.secondary)
        }
        .textSelection(.enabled)
        DistributionRanking(fitter: fitter, comparison: comparison)
        if let fit = comparison.fits.first(where: { $0.kind == fitter.shown }) {
            let others = comparison.fits.filter { $0.kind != fit.kind }.prefix(2), kinds = [fit.kind] + others.map(\.kind)
            DistributionDetails(fitter: fitter, fit: fit)
            Group {
                if let plots { DistributionPlotCards(plots: plots, name: report.name, title: fit.kind.title) } else { ProgressView().frame(maxWidth: .infinity) }
            }
            .task(id: PlotRequest(values: comparison.values, kinds: kinds)) {
                let values = comparison.values, fits = [fit] + others
                let new = await Task.detached(priority: .userInitiated) { DistributionPlotData(values, fits) }.value
                if !Task.isCancelled { plots = new }
            }
        }
        if !comparison.skipped.isEmpty {
            Card(title: "Not fitted", symbol: "minus.circle", tint: .gray) {
                Grid(alignment: .leadingFirstTextBaseline, horizontalSpacing: 18, verticalSpacing: 7) {
                    ForEach(comparison.skipped) { s in
                        GridRow {
                            Text(s.kind.title)
                            Text(s.problem.text).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                        }
                    }
                }
                .textSelection(.enabled)
            }
        }
    }
}

private struct DistributionSetup: View {
    @Bindable var fitter: DistributionFitter
    let variables: [Variable]

    var body: some View {
        let numeric = variables.filter { $0.column.kind == .numeric }, column = numeric.first { $0.id == fitter.choice.variable }?.column
        let counts = column.map { DistributionFitter.counts(DistributionFitter.values($0)) } ?? (arePossible: false, areLikely: false)
        let areCounts = counts.arePossible && (fitter.choice.areCounts ?? counts.areLikely)
        Card(title: "Choose the values and the distributions", symbol: "slider.horizontal.3", tint: .indigo) {
            Text("Fits distributions to one variable and ranks them, to see which one describes the values best.").fixedSize(horizontal: false, vertical: true)
            Divider()
            Grid(alignment: .leadingFirstTextBaseline, horizontalSpacing: 14, verticalSpacing: 12) {
                GridRow {
                    Text("Variable")
                    if numeric.isEmpty { Text("This sheet has no suitable variables.").foregroundStyle(.secondary) } else {
                        Picker("Variable", selection: Binding { fitter.choice.variable } set: { (fitter.choice.variable, fitter.choice.areCounts) = ($0, nil) }) {
                            if fitter.choice.variable == nil { Text("Choose…").tag(Int?.none) }
                            ForEach(numeric) { Text(verbatim: $0.column.name).tag(Int?.some($0.id)) }
                        }
                        .labelsHidden().fixedSize()
                    }
                }
                if counts.arePossible {
                    GridRow {
                        Text("The values are")
                        VStack(alignment: .leading, spacing: 5) {
                            Picker("The values are", selection: Binding { areCounts } set: { fitter.choice.areCounts = $0 }) {
                                Text("Counts").tag(true)
                                Text("Measurements").tag(false)
                            }
                            .pickerStyle(.segmented).labelsHidden().fixedSize()
                            Text("Counts and measurements have different distributions, which cannot be ranked together.").font(.note).foregroundStyle(.secondary)
                        }
                    }
                }
                GridRow {
                    Text("Compare")
                    VStack(alignment: .leading, spacing: 5) {
                        Picker("Compare", selection: $fitter.choice.scope) { ForEach(DistributionFitter.Scope.allCases, id: \.self) { Text($0.title) } }
                            .pickerStyle(.segmented).labelsHidden().fixedSize()
                        Text("\(fitter.kinds(areCounts: areCounts).count) distributions. Those that do not suit the values are left out, with the reason.").font(.note).foregroundStyle(.secondary)
                    }
                }
            }
            if fitter.choice.scope == .custom {
                ForEach(areCounts ? [DistributionKind.Support.counts] : [.real, .positive, .unit], id: \.self) { chips($0) }
            }
            HStack(spacing: 12) {
                Button("Fit Distributions") { if let column { fitter.fit(column) } }
                    .buttonStyle(.borderedProminent)
                    .disabled(column == nil || fitter.isFitting || fitter.kinds(areCounts: areCounts).isEmpty)
                if fitter.isFitting {
                    ProgressView().controlSize(.small)
                    Button("Stop", action: fitter.stop)
                }
            }
        }
    }

    private func chips(_ support: DistributionKind.Support) -> some View {
        let kinds = DistributionKind.allCases.filter { $0.support == support }, isComplete = fitter.choice.custom.isSuperset(of: kinds)
        return VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text(support.title).fontWeight(.semibold)
                Button(isComplete ? "None" : "All") { if isComplete { fitter.choice.custom.subtract(kinds) } else { fitter.choice.custom.formUnion(kinds) } }.buttonStyle(.link)
            }
            FlowRow(spacing: 8) {
                ForEach(kinds) { kind in
                    let isChosen = fitter.choice.custom.contains(kind)
                    Button { if isChosen { fitter.choice.custom.remove(kind) } else { fitter.choice.custom.insert(kind) } } label: {
                        HStack(spacing: 5) {
                            if isChosen { Image(systemName: "checkmark").font(.system(size: 11, weight: .bold)).foregroundStyle(.tint) }
                            Text(kind.title)
                        }
                        .padding(.horizontal, 9).padding(.vertical, 4)
                        .background(isChosen ? AnyShapeStyle(.tint.opacity(0.18)) : AnyShapeStyle(.quaternary.opacity(0.6)), in: .capsule)
                        .contentShape(.capsule)
                    }
                    .buttonStyle(.plain)
                    .help(Text(kind.use))
                    .accessibilityAddTraits(isChosen ? .isSelected : [])
                }
            }
        }
    }
}

/// The ranking. A click on a row shows its details.
private struct DistributionRanking: View {
    @Bindable var fitter: DistributionFitter
    let comparison: DistributionComparison

    private var statistics: [DistributionComparison.Criterion] { comparison.areCounts ? [.chiSquared] : [.andersonDarling] }

    var body: some View {
        let ranked = comparison.ranked(by: fitter.criterion), top = Set(comparison.top.map(\.kind))
        Card(title: "Ranking", symbol: "list.number", tint: .green, headingMargin: 110) {
            HStack {
                Text("Rank by")
                Picker("Rank by", selection: $fitter.criterion) {
                    ForEach(DistributionComparison.Criterion.all(counts: comparison.areCounts), id: \.self) { Text($0.title) }
                }
                .labelsHidden().fixedSize()
            }
            ViewThatFits(in: .horizontal) {
                table(ranked, top)
                ScrollView(.horizontal) { table(ranked, top) }
            }
            // The results can be cleared while this is still on screen.
            .preference(key: CopyableTables.self, value: fitter.tables.prefix(1).map(\.shown))
            Text("★ marks the distributions within 2 AICc units of the best, which the data cannot clearly tell apart. Click a row to see its parameters and plots.").font(.note).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            Text("A small p-value speaks against a distribution. A large one does not prove that it is right, so do not rank by it.").font(.note).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }
    }

    private func table(_ ranked: [FittedDistribution], _ top: Set<DistributionKind>) -> some View {
        Grid(alignment: .trailing, horizontalSpacing: 0, verticalSpacing: 0) {
            GridRow {
                Group {
                    Text("")
                    Text("Distribution").gridColumnAlignment(.leading)
                    Text("Parameters")
                    Text("AICc")
                    Text("Difference")
                    Text("Weight")
                    ForEach(statistics, id: \.self) { Text($0.title) }
                    Text("p-value")
                }
                .padding(.horizontal, 9)
            }
            .font(.system(size: 14, weight: .semibold)).foregroundStyle(.secondary).padding(.bottom, 8)
            ForEach(Array(ranked.enumerated()), id: \.element.id) { i, fit in
                Divider().gridCellUnsizedAxes(.horizontal)
                GridRow {
                    Group {
                        Text("\(i + 1)").foregroundStyle(.secondary)
                        Button { fitter.shown = fit.kind } label: {
                            HStack(spacing: 5) {
                                Text(fit.kind.title).fontWeight(fit.kind == fitter.shown ? .semibold : .regular)
                                if top.contains(fit.kind) { Text("★").foregroundStyle(.orange).accessibilityLabel("Within 2 units of the best") }
                            }
                            .fixedSize()
                            .frame(maxWidth: .infinity, alignment: .leading).contentShape(.rect)
                        }
                        .buttonStyle(.plain)
                        .accessibilityAddTraits(fit.kind == fitter.shown ? .isSelected : [])
                        Text("\(fit.estimates.count)")
                        Text(Format.number(fit.aicc))
                        Text(Format.statistic(comparison.difference(fit)))
                        Text(Format.percent(comparison.weight(fit)))
                        ForEach(statistics, id: \.self) { Text($0.value(fit).map(Format.number) ?? "–") }
                        pValue(fit)
                    }
                    .padding(.horizontal, 9)
                    .frame(maxWidth: .infinity, alignment: .trailing)
                }
                .monospacedDigit()
                .frame(height: 34)
                .background(fit.kind == fitter.shown ? AnyShapeStyle(.tint.opacity(0.12)) : AnyShapeStyle(.clear))
                .contentShape(.rect)
                .onTapGesture { fitter.shown = fit.kind }
            }
        }
    }

    @ViewBuilder private func pValue(_ fit: FittedDistribution) -> some View {
        if comparison.areCounts { Text(fit.chiSquared?.p.map(Format.p) ?? "–") } else {
            switch fitter.pValues[fit.kind] {
            case .running: ProgressView().controlSize(.mini)
            case .done(let b): Text(Format.p(b.main))
            case .failed: Text("–").help("Too few of the simulated samples could be used.")
            case nil: Button("Calculate") { fitter.simulate([fit.kind]) }.buttonStyle(.link)
            }
        }
    }
}

private struct DistributionDetails: View {
    let fitter: DistributionFitter
    let fit: FittedDistribution

    var body: some View {
        Card(title: "\(Text(fit.kind.title))", symbol: "function", tint: .cyan) {
            Text(fit.kind.use).fixedSize(horizontal: false, vertical: true)
            NumberTable(name: "Parameter", headers: ["Estimate", "Std. error", "95% low", "95% high"], rows: fit.estimates.enumerated().map { i, e in
                .init(id: i, name: DistributionFitter.name(e), values: [Format.number(e.value)] + [e.standardError, e.lower, e.upper].map { $0.map(Format.number) ?? "–" })
            })
            if fit.estimates.contains(where: { $0.standardError == nil }) {
                Text("– : the usual standard errors do not apply to this parameter.").font(.note).foregroundStyle(.secondary)
            }
            NumberTable(name: "Test of the fit", headers: ["Statistic", "p-value"], rows: fitter.tests(fit).enumerated().map { i, t in
                .init(id: i, name: t.name, values: [Format.number(t.value), t.p.map(Format.p) ?? "–"])
            })
            if fit.kind.isCount {
                Text(fit.chiSquared?.df == nil ? "There are too few different counts for a test of this distribution." : "Neighboring counts are put together until at least 5 rows are expected in each cell.").font(.note).foregroundStyle(.secondary)
            } else {
                Text("The p-values come from 999 samples simulated from this distribution and fitted again. Printed tables and many programs give p-values that are too large here, because the parameters come from the same values.")
                    .font(.note).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
        }
    }
}

private struct DistributionPlotCards: View {
    let plots: DistributionPlotData
    let name: String
    let title: LocalizedStringResource

    var body: some View {
        let title = String(localized: title)
        if !plots.counts.isEmpty {
            PlotCard(title: "Observed and fitted counts", fileName: String(localized: "\(title), counts of \(name)"), plot: CountPlot(shares: plots.counts)) { hidden }
        } else {
            PlotCard(title: "Histogram and fitted densities", fileName: String(localized: "\(title), density of \(name)"), plot: DensityPlot(data: plots, name: name)) {
                PlotNote("The solid line is the chosen distribution, and the dashed lines are the best others.")
                hidden
            }
            PlotCard(title: "Q–Q plot", fileName: String(localized: "\(title), Q–Q plot of \(name)"), plot: AgreementPlot(points: plots.quantiles, x: "Quantile of the distribution", y: "\(name)")) {
                PlotNote("Points on the line mean a good fit. The ends show how well the tails fit.")
                hidden
            }
            PlotCard(title: "P–P plot", fileName: String(localized: "\(title), P–P plot of \(name)"), plot: AgreementPlot(points: plots.probabilities, x: "Fitted probability", y: "Observed share")) {
                PlotNote("Points on the line mean a good fit. This plot shows the middle of the distribution best.")
            }
            PlotCard(title: "Cumulative distribution", fileName: String(localized: "\(title), cumulative distribution of \(name)"), plot: CumulativePlot(data: plots, name: name)) { EmptyView() }
        }
    }

    @ViewBuilder private var hidden: some View {
        if plots.hidden > 0 { PlotNote("\(plots.hidden) values far from the others are not drawn. The fit uses them.") }
    }
}

extension ReportDocument {
    init(_ fitter: DistributionFitter, _ plots: DistributionPlotData?) {
        let name = fitter.report?.name ?? ""
        var parts = fitter.sentences.map(ReportContent.Part.paragraph) + Self.parts(fitter.tables), options = PlotOptions()
        (options.width, options.height, options.dotsPerInch) = (400, 270, 200)
        func add(_ title: String, _ plot: some View) {
            if let data = PlotImage.png(plot, options) { parts += [.paragraph(title), .image(data, width: options.width, height: options.height, description: title)] }
        }
        if let plots, let shown = fitter.shown {
            parts.append(.heading(String(localized: "Plots of the \(String(localized: shown.title)) distribution")))
            if !plots.counts.isEmpty { add(String(localized: "Observed and fitted counts"), CountPlot(shares: plots.counts)) } else {
                add(String(localized: "Histogram and fitted densities"), DensityPlot(data: plots, name: name))
                add(String(localized: "Q–Q plot"), AgreementPlot(points: plots.quantiles, x: "Quantile of the distribution", y: "\(name)"))
                add(String(localized: "P–P plot"), AgreementPlot(points: plots.probabilities, x: "Fitted probability", y: "Observed share"))
                add(String(localized: "Cumulative distribution"), CumulativePlot(data: plots, name: name))
            }
        }
        self.init(title: String(localized: "Distributions of \(name)"), parts: parts)
    }
}
