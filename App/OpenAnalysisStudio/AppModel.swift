import Foundation
import OASData
import OASModels
import Observation
import Synchronization

@MainActor
@Observable
final class AppModel {
    var isChoosingFile = false
    var isConfirmingRemoval = false
    /// Waits until the user agrees that it takes the place of the open data.
    var pendingExample: Example?
    var errorMessage: String?
    var saveError: String?
    private(set) var isLoading = false
    private(set) var file: LoadedFile?

    var step: Step? = .data
    /// The choices on the Visualize screen.
    var plot = PlotDesign()
    /// The choices and results on the Distribution Fitter screen.
    let distributions = DistributionFitter()
    /// The choices on the Hypothesis Tests screen.
    var test = TestChoice(.oneSampleT)
    /// Shows every test. Once one is chosen only its name stays, so that its choices and result are in view.
    var isChoosingTest = true
    /// The choices on the Before and After screen.
    var study = StudyChoice()
    /// The choices on the Model screen. Only one of the two has a model at a time.
    var draft = ModelDraft()
    var series = SeriesDraft()
    private(set) var isFitting = false
    private(set) var fitError: String?
    /// What the Results screen shows: one model of either kind, or a comparison.
    private(set) var result: ModelResult?
    private(set) var seriesReport: SeriesReport?
    /// Kept while one of its models is open in `result`.
    private(set) var comparison: ComparisonResult?
    private(set) var seriesComparison: SeriesComparison?
    /// Every model fitted to the open data, oldest first.
    var fitted: [FittedEntry] = []
    @ObservationIgnored private var fittedCount = 0
    /// How the comparison is sorted.
    var criterion = ModelComparison.Criterion.aic
    /// How far a comparison has come.
    private(set) var progress: FittingProgress?
    /// How far the model that is being fitted has come.
    private(set) var fitProgress = FitProgress()
    private(set) var fittingSince = Date.now

    @ObservationIgnored private var loading: Task<Void, Never>?
    @ObservationIgnored private var fitting: Task<Void, Never>?
    @ObservationIgnored private var stopSignal = StopSignal()

    func open(_ url: URL) {
        load {
            let isScoped = url.startAccessingSecurityScopedResource()
            defer { if isScoped { url.stopAccessingSecurityScopedResource() } }
            if url.pathExtension.lowercased() == SavedModels.fileExtension {
                let saved = try SavedModels(Data(contentsOf: url))
                // The data are shown as the newest model read them.
                let columns = saved.models.last!.columns
                return LoadedFile(name: saved.dataName, columns: columns, saved: saved.models.map { model in
                    switch model.result {
                    case .model(let fit): .init(name: model.name, result: .model(ModelResult(fit, columns: model.columns)))
                    case .series(let fit): .init(name: model.name, result: .series(SeriesReport(fit: fit, columns: model.columns)))
                    }
                }, isExample: saved.isExample)
            }
            if ["csv", "tsv", "txt"].contains(url.pathExtension.lowercased()) {
                return LoadedFile(name: url.lastPathComponent, table: try TextTable.read(contentsOf: url))
            }
            let workbook = try ExcelWorkbook(contentsOf: url)
            let sheet = workbook.sheets.first { !$0.isHidden } ?? workbook.sheets[0]
            return try LoadedFile(name: url.lastPathComponent, workbook: workbook, sheet: sheet)
        }
    }

    func select(_ sheet: ExcelWorkbook.Sheet) {
        guard let file, let workbook = file.workbook, sheet != file.sheet else { return }
        load { try LoadedFile(name: file.name, workbook: workbook, sheet: sheet) }
    }

    /// Opens the example of a guide with its choices, and leaves it to the user to fit. Asks first if other data are open.
    func tryExample(_ example: Example) {
        if let file, !file.isExample { pendingExample = example } else { openExample(example) }
    }

    func openExample(_ example: Example) {
        load {
            let sheet = example.sheet
            return LoadedFile(name: Example.fileName(sheet.fileName), example: example, table: try TextTable.read(TableExport.csv([sheet.table], hasTitles: false), name: sheet.fileName))
        } then: { [self] in
            guard let variables = file?.variables else { return }
            let columns = variables.map(\.column)
            switch example {
            case .model(let guide):
                draft = ModelDraft(guide.sheet, variables)
                step = .model
            case .test(let chosen):
                test = chosen.exampleChoice(columns)
                isChoosingTest = false
                step = .tests
            case .series(let kind):
                series = kind.exampleDraft(columns)
                step = .model
            case .study:
                study = StudyChoice(example.sheet, variables)
                step = .beforeAfter
            case .plot(let kind):
                plot = kind.exampleDesign(columns)
                step = .visualize
            }
        }
    }

    /// Saves the fitted models before the example takes their place. Nothing is replaced if they were not saved.
    func saveModels(thenOpen example: Example) { save(fitted) { [self] in openExample(example) } }

    /// Asks first if a model would be lost with the data.
    func askToRemoveData() {
        if !fitted.isEmpty || draft.outcome != nil || series.value != nil || result != nil || seriesReport != nil { isConfirmingRemoval = true } else { removeData() }
    }

    /// Clears the app only. The file on disk is not touched.
    func removeData() {
        loading?.cancel()
        isLoading = false
        file = nil
        plot = PlotDesign()
        test = TestChoice(.oneSampleT)
        study = StudyChoice()
        isChoosingTest = true
        distributions.reset()
        forgetModel()
        step = .data
    }

    /// Opens the Model screen with a difference-in-differences for this kind of outcome. Choices made there earlier stay if they fit.
    func openDifferences(_ family: ModelFamily) {
        let variables = file?.variables ?? []
        series.kind = nil
        if draft.families != [family] {
            draft.clearModels()
            draft.toggle(family, variables)
        }
        draft.setEffects(.none)
        if draft.chosenComparison == nil { draft.setComparison(BeforeAfterChoice()) }
        step = .model
    }

    func openInterruptedSeries() {
        draft.clearModels()
        series.kind = .interrupted
        step = .model
    }

    func setKind(_ kind: ColumnKind, of variable: Variable.ID) {
        file?.variables[variable].setKind(kind)
        plot.makeSuitable(file?.variables ?? [])
        test.makeSuitable(file?.variables ?? [])
        study.makeSuitable(file?.variables ?? [])
        series.makeSuitable(file?.variables ?? [])
        distributions.makeSuitable(file?.variables ?? [])
        draft.removeUnsuitable(file?.variables ?? [])
    }

    func fit() {
        guard let file, let specification = draft.specification(file.variables) else { return }
        fit(specification, file.variables.map(\.column))
    }

    /// Fits a model with random parameters again to the same data, with more draws or draws of another kind.
    func refit(_ old: ModelResult, draws: Int, _ kind: DrawKind) {
        var specification = old.fit.specification
        specification.draws = draws
        specification.drawKind = kind
        fit(specification, old.columns)
    }

    /// Fits another model with the same choices to the same data.
    func refit(_ old: ModelResult, as family: ModelFamily) {
        var specification = old.fit.specification
        specification.family = family
        fit(specification, old.columns)
    }

    private func fit(_ specification: ModelSpecification, _ columns: [DataColumn]) {
        let signal = startFitting(), told = fitProgress
        fitting = Task {
            let outcome = await Task.detached(priority: .userInitiated) {
                Result { ModelResult(try FittedModel(specification, columns: columns, progress: told, isCancelled: { signal.isSet }), columns: columns) }
            }.value
            guard !Task.isCancelled else { return }
            isFitting = false
            switch outcome {
            case .success(let new):
                remember(.model(new))
                present(new)
            case .failure(let error): fitError = error.localizedDescription
            }
        }
    }

    /// Fits a time series model, or both kinds of forecast models to see which one is better.
    func fitSeries(_ specifications: [SeriesSpecification]) {
        guard let file else { return }
        let columns = file.variables.map(\.column)
        fitSeries(specifications, columns) { [self] outcomes in
            let reports = outcomes.compactMap { try? $0.get() }
            guard !reports.isEmpty else {
                if case .failure(let problem) = outcomes[0] { fitError = problem.message }
                return
            }
            reports.forEach { remember(.series($0)) }
            if outcomes.count == 1 { present(report: reports[0]) } else {
                present(seriesComparison: SeriesComparison(entries: zip([SeriesKind.arima, .smoothing], outcomes).map { .init(kind: $0, outcome: $1) }))
            }
        }
    }

    /// Fits a model that was checked on the last values again, with the same orders and with all values.
    func forecastAhead(_ old: SeriesReport) {
        var specification = old.fit.specification
        (specification.model, specification.holdout) = (old.fit.model, 0)
        fitSeries([specification], old.columns) { [self] outcomes in
            switch outcomes[0] {
            case .success(let report): remember(.series(report)); present(report: report)
            case .failure(let problem): fitError = problem.message
            }
        }
    }

    private func fitSeries(_ specifications: [SeriesSpecification], _ columns: [DataColumn], then: @escaping ([Result<SeriesReport, ComparisonResult.Problem>]) -> Void) {
        let signal = startFitting()
        fitting = Task {
            var outcomes: [Result<SeriesReport, ComparisonResult.Problem>] = []
            for specification in specifications {
                let outcome = await Task.detached(priority: .userInitiated) { Result { SeriesReport(fit: try SeriesFit.fit(specification, columns: columns, isCancelled: { signal.isSet }), columns: columns) } }.value
                guard !Task.isCancelled else { return }
                outcomes.append(outcome.mapError { .init(message: $0.localizedDescription) })
            }
            isFitting = false
            then(outcomes)
        }
    }

    /// Fits one model after another, because each already uses several processor cores.
    func compare() {
        guard let file, let specifications = draft.comparison(file.variables) else { return }
        let columns = file.variables.map(\.column)
        let signal = startFitting()
        fitting = Task {
            var entries: [ComparisonResult.Entry] = []
            for (i, specification) in specifications.enumerated() {
                progress = FittingProgress(family: specification.family, position: i + 1, count: specifications.count)
                let told = FitProgress()
                fitProgress = told
                let outcome = await Task.detached(priority: .userInitiated) {
                    Result { ModelResult(try FittedModel(specification, columns: columns, progress: told, isCancelled: { signal.isSet }), columns: columns) }
                }.value
                guard !Task.isCancelled else { return }
                entries.append(.init(family: specification.family, outcome: outcome.mapError { .init(message: $0.localizedDescription) }))
            }
            isFitting = false
            progress = nil
            let compared = ComparisonResult(outcomeName: columns.first { $0.id == specifications[0].outcome }!.name, entries: entries)
            guard !compared.fits.isEmpty else {
                fitError = compared.commonProblem ?? String(localized: "None of the models could be fitted.")
                return
            }
            compared.fits.forEach { remember(.model($0)) }
            criterion = .aic
            present(comparison: compared)
        }
    }

    /// Shows one model of the comparison, or the comparison again if nil.
    func open(_ compared: ModelResult?) { result = compared }
    func open(_ compared: SeriesReport?) { seriesReport = compared }

    /// Opens a model from the list of fitted models.
    func show(_ old: KeptResult) {
        switch old {
        case .model(let old): present(old, comparison: comparison?.fits.contains { $0.id == old.id } == true ? comparison : nil)
        case .series(let old): present(report: old, seriesComparison: seriesComparison?.reports.contains { $0.id == old.id } == true ? seriesComparison : nil)
        }
    }

    private func present(_ result: ModelResult? = nil, report: SeriesReport? = nil, comparison: ComparisonResult? = nil, seriesComparison: SeriesComparison? = nil) {
        (self.result, seriesReport, self.comparison, self.seriesComparison) = (result, report, comparison, seriesComparison)
        step = .results
    }

    /// An error belongs to the choices it came from.
    func forgetError() { fitError = nil }

    func removeFitted(_ id: FittedEntry.ID) { fitted.removeAll { $0.id == id } }

    /// The model in the list, or one of its own if it was removed from there.
    func entry(of result: KeptResult) -> FittedEntry { fitted.first { $0.result.id == result.id } ?? FittedEntry(id: 0, name: result.title, result: result) }

    /// Asks for a place and saves the models with their data, to open later without fitting them again.
    func save(_ entries: [FittedEntry], then: (() -> Void)? = nil) {
        guard let first = entries.first, let file,
              let url = SavePanel.choose(name: entries.count == 1 ? first.name : String(localized: "\((file.name as NSString).deletingPathExtension) models"), type: .savedModels,
                                         message: String(localized: "The file will contain your data as well as the results. Share it only with people who may see the data.")) else { return }
        let saved = SavedModels(dataName: file.name, models: entries.map { .init(name: $0.name, result: $0.result.saved, columns: $0.result.columns) }, isExample: file.isExample)
        Task {
            let outcome = await Task.detached(priority: .userInitiated) { Result { try saved.encoded().write(to: url, options: .atomic) } }.value
            if case .failure(let error) = outcome { saveError = error.localizedDescription } else { then?() }
        }
    }

    private func remember(_ new: KeptResult) {
        fittedCount += 1
        fitted.append(FittedEntry(id: fittedCount, name: "\(fittedCount). \(new.title)", result: new))
    }

    /// Ends the calculation and leaves everything else as it was before it started.
    func stopFitting() {
        fitting?.cancel()
        stopSignal.set()
        isFitting = false
        progress = nil
    }

    private func startFitting() -> StopSignal {
        stopFitting()
        stopSignal = StopSignal()
        fitProgress = FitProgress()
        fittingSince = .now
        isFitting = true
        fitError = nil
        return stopSignal
    }

    private func forgetModel() {
        stopFitting()
        fitError = nil
        series = SeriesDraft()
        draft = ModelDraft()
        fitted = []
        fittedCount = 0
        (result, seriesReport, comparison, seriesComparison) = (nil, nil, nil, nil)
    }

    /// Reads off the main thread. A newer request replaces an unfinished one, and a
    /// failure leaves the data already on screen untouched.
    private func load(_ work: @escaping @Sendable () throws -> LoadedFile, then: (() -> Void)? = nil) {
        loading?.cancel()
        isLoading = true
        errorMessage = nil
        loading = Task {
            let result = await Task.detached(priority: .userInitiated) { Result(catching: work) }.value
            guard !Task.isCancelled else { return }
            isLoading = false
            switch result {
            case .success(let loaded):
                file = loaded
                plot = PlotDesign()
                test = TestChoice(.oneSampleT)
                study = StudyChoice()
                distributions.reset()
                forgetModel()
                step = .data
                for saved in loaded.saved {
                    fittedCount += 1
                    fitted.append(FittedEntry(id: fittedCount, name: saved.name, result: saved.result))
                }
                if fitted.count == 1 { show(fitted[0].result) } else if !fitted.isEmpty { step = .fitted }
                then?()
            case .failure(let error): errorMessage = error.localizedDescription
            }
        }
    }
}

struct FittingProgress {
    let family: ModelFamily
    let position: Int
    let count: Int
}

/// Tells a calculation on other threads to end.
final class StopSignal: Sendable {
    private let flag = Atomic(false)
    var isSet: Bool { flag.load(ordering: .relaxed) }
    func set() { flag.store(true, ordering: .relaxed) }
}

struct LoadedFile: Sendable {
    /// A model that was saved with the data.
    struct Saved: Sendable {
        let name: String
        let result: KeptResult
    }

    /// New for every file that is opened, even the same one again.
    let id = UUID()
    let name: String
    /// Made-up data, which every screen and report has to say.
    var isExample = false
    /// Set when it was opened from a guide in Help.
    var example: Example?
    /// Nil for a text file, which holds a single table.
    let workbook: ExcelWorkbook?
    let sheet: ExcelWorkbook.Sheet?
    let rowCount: Int
    let missingCount: Int
    let warnings: [String]
    let rows: [DataRow]
    var variables: [Variable]
    var saved: [Saved] = []

    init(name: String, columns: [DataColumn], saved: [Saved], isExample: Bool) {
        self.isExample = isExample
        self.name = name
        self.saved = saved
        workbook = nil
        sheet = nil
        rowCount = columns.first?.cells.count ?? 0
        missingCount = columns.reduce(0) { $0 + $1.missingCount }
        warnings = []
        rows = (0..<rowCount).map(DataRow.init)
        variables = columns.map(Variable.init)
    }

    init(name: String, example: Example, table: DataTable) {
        self.init(name: name, table: table)
        (isExample, self.example) = (true, example)
    }

    init(name: String, workbook: ExcelWorkbook, sheet: ExcelWorkbook.Sheet) throws {
        self.init(name: name, table: try DataTable(workbook: workbook, sheet: sheet), workbook: workbook, sheet: sheet)
    }

    init(name: String, table: DataTable, workbook: ExcelWorkbook? = nil, sheet: ExcelWorkbook.Sheet? = nil) {
        self.name = name
        self.workbook = workbook
        self.sheet = sheet
        rowCount = table.rowCount
        missingCount = table.columns.reduce(0) { $0 + $1.missingCount }
        warnings = table.warnings
        rows = (0..<table.rowCount).map(DataRow.init)
        variables = table.columns.map(Variable.init)
    }
}

struct DataRow: Identifiable, Sendable {
    let id: Int
}

/// A column with the small summary shown beside it.
struct Variable: Identifiable, Sendable {
    struct Bar: Identifiable, Equatable, Sendable {
        let id: Int
        let label: String
        let count: Int
    }

    private(set) var column: DataColumn
    private(set) var bars: [Bar]
    private(set) var summary: String
    /// Of the values as numbers and as categories, whichever type is chosen.
    let statistics: NumericSummary?
    let levelCounts: [Int]

    var id: Int { column.id }

    init(_ column: DataColumn) {
        self.column = column
        statistics = column.numericSummary
        levelCounts = column.levelCounts
        (bars, summary) = Self.describe(column)
    }

    mutating func setKind(_ kind: ColumnKind) {
        guard column.setKind(kind) else { return }
        (bars, summary) = Self.describe(column)
    }

    private static func describe(_ column: DataColumn) -> (bars: [Bar], summary: String) {
        switch column.kind {
        case .empty:
            return ([], String(localized: "No values"))
        case .numeric:
            let x = (column.numbers ?? []).compactMap { $0 }
            guard let low = x.min(), let high = x.max() else { return ([], "") }
            let mean = x.reduce(0, +) / Double(x.count)
            let format = FloatingPointFormatStyle<Double>.number.precision(.significantDigits(1...4))
            let text = String(localized: "\(low.formatted(format)) to \(high.formatted(format)), mean \(mean.formatted(format))")
            let isDiscrete = column.levels.count <= 12
            return (isDiscrete ? levelBars(column) : histogram(x, low, high), text)
        case .date:
            let dates = column.cells.compactMap { if case .date(let d) = $0 { d } else { nil } }
            guard let low = dates.min(), let high = dates.max() else { return ([], "") }
            return (histogram(dates.map(\.serial), low.serial, high.serial),
                    String(localized: "\(low.description) to \(high.description)"))
        case .binary, .categorical:
            let shown = column.levels.prefix(4).formatted(.list(type: .and, width: .narrow))
            let count = column.levels.count
            return (count <= 24 ? levelBars(column) : [],
                    count <= 4 ? shown : String(localized: "\(count.formatted()) categories"))
        }
    }

    private static func levelBars(_ column: DataColumn) -> [Bar] {
        column.levelCounts.enumerated().map { Bar(id: $0, label: column.levels[$0], count: $1) }
    }

    private static func histogram(_ x: [Double], _ low: Double, _ high: Double) -> [Bar] {
        let bins = 20
        guard high > low else { return [Bar(id: 0, label: "", count: x.count)] }
        var counts = [Int](repeating: 0, count: bins)
        for value in x { counts[min(bins - 1, Int((value - low) / (high - low) * Double(bins)))] += 1 }
        return counts.enumerated().map { Bar(id: $0, label: "", count: $1) }
    }
}
