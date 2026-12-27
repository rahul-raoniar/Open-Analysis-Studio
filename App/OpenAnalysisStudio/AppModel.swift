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
    var errorMessage: String?
    private(set) var isLoading = false
    private(set) var file: LoadedFile?

    var step: Step? = .data
    var draft = ModelDraft()
    private(set) var isFitting = false
    private(set) var fitError: String?
    private(set) var result: ModelResult?
    /// Kept while one of its models is open in `result`.
    private(set) var comparison: ComparisonResult?
    /// How the comparison is sorted.
    var criterion = ModelComparison.Criterion.aic
    /// How far a comparison has come.
    private(set) var progress: FittingProgress?

    @ObservationIgnored private var loading: Task<Void, Never>?
    @ObservationIgnored private var fitting: Task<Void, Never>?
    @ObservationIgnored private var stopSignal = StopSignal()

    func open(_ url: URL) {
        load {
            let isScoped = url.startAccessingSecurityScopedResource()
            defer { if isScoped { url.stopAccessingSecurityScopedResource() } }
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

    /// Asks first if a model would be lost with the data.
    func askToRemoveData() {
        if result != nil || comparison != nil || draft.outcome != nil { isConfirmingRemoval = true } else { removeData() }
    }

    /// Clears the app only. The file on disk is not touched.
    func removeData() {
        loading?.cancel()
        isLoading = false
        file = nil
        forgetModel()
        step = .data
    }

    func setKind(_ kind: ColumnKind, of variable: Variable.ID) {
        file?.variables[variable].setKind(kind)
        draft.removeUnsuitable(file?.variables ?? [])
    }

    func fit() {
        guard let file, let specification = draft.specification(file.variables) else { return }
        let columns = file.variables.map(\.column)
        let signal = startFitting()
        fitting = Task {
            let outcome = await Task.detached(priority: .userInitiated) {
                Result { ModelResult(try FittedModel(specification, columns: columns, isCancelled: { signal.isSet })) }
            }.value
            guard !Task.isCancelled else { return }
            isFitting = false
            switch outcome {
            case .success(let fitted):
                result = fitted
                comparison = nil
                step = .results
            case .failure(let error): fitError = error.localizedDescription
            }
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
                let outcome = await Task.detached(priority: .userInitiated) {
                    Result { ModelResult(try FittedModel(specification, columns: columns, isCancelled: { signal.isSet })) }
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
            comparison = compared
            criterion = .aic
            result = nil
            step = .results
        }
    }

    /// Shows one model of the comparison, or the comparison again if nil.
    func open(_ compared: ModelResult?) { result = compared }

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
        isFitting = true
        fitError = nil
        return stopSignal
    }

    private func forgetModel() {
        stopFitting()
        fitError = nil
        draft = ModelDraft()
        result = nil
        comparison = nil
    }

    /// Reads off the main thread. A newer request replaces an unfinished one, and a
    /// failure leaves the data already on screen untouched.
    private func load(_ work: @escaping @Sendable () throws -> LoadedFile) {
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
                forgetModel()
                step = .data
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
    let name: String
    /// Nil for a text file, which holds a single table.
    let workbook: ExcelWorkbook?
    let sheet: ExcelWorkbook.Sheet?
    let rowCount: Int
    let missingCount: Int
    let warnings: [String]
    let rows: [DataRow]
    var variables: [Variable]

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
