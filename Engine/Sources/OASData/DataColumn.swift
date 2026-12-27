import Foundation

public enum ColumnKind: String, CaseIterable, Sendable, Codable {
    case numeric, binary, categorical, date, empty
}

/// Something about a column the user should look at. Hints never change the data.
public enum ColumnHint: Hashable, Sendable {
    /// The categories may have a natural order. The app only says so: the user sets
    /// the order when choosing an ordered model.
    case possiblyOrdered(reason: String)
    case looksLikeIdentifier
    case constant
    case numbersStoredAsText
    /// Mostly numbers with some text in between (or the reverse).
    case mixedNumbersAndText(numbers: Int, text: Int, examples: [String])
    case missingCodes([String])
    case errorCells(Int)
    /// For example "Fatal" and "fatal", which count as different categories.
    case similarLevels([String])

    public var message: String {
        switch self {
        case .possiblyOrdered(let reason):
            "Possibly ordered: \(reason). You set the order when you choose an ordered model."
        case .looksLikeIdentifier: "Looks like an ID, not a variable."
        case .constant: "Every row has the same value."
        case .numbersStoredAsText: "Numbers stored as text in Excel, read as numbers."
        case .mixedNumbersAndText(let numbers, let text, let examples):
            "Mixes numbers (\(numbers)) with text (\(text)), such as \(examples.joined(separator: ", "))."
        case .missingCodes(let codes):
            "Read as missing: \(codes.joined(separator: ", "))."
        case .errorCells(let count): "Excel error cells, read as missing: \(count)."
        case .similarLevels(let levels):
            "Differ only in capitals or spaces: \(levels.joined(separator: ", "))."
        }
    }
}

public struct DataColumn: Identifiable, Sendable {
    public let id: Int
    public let name: String
    public let cells: [Cell]

    public let detectedKind: ColumnKind
    /// Starts as `detectedKind`; the user can correct it.
    public private(set) var kind: ColumnKind
    /// The kinds this column's contents allow.
    public let allowedKinds: [ColumnKind]
    public let hints: [ColumnHint]

    public let missingCount: Int
    /// Distinct non-missing values as text. Numbers sort by size and text
    /// alphabetically. This is a listing order, not a claim that categories are ordered.
    public let levels: [String]
    private let levelIndex: [String: Int]

    public init(id: Int, name: String, cells: [Cell]) {
        self.id = id
        self.name = name
        self.cells = cells
        let analysis = ColumnAnalysis(name: name, cells: cells)
        detectedKind = analysis.kind
        kind = analysis.kind
        allowedKinds = analysis.allowedKinds
        hints = analysis.hints
        missingCount = analysis.missingCount
        levels = analysis.levels
        levelIndex = Dictionary(uniqueKeysWithValues: analysis.levels.enumerated().map { ($1, $0) })
    }

    /// Returns false, changing nothing, if the contents do not allow `newKind`.
    @discardableResult
    public mutating func setKind(_ newKind: ColumnKind) -> Bool {
        guard allowedKinds.contains(newKind) else { return false }
        kind = newKind
        return true
    }

    /// The cell as the user would recognise it, including missing codes and errors.
    public func text(row: Int) -> String {
        switch cells[row] {
        case .text(let s), .error(let s): s
        case let cell: CellReading.label(cell) ?? ""
        }
    }

    public func isMissing(row: Int) -> Bool { CellReading.isMissing(cells[row]) }

    /// One value per row, nil where missing; nil altogether if not a numeric column.
    public var numbers: [Double?]? {
        guard allowedKinds.contains(.numeric) else { return nil }
        return cells.map(CellReading.number)
    }

    /// One index into `levels` per row, nil where missing.
    public var levelIndices: [Int?] {
        cells.map { CellReading.label($0).flatMap { levelIndex[$0] } }
    }
}

/// How a single cell is understood, in one place so every view of the data agrees.
enum CellReading {
    /// Text that means "no value". "None" is not here: in crash data it is usually a
    /// real category (no injury).
    static let missingCodes: Set<String> = ["NA", "N/A", "#N/A", "NAN", "."]

    static func trimmed(_ s: String) -> String { s.trimmingCharacters(in: .whitespacesAndNewlines) }

    static func isMissingCode(_ s: String) -> Bool { missingCodes.contains(trimmed(s).uppercased()) }

    static func isMissing(_ cell: Cell) -> Bool { label(cell) == nil }

    /// The cell as a category name; nil if missing.
    static func label(_ cell: Cell) -> String? {
        switch cell {
        case .empty, .error: return nil
        case .number(let x): return label(x)
        case .bool(let b): return b ? "TRUE" : "FALSE"
        case .date(let d): return d.description
        case .text(let s):
            let t = trimmed(s)
            return t.isEmpty || isMissingCode(t) ? nil : t
        }
    }

    static func label(_ x: Double) -> String {
        x == x.rounded() && abs(x) < 1e15 ? String(Int64(x)) : String(x)
    }

    static func number(_ cell: Cell) -> Double? {
        switch cell {
        case .number(let x): x
        case .bool(let b): b ? 1 : 0
        case .text(let s): number(trimmed(s))
        default: nil
        }
    }

    /// Plain decimal notation only. "007" stays text because it is a code, and
    /// "1,234" does too because the comma means different things in different countries.
    static func number(_ s: String) -> Double? {
        var rest = s.utf8[...]
        func skipDigits() -> Int {
            let digits = rest.prefix { $0 >= 48 && $0 <= 57 }.count
            rest = rest.dropFirst(digits)
            return digits
        }
        func skip(_ characters: String) -> Bool {
            guard let first = rest.first, characters.utf8.contains(first) else { return false }
            rest = rest.dropFirst()
            return true
        }
        _ = skip("+-")
        let startsWithZero = rest.first == 48
        let whole = skipDigits()
        guard !(startsWithZero && whole > 1) else { return nil }
        let fraction = skip(".") ? skipDigits() : 0
        guard whole + fraction > 0 else { return nil }
        if skip("eE") {
            _ = skip("+-")
            guard skipDigits() > 0 else { return nil }
        }
        guard rest.isEmpty, let x = Double(s), x.isFinite else { return nil }
        return x
    }
}
