import Foundation

/// A worksheet or text file understood as a table: the first non-empty row holds the names and
/// every row below it is one observation.
public struct DataTable: Sendable {
    public let name: String
    public var columns: [DataColumn]
    public let rowCount: Int
    /// Sheet-level points the user should know about.
    public let warnings: [String]

    public init(workbook: ExcelWorkbook, sheet: ExcelWorkbook.Sheet) throws {
        try self.init(name: sheet.name, grid: workbook.read(sheet))
    }

    public init(name: String, grid: ExcelWorkbook.Grid) throws {
        func isBlank(_ cell: Cell) -> Bool {
            if case .text(let s) = cell { return CellReading.trimmed(s).isEmpty }
            return cell == .empty
        }
        let rows = grid.rows.filter { !$0.allSatisfy(isBlank) }
        guard rows.count >= 2 else { throw ExcelError.emptySheet(name) }
        let header = rows[0], body = rows.dropFirst()
        var warnings = grid.notes

        let blankInside = {
            let filled = grid.rows.indices.filter { !grid.rows[$0].allSatisfy(isBlank) }
            return filled.last! - filled[0] + 1 - filled.count
        }()
        if blankInside > 0 { warnings.append("Skipped \(blankInside) blank \(blankInside == 1 ? "row" : "rows").") }
        if header.contains(where: { if case .number = $0 { true } else { false } }) {
            warnings.append("The first row contains numbers. It is used as the column names, so check that it is a header.")
        }
        if header.filter({ !isBlank($0) }).count == 1, rows.map(\.count).max()! > 1 {
            warnings.append("The first row has only one filled cell. If it is a title, delete it so the column names come first.")
        }
        if grid.hasMergedCells {
            warnings.append("The sheet has merged cells. Only the first cell of each merged block has a value.")
        }
        if grid.uncalculatedFormulas > 0 {
            warnings.append("Formulas without a saved result, read as missing: \(grid.uncalculatedFormulas). Open the file in Excel, save it, and load it again.")
        }

        var names = Set<String>(), columns: [DataColumn] = [], renamed: [String] = []
        // Reserve every original name first, so a generated one never displaces it.
        let titles = header.map { isBlank($0) ? "" : CellReading.label($0) ?? "" }
        let reserved = Set(titles)
        for j in 0..<rows.map(\.count).max()! {
            let cells = body.map { j < $0.count ? $0[j] : .empty }
            var title = j < titles.count ? titles[j] : ""
            if title.isEmpty {
                if cells.allSatisfy(isBlank) { continue }
                title = "Column \(j + 1)"
                renamed.append(title)
            }
            if names.contains(title) || (j >= titles.count || titles[j].isEmpty) && reserved.contains(title) {
                var n = 2
                while names.contains("\(title)_\(n)") || reserved.contains("\(title)_\(n)") { n += 1 }
                title = "\(title)_\(n)"
                renamed.append(title)
            }
            names.insert(title)
            columns.append(DataColumn(id: columns.count, name: title, cells: Array(cells)))
        }
        if !renamed.isEmpty {
            warnings.append("Blank or repeated column names were changed: \(renamed.joined(separator: ", ")).")
        }

        self.name = name
        self.columns = columns
        self.rowCount = body.count
        self.warnings = warnings
    }

    public subscript(name: String) -> DataColumn? { columns.first { $0.name == name } }
}
