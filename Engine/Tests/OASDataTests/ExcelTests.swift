import Foundation
import Testing
@testable import OASData

let dataFolder = URL(fileURLWithPath: #filePath)
    .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
    .deletingLastPathComponent().appending(path: "Validation/data")

func workbook(_ name: String) throws -> ExcelWorkbook {
    try ExcelWorkbook(contentsOf: dataFolder.appending(path: name))
}

@Suite struct ExcelTests {
    @Test func cleanSheet() throws {
        let book = try workbook("crashes.xlsx")
        let table = try DataTable(workbook: book, sheet: book.sheets[0])
        #expect(table.rowCount == 600)
        #expect(table.warnings.isEmpty)
        let kinds = Dictionary(uniqueKeysWithValues: table.columns.map { ($0.name, $0.kind) })
        #expect(kinds == [
            "crash_id": .numeric, "crash_date": .date, "speed_limit": .numeric, "aadt": .numeric,
            "lane_width": .numeric, "lighting": .categorical, "helmet": .binary, "vehicles": .numeric,
            "road_rating": .numeric, "injury": .binary, "severity": .categorical,
        ])
        func isPossiblyOrdered(_ name: String) -> Bool {
            table[name]!.hints.contains { if case .possiblyOrdered = $0 { true } else { false } }
        }
        #expect(isPossiblyOrdered("severity"))
        #expect(isPossiblyOrdered("road_rating"))
        #expect(!isPossiblyOrdered("lighting"))
        #expect(!isPossiblyOrdered("speed_limit"))
        #expect(table["crash_id"]!.hints == [.looksLikeIdentifier])
        #expect(table["aadt"]!.hints == [.missingCodes(["NA"])])
    }

    @Test func messySheet() throws {
        let book = try workbook("messy.xlsx")
        #expect(book.sheets.map(\.name) == ["Messy & odd", "Lookup", "Blank"])
        #expect(book.sheets.map(\.isHidden) == [false, true, false])
        let table = try DataTable(workbook: book, sheet: book.sheets[0])
        #expect(table.rowCount == 4)
        #expect(table.columns.map(\.name)
                == ["site code", "flow", "flow_2", "Column 4", "status", "when", "mixed", "calc", "ok"])

        #expect(table["site code"]!.kind == .categorical)  // leading zeros are codes
        #expect(table["flow"]!.kind == .numeric)
        #expect(table["flow"]!.numbers! == [12.5, 13, 1000, nil])
        #expect(table["flow"]!.hints.contains(.numbersStoredAsText))
        #expect(table["flow"]!.hints.contains(.missingCodes(["N/A"])))
        #expect(table["Column 4"]!.cells.last == .text("\u{e9}t\u{e9} \u{9053}\u{8def}"))
        // Rich text joined, spaces trimmed, capitals reported but not merged.
        #expect(Set(table["status"]!.levels) == ["Fatal", "fatal", "Minor"])
        #expect(table["status"]!.hints.contains(.similarLevels(["Fatal", "fatal"])))
        #expect(table["when"]!.kind == .date)
        // 1 January and 1 March 1900 fall on either side of Excel's phantom leap day.
        #expect(table["when"]!.cells.compactMap(CellReading.label)
                == ["2024-02-29 14:30:00", "1900-01-01", "1900-03-01", "2024-12-31"])
        #expect(table["mixed"]!.missingCount == 1)
        #expect(table["mixed"]!.hints.contains(.errorCells(1)))
        #expect(table["mixed"]!.hints.contains(
            .mixedNumbersAndText(numbers: 2, text: 1, examples: ["“unknown”"])))
        #expect(table["calc"]!.kind == .empty)
        #expect(table["ok"]!.kind == .binary)
        #expect(table["ok"]!.numbers! == [1, 0, 1, nil])

        let warnings = table.warnings.joined(separator: "\n")
        #expect(warnings.contains("1 blank row."))
        #expect(warnings.contains("missing: 4"))
        #expect(warnings.contains("merged cells"))
        #expect(warnings.contains("Column 4, flow_2") || warnings.contains("flow_2, Column 4"))
    }

    @Test func unusualButLegalXML() throws {
        let book = try workbook("unusual.xlsx")
        let table = try DataTable(workbook: book, sheet: book.sheets[0])
        #expect(table["day"]!.cells.compactMap(CellReading.label) == ["1904-01-01", "2024-02-29"])
        #expect(table["lag"]!.numbers! == [2.5, 4])  // "days" in quotes is not a date format
    }

    @Test func badFilesGiveClearErrors() throws {
        #expect(throws: ExcelError.notAnExcelFile) { try ExcelWorkbook(data: Data("a,b\n1,2".utf8)) }
        #expect(throws: ExcelError.notAnExcelFile) { try ExcelWorkbook(data: Data()) }
        #expect(throws: ExcelError.oldOrProtected) {
            try ExcelWorkbook(data: Data([0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1]))
        }
        let book = try workbook("messy.xlsx")
        #expect(throws: ExcelError.emptySheet("Blank")) {
            try DataTable(workbook: book, sheet: book.sheets[2])
        }
    }

    /// Damaged files must fail with an error, never crash or load wrong data.
    @Test(arguments: ["messy.xlsx", "unusual.xlsx"]) func corruptedFilesNeverCrash(name: String) throws {
        let original = try Data(contentsOf: dataFolder.appending(path: name))
        for cut in stride(from: 0, to: original.count, by: 97) {
            #expect(throws: (any Error).self) { try ExcelWorkbook(data: original.prefix(cut)) }
        }
        for position in stride(from: 0, to: original.count, by: 13) {
            var damaged = original
            damaged[position] ^= 0xFF
            if let book = try? ExcelWorkbook(data: damaged) {
                for sheet in book.sheets { _ = try? DataTable(workbook: book, sheet: sheet) }
            }
        }
    }
}

@Suite struct ColumnTests {
    private func column(_ texts: String...) -> DataColumn {
        DataColumn(id: 0, name: "x", cells: texts.map { $0.isEmpty ? .empty : .text($0) })
    }
    private func isPossiblyOrdered(_ c: DataColumn) -> Bool {
        c.hints.contains { if case .possiblyOrdered = $0 { true } else { false } }
    }

    @Test func numberParsingIsStrict() {
        for (text, value) in ["12": 12, "-0.5": -0.5, ".5": 0.5, "3.": 3, "1E-3": 0.001, "+7": 7] {
            #expect(CellReading.number(text) == value)
        }
        for text in ["007", "1,234", "0x1F", "inf", "nan", "5%", "1 2", "", "-", "12a", "1e999"] {
            #expect(CellReading.number(text) == nil, "\(text) was read as a number")
        }
    }

    @Test func everyDateMatchesTheSystemCalendar() {
        let format = Date.ISO8601FormatStyle().year().month().day()
        for serial in stride(from: 61, through: 80_000, by: 1) {
            let date = Date(timeIntervalSince1970: Double(serial - 25_569) * 86_400)
            #expect(ExcelDate(serial: Double(serial)).description == date.formatted(format))
        }
    }

    @Test func noneIsACategoryNotMissing() {
        #expect(column("None", "Minor", "None").missingCount == 0)
    }

    @Test func orderedScalesAreOnlyHinted() {
        #expect(isPossiblyOrdered(column("K", "A", "B", "C", "O")))
        #expect(isPossiblyOrdered(column("1 - PDO", "2 - Minor", "3 - Fatal")))
        #expect(isPossiblyOrdered(column("Agree", "Neutral", "Strongly disagree")))
        #expect(!isPossiblyOrdered(column("Car", "Bus", "Train")))
        #expect(column("Low", "Medium", "High").kind == .categorical)
    }

    @Test func kindCanBeCorrectedOnlyWhereItMakesSense() {
        var coded = DataColumn(id: 0, name: "x", cells: [1, 2, 3, 10].map(Cell.number))
        let toCategorical = coded.setKind(.categorical)
        #expect(toCategorical)
        #expect(coded.levels == ["1", "2", "3", "10"])
        #expect(coded.levelIndices == [0, 1, 2, 3])
        let toBinary = coded.setKind(.binary)
        #expect(!toBinary)
        #expect(coded.kind == .categorical)
        var words = column("Car", "Bus", "Train")
        let toNumeric = words.setKind(.numeric)
        #expect(!toNumeric)
        #expect(words.numbers == nil)
    }

    @Test func constantAndEmptyColumns() {
        #expect(column("a", "a", "").hints.contains(.constant))
        #expect(column("", "NA").kind == .empty)
    }
}
