import Foundation
import Testing
@testable import OASData

struct TableExportTests {
    private let table = ExportTable(title: "Coefficients", headers: ["Variable", "Coefficient", "p-value"], rows: [
        [.text("a, \"b\" & <c>"), .number(0.1 + 0.2), .number(1e-300)],
        [.text("Überholen"), .number(-12345678.9), .number(.nan)],
    ], notes: ["A note"])

    @Test func excelReadsBack() throws {
        let workbook = try ExcelWorkbook(data: TableExport.excel([table, ExportTable(title: "coefficients", headers: ["x"], rows: [[.number(3)]])]))
        #expect(workbook.sheets.map(\.name) == ["Coefficients", "coefficients (2)"])
        let rows = try workbook.read(workbook.sheets[0]).rows
        #expect(rows[0] == [.text("Variable"), .text("Coefficient"), .text("p-value")])
        #expect(rows[1] == [.text("a, \"b\" & <c>"), .number(0.1 + 0.2), .number(1e-300)])
        #expect(rows[2].prefix(2) == [.text("Überholen"), .number(-12345678.9)])
        #expect(rows[4].first == .text("A note"))
    }

    @Test func csvQuotesAndKeepsDigits() {
        let text = String(decoding: TableExport.csv([table]), as: UTF8.self)
        #expect(text == "\u{FEFF}Coefficients\r\nVariable,Coefficient,p-value\r\n\"a, \"\"b\"\" & <c>\",0.30000000000000004,1e-300\r\nÜberholen,-12345678.9,\r\nA note\r\n")
    }

    @Test func numbersKeepEveryDigit() {
        #expect([200, -3, 0.1, 1e16, 1e-7, .infinity].map(TableExport.text) == ["200", "-3", "0.1", "1e+16", "1e-07", ""])
    }

    @Test func sheetNamesAreAllowed() {
        let long = String(repeating: "x", count: 40)
        let names = TableExport.sheetNames(["a/b:c", long, long, "'q'", ""])
        #expect(names == ["a b c", String(repeating: "x", count: 31), String(repeating: "x", count: 26) + " (2)", "q", "Table"])
    }

    @Test func columnsAndChecksum() {
        #expect([0, 25, 26, 701, 702].map(TableExport.columnName) == ["A", "Z", "AA", "ZZ", "AAA"])
        #expect(TableExport.checksum(Data("123456789".utf8)) == 0xCBF43926)
    }
}
