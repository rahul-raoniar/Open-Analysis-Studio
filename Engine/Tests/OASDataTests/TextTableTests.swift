import Foundation
import Testing
@testable import OASData

@Suite struct TextTableTests {
    private func table(_ text: String) throws -> DataTable {
        try DataTable(name: "t", grid: TextTable.grid(Data(text.utf8)))
    }

    /// The same data saved both ways must be understood the same way.
    @Test(arguments: ["crashes", "speeds", "longley", "segments", "incidents", "sites", "intersections"])
    func matchesExcel(name: String) throws {
        let book = try workbook("\(name).xlsx")
        let excel = try DataTable(workbook: book, sheet: book.sheets[0])
        let text = try TextTable.read(contentsOf: dataFolder.appending(path: "\(name).csv"))
        #expect(text.rowCount == excel.rowCount)
        #expect(text.columns.map(\.name) == excel.columns.map(\.name))
        #expect(text.columns.map(\.kind) == excel.columns.map(\.kind))
        for (a, b) in zip(text.columns, excel.columns) {
            #expect(a.levels == b.levels)
            #expect(a.numbers == b.numbers)
            #expect(a.missingCount == b.missingCount)
        }
    }

    @Test func quotesAndLineEnds() throws {
        let t = try table("name,\"a, b\",n\r\n\"Smith, J\",\"say \"\"hi\"\"\",1\r\n\"two\nlines\", \"x\" ,\r\n")
        #expect(t.columns.map(\.name) == ["name", "a, b", "n"])
        #expect(t.columns[0].cells == [.text("Smith, J"), .text("two\nlines")])
        #expect(t.columns[1].cells == [.text("say \"hi\""), .text("x ")])
        #expect(t.columns[2].cells == [.number(1), .empty])
        #expect(try table("a,b\r1,2\r3,4").rowCount == 2)
        #expect(throws: TextTableError.openQuote(line: 3)) { try table("a,b\n1,2\n\"3,4\n5,6\n") }
    }

    @Test func separatorsAndDecimalCommas() throws {
        #expect(try table("a\tb\n1\t2,5\n3\t4").columns.count == 2)
        #expect(try table("sep=;\r\na;b\r\n1;2\r\n").columns.map(\.name) == ["a", "b"])
        let european = try table("speed;width\n80,5;3,250\n90;3,5\n70;3\n")
        #expect(european["speed"]!.numbers! == [80.5, 90, 70])
        #expect(european["width"]!.numbers! == [3.25, 3.5, 3])
        #expect(european.warnings.count == 1)
        // With decimal points present the comma could separate thousands, so it is not guessed at.
        #expect(try table("aadt;width\n12,000;3.5\n9,000;3.2\n8,000;3.1")["aadt"]!.kind == .categorical)
    }

    @Test func typesAndCodes() throws {
        let t = try table("site,when,ok,flow\n007,2024-02-29 14:30,TRUE,1.5e3\n012,1900-01-01,false,NA\n100,1900-03-01,TRUE,\n")
        #expect(t["site"]!.kind == .categorical)
        #expect(t["when"]!.kind == .date)
        #expect(t["when"]!.cells.compactMap(CellReading.label) == ["2024-02-29 14:30:00", "1900-01-01", "1900-03-01"])
        #expect(t["ok"]!.kind == .binary)
        #expect(t["flow"]!.numbers! == [1500, nil, nil])
        #expect(ExcelDate(iso: "2023-02-29") == nil && ExcelDate(iso: "03/01/2024") == nil)
    }

    @Test func encodingsAndProblems() throws {
        let latin = Data([0x61, 0x0A, 0xE9, 0x74, 0xE9, 0x0A, 0x62, 0x0A])
        #expect(try TextTable.grid(latin).rows[1] == [.text("été")])
        #expect(try TextTable.grid("a\nété\nb".data(using: .utf16)!).rows[1] == [.text("été")])
        #expect(try TextTable.grid(Data([0xEF, 0xBB, 0xBF]) + Data("a\n1".utf8)).rows[0] == [.text("a")])
        #expect(throws: TextTableError.notText) { try TextTable.grid(Data([0x50, 0x4B, 3, 4, 0, 0])) }
        #expect(throws: TextTableError.empty) { try table("a,b\n\n") }
        #expect(try table("a,b\n1,2,3\n").warnings.count >= 1)
    }
}
