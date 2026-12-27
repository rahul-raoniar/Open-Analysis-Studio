import Foundation

/// A table of results to save. Numbers keep every digit.
public struct ExportTable: Sendable, Equatable {
    public enum Value: Sendable, Equatable {
        case text(String), number(Double)
    }

    public let title: String
    public let headers: [String]
    public let rows: [[Value]]
    /// Printed below the table.
    public let notes: [String]

    public init(title: String, headers: [String], rows: [[Value]], notes: [String] = []) {
        self.title = title
        self.headers = headers
        self.rows = rows
        self.notes = notes
    }
}

public enum TableExport {
    /// One text file with the tables below each other, for programs that read RFC 4180 files. The mark at the start tells Excel that it is UTF-8.
    /// Without titles a single table is a data file, with the names of the columns in the first row.
    public static func csv(_ tables: [ExportTable], hasTitles: Bool = true) -> Data {
        func field(_ text: String) -> String {
            text.contains { ",\"\n\r\r\n".contains($0) } ? "\"" + text.replacingOccurrences(of: "\"", with: "\"\"") + "\"" : text
        }
        let blocks = tables.map { table in
            let rows = (hasTitles ? [[table.title]] : []) + [table.headers] + table.rows.map { row in
                row.map { value in
                    switch value {
                    case .text(let text): text
                    case .number(let x): text(x)
                    }
                }
            } + table.notes.map { [$0] }
            return rows.map { $0.map(field).joined(separator: ",") + "\r\n" }.joined()
        }
        return Data(("\u{FEFF}" + blocks.joined(separator: "\r\n")).utf8)
    }

    /// An .xlsx workbook (ECMA-376 SpreadsheetML) with a sheet for each table.
    public static func excel(_ tables: [ExportTable]) -> Data {
        let start = "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n"
        let main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
        let relations = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
        let package = "http://schemas.openxmlformats.org/package/2006/"
        let names = sheetNames(tables.map(\.title))
        let numbers = Array(1...max(1, tables.count))
        var files: [(path: String, text: String)] = [
            ("[Content_Types].xml", """
            <Types xmlns="\(package)content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>\
            <Default Extension="xml" ContentType="application/xml"/>\
            <Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>\
            <Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>\
            \(numbers.map { "<Override PartName=\"/xl/worksheets/sheet\($0).xml\" ContentType=\"application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml\"/>" }.joined())</Types>
            """),
            ("_rels/.rels", """
            <Relationships xmlns="\(package)relationships"><Relationship Id="rId1" Type="\(relations)/officeDocument" Target="xl/workbook.xml"/></Relationships>
            """),
            ("xl/workbook.xml", """
            <workbook xmlns="\(main)" xmlns:r="\(relations)"><sheets>\
            \(zip(numbers, names).map { "<sheet name=\"\(escape($1))\" sheetId=\"\($0)\" r:id=\"rId\($0)\"/>" }.joined())</sheets></workbook>
            """),
            ("xl/_rels/workbook.xml.rels", """
            <Relationships xmlns="\(package)relationships">\
            \(numbers.map { "<Relationship Id=\"rId\($0)\" Type=\"\(relations)/worksheet\" Target=\"worksheets/sheet\($0).xml\"/>" }.joined())\
            <Relationship Id="rId\(numbers.count + 1)" Type="\(relations)/styles" Target="styles.xml"/></Relationships>
            """),
            // Style 1 is bold, for the title and the headers.
            ("xl/styles.xml", """
            <styleSheet xmlns="\(main)"><fonts count="2"><font><sz val="12"/><name val="Calibri"/></font><font><b/><sz val="12"/><name val="Calibri"/></font></fonts>\
            <fills count="2"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill></fills>\
            <borders count="1"><border/></borders><cellStyleXfs count="1"><xf/></cellStyleXfs>\
            <cellXfs count="2"><xf xfId="0"/><xf fontId="1" xfId="0" applyFont="1"/></cellXfs>\
            <cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles></styleSheet>
            """),
        ]
        for (number, table) in zip(numbers, tables) {
            let blank: [[ExportTable.Value]] = table.notes.isEmpty ? [] : [[]]
            let rows = [table.headers.map(ExportTable.Value.text)] + table.rows + blank + table.notes.map { [.text($0)] }
            let widths = table.headers.indices.map { j in
                rows.prefix(1 + table.rows.count).reduce(10) { (widest: Int, row: [ExportTable.Value]) -> Int in
                    guard j < row.count, case .text(let text) = row[j] else { return widest }
                    return min(60, max(widest, text.count + 2))
                }
            }
            let columns = widths.enumerated().map { "<col min=\"\($0 + 1)\" max=\"\($0 + 1)\" width=\"\($1)\" customWidth=\"1\"/>" }.joined()
            let cells = rows.indices.map { i in
                "<row r=\"\(i + 1)\">" + rows[i].indices.map { cell(rows[i][$0], column: $0, row: i) }.joined() + "</row>"
            }.joined()
            files.append(("xl/worksheets/sheet\(number).xml",
                          "<worksheet xmlns=\"\(main)\">\(columns.isEmpty ? "" : "<cols>\(columns)</cols>")<sheetData>\(cells)</sheetData></worksheet>"))
        }
        return archive(of: files.map { ($0.path, Data((start + $0.text).utf8)) })
    }

    /// Every digit, and no decimals for a whole number. Nothing for a missing value.
    static func text(_ x: Double) -> String {
        !x.isFinite ? "" : x == x.rounded() && abs(x) < 1e15 ? String(Int(x)) : "\(x)"
    }

    /// The first row is bold.
    private static func cell(_ value: ExportTable.Value, column: Int, row: Int) -> String {
        let place = "r=\"\(columnName(column))\(row + 1)\"" + (row == 0 ? " s=\"1\"" : "")
        switch value {
        case .text(let text): return text.isEmpty ? "" : "<c \(place) t=\"inlineStr\"><is><t xml:space=\"preserve\">\(escape(text))</t></is></c>"
        case .number(let x): return x.isFinite ? "<c \(place)><v>\(text(x))</v></c>" : ""
        }
    }

    /// Excel allows 31 characters, not all of them, and no name twice in any case.
    static func sheetNames(_ titles: [String]) -> [String] {
        var used: Set<String> = []
        return titles.map { title in
            let allowed = String(title.map { "[]:*?/\\".contains($0) || $0.isNewline ? " " : $0 })
                .trimmingCharacters(in: CharacterSet(charactersIn: "' "))
            // Excel counts in UTF-16 units.
            func shortened(_ limit: Int) -> String {
                var text = allowed.isEmpty ? "Table" : allowed
                while text.utf16.count > limit { text.removeLast() }
                return text
            }
            var name = shortened(31), number = 2
            while !used.insert(name.lowercased()).inserted {
                name = shortened(26) + " (\(number))"
                number += 1
            }
            return name
        }
    }

    static func columnName(_ index: Int) -> String {
        var name = "", rest = index + 1
        while rest > 0 {
            name = String(UnicodeScalar(UInt8(65 + (rest - 1) % 26))) + name
            rest = (rest - 1) / 26
        }
        return name
    }

    /// XML 1.0 has no way to write most control characters, so they are left out.
    static func escape(_ text: String) -> String {
        var result = ""
        for scalar in text.unicodeScalars {
            switch scalar {
            case "&": result += "&amp;"
            case "<": result += "&lt;"
            case ">": result += "&gt;"
            case "\"": result += "&quot;"
            case "\t", "\n", "\r": result += "&#\(scalar.value);"
            case _ where scalar.value < 32 || scalar.value == 0xFFFE || scalar.value == 0xFFFF: break
            default: result.unicodeScalars.append(scalar)
            }
        }
        return result
    }

    /// A ZIP archive without compression.
    static func archive(of files: [(path: String, data: Data)]) -> Data {
        func bytes(_ values: [(UInt32, Int)]) -> Data {
            Data(values.flatMap { value, count in (0..<count).map { UInt8(truncatingIfNeeded: value >> (8 * UInt32($0))) } })
        }
        var archive = Data(), directory = Data()
        for (path, data) in files {
            let name = Data(path.utf8), offset = UInt32(archive.count), size = UInt32(data.count)
            // Version 2.0, UTF-8 names, stored, and 1 January 1980, the earliest date there is.
            let shared = bytes([(20, 2), (0x0800, 2), (0, 2), (0, 2), (0x21, 2), (checksum(data), 4), (size, 4), (size, 4), (UInt32(name.count), 2), (0, 2)])
            archive += bytes([(0x04034B50, 4)]) + shared + name + data
            directory += bytes([(0x02014B50, 4), (20, 2)]) + shared + bytes([(0, 2), (0, 2), (0, 2), (0, 4), (offset, 4)]) + name
        }
        let end = bytes([(0x06054B50, 4), (0, 2), (0, 2), (UInt32(files.count), 2), (UInt32(files.count), 2),
                         (UInt32(directory.count), 4), (UInt32(archive.count), 4), (0, 2)])
        return archive + directory + end
    }

    private static let checksumTable: [UInt32] = (0..<256).map { i in
        (0..<8).reduce(UInt32(i)) { c, _ in c & 1 == 1 ? 0xEDB88320 ^ (c >> 1) : c >> 1 }
    }

    static func checksum(_ data: Data) -> UInt32 {
        ~data.reduce(~0) { checksumTable[Int(($0 ^ UInt32($1)) & 0xFF)] ^ ($0 >> 8) }
    }
}
