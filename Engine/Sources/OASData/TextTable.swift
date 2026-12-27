import Foundation

/// A .csv or other delimited text file (RFC 4180), separated by commas, semicolons or tabs.
public enum TextTable {
    public static func read(contentsOf url: URL) throws -> DataTable {
        try read(Data(contentsOf: url), name: url.deletingPathExtension().lastPathComponent)
    }

    /// The contents of a file.
    public static func read(_ data: Data, name: String) throws -> DataTable {
        try DataTable(name: name, grid: grid(data))
    }

    /// Text files hold no types, so numbers, true/false and ISO dates are recognised here.
    static func grid(_ data: Data) throws -> ExcelWorkbook.Grid {
        var bytes = try utf8(data), grid = ExcelWorkbook.Grid(), separator: UInt8?
        // Excel understands, and some programs write, a first line such as "sep=;".
        if bytes.starts(with: "sep=".utf8), bytes.count > 5, [10, 13].contains(bytes[5]) {
            separator = bytes[4]
            bytes.removeFirst(bytes[5] == 13 && bytes.count > 6 && bytes[6] == 10 ? 7 : 6)
        }
        let split = separator ?? detectSeparator(bytes)
        let fields = try records(bytes, separator: split)
        let filled = fields.filter { $0.contains { !CellReading.trimmed($0).isEmpty } }
        guard filled.count >= 2 else { throw TextTableError.empty }

        // Where semicolons separate the fields, "3,141" can be a decimal number.
        var commaDecimals = false
        if split == UInt8(ascii: ";") {
            let cells = filled.dropFirst().joined().lazy.map(CellReading.trimmed)
            commaDecimals = cells.contains { $0.wholeMatch(of: /[+-]?\d*,\d+/) != nil }
                && !cells.contains { $0.wholeMatch(of: /[+-]?\d*\.\d+/) != nil }
        }
        if commaDecimals { grid.notes.append("Read a comma inside a number as the decimal sign, so 1,5 is one and a half.") }
        let width = filled[0].count, longer = filled.dropFirst().count { $0.dropFirst(width).contains { !$0.isEmpty } }
        if longer > 0 {
            grid.notes.append("\(longer) \(longer == 1 ? "row has" : "rows have") more values than there are column names. Text that contains the separator must be in quotation marks.")
        }
        grid.rows = fields.enumerated().map { i, row in
            // Names stay as written, except that a number still counts as a sign of a missing header.
            row.map { cell($0, commaDecimals: commaDecimals && i > 0) }
        }
        return grid
    }

    private static func utf8(_ data: Data) throws -> [UInt8] {
        if data.starts(with: [0xEF, 0xBB, 0xBF]) { return [UInt8](data.dropFirst(3)) }
        if data.starts(with: [0xFF, 0xFE]) || data.starts(with: [0xFE, 0xFF]) {
            guard let text = String(data: data, encoding: .utf16) else { throw TextTableError.notText }
            return [UInt8](text.utf8)
        }
        if data.contains(0) { throw TextTableError.notText }
        if String(validating: data, as: UTF8.self) != nil { return [UInt8](data) }
        // Older Windows programs save Western European text this way.
        guard let text = String(data: data, encoding: .windowsCP1252) else { throw TextTableError.notText }
        return [UInt8](text.utf8)
    }

    /// The separator that occurs most often in the header, outside quotation marks.
    private static func detectSeparator(_ bytes: [UInt8]) -> UInt8 {
        var counts: [UInt8: Int] = [:], isQuoted = false, hasContent = false
        for b in bytes {
            if b == quote { isQuoted.toggle() }
            if isQuoted { continue }
            if b == 10 || b == 13 {
                if hasContent { break }
                continue
            }
            hasContent = true
            counts[b, default: 0] += 1
        }
        let options = [UInt8(ascii: ","), UInt8(ascii: ";"), 9]
        return options.max { counts[$0, default: 0] < counts[$1, default: 0] }.flatMap { counts[$0] == nil ? nil : $0 } ?? options[0]
    }

    private static let quote = UInt8(ascii: "\"")

    private static func records(_ bytes: [UInt8], separator: UInt8) throws -> [[String]] {
        var rows: [[String]] = [], row: [String] = [], field: [UInt8] = []
        var isQuoted = false, line = 1, openedAt = 0, i = 0
        func endField() {
            row.append(String(decoding: field, as: UTF8.self))
            field.removeAll(keepingCapacity: true)
        }
        while i < bytes.count {
            let b = bytes[i]
            if b == 10 || b == 13 && !(i + 1 < bytes.count && bytes[i + 1] == 10) { line += 1 }
            if isQuoted {
                if b != quote {
                    field.append(b)
                } else if i + 1 < bytes.count, bytes[i + 1] == quote {
                    field.append(quote)
                    i += 1
                } else {
                    isQuoted = false
                }
            } else if b == quote, field.allSatisfy({ $0 == 32 }) {
                field.removeAll(keepingCapacity: true)
                isQuoted = true
                openedAt = line
            } else if b == separator {
                endField()
            } else if b == 10 || b == 13 {
                if b == 13, i + 1 < bytes.count, bytes[i + 1] == 10 { i += 1; line += 1 }
                endField()
                rows.append(row)
                row = []
            } else {
                field.append(b)
            }
            i += 1
        }
        if isQuoted { throw TextTableError.openQuote(line: openedAt) }
        if !field.isEmpty || !row.isEmpty {
            endField()
            rows.append(row)
        }
        return rows
    }

    private static func cell(_ field: String, commaDecimals: Bool) -> Cell {
        let text = CellReading.trimmed(field)
        if text.isEmpty { return .empty }
        if commaDecimals, text.wholeMatch(of: /[+-]?\d*,\d+/) != nil,
           let x = CellReading.number(text.replacing(",", with: ".")) { return .number(x) }
        if let x = CellReading.number(text) { return .number(x) }
        switch text.lowercased() {
        case "true": return .bool(true)
        case "false": return .bool(false)
        default: return ExcelDate(iso: text).map(Cell.date) ?? .text(field)
        }
    }
}

public enum TextTableError: LocalizedError, Equatable {
    case notText
    case empty
    case openQuote(line: Int)

    public var errorDescription: String? {
        switch self {
        case .notText: "This file does not hold plain text, so it is not a CSV file."
        case .empty: "The file has no data below its header row."
        case .openQuote(let line): "A quotation mark opened on line \(line) is never closed. Fix that line and open the file again."
        }
    }
}

extension ExcelDate {
    /// Reads "2024-03-01", "2024-03-01 14:30" or "2024-03-01T14:30:00". Other forms, such as
    /// 03/01/2024, differ between countries and are left as text.
    init?(iso text: String) {
        // Checked by hand because this runs on every text value, where a pattern is slow.
        let bytes = Array(text.utf8), form = Array("0000-00-00 00:00:00".utf8), digit = UInt8(ascii: "0")...UInt8(ascii: "9")
        guard [10, 16, 19].contains(bytes.count), zip(bytes, form).allSatisfy({ byte, expected in
            expected == UInt8(ascii: "0") ? digit.contains(byte)
                : byte == expected || expected == UInt8(ascii: " ") && byte == UInt8(ascii: "T")
        }) else { return nil }
        func number(_ from: Int, _ count: Int = 2) -> Int {
            from >= bytes.count ? 0 : bytes[from..<(from + count)].reduce(0) { $0 * 10 + Int($1 - digit.lowerBound) }
        }
        let year = number(0, 4), month = number(5), day = number(8)
        let hour = number(11), minute = number(14), second = number(17)
        guard (1...12).contains(month), hour < 24, minute < 60, second < 60, year >= 1900 else { return nil }
        // Days since 1 March 1600, with years that start in March.
        let y = year - (month <= 2 ? 1 : 0) - 1600, shifted = (month + 9) % 12
        var serial = 365 * y + y / 4 - y / 100 + y / 400 + (153 * shifted + 2) / 5 + day - 1 - 109_511
        if serial <= 60 { serial -= 1 }  // Excel's calendar has a 29 February 1900
        let date = ExcelDate(serial: Double(serial) + Double(hour * 3600 + minute * 60 + second) / 86_400)
        // Rejects days that do not exist, such as 30 February.
        guard serial > 0, date.description.hasPrefix(text.prefix(10)) else { return nil }
        self = date
    }
}
