import Foundation
#if canImport(FoundationXML)
import FoundationXML
#endif

/// An .xlsx file (ECMA-376 SpreadsheetML), read without Excel.
public struct ExcelWorkbook: Sendable {
    public struct Sheet: Hashable, Sendable {
        public let name: String
        public let isHidden: Bool
        let path: String
    }

    /// The raw contents of one worksheet.
    public struct Grid: Sendable {
        public internal(set) var rows: [[Cell]] = []
        public internal(set) var hasMergedCells = false
        /// Formulas saved without a result, by software that cannot calculate them.
        public internal(set) var uncalculatedFormulas = 0
        /// Other points about how the file was read.
        public internal(set) var notes: [String] = []
    }

    /// Worksheets in tab order. Chart sheets are left out.
    public let sheets: [Sheet]
    private let archive: ZipArchive
    private let sharedStrings: [String]
    private let dateStyles: [Bool]
    private let uses1904Dates: Bool

    public init(contentsOf url: URL) throws {
        try self.init(data: Data(contentsOf: url))
    }

    public init(data: Data) throws {
        // Encrypted .xlsx and old .xls files share this container signature.
        if data.starts(with: [0xD0, 0xCF, 0x11, 0xE0]) { throw ExcelError.oldOrProtected }
        let archive = try ZipArchive(data)
        self.archive = archive

        // The package names its main part; "xl/workbook.xml" is only a convention.
        let root = try Self.relationships(in: archive, at: "_rels/.rels", base: "")
        guard let workbookPath = root.values.first(where: { $0.type.hasSuffix("/officeDocument") })?.path,
              archive.contains(workbookPath) else { throw ExcelError.notAnExcelFile }
        let directory = workbookPath.split(separator: "/").dropLast().joined(separator: "/")
        let file = workbookPath.split(separator: "/").last ?? ""
        let links = try Self.relationships(
            in: archive, at: (directory.isEmpty ? "" : directory + "/") + "_rels/\(file).rels", base: directory)

        let workbook = try WorkbookParser.parse(archive.read(workbookPath), part: "the workbook")
        uses1904Dates = workbook.uses1904Dates
        sheets = workbook.sheets.compactMap { sheet in
            guard let link = links[sheet.relationship], link.type.hasSuffix("/worksheet") else { return nil }
            return Sheet(name: sheet.name, isHidden: sheet.isHidden, path: link.path)
        }
        guard !sheets.isEmpty else { throw ExcelError.damaged("it contains no worksheets") }

        func part(_ type: String) throws -> Data? {
            guard let path = links.values.first(where: { $0.type.hasSuffix(type) })?.path,
                  archive.contains(path) else { return nil }
            return try archive.read(path)
        }
        sharedStrings = try part("/sharedStrings").map {
            try SharedStringsParser.parse($0, part: "the text table").strings
        } ?? []
        dateStyles = try part("/styles").map {
            try StylesParser.parse($0, part: "the style table").dateStyles
        } ?? []
    }

    public func read(_ sheet: Sheet) throws -> Grid {
        guard sheets.contains(sheet) else { throw ExcelError.noSuchSheet(sheet.name) }
        let parser = SheetParser()
        parser.sharedStrings = sharedStrings
        parser.dateStyles = dateStyles
        parser.dateOffset = uses1904Dates ? 1462 : 0
        try parser.run(archive.read(sheet.path), part: "worksheet “\(sheet.name)”")
        return parser.grid
    }

    private static func relationships(
        in archive: ZipArchive, at path: String, base: String
    ) throws -> [String: (type: String, path: String)] {
        guard archive.contains(path) else { throw ExcelError.notAnExcelFile }
        let parser = try RelationshipsParser.parse(archive.read(path), part: "the package index")
        return parser.links.mapValues { ($0.type, resolve($0.target, from: base)) }
    }

    private static func resolve(_ target: String, from base: String) -> String {
        var parts = target.hasPrefix("/") ? [] : base.split(separator: "/").map(String.init)
        for piece in target.split(separator: "/") {
            switch piece {
            case ".": continue
            case "..": _ = parts.popLast()
            default: parts.append(String(piece))
            }
        }
        return parts.joined(separator: "/")
    }
}

// MARK: - XML parts

private class PartParser: NSObject, XMLParserDelegate {
    fileprivate var text = ""

    override required init() { super.init() }

    static func parse(_ data: Data, part: String) throws -> Self {
        let parser = Self()
        try parser.run(data, part: part)
        return parser
    }

    func run(_ data: Data, part: String) throws {
        let xml = XMLParser(data: data)
        xml.shouldProcessNamespaces = true  // some programs write <x:row> instead of <row>
        xml.shouldResolveExternalEntities = false
        xml.delegate = self
        guard xml.parse() else { throw ExcelError.damaged("\(part) is not valid XML") }
    }

    func start(_ element: String, _ attributes: [String: String]) {}
    func end(_ element: String) {}

    final func parser(_ parser: XMLParser, didStartElement element: String, namespaceURI: String?,
                      qualifiedName: String?, attributes: [String: String]) {
        start(element, attributes)
    }
    final func parser(_ parser: XMLParser, didEndElement element: String, namespaceURI: String?,
                      qualifiedName: String?) {
        end(element)
    }
    final func parser(_ parser: XMLParser, foundCharacters string: String) { text += string }

    final func isTrue(_ value: String?) -> Bool { value == "1" || value == "true" }

    /// Excel writes control characters as _xHHHH_.
    final func unescape(_ s: String) -> String {
        guard s.contains("_x") else { return s }
        return s.replacing(/_x([0-9A-Fa-f]{4})_/) { match in
            UInt32(match.1, radix: 16).flatMap(Unicode.Scalar.init).map { String(Character($0)) }
                ?? String(match.0)
        }
    }
}

private final class RelationshipsParser: PartParser {
    var links: [String: (type: String, target: String)] = [:]
    override func start(_ element: String, _ a: [String: String]) {
        if element == "Relationship", let id = a["Id"], let type = a["Type"], let target = a["Target"] {
            links[id] = (type, target)
        }
    }
}

private final class WorkbookParser: PartParser {
    var sheets: [(name: String, relationship: String, isHidden: Bool)] = []
    var uses1904Dates = false
    override func start(_ element: String, _ a: [String: String]) {
        if element == "workbookPr" { uses1904Dates = isTrue(a["date1904"]) }
        if element == "sheet", let name = a["name"],
           let relationship = a.first(where: { $0.key.hasSuffix(":id") })?.value {
            sheets.append((name, relationship, (a["state"] ?? "visible") != "visible"))
        }
    }
}

private final class SharedStringsParser: PartParser {
    var strings: [String] = []
    private var current = ""
    private var insidePhonetic = false
    override func start(_ element: String, _ a: [String: String]) {
        switch element {
        case "si": current = ""
        case "rPh": insidePhonetic = true
        case "t": text = ""
        default: break
        }
    }
    override func end(_ element: String) {
        switch element {
        case "t": if !insidePhonetic { current += text }
        case "rPh": insidePhonetic = false
        case "si": strings.append(unescape(current))
        default: break
        }
    }
}

private final class StylesParser: PartParser {
    /// For each cell style, whether it displays numbers as dates or times.
    var dateStyles: [Bool] = []
    private var customFormats: [Int: String] = [:]
    private var insideCellFormats = false
    override func start(_ element: String, _ a: [String: String]) {
        switch element {
        case "numFmt":
            if let id = a["numFmtId"].flatMap({ Int($0) }) { customFormats[id] = a["formatCode"] }
        case "cellXfs": insideCellFormats = true
        case "xf" where insideCellFormats:
            let id = a["numFmtId"].flatMap { Int($0) } ?? 0
            dateStyles.append(customFormats[id].map(isDateFormat)
                ?? [14...22, 27...36, 45...47, 50...58].contains { $0.contains(id) })
        default: break
        }
    }
    override func end(_ element: String) {
        if element == "cellXfs" { insideCellFormats = false }
    }

    private func isDateFormat(_ code: String) -> Bool {
        if code.contains(/\[(h+|m+|s+)\]/.ignoresCase()) { return true }  // elapsed time
        let bare = code
            .replacing(/"[^"]*"/, with: "")
            .replacing(/\[[^\]]*\]/, with: "")
            .replacing(/[\\_*]./, with: "")
            .replacing("General", with: "")
        return bare.contains(/[dmyhs]/.ignoresCase())
    }
}

private final class SheetParser: PartParser {
    var sharedStrings: [String] = []
    var dateStyles: [Bool] = []
    var dateOffset = 0.0
    var grid = ExcelWorkbook.Grid()

    private var row = -1
    private var column = -1
    private var type = "n"
    private var style = 0
    private var value: String?
    private var inlineText = ""
    private var hasFormula = false
    private var insidePhonetic = false

    override func start(_ element: String, _ a: [String: String]) {
        switch element {
        case "row":
            // Row and cell references are optional; without them, count.
            row = a["r"].flatMap { Int($0) }.map { $0 - 1 } ?? row + 1
            column = -1
            if row >= 0, row < 1_048_576 {
                while grid.rows.count <= row { grid.rows.append([]) }
            }
        case "c":
            column = a["r"].flatMap(Self.columnIndex) ?? column + 1
            type = a["t"] ?? "n"
            style = a["s"].flatMap { Int($0) } ?? 0
            value = nil
            inlineText = ""
            hasFormula = false
        case "f": hasFormula = true
        case "v", "t": text = ""
        case "rPh": insidePhonetic = true
        case "mergeCell": grid.hasMergedCells = true
        default: break
        }
    }

    override func end(_ element: String) {
        switch element {
        case "v": value = text
        case "t": if !insidePhonetic { inlineText += text }
        case "rPh": insidePhonetic = false
        case "c": store(cell())
        default: break
        }
    }

    private func store(_ cell: Cell) {
        guard cell != .empty, grid.rows.indices.contains(row), (0..<16_384).contains(column) else { return }
        while grid.rows[row].count <= column { grid.rows[row].append(.empty) }
        grid.rows[row][column] = cell
    }

    private func cell() -> Cell {
        if type == "inlineStr" { return .text(unescape(inlineText)) }
        guard let value, !value.isEmpty else {
            if hasFormula, type != "str" { grid.uncalculatedFormulas += 1 }
            return .empty
        }
        switch type {
        case "s":
            guard let index = Int(value), sharedStrings.indices.contains(index) else {
                return .error("missing text")
            }
            return .text(sharedStrings[index])
        case "str": return .text(unescape(value))
        case "b": return .bool(isTrue(value))
        case "e": return .error(value)
        case "d": return Self.isoDate(value).map { .date($0) } ?? .text(value)
        default:
            guard let number = Double(value), number.isFinite else { return .text(value) }
            guard dateStyles.indices.contains(style), dateStyles[style] else { return .number(number) }
            return .date(ExcelDate(serial: number + dateOffset))
        }
    }

    /// "BC12" → 54
    private static func columnIndex(_ reference: String) -> Int? {
        var index = 0
        for byte in reference.utf8 {
            guard byte >= 65, byte <= 90 else { break }
            index = index * 26 + Int(byte) - 64
            if index > 16_384 { return nil }
        }
        return index > 0 ? index - 1 : nil
    }

    private static func isoDate(_ s: String) -> ExcelDate? {
        guard let match = s.firstMatch(of: /^(\d{4})-(\d\d)-(\d\d)(?:T(\d\d):(\d\d):(\d\d(?:\.\d+)?))?Z?$/)
        else { return nil }
        var calendar = Calendar(identifier: .gregorian)
        calendar.timeZone = TimeZone(identifier: "GMT")!
        guard let day = calendar.date(from: DateComponents(
            year: Int(match.1), month: Int(match.2), day: Int(match.3))) else { return nil }
        let hours = Double(match.4 ?? "0")! * 3600 + Double(match.5 ?? "0")! * 60 + Double(match.6 ?? "0")!
        let serial = (day.timeIntervalSince1970 + hours) / 86_400 + 25_569
        return ExcelDate(serial: serial < 61 ? serial - 1 : serial)
    }
}
