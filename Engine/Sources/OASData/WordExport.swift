import Foundation

/// A report as a list of parts, for Word and PDF.
public struct ReportContent: Sendable {
    public enum Part: Sendable {
        case heading(String), paragraph(String), note(String)
        case table(headers: [String], rows: [[String]])
        /// A PNG image with its printed size in points, and a description for people who cannot see it.
        case image(Data, width: Double, height: Double, description: String)
    }
    public let title: String
    public let parts: [Part]

    public init(title: String, parts: [Part]) {
        self.title = title
        self.parts = parts
    }
}

public enum WordExport {
    /// A .docx document (ECMA-376 WordprocessingML). The page size is in points.
    public static func document(_ report: ReportContent, pageWidth: Double, pageHeight: Double) -> Data {
        let start = "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n", package = "http://schemas.openxmlformats.org/package/2006/"
        let relations = "http://schemas.openxmlformats.org/officeDocument/2006/relationships", main = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
        let drawing = "http://schemas.openxmlformats.org/drawingml/2006/", office = "application/vnd.openxmlformats-officedocument.wordprocessingml."
        // Lengths are in twentieths of a point; the margins are 2 cm.
        func twips(_ points: Double) -> Int { Int((points * 20).rounded()) }
        let margin = 1134, room = twips(pageWidth) - 2 * margin
        var body = paragraph(report.title, style: "Title"), images: [Data] = []
        for (i, part) in report.parts.enumerated() {
            switch part {
            case .heading(let text): body += paragraph(text, style: "Heading1")
            case .paragraph(let text):
                // The title of a plot stays on the page of the plot.
                var isTitle = false
                if i + 1 < report.parts.count, case .image = report.parts[i + 1] { isTitle = true }
                body += paragraph(text, style: nil, staysWithNext: isTitle)
            case .note(let text): body += paragraph(text, style: "Note")
            case .table(let headers, let rows): body += table(headers, rows, width: room)
            case .image(let data, let width, let height, let description):
                images.append(data)
                let n = images.count, scale = min(1, Double(room) / 20 / width), x = Int(width * scale * 12_700), y = Int(height * scale * 12_700), name = TableExport.escape(description)
                body += """
                <w:p><w:pPr><w:jc w:val="center"/></w:pPr><w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="\(x)" cy="\(y)"/><wp:docPr id="\(n)" name="Plot \(n)" descr="\(name)"/>\
                <a:graphic><a:graphicData uri="\(drawing)picture"><pic:pic><pic:nvPicPr><pic:cNvPr id="\(n)" name="plot\(n).png"/><pic:cNvPicPr/></pic:nvPicPr><pic:blipFill><a:blip r:embed="image\(n)"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>\
                <pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="\(x)" cy="\(y)"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>
                """
            }
        }
        func style(_ id: String, _ name: String, size: Int, before: Int, after: Int, isBold: Bool = false, color: String? = nil, level: Int? = nil) -> String {
            """
            <w:style w:type="paragraph" w:styleId="\(id)"><w:name w:val="\(name)"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/>\
            <w:pPr>\(level == nil ? "" : "<w:keepNext/>")<w:spacing w:before="\(before)" w:after="\(after)"/>\(level.map { "<w:outlineLvl w:val=\"\($0)\"/>" } ?? "")</w:pPr>\
            <w:rPr>\(isBold ? "<w:b/>" : "")\(color.map { "<w:color w:val=\"\($0)\"/>" } ?? "")<w:sz w:val="\(size)"/></w:rPr></w:style>
            """
        }
        let files: [(String, String)] = [
            ("[Content_Types].xml", """
            <Types xmlns="\(package)content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/>\
            <Default Extension="png" ContentType="image/png"/><Override PartName="/word/document.xml" ContentType="\(office)document.main+xml"/><Override PartName="/word/styles.xml" ContentType="\(office)styles+xml"/></Types>
            """),
            ("_rels/.rels", "<Relationships xmlns=\"\(package)relationships\"><Relationship Id=\"rId1\" Type=\"\(relations)/officeDocument\" Target=\"word/document.xml\"/></Relationships>"),
            ("word/_rels/document.xml.rels", """
            <Relationships xmlns="\(package)relationships"><Relationship Id="styles" Type="\(relations)/styles" Target="styles.xml"/>\
            \(images.indices.map { "<Relationship Id=\"image\($0 + 1)\" Type=\"\(relations)/image\" Target=\"media/plot\($0 + 1).png\"/>" }.joined())</Relationships>
            """),
            ("word/styles.xml", """
            <w:styles xmlns:w="\(main)"><w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Calibri" w:eastAsia="Calibri"/><w:sz w:val="22"/></w:rPr></w:rPrDefault>\
            <w:pPrDefault><w:pPr><w:spacing w:after="120"/></w:pPr></w:pPrDefault></w:docDefaults><w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:qFormat/></w:style>\
            \(style("Title", "Title", size: 36, before: 0, after: 160, isBold: true))\(style("Heading1", "heading 1", size: 26, before: 280, after: 100, isBold: true, level: 0))\(style("Note", "Note", size: 18, before: 60, after: 60, color: "595959"))\
            \(style("Cell", "Cell", size: 17, before: 30, after: 30))</w:styles>
            """),
            ("word/document.xml", """
            <w:document xmlns:w="\(main)" xmlns:r="\(relations)" xmlns:wp="\(drawing)wordprocessingDrawing" xmlns:a="\(drawing)main" xmlns:pic="\(drawing)picture"><w:body>\(body)\
            <w:sectPr><w:pgSz w:w="\(twips(pageWidth))" w:h="\(twips(pageHeight))"/><w:pgMar w:top="\(margin)" w:right="\(margin)" w:bottom="\(margin)" w:left="\(margin)" w:header="567" w:footer="567" w:gutter="0"/></w:sectPr></w:body></w:document>
            """),
        ]
        return TableExport.archive(of: files.map { ($0.0, Data((start + $0.1).utf8)) } + images.enumerated().map { ("word/media/plot\($0 + 1).png", $1) })
    }

    private static func paragraph(_ text: String, style: String?, isRight: Bool = false, isBold: Bool = false, staysWithNext: Bool = false) -> String {
        let look = (style.map { "<w:pStyle w:val=\"\($0)\"/>" } ?? "") + (staysWithNext ? "<w:keepNext/>" : "") + (isRight ? "<w:jc w:val=\"right\"/>" : "")
        return "<w:p>\(look.isEmpty ? "" : "<w:pPr>\(look)</w:pPr>")<w:r>\(isBold ? "<w:rPr><w:b/></w:rPr>" : "")<w:t xml:space=\"preserve\">\(TableExport.escape(text))</w:t></w:r></w:p>"
    }

    /// Lines above and below the header and at the end, as papers print tables.
    private static func table(_ headers: [String], _ rows: [[String]], width: Int) -> String {
        guard !headers.isEmpty else { return "" }
        let widths = columnWidths(headers, rows, total: Double(width)).map { Int($0) }, isNumber = numberColumns(headers, rows)
        func line(_ cells: [String], isHeader: Bool, isLast: Bool) -> String {
            "<w:tr><w:trPr><w:cantSplit/>\(isHeader ? "<w:tblHeader/>" : "")</w:trPr>" + headers.indices.map { j in
                let border = (isHeader ? "<w:top w:val=\"single\" w:sz=\"8\" w:space=\"0\" w:color=\"000000\"/>" : "") + (isHeader || isLast ? "<w:bottom w:val=\"single\" w:sz=\"\(isHeader ? 4 : 8)\" w:space=\"0\" w:color=\"000000\"/>" : "")
                return "<w:tc><w:tcPr><w:tcW w:w=\"\(widths[j])\" w:type=\"dxa\"/>\(border.isEmpty ? "" : "<w:tcBorders>\(border)</w:tcBorders>")</w:tcPr>"
                    + paragraph(j < cells.count ? cells[j] : "", style: "Cell", isRight: isNumber[j], isBold: isHeader) + "</w:tc>"
            }.joined() + "</w:tr>"
        }
        return "<w:tbl><w:tblPr><w:tblW w:w=\"\(widths.reduce(0, +))\" w:type=\"dxa\"/><w:tblLayout w:type=\"fixed\"/><w:tblCellMar><w:left w:w=\"60\" w:type=\"dxa\"/><w:right w:w=\"60\" w:type=\"dxa\"/></w:tblCellMar></w:tblPr><w:tblGrid>"
            + widths.map { "<w:gridCol w:w=\"\($0)\"/>" }.joined() + "</w:tblGrid>" + line(headers, isHeader: true, isLast: rows.isEmpty)
            + rows.enumerated().map { line($1, isHeader: false, isLast: $0 == rows.count - 1) }.joined() + "</w:tbl>" + paragraph("", style: "Note")
    }

    /// Shares the width by the length of the texts, so that numbers stay on one line and long names wrap.
    public static func columnWidths(_ headers: [String], _ rows: [[String]], total: Double) -> [Double] {
        let wanted = headers.indices.map { j -> Double in
            let longest = rows.map { j < $0.count ? $0[j].count : 0 }.max() ?? 0, word = headers[j].split(separator: " ").map(\.count).max() ?? 0
            return Double(min(40, max(4, longest, word + 1)) + 3)
        }
        let sum = wanted.reduce(0, +)
        return wanted.map { total * $0 / sum }
    }

    /// Columns that hold numbers are set to the right.
    public static func numberColumns(_ headers: [String], _ rows: [[String]]) -> [Bool] {
        headers.indices.map { j in
            let cells = rows.compactMap { j < $0.count && !$0[j].isEmpty ? $0[j] : nil }
            return !cells.isEmpty && cells.allSatisfy { $0.first.map { $0.isNumber || "-−–<.".contains($0) } ?? false }
        }
    }
}
