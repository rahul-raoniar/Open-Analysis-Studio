import Foundation

/// One spreadsheet cell, before any interpretation of its column.
public enum Cell: Equatable, Sendable, Codable {
    case empty
    case number(Double)
    case text(String)
    case bool(Bool)
    case date(ExcelDate)
    /// An Excel error such as #DIV/0!
    case error(String)
}

/// A date held as Excel's day count in the 1900 system.
public struct ExcelDate: Hashable, Comparable, Sendable, Codable, CustomStringConvertible {
    public let serial: Double

    public init(serial: Double) { self.serial = serial }

    public static func < (a: ExcelDate, b: ExcelDate) -> Bool { a.serial < b.serial }

    /// "2024-03-01", "2024-03-01 14:30:00", or "14:30:00" for a time alone.
    public var description: String {
        // Round to the second first, so 23:59:59.9999 rolls over correctly.
        let seconds = (serial * 86_400).rounded()
        guard abs(seconds) < 1e13 else { return "\(serial)" }
        var day = Int((seconds / 86_400).rounded(.down))
        let time = Int(seconds) - day * 86_400
        func padded(_ n: Int, _ width: Int = 2) -> String {
            let digits = String(n)
            return String(repeating: "0", count: max(0, width - digits.count)) + digits
        }
        let clock = "\(padded(time / 3600)):\(padded(time / 60 % 60)):\(padded(time % 60))"
        if day == 0 { return clock }
        // Excel wrongly treats 1900 as a leap year, so early serials are one day off.
        if day < 60 { day += 1 }

        // Gregorian date from a day count, with years starting on 1 March so that
        // the leap day comes last. Day 0 here is 1 March 1600.
        let days = day + 109_511
        guard days >= 0 else { return "\(serial)" }
        let era = days / 146_097, dayOfEra = days % 146_097
        let yearOfEra = (dayOfEra - dayOfEra / 1460 + dayOfEra / 36_524 - dayOfEra / 146_096) / 365
        let dayOfYear = dayOfEra - (365 * yearOfEra + yearOfEra / 4 - yearOfEra / 100)
        let shiftedMonth = (5 * dayOfYear + 2) / 153
        let month = shiftedMonth < 10 ? shiftedMonth + 3 : shiftedMonth - 9
        let year = 1600 + era * 400 + yearOfEra + (month <= 2 ? 1 : 0)
        let text = "\(padded(year, 4))-\(padded(month))-\(padded(dayOfYear - (153 * shiftedMonth + 2) / 5 + 1))"
        return time == 0 ? text : "\(text) \(clock)"
    }
}

public enum ExcelError: LocalizedError, Equatable {
    case notAnExcelFile
    case oldOrProtected
    case damaged(String)
    case noSuchSheet(String)
    case emptySheet(String)

    public var errorDescription: String? {
        switch self {
        case .notAnExcelFile:
            "This is neither an Excel .xlsx file nor a .csv file."
        case .oldOrProtected:
            "This file is password-protected or in the old .xls format. Open it in Excel, remove any password, and save it as .xlsx."
        case .damaged(let detail):
            "The Excel file could not be read: \(detail)."
        case .noSuchSheet(let name):
            "There is no worksheet named “\(name)”."
        case .emptySheet(let name):
            "The worksheet “\(name)” has no data below its header row."
        }
    }
}
