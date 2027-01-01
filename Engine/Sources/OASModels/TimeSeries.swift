import Foundation
import OASData

/// A length of time that rows are grouped by. Times are Excel's day numbers.
public enum TimePeriod: String, CaseIterable, Sendable, Codable {
    case hour, day, week, month, quarter, year

    /// One that gives a readable number of points.
    public static func suggested(for times: [Double]) -> TimePeriod {
        guard let low = times.min(), let high = times.max() else { return .day }
        switch high - low {
        case ..<3: return times.contains { $0 != $0.rounded(.down) } ? .hour : .day
        case ..<120: return .day
        case ..<730: return .week
        case ..<7400: return .month
        default: return .year
        }
    }

    /// The number of the period that holds a time. The next period has the next number. Weeks start on Monday.
    public func index(of time: Double) -> Int {
        // Rounded to the second, so that 23:59:59.9999 belongs to the next day.
        let seconds = (time * 86_400).rounded(), day = Int((seconds / 86_400).rounded(.down))
        switch self {
        case .hour: return Int((seconds / 3600).rounded(.down))
        case .day: return day
        case .week: return Self.floor(day - 2, 7)
        case .month, .quarter, .year:
            let (year, month) = Self.yearAndMonth(day)
            return self == .month ? 12 * year + month - 1 : self == .quarter ? 4 * year + (month - 1) / 3 : year
        }
    }

    /// When a period begins.
    public func start(of index: Int) -> Double {
        switch self {
        case .hour: Double(index) / 24
        case .day: Double(index)
        case .week: Double(7 * index + 2)
        case .month: Double(Self.day(Self.floor(index, 12), index - 12 * Self.floor(index, 12) + 1))
        case .quarter: Double(Self.day(Self.floor(index, 4), 3 * (index - 4 * Self.floor(index, 4)) + 1))
        case .year: Double(Self.day(index, 1))
        }
    }

    public func name(of index: Int) -> String {
        let date = ExcelDate(serial: start(of: index)).description
        switch self {
        case .hour: return index % 24 == 0 ? date + " 00:00" : String(date.dropLast(3))
        case .day, .week: return date
        case .month: return String(date.prefix(7))
        case .quarter: return "\(Self.floor(index, 4)) Q\(index - 4 * Self.floor(index, 4) + 1)"
        case .year: return "\(index)"
        }
    }

    private static func floor(_ a: Int, _ b: Int) -> Int { a >= 0 ? a / b : -((-a + b - 1) / b) }

    /// The first day of a month in the Gregorian calendar. Years start in March here, so that the leap day comes last.
    private static func day(_ year: Int, _ month: Int) -> Int {
        let y = month > 2 ? year : year - 1, m = month > 2 ? month - 3 : month + 9
        return 365 * y + floor(y, 4) - floor(y, 100) + floor(y, 400) + (153 * m + 2) / 5 - 693_899
    }

    private static func yearAndMonth(_ day: Int) -> (Int, Int) {
        // Close from the average length of a year, and then exact.
        var year = 1900 + floor(day * 400, 146_097)
        while Self.day(year + 1, 1) <= day { year += 1 }
        while Self.day(year, 1) > day { year -= 1 }
        var month = 12
        while Self.day(year, month) > day { month -= 1 }
        return (year, month)
    }
}

public enum TimeSeries {
    public enum Measure: String, CaseIterable, Sendable, Codable { case count, sum, mean }
    public struct Point: Sendable, Equatable { public let time: Double, value: Double, count: Int, period: Int? }

    /// The rows of each period put together. Without a period, rows with the same time are.
    /// Counts and sums are 0 in periods without rows, from the first to the last of `range`; means leave them out.
    public static func points(_ times: [Double], _ values: [Double]?, by period: TimePeriod?, _ measure: Measure, range: ClosedRange<Double>? = nil) -> [Point] {
        var all: [Double: (count: Int, sum: Double)] = [:]
        for (i, t) in times.enumerated() {
            let key = period.map { Double($0.index(of: t)) } ?? t, old = all[key] ?? (0, 0)
            all[key] = (old.count + 1, old.sum + (values?[i] ?? 0))
        }
        if let period, measure != .mean, let low = range?.lowerBound ?? times.min(), let high = range?.upperBound ?? times.max() {
            let first = period.index(of: low), last = period.index(of: high)
            if last - first < 20_000 { for k in first...last where all[Double(k)] == nil { all[Double(k)] = (0, 0) } }
        }
        return all.sorted { $0.key < $1.key }.map { key, x in
            let value = switch measure { case .count: Double(x.count); case .sum: x.sum; case .mean: x.sum / Double(x.count) }
            return Point(time: period?.start(of: Int(key)) ?? key, value: value, count: x.count, period: period == nil ? nil : Int(key))
        }
    }

    /// The mean of each value and the ones before it, `length` in all. Nil until there are that many.
    public static func movingAverage(_ values: [Double], over length: Int) -> [Double?] {
        var sum = 0.0
        return values.indices.map { i in
            sum += values[i]
            if i >= length { sum -= values[i - length] }
            return i + 1 >= length ? sum / Double(length) : nil
        }
    }
}
