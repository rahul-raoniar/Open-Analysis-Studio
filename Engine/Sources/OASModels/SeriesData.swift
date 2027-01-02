import Foundation
import OASData

/// Why a time series model cannot be fitted, in words for the user.
public struct SeriesProblem: LocalizedError, Equatable {
    public let message: String
    public init(_ message: String) { self.message = message }
    public var errorDescription: String? { message }
}

/// Which values make up a series, and how its rows follow each other.
public struct SeriesChoice: Equatable, Sendable, Codable {
    public enum Spacing: Hashable, Sendable, Codable {
        /// Found from the dates.
        case automatic
        /// Each row follows the one before it, however long the time between them is.
        case rows
        /// Rows of the same period are put together.
        case period(TimePeriod)
    }

    public var value: Int
    /// A column of dates or numbers that gives the order. Nil keeps the order of the sheet.
    public var time: Int?
    public var spacing = Spacing.automatic
    /// How the rows of a period are put together.
    public var measure = TimeSeries.Measure.mean
    public var predictors: [Int] = []
    /// A series without the intervention, in an interrupted time series. Its rows are put together like those of the series itself.
    public var comparison: Int?
    /// Draws a straight line across missing values instead of refusing them.
    public var fillsGaps = false
    public var usesLogarithm = false

    public init(value: Int, time: Int? = nil) { (self.value, self.time) = (value, time) }
}

/// A complete series in the order of time, with the values of its predictors.
public struct SeriesData: Sendable {
    public let name: String
    public let timeName: String?
    /// The values as the user knows them.
    public let original: [Double]
    /// The values that are modelled: the logarithms if they were asked for.
    public let values: [Double]
    /// The name of each time, and of the times after the last one.
    public let labels: [String]
    /// The place of each time on an axis: Excel's day number for dates, otherwise the number of the time.
    public let places: [Double]
    public let period: TimePeriod?
    public let predictorNames: [String]
    /// One list for each predictor.
    public let predictors: [[Double]]
    /// Values of the predictors in rows that follow the end of the series.
    public let futurePredictors: [[Double]]
    /// On the scale of the model.
    public let comparison: [Double]?
    public let comparisonName: String?
    public let filled: Int
    /// Rows at the start or end that have no value.
    public let leftOut: Int
    public let usesLogarithm: Bool

    public var count: Int { values.count }
    public var isDated: Bool { period != nil || hasDates }
    private let hasDates: Bool
    private let firstIndex: Int
    private let step: Double

    /// How many times make up the usual cycle of this kind of data.
    public var suggestedSeason: Int? { period.flatMap(Self.season) }
    static func season(_ period: TimePeriod) -> Int? {
        switch period {
        case .hour: 24
        case .day: 7
        case .week: 52
        case .month: 12
        case .quarter: 4
        case .year: nil
        }
    }

    public func label(ahead h: Int) -> String {
        if let period { return period.name(of: firstIndex + count - 1 + h) }
        if hasDates || timeName == nil { return timeName == nil ? "\(count + h)" : "+\(h)" }
        return Self.text(places[count - 1] + Double(h) * step)
    }

    public func place(ahead h: Int) -> Double {
        if let period { return period.start(of: firstIndex + count - 1 + h) }
        return places[count - 1] + Double(h) * step
    }

    private static func text(_ x: Double) -> String { x == x.rounded() && abs(x) < 1e15 ? String(Int64(x)) : String(Float(x)) }

    public init(_ choice: SeriesChoice, columns: [DataColumn]) throws {
        func column(_ id: Int) -> DataColumn { columns.first { $0.id == id }! }
        func numbers(_ id: Int) throws -> [Double?] {
            let c = column(id)
            guard c.kind == .numeric, let x = c.numbers else { throw SeriesProblem("“\(c.name)” is not numeric.") }
            return x
        }
        let value = try numbers(choice.value)
        guard !choice.predictors.contains(choice.value) else { throw SeriesProblem("“\(column(choice.value).name)” cannot explain itself. Choose other predictors.") }
        name = column(choice.value).name
        predictorNames = choice.predictors.map { column($0).name }
        let given = try choice.predictors.map(numbers)
        if let id = choice.comparison, id == choice.value || choice.predictors.contains(id) { throw SeriesProblem("Choose another comparison series. “\(column(id).name)” is in the model already.") }
        let other = try choice.comparison.map(numbers)

        // The rows in the order of time.
        struct Row { var index: Int, place: Double, label: String, value: Double?, predictors: [Double?], other: Double? = nil }
        var rows: [Row] = [], period: TimePeriod?, dates = false, step = 1.0
        if let id = choice.time {
            let c = column(id)
            timeName = c.name
            dates = c.kind == .date
            let times: [Double?] = dates ? c.cells.map { if case .date(let d) = $0 { d.serial } else { nil } } : try numbers(id)
            let order = times.indices.filter { times[$0] != nil }.sorted { times[$0]! < times[$1]! }
            guard !order.isEmpty else { throw SeriesProblem("“\(c.name)” has no values.") }
            let known = order.map { times[$0]! }
            if dates {
                switch choice.spacing {
                case .period(let p): period = p
                // The longest period in which every row has one of its own.
                case .automatic: period = TimePeriod.allCases.reversed().first { p in Set(known.map(p.index)).count == known.count }
                case .rows: break
                }
            }
            if let p = period {
                // Every period from the first to the last, also those without rows.
                let groups = Dictionary(grouping: order) { p.index(of: times[$0]!) }, first = groups.keys.min()!, last = groups.keys.max()!
                guard last - first < 200_000 else { throw SeriesProblem("The dates of “\(c.name)” are too far apart for this period. Choose a longer one.") }
                func together(_ x: [Double?], _ members: [Int], _ measure: TimeSeries.Measure) -> Double? {
                    let known = members.compactMap { x[$0] }
                    switch measure {
                    case .count: return Double(known.count)
                    case .sum: return known.isEmpty ? nil : known.reduce(0, +)
                    case .mean: return known.isEmpty ? nil : known.reduce(0, +) / Double(known.count)
                    }
                }
                rows = (first...last).map { k in
                    let members = groups[k] ?? []
                    return Row(index: k, place: p.start(of: k), label: p.name(of: k), value: together(value, members, choice.measure), predictors: given.map { together($0, members, .mean) }, other: other.flatMap { together($0, members, choice.measure) })
                }
            } else {
                guard Set(known).count == known.count else {
                    throw SeriesProblem(dates ? "Some times in “\(c.name)” occur more than once. Choose a period, so that their rows are put together." : "Some values of “\(c.name)” occur more than once, so the order is not clear. A series has one row for each time.")
                }
                let gaps = zip(known.dropFirst(), known).map { $0 - $1 }
                step = gaps.sorted().dropFirst(gaps.count / 2).first ?? 1
                if !dates, choice.spacing == .automatic, let least = gaps.min() {
                    // Numbers such as years must have equal steps, with room for rows that are absent.
                    step = least
                    let steps = gaps.map { $0 / least }
                    guard steps.allSatisfy({ abs($0 - $0.rounded()) < 1e-6 }), steps.reduce(0, +) < 200_000 else {
                        throw SeriesProblem("The steps of “\(c.name)” are not equal. Choose “Row by row” to treat the rows as equally spaced.")
                    }
                    var k = 0
                    for (i, row) in order.enumerated() {
                        if i > 0 {
                            for j in 1..<max(1, Int(steps[i - 1].rounded())) {
                                let place = known[i - 1] + Double(j) * least
                                rows.append(Row(index: k, place: place, label: Self.text(place), value: nil, predictors: given.map { _ in nil }))
                                k += 1
                            }
                        }
                        rows.append(Row(index: k, place: known[i], label: Self.text(known[i]), value: value[row], predictors: given.map { $0[row] }, other: other?[row]))
                        k += 1
                    }
                } else {
                    rows = order.enumerated().map { i, row in Row(index: i, place: known[i], label: dates ? ExcelDate(serial: known[i]).description : Self.text(known[i]), value: value[row], predictors: given.map { $0[row] }, other: other?[row]) }
                }
            }
        } else {
            timeName = nil
            rows = value.indices.map { i in Row(index: i, place: Double(i + 1), label: "\(i + 1)", value: value[i], predictors: given.map { $0[i] }, other: other?[i]) }
        }

        guard let first = rows.firstIndex(where: { $0.value != nil }), let last = rows.lastIndex(where: { $0.value != nil }) else { throw SeriesProblem("“\(name)” has no values.") }
        // Rows after the end that hold only predictors say what these will be.
        let later = rows[(last + 1)...].prefix { row in !row.predictors.isEmpty && row.predictors.allSatisfy { $0 != nil } }
        futurePredictors = given.indices.map { k in later.map { $0.predictors[k]! } }
        leftOut = first + rows.count - 1 - last - later.count
        var used = Array(rows[first...last]), filled = 0
        func fill(_ title: String, _ get: (Row) -> Double?, _ set: (inout Row, Double) -> Void) throws {
            let known = used.indices.filter { get(used[$0]) != nil }, absent = used.count - known.count
            guard absent > 0 else { return }
            let where_ = used.first { get($0) == nil }!.label
            guard choice.fillsGaps else {
                throw SeriesProblem("“\(title)” has no value at \(where_)\(absent > 1 ? " and \(absent - 1) other times" : ""). A series must be complete. Choose “Fill gaps” to draw a straight line across them\(dates ? ", “Row by row” if nothing was to be expected at these times," : "") or a longer period.")
            }
            guard known.first == 0, known.last == used.count - 1 else { throw SeriesProblem("“\(title)” has no value at the start or the end of the series, where gaps cannot be filled.") }
            filled += absent
            for (a, b) in zip(known, known.dropFirst()) where b - a > 1 {
                let low = get(used[a])!, high = get(used[b])!
                for i in (a + 1)..<b { set(&used[i], low + (high - low) * Double(i - a) / Double(b - a)) }
            }
        }
        try fill(name, { $0.value }) { $0.value = $1 }
        for k in given.indices { try fill(predictorNames[k], { $0.predictors[k] }) { $0.predictors[k] = $1 } }
        comparisonName = choice.comparison.map { column($0).name }
        if let name = comparisonName { try fill(name, { $0.other }) { $0.other = $1 } }
        self.filled = filled
        original = used.map { $0.value! }
        usesLogarithm = choice.usesLogarithm
        if usesLogarithm {
            guard original.allSatisfy({ $0 > 0 }) else { throw SeriesProblem("The logarithm needs values above 0, and “\(name)” has others.") }
            values = original.map { log($0) }
            if let name = comparisonName, !used.allSatisfy({ $0.other! > 0 }) { throw SeriesProblem("The logarithm needs values above 0, and “\(name)” has others.") }
        } else {
            values = original
        }
        guard Set(values).count > 1 else { throw SeriesProblem("All values of “\(name)” are the same.") }
        comparison = comparisonName == nil ? nil : used.map { choice.usesLogarithm ? log($0.other!) : $0.other! }
        labels = used.map(\.label)
        places = used.map(\.place)
        predictors = given.indices.map { k in used.map { $0.predictors[k]! } }
        (self.period, hasDates, self.step, firstIndex) = (period, dates, step, used[0].index)
    }

    /// The series without its last `h` values, which are kept to see how good forecasts are.
    func withoutLast(_ h: Int) -> SeriesData { SeriesData(self, dropping: h) }

    private init(_ whole: SeriesData, dropping h: Int) {
        let n = whole.count - h
        (name, timeName, period, predictorNames) = (whole.name, whole.timeName, whole.period, whole.predictorNames)
        (comparison, comparisonName) = (whole.comparison.map { Array($0[..<n]) }, whole.comparisonName)
        (original, values, labels, places) = (Array(whole.original[..<n]), Array(whole.values[..<n]), Array(whole.labels[..<n]), Array(whole.places[..<n]))
        predictors = whole.predictors.map { Array($0[..<n]) }
        futurePredictors = whole.predictors.map { Array($0[n...]) }
        (filled, leftOut, usesLogarithm, hasDates, firstIndex, step) = (whole.filled, whole.leftOut, whole.usesLogarithm, whole.hasDates, whole.firstIndex, whole.step)
    }
}
