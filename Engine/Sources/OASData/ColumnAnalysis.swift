import Foundation

/// Works out what kind of variable a column holds.
struct ColumnAnalysis {
    let kind: ColumnKind
    let allowedKinds: [ColumnKind]
    let hints: [ColumnHint]
    let missingCount: Int
    let levels: [String]

    init(name: String, cells: [Cell]) {
        var numberCells = 0, textNumbers = 0, words = 0, bools = 0, dates = 0, errors = 0, missing = 0
        var codes = Set<String>(), seen = Set<String>(), wordExamples: [String] = []
        var values = Set<Double>()

        for cell in cells {
            if case .error = cell { errors += 1 }
            guard let label = CellReading.label(cell) else {
                missing += 1
                if case .text(let s) = cell, CellReading.isMissingCode(s) { codes.insert(CellReading.trimmed(s)) }
                continue
            }
            let isNew = seen.insert(label).inserted
            switch cell {
            case .number(let x):
                numberCells += 1
                values.insert(x)
            case .text(let s):
                if let x = CellReading.number(CellReading.trimmed(s)) {
                    textNumbers += 1
                    values.insert(x)
                } else {
                    words += 1
                    if isNew, wordExamples.count < 3 { wordExamples.append("“\(label)”") }
                }
            case .bool: bools += 1
            case .date: dates += 1
            case .empty, .error: break
            }
        }
        missingCount = missing
        let present = cells.count - missing
        let allNumbers = present > 0 && numberCells + textNumbers == present

        levels = Self.sorted(seen)

        if present == 0 {
            kind = .empty
        } else if dates == present {
            kind = .date
        } else if levels.count == 2 {
            kind = .binary
        } else if allNumbers {
            kind = .numeric
        } else {
            kind = .categorical
        }

        var allowed: [ColumnKind] = present == 0 ? [.empty] : [.categorical]
        if allNumbers || (bools > 0 && bools == present) { allowed.append(.numeric) }
        if levels.count == 2 { allowed.append(.binary) }
        if dates > 0, dates == present { allowed.append(.date) }
        allowedKinds = ColumnKind.allCases.filter(allowed.contains)

        // Hints.
        var hints: [ColumnHint] = []
        if levels.count == 1 { hints.append(.constant) }
        if Self.isIdentifier(name: name, kind: kind, values: values, levels: levels, present: present) {
            hints.append(.looksLikeIdentifier)
        } else if let reason = Self.orderReason(kind: kind, values: values, levels: levels) {
            hints.append(.possiblyOrdered(reason: reason))
        }
        if allNumbers, textNumbers > 0 { hints.append(.numbersStoredAsText) }
        if words > 0, numberCells + textNumbers > 0 {
            hints.append(.mixedNumbersAndText(
                numbers: numberCells + textNumbers, text: words, examples: wordExamples))
        }
        if !codes.isEmpty { hints.append(.missingCodes(codes.sorted())) }
        if errors > 0 { hints.append(.errorCells(errors)) }
        let alike = Dictionary(grouping: levels) {
            $0.lowercased().split(whereSeparator: \.isWhitespace).joined(separator: " ")
        }.values.filter { $0.count > 1 }.flatMap { $0 }
        if !alike.isEmpty, alike.count <= 20 { hints.append(.similarLevels(alike.sorted())) }
        self.hints = hints
    }

    /// Numbers by size, then text alphabetically.
    private static func sorted(_ labels: Set<String>) -> [String] {
        let keyed = labels.map { (label: $0, number: CellReading.number($0)) }
        let numbers = keyed.filter { $0.number != nil }
            .sorted { ($0.number!, $0.label) < ($1.number!, $1.label) }
        let words = keyed.filter { $0.number == nil }.sorted { a, b in
            switch a.label.compare(b.label, options: [.caseInsensitive, .numeric]) {
            case .orderedAscending: true
            case .orderedDescending: false
            case .orderedSame: a.label < b.label
            }
        }
        return (numbers + words).map(\.label)
    }

    private static func isIdentifier(name: String, kind: ColumnKind, values: Set<Double>,
                                     levels: [String], present: Int) -> Bool {
        guard present >= 10, levels.count == present else { return false }  // every value unique
        switch kind {
        case .categorical: return true
        case .numeric:
            guard values.allSatisfy({ $0 == $0.rounded() }) else { return false }
            let isRun = values.max()! - values.min()! == Double(present - 1)
            let words = name.lowercased().split { !$0.isLetter && !$0.isNumber }
            return isRun || words.contains("id") || name.hasSuffix("ID") || name.hasSuffix("Id")
        default: return false
        }
    }

    // MARK: Possible ordering

    private static func orderReason(kind: ColumnKind, values: Set<Double>, levels: [String]) -> String? {
        switch kind {
        case .numeric:
            guard (3...7).contains(values.count), let low = values.min(), let high = values.max(),
                  low >= 0, values.allSatisfy({ $0 == $0.rounded() }),
                  high - low == Double(values.count - 1) else { return nil }
            return "whole numbers \(Int(low)) to \(Int(high)), which could be a count, a measurement or a rating"
        case .categorical:
            guard (3...12).contains(levels.count) else { return nil }
            if levels.allSatisfy({ $0.firstMatch(of: /^[0-9]+\s*[-–.:)=]\s*\D/) != nil }) {
                return "the categories start with numbers"
            }
            let codes = Set(levels.map { $0.uppercased() })
            if codes.isSubset(of: ["K", "A", "B", "C", "O"]) { return "looks like the KABCO injury scale" }
            let known = levels.filter { level in
                let words = Set(level.lowercased().split { !$0.isLetter }.map(String.init))
                return !words.isDisjoint(with: scaleWords)
            }
            return known.count >= 2 && known.count * 2 >= levels.count
                ? "the names suggest a scale" : nil
        default: return nil
        }
    }

    /// Words that usually mark a step on a scale: severity, agreement, frequency, level.
    private static let scaleWords: Set<String> = [
        "fatal", "fatality", "killed", "serious", "severe", "major", "moderate", "minor", "slight",
        "pdo", "incapacitating", "injury", "uninjured",
        "agree", "disagree", "neutral", "satisfied", "dissatisfied",
        "never", "rarely", "sometimes", "often", "always", "daily", "weekly", "monthly",
        "low", "medium", "high", "poor", "fair", "good", "excellent",
        "small", "large", "unlikely", "likely", "unsafe", "safe",
    ]
}
