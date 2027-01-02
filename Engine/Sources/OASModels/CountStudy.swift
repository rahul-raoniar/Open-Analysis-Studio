import Foundation
import OASCore
import OASData

/// Counts of events before and after an intervention: on their own, with a comparison group, or by Empirical Bayes. Docs/Maths.md, sections 35 and 36.
public struct CountStudyForm: Equatable, Sendable {
    public enum Method: CaseIterable, Sendable { case totals, comparison, empiricalBayes }
    /// The two forms of (282).
    public enum Variance: CaseIterable, Sendable { case hauer, manual }
    public enum Limits: CaseIterable, Sendable { case logarithm, normal }
    /// Where the expected numbers of Empirical Bayes come from.
    public enum Source: Equatable, Sendable {
        /// A negative binomial model of the units without the intervention.
        case fitted(predictors: [ModelSpecification.Predictor], hasPeriodLevels: Bool, hasModelError: Bool)
        /// A negative binomial model of the rows before the start of all units, with the general trend from the units without the intervention, (292) to (294).
        case fittedBefore(predictors: [ModelSpecification.Predictor], hasModelError: Bool)
        /// A column with the number expected in each row, and the overdispersion, which can be for one unit of a length.
        case given(expected: DataColumn.ID, alpha: Double, length: DataColumn.ID?)
    }

    public var method: Method
    public var outcome: DataColumn.ID
    /// Nil if every row covers the same time.
    public var exposure: DataColumn.ID?
    public var time: DataColumn.ID
    /// The first time with the intervention, for dates and numbers.
    public var start: Double?
    /// The value that means after, for a time with two values.
    public var after: String?
    /// The variable that says which units get the intervention at any time. Nil if all do. Without a comparison group the other units are left out.
    public var group: DataColumn.ID?
    public var treated: String?
    public var unit: DataColumn.ID?
    public var source: Source?
    public var variance = Variance.hauer
    public var limits = Limits.logarithm
    public var confidence = 0.95

    public init(_ method: Method, outcome: DataColumn.ID, time: DataColumn.ID) { (self.method, self.outcome, self.time) = (method, outcome, time) }

    /// Every column in use, without repeats.
    public var columns: [DataColumn.ID] {
        var own: [DataColumn.ID?] = [outcome, exposure, time, group, unit]
        if method == .empiricalBayes {
            switch source {
            case .fitted(let predictors, _, _), .fittedBefore(let predictors, _): own += predictors.map(\.column)
            case .given(let expected, _, let length): own += [expected, length]
            case nil: break
            }
        }
        var seen: Set<Int> = []
        return own.compactMap { $0 }.filter { seen.insert($0).inserted }
    }
}

public struct CountStudy: Sendable {
    /// The ratio of (281) with its error, limits and test.
    public struct Effect: Sendable {
        public let ratio: Double, standardError: Double, lower: Double, upper: Double, statistic: Double, pValue: Double

        init(after: Double, expected: Double, relativeVariance v: Double, _ form: CountStudyForm) {
            let raw = after / expected, spread = 1 / after + v, z = Distributions.normalQuantile((1 + form.confidence) / 2), ratio = raw / (1 + v)
            let error = raw * spread.squareRoot() / (form.variance == .hauer ? 1 + v : (1 + v).squareRoot())
            (self.ratio, standardError) = (ratio, error)
            switch form.limits {
            case .logarithm:
                let margin = exp(z * spread.squareRoot())
                (lower, upper, statistic) = (ratio / margin, ratio * margin, log(ratio) / spread.squareRoot())
            case .normal: (lower, upper, statistic) = (ratio - z * error, ratio + z * error, (ratio - 1) / error)
            }
            pValue = Distributions.normalTwoSidedP(statistic)
        }
    }
    public struct Unit: Sendable, Identifiable {
        public let id: Int, name: String
        /// Events before and after, and what was expected after without the intervention.
        public let before: Double, after: Double, expected: Double
        /// Empirical Bayes only: the sums of the expected numbers, the weight of the model, and the expected number before.
        public var modelBefore: Double?, modelAfter: Double?, weight: Double?, estimate: Double?
    }
    public struct Period: Sendable, Identifiable {
        public let id: Int, label: String, place: Double, isAfter: Bool
        /// Events of the units with the intervention, and of the others, for one unit of exposure or one row.
        public let treated: Double?, others: Double?
        /// Empirical Bayes only: what the units with the intervention were expected to have without it, on the same scale.
        public let expected: Double?
    }
    /// How alike both groups moved before the start, (286) and (287).
    public struct Drift: Sendable {
        public let ratios: [Double], mean: Double, lower: Double, upper: Double
        /// What the ratios vary by beyond chance.
        public let variance: Double
    }
    public struct Comparison: Sendable {
        public let before: Double, after: Double
        /// The change in its rate, r of (285).
        public let change: Double
        public let drift: Drift?
    }
    /// The general trend of (293), from the units without the intervention.
    public struct Trend: Sendable {
        /// Their events after the start, N, and what their own counts before made likely, S of (292).
        public let after: Double, usual: Double
        public var change: Double { after / usual }
    }
    public enum Warning: Equatable, Sendable {
        case fewEvents
        /// Fewer than three periods, or one without events.
        case driftUnknown
        case groupsMovedApart
        /// Units with a value that no reference unit has.
        case outsideReference(variable: String, units: Int)
        case fewReferenceUnits(Int)
        case withoutModelError
    }

    public let form: CountStudyForm
    public let outcomeName: String, exposureName: String?
    public let effect: Effect
    public let before: Double, after: Double, expected: Double
    /// Variance of the expected number, V of (284), (285), (290) or (291).
    public let expectedVariance: Double
    /// Its part that comes from the reference model.
    public let modelVariance: Double?
    public let units: [Unit]
    public let periods: [Period]
    public let comparison: Comparison?
    /// Only if the model is fitted to the rows before the start.
    public let trend: Trend?
    /// The model of the units without the intervention, or of the rows before the start of all units.
    public let model: FittedModel?
    public let alpha: Double?
    public let warnings: [Warning]
    public let rows: Int, rowsLeftOut: Int
    /// Units without rows on both sides of the start.
    public let unitsLeftOut: Int

    /// Below this a count is called small, and below this many reference units the model is called weak.
    public static let enoughEvents = 10.0, enoughReferenceUnits = 30

    public init(_ form: CountStudyForm, columns: [DataColumn], backend: any LinearAlgebraBackend = LinearAlgebra.defaultBackend, method: Optimizer.Method = .newtonRaphson) throws {
        func column(_ id: Int) -> DataColumn { columns.first { $0.id == id }! }
        func stop(_ text: String) -> TestProblem { TestProblem(text) }
        let roles = [form.outcome, form.exposure, form.time, form.group, form.unit].compactMap { $0 }
        for (k, id) in roles.enumerated() where roles.prefix(k).contains(id) { throw ModelError.usedTwice(column(id).name) }
        var explanatory: [ModelSpecification.Predictor] = [], isFromBefore = false
        if form.method == .empiricalBayes {
            switch form.source {
            case .fitted(let predictors, _, _)?: explanatory = predictors
            case .fittedBefore(let predictors, _)?: (explanatory, isFromBefore) = (predictors, true)
            default: break
            }
        }
        for p in explanatory where roles.contains(p.column) { throw ModelError.usedTwice(column(p.column).name) }
        let outcome = column(form.outcome), time = column(form.time), isBayes = form.method == .empiricalBayes
        guard let counts = outcome.numbers else { throw stop("“\(outcome.name)” must hold counts.") }
        func positive(_ id: Int) throws -> [Double?] {
            let c = column(id)
            guard let x = c.numbers else { throw stop("“\(c.name)” must hold numbers.") }
            guard !x.contains(where: { $0.map { $0 <= 0 } ?? false }) else { throw stop("“\(c.name)” must be above 0 in every row.") }
            return x
        }
        let used = form.columns.map { column($0).levelIndices }, complete = outcome.cells.indices.filter { i in used.allSatisfy { $0[i] != nil } }
        guard !complete.isEmpty else { throw stop("No row has a value in every chosen variable.") }
        guard complete.allSatisfy({ counts[$0]! >= 0 && counts[$0]! == counts[$0]!.rounded() }) else { throw stop("“\(outcome.name)” must hold counts: whole numbers from 0.") }
        let exposures = try form.exposure.map(positive)
        func size(_ i: Int) -> Double { exposures?[i]! ?? 1 }

        // Who gets the intervention.
        var isTreated = [Bool](repeating: true, count: outcome.cells.count), names = (treated: "", others: "")
        if let id = form.group {
            let group = column(id)
            guard group.levels.count == 2, let value = form.treated, let place = group.levels.firstIndex(of: value) else { throw ModelError.beforeAfter(.groupNeedsTwoValues(group.name)) }
            let own = group.levelIndices
            for i in complete { isTreated[i] = own[i] == place }
            names = ("\(group.name) = \(value)", "\(group.name) = \(group.levels[1 - place])")
        }
        let needsOthers: Bool
        var hasPeriodLevels = false
        switch (form.method, form.source) {
        case (.totals, _): needsOthers = false
        case (.comparison, _): needsOthers = true
        case (_, .fitted(_, let levels, _)?): (needsOthers, hasPeriodLevels) = (true, levels)
        case (_, .fittedBefore?): needsOthers = true
        case (_, .given(_, let alpha, _)?):
            needsOthers = false
            guard alpha > 0, alpha.isFinite else { throw stop("The overdispersion α must be above 0.") }
        default: throw stop("Choose where the expected numbers come from.")
        }
        guard !needsOthers || form.group != nil else { throw stop("Choose the variable that says which units get the intervention.") }
        guard !isBayes || form.unit != nil else { throw stop("Choose the variable that names the units.") }

        let timeline = try BeforeAfterPlan.timeline(time, start: form.start, after: form.after, complete: complete, needsPeriods: hasPeriodLevels)
        let units = form.unit.map(column), levels = units?.levelIndices

        // Units with rows before and after.
        var sides: [Int: (Bool, Bool, Bool)] = [:]
        if let units, let levels {
            for i in complete {
                let u = levels[i]!, isAfter = timeline.isAfter[i]!
                if let known = sides[u], known.2 != isTreated[i] { throw ModelError.beforeAfter(.groupChanges(group: form.group.map { column($0).name } ?? "", unit: units.name, example: units.levels[u])) }
                let known = sides[u] ?? (false, false, isTreated[i])
                sides[u] = (known.0 || !isAfter, known.1 || isAfter, known.2)
            }
        }
        // The reference model can use a unit that was seen on one side only. A model of the rows before the start needs that side.
        func isUsed(_ side: (Bool, Bool, Bool)) -> Bool { side.0 && side.1 || isBayes && !side.2 && (side.0 || !isFromBefore) }
        let kept = complete.filter { i in
            guard let levels, let side = sides[levels[i]!] else { return true }
            return isUsed(side)
        }
        unitsLeftOut = sides.values.count { ($0.2 || needsOthers) && !isUsed($0) }
        for (own, name) in [(true, names.treated)] + (needsOthers ? [(false, names.others)] : []) {
            for after in [false, true] where !kept.contains(where: { isTreated[$0] == own && timeline.isAfter[$0]! == after }) {
                if name.isEmpty { throw stop("No complete row lies \(after ? "after" : "before") the start.") }
                throw ModelError.beforeAfter(.nothing(inGroup: name, isAfter: after))
            }
        }
        let treatedRows = kept.filter { isTreated[$0] }, otherRows = needsOthers ? kept.filter { !isTreated[$0] } : []
        (rows, rowsLeftOut) = (treatedRows.count + otherRows.count, outcome.cells.count - complete.count)
        func sum(_ rows: [Int], after: Bool, _ value: (Int) -> Double) -> Double { rows.reduce(0) { timeline.isAfter[$1]! == after ? $0 + value($1) : $0 } }
        func events(_ i: Int) -> Double { counts[i]! }

        func byUnit(_ rows: [Int]) -> [(key: Int, value: [Int])] { Dictionary(grouping: rows) { levels?[$0]! ?? 0 }.sorted { $0.key < $1.key } }
        let places = byUnit(treatedRows)
        var list: [Unit] = [], variance = 0.0, modelVariance: Double?, comparison: Comparison?, trend: Trend?, model: FittedModel?, alpha: Double?, warnings: [Warning] = []
        var expectedInRow: [Int: Double] = [:]
        func name(_ u: Int) -> String { units?.levels[u] ?? outcome.name }

        if isBayes {
            let expectation = try Expectation(form, columns, treated: treatedRows, others: otherRows, timeline, backend, method)
            (model, alpha) = (expectation.model, expectation.alpha)
            /// Sums over units of the expected number, its variance and its slopes.
            func add(_ places: [(key: Int, value: [Int])], _ use: (Unit, [Int]) -> Void) throws -> (total: Double, variance: Double, slope: [Double]) {
                var total = 0.0, variance = 0.0, slope = [Double](repeating: 0, count: expectation.parameterCount)
                for (u, own) in places {
                    let unitAlpha = try expectation.alpha(own, name(u))
                    func mean(_ i: Int) -> Double { expectation.mean[i]! }
                    let p = sum(own, after: false, mean), a = sum(own, after: true, mean), k = sum(own, after: false, events)
                    // (289) and (290)
                    let w = 1 / (1 + unitAlpha * p), e = w * p + (1 - w) * k, ahead = e * a / p
                    use(Unit(id: u, name: name(u), before: k, after: sum(own, after: true, events), expected: ahead, modelBefore: p, modelAfter: a, weight: w, estimate: e), own)
                    total += ahead
                    variance += a / p * (a / p) * (1 - w) * e
                    // (291); the last parameter of the model is log α.
                    if !slope.isEmpty, a > 0 {
                        for i in own {
                            let share = timeline.isAfter[i]! ? ahead * mean(i) / a : -ahead * (1 - w) * mean(i) / p
                            for (j, x) in expectation.row[i]!.enumerated() { slope[j] += share * x }
                        }
                        slope[slope.count - 1] += unitAlpha * a * (k - p) * w * w
                    }
                }
                return (total, variance, slope)
            }
            let own = try add(places) { unit, rows in
                list.append(unit)
                for i in rows { expectedInRow[i] = expectation.mean[i]! * unit.estimate! / unit.modelBefore! }
            }
            variance = own.variance
            var slope = own.slope
            if isFromBefore {
                // (292) to (294)
                let others = try add(byUnit(otherRows)) { _, _ in }, n = sum(otherRows, after: true, events)
                guard n > 0 else { throw stop("The units without the intervention have no events after the start, so they show no general trend.") }
                trend = Trend(after: n, usual: others.total)
                let change = n / others.total, total = change * own.total
                list = list.map { unit in
                    Unit(id: unit.id, name: unit.name, before: unit.before, after: unit.after, expected: unit.expected * change, modelBefore: unit.modelBefore, modelAfter: unit.modelAfter, weight: unit.weight, estimate: unit.estimate)
                }
                for i in treatedRows where timeline.isAfter[i]! { expectedInRow[i]! *= change }
                variance = total * total * (own.variance / (own.total * own.total) + 1 / n + others.variance / (others.total * others.total))
                slope = zip(own.slope, others.slope).map { total * ($0 / own.total - $1 / others.total) }
            }
            if let model, !slope.isEmpty {
                modelVariance = quadraticForm(slope, model.covariance)
                variance += modelVariance!
            } else { warnings.append(.withoutModelError) }
            warnings += expectation.warnings
        } else {
            // (284)
            for (u, own) in places {
                let k = sum(own, after: false, events), d = sum(own, after: true, size) / sum(own, after: false, size)
                list.append(Unit(id: u, name: name(u), before: k, after: sum(own, after: true, events), expected: d * k))
                variance += d * d * k
            }
        }
        before = list.reduce(0) { $0 + $1.before }
        after = list.reduce(0) { $0 + $1.after }
        var expected = list.reduce(0) { $0 + $1.expected }
        guard after > 0 else { throw stop("There are no events after the start in the units with the intervention, so the ratio has no limits.") }
        guard isBayes || before > 0 else { throw stop("There are no events before the start in the units with the intervention, so nothing can be expected from them.") }
        var least = isBayes ? min(after, trend?.after ?? after) : min(before, after)

        if form.method == .comparison {
            // (285)
            let m = sum(otherRows, after: false, events), n = sum(otherRows, after: true, events)
            guard m > 0, n > 0 else { throw stop("The comparison group needs events before and after the start.") }
            let change = n / (sum(otherRows, after: true, size) / sum(otherRows, after: false, size)) / (m + 1)
            let drift = Self.drift(treatedRows, otherRows, timeline, events, size, form.confidence)
            let relative = variance / (expected * expected) + 1 / m + 1 / n + (drift?.variance ?? 0)
            expected *= change
            variance = relative * expected * expected
            list = list.map { Unit(id: $0.id, name: $0.name, before: $0.before, after: $0.after, expected: $0.expected * change) }
            comparison = Comparison(before: m, after: n, change: change, drift: drift)
            least = min(least, m, n)
            if let drift { if drift.lower > 1 || drift.upper < 1 { warnings.append(.groupsMovedApart) } } else { warnings.append(.driftUnknown) }
        }
        if least < Self.enoughEvents { warnings.insert(.fewEvents, at: 0) }

        effect = Effect(after: after, expected: expected, relativeVariance: variance / (expected * expected), form)
        periods = timeline.periods.indices.map { t in
            func rate(_ rows: [Int], _ value: (Int) -> Double) -> Double? {
                let own = rows.filter { timeline.periodOfRow[$0] == t }
                return own.isEmpty ? nil : own.reduce(0) { $0 + value($1) } / own.reduce(0) { $0 + size($1) }
            }
            let p = timeline.periods[t]
            return Period(id: t, label: p.label, place: p.place, isAfter: p.isAfter, treated: rate(treatedRows, events), others: rate(otherRows, events), expected: isBayes ? rate(treatedRows) { expectedInRow[$0]! } : nil)
        }
        (self.form, outcomeName, exposureName) = (form, outcome.name, form.exposure.map { column($0).name })
        (self.expected, expectedVariance, self.modelVariance, self.units, self.comparison, self.trend) = (expected, variance, modelVariance, list, comparison, trend)
        (self.model, self.alpha, self.warnings) = (model, alpha, warnings)
    }

    /// (286) and (287). With unequal exposure, rates take the place of the counts.
    private static func drift(_ treated: [Int], _ others: [Int], _ timeline: (isAfter: [Bool?], periodOfRow: [Int?], periods: [BeforeAfterPlan.Period]), _ events: (Int) -> Double, _ size: (Int) -> Double,
                              _ confidence: Double) -> Drift? {
        let own = timeline.periods.indices.filter { !timeline.periods[$0].isAfter }
        guard own.count >= 3 else { return nil }
        func totals(_ rows: [Int]) -> [(count: Double, size: Double)] {
            own.map { t in rows.reduce(into: (0, 0)) { if timeline.periodOfRow[$1] == t { $0 = ($0.0 + events($1), $0.1 + size($1)) } } }
        }
        let k = totals(treated), m = totals(others)
        guard (k + m).allSatisfy({ $0.count > 0 }) else { return nil }
        func rate(_ x: (count: Double, size: Double)) -> Double { x.count / x.size }
        let steps = 0..<(own.count - 1), n = Double(steps.count)
        let ratios = steps.map { t in rate(k[t]) * rate(m[t + 1]) / (rate(m[t]) * rate(k[t + 1])) / (1 + 1 / m[t].count + 1 / k[t + 1].count) }
        let mean = ratios.reduce(0, +) / n, spread = ratios.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / (n - 1)
        let chance = steps.reduce(0.0) { $0 + 1 / k[$1].count + 1 / k[$1 + 1].count + 1 / m[$1].count + 1 / m[$1 + 1].count } / n
        let margin = Distributions.normalQuantile((1 + confidence) / 2) * (spread / n).squareRoot()
        return Drift(ratios: ratios, mean: mean, lower: mean - margin, upper: mean + margin, variance: max(0, spread - chance))
    }
}

/// The numbers that a reference model expects in the rows of the units with the intervention.
private struct Expectation {
    var mean: [Int: Double] = [:]
    /// The explanatory variables of each row, for (291). Empty if the error of the model is not asked for or not known.
    var row: [Int: [Double]] = [:]
    var parameterCount = 0
    var model: FittedModel?
    let alpha: Double
    var warnings: [CountStudy.Warning] = []
    private var length: (name: String, values: [Double?])?

    /// The overdispersion of a unit.
    func alpha(_ rows: [Int], _ unit: String) throws -> Double {
        guard let length else { return alpha }
        let own = length.values[rows[0]]!
        guard rows.allSatisfy({ length.values[$0] == own }) else { throw TestProblem("“\(length.name)” changes within \(unit). It must be the same in all rows of a unit.") }
        return alpha / own
    }

    init(_ form: CountStudyForm, _ columns: [DataColumn], treated: [Int], others: [Int], _ timeline: (isAfter: [Bool?], periodOfRow: [Int?], periods: [BeforeAfterPlan.Period]),
         _ backend: any LinearAlgebraBackend, _ method: Optimizer.Method) throws {
        func column(_ id: Int) -> DataColumn { columns.first { $0.id == id }! }
        switch form.source! {
        case .given(let id, let alpha, let lengthID):
            func positive(_ id: Int) throws -> [Double?] {
                let c = column(id)
                guard let x = c.numbers, treated.allSatisfy({ x[$0]! > 0 }) else { throw TestProblem("“\(c.name)” must hold numbers above 0.") }
                return x
            }
            let x = try positive(id)
            for i in treated { mean[i] = x[i]! }
            self.alpha = alpha
            if let lengthID { length = (column(lengthID).name, try positive(lengthID)) }
        case .fitted, .fittedBefore:
            let predictors: [ModelSpecification.Predictor], hasPeriodLevels: Bool, hasModelError: Bool, isFromBefore: Bool
            switch form.source! {
            case .fitted(let own, let levels, let error): (predictors, hasPeriodLevels, hasModelError, isFromBefore) = (own, levels, error, false)
            case .fittedBefore(let own, let error): (predictors, hasPeriodLevels, hasModelError, isFromBefore) = (own, false, error, true)
            case .given: fatalError("handled above")
            }
            // The rows that the model is fitted to, and those it says something about.
            let base = isFromBefore ? (treated + others).filter { timeline.isAfter[$0] == false } : others, wanted = isFromBefore ? treated + others : treated
            // The time has a value only in the rows of the model, so that it is fitted to them alone. Without a term for the time the outcome does the same.
            let id = (columns.map(\.id).max() ?? 0) + 1, time = column(form.time), isReference = Set(base)
            func label(_ i: Int) -> String { hasPeriodLevels ? timeline.periods[timeline.periodOfRow[i]!].label : timeline.isAfter[i]! ? "After" : "Before" }
            var periods = DataColumn(id: id, name: hasPeriodLevels ? time.name : "Period", cells: time.cells.indices.map { isReference.contains($0) ? .text(label($0)) : .empty })
            periods.setKind(periods.levels.count == 2 ? .binary : .categorical)
            guard let first = base.min(by: { (timeline.periodOfRow[$0] ?? 0, $0) < (timeline.periodOfRow[$1] ?? 0, $1) }) else { throw TestProblem("There are no rows to fit the reference model to.") }
            let period = ModelSpecification.Predictor(column: id, reference: hasPeriodLevels ? label(first) : "Before")
            var spec = ModelSpecification(family: .negativeBinomial, outcome: form.outcome, exposure: form.exposure, predictors: predictors + (isFromBefore ? [] : [period]))
            spec.cluster = form.unit
            // Counts and exposures with only two different values look like categories.
            let numeric = columns.map { c in
                guard c.id == form.outcome || c.id == form.exposure else { return c }
                var d = c.id == form.outcome && isFromBefore ? DataColumn(id: c.id, name: c.name, cells: c.cells.indices.map { isReference.contains($0) ? c.cells[$0] : .empty }) : c
                d.setKind(.numeric)
                return d
            }
            let fit = try FittedModel(spec, columns: numeric + [periods], backend: backend, method: method)
            guard let dispersion = fit.extraParameters.first?.value, dispersion > 1e-6, fit.covariance.rows > fit.coefficients.count else {
                throw TestProblem("The \(isFromBefore ? "units" : "reference units") vary no more than Poisson counts do, so the overdispersion is 0 and a unit’s own count would have no weight. Use the comparison group instead.")
            }
            (model, alpha) = (fit, dispersion)
            if hasModelError { parameterCount = fit.parameters.count } else { warnings.append(.withoutModelError) }

            let b = fit.coefficients.map(\.value), sizes = form.exposure.map { column($0).numbers! }
            let sources = fit.design.terms.map { term in (term: term, column: term.id == id ? periods : column(term.id)) }
            let cells = sources.map { s in s.term.isNumeric ? (numbers: s.column.numbers ?? [], levels: []) : (numbers: [], levels: s.column.levelIndices) }
            for i in wanted {
                var x = [Double](repeating: 0, count: b.count)
                x[0] = 1
                for (k, source) in sources.enumerated() {
                    let term = source.term
                    if term.isNumeric { x[term.columns.lowerBound] = cells[k].numbers[i]!; continue }
                    let value = term.id == id ? label(i) : source.column.levels[cells[k].levels[i]!]
                    if value == term.reference { continue }
                    guard let place = term.levels.firstIndex(of: value) else {
                        throw TestProblem("No \(isFromBefore ? "row before the start" : "reference unit") has \(source.column.name) = \(value), so the model cannot say what to expect there.")
                    }
                    x[term.columns.lowerBound + place] = 1
                }
                mean[i] = exp(zip(x, b).reduce(0) { $0 + $1.0 * $1.1 }) * (sizes?[i]! ?? 1)
                if hasModelError { row[i] = x }
            }
            let units = column(form.unit!).levelIndices, count = Set(base.map { units[$0]! }).count
            if count < CountStudy.enoughReferenceUnits { warnings.append(.fewReferenceUnits(count)) }
            for (k, source) in sources.enumerated() where source.term.isNumeric {
                let own = base.map { cells[k].numbers[$0]! }, low = own.min()!, high = own.max()!
                let outside = Set(wanted.filter { let x = cells[k].numbers[$0]!; return x < low || x > high }.map { units[$0]! }).count
                if outside > 0 { warnings.append(.outsideReference(variable: source.column.name, units: outside)) }
            }
        }
    }
}
