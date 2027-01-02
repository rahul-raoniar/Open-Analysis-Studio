import Foundation
import OASCore
import OASData

/// Difference-in-differences: two groups of units, of which one gets an intervention, before and after its start. Docs/Maths.md, section 34.
public struct BeforeAfterForm: Equatable, Sendable, Codable {
    /// The two-valued variable that says whether the unit ever gets the intervention, and the value for those that do.
    public var group: DataColumn.ID
    public var treated: String
    public var time: DataColumn.ID
    /// The first time with the intervention, for dates and numbers.
    public var start: Double?
    /// The value that means after, for a time with two values.
    public var after: String?
    /// The unit that is observed again and again.
    public var unit: DataColumn.ID?
    /// Every period, and every unit, gets a level of its own.
    public var hasPeriodEffects = false
    public var hasUnitEffects = false

    public init(group: DataColumn.ID, treated: String, time: DataColumn.ID) { (self.group, self.treated, self.time) = (group, treated, time) }

    var columns: [DataColumn.ID] { [group, time, unit].compactMap { $0 } }
}

extension BeforeAfterForm {
    /// A time as the app shows it.
    public static func text(_ x: Double) -> String { BeforeAfterPlan.text(x) }

    /// The times to choose the start from, in order. The first cannot be one, because there must be a time before.
    public static func starts(_ column: DataColumn) -> [(label: String, place: Double)] {
        switch column.kind {
        case .date:
            let known = Set(column.cells.compactMap { if case .date(let d) = $0 { d.serial } else { nil } }).sorted()
            let period = BeforeAfterPlan.period(known)
            return Array(Set(known.map { t in period.map { Double($0.index(of: t)) } ?? t }).sorted().dropFirst()).map { key in
                period.map { ($0.name(of: Int(key)), $0.start(of: Int(key))) } ?? (ExcelDate(serial: key).description, key)
            }
        case .numeric: return Set(column.numbers!.compactMap { $0 }).sorted().dropFirst().map { (BeforeAfterPlan.text($0), $0) }
        default: return []
        }
    }
}

extension FittedModel {
    /// Whether an estimate belongs to the comparison of a difference-in-differences and not to a variable of the user.
    public func isComparisonPart(_ estimate: Estimate) -> Bool {
        guard let form = beforeAfter?.form, let term = design.terms.first(where: { $0.columns.contains(estimate.id) }) else { return false }
        return term.id == form.group || design.comparisonParts.contains(term.id)
    }
    /// Whether it is the level of a single unit.
    public func isUnitLevel(_ estimate: Estimate) -> Bool {
        beforeAfter?.form.hasUnitEffects == true && design.terms.last { design.comparisonParts.contains($0.id) }!.columns.contains(estimate.id)
    }
}

extension ModelFamily {
    public var supportsBeforeAfter: Bool { supportsInteractions }
    /// Whether every unit can have its own level. In the other models this biases the estimates.
    public var supportsUnitEffects: Bool { self == .linear || self == .poisson }
}

public enum BeforeAfterProblem: Equatable, Sendable {
    case unsupported
    case groupNeedsTwoValues(String)
    case unsuitableTime(String)
    case noStart(String)
    /// No complete row is in this group at this time.
    case nothing(inGroup: String, isAfter: Bool)
    case groupChanges(group: String, unit: String, example: String)
    case tooManyPeriods(String, Int)
    case needsUnit
    case noUnitEffects

    public var message: String {
        switch self {
        case .unsupported: "Difference-in-differences is available for linear, logit, probit, Poisson and negative binomial models without random effects."
        case .groupNeedsTwoValues(let name): "“\(name)” must have two values: one for the units that get the intervention at some time, and one for those that never do."
        case .unsuitableTime(let name): "“\(name)” cannot be the time. Use dates, numbers, or a variable with two values for before and after."
        case .noStart(let name): "Choose the first time with the intervention in “\(name)”."
        case .nothing(let group, let isAfter): "No complete row has \(group) \(isAfter ? "after" : "before") the start. Both groups are needed before and after."
        case .groupChanges(let group, let unit, let example): "“\(group)” changes within \(unit) \(example). It must say whether a unit gets the intervention at any time, so it stays the same in all rows of a unit. If units start at different dates, this model can mix up their effects and is not available."
        case .tooManyPeriods(let name, let count): "“\(name)” has \(count) different times, too many for a level of each."
        case .needsUnit: "Choose the variable that names the units, so that each can have its own level."
        case .noUnitEffects: "Levels for every unit are available for linear and Poisson regression. In other models they bias the results."
        }
    }
}

/// The ordinary model behind a difference-in-differences: the same data with a few columns more.
struct BeforeAfterPlan {
    struct Period { let label: String, place: Double, isAfter: Bool }
    /// More than this cannot be told apart in a plot, so times are then put together.
    static let mostPeriods = 60

    let form: BeforeAfterForm
    let specification: ModelSpecification
    let columns: [DataColumn]
    /// For each row of the data; nil in rows that are not complete.
    let isTreated: [Bool?], isAfter: [Bool?], periodOfRow: [Int?]
    /// In order. Empty if there are too many.
    let periods: [Period]
    /// Poisson with levels for units: units without any event.
    let unitsWithoutEvents: Int
    private let source: ModelSpecification

    init(_ form: BeforeAfterForm, _ spec: ModelSpecification, _ columns: [DataColumn]) throws {
        func stop(_ problem: BeforeAfterProblem) -> ModelError { .beforeAfter(problem) }
        func column(_ id: Int) -> DataColumn { columns.first { $0.id == id }! }
        guard spec.family.supportsBeforeAfter, spec.effects == .none else { throw stop(.unsupported) }
        let others = [spec.outcome] + spec.predictors.map(\.column) + (spec.family.isCount ? [spec.exposure].compactMap { $0 } : [])
        for (k, id) in form.columns.enumerated() where others.contains(id) || form.columns.prefix(k).contains(id) { throw ModelError.usedTwice(column(id).name) }
        let group = column(form.group), time = column(form.time)
        guard group.kind == .binary, group.levels.contains(form.treated) else { throw stop(.groupNeedsTwoValues(group.name)) }
        if form.hasUnitEffects {
            guard spec.family.supportsUnitEffects else { throw stop(.noUnitEffects) }
            guard form.unit != nil else { throw stop(.needsUnit) }
        }

        let used = (others + form.columns + [spec.cluster].compactMap { $0 } + spec.alsoComplete).map { column($0).levelIndices }
        let rows = group.cells.indices, complete = rows.filter { i in used.allSatisfy { $0[i] != nil } }
        let levels = group.levelIndices, treatedLevel = group.levels.firstIndex(of: form.treated)
        var isTreated = [Bool?](repeating: nil, count: rows.count), isAfter = isTreated, periodOfRow = [Int?](repeating: nil, count: rows.count), periods: [Period] = []
        for i in complete { isTreated[i] = levels[i] == treatedLevel }

        let timeline = try Self.timeline(time, start: form.start, after: form.after, complete: complete, needsPeriods: form.hasPeriodEffects)
        (isAfter, periodOfRow, periods) = (timeline.isAfter, timeline.periodOfRow, timeline.periods)

        for treated in [true, false] {
            for after in [false, true] where !complete.contains(where: { isTreated[$0] == treated && isAfter[$0] == after }) {
                throw stop(.nothing(inGroup: "\(group.name) = \(group.levels.first { ($0 == form.treated) == treated }!)", isAfter: after))
            }
        }
        let units = form.unit.map(column), unitOfRow = units?.levelIndices ?? []
        var unitsWithoutEvents: Set<Int> = []
        if let units {
            var own: [Int: Bool] = [:], events: [Int: Double] = [:]
            let outcome = column(spec.outcome).numbers
            for i in complete {
                let unit = unitOfRow[i]!
                if let before = own[unit], before != isTreated[i]! { throw stop(.groupChanges(group: group.name, unit: units.name, example: units.levels[unit])) }
                own[unit] = isTreated[i]!
                events[unit, default: 0] += outcome?[i] ?? 0
            }
            if form.hasUnitEffects, spec.family == .poisson { unitsWithoutEvents = Set(events.filter { $0.value == 0 }.keys) }
        }

        // The columns that the ordinary model needs besides the user's.
        let next = (columns.map(\.id).max() ?? 0) + 1, reference = group.levels.first { $0 != form.treated }!
        func make(_ k: Int, _ name: String, _ kind: ColumnKind, _ cell: (Int) -> Cell?) -> DataColumn {
            var c = DataColumn(id: next + k, name: name, cells: rows.map { cell($0) ?? .empty })
            c.setKind(kind)
            return c
        }
        func isUsed(_ i: Int) -> Bool { isTreated[i] != nil && !(form.hasUnitEffects && unitsWithoutEvents.contains(unitOfRow[i]!)) }
        var extra = [make(0, "\(group.name) × After", .numeric) { isUsed($0) ? .number(isTreated[$0]! && isAfter[$0]! ? 1 : 0) : nil }]
        var chosen = [ModelSpecification.Predictor(column: next)]
        if form.hasPeriodEffects {
            extra.append(make(1, time.name, periods.count == 2 ? .binary : .categorical) { periodOfRow[$0].map { .text(periods[$0].label) } })
        } else { extra.append(make(1, "Period", .binary) { isAfter[$0].map { .text($0 ? "After" : "Before") } }) }
        let times = ModelSpecification.Predictor(column: next + 1, reference: form.hasPeriodEffects ? periods[0].label : "Before")
        var last: [ModelSpecification.Predictor] = []
        if form.hasUnitEffects, let units {
            extra.append(make(2, units.name, .categorical) { i in isUsed(i) ? .text(units.levels[unitOfRow[i]!]) : nil })
            let first = complete.first { isUsed($0) }.map { units.levels[unitOfRow[$0]!] }
            last = [.init(column: next + 2, reference: first)]
        } else { chosen.append(.init(column: group.id, reference: reference)) }
        chosen += (form.hasPeriodEffects ? [] : [times]) + spec.predictors + (form.hasPeriodEffects ? [times] : []) + last
        var plain = spec
        (plain.beforeAfter, plain.predictors) = (nil, chosen)
        (plain.comparisonParts, plain.comparisonGroup, plain.unitEffects) = (Set(extra.map(\.id)), group.id, form.hasUnitEffects ? next + 2 : nil)
        (self.form, specification, self.columns, source) = (form, plain, columns + extra, spec)
        (self.isTreated, self.isAfter, self.periodOfRow, self.periods, self.unitsWithoutEvents) = (isTreated, isAfter, periodOfRow, periods, unitsWithoutEvents.count)
    }

    /// Which rows lie after the start, and the period of each.
    static func timeline(_ time: DataColumn, start: Double?, after: String?, complete: [Int], needsPeriods: Bool) throws -> (isAfter: [Bool?], periodOfRow: [Int?], periods: [Period]) {
        func stop(_ problem: BeforeAfterProblem) -> ModelError { .beforeAfter(problem) }
        var isAfter = [Bool?](repeating: nil, count: time.cells.count), periodOfRow = [Int?](repeating: nil, count: time.cells.count), periods: [Period] = []
        switch time.kind {
        case .binary, .categorical:
            guard let after, let place = time.levels.firstIndex(of: after) else { throw stop(.noStart(time.name)) }
            guard time.kind == .binary else { throw stop(.unsuitableTime(time.name)) }
            let own = time.levelIndices
            for i in complete { isAfter[i] = own[i] == place; periodOfRow[i] = own[i] == place ? 1 : 0 }
            periods = [Period(label: time.levels[1 - place], place: 0, isAfter: false), Period(label: after, place: 1, isAfter: true)]
        case .date, .numeric:
            guard let start else { throw stop(.noStart(time.name)) }
            let isDate = time.kind == .date
            let times: [Double?] = isDate ? time.cells.map { if case .date(let d) = $0 { d.serial } else { nil } } : time.numbers!
            let known = Set(complete.map { times[$0]! }).sorted()
            let (period, first) = Self.periods(known, isDate: isDate, start: start)
            for i in complete { isAfter[i] = times[i]! >= first }
            let keys = known.map { t in period.map { Double($0.index(of: t)) } ?? t }, distinct = Set(keys).sorted()
            if distinct.count <= Self.mostPeriods {
                let place = Dictionary(uniqueKeysWithValues: distinct.enumerated().map { ($1, $0) })
                for i in complete { periodOfRow[i] = place[period.map { Double($0.index(of: times[i]!)) } ?? times[i]!] }
                periods = distinct.map { key in
                    guard let period else { return Period(label: isDate ? ExcelDate(serial: key).description : Self.text(key), place: key, isAfter: key >= first) }
                    return Period(label: period.name(of: Int(key)), place: period.start(of: Int(key)), isAfter: period.start(of: Int(key)) >= first)
                }
            } else if needsPeriods { throw stop(.tooManyPeriods(time.name, distinct.count)) }
        case .empty: throw stop(.unsuitableTime(time.name))
        }
        return (isAfter, periodOfRow, periods)
    }

    static func text(_ x: Double) -> String { x == x.rounded() && abs(x) < 1e15 ? String(Int64(x)) : "\(x)" }

    /// The period that dates are put together by: the longest in which every one has its own, or else the shortest that leaves few enough.
    static func period(_ known: [Double]) -> TimePeriod? {
        if known.count <= mostPeriods { return TimePeriod.allCases.reversed().first { p in Set(known.map(p.index)).count == known.count } }
        return TimePeriod.allCases.first { p in Set(known.map(p.index)).count <= mostPeriods } ?? .year
    }

    /// The same, and the first time that counts as after.
    private static func periods(_ known: [Double], isDate: Bool, start: Double) -> (TimePeriod?, Double) {
        guard isDate, let p = period(known) else { return (nil, start) }
        return (p, known.count <= mostPeriods ? p.start(of: p.index(of: start)) : start)
    }

    /// The same model with levels for every period and further numbers of 0 for the rows of the group without the intervention, for (279) and (280).
    func check(_ values: [(name: String, value: (_ row: Int) -> Double)]) throws -> (ModelSpecification, [DataColumn], ids: [Int]) {
        var form = form
        form.hasPeriodEffects = true
        let base = try BeforeAfterPlan(form, source, Array(columns.prefix { !specification.comparisonParts!.contains($0.id) }))
        var spec = base.specification, all = base.columns, ids: [Int] = []
        for (k, v) in values.enumerated() {
            let id = base.columns.map(\.id).max()! + 1 + k
            var c = DataColumn(id: id, name: v.name, cells: isTreated.indices.map { i in isTreated[i].map { .number($0 ? v.value(i) : 0) } ?? .empty })
            c.setKind(.numeric)
            all.append(c)
            ids.append(id)
            spec.predictors.insert(.init(column: id), at: k)
        }
        spec.comparisonParts!.formUnion(ids)
        return (spec, all, ids)
    }
}

/// What a difference-in-differences says about the intervention.
public struct BeforeAfterResult: Sendable, Codable {
    public struct Effect: Sendable, Codable {
        public let value: Double, standardError: Double, statistic: Double, pValue: Double, lower: Double, upper: Double
        /// Of the t distribution; nil for the normal one.
        public let degreesOfFreedom: Int?

        init(_ value: Double, _ error: Double, df: Int?) {
            let t = value / error, margin = error * (df.map { Distributions.studentTwoSidedQuantile(0.05, df: Double($0)) } ?? Distributions.normalQuantile(0.975))
            (self.value, standardError, statistic, degreesOfFreedom) = (value, error, t, df)
            pValue = df.map { Distributions.studentTwoSidedP(t, df: Double($0)) } ?? Distributions.normalTwoSidedP(t)
            (lower, upper) = (value - margin, value + margin)
        }
    }
    /// One of the four combinations of group and time.
    public struct Cell: Sendable, Codable {
        public let isTreated: Bool, isAfter: Bool, rows: Int
        /// Of the outcome, or of its rate if there is an exposure.
        public let mean: Double
    }
    public struct Period: Sendable, Codable, Identifiable {
        public let id: Int
        public let label: String, place: Double, isAfter: Bool
        /// The means of both groups, and what the treated one was expected to have without the intervention.
        public let treated: Double?, others: Double?, expected: Double?
    }

    public let form: BeforeAfterForm
    public let groupName: String
    public let untreated: String
    /// The coefficient b₃ of (275), and the average effect on the treated, (276).
    public let coefficient: Effect, effect: Effect
    /// The mean expected for the rows with the intervention if they had not had it.
    public let expected: Double
    /// Counts only, (277).
    public let ratio: Effect?
    public let cells: [Cell]
    public let periods: [Period]
    public let treatedUnits: Int?, otherUnits: Int?
    /// Units with rows only before or only after, and those without any event, which are left out.
    public let oneSidedUnits: Int, unitsWithoutEvents: Int
    /// Clusters in the smaller of the two groups.
    public let fewestClusters: Int?
    /// The number of periods before the start in which both groups have rows.
    public let periodsBefore: Int
    /// Whether the gap between the groups was the same in all periods before, (279), and how much it changed from one to the next, (280).
    public let gapTest: SignificanceTest?, gapTrend: Effect?
    /// With fewer clusters than this in the smaller group for each of its coefficients, (279) finds differences that are not there. From the trials in Docs/Maths.md, section 34.
    public static let clustersPerCoefficient = 5
    public var canTrustGapTest: Bool {
        guard let gapTest, gapTest.pValue.isFinite else { return false }
        return fewestClusters.map { $0 >= Self.clustersPerCoefficient * (periodsBefore - 1) } ?? true
    }

    init(_ plan: BeforeAfterPlan, _ fit: FittedModel, _ source: [DataColumn], fitting: (ModelSpecification, [DataColumn]) throws -> FittedModel) throws {
        let design = fit.design, x = design.x, b = fit.parameters, v = fit.covariance, rows = design.rows, family = fit.family
        let response = family == .linear ? SingleResponse.identity : SingleResponse(family)!
        let df = fit.inferenceDF, place = design.terms[0].columns.lowerBound
        func name(_ id: Int) -> DataColumn { source.first { $0.id == id }! }
        form = plan.form
        groupName = name(form.group).name
        untreated = name(form.group).levels.first { $0 != plan.form.treated }!
        coefficient = Effect(b[place], v[place, place].squareRoot(), df: df)

        // (276)
        let treatedRows = rows.indices.filter { x[$0, place] == 1 }, count = Double(treatedRows.count), weights = design.exposure
        var gradient = [Double](repeating: 0, count: b.count), total = 0.0, without = [Double](repeating: 0, count: rows.count), base = 0.0
        for i in treatedRows {
            var eta = weights.map { log($0[i]) } ?? 0
            for j in 0..<x.columns { eta += x[i, j] * b[j] }
            let other = eta - b[place], slope = response.slope(eta), slope0 = response.slope(other)
            without[i] = response.mean(other)
            base += without[i]
            total += response.mean(eta) - without[i]
            for j in 0..<x.columns { gradient[j] += (slope - (j == place ? 0 : slope0)) * x[i, j] }
        }
        expected = base / count
        var variance = 0.0
        for i in 0..<x.columns { for j in 0..<x.columns where gradient[i] != 0 && gradient[j] != 0 { variance += gradient[i] * v[i, j] * gradient[j] } }
        // In linear regression this is the coefficient itself.
        effect = family == .linear ? coefficient : Effect(total / count, variance.squareRoot() / count, df: df)
        ratio = family.isCount ? coefficient.exponential : nil

        func mean(_ own: [Int], _ values: [Double]) -> Double? {
            own.isEmpty ? nil : own.reduce(0) { $0 + values[$1] } / (weights.map { w in own.reduce(0) { $0 + w[$1] } } ?? Double(own.count))
        }
        let isTreated = rows.map { plan.isTreated[$0]! }, isAfter = rows.map { plan.isAfter[$0]! }
        cells = [true, false].flatMap { t in [false, true].map { a in
            let own = rows.indices.filter { isTreated[$0] == t && isAfter[$0] == a }
            return Cell(isTreated: t, isAfter: a, rows: own.count, mean: mean(own, design.y) ?? .nan)
        } }
        var members = [[Int]](repeating: [], count: plan.periods.count)
        if !plan.periods.isEmpty { for (i, r) in rows.enumerated() { members[plan.periodOfRow[r]!].append(i) } }
        let periods = plan.periods.enumerated().map { k, p in
            Period(id: k, label: p.label, place: p.place, isAfter: p.isAfter, treated: mean(members[k].filter { isTreated[$0] }, design.y), others: mean(members[k].filter { !isTreated[$0] }, design.y),
                   expected: mean(members[k].filter { x[$0, place] == 1 }, without))
        }
        self.periods = periods

        if let id = plan.form.unit {
            let units = name(id).levelIndices
            var seen: [Int: (treated: Bool, before: Bool, after: Bool)] = [:]
            for (i, r) in rows.enumerated() {
                let old = seen[units[r]!] ?? (isTreated[i], false, false)
                seen[units[r]!] = (isTreated[i], old.before || !isAfter[i], old.after || isAfter[i])
            }
            treatedUnits = seen.values.count { $0.treated }
            otherUnits = seen.values.count { !$0.treated }
            oneSidedUnits = seen.values.count { !$0.before || !$0.after }
        } else { (treatedUnits, otherUnits, oneSidedUnits) = (nil, nil, 0) }
        unitsWithoutEvents = plan.unitsWithoutEvents
        fewestClusters = design.clusterCount.map { _ in [true, false].map { t in Set(design.clusters.indices.filter { isTreated[$0] == t }.map { design.clusters[$0] }).count }.min()! }

        // (279) and (280)
        let before = periods.filter { !$0.isAfter && $0.treated != nil && $0.others != nil }.map(\.id)
        periodsBefore = before.count
        guard before.count >= 3 else { (gapTest, gapTrend) = (nil, nil); return }
        /// Nil if the model has no estimates, as when a period has no events.
        func attempt(_ values: [(name: String, value: (Int) -> Double)]) throws -> (FittedModel, [Int])? {
            do {
                let (spec, columns, ids) = try plan.check(values), fit = try fitting(spec, columns)
                return (fit, fit.design.terms.filter { ids.contains($0.id) }.map(\.columns.lowerBound))
            } catch let error as CancellationError { throw error } catch { return nil }
        }
        let last = before.last!, period = plan.periodOfRow
        /// Steps from the last period before the start, (280).
        func steps(_ row: Int) -> Double { let p = period[row]!; return p <= last ? Double(before.count { $0 <= p } - before.count) : 0 }
        gapTrend = try attempt([("Gap", steps)]).map { fit, places in
            Effect(fit.parameters[places[0]], fit.covariance[places[0], places[0]].squareRoot(), df: fit.inferenceDF)
        }
        let leads = before.dropLast()
        guard design.clusterCount.map({ $0 > leads.count }) ?? true,
              let (full, places) = try attempt(leads.map { p in ("Gap in \(periods[p].label)", { period[$0] == p ? 1 : 0 }) }) else { gapTest = nil; return }
        if let clusters = full.design.clusterCount { gapTest = ClusterCovariance.test(places, full.parameters, full.covariance, clusters: clusters, backend: LinearAlgebra.defaultBackend) }
        else if let df = full.inferenceDF { gapTest = ClusterCovariance.test(places, full.parameters, full.covariance, clusters: df + 1, backend: LinearAlgebra.defaultBackend) }
        else { gapTest = try attempt([]).map { SignificanceTest(likelihoodRatio: 2 * (full.logLikelihood - $0.0.logLikelihood), df: places.count) } }
    }
}

extension BeforeAfterResult.Effect {
    /// e to the power of the effect, with its limits. The test stays that of the effect.
    var exponential: Self { Self(value: exp(value), standardError: exp(value) * standardError, statistic: statistic, pValue: pValue, lower: exp(lower), upper: exp(upper), degreesOfFreedom: degreesOfFreedom) }
    private init(value: Double, standardError: Double, statistic: Double, pValue: Double, lower: Double, upper: Double, degreesOfFreedom: Int?) {
        (self.value, self.standardError, self.statistic, self.pValue) = (value, standardError, statistic, pValue)
        (self.lower, self.upper, self.degreesOfFreedom) = (lower, upper, degreesOfFreedom)
    }
}
