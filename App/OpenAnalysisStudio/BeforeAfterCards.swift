import Charts
import OASCore
import OASData
import OASModels
import SwiftUI

/// The choices for a difference-in-differences on the Model screen. Shown only if every selected model can have it.
struct BeforeAfterCard: View {
    @Binding var draft: ModelDraft
    let variables: [Variable]

    private var choice: BeforeAfterChoice { draft.chosenComparison ?? BeforeAfterChoice() }

    var body: some View {
        if draft.offersBeforeAfter {
            Card(title: "Before and after with a comparison group (optional)") {
                note("For an intervention that only some places, people or other units got. It compares how much they changed with how much the others changed over the same time. This is called a difference-in-differences.")
                if draft.effects != .none {
                    note("Not available together with random effects.")
                } else {
                    Toggle("Estimate the effect of an intervention", isOn: Binding { draft.chosenComparison != nil } set: { draft.setComparison($0 ? BeforeAfterChoice() : nil) })
                    if draft.chosenComparison != nil { choices }
                }
            }
        }
    }

    @ViewBuilder private var choices: some View {
        RolePicker(title: "Which units get it", none: "Choose…", variables: free { $0.column.kind == .binary }, selection: choice.group) { v in
            // Suggest the value only where the coding makes it obvious.
            change { ($0.group, $0.treated) = (v?.id, v?.column.levels.first { ["1", "yes", "true"].contains($0.lowercased()) }) }
        }
        if let id = choice.group {
            Picker("Gets it when the value is", selection: Binding { choice.treated } set: { value in change { $0.treated = value } }) {
                ForEach(variables[id].column.levels, id: \.self) { Text($0).tag(Optional($0)) }
            }
            .pickerStyle(.segmented)
            .fixedSize()
        }
        note("It has two values, and every row of a unit has the same one, also in the rows from before the start.")
        RolePicker(title: "Time", none: "Choose…", variables: free(BeforeAfterChoice.canBeTime), selection: choice.time) { v in
            change { ($0.time, $0.start, $0.after) = (v?.id, nil, v?.column.kind != .binary ? nil : v?.column.levels.first { ["after", "1", "yes", "true"].contains($0.lowercased()) }) }
        }
        if let id = choice.time {
            if variables[id].column.kind == .binary {
                Picker("After the start when the value is", selection: Binding { choice.after } set: { value in change { $0.after = value } }) {
                    ForEach(variables[id].column.levels, id: \.self) { Text($0).tag(Optional($0)) }
                }
                .pickerStyle(.segmented)
                .fixedSize()
            } else {
                StartPicker(column: variables[id].column, start: Binding { choice.start } set: { value in change { $0.start = value } })
            }
        }
        RolePicker(title: "Unit", none: "None: every row is another unit", variables: free(ModelDraft.canBeCluster), selection: choice.unit) { v in change { $0.unit = v?.id } }
        note("The place, person or other unit that is seen again and again. The standard errors then allow for its rows being alike. You can change that under Related rows.")
        Toggle("A level for every period, instead of one before and one after", isOn: Binding { choice.hasPeriodLevels } set: { value in change { $0.hasPeriodLevels = value } })
        if draft.offersUnitLevels {
            Toggle("A level for every unit, instead of one for each group", isOn: Binding { choice.hasUnitLevels } set: { value in change { $0.hasUnitLevels = value } })
                .disabled(choice.unit == nil && !choice.hasUnitLevels)
        }
        note("Add explanatory variables only if the intervention itself cannot have changed them.")
    }

    /// Suitable variables without another role.
    private func free(_ isSuitable: (Variable) -> Bool) -> [Variable] {
        variables.filter { isSuitable($0) && $0.id != draft.outcome && $0.id != draft.exposure }
    }

    /// A variable can have only one of the three roles, so a new role ends the old one.
    private func change(_ edit: (inout BeforeAfterChoice) -> Void) {
        var new = choice
        let old = new
        edit(&new)
        for id in [new.group != old.group ? new.group : nil, new.time != old.time ? new.time : nil, new.unit != old.unit ? new.unit : nil].compactMap({ $0 }) {
            if new.group == id, old.group == id { (new.group, new.treated) = (nil, nil) }
            if new.time == id, old.time == id { (new.time, new.start, new.after) = (nil, nil, nil) }
            if new.unit == id, old.unit == id { new.unit = nil }
        }
        draft.setComparison(new)
    }

    private func note(_ text: LocalizedStringKey) -> some View {
        Text(text).font(.note).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
    }
}

/// The first time with the intervention, from the times in the data.
struct StartPicker: View {
    let column: DataColumn
    @Binding var start: Double?
    @State private var starts: [(label: String, place: Double)] = []

    private struct Source: Equatable { let id: DataColumn.ID, kind: ColumnKind }

    var body: some View {
        Picker("First time with it", selection: $start) {
            Text("Choose…").tag(Double?.none)
            ForEach(starts, id: \.place) { Text($0.label).tag(Optional($0.place)) }
        }
        .fixedSize()
        .task(id: Source(id: column.id, kind: column.kind)) { starts = BeforeAfterForm.starts(column) }
    }
}

extension FittedModel {
    /// Without the levels of single units, of which there can be hundreds.
    var shownCoefficients: [Estimate] { coefficients.filter { !isUnitLevel($0) } }

    var unitLevelNote: String? {
        let count = coefficients.count - shownCoefficients.count
        return count == 0 ? nil : String(localized: "The levels of \(count + 1) units are in the model but not in this table.")
    }
}

extension BeforeAfterResult {
    var treatedName: String { "\(groupName) = \(form.treated)" }
    var untreatedName: String { "\(groupName) = \(untreated)" }

    func outcomeTitle(_ fit: FittedModel) -> String {
        if fit.family.isBinary { return String(localized: "Share with \(fit.outcomeName) = \(fit.specification.event ?? "")") }
        return fit.design.exposureName.map { String(localized: "\(fit.outcomeName) per unit of \($0)") } ?? String(localized: "Average \(fit.outcomeName)")
    }

    /// With an exposure the averages are rates, but the expected value and the effect are counts per row.
    func expectedLine(_ fit: FittedModel) -> String {
        let value = Format.number(expected)
        return fit.design.exposureName == nil ? String(localized: "The model expects \(value) for \(treatedName) after the start without the intervention.")
            : String(localized: "For \(treatedName) after the start, the model expects \(value) \(fit.outcomeName) in each row on average without the intervention.")
    }

    func effects(_ fit: FittedModel) -> [(name: String, effect: Effect)] {
        var rows = [(name: fit.family.isBinary ? String(localized: "Average effect on the probability") : fit.design.exposureName == nil ? String(localized: "Average effect on \(fit.outcomeName)") : String(localized: "Average effect on \(fit.outcomeName) per row"), effect: effect)]
        if let ratio { rows.append((name: String(localized: "Effect ratio"), effect: ratio)) }
        return rows
    }

    private func p(_ value: Double) -> String { value < 0.001 ? "p < 0.001" : "p = \(Format.p(value))" }

    /// The result in words: the effect, what it rests on, and what the time before the start says about that.
    func lines(_ fit: FittedModel) -> [String] { [effectLine(fit), assumption] + checks(fit) + warnings }

    func effectLine(_ fit: FittedModel) -> String {
        let isClear = effect.pValue < 0.05, e = effect, tail = "\(p(ratio?.pValue ?? e.pValue))"
        if let r = ratio {
            let share = Format.percent(abs(r.value - 1)), limits = "\(Format.ratio(r.lower)) to \(Format.ratio(r.upper))"
            let isSure = r.pValue < 0.05
            if !isSure { return String(localized: "It is not clear from these data whether the intervention changed \(fit.outcomeName): the effect ratio is \(Format.ratio(r.value)), with 95% limits of \(limits) (\(tail)).") }
            return r.value < 1 ? String(localized: "Where \(treatedName), \(fit.outcomeName) was \(share) lower after the start than expected without the intervention: an effect ratio of \(Format.ratio(r.value)), with 95% limits of \(limits) (\(tail)).")
                : String(localized: "Where \(treatedName), \(fit.outcomeName) was \(share) higher after the start than expected without the intervention: an effect ratio of \(Format.ratio(r.value)), with 95% limits of \(limits) (\(tail)).")
        }
        if fit.family.isBinary {
            let event = "\(fit.outcomeName) = \(fit.specification.event ?? "")", size = Format.number(100 * abs(e.value)), limits = "\(Format.number(100 * e.lower)) to \(Format.number(100 * e.upper))"
            if !isClear { return String(localized: "It is not clear from these data whether the intervention changed the probability of \(event): the estimate is \(Format.number(100 * e.value)) percentage points, with 95% limits of \(limits) (\(tail)).") }
            return e.value < 0 ? String(localized: "Where \(treatedName), the probability of \(event) was \(size) percentage points lower after the start than expected without the intervention (95% limits of the change: \(limits); \(tail)).")
                : String(localized: "Where \(treatedName), the probability of \(event) was \(size) percentage points higher after the start than expected without the intervention (95% limits of the change: \(limits); \(tail)).")
        }
        let limits = "\(Format.number(e.lower)) to \(Format.number(e.upper))", size = Format.number(abs(e.value))
        if !isClear { return String(localized: "It is not clear from these data whether the intervention changed \(fit.outcomeName): the estimate is \(Format.number(e.value)), with 95% limits of \(limits) (\(tail)).") }
        return e.value < 0 ? String(localized: "Where \(treatedName), \(fit.outcomeName) was \(size) lower after the start than expected without the intervention (95% limits of the change: \(limits); \(tail)).")
            : String(localized: "Where \(treatedName), \(fit.outcomeName) was \(size) higher after the start than expected without the intervention (95% limits of the change: \(limits); \(tail)).")
    }

    var assumption: String {
        ratio == nil && coefficient.value == effect.value
            ? String(localized: "This is the effect of the intervention only if both groups would have changed by the same amount without it, and if nothing else happened to only one of them.")
            : String(localized: "This is the effect of the intervention only if both groups would have changed alike without it, on the scale of the model, and if nothing else happened to only one of them.")
    }

    func checks(_ fit: FittedModel) -> [String] {
        var lines: [String] = []
        if let t = gapTrend {
            lines.append(t.pValue < 0.05
                ? String(localized: "The groups were already moving apart or together before the start (\(p(t.pValue))). The effect may then be wrong, because this could have gone on without the intervention.")
                : String(localized: "Before the start, the gap between the groups shows no clear trend (\(p(t.pValue))). That does not prove that they would have changed alike afterwards: with few units, a real difference is often missed."))
        }
        if let g = gapTest, canTrustGapTest {
            lines.append(g.pValue < 0.05 ? String(localized: "The gap between the groups was not the same in all periods before the start (\(p(g.pValue))).")
                : String(localized: "No clear difference in the gap between the periods before the start (\(p(g.pValue)))."))
        } else if gapTrend != nil { lines.append(String(localized: "There are too few units for a sound test of every single period before the start.")) }
        if gapTrend == nil { lines.append(String(localized: "There are fewer than three periods before the start, so the data cannot show whether the groups changed alike before it.")) }
        return lines
    }

    var warnings: [String] {
        var lines: [String] = []
        if let n = fewestClusters, n < Design.enoughWithCategory { lines.append(String(localized: "The smaller group has only \(n) groups of related rows. With fewer than about \(Design.enoughWithCategory), the limits are often much too narrow and the p-values too small.")) }
        if oneSidedUnits > 0 { lines.append(String(localized: "\(oneSidedUnits) units have rows only before or only after the start. If units left or joined because of the intervention, the effect is wrong.")) }
        if unitsWithoutEvents > 0 { lines.append(String(localized: "\(unitsWithoutEvents) units without any event were left out, because a level of their own explains them fully.")) }
        return lines
    }
}

/// What a difference-in-differences says, above the ordinary results.
struct BeforeAfterResultCards: View {
    let fit: FittedModel
    let result: BeforeAfterResult

    var body: some View {
        Card(title: "Effect of the intervention") {
            Text(result.effectLine(fit)).font(.title3).fixedSize(horizontal: false, vertical: true).textSelection(.enabled)
            NumberTable(name: "Effect", headers: ["Estimate", "Std. error", fit.inferenceDF != nil ? "t" : "z", "p-value", "95% low", "95% high"],
                        rows: result.effects(fit).enumerated().map { k, row in
                            .init(id: k, name: row.name, values: [Format.number(row.effect.value), Format.number(row.effect.standardError), Format.statistic(row.effect.statistic), Format.p(row.effect.pValue),
                                                                  Format.number(row.effect.lower), Format.number(row.effect.upper)], isSignificant: row.effect.pValue < 0.05)
                        })
            if result.ratio != nil { note("An effect ratio of 0.80 means 20% fewer than expected. For crashes it is known as the crash modification factor (CMF).") }
            note(result.assumption)
            ForEach(result.checks(fit), id: \.self) { note($0) }
            ForEach(result.warnings, id: \.self) { text in
                Label { Text(text).fixedSize(horizontal: false, vertical: true) } icon: { Image(systemName: "exclamationmark.triangle").foregroundStyle(.orange) }.font(.note)
            }
        }
        if result.periods.count > 1 {
            PlotCard(title: "Both groups over time", fileName: String(localized: "Before and after"), plot: BeforeAfterPlot(result: result, outcome: result.outcomeTitle(fit))) {
                PlotNote("Averages of the data. The dashed line is what the model expects for the group with the intervention if it had not had it. The effect is the distance between the two lines after the start.")
            }
        }
        Card(title: "Averages before and after") {
            NumberTable(name: "Group", headers: ["Before", "After", "Change"], rows: [true, false].enumerated().map { k, treated in
                let own = result.cells.filter { $0.isTreated == treated }, before = own.first { !$0.isAfter }!, after = own.first(where: \.isAfter)!
                let units = treated ? result.treatedUnits : result.otherUnits, rows = before.rows + after.rows
                return .init(id: k, name: treated ? result.treatedName : result.untreatedName, detail: units.map { String(localized: "\($0) units, \(rows) rows") } ?? String(localized: "\(rows) rows"),
                             values: [Format.number(before.mean), Format.number(after.mean), Format.number(after.mean - before.mean)])
            })
            note("\(result.outcomeTitle(fit)), straight from the data. \(result.expectedLine(fit))")
        }
    }

    private func note(_ text: String) -> some View { Text(text).font(.note).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true).textSelection(.enabled) }
}

/// The averages of both groups at each time, and what the group with the intervention was expected to have without it.
struct BeforeAfterPlot: View {
    let result: BeforeAfterResult
    let outcome: String

    private struct Point: Identifiable { let id: Int, y: Double }

    private func points(_ value: (BeforeAfterResult.Period) -> Double?) -> [Point] { result.periods.compactMap { p in value(p).map { Point(id: p.id, y: $0) } } }

    var body: some View {
        let periods = result.periods, step = max(1, Int((Double(periods.count) / 7).rounded(.up)))
        let names = [result.treatedName, result.untreatedName, String(localized: "Expected without it")]
        Chart {
            if let first = periods.first(where: \.isAfter) {
                RuleMark(x: .value("Time", Double(first.id) - 0.5)).foregroundStyle(.secondary).lineStyle(StrokeStyle(lineWidth: 1, dash: [4, 4]))
            }
            line(points(\.others), names[1], [])
            line(points(\.expected), names[2], [5, 3])
            line(points(\.treated), names[0], [])
        }
        .chartForegroundStyleScale(domain: names, range: [Color.blue, .secondary, .orange])
        .chartXScale(domain: -0.5...(Double(periods.count) - 0.5))
        .chartYScale(domain: .automatic(includesZero: false))
        .plotAxes(x: "\(String(localized: "Time"))", y: "\(outcome)", height: 300, ticks: .places(stride(from: 0, to: periods.count, by: step).map { .init(value: Double($0), name: periods[$0].label) }))
    }

    private func line(_ points: [Point], _ name: String, _ dash: [CGFloat]) -> some ChartContent {
        ForEach(points) { p in
            LineMark(x: .value("Time", Double(p.id)), y: .value("Value", p.y), series: .value("Line", name)).foregroundStyle(by: .value("Line", name)).lineStyle(StrokeStyle(lineWidth: 2, dash: dash))
            PointMark(x: .value("Time", Double(p.id)), y: .value("Value", p.y)).foregroundStyle(by: .value("Line", name)).symbolSize(22)
        }
    }
}
