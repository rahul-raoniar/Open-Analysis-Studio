import Charts
import OASData
import OASModels
import SwiftUI

/// The choices on the Before and After screen.
struct StudyChoice: Equatable, Sendable {
    var method = CountStudyForm.Method.comparison
    var outcome: Variable.ID?
    var exposure: Variable.ID?
    var group: Variable.ID?
    var treated: String?
    var time: Variable.ID?
    var start: Double?
    var after: String?
    var unit: Variable.ID?
    enum Reference: Hashable, Sendable { case others, before, given }
    /// Empirical Bayes: a model fitted to the other units, or to all units before the start, or expected numbers from elsewhere.
    var source = Reference.others
    var isGiven: Bool { source == .given }
    var predictors: [Variable.ID] = []
    var references: [Variable.ID: String] = [:]
    var hasPeriodLevels = false
    var hasModelError = true
    var expected: Variable.ID?
    var alpha: Double?
    var length: Variable.ID?
    var variance = CountStudyForm.Variance.hauer
    var limits = CountStudyForm.Limits.logarithm
    var confidence = 0.95

    private var roles: [Variable.ID?] { [outcome, exposure, group, time, unit, expected, length] }

    static func isNumber(_ v: Variable) -> Bool { v.column.numbers != nil && v.column.kind != .empty && v.column.kind != .date }
    static func isTwoValued(_ v: Variable) -> Bool { v.column.levels.count == 2 }

    func reference(of v: Variable) -> String? { v.column.kind == .numeric ? nil : references[v.id] ?? v.column.levels.first }

    /// A variable has one role, so a new role ends the old one.
    mutating func set(_ role: WritableKeyPath<StudyChoice, Variable.ID?>, _ v: Variable?) {
        if let id = v?.id {
            for other in [\StudyChoice.outcome, \.exposure, \.group, \.time, \.unit, \.expected, \.length] where self[keyPath: other] == id { self[keyPath: other] = nil }
            predictors.removeAll { $0 == id }
        }
        self[keyPath: role] = v?.id
        func obvious(_ words: [String]) -> String? { v?.column.levels.first { words.contains($0.lowercased()) } }
        if role == \.group { treated = obvious(["1", "yes", "true", "treated"]) }
        if role == \.time { (start, after) = (nil, v?.column.kind == .binary ? obvious(["after", "1", "yes", "true"]) : nil) }
        if group == nil { treated = nil }
        if time == nil { (start, after) = (nil, nil) }
    }

    mutating func toggle(_ v: Variable) { if predictors.contains(v.id) { predictors.removeAll { $0 == v.id } } else { predictors.append(v.id) } }

    func canExplain(_ v: Variable) -> Bool { [.numeric, .binary, .categorical].contains(v.column.kind) && v.column.levels.count > 1 && !roles.contains(v.id) }

    /// Drops what no longer fits after a change of a variable's type.
    mutating func makeSuitable(_ variables: [Variable]) {
        func fits(_ id: Variable.ID?, _ test: (Variable) -> Bool) -> Bool { id.map { variables.indices.contains($0) && test(variables[$0]) } ?? true }
        if !fits(outcome, Self.isNumber) { outcome = nil }
        if !fits(exposure, Self.isNumber) { exposure = nil }
        if !fits(expected, Self.isNumber) { expected = nil }
        if !fits(length, Self.isNumber) { length = nil }
        if !fits(group, Self.isTwoValued) { (group, treated) = (nil, nil) }
        if !fits(time, BeforeAfterChoice.canBeTime) { (time, start, after) = (nil, nil, nil) }
        if !fits(unit, ModelDraft.canBeCluster) { unit = nil }
        if let id = time, variables.indices.contains(id) { if variables[id].column.kind == .binary { start = nil } else { after = nil } }
        let kept = predictors.filter { fits($0, canExplain) }
        predictors = kept
    }

    /// What is still to be chosen, or nil.
    var missing: LocalizedStringResource? {
        if outcome == nil { return "Choose the variable with the counts." }
        if time == nil { return "Choose the time." }
        if start == nil, after == nil { return "Choose when the intervention started." }
        if method == .comparison || method == .empiricalBayes && !isGiven {
            if group == nil { return "Choose the variable that says which units get the intervention." }
        }
        if group != nil, treated == nil { return "Choose the value of the units that get the intervention." }
        if method == .empiricalBayes {
            if unit == nil { return "Choose the variable that names the units." }
            if isGiven, expected == nil { return "Choose the variable with the expected numbers." }
            if isGiven, alpha == nil { return "Type the overdispersion α of the model." }
        }
        return nil
    }

    func form(_ variables: [Variable]) -> CountStudyForm? {
        guard missing == nil, let outcome, let time else { return nil }
        var form = CountStudyForm(method, outcome: outcome, time: time)
        (form.exposure, form.start, form.after, form.unit) = (exposure, start, after, unit)
        (form.group, form.treated) = (group, treated)
        (form.variance, form.limits, form.confidence) = (variance, limits, confidence)
        if method == .empiricalBayes {
            if isGiven {
                form.exposure = nil
                form.source = .given(expected: expected!, alpha: alpha!, length: length)
            } else {
                let terms = predictors.map { ModelSpecification.Predictor(column: $0, reference: reference(of: variables[$0])) }
                form.source = source == .before ? .fittedBefore(predictors: terms, hasModelError: hasModelError) : .fitted(predictors: terms, hasPeriodLevels: hasPeriodLevels, hasModelError: hasModelError)
            }
        }
        return form
    }
}

struct CountStudyScreen: View {
    @Bindable var model: AppModel
    @State private var outcome: Result<CountStudy, StudyFailure>?

    private struct StudyFailure: Error { let message: String }
    private struct Request: Equatable {
        let choice: StudyChoice, kinds: [ColumnKind], file: String
    }

    var body: some View {
        if let file = model.file {
            ScrollView {
                VStack(alignment: .leading, spacing: 18) {
                    StudyMethods(model: model)
                    StudySetup(choice: $model.study, variables: file.variables)
                    if let missing = model.study.missing {
                        hint(String(localized: missing))
                    } else {
                        switch outcome {
                        case .success(let study): CountStudyCards(study: study)
                        case .failure(let problem): hint(problem.message)
                        case nil: ProgressView().frame(maxWidth: .infinity)
                        }
                    }
                }
                .largeText()
                .frame(maxWidth: 1000)
                .padding(24)
                .frame(maxWidth: .infinity)
            }
            .navigationTitle("Before and After")
            .toolbar {
                if model.study.missing == nil, case .success(let study) = outcome {
                    ToolbarItem { ReportMenu(name: study.title, isExample: file.isExample) { ReportDocument(study) } tables: { study.tables } }
                }
            }
            .onAppear { model.study.makeSuitable(file.variables) }
            .task(id: Request(choice: model.study, kinds: file.variables.map(\.column.kind), file: file.name)) {
                guard let form = model.study.form(file.variables) else { outcome = nil; return }
                if outcome != nil { try? await Task.sleep(for: .milliseconds(150)) }
                guard !Task.isCancelled else { return }
                let columns = file.variables.map(\.column)
                let new = await Task.detached(priority: .userInitiated) { () -> Result<CountStudy, StudyFailure> in
                    do { return .success(try CountStudy(form, columns: columns)) } catch { return .failure(StudyFailure(message: error.localizedDescription)) }
                }.value
                if !Task.isCancelled { outcome = new }
            }
        } else {
            NoData(model: model).navigationTitle("Before and After")
        }
    }

    private func hint(_ text: String) -> some View {
        Card(title: "Result", symbol: "info", tint: .gray) { Label(text, systemImage: "info.circle").foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true) }
    }
}

extension CountStudyForm.Method {
    var title: LocalizedStringResource {
        switch self {
        case .totals: "Before and after only"
        case .comparison: "Comparison group"
        case .empiricalBayes: "Empirical Bayes"
        }
    }
    var use: LocalizedStringResource {
        switch self {
        case .totals: "A first look at counts before and after. Everything that changed over time counts as effect, so this cannot show what the intervention did."
        case .comparison: "Compares the change with that of similar units without the intervention. Use it if the units were not chosen because their counts were high."
        case .empiricalBayes: "For units that were chosen because their counts were high, such as crash black spots. High counts tend to fall again by themselves. A model of other units says what is usual, and takes that fall out of the effect."
        }
    }
}

/// All methods for before and after. Three work on this screen, and two are models that open on the Model screen.
private struct StudyMethods: View {
    @Bindable var model: AppModel

    var body: some View {
        Card(title: "Choose a method", symbol: "arrow.left.arrow.right.square", tint: .indigo) {
            heading("Counts of events, such as crashes, falls or infections")
            ForEach(CountStudyForm.Method.allCases, id: \.self) { method in
                let isChosen = model.study.method == method
                Button { model.study.method = method } label: {
                    row(isChosen ? "largecircle.fill.circle" : "circle", method.title, method.use, isChosen: isChosen)
                }
                .buttonStyle(.plain)
                .accessibilityAddTraits(isChosen ? .isSelected : [])
            }
            heading("Models for these and other outcomes, on the Model screen").padding(.top, 6)
            VStack(alignment: .leading, spacing: 8) {
                row("function", "Difference-in-differences", "Units with and without the intervention, seen before and after, with explanatory variables. For measurements, yes or no outcomes and counts.", isChosen: false)
                HStack(spacing: 8) {
                    Text("Open in Model for")
                    Button("a Measurement") { model.openDifferences(.linear) }
                    Button("Yes or No") { model.openDifferences(.logit) }
                    Button("a Count") { model.openDifferences(.poisson) }
                }
                .padding(.leading, 38)
            }
            HStack(alignment: .center, spacing: 12) {
                row("clock", "Interrupted time series", "One series of values over time, such as monthly admissions, with a change at a known time.", isChosen: false)
                Button("Open in Model", action: model.openInterruptedSeries).fixedSize()
            }
        }
    }

    private func heading(_ text: LocalizedStringKey) -> some View { Text(text).fontWeight(.semibold).accessibilityAddTraits(.isHeader) }

    private func row(_ symbol: String, _ title: LocalizedStringResource, _ use: LocalizedStringResource, isChosen: Bool) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 10) {
            Image(systemName: symbol).foregroundStyle(isChosen ? AnyShapeStyle(.indigo) : AnyShapeStyle(.secondary)).frame(width: 18).accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 3) {
                Text(title).fontWeight(.medium)
                Text(use).font(.note).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 0)
        }
        .padding(10)
        .background(.indigo.opacity(isChosen ? 0.13 : 0.035), in: .rect(cornerRadius: 10))
        .contentShape(.rect)
    }
}

private struct StudySetup: View {
    @Binding var choice: StudyChoice
    let variables: [Variable]

    /// Whether every unit in the data may have the intervention.
    private var canBeAll: Bool { choice.method == .totals || choice.method == .empiricalBayes && choice.isGiven }

    var body: some View {
        Card(title: "\(Text(choice.method.title))", symbol: "slider.horizontal.3", tint: .indigo) {
            RolePicker(title: "Counts", none: "Choose…", variables: variables.filter(StudyChoice.isNumber), selection: choice.outcome) { choice.set(\.outcome, $0) }
            group
            time
            RolePicker(title: "Unit", none: choice.method == .empiricalBayes ? "Choose…" : "None: take all rows of a group together", variables: variables.filter(ModelDraft.canBeCluster), selection: choice.unit) { choice.set(\.unit, $0) }
            note("The place, person or other unit that was counted again and again.")
            if !(choice.method == .empiricalBayes && choice.isGiven) {
                RolePicker(title: "Exposure (optional)", none: "None: every row covers the same", variables: variables.filter(StudyChoice.isNumber), selection: choice.exposure) { choice.set(\.exposure, $0) }
                note("How long or how much each row was observed, such as months or residents.")
            }
        }
        if choice.method == .empiricalBayes { reference }
        Card(title: "Limits", symbol: "slider.horizontal.3", tint: .gray) {
            Picker("Confidence", selection: $choice.confidence) { ForEach([0.9, 0.95, 0.99], id: \.self) { Text($0.formatted(.percent)).tag($0) } }.pickerStyle(.segmented).fixedSize()
            Picker("Limits of the ratio", selection: $choice.limits) {
                Text("On the log scale (recommended)").tag(CountStudyForm.Limits.logarithm)
                Text("Estimate ± standard errors").tag(CountStudyForm.Limits.normal)
            }
            .fixedSize()
            Picker("Variance formula", selection: $choice.variance) {
                Text("Hauer (1997)").tag(CountStudyForm.Variance.hauer)
                Text("Highway Safety Manual (2010)").tag(CountStudyForm.Variance.manual)
            }
            .fixedSize()
            note("The formula changes the standard error, and the limits if they are not on the log scale. The ratio stays the same. This app is independent and not endorsed by AASHTO, the publisher of the manual.")
        }
    }

    @ViewBuilder private var group: some View {
        RolePicker(title: "Which units get the intervention", none: canBeAll ? "None: all of them" : "Choose…", variables: variables.filter(StudyChoice.isTwoValued), selection: choice.group) { choice.set(\.group, $0) }
        if let id = choice.group, variables.indices.contains(id) {
            Picker("They have the value", selection: $choice.treated) { ForEach(variables[id].column.levels, id: \.self) { Text($0).tag(Optional($0)) } }.pickerStyle(.segmented).fixedSize()
            note(canBeAll ? "The same in all rows of a unit, also in those from before the start. The other units are left out." : "The same in all rows of a unit, also in those from before the start.")
        }
    }

    @ViewBuilder private var time: some View {
        RolePicker(title: "Time", none: "Choose…", variables: variables.filter(BeforeAfterChoice.canBeTime), selection: choice.time) { choice.set(\.time, $0) }
        if let id = choice.time, variables.indices.contains(id) {
            if variables[id].column.kind == .binary {
                Picker("After the start when the value is", selection: $choice.after) { ForEach(variables[id].column.levels, id: \.self) { Text($0).tag(Optional($0)) } }.pickerStyle(.segmented).fixedSize()
            } else { StartPicker(column: variables[id].column, start: $choice.start) }
        }
    }

    private var reference: some View {
        Card(title: "What is usual for such units", symbol: "function", tint: .teal) {
            Picker("Expected numbers", selection: $choice.source) {
                Text("The other units, before and after the start").tag(StudyChoice.Reference.others)
                Text("All units before the start").tag(StudyChoice.Reference.before)
                Text("A model made elsewhere").tag(StudyChoice.Reference.given)
            }
            .pickerStyle(.radioGroup)
            if choice.isGiven {
                RolePicker(title: "Expected number in each row", none: "Choose…", variables: variables.filter(StudyChoice.isNumber), selection: choice.expected) { choice.set(\.expected, $0) }
                note("What the model expects for that unit in that period without the intervention, also in the periods after the start.")
                TextField("Overdispersion α", value: $choice.alpha, format: .number.precision(.fractionLength(0...8))).textFieldStyle(.roundedBorder).frame(width: 220)
                RolePicker(title: "α is for one unit of (optional)", none: "None: the same for every unit", variables: variables.filter(StudyChoice.isNumber), selection: choice.length) { choice.set(\.length, $0) }
                note("α says how much units differ beyond the model: variance = mean + α × mean². For road segments it is often given for one mile or kilometre, and then the length belongs here. The app has no crash prediction models of its own.")
            } else {
                note(choice.source == .before
                     ? "A negative binomial model is fitted to the periods before the start, of all units. The other units then show what changed for everybody after the start. Use this if the chosen units were picked from the same list, above all if every unit with a high count got the intervention."
                     : "A negative binomial model is fitted to the units without the intervention.")
                note("Tick what explains why some units have more events than others.")
                let suitable = variables.filter(choice.canExplain)
                VStack(spacing: 0) {
                    ForEach(suitable) { v in
                        PredictorRow(variable: v, isSelected: choice.predictors.contains(v.id), reference: choice.reference(of: v)) { choice.toggle(v) } setReference: { choice.references[v.id] = $0 }
                        if v.id != suitable.last?.id { Divider() }
                    }
                }
                if choice.source == .others { Toggle("A level for every period, instead of one before and one after", isOn: $choice.hasPeriodLevels) }
                Toggle("Include the error of this model in the limits (recommended)", isOn: $choice.hasModelError)
                note("The usual method takes the model as exact. With few units behind it, its limits are then much too narrow.")
                if choice.source == .others {
                    note("The other units should include some with counts as high as those of the chosen ones. If every unit with a high count got the intervention, the rest looks too safe, and the effect comes out too small. Then choose “All units before the start”.")
                }
            }
        }
    }

    private func note(_ text: LocalizedStringKey) -> some View { Text(text).font(.note).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true) }
}

extension CountStudy {
    var title: String { String(localized: "Before and after: \(String(localized: form.method.title))") }
    var percent: String { form.confidence.formatted(.percent.precision(.fractionLength(0...1))) }
    private var p: String { effect.pValue < 0.001 ? "p < 0.001" : "p = \(Format.p(effect.pValue))" }
    private func count(_ x: Double) -> String { x.formatted(.number.precision(.fractionLength(0...1))) }

    var effectLine: String {
        let limits = "\(Format.ratio(effect.lower)) to \(Format.ratio(effect.upper))", change = Format.percent(abs(effect.ratio - 1))
        let start = String(localized: "After the start there were \(count(after)) \(outcomeName), and about \(count(expected)) were expected without the intervention.")
        let end = String(localized: "The effect ratio is \(Format.ratio(effect.ratio)), with \(percent) limits of \(limits) (\(p)).")
        if effect.pValue >= 1 - form.confidence { return "\(start) \(end) " + String(localized: "It is not clear from these data that the intervention changed anything.") }
        return "\(start) \(end) " + (effect.ratio < 1 ? String(localized: "That is \(change) fewer.") : String(localized: "That is \(change) more."))
    }

    var assumption: String {
        switch form.method {
        case .totals: String(localized: "This is not the effect of the intervention alone. It includes everything else that changed over time, and the fall back to normal of units that were chosen for their high counts.")
        case .comparison: String(localized: "This is the effect of the intervention only if both groups would have changed alike without it, if it did not change the comparison group too, and if the units were not chosen for their high counts.")
        case .empiricalBayes where trend != nil: String(localized: "This is the effect of the intervention only if both groups would have changed alike without it, if every unit keeps its own level over the years, and if the intervention did not change the other units too.")
        case .empiricalBayes: String(localized: "This is the effect of the intervention only if the other units are like the chosen ones, if every unit keeps its own level over the years, and if nothing else happened to the chosen ones alone.")
        }
    }

    /// What the periods before the start say about the comparison group.
    var driftLine: String? {
        guard let d = comparison?.drift else { return nil }
        let text = "\(Format.ratio(d.mean)) (\(percent) limits \(Format.ratio(d.lower)) to \(Format.ratio(d.upper)))"
        return d.lower > 1 || d.upper < 1 ? String(localized: "From one period to the next before the start, the change of the two groups had a mean ratio of \(text). It should be close to 1.")
            : String(localized: "From one period to the next before the start, the change of the two groups had a mean ratio of \(text), which agrees with 1. That does not prove that they would have gone on alike.")
    }

    var warningLines: [String] {
        var lines = warnings.map { w -> String in
            switch w {
            case .fewEvents: String(localized: "There are fewer than \(Int(Self.enoughEvents)) events in one of the totals, so the limits are rough.")
            case .driftUnknown: String(localized: "There are fewer than three periods with events in both groups before the start. The data cannot show whether the groups drift apart, and if they do, the limits are too narrow.")
            case .groupsMovedApart: String(localized: "The groups did not change alike before the start, so this comparison group is doubtful.")
            case .outsideReference(let name, let units): String(localized: "\(units) units have a “\(name)” that lies outside the range of the units behind the model. The model is then only a guess for them.")
            case .fewReferenceUnits(let n): String(localized: "Only \(n) units are behind the model of what is usual. That is few.")
            case .withoutModelError: String(localized: "The limits take the model of what is usual as exact. Its own error is left out, so they are too narrow.")
            }
        }
        if form.method == .comparison, comparison?.drift != nil { lines.append(String(localized: "The limits allow for drift that comes and goes. If the groups steadily move apart, they are too narrow.")) }
        if unitsLeftOut > 0 { lines.append(String(localized: "\(unitsLeftOut) units were left out, because they have no rows before or none after the start.")) }
        if rowsLeftOut > 0 { lines.append(String(localized: "\(rowsLeftOut) rows with a missing value were left out.")) }
        return lines
    }

    var lines: [String] { [effectLine, assumption] + [driftLine].compactMap { $0 } + warningLines }

    /// The numbers behind the ratio.
    var details: [(name: String, value: Double)] {
        var rows = [(String(localized: "Events before"), before), (String(localized: "Events after"), after), (String(localized: "Expected after"), expected), (String(localized: "Std. error of the expected number"), expectedVariance.squareRoot())]
        if let c = comparison {
            rows += [(String(localized: "Comparison group, before"), c.before), (String(localized: "Comparison group, after"), c.after), (String(localized: "Change of its rate"), c.change)]
            if let d = c.drift { rows.append((String(localized: "Variance from drift"), d.variance)) }
        }
        if let t = trend { rows += [(String(localized: "Other units, events after"), t.after), (String(localized: "Other units, expected without a general trend"), t.usual), (String(localized: "General trend"), t.change)] }
        if let alpha { rows.append((String(localized: "Overdispersion α"), alpha)) }
        if let m = modelVariance { rows.append((String(localized: "Share of the variance from the model"), m / expectedVariance)) }
        return rows.map { (name: $0.0, value: $0.1) }
    }

    var modelTitle: String { trend == nil ? String(localized: "Model of the other units") : String(localized: "Model of all units before the start") }

    var periodTitle: String { exposureName.map { String(localized: "\(outcomeName) per unit of \($0)") } ?? String(localized: "\(outcomeName) per row") }

    var tables: [ExportTable] {
        typealias V = ExportTable.Value
        func optional(_ x: Double?) -> V { x.map(V.number) ?? .text("") }
        var tables = [
            ExportTable(title: String(localized: "Effect of the intervention"), headers: [String(localized: "Quantity"), String(localized: "Estimate"), String(localized: "Std. error"), "z", String(localized: "p-value"), String(localized: "\(percent) low"), String(localized: "\(percent) high")],
                        rows: [[.text(String(localized: "Effect ratio")), .number(effect.ratio), .number(effect.standardError), .number(effect.statistic), .number(effect.pValue), .number(effect.lower), .number(effect.upper)]],
                        notes: [String(localized: "Method: \(String(localized: form.method.title))\(trend == nil ? "" : String(localized: ", with a model of all units before the start")). Variance formula: \(form.variance == .hauer ? "Hauer (1997)" : "Highway Safety Manual (2010)"). Limits: \(form.limits == .logarithm ? String(localized: "log scale") : String(localized: "estimate ± standard errors")).")]),
            ExportTable(title: String(localized: "Numbers behind it"), headers: [String(localized: "Quantity"), String(localized: "Value")], rows: details.map { [.text($0.name), .number($0.value)] }),
        ]
        if form.unit != nil {
            let isBayes = form.method == .empiricalBayes
            tables.append(ExportTable(title: String(localized: "Units with the intervention"),
                headers: [String(localized: "Unit"), String(localized: "Before"), String(localized: "After"), String(localized: "Expected after")] + (isBayes ? [String(localized: "Model before"), String(localized: "Model after"), String(localized: "Weight of the model"), String(localized: "Expected before")] : []),
                rows: units.map { [.text($0.name), .number($0.before), .number($0.after), .number($0.expected)] + (isBayes ? [$0.modelBefore, $0.modelAfter, $0.weight, $0.estimate].map(optional) : []) }))
        }
        if periods.count > 1 {
            tables.append(ExportTable(title: periodTitle, headers: [String(localized: "Time"), String(localized: "With the intervention"), String(localized: "Other units"), String(localized: "Expected")],
                rows: periods.map { [.text($0.label), optional($0.treated), optional($0.others), optional($0.expected)] }))
        }
        if let model {
            tables.append(ExportTable(title: modelTitle, headers: [String(localized: "Variable"), String(localized: "Coefficient"), String(localized: "Std. error"), String(localized: "p-value")],
                rows: model.coefficients.map { [.text(Self.name($0)), .number($0.value), .number($0.standardError), .number($0.pValue)] }))
        }
        return tables
    }

    static func name(_ e: Estimate) -> String { e.isConstant ? String(localized: "Constant") : e.variable + (e.level.map { ": \($0)" } ?? "") }
}

extension ReportDocument {
    init(_ study: CountStudy) {
        var parts: [ReportContent.Part] = study.lines.map(ReportContent.Part.paragraph) + Self.parts(study.tables)
        if study.periods.count > 1 {
            var options = PlotOptions()
            (options.width, options.height, options.dotsPerInch) = (400, 270, 200)
            let title = String(localized: "Over time")
            if let data = PlotImage.png(CountStudyPlot(study: study), options) { parts += [.heading(title), .image(data, width: options.width, height: options.height, description: title)] }
        }
        self.init(title: study.title, parts: parts)
    }
}

private struct CountStudyCards: View {
    let study: CountStudy
    private static let most = 25
    /// Counts without decimals.
    private static func number(_ x: Double) -> String { x == x.rounded() && abs(x) < 1e15 ? x.formatted(.number.precision(.fractionLength(0))) : Format.number(x) }
    @State private var showsAll = false

    var body: some View {
        let e = study.effect
        Card(title: "Effect of the intervention") {
            Text(study.effectLine).font(.title3).fixedSize(horizontal: false, vertical: true).textSelection(.enabled)
            NumberTable(name: "Effect", headers: ["Estimate", "Std. error", "z", "p-value", "\(study.percent) low", "\(study.percent) high"], rows: [
                .init(id: 0, name: String(localized: "Effect ratio"), values: [Format.number(e.ratio), Format.number(e.standardError), Format.statistic(e.statistic), Format.p(e.pValue), Format.number(e.lower), Format.number(e.upper)],
                      isSignificant: e.pValue < 1 - study.form.confidence),
            ])
            note("An effect ratio of 0.80 means 20% fewer than expected. For crashes it is known as the crash modification factor (CMF).")
            note(study.assumption)
            if let line = study.driftLine { note(line) }
            ForEach(study.warningLines, id: \.self) { text in
                Label { Text(text).fixedSize(horizontal: false, vertical: true) } icon: { Image(systemName: "exclamationmark.triangle").foregroundStyle(.orange) }.font(.note)
            }
        }
        if study.periods.count > 1 {
            PlotCard(title: "Over time", fileName: String(localized: "Before and after"), plot: CountStudyPlot(study: study)) {
                PlotNote(study.form.method == .empiricalBayes ? "The dashed line is what was expected in the units with the intervention without it. Before the start it lies below high counts that were partly chance." : "Straight from the data.")
            }
        }
        Card(title: "Numbers behind it") {
            NumberTable(name: "Quantity", headers: ["Value"], rows: study.details.enumerated().map { .init(id: $0, name: $1.name, values: [Self.number($1.value)]) })
        }
        if study.form.unit != nil { units }
        if let model = study.model {
            Card(title: "\(study.modelTitle)") {
                NumberTable(headers: ["Coefficient", "Std. error", "p-value"], rows: model.coefficients.enumerated().map { k, c in
                    .init(id: k, name: CountStudy.name(c), detail: c.reference.map { String(localized: "compared with \($0)") }, values: [Format.number(c.value), Format.number(c.standardError), Format.p(c.pValue)], isSignificant: c.pValue < 0.05)
                })
                note(String(localized: "Negative binomial, fitted to \(model.observations) rows. The standard errors allow for the rows of a unit being alike."))
            }
        }
    }

    private var units: some View {
        let isBayes = study.form.method == .empiricalBayes, shown = showsAll ? study.units : Array(study.units.prefix(Self.most))
        return Card(title: "Units with the intervention") {
            NumberTable(name: "Unit", headers: isBayes ? ["Before", "Model before", "Weight", "Expected before", "Expected after", "After"] : ["Before", "Expected after", "After"], rows: shown.enumerated().map { k, u in
                let more = isBayes ? [u.modelBefore, u.weight, u.estimate].map { $0.map(Format.number) ?? "" } : []
                return .init(id: k, name: u.name, values: [Self.number(u.before)] + more + [Format.number(u.expected), Self.number(u.after)])
            })
            if study.units.count > Self.most { Button(showsAll ? "Show Fewer" : "Show All \(study.units.count) Units") { showsAll.toggle() } }
            if isBayes { note("The expected number before lies between the count and the model. The weight is the share of the model: it is small where the model expects many events.") }
        }
    }

    private func note(_ text: LocalizedStringKey) -> some View { Text(text).font(.note).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true).textSelection(.enabled) }
    private func note(_ text: String) -> some View { Text(verbatim: text).font(.note).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true).textSelection(.enabled) }
}

struct CountStudyPlot: View {
    let study: CountStudy

    private struct Point: Identifiable { let id: Int, y: Double }

    var body: some View {
        let periods = study.periods, step = max(1, Int((Double(periods.count) / 7).rounded(.up)))
        let names = [String(localized: "With the intervention"), String(localized: "Other units"), String(localized: "Expected without it")]
        let lines: [(name: String, points: [Point], dash: [CGFloat], color: Color)] = [
            (names[1], points(\.others), [], .gray), (names[2], points(\.expected), [5, 3], .orange), (names[0], points(\.treated), [], .blue),
        ].filter { !$0.1.isEmpty }
        Chart {
            if let first = periods.first(where: \.isAfter) {
                RuleMark(x: .value("Time", Double(first.id) - 0.5)).foregroundStyle(.secondary).lineStyle(StrokeStyle(lineWidth: 1, dash: [4, 4]))
            }
            ForEach(lines, id: \.name) { line in
                ForEach(line.points) { p in
                    LineMark(x: .value("Time", Double(p.id)), y: .value("Value", p.y), series: .value("Line", line.name)).foregroundStyle(by: .value("Line", line.name)).lineStyle(StrokeStyle(lineWidth: 2, dash: line.dash))
                    PointMark(x: .value("Time", Double(p.id)), y: .value("Value", p.y)).foregroundStyle(by: .value("Line", line.name)).symbolSize(22)
                }
            }
        }
        .chartForegroundStyleScale(domain: lines.map(\.name), range: lines.map(\.color))
        .chartXScale(domain: -0.5...(Double(periods.count) - 0.5))
        .plotAxes(x: "\(String(localized: "Time"))", y: "\(study.periodTitle)", height: 300, ticks: .places(stride(from: 0, to: periods.count, by: step).map { .init(value: Double($0), name: periods[$0].label) }))
    }

    private func points(_ value: (CountStudy.Period) -> Double?) -> [Point] { study.periods.compactMap { p in value(p).map { Point(id: p.id, y: $0) } } }
}
