import OASData
import OASModels
import SwiftUI

struct ModelScreen: View {
    @Bindable var model: AppModel

    var body: some View {
        if let file = model.file {
            ScrollView {
                VStack(alignment: .leading, spacing: 18) {
                    Card(title: "Model") {
                        FamilyChooser(family: model.draft.family) { model.draft.setFamily($0, file.variables) }
                    }
                    Card(title: "Outcome") {
                        OutcomeChooser(draft: $model.draft, variables: file.variables)
                    }
                    Card(title: "Explanatory variables") {
                        PredictorChooser(draft: $model.draft, variables: file.variables)
                    }
                }
                .frame(maxWidth: 760)
                .padding(24)
                .frame(maxWidth: .infinity)
            }
            .safeAreaInset(edge: .bottom, spacing: 0) {
                FitBar(isReady: model.draft.specification(file.variables) != nil,
                       hint: hint, error: model.fitError, isFitting: model.isFitting, fit: model.fit)
            }
            .navigationTitle("Model")
        } else {
            ContentUnavailableView {
                Label("No data yet", systemImage: "tablecells")
            } description: {
                Text("Load an Excel file first.")
            } actions: {
                Button("Go to Data") { model.step = .data }
            }
            .navigationTitle("Model")
        }
    }

    private var hint: LocalizedStringKey {
        if model.draft.outcome == nil { return "Choose an outcome." }
        if model.draft.family.isBinary, model.draft.event == nil { return "Choose which outcome value to predict." }
        if model.draft.predictors.isEmpty { return "Choose at least one explanatory variable." }
        return "Rows with a missing value in any chosen variable are left out."
    }
}

struct Card<Content: View>: View {
    let title: LocalizedStringKey
    @ViewBuilder let content: Content

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text(title).font(.headline)
            content
        }
        .padding(18)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(.background.secondary, in: .rect(cornerRadius: 18))
        .overlay { RoundedRectangle(cornerRadius: 18).strokeBorder(.separator.opacity(0.5)) }
    }
}

struct FamilyChooser: View {
    let family: ModelFamily
    let choose: (ModelFamily) -> Void

    var body: some View {
        HStack(spacing: 12) {
            ForEach(ModelFamily.allCases, id: \.self) { option in
                Button { choose(option) } label: {
                    FamilyTile(family: option, isSelected: option == family)
                }
                .buttonStyle(.plain)
                .accessibilityAddTraits(option == family ? .isSelected : [])
            }
        }
        .fixedSize(horizontal: false, vertical: true)
    }
}

struct FamilyTile: View {
    let family: ModelFamily
    let isSelected: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Image(systemName: family.symbol).font(.title2).foregroundStyle(.tint)
            Text(family.title).font(.body.weight(.semibold))
            Text(family.explanation).font(.caption).foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(14)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .background(isSelected ? AnyShapeStyle(.tint.opacity(0.12)) : AnyShapeStyle(.background),
                    in: .rect(cornerRadius: 14))
        .overlay {
            RoundedRectangle(cornerRadius: 14)
                .strokeBorder(isSelected ? AnyShapeStyle(.tint) : AnyShapeStyle(.separator), lineWidth: isSelected ? 2 : 1)
        }
        .contentShape(.rect)
    }
}

struct OutcomeChooser: View {
    @Binding var draft: ModelDraft
    let variables: [Variable]

    var body: some View {
        let suitable = variables.filter { ModelDraft.canBeOutcome($0, for: draft.family) }
        if suitable.isEmpty {
            Text(draft.family.isBinary
                 ? "This sheet has no binary variable. If one should be binary, change its type on the Data screen."
                 : "This sheet has no numeric variable. If one should be numeric, change its type on the Data screen.")
                .foregroundStyle(.secondary)
        } else {
            Picker("Variable", selection: Binding(
                get: { draft.outcome },
                set: { id in draft.setOutcome(suitable.first { $0.id == id }) }
            )) {
                Text("Choose…").tag(Variable.ID?.none)
                ForEach(suitable) { Text($0.column.name).tag(Optional($0.id)) }
            }
            .fixedSize()
            if draft.family.isBinary, let id = draft.outcome {
                Picker("Predict the probability of", selection: $draft.event) {
                    ForEach(variables[id].column.levels, id: \.self) { Text($0).tag(Optional($0)) }
                }
                .pickerStyle(.segmented)
                .fixedSize()
            }
        }
    }
}

struct PredictorChooser: View {
    @Binding var draft: ModelDraft
    let variables: [Variable]

    var body: some View {
        let suitable = variables.filter { ModelDraft.canBePredictor($0) && $0.id != draft.outcome }
        VStack(spacing: 0) {
            ForEach(suitable) { variable in
                PredictorRow(
                    variable: variable, isSelected: draft.predictors.contains(variable.id),
                    reference: draft.reference(of: variable), toggle: { draft.toggle(variable) },
                    setReference: { draft.references[variable.id] = $0 })
                if variable.id != suitable.last?.id { Divider() }
            }
        }
    }
}

struct PredictorRow: View {
    let variable: Variable
    let isSelected: Bool
    let reference: String?
    let toggle: @MainActor () -> Void
    let setReference: @MainActor (String) -> Void

    var body: some View {
        let column = variable.column
        HStack(spacing: 10) {
            Toggle(isOn: Binding(get: { isSelected }, set: { _ in toggle() })) {
                HStack(spacing: 8) {
                    Image(systemName: column.kind.symbol).foregroundStyle(column.kind.color).frame(width: 18)
                        .accessibilityHidden(true)
                    Text(column.name)
                    if column.hints.contains(.looksLikeIdentifier) {
                        Text("Looks like an ID").font(.caption).foregroundStyle(.orange)
                    }
                    if column.missingCount > 0 {
                        Text("\(column.missingCount) missing").font(.caption).foregroundStyle(.secondary)
                    }
                }
            }
            .toggleStyle(.checkbox)
            Spacer()
            if isSelected, let reference {
                Picker("Compare with", selection: Binding(get: { reference }, set: setReference)) {
                    ForEach(column.levels, id: \.self) { Text($0).tag($0) }
                }
                .controlSize(.small)
                .fixedSize()
                .help("The reference category. Every other category's effect is measured against it.")
            }
        }
        .frame(minHeight: 34)
    }
}

struct FitBar: View {
    let isReady: Bool
    let hint: LocalizedStringKey
    let error: String?
    let isFitting: Bool
    let fit: () -> Void

    var body: some View {
        HStack(spacing: 14) {
            if let error {
                Label(error, systemImage: "exclamationmark.triangle.fill")
                    .foregroundStyle(.primary, .orange)
                    .fixedSize(horizontal: false, vertical: true)
                    .textSelection(.enabled)
            } else {
                Text(hint).foregroundStyle(.secondary)
            }
            Spacer()
            if isFitting { ProgressView().controlSize(.small) }
            Button("Fit Model", action: fit)
                .buttonStyle(.borderedProminent)
                .controlSize(.large)
                .keyboardShortcut(.return, modifiers: .command)
                .disabled(!isReady || isFitting)
        }
        .padding(.horizontal, 24)
        .padding(.vertical, 14)
        .background(.bar)
    }
}
