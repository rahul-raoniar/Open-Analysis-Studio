import OASModels
import SwiftUI

struct PredictionForm: View {
    let fit: FittedModel
    /// Changes by the user; anything else stays at its starting value.
    @State private var changes: [Int: FittedModel.Value] = [:]

    var body: some View {
        let inputs = fit.design.terms.map { Input($0, fit) }
        let values = Dictionary(uniqueKeysWithValues: inputs.map { ($0.id, changes[$0.id] ?? $0.start) })
        HStack(alignment: .top, spacing: 18) {
            Card(title: "Values") {
                Grid(alignment: .leading, horizontalSpacing: 14, verticalSpacing: 10) {
                    ForEach(inputs) { input in
                        GridRow {
                            Text(input.term.name)
                            ValueField(input: input, value: Binding(
                                get: { values[input.id]! }, set: { changes[input.id] = $0 }))
                        }
                    }
                }
                Text("Numeric variables start at their mean and categories at their reference.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Card(title: "Prediction") {
                if let prediction = try? fit.predict(values) {
                    PredictionSummary(prediction: prediction, isProbability: fit.family.isBinary)
                } else {
                    Text("Enter a number for every variable.").foregroundStyle(.secondary)
                }
                let outside = inputs.filter { $0.isOutside(values[$0.id]!) }.map(\.term.name)
                if !outside.isEmpty {
                    Label("Outside the range of your data: \(outside.formatted(.list(type: .and))). Treat this prediction with care.",
                          systemImage: "exclamationmark.triangle.fill")
                        .foregroundStyle(.primary, .orange)
                        .font(.callout)
                }
            }
        }
    }

    struct Input: Identifiable {
        let term: Design.Term
        let start: FittedModel.Value
        let range: ClosedRange<Double>

        var id: Int { term.id }

        init(_ term: Design.Term, _ fit: FittedModel) {
            self.term = term
            if let reference = term.reference {
                start = .level(reference)
                range = 0...0
            } else {
                let x = fit.design.x.column(term.columns.lowerBound)
                let mean = x.reduce(0, +) / Double(x.count)
                start = .number(Double(String(format: "%.4g", mean)) ?? mean)
                range = x.min()!...x.max()!
            }
        }

        func isOutside(_ value: FittedModel.Value) -> Bool {
            if case .number(let x) = value { !range.contains(x) } else { false }
        }
    }
}

struct ValueField: View {
    let input: PredictionForm.Input
    @Binding var value: FittedModel.Value

    var body: some View {
        switch value {
        case .number(let x):
            TextField(input.term.name, value: Binding(get: { x }, set: { value = .number($0) }),
                      format: .number.grouping(.never).precision(.significantDigits(1...10)))
                .textFieldStyle(.roundedBorder)
                .frame(width: 130)
        case .level(let level):
            Picker(input.term.name, selection: Binding(get: { level }, set: { value = .level($0) })) {
                ForEach([input.term.reference!] + input.term.levels, id: \.self) { Text($0).tag($0) }
            }
            .labelsHidden()
            .fixedSize()
        }
    }
}

struct PredictionSummary: View {
    let prediction: Prediction
    let isProbability: Bool

    var body: some View {
        let format = isProbability ? Format.percent : Format.number
        VStack(alignment: .leading, spacing: 8) {
            Text(format(prediction.value))
                .font(.system(size: 40, weight: .semibold, design: .rounded)).monospacedDigit()
                .contentTransition(.numericText())
            Text("95% confidence interval: \(format(prediction.lower)) to \(format(prediction.upper))")
            if let one = prediction.observation {
                Text("95% range for a single new observation: \(format(one.lowerBound)) to \(format(one.upperBound))")
                    .foregroundStyle(.secondary)
            }
        }
        .textSelection(.enabled)
    }
}
