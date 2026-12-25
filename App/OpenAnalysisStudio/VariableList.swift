import Charts
import OASData
import SwiftUI

struct VariableList: View {
    let variables: [Variable]
    let setKind: @MainActor (ColumnKind, Variable.ID) -> Void

    var body: some View {
        ScrollView {
            LazyVStack(alignment: .leading, spacing: 10) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Variables").font(.headline)
                    Text("Check each type. Change any that are wrong.")
                        .font(.callout).foregroundStyle(.secondary)
                }
                .padding(.bottom, 2)
                ForEach(variables) { variable in
                    VariableCard(variable: variable) { setKind($0, variable.id) }
                }
            }
            .padding(14)
        }
    }
}

struct VariableCard: View {
    let variable: Variable
    let setKind: @MainActor (ColumnKind) -> Void

    private var column: DataColumn { variable.column }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 10) {
                Image(systemName: column.kind.symbol)
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(column.kind.color)
                    .frame(width: 28, height: 28)
                    .background(column.kind.color.opacity(0.15), in: .rect(cornerRadius: 8))
                    .accessibilityHidden(true)
                Text(column.name).font(.body.weight(.medium)).lineLimit(1).truncationMode(.middle)
                    .help(column.name)
                Spacer(minLength: 4)
                KindPicker(kind: column.kind, allowed: column.allowedKinds, name: column.name, setKind: setKind)
            }
            if variable.bars.count > 1 {
                Distribution(bars: variable.bars, color: column.kind.color)
            }
            HStack {
                Text(variable.summary).lineLimit(1)
                Spacer()
                if column.missingCount > 0 { Text("\(column.missingCount) missing").foregroundStyle(.orange) }
            }
            .font(.caption)
            .foregroundStyle(.secondary)
            ForEach(column.hints, id: \.self) { hint in
                Label(hint.message, systemImage: hint.symbol)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if column.kind != column.detectedKind {
                Button("Changed by you. Reset to \(Text(column.detectedKind.title))") { setKind(column.detectedKind) }
                    .buttonStyle(.link)
                    .font(.caption)
            }
        }
        .padding(12)
        .background(.background, in: .rect(cornerRadius: 14))
        .overlay { RoundedRectangle(cornerRadius: 14).strokeBorder(.separator.opacity(0.5)) }
    }
}

struct KindPicker: View {
    let kind: ColumnKind
    let allowed: [ColumnKind]
    let name: String
    let setKind: @MainActor (ColumnKind) -> Void

    var body: some View {
        Picker("Type of \(name)", selection: Binding(get: { kind }, set: setKind)) {
            ForEach(allowed, id: \.self) { Text($0.title).tag($0) }
        }
        .labelsHidden()
        .controlSize(.small)
        .fixedSize()
        .disabled(allowed.count < 2)
    }
}

struct Distribution: View {
    let bars: [Variable.Bar]
    let color: Color

    var body: some View {
        Chart(bars) { bar in
            BarMark(x: .value("Value", String(bar.id)), y: .value("Rows", bar.count), width: .ratio(0.82))
                .foregroundStyle(color.gradient)
                .cornerRadius(2)
                .accessibilityLabel(bar.label.isEmpty ? "Bin \(bar.id + 1)" : bar.label)
                .accessibilityValue("\(bar.count) rows")
        }
        .chartXAxis(.hidden)
        .chartYAxis(.hidden)
        .frame(height: 34)
    }
}

extension ColumnKind {
    var title: LocalizedStringResource {
        switch self {
        case .numeric: "Numeric"
        case .binary: "Binary"
        case .categorical: "Categorical"
        case .date: "Date"
        case .empty: "Empty"
        }
    }

    var symbol: String {
        switch self {
        case .numeric: "number"
        case .binary: "circle.lefthalf.filled"
        case .categorical: "square.grid.2x2.fill"
        case .date: "calendar"
        case .empty: "circle.dashed"
        }
    }

    var color: Color {
        switch self {
        case .numeric: .blue
        case .binary: .purple
        case .categorical: .teal
        case .date: .pink
        case .empty: .gray
        }
    }
}

extension ColumnHint {
    var symbol: String {
        switch self {
        case .possiblyOrdered: "arrow.up.arrow.down"
        case .looksLikeIdentifier: "tag"
        default: "info.circle"
        }
    }
}
