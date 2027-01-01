import OASData
import SwiftUI

struct DataScreen: View {
    @Bindable var model: AppModel
    @State private var isDropTarget = false

    var body: some View {
        ZStack {
            if let file = model.file {
                VStack(spacing: 0) {
                    SummaryHeader(file: file, change: { model.isChoosingFile = true }, remove: model.askToRemoveData)
                    DataGrid(rows: file.rows, variables: file.variables)
                }
            } else {
                DropZone(isTargeted: isDropTarget, tryExample: model.tryExample) { model.isChoosingFile = true }
            }
            if model.isLoading {
                ProgressView("Reading the file…")
                    .padding(24)
                    .background(.regularMaterial, in: .rect(cornerRadius: 16))
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .overlay {
            if isDropTarget, model.file != nil {
                RoundedRectangle(cornerRadius: 12)
                    .strokeBorder(.tint, lineWidth: 3)
                    .padding(6)
                    .allowsHitTesting(false)
            }
        }
        .dropDestination(for: URL.self) { urls, _ in
            guard let url = urls.first else { return false }
            model.open(url)
            return true
        } isTargeted: { isDropTarget = $0 }
        .navigationTitle(model.file?.name ?? String(localized: "Data"))
        .toolbar {
            if let file = model.file, let sheet = file.sheet, let sheets = file.workbook?.sheets, sheets.count > 1 {
                ToolbarItem {
                    Picker("Worksheet", selection: Binding(get: { sheet }, set: model.select)) {
                        ForEach(sheets, id: \.self) { Text($0.name).tag($0) }
                    }
                    .pickerStyle(.menu)
                }
            }
        }
    }
}

struct DropZone: View {
    let isTargeted: Bool
    let tryExample: (Example) -> Void
    let choose: () -> Void

    var body: some View {
        VStack(spacing: 18) {
            Image(systemName: "tablecells.badge.ellipsis")
                .font(.system(size: 54, weight: .light))
                .foregroundStyle(.tint)
                .symbolEffect(.bounce, value: isTargeted)
            VStack(spacing: 6) {
                Text("Drop an Excel or CSV file here").font(.title.weight(.semibold))
                Text("Names in the first row, one observation per row. No other formatting needed.")
                    .foregroundStyle(.secondary)
            }
            Button("Choose File…", action: choose)
                .buttonStyle(.borderedProminent)
                .controlSize(.large)
            Label("Your data never leaves this Mac", systemImage: "lock")
                .font(.callout)
                .foregroundStyle(.secondary)
            VStack(spacing: 10) {
                Text("No file at hand? Try an example with made-up data.").foregroundStyle(.secondary)
                HStack(spacing: 10) {
                    Button("Fit a Model", systemImage: "function") { tryExample(.model(.model(.linear))) }
                    Button("Run a Test", systemImage: "checkmark.seal") { tryExample(.test(.welchT)) }
                    Button("Draw a Plot", systemImage: "chart.xyaxis.line") { tryExample(.plot(.scatter)) }
                    Button("Forecast a Series", systemImage: "clock.arrow.trianglehead.counterclockwise.rotate.90") { tryExample(.series(.automaticARIMA)) }
                }
                .controlSize(.large)
            }
            .padding(.top, 14)
        }
        .multilineTextAlignment(.center)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(isTargeted ? AnyShapeStyle(.tint.opacity(0.10)) : AnyShapeStyle(.quinary.opacity(0.5)),
                    in: .rect(cornerRadius: 24))
        .overlay {
            RoundedRectangle(cornerRadius: 24)
                .strokeBorder(isTargeted ? AnyShapeStyle(.tint) : AnyShapeStyle(.quaternary),
                              style: StrokeStyle(lineWidth: 2, dash: [8, 6]))
        }
        .padding(28)
        .animation(.snappy, value: isTargeted)
    }
}

struct SummaryHeader: View {
    let file: LoadedFile
    let change: () -> Void
    let remove: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 28) {
                Statistic(value: file.rowCount, label: "Rows")
                Statistic(value: file.variables.count, label: "Variables")
                Statistic(value: file.missingCount, label: "Missing cells")
                Spacer()
                HStack(spacing: 8) {
                    Button("Change File…", systemImage: "folder", action: change)
                        .help("Open another data file in place of this one")
                    Button("Remove", systemImage: "trash", action: remove)
                        .help("Clear the data from the app. The file on your Mac is not changed.")
                }
                .controlSize(.large)
                .fixedSize()
            }
            ForEach(file.warnings, id: \.self) { warning in
                Label {
                    Text(warning).foregroundStyle(.primary)
                } icon: {
                    Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.orange)
                }
                .font(.callout)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.horizontal, 20)
        .padding(.vertical, 14)
    }
}

struct Statistic: View {
    let value: Int
    let label: LocalizedStringKey

    var body: some View {
        VStack(alignment: .leading, spacing: 1) {
            Text(value, format: .number).font(.title2.weight(.semibold)).monospacedDigit()
            Text(label).font(.subheadline).foregroundStyle(.secondary)
        }
        .accessibilityElement(children: .combine)
    }
}

struct DataGrid: View {
    let rows: [DataRow]
    let variables: [Variable]

    var body: some View {
        Table(rows) {
            TableColumn("") { row in
                Text(row.id + 1, format: .number.grouping(.never))
                    .font(.subheadline).monospacedDigit().foregroundStyle(.tertiary)
                    .frame(maxWidth: .infinity, alignment: .trailing)
            }
            .width(min: 36, ideal: 44, max: 64)
            TableColumnForEach(variables) { variable in
                TableColumn(variable.column.name) { row in
                    DataCell(text: variable.column.text(row: row.id),
                             isMissing: variable.column.isMissing(row: row.id))
                }
                .width(min: 60, ideal: 110)
                .alignment(variable.column.kind == .numeric ? .trailing : .leading)
            }
        }
        .monospacedDigit()
    }
}

struct DataCell: View {
    let text: String
    let isMissing: Bool

    var body: some View {
        Text(isMissing && text.isEmpty ? "–" : text)
            .lineLimit(1)
            .foregroundStyle(isMissing ? .tertiary : .primary)
            .accessibilityLabel(isMissing ? Text("Missing") : Text(text))
    }
}
