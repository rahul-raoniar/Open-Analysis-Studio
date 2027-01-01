import AppKit
import Charts
import SwiftUI
import UniformTypeIdentifiers

/// How a plot is saved: its printed size, and the words on its axes.
struct PlotOptions: Equatable {
    enum Unit: String, CaseIterable {
        case centimeters, inches
        var points: Double { self == .inches ? 72 : 72 / 2.54 }
    }

    /// In points, 72 to the inch.
    var width = 17 / 2.54 * 72, height = 12 / 2.54 * 72
    var dotsPerInch = 300.0
    /// 1 prints the plot as large as on screen: its lines, points and all text but that of the axes.
    var textScale = 1.0
    /// The text of the axes in points, as printed.
    var labelSize = 10.0, tickSize = 10.0
    /// Nil leaves the plot's own.
    var xLabel: String?, yLabel: String?
    /// Printed under the plot.
    var note: String?

    static let sides = 72.0...1440, resolutions = 72.0...1200, textSizes = 4.0...48
    /// Larger images can take more memory than they are worth.
    static let mostPixels = 150_000_000.0

    var pixels: (width: Int, height: Int) { (Int((width / 72 * dotsPerInch).rounded(.up)), Int((height / 72 * dotsPerInch).rounded(.up))) }
    var hasAllowedSize: Bool { Self.sides.contains(width) && Self.sides.contains(height) }
    /// The plot is drawn at another size and then scaled, so its fonts have to make up for that.
    var labelFont: Font { .system(size: labelSize / textScale) }
    var tickFont: Font { .system(size: tickSize / textScale) }
    var hasAllowedPixels: Bool { Self.resolutions.contains(dotsPerInch) && Double(pixels.width) * Double(pixels.height) <= Self.mostPixels }
}

extension EnvironmentValues {
    /// Set only while a plot is drawn for a file.
    @Entry var plotOptions: PlotOptions?
}

/// The words on a plot's axes, for the panel that saves it.
struct PlotLabels: PreferenceKey, Equatable {
    var x: String?, y: String?
    static let defaultValue = PlotLabels()
    static func reduce(value: inout PlotLabels, nextValue: () -> PlotLabels) {
        let next = nextValue()
        if next != defaultValue { value = next }
    }
}

enum PlotTicks { case numbers, categories, names, places([PlotContent.Tick]) }

private struct PlotAxes: ViewModifier {
    let labels: PlotLabels
    let ticks: PlotTicks
    let height: CGFloat
    /// Names on the vertical axis, the first one at 0 and each next one 1 below it.
    let rows: [String]
    @Environment(\.plotOptions) private var options

    func body(content: Content) -> some View {
        let x = options?.xLabel ?? labels.x ?? "", y = options?.yLabel ?? labels.y ?? ""
        let color = options == nil ? Color.secondary : .black, labelFont = options?.labelFont ?? .caption, tickFont = options?.tickFont ?? .caption
        Group {
            if labels.y == nil {
                content
            } else {
                content
                    .chartYAxis {
                        if rows.isEmpty {
                            AxisMarks(position: .leading) {
                                AxisGridLine()
                                AxisValueLabel().font(tickFont).foregroundStyle(color)
                            }
                        } else {
                            AxisMarks(position: .leading, values: rows.indices.map { -Double($0) }) { mark in
                                AxisValueLabel { Text(verbatim: rows[mark.index]).font(tickFont).foregroundStyle(color).multilineTextAlignment(.trailing) }
                            }
                        }
                    }
                    .chartYAxisLabel(position: .leading) { if !y.isEmpty { Text(verbatim: y).font(labelFont).foregroundStyle(color).rotationEffect(.degrees(180)) } }
            }
        }
        .chartXAxis {
            switch ticks {
            case .numbers:
                AxisMarks(preset: .aligned) {
                    AxisGridLine()
                    AxisTick()
                    AxisValueLabel(collisionResolution: .disabled).font(tickFont).foregroundStyle(color)
                }
            case .categories: AxisMarks { AxisValueLabel().font(tickFont).foregroundStyle(color) }
            case .places(let places):
                AxisMarks(values: places.map(\.value)) { mark in
                    AxisGridLine()
                    AxisTick()
                    AxisValueLabel(collisionResolution: .greedy) {
                        if let x = mark.as(Double.self), let place = places.first(where: { $0.value == x }) { Text(verbatim: place.name).font(tickFont).foregroundStyle(color) }
                    }
                }
            case .names: AxisMarks { AxisValueLabel(orientation: .vertical).font(tickFont).foregroundStyle(color) }
            }
        }
        .chartXAxisLabel(position: .bottom, alignment: .center) { if !x.isEmpty { Text(verbatim: x).font(labelFont).foregroundStyle(color) } }
        .frame(height: options == nil ? height : nil)
        .preference(key: PlotLabels.self, value: labels)
    }
}

extension View {
    /// Labels the axes and sets the height, both of which can be changed when the plot is saved. An axis that is not drawn has no label.
    func plotAxes(x: LocalizedStringResource?, y: LocalizedStringResource?, height: CGFloat, ticks: PlotTicks = .numbers, rows: [String] = []) -> some View {
        modifier(PlotAxes(labels: PlotLabels(x: x.map { String(localized: $0) }, y: y.map { String(localized: $0) }), ticks: ticks, height: height, rows: rows))
    }
}

/// Draws a plot for print: on white whatever the app's appearance.
@MainActor
enum PlotImage {
    /// The plot is laid out larger or smaller and then scaled to the size asked for, which changes the text with it.
    private static func renderer(_ plot: some View, _ options: PlotOptions) -> ImageRenderer<some View> {
        let width = options.width / options.textScale, height = options.height / options.textScale
        return ImageRenderer(content: noted(plot, options).environment(\.plotOptions, options).padding(12).frame(width: width, height: height)
            // Beyond the edges, so that a part of a pixel there is white too.
            .background(Color.white.padding(-4)).tint(.blue).environment(\.colorScheme, .light))
    }

    @ViewBuilder private static func noted(_ plot: some View, _ options: PlotOptions) -> some View {
        if let note = options.note {
            VStack(alignment: .leading, spacing: 6) {
                plot.frame(maxWidth: .infinity, maxHeight: .infinity)
                Text(verbatim: note).font(.system(size: 8 / options.textScale)).foregroundStyle(.black)
            }
        } else {
            plot
        }
    }

    static func png(_ plot: some View, _ options: PlotOptions) -> Data? {
        let renderer = renderer(plot, options)
        renderer.scale = options.dotsPerInch / 72 * options.textScale
        renderer.isOpaque = true
        guard let image = renderer.cgImage else { return nil }
        let picture = NSBitmapImageRep(cgImage: image)
        // Programs that place the image read its resolution from this.
        picture.size = NSSize(width: Double(image.width) * 72 / options.dotsPerInch, height: Double(image.height) * 72 / options.dotsPerInch)
        return picture.representation(using: .png, properties: [:])
    }

    static func pdf(_ plot: some View, _ options: PlotOptions) -> Data? {
        let data = NSMutableData()
        var isDrawn = false
        renderer(plot, options).render { _, draw in
            var box = CGRect(x: 0, y: 0, width: options.width, height: options.height)
            guard let consumer = CGDataConsumer(data: data), let context = CGContext(consumer: consumer, mediaBox: &box, nil) else { return }
            context.beginPDFPage(nil)
            context.scaleBy(x: options.textScale, y: options.textScale)
            draw(context)
            context.endPDFPage()
            context.closePDF()
            isDrawn = true
        }
        return isDrawn ? data as Data : nil
    }
}

/// Asks for the size, resolution and axis labels before a plot is saved, and shows the result.
struct PlotSaveSheet<Plot: View>: View {
    let plot: Plot
    let fileName: String
    let labels: PlotLabels
    let isExample: Bool
    @Environment(\.dismiss) private var dismiss
    @AppStorage("plotWidth") private var width = PlotOptions().width
    @AppStorage("plotHeight") private var height = PlotOptions().height
    @AppStorage("plotResolution") private var resolution = 300.0
    @AppStorage("plotTextScale") private var textScale = 1.0
    @AppStorage("plotLabelSize") private var labelSize = PlotOptions().labelSize
    @AppStorage("plotTickSize") private var tickSize = PlotOptions().tickSize
    @AppStorage("plotUnit") private var unit = Locale.current.measurementSystem == .us ? PlotOptions.Unit.inches : .centimeters
    @AppStorage("plotIsPDF") private var isPDF = false
    @State private var x: String
    @State private var y: String
    @State private var preview: NSImage?

    init(plot: Plot, fileName: String, labels: PlotLabels, isExample: Bool) {
        self.isExample = isExample
        self.plot = plot
        self.fileName = fileName
        self.labels = labels
        _x = State(initialValue: labels.x ?? "")
        _y = State(initialValue: labels.y ?? "")
    }

    private var options: PlotOptions {
        PlotOptions(width: width, height: height, dotsPerInch: resolution, textScale: textScale, labelSize: Self.allowed(labelSize), tickSize: Self.allowed(tickSize), xLabel: x, yLabel: y,
                    note: isExample ? String(localized: Example.warning) : nil)
    }

    var body: some View {
        let options = options, isAllowed = options.hasAllowedSize && (isPDF || options.hasAllowedPixels)
        VStack(alignment: .leading, spacing: 16) {
            Text("Save Plot").font(.title2.bold())
            HStack(alignment: .top, spacing: 20) {
                Form {
                    Picker("Format", selection: $isPDF) {
                        Text("PNG image").tag(false)
                        Text("PDF").tag(true)
                    }
                    .pickerStyle(.segmented)
                    Picker("Unit", selection: $unit) {
                        Text("cm").tag(PlotOptions.Unit.centimeters)
                        Text("inches").tag(PlotOptions.Unit.inches)
                    }
                    .pickerStyle(.segmented)
                    TextField("Width", value: length($width), format: .number.precision(.fractionLength(0...2)))
                    TextField("Height", value: length($height), format: .number.precision(.fractionLength(0...2)))
                    if !isPDF {
                        HStack {
                            TextField("Resolution (DPI)", value: $resolution, format: .number.precision(.fractionLength(0)).grouping(.never))
                            Menu("Common") { ForEach([150.0, 300, 600, 1200], id: \.self) { dpi in Button("\(Int(dpi), format: .number.grouping(.never))") { resolution = dpi } } }.fixedSize()
                        }
                    }
                    Picker(hasAxes ? "Other text and lines" : "Text and lines", selection: $textScale) {
                        ForEach([0.75, 1, 1.25, 1.5, 2], id: \.self) { Text($0, format: .percent).tag($0) }
                    }
                    if hasAxes {
                        textSize("Axis label size (pt)", $labelSize)
                        textSize("Tick label size (pt)", $tickSize)
                    }
                    if labels.x != nil { TextField("X axis label", text: $x) }
                    if labels.y != nil { TextField("Y axis label", text: $y) }
                }
                .frame(width: 330)
                VStack(alignment: .leading, spacing: 8) {
                    Group {
                        if let preview { Image(nsImage: preview).resizable().scaledToFit().border(.separator) } else { Color.clear }
                    }
                    .frame(width: 360, height: 280)
                    Text(isPDF ? "A PDF is sharp at any size, so it needs no DPI." : "\(options.pixels.width) × \(options.pixels.height) pixels")
                        .font(.subheadline).foregroundStyle(.secondary)
                    if !options.hasAllowedSize {
                        problem("Choose a width and a height between \(range(PlotOptions.sides)).")
                    } else if !isAllowed {
                        problem("Choose a DPI between 72 and 1200, or a smaller size: this image would be too large.")
                    }
                }
            }
            Text("Journals often ask for a width of 8–9 cm for one column or 17–18 cm for two, and 300 DPI or more, with text of 7–12 pt. Check what yours asks for.")
                .font(.subheadline).foregroundStyle(.secondary)
            HStack {
                Button("Original Size and Labels") { reset() }
                Spacer()
                Button("Cancel", role: .cancel) { dismiss() }.keyboardShortcut(.cancelAction)
                Button("Copy Image") { copy(options) }.disabled(!(options.hasAllowedSize && options.hasAllowedPixels))
                Button("Save…") {
                    dismiss()
                    SavePanel.save(isPDF ? PlotImage.pdf(plot, options) : PlotImage.png(plot, options), name: fileName, type: isPDF ? .pdf : .png)
                }
                .keyboardShortcut(.defaultAction).disabled(!isAllowed)
            }
        }
        .padding(20)
        .frame(width: 760)
        .task(id: options) {
            // Waits for a pause in the typing.
            try? await Task.sleep(for: .milliseconds(200))
            guard !Task.isCancelled, options.hasAllowedSize else { return }
            var small = options
            small.dotsPerInch = min(144, 72 * 800 / max(options.width, options.height))
            preview = PlotImage.png(plot, small).flatMap(NSImage.init(data:))
        }
    }

    private var hasAxes: Bool { labels.x != nil || labels.y != nil }

    private static func allowed(_ size: Double) -> Double { min(max(size, PlotOptions.textSizes.lowerBound), PlotOptions.textSizes.upperBound) }

    private func textSize(_ title: LocalizedStringKey, _ size: Binding<Double>) -> some View {
        let allowed = Binding(get: { Self.allowed(size.wrappedValue) }, set: { size.wrappedValue = Self.allowed($0) })
        return HStack {
            TextField(title, value: allowed, format: .number.precision(.fractionLength(0...1)))
            Stepper(title, value: allowed, in: PlotOptions.textSizes).labelsHidden()
        }
    }

    private func length(_ points: Binding<Double>) -> Binding<Double> {
        Binding(get: { points.wrappedValue / unit.points }, set: { points.wrappedValue = $0 * unit.points })
    }

    private func range(_ sides: ClosedRange<Double>) -> String {
        let ends = [sides.lowerBound, sides.upperBound].map { ($0 / unit.points).formatted(.number.precision(.fractionLength(0...1))) }
        return unit == .inches ? String(localized: "\(ends[0]) and \(ends[1]) inches") : String(localized: "\(ends[0]) and \(ends[1]) cm")
    }

    private func problem(_ text: LocalizedStringKey) -> some View {
        Label(text, systemImage: "exclamationmark.triangle").foregroundStyle(.orange).font(.callout).fixedSize(horizontal: false, vertical: true)
    }

    private func reset() {
        (width, height, resolution, textScale) = (PlotOptions().width, PlotOptions().height, 300, 1)
        (labelSize, tickSize) = (PlotOptions().labelSize, PlotOptions().tickSize)
        (x, y) = (labels.x ?? "", labels.y ?? "")
    }

    private func copy(_ options: PlotOptions) {
        guard let data = PlotImage.png(plot, options) else { return NSSound.beep() }
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setData(data, forType: .png)
        dismiss()
    }
}
