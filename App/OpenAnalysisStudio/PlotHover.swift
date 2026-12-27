import Charts
import SwiftUI

/// Shows values beside the pointer, and a summary of the part of a plot that is dragged over. Only on screen, never in saved images.
/// It keeps its own state, so that moving the pointer does not draw the plot again.
struct PlotHover: View {
    struct Found: Equatable {
        var lines: [String]
        /// Where the values are, if that is not under the pointer.
        var mark: CGPoint?
        /// A line across the plot at the place whose values are shown.
        var guide: CGPoint?
    }
    /// The plot's own area within this view.
    let area: CGRect
    /// The direction that a selection spans in full: nil for a free rectangle.
    var fullAxis: Axis?
    let find: (CGPoint) -> Found?
    let select: ((CGRect) -> [String])?

    @State private var found: Found?
    @State private var place = CGPoint.zero
    /// A click keeps the values until the next one.
    @State private var isKept = false
    @State private var selection: CGRect?

    var body: some View {
        ZStack(alignment: .topLeading) {
            Color.clear.contentShape(.rect)
            if let selection {
                Rectangle().fill(.tint.opacity(0.14)).overlay { Rectangle().strokeBorder(.tint, lineWidth: 1) }
                    .frame(width: selection.width, height: selection.height).offset(x: selection.minX, y: selection.minY)
                if let lines = select?(selection) { tip(lines, at: CGPoint(x: selection.maxX, y: selection.minY)) }
            } else if let found {
                if let guide = found.guide {
                    Path { p in
                        if fullAxis == .horizontal { p.move(to: CGPoint(x: area.minX, y: guide.y)); p.addLine(to: CGPoint(x: area.maxX, y: guide.y)) } else { p.move(to: CGPoint(x: guide.x, y: area.minY)); p.addLine(to: CGPoint(x: guide.x, y: area.maxY)) }
                    }
                    .stroke(.secondary, style: StrokeStyle(lineWidth: 1, dash: [3, 3]))
                }
                if let mark = found.mark { Circle().strokeBorder(.primary, lineWidth: 1.5).frame(width: 13, height: 13).position(mark) }
                tip(found.lines, at: found.mark ?? place)
            }
        }
        .onContinuousHover { phase in
            guard !isKept, selection == nil else { return }
            if case .active(let point) = phase { show(point) } else { found = nil }
        }
        .gesture(DragGesture(minimumDistance: 0)
            .onChanged { drag in
                guard select != nil, max(abs(drag.translation.width), abs(drag.translation.height)) > 4, area.contains(drag.startLocation) else { return }
                (found, isKept, selection) = (nil, false, rectangle(drag.startLocation, drag.location))
            }
            .onEnded { drag in
                guard max(abs(drag.translation.width), abs(drag.translation.height)) <= 4 else { return }
                let wasShown = isKept || selection != nil
                (selection, isKept) = (nil, false)
                show(drag.location)
                isKept = !wasShown && found != nil
            })
        .accessibilityHidden(true)
    }

    private func show(_ point: CGPoint) {
        let new = area.contains(point) ? find(point) : nil
        if new != nil { place = point }
        if new != found { found = new }
    }

    private func rectangle(_ a: CGPoint, _ b: CGPoint) -> CGRect {
        var r = CGRect(x: min(a.x, b.x), y: min(a.y, b.y), width: abs(a.x - b.x), height: abs(a.y - b.y)).intersection(area)
        if r.isNull { r = CGRect(origin: a, size: .zero) }
        switch fullAxis {
        case .vertical: (r.origin.y, r.size.height) = (area.minY, area.height)
        case .horizontal: (r.origin.x, r.size.width) = (area.minX, area.width)
        case nil: break
        }
        return r
    }

    private func tip(_ lines: [String], at point: CGPoint) -> some View {
        Beside(point: point) {
            VStack(alignment: .leading, spacing: 2) {
                ForEach(lines.indices, id: \.self) { Text(verbatim: lines[$0]).font(.system(size: 12.5, weight: $0 == 0 ? .semibold : .regular)).lineLimit(2) }
            }
            .foregroundStyle(.primary)
            .padding(.horizontal, 9).padding(.vertical, 6)
            .background(.regularMaterial, in: .rect(cornerRadius: 8))
            .overlay { RoundedRectangle(cornerRadius: 8).strokeBorder(.separator) }
            .shadow(color: .black.opacity(0.15), radius: 5, y: 2)
        }
        .allowsHitTesting(false)
    }
}

/// Places a view next to a point, and moves it to stay inside.
private struct Beside: Layout {
    let point: CGPoint

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize { proposal.replacingUnspecifiedDimensions() }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        for view in subviews {
            let size = view.sizeThatFits(ProposedViewSize(width: min(300, bounds.width), height: nil))
            var x = point.x + 14, y = point.y - size.height - 10
            if x + size.width > bounds.width { x = point.x - size.width - 14 }
            if y < 0 { y = point.y + 16 }
            x = max(0, min(x, bounds.width - size.width))
            y = max(0, min(y, bounds.height - size.height))
            view.place(at: CGPoint(x: bounds.minX + x, y: bounds.minY + y), proposal: ProposedViewSize(size))
        }
    }
}

/// What the pointer finds in one panel.
struct PlotFinder {
    let panel: PlotContent.Panel
    let content: PlotContent
    let design: PlotDesign
    let proxy: ChartProxy
    let area: CGRect

    private var isFlipped: Bool { content.isFlipped }
    /// Histograms and bars are selected along the axis of their values or categories.
    var fullAxis: Axis? {
        guard [.histogram, .density, .cumulative, .bar, .timeSeries].contains(design.kind) else { return nil }
        return isFlipped ? .horizontal : .vertical
    }
    var canSelect: Bool { !panel.samples.isEmpty }

    private func screen(_ x: Double, _ y: Double) -> CGPoint? {
        guard let a = proxy.position(forX: x), let b = proxy.position(forY: y) else { return nil }
        return CGPoint(x: area.minX + a, y: area.minY + b)
    }

    private func values(_ p: CGPoint) -> (x: Double, y: Double)? {
        guard let x = proxy.value(atX: p.x - area.minX, as: Double.self), let y = proxy.value(atY: p.y - area.minY, as: Double.self) else { return nil }
        return (x, y)
    }

    func find(_ p: CGPoint) -> PlotHover.Found? {
        var nearest: (distance: CGFloat, point: PlotContent.Point, at: CGPoint)?
        for point in panel.points where design.kind != .timeSeries {
            guard let at = screen(point.x, point.y) else { continue }
            let distance = hypot(at.x - p.x, at.y - p.y)
            if distance < min(nearest?.distance ?? .infinity, 14) { nearest = (distance, point, at) }
        }
        if let nearest { return .init(lines: describe(nearest.point), mark: nearest.at) }
        guard let here = values(p) else { return nil }
        // Of zones on top of each other, the smallest.
        let zone = panel.zones.filter { $0.x.contains(here.x) && $0.y.contains(here.y) }.min { size($0) < size($1) }
        if let zone { return .init(lines: zone.lines, guide: zone.middle.flatMap { screen($0, content.y.lowerBound) }) }
        return curves(here, p)
    }

    private func size(_ z: PlotContent.Zone) -> Double { (z.x.upperBound - z.x.lowerBound) * (z.y.upperBound - z.y.lowerBound) }

    private func describe(_ point: PlotContent.Point) -> [String] {
        let (a, b) = isFlipped ? (point.y, point.x) : (point.x, point.y)
        var lines: [String] = []
        if design.kind.hasGroupsOnAxis {
            let names = (isFlipped ? content.yTicks : content.xTicks) ?? [], place = Int(a.rounded())
            if names.indices.contains(place), !names[place].name.isEmpty { lines.append(names[place].name) }
            if !content.series.isEmpty { lines.append(content.series[point.series]) }
            if let own = point.detail { return lines + own }
            return lines + ["\(valueName): \(Format.number(b))"]
        }
        if !content.series.isEmpty { lines.append(content.series[point.series]) }
        lines += ["\(content.xLabel): \(content.isDate ? content.day(a) : Format.number(a))", "\(content.yLabel): \(Format.number(b))"]
        return lines + (point.detail ?? [])
    }

    private var valueName: String { isFlipped ? content.xLabel : content.yLabel }

    /// The height of every curve at the pointer.
    private func curves(_ here: (x: Double, y: Double), _ p: CGPoint) -> PlotHover.Found? {
        guard [.density, .cumulative, .line, .scatter, .bubble].contains(design.kind) else { return nil }
        var lines: [String] = []
        for path in panel.paths where !path.isInk && !path.isDashed && !path.isThin {
            guard let y = path.value(at: here.x, isStep: design.kind == .cumulative) else { continue }
            let shown = design.kind == .cumulative ? y.formatted(.percent.precision(.fractionLength(0...1))) : Format.number(y)
            lines.append((content.series.isEmpty ? design.kind == .scatter || design.kind == .bubble ? String(localized: "Trend") : content.yLabel : content.series[path.series]) + ": " + shown)
        }
        guard !lines.isEmpty else { return nil }
        return .init(lines: ["\(content.xLabel): \(content.isDate ? content.day(here.x) : Format.number(here.x))"] + lines, guide: p)
    }

    /// Counts all rows inside, also those whose points were left out of the drawing.
    func summary(_ r: CGRect) -> [String] {
        guard let a = values(CGPoint(x: r.minX, y: r.maxY)), let b = values(CGPoint(x: r.maxX, y: r.minY)) else { return [] }
        let xs = min(a.x, b.x)...max(a.x, b.x), ys = min(a.y, b.y)...max(a.y, b.y)
        let along = isFlipped ? ys : xs, across = isFlipped ? xs : ys, isOneWay = fullAxis != nil
        let inside = panel.samples.filter { along.contains($0.x) && (isOneWay || across.contains($0.y)) }, all = panel.samples.count
        var lines = [String(localized: "\(inside.count) of \(all) rows (\((Double(inside.count) / Double(max(1, all))).formatted(.percent.precision(.fractionLength(0...1)))))")]
        func between(_ name: String, _ v: ClosedRange<Double>, _ isDate: Bool = false) -> String {
            isDate ? "\(name): \(content.day(v.lowerBound)) – \(content.day(v.upperBound))" : "\(name): \(Format.number(v.lowerBound)) – \(Format.number(v.upperBound))"
        }
        func mean(_ name: String, _ v: [Double]) { if !v.isEmpty { lines.append(String(localized: "Mean of \(name): \(Format.number(v.reduce(0, +) / Double(v.count)))")) } }
        switch design.kind {
        case .bar: break
        case .timeSeries:
            lines.append(between(content.xLabel, along, content.isDate))
            if design.y != nil { mean(content.valueName, inside.map(\.y)) }
        case .histogram, .density, .cumulative:
            lines.append(between(isFlipped ? content.yLabel : content.xLabel, along))
            mean(isFlipped ? content.yLabel : content.xLabel, inside.map(\.x))
        case .heatmap: break
        case .box, .violin, .strip, .means:
            lines.append(between(content.valueName, across))
            mean(content.valueName, inside.map(\.y))
        default:
            lines += [between(content.xLabel, along, content.isDate), between(content.valueName, across)]
            if !content.isDate { mean(content.xLabel, inside.map(\.x)) }
            mean(content.valueName, inside.map(\.y))
        }
        if content.series.count > 1 {
            for (s, name) in content.series.enumerated().prefix(6) { lines.append("\(name): \(inside.count { $0.series == s })") }
        }
        return lines
    }
}

extension PlotContent.Path {
    /// The height of the line at x, or nil beyond its ends.
    func value(at x: Double, isStep: Bool) -> Double? {
        guard let first = points.first, let last = points.last, x >= first.x, x <= last.x else { return nil }
        // The last point that is not to the right of x.
        var low = 0, high = points.count - 1
        while low < high { let middle = (low + high + 1) / 2; if points[middle].x <= x { low = middle } else { high = middle - 1 } }
        guard !isStep, low + 1 < points.count, points[low + 1].x > points[low].x else { return points[low].y }
        let a = points[low], b = points[low + 1]
        return a.y + (b.y - a.y) * (x - a.x) / (b.x - a.x)
    }
}
