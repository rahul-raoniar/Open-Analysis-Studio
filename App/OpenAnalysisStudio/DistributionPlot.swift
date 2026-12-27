import Charts
import OASModels
import SwiftUI

/// The estimated distribution of a random coefficient, with the parts below and above 0 in different colours.
struct DistributionPlot: View {
    let coefficient: RandomCoefficient

    private struct Point: Identifiable {
        let id: Int
        let x: Double
        let density: Double
    }

    var body: some View {
        let above = String(localized: "Above 0: \(Format.percent(coefficient.sharePositive))"), below = String(localized: "Below 0: \(Format.percent(1 - coefficient.sharePositive))")
        let points = points
        let parts = [(name: below, points: points.filter { $0.x <= 0 }), (name: above, points: points.filter { $0.x >= 0 })].filter { $0.points.count > 1 }
        Chart {
            ForEach(parts, id: \.name) { part in
                ForEach(part.points) { p in
                    AreaMark(x: .value("Coefficient", p.x), y: .value("Density", p.density), series: .value("Part", part.name))
                        .foregroundStyle(by: .value("Part", part.name))
                }
            }
            RuleMark(x: .value("Mean", coefficient.mean)).foregroundStyle(.secondary).lineStyle(StrokeStyle(lineWidth: 1, dash: [4, 3]))
        }
        .chartForegroundStyleScale([below: Color.orange.opacity(0.65), above: Color.blue.opacity(0.65)])
        .chartXScale(domain: (points.first?.x ?? 0)...(points.last?.x ?? 1))
        .chartYAxis(.hidden)
        .plotAxes(x: "Coefficient", y: nil, height: 200)
    }

    /// The densities of the distributions in Docs/Maths.md, section 5, from the mean and standard deviation of the coefficient.
    private var points: [Point] {
        let m = coefficient.mean, s = coefficient.deviation
        guard m.isFinite, s.isFinite, s > 0 else { return [] }
        let range: ClosedRange<Double>, density: (Double) -> Double
        switch coefficient.distribution {
        case .normal:
            range = (m - 3.5 * s)...(m + 3.5 * s)
            density = { exp(-pow(($0 - m) / s, 2) / 2) }
        case .uniform:
            let half = 3.0.squareRoot() * s
            range = (m - 1.2 * half)...(m + 1.2 * half)
            density = { abs($0 - m) <= half ? 1 : 0 }
        case .triangular:
            let half = 6.0.squareRoot() * s
            range = (m - 1.1 * half)...(m + 1.1 * half)
            density = { max(0, 1 - abs($0 - m) / half) }
        case .lognormal, .negativeLognormal:
            let sign = m < 0 ? -1.0 : 1, variance = log1p(pow(s / m, 2)), center = log(abs(m)) - variance / 2
            // The long tail is cut where 1% is left.
            let end = exp(center + 2.33 * variance.squareRoot())
            range = sign < 0 ? -end...0 : 0...end
            density = { x in
                let size = sign * x
                return size > 0 ? exp(-pow(log(size) - center, 2) / (2 * variance)) / size : 0
            }
        }
        // 0 is one of the points, so that the two colours meet there.
        var places = (0...240).map { range.lowerBound + (range.upperBound - range.lowerBound) * Double($0) / 240 }
        if range.contains(0), !places.contains(0) { places = (places + [0]).sorted() }
        return places.enumerated().map { Point(id: $0, x: $1, density: density($1)) }
    }
}
