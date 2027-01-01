import Foundation
import OASCore

/// Random numbers that are the same in every run and easy to make again in other programs (Park & Miller 1988, with the multiplier 48271).
struct SeriesRandom {
    private var state: UInt64 = 20_000
    /// Between 0 and 1, never one of them.
    mutating func uniform() -> Double {
        state = state * 48_271 % 2_147_483_647
        return Double(state) / 2_147_483_647
    }
    mutating func normal() -> Double { Distributions.normalQuantile(uniform()) }
}

/// Forecasts of models whose later values have no simple distribution: many possible futures, each step by step.
struct SimulatedForecasts {
    static let paths = 10_000
    /// Of each step, over all futures.
    private(set) var means: [Double] = []
    private(set) var limits: [(low80: Double, high80: Double, low95: Double, high95: Double)] = []

    /// `step` gives the next value of future number `i`, which is `h` steps after the end.
    init(_ horizon: Int, areCounts: Bool = false, step: (_ h: Int, _ i: Int, _ random: inout SeriesRandom) -> Double) {
        var random = SeriesRandom(), values = [Double](repeating: 0, count: Self.paths)
        for h in 0..<horizon {
            for i in values.indices { values[i] = step(h, i, &random) }
            means.append(values.reduce(0, +) / Double(Self.paths))
            let sorted = values.sorted()
            func at(_ p: Double) -> Double {
                // A count that is reached by at least this share, and between two values for others.
                let place = areCounts ? (p * Double(Self.paths)).rounded() - 1 : p * Double(Self.paths - 1), low = Int(place)
                return low + 1 < Self.paths ? sorted[low] + (place - Double(low)) * (sorted[low + 1] - sorted[low]) : sorted[low]
            }
            limits.append((at(0.1), at(0.9), at(0.025), at(0.975)))
        }
    }
}
