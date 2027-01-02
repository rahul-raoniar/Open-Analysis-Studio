import Foundation
import OASCore
import OASData
import OASDistributions

/// oas-study distributions <csv> [speed|pvalues|size] [data sets]
func studyDistributions(_ arguments: [String]) throws {
    let table = try TextTable.read(contentsOf: URL(fileURLWithPath: arguments[0])), part = arguments.count > 1 ? arguments[1] : "speed", sets = arguments.count > 2 ? Int(arguments[2])! : 300
    let samples = table.columns.compactMap { c in DistributionKind(rawValue: c.name).map { ($0, (c.numbers ?? []).compactMap { $0 }) } }
    let clock = ContinuousClock()
    switch part {
    case "speed":
        // Every distribution on every column, which also shows which ones find no best fit.
        for (kind, x) in samples {
            var all: DistributionComparison?
            let time = try clock.measure { all = try DistributionComparison(DistributionKind.allCases, x, areCounts: kind.isCount) }
            let missing = all!.skipped.filter { $0.problem == .noFiniteMaximum || $0.problem == .notConverged }.map { "\($0.kind.rawValue)\($0.problem == .notConverged ? "!" : "")" }
            let own = all!.fits.firstIndex { $0.kind == kind }.map { $0 + 1 } ?? 0
            print("\(kind.rawValue) \(time.formatted(.units(allowed: [.milliseconds]))) best \(all!.fits[0].kind.rawValue), own rank \(own) of \(all!.fits.count), without a best fit: \(missing.joined(separator: " "))")
        }
    case "pvalues":
        // For comparison with scipy.stats.goodness_of_fit.
        for (kind, x) in samples where !kind.isCount {
            let fit = try FittedDistribution(kind, x)
            var p: DistributionBootstrap?
            let time = clock.measure { p = DistributionBootstrap(fit, samples: 999) }
            print("\(kind.rawValue),\(p?.andersonDarling ?? .nan),\(p?.cramerVonMises ?? .nan),\(p?.kolmogorovSmirnov ?? .nan),\(p?.samples ?? 0),\(time.formatted(.units(allowed: [.milliseconds])))")
        }
    default:
        // How often a test at 5% and 10% rejects the distribution that the values come from, and how often the 95% intervals hold the truth.
        for n in [30, 200] {
            for (kind, x) in samples where !kind.isCount {
                let truth = try FittedDistribution(kind, x)
                let results = Parallel.map(sets, cost: 1_000_000) { i -> (p: Double, covered: [Bool])? in
                    guard let fit = try? FittedDistribution(kind, truth.draws(n, seed: UInt64(1000 + i))), let p = DistributionBootstrap(fit, samples: 99, seed: UInt64(i + 7)) else { return nil }
                    return (p.main, zip(fit.estimates, truth.parameters).map { e, t in e.lower.map { $0 <= t && t <= e.upper! } ?? true })
                }.compactMap { $0 }
                let count = Double(results.count)
                func share(_ f: ((p: Double, covered: [Bool])) -> Bool) -> String { text(100 * Double(results.count(where: f)) / count, 1) }
                let coverage = truth.estimates.indices.map { k in truth.estimates[k].standardError == nil ? "-" : share { $0.covered[k] } }
                print("n=\(n) \(kind.rawValue): \(results.count) of \(sets) fitted, rejected at 5%: \(share { $0.p <= 0.05 }), at 10%: \(share { $0.p <= 0.1 }), covered: \(coverage.joined(separator: " "))")
            }
        }
    }
}
