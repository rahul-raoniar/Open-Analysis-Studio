// Work that is too slow for the unit tests, or that is compared with other packages.
//   oas-study simulate [repetitions] [family...]     simulation study, prints a table
//   oas-study fit <csv> <family> <outcome> <group> [--event value] [--status column] [--exposure column]
//                 [--order lowest,...,highest] <variable[=reference]>...
import Foundation
import OASCore
import OASData
import OASModels

let arguments = CommandLine.arguments

/// SplitMix64 (Steele, Lea & Flood, 2014), so that a seed always gives the same data.
struct SeededGenerator: RandomNumberGenerator {
    var state: UInt64
    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
    mutating func uniform() -> Double { Double.random(in: Double.leastNormalMagnitude..<1, using: &self) }
    mutating func normal() -> Double { Distributions.normalQuantile(uniform()) }
}

func text(_ value: Double, _ digits: Int = 3) -> String { String(format: "%.\(digits)f", value) }

struct Scenario {
    let name: String, family: ModelFamily, groups: Int, sizes: ClosedRange<Int>, sigma: Double
    /// Of the constant, a variable of the row, and a yes or no that belongs to the group.
    var b: [Double] { family.isBinary ? [-0.4, 0.7, 0.5] : family.isCount ? [0.4, 0.4, 0.5] : family.isOrdered ? [0, 0.7, 0.5] : [2, 0.4, 0.5] }
    /// α of the negative binomial and p of the durations.
    var shape: Double { family == .negativeBinomial ? 0.6 : family == .exponential ? 1 : 1.5 }
    static let cuts = [-1.0, 0.3, 1.5]

    /// The true value of each parameter in the order of the output.
    var truth: [(name: String, value: Double)] {
        let own: [(String, Double)] = switch family {
        case .negativeBinomial: [("alpha", shape)]
        case .weibull: [("shape p", shape)]
        case .logNormal, .logLogistic: [("scale 1/p", 1 / shape)]
        case .orderedLogit, .orderedProbit: Self.cuts.enumerated().map { ("cut-point \($0 + 1)", $1) }
        default: []
        }
        return (family.isOrdered ? [] : [("constant", b[0])]) + [("row variable", b[1]), ("group yes/no", b[2])] + own + [("sigma", sigma)]
    }

    /// A Poisson count by multiplying uniforms, in pieces that keep the product in range.
    private func poisson(_ mean: Double, _ random: inout SeededGenerator) -> Double {
        var left = mean, count = 0.0
        while left > 0 {
            let part = min(left, 100), limit = exp(-part)
            var product = random.uniform()
            while product > limit { count += 1; product *= random.uniform() }
            left -= part
        }
        return count
    }

    /// A gamma variate with mean 1 and variance `spread` (Marsaglia & Tsang, 2000).
    private func gamma(_ spread: Double, _ random: inout SeededGenerator) -> Double {
        let a = 1 / spread, d = a + 1 - 1.0 / 3, c = 1 / (9 * d).squareRoot()
        while true {
            let z = random.normal(), v = pow(1 + c * z, 3)
            guard v > 0, log(random.uniform()) < 0.5 * z * z + d - d * v + d * log(v) else { continue }
            // Drawn for a + 1, then brought back to a.
            return d * v * pow(random.uniform(), spread) * spread
        }
    }

    /// The outcome of one row, and whether it was observed to its end.
    private func outcome(_ index: Double, _ random: inout SeededGenerator) -> (Cell, Bool) {
        func logistic() -> Double { let u = random.uniform(); return log(u / (1 - u)) }
        switch family {
        case .logit: return (.text(random.uniform() < 1 / (1 + exp(-index)) ? "Yes" : "No"), true)
        case .probit: return (.text(random.uniform() < Distributions.normalCDF(index) ? "Yes" : "No"), true)
        case .poisson: return (.number(poisson(exp(index), &random)), true)
        case .negativeBinomial: return (.number(poisson(exp(index) * gamma(shape, &random), &random)), true)
        case .poissonLindley:
            // Lindley: exponential with chance θ/(1 + θ), otherwise gamma of shape 2.
            let m = exp(index), theta = (1 - m + ((m - 1) * (m - 1) + 8 * m).squareRoot()) / (2 * m)
            var rate = -log(random.uniform()) / theta
            if random.uniform() > theta / (1 + theta) { rate -= log(random.uniform()) / theta }
            return (.number(poisson(rate, &random)), true)
        case .orderedLogit, .orderedProbit:
            let latent = index + (family == .orderedLogit ? logistic() : random.normal())
            return (.text("L\(Self.cuts.count { latent > $0 })"), true)
        default:
            let w = family == .logNormal ? random.normal() : family == .logLogistic ? logistic() : log(-log(random.uniform()))
            let time = index + w / shape, limit = 2 + 1.5 * random.uniform() + 0.8
            return (.number(exp(min(time, limit))), time <= limit)
        }
    }

    /// One simulated data set.
    func fit(seed: UInt64) throws -> FittedModel {
        var random = SeededGenerator(state: seed)
        var y: [Cell] = [], x: [Cell] = [], z: [Cell] = [], g: [Cell] = [], ended: [Cell] = []
        for group in 0..<groups {
            let effect = sigma * random.normal(), marked = group % 2 == 0
            for _ in 0..<Int.random(in: sizes, using: &random) {
                let value = random.normal(), index = b[0] + b[1] * value + (marked ? b[2] : 0) + effect
                let (result, isOver) = outcome(index, &random)
                y.append(result)
                ended.append(.text(isOver ? "Yes" : "No"))
                x.append(.number(value))
                z.append(.text(marked ? "Yes" : "No"))
                g.append(.text("g\(group)"))
            }
        }
        var spec = ModelSpecification(family: family, outcome: 0, event: "Yes", order: (0...3).map { "L\($0)" },
                                      status: ended.contains(.text("No")) ? 4 : nil, group: 3,
                                      predictors: [.init(column: 1), .init(column: 2, reference: "No")])
        spec.effects = .mixed
        return try FittedModel(spec, columns: [("y", y), ("x", x), ("z", z), ("g", g), ("ended", ended)].enumerated().map {
            DataColumn(id: $0, name: $1.0, cells: $1.1)
        })
    }

    func run(_ repetitions: Int, seed: UInt64) {
        let results = Parallel.map(repetitions, cost: 1_000_000) { r in Result { try fit(seed: seed &* 1_000_003 &+ UInt64(r)) } }
        let fits = results.compactMap { try? $0.get() }
        var none = 0, other = 0
        for case .failure(let error) in results {
            if case .noGroupVariation = error as? ModelError { none += 1 } else { other += 1; print("  failed: \(error)") }
        }
        print("\n\(name): \(family.rawValue), \(groups) groups of \(sizes.lowerBound) to \(sizes.upperBound) rows, true sigma \(sigma)")
        print("  \(repetitions) data sets: \(fits.count) fitted, \(none) with sigma estimated as zero, \(other) failed")
        let rejected = Double(fits.count { $0.extraTest!.pValue < 0.05 }) / Double(repetitions)
        print("  sigma = 0 rejected at 5%: \(text(100 * rejected, 1))%")
        guard sigma > 0 else { return }
        print("  parameter      true   mean est.     bias   spread   mean se   95% covers")
        for (k, parameter) in truth.enumerated() {
            let truth = parameter.value
            let e = fits.map { fit -> (value: Double, se: Double, lower: Double, upper: Double) in
                if k < fit.coefficients.count { let c = fit.coefficients[k]; return (c.value, c.standardError, c.lower, c.upper) }
                let s = fit.extraParameters[k - fit.coefficients.count]
                return (s.value, s.standardError, s.lower, s.upper)
            }
            let n = Double(e.count), mean = e.reduce(0) { $0 + $1.value } / n
            let spread = (e.reduce(0) { $0 + ($1.value - mean) * ($1.value - mean) } / (n - 1)).squareRoot()
            let covered = 100 * Double(e.count { $0.lower <= truth && truth <= $0.upper }) / n
            let cells = [text(truth), text(mean), text(mean - truth), text(spread), text(e.reduce(0) { $0 + $1.se } / n), text(covered, 1) + "%"]
            print("  " + parameter.name.padding(toLength: 13, withPad: " ", startingAt: 0)
                + zip(cells, [6, 11, 8, 8, 9, 12]).map { String(repeating: " ", count: max(0, $1 - $0.count)) + $0 }.joined())
        }
        if none > 0 {
            let mean = fits.reduce(0) { $0 + $1.extraParameters.last!.value } / Double(fits.count + none)
            print("  mean sigma counting the \(none) as zero: \(text(mean)), bias \(text(mean - sigma))")
        }
    }
}

switch arguments.dropFirst().first {
case "simulate":
    let repetitions = arguments.count > 2 ? Int(arguments[2])! : 500
    let scenarios = [
        Scenario(name: "Typical", family: .logit, groups: 50, sizes: 5...35, sigma: 0.8),
        Scenario(name: "Few groups", family: .logit, groups: 8, sizes: 15...45, sigma: 0.8),
        Scenario(name: "Small groups", family: .logit, groups: 150, sizes: 2...6, sigma: 1),
        Scenario(name: "Strong differences", family: .logit, groups: 60, sizes: 10...30, sigma: 2.5),
        Scenario(name: "No differences", family: .logit, groups: 50, sizes: 5...35, sigma: 0),
        Scenario(name: "Typical", family: .probit, groups: 50, sizes: 5...35, sigma: 0.5),
        Scenario(name: "Few groups", family: .probit, groups: 8, sizes: 15...45, sigma: 0.5),
        Scenario(name: "Strong differences", family: .probit, groups: 60, sizes: 10...30, sigma: 1.5),
        Scenario(name: "No differences", family: .probit, groups: 50, sizes: 5...35, sigma: 0),
    ]
    // The other models, each with many groups, few groups and none that differ.
    let others: [ModelFamily] = [.poisson, .negativeBinomial, .poissonLindley, .orderedLogit, .orderedProbit, .exponential, .weibull, .logNormal, .logLogistic]
    let more = others.flatMap { [
        Scenario(name: "Typical", family: $0, groups: 50, sizes: 5...35, sigma: 0.5),
        Scenario(name: "Few groups", family: $0, groups: 8, sizes: 15...45, sigma: 0.5),
        Scenario(name: "No differences", family: $0, groups: 50, sizes: 5...35, sigma: 0),
    ] }
    let chosen = arguments.dropFirst(3)
    for (seed, scenario) in (scenarios + more).enumerated() where chosen.isEmpty || chosen.contains(scenario.family.rawValue) {
        scenario.run(repetitions, seed: UInt64(seed + 1))
    }
case "fit" where arguments.count > 6:
    let table = try TextTable.read(contentsOf: URL(fileURLWithPath: arguments[2]))
    var spec = ModelSpecification(family: ModelFamily(rawValue: arguments[3])!, outcome: table[arguments[4]]!.id,
                                  group: table[arguments[5]]!.id, predictors: [])
    var rest = Array(arguments.dropFirst(6))
    while let option = rest.first {
        rest.removeFirst()
        switch option {
        case "--event": spec.event = rest.removeFirst()
        case "--status": spec.status = table[rest.removeFirst()]!.id
        case "--exposure": spec.exposure = table[rest.removeFirst()]!.id
        case "--order": spec.order = rest.removeFirst().split(separator: ",").map(String.init)
        default:
            let parts = option.split(separator: "=").map(String.init)
            spec.predictors.append(.init(column: table[parts[0]]!.id, reference: parts.count > 1 ? parts[1] : nil))
        }
    }
    spec.effects = .mixed
    let fit = try FittedModel(spec, columns: table.columns)
    for c in fit.coefficients { print("\(c.variable)\(c.level ?? ""),\(c.value),\(c.standardError)") }
    for e in fit.extraParameters {
        let name = switch e.kind {
        case .cutpoint(let below, let above): "\(below)|\(above)"
        case .groupDeviation: "sigma"
        default: "\(e.kind)"
        }
        print("\(name),\(e.value),\(e.standardError)")
    }
    print("loglik,\(fit.logLikelihood),0")
default:
    print("usage: oas-study simulate [repetitions] [family...] | fit <csv> <family> <outcome> <group> [options] <variable[=reference]>...")
    exit(2)
}
