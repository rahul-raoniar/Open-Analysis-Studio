import Foundation
import OASCore
import OASData
import Testing
@testable import OASDistributions

private let dataFolder = URL(fileURLWithPath: #filePath)
    .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent().appending(path: "Validation/data")

/// The columns of Validation/data/distributions.csv, each drawn from the distribution it is named after.
private let samples: [DistributionKind: [Double]] = {
    let table = try! TextTable.read(contentsOf: dataFolder.appending(path: "distributions.csv"))
    return Dictionary(uniqueKeysWithValues: table.columns.map { (DistributionKind(rawValue: $0.name)!, ($0.numbers ?? []).compactMap { $0 }) })
}()
private let fits = samples.mapValues { _ in 0 }.keys.reduce(into: [DistributionKind: FittedDistribution]()) { $0[$1] = try? FittedDistribution($1, samples[$1]!) }
private let measurements = DistributionKind.allCases.filter { !$0.isCount }

@Suite struct DistributionFitTests {
    @Test func everyDistributionHasDataAndAFit() {
        #expect(samples.count == DistributionKind.allCases.count)
        for kind in DistributionKind.allCases { #expect(fits[kind] != nil, "\(kind)") }
    }

    /// The derivatives that come with the arithmetic, against differences of the density.
    @Test(arguments: DistributionKind.allCases) func derivatives(kind: DistributionKind) throws {
        let p = try #require(fits[kind]).parameters, x = samples[kind]![7]
        guard !kind.isIrregular else { return }
        let jet = kind.logDensity(p.indices.map { Jet.variable(p[$0], $0) })(x)
        #expect(abs(jet.value - kind.logDensity(p)(x)) < 1e-10 * (1 + abs(jet.value)))
        for i in p.indices {
            func slope(_ q: [Double]) -> SIMD4<Double> { kind.logDensity(q.indices.map { Jet.variable(q[$0], $0) })(x).gradient }
            let h = 1e-4 * max(abs(p[i]), 0.1)
            var up = p, down = p
            up[i] += h; down[i] -= h
            let first = (kind.logDensity(up)(x) - kind.logDensity(down)(x)) / (2 * h), second = (slope(up) - slope(down)) / (2 * h)
            #expect(abs(first - jet.gradient[i]) < 1e-5 * (1 + abs(first)), "\(kind), parameter \(i)")
            let h2 = jet.hessian(p.count)
            for j in p.indices { #expect(abs(second[j] - h2[i, j]) < 1e-4 * (1 + abs(second[j])), "\(kind), parameters \(i) and \(j)") }
        }
    }

    /// The density is the slope of P(X ≤ x), the tails add up to 1, and the quantiles go back to the values.
    @Test(arguments: measurements) func tailsFitTheDensity(kind: DistributionKind) throws {
        let fit = try #require(fits[kind]), tails = kind.tails(fit.parameters)
        for q in [0.02, 0.3, 0.77, 0.98] {
            let x = fit.quantiles([q])[0], t = tails(x), h = 1e-5 * max(abs(x), 0.1)
            #expect(abs(t.lower - q) < 1e-9 && abs(t.lower + t.upper - 1) < 1e-12, "\(kind) at \(q)")
            let slope = (tails(x + h).lower - tails(x - h).lower) / (2 * h), density = fit.density([x])[0]
            #expect(abs(slope - density) < 1e-5 * (1 + density), "\(kind) at \(q)")
        }
    }

    @Test(arguments: measurements) func drawsFollowTheDistribution(kind: DistributionKind) throws {
        let fit = try #require(fits[kind]), n = 20_000
        var random = DistributionRandom(seed: 5)
        let x = (0..<n).map { _ in kind.draw(fit.parameters, &random) }.sorted()
        // Above this in about one of 20,000 samples.
        #expect(FittedDistribution.distances(x, kind.tails(fit.parameters)).kolmogorovSmirnov < 2.3 / Double(n).squareRoot(), "\(kind)")
    }

    @Test(arguments: DistributionKind.allCases.filter(\.isCount)) func countsAddUpToOne(kind: DistributionKind) throws {
        let fit = try #require(fits[kind]), x = (0...3000).map(Double.init)
        // The zeta and Yule–Simon distributions have long tails.
        let total: Double = fit.density(x).reduce(0, +), tolerance: Double = [.zeta, .yuleSimon].contains(kind) ? 1e-3 : 1e-10
        #expect(abs(total - 1) < tolerance, "\(kind)")
    }

    @Test func zetaFunction() {
        let atTwo: Double = Double.pi * Double.pi / 6, atFour: Double = pow(Double.pi, 4) / 90
        #expect(abs(DistributionKind.zetaFunction(2.0) - atTwo) < 1e-14)
        #expect(abs(DistributionKind.zetaFunction(4.0) - atFour) < 1e-14)
        #expect(abs(DistributionKind.zetaFunction(1.01) - 100.5779433384968) < 1e-9)
    }

    @Test func intervalsStayWithinThePossibleValues() {
        for (kind, fit) in fits {
            for (e, parameter) in zip(fit.estimates, kind.parameters) where e.standardError != nil {
                #expect(e.lower! < e.value && e.value < e.upper!, "\(kind)")
                if parameter.domain == .positive { #expect(e.lower! > 0) }
                if parameter.domain == .unit { #expect(e.lower! > 0 && e.upper! < 1) }
            }
        }
    }

    @Test func saysWhyADistributionDoesNotApply() {
        func problem(_ kind: DistributionKind, _ x: [Double]) -> DistributionProblem? {
            do { _ = try FittedDistribution(kind, x); return nil } catch { return error as? DistributionProblem }
        }
        let x = (1...20).map { Double($0) / 2 }
        #expect(problem(.normal, [1, 2, 3]) == .tooFewValues(needed: 10))
        #expect(problem(.normal, Array(repeating: 2, count: 20)) == .constant)
        #expect(problem(.gamma, x + [0]) == .needsPositive)
        #expect(problem(.exponential, x + [0]) == nil)
        #expect(problem(.exponential, x + [-1]) == .needsNonNegative)
        #expect(problem(.beta, x) == .needsUnitInterval)
        #expect(problem(.poisson, x) == .needsWholeNumbers)
        #expect(problem(.zeta, (0...20).map(Double.init)) == .needsCountsFromOne)
        // Counts that vary as much as Poisson or more have no best number of trials, and evenly spread values no heavy tails.
        #expect(problem(.binomial, samples[.negativeBinomial]!) == .noFiniteMaximum)
        #expect(problem(.studentT, x) == .noFiniteMaximum)
    }

    /// The units of the data do not matter: the same fit, and the log-likelihood moves by n log c.
    @Test func unitsDoNotMatter() throws {
        for kind in measurements where kind.support != .unit && kind != .chiSquared {
            let x = samples[kind]!, a = try #require(fits[kind]), b = try FittedDistribution(kind, x.map { $0 * 1000 })
            #expect(abs(a.logLikelihood - b.logLikelihood - Double(x.count) * log(1000)) < 1e-5, "\(kind)")
            #expect(abs(a.distances!.kolmogorovSmirnov - b.distances!.kolmogorovSmirnov) < 1e-5, "\(kind)")
        }
    }

    @Test func ranking() throws {
        let all = try DistributionComparison(DistributionKind.allCases, samples[.gamma]!, areCounts: false)
        #expect(all.fits.count + all.skipped.count == measurements.count)
        let total: Double = all.fits.reduce(0.0) { $0 + all.weight($1) }
        #expect(abs(total - 1) < 1e-12)
        #expect(all.top.contains { $0.kind == .gamma } && !all.top.contains { $0.kind == .normal })
        for criterion in DistributionComparison.Criterion.all(counts: false) {
            let values = all.ranked(by: criterion).compactMap(criterion.value)
            #expect(values == values.sorted(by: criterion == .logLikelihood ? (>) : (<)))
        }
        // A distribution is never better than one that contains it.
        func l(_ kind: DistributionKind) -> Double? { all.fits.first { $0.kind == kind }?.logLikelihood }
        if let whole = l(.generalizedGamma) { #expect(whole >= max(l(.gamma)!, l(.weibull)!) - 1e-7) }
        #expect(DistributionComparison.looksLikeCounts(samples[.poisson]!) && !DistributionComparison.looksLikeCounts(samples[.gamma]!))
    }

    @Test func bootstrapTellsGoodFitsFromPoorOnes() throws {
        let x = samples[.gamma]!
        let good = try #require(DistributionBootstrap(fits[.gamma]!, samples: 199)), poor = try #require(DistributionBootstrap(FittedDistribution(.normal, x), samples: 199))
        #expect(good.main > 0.05 && poor.main < 0.02)
        #expect(DistributionBootstrap(fits[.gamma]!, samples: 199) == good)
        #expect(DistributionBootstrap(fits[.poisson]!) == nil)
        #expect(DistributionBootstrap(fits[.gamma]!, isCancelled: { true }) == nil)
    }

    /// Neighbouring seeds once gave the same numbers, shifted by one, which made the p-values wrong.
    @Test func simulatedSamplesAreIndependent() {
        var seen: Set<Double> = []
        for seed in 0..<50 {
            var random = DistributionRandom(seed: 1_000_003 + UInt64(seed))
            for _ in 0..<200 { seen.insert(random.uniform()) }
        }
        #expect(seen.count == 50 * 200)
    }

    /// Against 4,999 samples simulated and fitted with NumPy and SciPy, on the same values.
    @Test(arguments: [(DistributionKind.laplace, 0.0816, 0.1022, 0.3616), (.normal, 0.8908, 0.8942, 0.8032), (.exponential, 0.7078, 0.683, 0.5204)])
    func bootstrapMatchesPython(kind: DistributionKind, ad: Double, cvm: Double, ks: Double) throws {
        let p = try #require(DistributionBootstrap(fits[kind]!))
        // Four standard errors of the two simulations.
        func agree(_ a: Double, _ b: Double) -> Bool { abs(a - b) < 4 * (b * (1 - b) * (1.0 / 999 + 1.0 / 4999)).squareRoot() }
        #expect(agree(p.andersonDarling!, ad) && agree(p.cramerVonMises, cvm) && agree(p.kolmogorovSmirnov, ks))
    }

    /// Where rounding makes x and 1 − x add up to more than 1, both halves once asked each other without end.
    @Test func betaFunctionEndsAtTheBalancePoint() {
        // At 1e8 the logarithms inside are so large that fewer digits are left.
        for (a, tolerance) in [(1.0, 1e-7), (3, 1e-7), (50, 1e-7), (1e4, 1e-7), (1e6, 1e-7), (1e8, 1e-6)] {
            for x in [0.5, 0.5.nextUp, 0.5.nextDown] {
                let t = Distributions.betaTails(x, complement: 0.5.nextUp, a: a, b: a)
                #expect(abs(t.lower - 0.5) < tolerance && abs(t.upper - 0.5) < tolerance)
            }
        }
    }
}
