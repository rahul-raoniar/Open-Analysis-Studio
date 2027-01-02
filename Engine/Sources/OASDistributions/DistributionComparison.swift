import Foundation
import OASCore
import Synchronization

/// Several distributions fitted to the same values.
public struct DistributionComparison: Sendable {
    public struct Skipped: Identifiable, Sendable {
        public let kind: DistributionKind
        public let problem: DistributionProblem
        public var id: DistributionKind { kind }
    }

    /// What the ranking goes by. Smaller is better for all but the log-likelihood.
    public enum Criterion: String, CaseIterable, Sendable {
        case aicc, aic, bic, logLikelihood, andersonDarling, cramerVonMises, kolmogorovSmirnov, chiSquared

        /// The ones that apply.
        public static func all(counts: Bool) -> [Criterion] {
            [.aicc, .aic, .bic, .logLikelihood] + (counts ? [.chiSquared] : [.andersonDarling, .cramerVonMises, .kolmogorovSmirnov])
        }
        public func value(_ fit: FittedDistribution) -> Double? {
            switch self {
            case .aicc: fit.aicc
            case .aic: fit.aic
            case .bic: fit.bic
            case .logLikelihood: fit.logLikelihood
            case .andersonDarling: fit.distances?.andersonDarling
            case .cramerVonMises: fit.distances?.cramerVonMises
            case .kolmogorovSmirnov: fit.distances?.kolmogorovSmirnov
            case .chiSquared: fit.chiSquared?.statistic
            }
        }
    }

    public let values: [Double]
    /// Lowest AICc first.
    public let fits: [FittedDistribution]
    public let skipped: [Skipped]
    /// Whether the values are counts, whose likelihoods cannot be compared with those of measurements.
    public let areCounts: Bool

    /// Whether whole numbers look like counts more than like rounded measurements.
    public static func looksLikeCounts(_ values: [Double]) -> Bool {
        guard let low = values.min(), low >= 0, values.allSatisfy({ $0 == $0.rounded() && $0 < 1e9 }) else { return false }
        return Set(values).count <= max(30, values.count / 10)
    }

    public init(_ kinds: [DistributionKind], _ values: [Double], areCounts: Bool, isCancelled: @escaping @Sendable () -> Bool = { false }) throws {
        let sample = DistributionSample(values), kinds = kinds.filter { $0.isCount == areCounts }
        guard sample.count >= DistributionSample.fewest else { throw DistributionProblem.tooFewValues(needed: DistributionSample.fewest) }
        guard sample.high > sample.low else { throw DistributionProblem.constant }
        let outcomes = Parallel.map(kinds.count, cost: 1_000_000) { i in Result { try FittedDistribution(kinds[i], sample, isCancelled: isCancelled) } }
        if isCancelled() { throw CancellationError() }
        var fits: [FittedDistribution] = [], skipped: [Skipped] = []
        for (kind, outcome) in zip(kinds, outcomes) {
            switch outcome {
            case .success(let fit): fits.append(fit)
            case .failure(let error): skipped.append(Skipped(kind: kind, problem: error as? DistributionProblem ?? .notConverged))
            }
        }
        self.values = sample.sorted
        self.areCounts = areCounts
        self.fits = Self.sorted(fits) { $0.aicc }
        self.skipped = skipped
    }

    /// Smallest first. Distributions can turn into each other, such as the folded normal far from 0 into the normal. Such equal fits differ
    /// only by rounding and stay in the order of the catalogue, which begins with the best known.
    private static func sorted(_ fits: [FittedDistribution], _ key: (FittedDistribution) -> Double) -> [FittedDistribution] {
        let order = Dictionary(uniqueKeysWithValues: DistributionKind.allCases.enumerated().map { ($1, $0) })
        let keyed = fits.map { fit in (fit: fit, key: (key(fit) * 1e5).rounded(), order: order[fit.kind] ?? 0) }
        return keyed.sorted { ($0.key, $0.order) < ($1.key, $1.order) }.map(\.fit)
    }

    /// Best first. Fits without the statistic come last.
    public func ranked(by criterion: Criterion) -> [FittedDistribution] {
        func key(_ f: FittedDistribution) -> Double { criterion.value(f).map { criterion == .logLikelihood ? -$0 : $0 } ?? .infinity }
        return Self.sorted(fits, key)
    }

    /// How far the AICc of a fit lies above the lowest.
    public func difference(_ fit: FittedDistribution) -> Double { fit.aicc - (fits.first?.aicc ?? 0) }

    /// Akaike weights (Burnham & Anderson 2002), which add up to 1 over the fits.
    public func weight(_ fit: FittedDistribution) -> Double { exp(-difference(fit) / 2) / fits.reduce(0) { $0 + exp(-difference($1) / 2) } }

    /// The fits too close to the best for the data to tell them apart: AICc within 2.
    public var top: [FittedDistribution] { fits.filter { difference($0) <= 2 } }
}

/// p-values for the fit of a distribution whose parameters come from the same values, by simulation (Stute, González Manteiga & Presedo Quindimil 1993).
public struct DistributionBootstrap: Sendable, Equatable {
    public let kolmogorovSmirnov: Double, cramerVonMises: Double
    public let andersonDarling: Double?
    /// The simulated samples that were used.
    public let samples: Int

    /// The p-value of the Anderson–Darling test, or of Cramér and von Mises where that has none.
    public var main: Double { andersonDarling ?? cramerVonMises }

    /// Nil for counts. `progress` is told the share that is done, from several threads.
    public init?(_ fit: FittedDistribution, samples: Int = 999, seed: UInt64 = 1, progress: @Sendable (Double) -> Void = { _ in }, isCancelled: @Sendable () -> Bool = { false }) {
        guard let observed = fit.distances else { return nil }
        let truth = fit.parameters, kind = fit.kind, done = Atomic(0)
        let drawn = Parallel.map(samples, cost: 1_000_000) { i -> FittedDistribution.Distances? in
            if isCancelled() { return nil }
            defer { progress(Double(done.wrappingAdd(1, ordering: .relaxed).newValue) / Double(samples)) }
            var random = DistributionRandom(seed: seed &* 1_000_003 &+ UInt64(i))
            let sample = DistributionSample((0..<fit.count).map { _ in kind.draw(truth, &random) })
            guard sample.low.isFinite, sample.high.isFinite, sample.high > sample.low, let p = DistributionSearch.refit(kind, sample, from: truth) else { return nil }
            let d = FittedDistribution.distances(sample.sorted, kind.tails(p))
            return d.kolmogorovSmirnov.isFinite ? d : nil
        }
        if isCancelled() { return nil }
        let used = drawn.compactMap { $0 }
        // A p-value from a selected part of the samples would mislead.
        guard used.count >= samples * 9 / 10 else { return nil }
        func p(_ value: Double, _ of: (FittedDistribution.Distances) -> Double) -> Double { Double(1 + used.count { of($0) >= value }) / Double(used.count + 1) }
        self.samples = used.count
        kolmogorovSmirnov = p(observed.kolmogorovSmirnov, \.kolmogorovSmirnov)
        cramerVonMises = p(observed.cramerVonMises, \.cramerVonMises)
        andersonDarling = observed.andersonDarling.map { p($0) { $0.andersonDarling ?? .infinity } }
    }
}
