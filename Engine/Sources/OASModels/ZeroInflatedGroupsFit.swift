import Foundation
import OASCore

/// Fits zero-inflated models with random intercepts. Docs/Maths.md, section 13, *Starting values* and *When σ is zero*.
extension Estimator {
    private struct Parts: Equatable {
        let counts: Bool, zeros: Bool
        var count: Int { (counts ? 1 : 0) + (zeros ? 1 : 0) }
    }

    /// Where a climb ended.
    private struct End {
        enum Kind {
            case maximum(Matrix)
            /// A standard deviation falls to zero.
            case boundary
            /// The likelihood has reached its limit while another parameter runs to infinity.
            case limit(ModelError)
            case failed(OptimizationResult.Status)
        }
        let kind: Kind, value: Double, parameters: [Double], iterations: Int

        var isMaximum: Bool { if case .maximum = kind { true } else { false } }
        var isLimit: Bool { if case .limit = kind { true } else { false } }
        var isFailure: Bool { if case .failed = kind { true } else { false } }
    }

    /// Differences in the log-likelihood that do not count.
    private static let slack = 1e-6

    /// The part of the design that a random effect of a zero-inflated model belongs to.
    private func parts(_ random: RandomStructure) -> Parts { Parts(counts: random.columns.contains(0), zeros: random.columns.contains { $0 > 0 }) }
    private var hasAlpha: Bool { family == .zeroInflatedNegativeBinomial }

    private func likelihood(_ x: Matrix, _ z: Matrix, _ parts: Parts) -> DirectObjective {
        func make(_ counts: some RowLikelihood) -> DirectObjective {
            DirectObjective(ZeroInflatedGroupsLikelihood(x: x, offset: design.exposure?.map { log($0) }, z: z, y: design.y, counts: counts,
                                                         inCounts: parts.counts, inZeros: parts.zeros, groups: design.groups,
                                                         count: design.groupNames.count, backend: backend))
        }
        return hasAlpha ? make(NegativeBinomialRows(design.y)) : make(PoissonRows(design.y))
    }

    /// The likelihood with any random effects in the two parts.
    func groupedByPart(_ x: Matrix, _ z: Matrix, _ random: RandomStructure) -> any GroupedObjective {
        let offset = design.exposure?.map { log($0) }, parts = parts(random)
        func make<Count: RowLikelihood>(_ counts: Count) -> any GroupedObjective where Count.Evaluator: LaneRowEvaluator {
            if random.hasOnlyIntercepts {
                let exact = ZeroInflatedGroupsLikelihood(x: x, offset: offset, z: z, y: design.y, counts: counts, inCounts: parts.counts, inZeros: parts.zeros,
                                                         groups: design.groups, count: design.groupNames.count, backend: backend)
                return DirectGroupedObjective(exact, rough: DirectGroupedObjective(exact, rough: exact))
            }
            func columns(_ inZeros: Bool) -> [[Double]] { random.columns.filter { random.isInZeros($0) == inZeros }.map(design.column(ofPlace:)) }
            let exact = ZeroInflatedSlopesLikelihood(x: x, offset: offset, z: z, y: design.y, counts: counts, u: columns(false), w: columns(true),
                                                     covariance: random.covariance, groups: design.groups, count: design.groupNames.count, backend: backend)
            let rough = exact.roughly
            return DirectGroupedObjective(exact, rough: DirectGroupedObjective(rough, rough: rough))
        }
        return hasAlpha ? make(NegativeBinomialRows(design.y)) : make(PoissonRows(design.y))
    }

    /// Why the likelihood has no maximum if a parameter runs to infinity; `head` holds the coefficients and log α.
    func limitByPart(_ head: [Double], _ z: Matrix, inCounts: Bool) -> ModelError? {
        let g = head.suffix(z.columns + (hasAlpha ? 1 : 0)).prefix(z.columns)
        if hasAlpha, head.last! < -12 { return .noOverdispersionBesidesGroups }
        if z.columns == 1, g.first! < -12 {
            return inCounts ? .noExcessZerosWithinGroups : .noExcessZeros(useInstead: hasAlpha ? .negativeBinomial : .poisson)
        }
        return nil
    }

    /// Whether the share of extra zeros has fallen towards zero in some of the rows.
    func hasPartWithoutZeros(_ head: [Double], _ z: Matrix) -> Bool {
        let g = Array(head.suffix(z.columns + (hasAlpha ? 1 : 0)).prefix(z.columns))
        return z.columns > 1 && (0..<z.rows).contains { i in (0..<z.columns).reduce(0) { $0 + z[i, $1] * g[$1] } < -8 }
    }

    /// `near` holds the parameters of a similar model, with those of the random intercepts.
    func fitZeroInflatedGroups(_ x: Matrix, second z: Matrix, _ random: RandomStructure, isReduced: Bool, near: [Double]?) throws -> Result {
        let all = parts(random), first = x.columns + z.columns + (hasAlpha ? 1 : 0)
        // Its value counts also where some parameter has no finite estimate.
        let ordinary = try fit(x, second: z, as: family, isReduced: true)

        func climb(_ parts: Parts, from start: [Double]) throws -> End {
            let objective = likelihood(x, z, parts)
            func problem(_ p: [Double]) -> ModelError? { limitByPart(Array(p.prefix(first)), z, inCounts: parts.counts) }
            func isSmall(_ p: [Double]) -> Bool { p[first...].contains { $0 < log(1e-3) } }
            func run(_ method: Optimizer.Method) throws -> OptimizationResult {
                var optimizer = self.optimizer(method)
                optimizer.shouldStop = { isSmall($0) || problem($0) != nil }
                startClimb()
                let result = optimizer.maximize(objective, from: start)
                if isCancelled() { throw CancellationError() }
                return result
            }
            func isLevel(_ r: OptimizationResult) -> Bool {
                r.value.isFinite && zip(r.gradient, r.parameters).allSatisfy { abs($0 * max(1, abs($1))) < 1e-7 }
            }
            var result = try run(method)
            if !result.converged, result.status != .stopped, !isLevel(result) { result = try run(method == .bfgs ? .newtonRaphson : .bfgs) }
            let p = result.parameters
            func end(_ kind: End.Kind) -> End { End(kind: kind, value: result.value, parameters: p, iterations: result.iterations) }
            if result.status == .stopped { return end(problem(p).map { .limit($0) } ?? .boundary) }
            if result.converged { return end(.maximum(result.hessian)) }
            guard result.status == .noFiniteMaximum || isLevel(result) else { return end(.failed(result.status)) }
            return end(.limit(hasPartWithoutZeros(Array(p.prefix(first)), z) ? .noExcessZerosInPart : failure(.noFiniteMaximum, family)))
        }

        func result(_ end: End, _ values: [Set<Int>: Double] = [:], hasSeveralPeaks: Bool = false) throws -> Result {
            guard case .maximum(let hessian) = end.kind else {
                return Result(parameters: [], value: end.value, covariance: Matrix(rows: 0, columns: 0), iterations: end.iterations)
            }
            let information = Matrix(rows: hessian.rows, columns: hessian.columns, columnMajor: hessian.storage.map { -$0 })
            guard let covariance = try? LinearAlgebra.inversePositiveDefinite(information, backend: backend) else { throw ModelError.didNotConverge }
            var result = Result(parameters: end.parameters, value: end.value, covariance: covariance, iterations: end.iterations, valuesByEffects: values)
            result.hasSeveralPeaks = hasSeveralPeaks
            return result
        }

        func spread(_ sigma: Double, _ parts: Parts) -> [Double] { [Double](repeating: log(sigma), count: parts.count) }
        if isReduced, let near, !ordinary.parameters.isEmpty {
            // Usually the maximum lies close to that of the full model. It counts if a climb from elsewhere agrees.
            let ends = [try climb(all, from: near), try climb(all, from: ordinary.parameters + spread(0.5, all))]
            if ends.allSatisfy({ $0.isMaximum && abs($0.value - ends[0].value) < Self.slack }), ends[0].value > ordinary.value + Self.slack {
                return try result(ends[0])
            }
        }

        // The coefficients to start from: those without random intercepts, those of a similar model, and those with few extra zeros.
        var heads = ordinary.parameters.isEmpty ? [] : [ordinary.parameters]
        if let near { heads.append(Array(near.prefix(first))) }
        heads.append(try fewExtraZeros(x, z, inCounts: all.counts))

        func search(_ parts: Parts, floor: End, others: [[Double]]) throws -> (top: End, hasSeveralPeaks: Bool) {
            var ends = try (heads.flatMap { head in [0.5, 1.2].map { head + spread($0, parts) } } + others).map { try climb(parts, from: $0) }
            func isHigher(_ end: End) -> Bool { end.value > floor.value + Self.slack }
            if !ends.contains(where: { ($0.isMaximum || $0.isLimit) && isHigher($0) }), !floor.parameters.isEmpty {
                // If the likelihood rises from the simpler model at all, a small deviation shows it.
                ends += try [0.1, 0.02].map { try climb(parts, from: Array(floor.parameters.prefix(first)) + spread($0, parts)) }
            }
            let maxima = ends.filter(\.isMaximum), best = maxima.max { $0.value < $1.value }
            let limit = ends.filter(\.isLimit).max { $0.value < $1.value }
            var top = End(kind: .boundary, value: floor.value, parameters: [], iterations: 0)
            if let limit, isHigher(limit) { top = limit }
            if let best, isHigher(best), best.value >= top.value - Self.slack { top = best }
            // A climb that was lost at a higher point shows that there is more to find.
            if let lost = ends.first(where: { $0.isFailure && $0.value > top.value + Self.slack }) { top = lost }
            return (top, maxima.contains { abs($0.value - (best?.value ?? 0)) > 1e-4 })
        }

        let base = End(kind: .boundary, value: ordinary.value, parameters: ordinary.parameters, iterations: 0)
        var floor = base, zero = all
        var values: [Set<Int>: Double] = [[]: ordinary.value], others: [[Double]] = []
        if all.count == 2 {
            for parts in [Parts(counts: true, zeros: false), Parts(counts: false, zeros: true)] {
                let end = try search(parts, floor: base, others: []).top
                guard !end.isFailure else { continue }
                values[[parts.counts ? 0 : random.columns[1]]] = end.value
                if end.isMaximum {
                    let own = end.parameters.last!, head = end.parameters.dropLast()
                    others += [0.2, 0.7].map { head + (parts.counts ? [own, log($0)] : [log($0), own]) }
                    if end.value > floor.value + Self.slack { (floor, zero) = (end, Parts(counts: !parts.counts, zeros: !parts.zeros)) }
                }
            }
        }
        let (top, hasSeveralPeaks) = try search(all, floor: floor, others: others)
        switch top.kind {
        case .failed(let status): throw failure(status, family)
        case .limit(let error) where !isReduced: throw error
        case .boundary where !isReduced:
            throw zero == all ? ModelError.noGroupVariation(groupName, useInstead: family)
                : .randomEffectsAreZero([zero.counts ? "random intercept of the counts" : "random intercept of the extra zeros"])
        default: return try result(top, values, hasSeveralPeaks: hasSeveralPeaks)
        }
    }

    /// Coefficients at which the count model explains nearly all zeros.
    func fewExtraZeros(_ x: Matrix, _ z: Matrix, inCounts: Bool) throws -> [Double] {
        let counts = hasAlpha ? ModelFamily.negativeBinomial : .poisson
        var p = try fit(x, as: counts, isReduced: true).parameters
        if p.isEmpty { p = try fit(x, as: .poisson).parameters + [-2] }
        if inCounts {
            func climb(_ rows: some RowLikelihood) -> OptimizationResult {
                let objective = RandomInterceptLikelihood(x: x, offset: design.exposure?.map { log($0) }, rows: rows, groups: design.groups,
                                                          count: design.groupNames.count, backend: backend)
                startClimb()
                return optimizer(method, maxIterations: 50, tolerance: 1e-6).maximize(DirectObjective(objective), from: p + [log(0.5)])
            }
            let result = hasAlpha ? climb(NegativeBinomialRows(design.y)) : climb(PoissonRows(design.y))
            if isCancelled() { throw CancellationError() }
            if result.value.isFinite, result.parameters.allSatisfy({ abs($0) < 1e3 }) { p = Array(result.parameters.dropLast()) }
        }
        let share = [-3] + [Double](repeating: 0, count: z.columns - 1)
        return Array(p.prefix(x.columns)) + share + (hasAlpha ? [max(p.last!, -3)] : [])
    }
}
