import Foundation
import OASCore

/// Fits models with random slopes. Docs/Maths.md, section 3, *Starting values* and *When a variance is zero*.
/// For the linear mixed-effects model (section 4) Γ and Σ stand for Δ = Γ/σₑ and Ψ = Σ/σₑ² here.
extension Estimator {
    /// Where a climb ended.
    private struct Summit {
        enum Kind {
            /// A maximum with every random effect in place.
            case interior(Matrix)
            /// A maximum at which some diagonal entry of Γ is exactly zero.
            case boundary
            /// The likelihood has reached its limit while a parameter runs to infinity.
            case limit
            case failed(OptimizationResult.Status)
        }
        var kind: Kind
        let value: Double
        /// The parameters without those of the random effects. Empty if they are not finite.
        let head: [Double]
        /// Σ, with zeros for effects that are left out.
        let covariance: [[Double]]
        var parameters: [Double] = []
        var iterations = 0

        var isMaximum: Bool { if case .failed = kind { false } else { true } }
        var isInterior: Bool { if case .interior = kind { true } else { false } }
    }

    /// Differences in the log-likelihood that do not count.
    private static let slack = 1e-6

    /// `near` holds the parameters without those of the random effects, and Σ, of a similar model.
    /// `z` is the matrix of the extra-zero part of a zero-inflated model, and `dispersion` replaces that of log ν in a CMP model.
    func fitRandomSlopes(_ x: Matrix, second z: Matrix? = nil, dispersion: Matrix? = nil, _ random: RandomStructure, isReduced: Bool, near: (head: [Double], covariance: [[Double]])?) throws -> Result {
        let ordinary = try z.map { try fit(x, second: $0, as: family, isReduced: true) } ?? (family.isCMP ? fit(x, second: dispersion, as: family, isReduced: true) : fitWithoutEffects(x, isReduced: isReduced))
        if family == .mixed { try checkRowsWithinGroups(x, random, isReduced: isReduced) }
        else if random.columns.contains(0), z == nil { try checkVariationWithinGroups() }
        let count = random.columns.count, extra = grouped(x, second: z ?? dispersion, random).parameterCount - random.covariance.entries.count
        // The scale on which each effect moves the index of a typical row.
        let sizes = random.columns.map { j -> Double in
            let column = design.column(ofPlace: j)
            return (column.reduce(0) { $0 + $1 * $1 } / Double(column.count)).squareRoot()
        }
        // Durations can be spread much more or less than 1.
        var head = ordinary.parameters.isEmpty ? near?.head ?? [Double](repeating: 0, count: extra) : ordinary.parameters
        if family.isCMP, ordinary.parameters.isEmpty, near == nil {
            // Without random effects ν falls to zero. The Poisson model has ν = 1.
            head = try fit(x, as: .poisson).parameters + [Double](repeating: 0, count: extra - x.columns)
        }
        let unit = DurationDistribution(family)?.hasShape == true ? exp(-head.last!) : 1
        let none = [[Double]](repeating: [Double](repeating: 0, count: count), count: count)
        let start = Summit(kind: .limit, value: ordinary.value, head: head, covariance: none)
        // The likelihood of a zero-inflated model can have several peaks, so more climbs start from the ordinary model and from one with
        // few extra zeros.
        var others: [Summit] = [], hasSeveralPeaks = false
        if let z {
            let inCounts = random.columns.contains { !random.isInZeros($0) }
            others = [start, Summit(kind: .limit, value: ordinary.value, head: try fewExtraZeros(x, z, inCounts: inCounts), covariance: none)]
        }
        func result(_ summit: Summit, _ values: [Set<Int>: Double]) throws -> Result {
            guard case .interior(let hessian) = summit.kind else {
                return Result(parameters: [], value: summit.value, covariance: Matrix(rows: 0, columns: 0), iterations: summit.iterations)
            }
            let information = Matrix(rows: hessian.rows, columns: hessian.columns, columnMajor: hessian.storage.map { -$0 })
            guard let covariance = try? LinearAlgebra.inversePositiveDefinite(information, backend: backend) else { throw ModelError.didNotConverge }
            if family == .mixed { return try linearResult(summit, x, random, covariance, values) }
            var result = Result(parameters: summit.parameters, value: summit.value, covariance: covariance,
                                iterations: summit.iterations, valuesByEffects: values)
            result.hasSeveralPeaks = hasSeveralPeaks
            return result
        }

        /// Climbs from each summit, with a deviation of the given size for the effects in `members` that it lacks.
        /// The climbs start on a rough version of the likelihood, and those that meet there continue as one.
        func climb(_ members: [Int], _ isCorrelated: Bool, from summits: [(Summit, size: Double)]) throws -> [Summit] {
            let part = RandomStructure(columns: members.map { random.columns[$0] }, isCorrelated: isCorrelated, width: random.width, zeroStart: random.zeroStart)
            let objective = grouped(x, second: z ?? dispersion, part), scales = members.map { sizes[$0] / unit }
            var starts: [[Double]] = []
            for (summit, size) in summits {
                let matrix = members.map { i in
                    members.map { j in i == j && summit.covariance[i][i] == 0 ? pow(size * unit / sizes[i], 2) : summit.covariance[i][j] }
                }
                var entries = part.covariance.parameters(covariance: matrix)
                for (e, entry) in part.covariance.entries.enumerated() where entries[e] == -.infinity {
                    entries[e] = log(0.1 * unit / sizes[members[entry.row]])
                }
                // In the linear model the rest has a closed form.
                let head = (objective as? MixedSlopesLikelihood)?.best(entries: entries, backend: backend) ?? summit.head
                let end = members.count == 1 ? head + entries
                    : try approach(steady(objective.rough, x, dispersion, part), part, from: head + entries, scales: scales)
                let isNew = starts.allSatisfy { other in zip(other, end).contains { abs($0 - $1) > 0.01 * max(1, abs($0)) } }
                if isNew { starts.append(end) }
            }
            return try starts.map { start in
                try self.climb(objective, part, x, second: z, dispersion: dispersion, from: start, sizes: scales) { small in
                    var full = none
                    for (a, i) in members.enumerated() { for (b, j) in members.enumerated() { full[i][j] = small[a][b] } }
                    return full
                }
            }
        }

        if isReduced, let near {
            // Usually the maximum lies close to that of the full model. It counts if a climb from elsewhere agrees.
            let close = Summit(kind: .limit, value: 0, head: near.head, covariance: near.covariance)
            let ends = try climb(Array(0..<count), random.isCorrelated, from: [(close, 0.5), (start, 0.5)])
            if ends.allSatisfy({ $0.isInterior && abs($0.value - ends[0].value) < Self.slack }), ends[0].value > ordinary.value {
                return try result(ends[0], [:])
            }
        }

        // From the models with one random effect up to the full one; correlated effects after independent ones.
        var independent: [Int: Summit] = [0: start], correlated = independent
        for mask in (1..<(1 << count)).sorted(by: { ($0.nonzeroBitCount, $0) < ($1.nonzeroBitCount, $1) }) {
            let members = (0..<count).filter { mask >> $0 & 1 == 1 }
            func best(_ isCorrelated: Bool, over simpler: [Summit]) throws -> Summit {
                let isFull = members.count == count, more = isFull || members.count == 1 ? others.flatMap { [($0, 0.5), ($0, 1.2)] } : []
                var ends = try climb(members, isCorrelated, from: simpler.map { ($0, 0.5) } + (members.count == 1 && z == nil ? [(start, family.isCMP ? 1.2 : 2)] : []) + more)
                if z != nil || family.isCMP, isFull {
                    let maxima = ends.filter(\.isInterior).map(\.value)
                    hasSeveralPeaks = maxima.contains { abs($0 - maxima[0]) > 1e-4 }
                }
                let floor = simpler.max { $0.value < $1.value }!
                if !ends.contains(where: { $0.isMaximum && $0.value > floor.value + Self.slack }) {
                    // If the likelihood rises from the simpler model at all, a small deviation shows it.
                    ends += try climb(members, isCorrelated, from: [(floor, 0.1), (floor, 0.02)])
                }
                let top = ends.filter(\.isMaximum).max { $0.value < $1.value }
                var chosen = floor
                chosen.kind = .boundary
                if let top, top.value >= floor.value - Self.slack {
                    chosen = ends.filter { $0.isInterior && $0.value >= top.value - Self.slack }.max { $0.value < $1.value } ?? top
                }
                // A climb that was lost at a higher point shows that there is more to find.
                if let lost = ends.first(where: { !$0.isMaximum && $0.value > chosen.value + Self.slack }) { return lost }
                return chosen
            }
            let smaller = members.map { mask & ~(1 << $0) }
            independent[mask] = try best(false, over: smaller.map { independent[$0]! })
            // Effects of different parts of a model are never correlated.
            let pairs = random.isByPart ? Set(members.map { random.isInZeros(random.columns[$0]) }).count < members.count : members.count > 1
            correlated[mask] = !pairs || !random.isCorrelated ? independent[mask]
                : try best(true, over: smaller.map { correlated[$0]! } + [independent[mask]!])
        }

        let summits = random.isCorrelated ? correlated : independent, top = summits[(1 << count) - 1]!
        switch top.kind {
        case .failed(let status): throw failure(status, family)
        case .interior: break
        case .limit where !isReduced:
            // log α is the last parameter before those of the random effects.
            if family == .negativeBinomial, top.head.last! < -12 { throw ModelError.noOverdispersionWithinGroups }
            if family == .negativeBinomialLindley, top.head.last! < -12 { throw ModelError.noVariationBeyondLindleyWithinGroups }
            if family.isCMP, lowestDispersion(top.head, x, dispersion) < -8 { throw family == .cmp ? ModelError.tooDispersed : .tooDispersedInPart }
            if let z {
                if let error = limitByPart(top.head, z, inCounts: random.columns.contains { !random.isInZeros($0) }) { throw error }
                if hasPartWithoutZeros(top.head, z) { throw ModelError.noExcessZerosInPart }
            }
            throw failure(.noFiniteMaximum, family)
        case .boundary where !isReduced:
            let zero = (0..<count).filter { top.covariance[$0][$0].squareRoot() * sizes[$0] < 2e-3 * unit }
            if zero.isEmpty { throw ModelError.randomEffectsOverlap }
            if zero.count == count { throw ModelError.noGroupVariation(groupName, useInstead: family == .mixed ? .linear : family) }
            throw ModelError.randomEffectsAreZero(zero.map { k in
                let place = random.columns[k], j = place % design.x.columns
                if random.isByPart {
                    let name = design.effectName(place), part = random.isInZeros(place) ? "the extra zeros" : "the counts"
                    return (name.isEmpty ? "random intercept" : "random slope of \(name)") + " of \(part)"
                }
                let category = random.width == nil ? "" : " for \(design.categories[place / design.x.columns + 1])"
                return (j == 0 ? "random intercept" : "random slope of \(design.label(j))") + category
            })
        default: break
        }
        var values: [Set<Int>: Double] = [:]
        for (mask, summit) in summits where summit.isMaximum {
            values[Set((0..<count).filter { mask >> $0 & 1 == 1 }.map { random.columns[$0] })] = summit.value
        }
        var final = try result(top, values)
        if family.isMultinomial, random.isCorrelated, count > 1, let other = independent[(1 << count) - 1], other.isMaximum { final.independentValue = other.value }
        return final
    }

    /// Data for which the linear model has no estimate; Docs/Maths.md, section 4.
    private func checkRowsWithinGroups(_ x: Matrix, _ random: RandomStructure, isReduced: Bool) throws {
        guard !isReduced, let likelihood = grouped(x, random) as? MixedSlopesLikelihood else { return }
        guard likelihood.freeRows > 0 else { throw ModelError.noRowsWithinGroups(groupName) }
        guard likelihood.varies(comparedWith: design.y, backend: backend) else { throw ModelError.perfectFit }
    }

    /// The estimates in terms of Γ. Coefficients and variances are treated as independent, which they are in
    /// large samples.
    private func linearResult(_ summit: Summit, _ x: Matrix, _ random: RandomStructure, _ covariance: Matrix,
                              _ values: [Set<Int>: Double]) throws -> Result {
        let likelihood = grouped(x, random) as! MixedSlopesLikelihood, k = x.columns
        var (p, jacobian) = MixedSlopesLikelihood.absolute(summit.parameters, random.covariance)
        let block = try likelihood.coefficientCovariance(at: summit.parameters, backend: backend)
        var separate = covariance
        for j in p.indices { for i in p.indices where i < k || j < k { separate[i, j] = i < k && j < k ? block[i, j] : 0 } }
        let half = backend.multiply(jacobian, transposeA: false, separate, transposeB: false)
        for (j, b) in try leastSquares(x).coefficients.enumerated() { p[j] += b }
        return Result(parameters: p, value: summit.value, covariance: backend.multiply(half, transposeA: false, jacobian, transposeB: true),
                      iterations: summit.iterations, valuesByEffects: values)
    }

    /// Most of the way up, on a rough likelihood. Ends where a diagonal entry of Γ becomes small.
    private func approach(_ objective: any GroupedObjective, _ part: RandomStructure, from start: [Double], scales: [Double]) throws -> [Double] {
        let entries = part.covariance.entries, first = start.count - entries.count
        var optimizer = self.optimizer(method, maxIterations: 60, tolerance: 1e-5)
        startClimb()
        var last = start, small = 0
        optimizer.shouldStop = { p in
            if family.isCMP {
                // The errors of the rough values hide what such short steps gain.
                small = zip(p, last).allSatisfy({ abs($0 - $1) < 1e-3 * max(1, abs($0)) }) ? small + 1 : 0
                last = p
                if small > 2 { return true }
            }
            return zip(entries, p.dropFirst(first)).contains { $0.row == $0.column && exp($1) * scales[$0.row] < 0.01 }
        }
        let end = optimizer.maximize(RestrictedObjective(base: objective, point: start, free: Array(start.indices)), from: start)
        if isCancelled() { throw CancellationError() }
        return end.value.isFinite && end.parameters.allSatisfy { abs($0) < 1e3 } ? end.parameters : start
    }

    /// The smallest log ν of any row. `head` holds the parameters without those of the random effects.
    private func lowestDispersion(_ head: [Double], _ x: Matrix, _ dispersion: Matrix?) -> Double {
        let z = dispersionMatrix(x, dispersion), g = Array(head.suffix(z.columns))
        return (0..<z.rows).reduce(Double.infinity) { lowest, i in min(lowest, (0..<z.columns).reduce(0) { $0 + z[i, $1] * g[$1] }) }
    }

    /// The steps of a CMP model are kept short, from the point where each climb starts.
    private func steady(_ objective: any GroupedObjective, _ x: Matrix, _ dispersion: Matrix?, _ part: RandomStructure) -> any GroupedObjective {
        guard family.isCMP else { return objective }
        let z = dispersionMatrix(x, dispersion), first = x.columns + z.columns
        let logs = part.covariance.entries.enumerated().filter { $1.row == $1.column }.map { first + $0.offset }
        return SteadyObjective(objective, z: z, first: x.columns, logs: logs)
    }

    /// One climb. A diagonal entry of Γ that falls towards zero is set to exactly zero, and stays there if
    /// the likelihood does not rise when it is moved away again, to either side.
    private func climb(_ objective: any GroupedObjective, _ part: RandomStructure, _ x: Matrix, second z: Matrix?, dispersion: Matrix?, from start: [Double], sizes: [Double],
                       widen: ([[Double]]) -> [[Double]]) throws -> Summit {
        let entries = part.covariance.entries, first = start.count - entries.count
        let diagonal = entries.indices.filter { entries[$0].row == entries[$0].column }
        var point = start, fixed: Set<Int> = [], smallest = 1e-3, iterations = 0
        func summit(_ kind: Summit.Kind, _ value: Double) -> Summit {
            Summit(kind: kind, value: value, head: Array(point.prefix(first)), covariance: widen(RandomSpread(part, point).matrix),
                   parameters: point, iterations: iterations)
        }
        for _ in 0..<8 {
            let restricted = RestrictedObjective(base: steady(objective, x, dispersion, part), point: point, free: point.indices.filter { !fixed.contains($0) })
            func tiny(_ p: [Double]) -> [Int] {
                diagonal.filter { !fixed.contains(first + $0) && exp(p[first + $0]) * sizes[entries[$0].row] < smallest }
            }
            func runsAway(_ p: [Double]) -> Bool {
                if family.isCMP { return lowestDispersion(Array(p.prefix(first)), x, dispersion) < -12 }
                return z.map { limitByPart(Array(p.prefix(first)), $0, inCounts: true) != nil } ?? false
            }
            func run(_ method: Optimizer.Method) -> OptimizationResult {
                var optimizer = self.optimizer(method)
                optimizer.shouldStop = { !tiny(restricted.full($0)).isEmpty || runsAway(restricted.full($0)) }
                return optimizer.maximize(restricted, from: restricted.free.map { point[$0] })
            }
            func isLevel(_ r: OptimizationResult) -> Bool {
                r.value.isFinite && zip(r.gradient, r.parameters).allSatisfy { abs($0 * max(1, abs($1))) < 1e-7 }
            }
            var result = run(method)
            if !result.converged, result.status != .stopped, !isLevel(result) { result = run(method == .bfgs ? .newtonRaphson : .bfgs) }
            if isCancelled() { throw CancellationError() }
            iterations += result.iterations
            point = restricted.full(result.parameters)
            if runsAway(point), result.value.isFinite { return summit(.limit, result.value) }
            if result.status == .stopped {
                for e in tiny(point) {
                    point[first + e] = -.infinity
                    fixed.insert(first + e)
                }
                continue
            }
            if family == .negativeBinomial || family == .negativeBinomialLindley, point[first - 1] < -12, result.value.isFinite { return summit(.limit, result.value) }
            if family.isCMP, lowestDispersion(Array(point.prefix(first)), x, dispersion) < -8, result.value.isFinite { return summit(.limit, result.value) }
            if z != nil, result.status == .noFiniteMaximum { return summit(.limit, result.value) }
            guard result.converged || isLevel(result) else { return summit(.failed(result.status), result.value) }
            if fixed.isEmpty { return summit(result.converged ? .interior(result.hessian) : .limit, result.value) }

            var best = result.value + Self.slack, next: (point: [Double], entry: Int)?
            for k in fixed {
                let column = entries[k - first].column
                let below = entries.indices.filter { entries[$0].column == column && entries[$0].row > column }
                for sign in below.isEmpty ? [1.0] : [1, -1] {
                    for size in [0.1, 0.01, 0.002] {
                        var moved = point
                        moved[k] = log(size / sizes[column])
                        for e in below { moved[first + e] *= sign }
                        let value = objective.value(at: moved)
                        if value > best { (best, next) = (value, (moved, k)) }
                    }
                }
            }
            guard let next else { return summit(.boundary, result.value) }
            point = next.point
            fixed.remove(next.entry)
            smallest = 1e-4
        }
        return summit(.failed(.iterationLimit), objective.value(at: point))
    }
}

/// A likelihood in which some parameters keep a fixed value.
struct RestrictedObjective: Objective {
    let base: any Objective
    let point: [Double]
    let free: [Int]
    var parameterCount: Int { free.count }

    func full(_ p: [Double]) -> [Double] {
        var all = point
        for (k, value) in zip(free, p) { all[k] = value }
        return all
    }
    func value(at p: [Double]) -> Double { base.value(at: full(p)) }
    func gradient(at p: [Double]) -> [Double] { let g = base.gradient(at: full(p)); return free.map { g[$0] } }
    func hessian(at p: [Double]) -> Matrix {
        let h = base.hessian(at: full(p))
        return Matrix(columns: free.map { j in free.map { h[$0, j] } })
    }
}
