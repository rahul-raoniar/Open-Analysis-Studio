import Foundation
import OASCore

/// Fits models with correlated random parameters. Docs/Maths.md, section 6.
extension Estimator {
    /// Where a climb ended.
    private struct Summit {
        enum Kind {
            /// A maximum with every random coefficient in place.
            case interior(Matrix)
            /// A maximum at which some diagonal entry of Γ is exactly zero.
            case boundary
            /// Only the overdispersion runs to zero.
            case limit
            case endless(Set<Int>)
            case wrongSign(Set<Int>)
            case failed(OptimizationResult.Status)
        }
        var kind: Kind
        var value: Double
        /// Coefficients by column of the design matrix, with m for the lognormal ones that are random here.
        var b: [Int: Double] = [:]
        var extra: [Double] = []
        /// The entries of Σ, by the columns of the two coefficients. Those left out are zero.
        var covariance: [[Int]: Double] = [:]
        var parameters: [Double] = []
        var iterations = 0
        /// The parameters of other maxima that fit almost as well.
        var rivals: [[Double]] = []

        var isInterior: Bool { if case .interior = kind { true } else { false } }
        var isMaximum: Bool { if case .boundary = kind { true } else { isInterior } }
        func covariance(_ i: Int, _ j: Int) -> Double { covariance[[min(i, j), max(i, j)]] ?? 0 }
    }

    /// Everything one climb needs besides its starting point.
    private struct Slope {
        let part: RandomParameterStructure
        /// The columns with a coefficient.
        let columns: [Int]
        /// How far a coefficient of 1 moves the index of a typical row, by column.
        let sizes: [Int: Double]
        let first: Int, extraCount: Int

        var coefficients: Int { columns.count - first }
        func scale(_ e: RandomParameterStructure.Entry) -> Double { e.distribution.isLognormal ? 1 : sizes[e.column]! }
        func mean(_ e: RandomParameterStructure.Entry, _ p: [Double]) -> Double {
            e.column < first ? 0 : p[columns.firstIndex(of: e.column)! - first]
        }
    }

    /// `near` holds the parameters of the full model without those of the dropped columns, but with all entries of Γ.
    func fitCorrelatedParameters(_ full: RandomParameterStructure, isReduced: Bool, near: [Double]?, dropped: Set<Int>) throws -> Result {
        let entries = full.covariance.entries, structure = full.without(dropped), first = family.isOrdered ? 1 : 0
        let columns = (0..<design.coefficientCount).filter { !dropped.contains($0) }
        let spread = near.map { RandomSpread(columns: full.entries.map(\.column), full.covariance, Array($0.suffix(entries.count))) }
        // The same model with independent coefficients: it gives a starting point, and the test of all correlations.
        let nearby = near.map { p in Array(p.dropLast(entries.count)) + full.entries.indices.map { log(spread!.deviation($0).value) } }
        func independent(_ kept: RandomParameterStructure, isThorough: Bool = false) throws -> Result? {
            do {
                return try fitRandomParameters(kept.independent, isReduced: true, near: kept.entries.count == full.entries.count ? nearby : nil,
                                               dropped: dropped, isThorough: isThorough)
            } catch ModelError.didNotConverge { return nil }
        }
        guard structure.isCorrelated else {
            guard let result = try independent(full) else { throw ModelError.didNotConverge }
            return result
        }
        let x = ordinaryMatrix(columns), ordinary = try fit(x, as: family, isReduced: true)
        let extraCount = simulated(columns, structure, draws: 1).parameterCount - (columns.count - first) - structure.covariance.entries.count
        let shape = (ordinary.parameters.isEmpty ? near.map { Array($0.dropLast(entries.count)) } : ordinary.parameters)?.last
        let unit = DurationDistribution(family)?.hasShape == true ? exp(-(shape ?? 0)) : 1
        let sizes = Dictionary(uniqueKeysWithValues: full.entries.map { ($0.column, size(ofColumn: $0.column) / unit) })

        func summit(_ result: Result, _ part: RandomParameterStructure) -> Summit {
            let p = result.parameters
            guard !p.isEmpty else { return Summit(kind: .limit, value: result.value) }
            var end = Summit(kind: .interior(Matrix(rows: 0, columns: 0)), value: result.value,
                             b: Dictionary(uniqueKeysWithValues: zip(columns.dropFirst(first), p)),
                             extra: Array(p.dropFirst(columns.count - first).prefix(extraCount)), parameters: p, iterations: result.iterations)
            for (e, log) in zip(part.entries, p.suffix(part.entries.count)) { end.covariance[[e.column, e.column]] = exp(2 * log) }
            return end
        }
        var start = summit(ordinary, structure.without(structure.columns))
        var close: Summit?
        if let near, let spread {
            close = Summit(kind: .limit, value: 0, b: Dictionary(uniqueKeysWithValues: zip(columns.dropFirst(first), near)),
                           extra: Array(near.dropFirst(columns.count - first).prefix(extraCount)))
            for (a, i) in spread.columns.enumerated() {
                for (b, j) in spread.columns.enumerated() where i <= j { close!.covariance[[i, j]] = spread.matrix[a][b] }
            }
        }
        if ordinary.parameters.isEmpty {
            // Without a finite estimate in the ordinary model there may still be one here.
            start.b = close?.b.filter { j, _ in !(full.entries.first { $0.column == j }?.distribution.isLognormal ?? false) } ?? [:]
            start.extra = close?.extra ?? [Double](repeating: 0, count: extraCount)
        }

        // With different places, the likelihoods of two models are not simulated with the same error.
        let slack = structure.kind == .placed ? Self.placedSlack : Self.drawSlack
        // With many coefficients a full search would take hours, and placed draws leave few false peaks to escape from.
        let isWide = full.entries.count > ModelSpecification.mostWithHaltonDraws
        /// The value of the best independent model with all random coefficients.
        var independentValue: Double?
        var known: [Set<Int>: Summit] = [[]: start]
        /// The best result with random coefficients for these columns only.
        func best(_ members: Set<Int>) throws -> Summit {
            if let summit = known[members] { return summit }
            defer { if !isReduced { finishedModel(members, of: structure) } }
            let part = structure.without(structure.columns.subtracting(members)), isFull = members == structure.columns
            let isThorough = isFull && !isReduced && !isWide
            // A reduced wide model starts from the full one, so it does not need the independent one if that works.
            let top = isWide && !isFull ? known[structure.columns].flatMap { $0.isMaximum ? $0 : nil } : nil
            let simple = top == nil ? try independent(part, isThorough: isThorough) : nil
            let from = simple.map { summit($0, part) } ?? Summit(kind: .failed(.iterationLimit), value: -.infinity)
            if isFull { independentValue = simple?.value }
            guard part.isCorrelated else {
                known[members] = from
                return from
            }
            let slope = Slope(part: part, columns: columns, sizes: sizes, first: first, extraCount: extraCount)
            let exact = simulated(columns, part, draws: full.draws)
            let rough = full.draws >= 200 ? simulated(columns, part, draws: full.roughDraws) : exact
            var ends: [Summit] = [], starts: [[Double]] = []
            /// Climbs from a summit, with a deviation of the given size for the coefficients that are fixed there.
            func climb(from summit: Summit, size: Double, isClose: Bool = false) throws {
                guard !summit.parameters.isEmpty || !summit.b.isEmpty || summit.extra.count == extraCount else { return }
                var p = columns.dropFirst(first).map { j -> Double in
                    let value = summit.b[j] ?? 0
                    guard let e = part.entries.first(where: { $0.column == j }), e.distribution.isLognormal, summit.covariance(j, j) == 0 else { return value }
                    return value * e.distribution.sign > 0 ? log(abs(value)) : log(0.1 / sizes[j]!)
                }
                p += summit.extra
                let matrix = part.entries.map { i in
                    part.entries.map { j in
                        i.column == j.column && summit.covariance(i.column, i.column) == 0 ? pow(size / slope.scale(i), 2) : summit.covariance(i.column, j.column)
                    }
                }
                var gammas = part.covariance.parameters(covariance: matrix)
                for (e, entry) in part.covariance.entries.enumerated() where gammas[e] == -.infinity { gammas[e] = log(0.1 / slope.scale(part.entries[entry.row])) }
                p += gammas
                guard p.count == exact.parameterCount else { return }
                let end = isClose ? p : try approach(rough, slope, from: p)
                // Climbs that have met go on as one.
                guard starts.allSatisfy({ zip($0, end).contains { abs($0 - $1) > 0.05 * max(1, abs($0)) } }) else { return }
                starts.append(end)
                ends.append(try finish(exact, slope, from: end))
            }
            if let close { try climb(from: close, size: 0.3, isClose: true) }
            // This one is a maximum with the same draws, so fewer draws would only lead away from it.
            try climb(from: from, size: 0.3, isClose: from.isMaximum)
            // The simulated likelihood can have several peaks close together, also in a reduced model.
            if let top { try climb(from: top, size: 0.3) }
            if !isWide || !ends.contains(where: \.isMaximum) { for size in [0.5, 0.15] { try climb(from: start, size: size) } }
            var simpler = [start, from]
            if isThorough {
                // The models with one random coefficient fewer: more places to start from, and no result may fit worse than they do.
                for column in members.sorted() {
                    let smaller = try best(members.subtracting([column]))
                    simpler.append(smaller)
                    try climb(from: smaller, size: 0.3)
                }
            }
            let floor = simpler.max { $0.value < $1.value }!
            if !ends.contains(where: { $0.isMaximum && $0.value >= floor.value - slack }) {
                for size in [0.1, 0.02] { try climb(from: floor, size: size) }
            }
            // Data often say little about a correlation. The likelihood is then flat in it, and draws add peaks of their own.
            if isWide, isFull, !isReduced, let top = ends.filter(\.isMaximum).max(by: { $0.value < $1.value }) {
                for matrix in oneOpposite(top.covariance, slope) {
                    var other = top
                    for (a, i) in part.entries.enumerated() {
                        for (b, j) in part.entries.enumerated() where i.column <= j.column { other.covariance[[i.column, j.column]] = matrix[a][b] }
                    }
                    try climb(from: other, size: 0.3)
                }
            }
            if !isWide, let top = ends.filter(\.isMaximum).max(by: { $0.value < $1.value }) {
                let others = Array(top.parameters.dropLast(part.covariance.entries.count))
                for matrix in otherCorrelations(top.covariance, slope) {
                    ends.append(try finish(exact, slope, from: others + part.covariance.parameters(covariance: matrix)))
                }
                let entries = part.covariance.entries
                for e in entries.indices where entries[e].row == entries[e].column {
                    guard var p = ends.filter(\.isMaximum).max(by: { $0.value < $1.value })?.parameters else { break }
                    p[p.count - entries.count + e] = -.infinity
                    let edge = try finish(exact, slope, from: p)
                    // Only the value of a reduced model matters, so perfect correlations count too. A full model has no use for them.
                    if isReduced || !isFull { ends.append(edge) }
                    // Another peak can lie just inside a perfect correlation, where no other climb comes past.
                    guard edge.isMaximum, !edge.isInterior else { continue }
                    let others = Array(edge.parameters.dropLast(entries.count))
                    for share in [0.95, 0.8] {
                        let matrix = part.entries.map { i in part.entries.map { j in
                            let v = edge.covariance(i.column, j.column)
                            return i.column == j.column ? max(v, pow(0.02 / slope.scale(i), 2)) : share * v
                        } }
                        ends.append(try finish(exact, slope, from: others + part.covariance.parameters(covariance: matrix)))
                    }
                }
            }
            var chosen: Summit
            if let top = ends.filter(\.isMaximum).max(by: { $0.value < $1.value }), top.value >= floor.value - slack {
                chosen = ends.filter { $0.isInterior && $0.value >= top.value - slack }.max { $0.value < $1.value } ?? top
            } else {
                chosen = floor
                chosen.kind = floor.covariance.isEmpty || members.isSubset(of: Set(floor.covariance.keys.map { $0[0] })) ? .failed(.iterationLimit) : .boundary
            }
            // A climb that was lost at a higher point shows that there is more to find.
            for end in ends where !end.isMaximum && end.value > chosen.value + slack { chosen = end }
            if !chosen.isMaximum, let end = ends.first(where: { if case .wrongSign = $0.kind { true } else { false } }) { chosen.kind = end.kind }
            if chosen.isMaximum { chosen.rivals = ends.filter { $0.isMaximum && $0.value > chosen.value - 1 }.map(\.parameters) }
            if chosen.isMaximum, exact.usesPlaces, chosen.parameters.count == exact.parameterCount {
                let rivals = chosen.rivals, end = try finish(exact, slope, from: chosen.parameters, isExact: true)
                if end.isMaximum { (chosen, chosen.rivals) = (end, rivals) }
            }
            known[members] = chosen
            return chosen
        }

        var top = try best(structure.columns), hasSeveralPeaks = false
        if case .interior(let hessian) = top.kind, !isReduced {
            let exact = simulated(columns, structure, draws: full.draws).placed(at: top.parameters)
            if exact.effectiveDraws(at: top.parameters).contains(where: { $0 < Self.fewDraws }) {
                let slope = Slope(part: structure, columns: columns, sizes: sizes, first: first, extraCount: extraCount)
                for p in otherPlaces(around: top.parameters, hessian) {
                    let other = try finish(exact, slope, from: p, isExact: true)
                    guard other.isInterior else { continue }
                    if abs(other.value - top.value) > (exact.usesPlaces ? 1e-2 : 1e-4) { hasSeveralPeaks = true }
                    if other.value > top.value { (top, top.rivals) = (other, top.rivals) }
                }
                known[structure.columns] = top
            }
        }
        guard case .interior(let hessian) = top.kind else {
            if isReduced {
                // Only the likelihood is needed, and that is known unless the search was lost.
                if case .failed = top.kind { throw ModelError.didNotConverge }
                return Result(parameters: [], value: top.value, covariance: Matrix(rows: 0, columns: 0), iterations: top.iterations)
            }
            func names(_ columns: some Sequence<Int>) -> [String] { columns.sorted().map { design.name(ofPlace: $0, inSentence: true) } }
            switch top.kind {
            case .boundary:
                let slope = Slope(part: structure, columns: columns, sizes: sizes, first: first, extraCount: extraCount)
                let zero = structure.entries.filter { top.covariance($0.column, $0.column).squareRoot() * slope.scale($0) < 2e-3 }.map(\.column)
                if zero.isEmpty { throw ModelError.randomParametersOverlap }
                throw ModelError.randomParametersAreFixed(names(zero), useInstead: zero.count == structure.entries.count ? family : nil)
            case .endless(let columns): throw ModelError.randomParametersAreEndless(names(columns))
            case .wrongSign(let columns): throw ModelError.lognormalSignDoesNotFit(names(columns))
            case .failed(let status): throw failure(status, family)
            default: throw ModelError.noOverdispersionLeft
            }
        }
        var result = Result(parameters: top.parameters, value: top.value, covariance: Self.covariance(hessian, backend), iterations: top.iterations)
        result.hasSeveralPeaks = hasSeveralPeaks
        result.rivals = top.rivals
        guard !isReduced else { return result }
        result.independentValue = independentValue
        result.shortUnits = simulated(columns, structure, draws: full.draws).placed(at: top.parameters).effectiveDraws(at: top.parameters).filter { $0 < Self.enoughDraws }
        result.uncertainErrors = uncertainErrors(structure, result)
        // The models in which one variable, or the constant, has the same coefficient for everyone.
        for columns in skipsSpreadTests ? [] : coefficientsByTerm where !columns.isDisjoint(with: structure.columns) {
            let kept = structure.columns.subtracting(columns), simpler = try best(kept)
            if case .failed = simpler.kind { continue }
            if agrees(structure, columns, simpler) { result.valuesByEffects[kept] = simpler.value }
        }
        if agrees(structure, structure.columns, start) { result.valuesByEffects[[]] = ordinary.value }
        return result
    }

    /// A lognormal coefficient has a sign, which the fixed one must share for that to be a simpler model.
    private func agrees(_ structure: RandomParameterStructure, _ columns: Set<Int>, _ simpler: Summit) -> Bool {
        structure.entries.allSatisfy { !$0.distribution.isLognormal || !columns.contains($0.column) || (simpler.b[$0.column] ?? 0) * $0.distribution.sign > 0 }
    }

    /// For the stability check.
    func climbCorrelatedAgain(_ structure: RandomParameterStructure, from p: [Double]) throws -> Result {
        let columns = Array(0..<design.coefficientCount), first = family.isOrdered ? 1 : 0
        let extraCount = p.count - (columns.count - first) - structure.covariance.entries.count
        let unit = DurationDistribution(family)?.hasShape == true ? exp(-p[columns.count - first]) : 1
        let sizes = Dictionary(uniqueKeysWithValues: structure.entries.map { ($0.column, size(ofColumn: $0.column) / unit) })
        let end = try finish(simulated(columns, structure, draws: structure.draws),
                             Slope(part: structure, columns: columns, sizes: sizes, first: first, extraCount: extraCount), from: p, isExact: true)
        guard case .interior(let hessian) = end.kind else { throw ModelError.didNotConverge }
        return Result(parameters: end.parameters, value: end.value, covariance: Self.covariance(hessian, backend), iterations: end.iterations)
    }

    // MARK: Climbing

    /// Lognormal coefficients whose sign does not fit, and spreads that are enormous on the scale of the index.
    private func escape(_ p: [Double], _ slope: Slope) -> Summit.Kind? {
        let covariance = slope.part.covariance, factor = covariance.factor(p.suffix(covariance.entries.count))
        var endless: Set<Int> = [], wrong: Set<Int> = []
        for (a, e) in slope.part.entries.enumerated() {
            let sigma = factor[a].reduce(0) { $0 + $1 * $1 }.squareRoot(), size = slope.sizes[e.column]!
            let (center, deviation) = Self.moments(e.distribution, slope.mean(e, p), sigma)
            if e.distribution.isLognormal, abs(center) * size < 1e-3 { wrong.insert(e.column) }
            if !(deviation * size < 100) { endless.insert(e.column) }
        }
        return !endless.isEmpty ? .endless(endless) : !wrong.isEmpty ? .wrongSign(wrong) : nil
    }

    /// Σ with the same standard deviations and correlations of ±0.4, ±0.8 and ±0.95, in every pattern of signs that is possible.
    private func otherCorrelations(_ covariance: [[Int]: Double], _ slope: Slope) -> [[[Double]]] {
        let entries = slope.part.entries, tied = entries.indices.filter { entries[$0].distribution.canBeCorrelated }
        let deviations = entries.map { e -> Double in
            let variance = covariance[[e.column, e.column]] ?? 0
            return variance.squareRoot() * slope.scale(e) > 0.01 ? variance.squareRoot() : 0.3 / slope.scale(e)
        }
        // More than three coefficients have many patterns, so one size has to do.
        return (tied.count > 3 ? [0.6] : [0.4, 0.8, 0.95]).flatMap { size in
            (0..<(1 << (tied.count - 1))).map { pattern in
                func sign(_ a: Int) -> Double { tied.firstIndex(of: a).map { $0 > 0 && pattern >> ($0 - 1) & 1 == 1 ? -1 : 1 } ?? 0 }
                return entries.indices.map { a in
                    entries.indices.map { b in deviations[a] * deviations[b] * (a == b ? 1 : size * sign(a) * sign(b)) }
                }
            }
        }
    }

    /// Σ with the same standard deviations and correlations of 0.6, but -0.6 for one coefficient with all others: one pattern for each.
    private func oneOpposite(_ covariance: [[Int]: Double], _ slope: Slope) -> [[[Double]]] {
        let entries = slope.part.entries, tied = entries.indices.filter { entries[$0].distribution.canBeCorrelated }
        let deviations = entries.map { max((covariance[[$0.column, $0.column]] ?? 0).squareRoot(), 0.01 / slope.scale($0)) }
        return tied.map { opposite in
            entries.indices.map { a in
                entries.indices.map { b in
                    if a == b { return deviations[a] * deviations[a] }
                    guard tied.contains(a), tied.contains(b) else { return 0 }
                    return (a == opposite || b == opposite ? -0.6 : 0.6) * deviations[a] * deviations[b]
                }
            }
        }
    }

    /// Most of the way up, with few draws. Ends where a diagonal entry of Γ becomes small.
    private func approach(_ objective: any DrawObjective, _ slope: Slope, from start: [Double]) throws -> [Double] {
        let entries = slope.part.covariance.entries, first = start.count - entries.count
        var optimizer = self.optimizer(method, maxIterations: 60, tolerance: 1e-4)
        startClimb()
        optimizer.shouldStop = { p in
            self.escape(p, slope) != nil || zip(entries, p.dropFirst(first)).contains { $0.row == $0.column && exp($1) * slope.scale(slope.part.entries[$0.row]) < 0.01 }
        }
        let end = maximize(optimizer, objective, from: start, isRough: true)
        if isCancelled() { throw CancellationError() }
        // Fewer draws can lead somewhere that more draws would not.
        return end.value.isFinite && end.status != .invalidStart && escape(end.parameters, slope) == nil ? end.parameters : start
    }

    /// On the scale of the index: a spread left over by the other coefficients below this counts as zero with placed draws.
    private static let leastPlacedSpread = 0.02

    /// One climb. A diagonal entry of Γ that falls towards zero is set to exactly zero, and stays there if
    /// the likelihood does not rise when it is moved away again, to either side.
    private func finish(_ objective: any DrawObjective, _ slope: Slope, from start: [Double], isExact: Bool = false) throws -> Summit {
        let part = slope.part, entries = part.covariance.entries, first = start.count - entries.count, coefficients = slope.coefficients
        let diagonal = entries.indices.filter { entries[$0].row == entries[$0].column }
        func size(_ e: Int) -> Double { slope.scale(part.entries[entries[e].row]) }
        var point = start, fixed = Set(diagonal.map { first + $0 }.filter { start[$0] == -.infinity }), iterations = 0
        // With placed draws the likelihood is only known up to the noise of new places, which can move a spread this small without end.
        var smallest = objective.usesPlaces ? Self.leastPlacedSpread : 1e-3
        func summit(_ kind: Summit.Kind, _ value: Double) -> Summit {
            var end = Summit(kind: kind, value: value, b: Dictionary(uniqueKeysWithValues: zip(slope.columns.dropFirst(slope.first), point)),
                             extra: Array(point[coefficients..<first]), parameters: point, iterations: iterations)
            let matrix = RandomCovariance.product(part.covariance.factor(point.dropFirst(first)))
            for (a, i) in part.entries.enumerated() { for (b, j) in part.entries.enumerated() where i.column <= j.column { end.covariance[[i.column, j.column]] = matrix[a][b] } }
            return end
        }
        for _ in 0..<8 {
            let restricted = RestrictedObjective(base: objective, point: point, free: point.indices.filter { !fixed.contains($0) })
            func tiny(_ p: [Double]) -> [Int] { diagonal.filter { !fixed.contains(first + $0) && exp(p[first + $0]) * size($0) < smallest } }
            func run(_ method: Optimizer.Method) -> OptimizationResult {
                var optimizer = self.optimizer(method)
                optimizer.shouldStop = {
                    let p = restricted.full($0)
                    return !tiny(p).isEmpty || self.escape(p, slope) != nil || self.family == .negativeBinomial && p[coefficients] < -12
                }
                return maximize(optimizer, objective, from: restricted.free.map { point[$0] }, point: point, free: restricted.free, isExact: isExact)
            }
            var result = run(method)
            if !result.converged, result.status != .stopped, !(objective.usesPlaces && result.status == .iterationLimit) { result = run(method == .bfgs ? .newtonRaphson : .bfgs) }
            if isCancelled() { throw CancellationError() }
            iterations += result.iterations
            point = restricted.full(result.parameters)
            if !result.converged {
                if let kind = escape(point, slope) { return summit(kind, result.value) }
                if family == .negativeBinomial, point[coefficients] < -12 { return summit(.limit, result.value) }
                guard result.status == .stopped else { return summit(.failed(result.status), result.value) }
                for e in tiny(point) {
                    point[first + e] = -.infinity
                    fixed.insert(first + e)
                }
                continue
            }
            if fixed.isEmpty { return summit(.interior(result.hessian), result.value) }

            let objective = objective.placed(at: point)
            // Compared with the same places, and more must be gained than new places can change.
            var best = objective.usesPlaces ? objective.value(at: point) + 0.01 : result.value + Self.drawSlack, next: (point: [Double], entry: Int)?
            for k in fixed.sorted() {
                let column = entries[k - first].column
                let below = entries.indices.filter { entries[$0].column == column && entries[$0].row > column }
                for sign in below.isEmpty ? [1.0] : [1, -1] {
                    for step in objective.usesPlaces ? [0.3, 0.1, 0.05] : [0.1, 0.01, 0.002] {
                        var moved = point
                        moved[k] = log(step / size(k - first))
                        for e in below { moved[first + e] *= sign }
                        let value = objective.value(at: moved)
                        if value > best { (best, next) = (value, (moved, k)) }
                    }
                }
            }
            guard let next else { return summit(.boundary, result.value) }
            point = next.point
            fixed.remove(next.entry)
            if !objective.usesPlaces { smallest = 1e-4 }
        }
        return summit(.failed(.iterationLimit), objective.value(at: point))
    }
}
