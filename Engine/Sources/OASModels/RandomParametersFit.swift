import Foundation
import OASCore

/// Fits models with random parameters. Docs/Maths.md, section 5, *Starting values* and *When a standard deviation is zero*.
extension Estimator {
    /// The best result of a model with some of the random coefficients.
    private struct Peak {
        enum Kind {
            case interior(Matrix)
            /// The best fit has a standard deviation of zero for these columns.
            case zero(Set<Int>)
            /// The spread of these columns grows without end.
            case endless(Set<Int>)
            /// The sign chosen for these lognormal coefficients does not fit.
            case wrongSign(Set<Int>)
            /// Only the overdispersion runs to zero.
            case limit
            case failed(OptimizationResult.Status)
        }
        var kind: Kind
        var value: Double
        /// Coefficients by column of the design matrix, with m for the lognormal ones.
        var b: [Int: Double] = [:]
        var extra: [Double] = []
        /// log σ by column
        var logs: [Int: Double] = [:]
        var parameters: [Double] = []
        var iterations = 0

        var isInterior: Bool { if case .interior = kind { true } else { false } }
    }

    static let drawSlack = 1e-6
    /// Below this many effective draws in any unit, the climb is repeated from this many other places.
    static let fewDraws = 5.0, moreStarts = 12
    /// Below this many the standard errors can be too small, and the user is told.
    static let enoughDraws = 15.0
    /// A spread is four standard errors from zero where the standard error of log σ is this. Then the model without it is no candidate.
    static let clearSpread = 0.25

    /// The likelihood of a model with the columns `columns` of the design matrix and these random coefficients.
    func simulated(_ columns: [Int], _ structure: RandomParameterStructure, draws: Int) -> any DrawObjective {
        if family.isMultinomial {
            return SimulatedMultinomial(x: design.x, y: design.y, places: columns, equations: design.equations, isProbit: family == .multinomialProbit, structure, members: design.unitRows,
                                        source: drawSource!, draws: draws)
        }
        let used = family.isOrdered ? columns.filter { $0 != 0 } : columns, y = design.y
        let x = Matrix(rows: design.x.rows, columns: used.count, columnMajor: used.flatMap(design.x.column))
        let z = Matrix(rows: design.x.rows, columns: structure.entries.count, columnMajor: structure.entries.flatMap { design.x.column($0.column) })
        func model(_ rows: some RowLikelihood) -> any DrawObjective {
            SimulatedLikelihood(x: x, z: z, places: structure.entries.map { used.firstIndex(of: $0.column) }, structure,
                                offset: design.exposure?.map { log($0) }, rows: rows, members: design.unitRows, source: drawSource!, draws: draws)
        }
        switch family {
        case .linear: return model(NormalRows(y: y))
        case .logit, .probit: return model(BinaryRows(y: y, link: BinaryLink(family)!))
        case .poisson: return model(PoissonRows(y))
        case .negativeBinomial: return model(NegativeBinomialRows(y))
        case .poissonLindley: return model(PoissonLindleyRows(y))
        case .negativeBinomialLindley: return model(LindleyCurveRows(y))
        case .orderedLogit, .orderedProbit:
            return model(OrderedRows(y: y, categoryCount: design.categories.count, link: BinaryLink(family)!, reachesTails: true))
        case .zeroInflatedPoisson: return model(ZeroInflatedDrawRows(y: y, isNegativeBinomial: false, zeros: zeroVariables))
        case .zeroInflatedNegativeBinomial: return model(ZeroInflatedDrawRows(y: y, isNegativeBinomial: true, zeros: zeroVariables))
        case .cmp, .heterogeneousCMP: return model(CMPDrawRows(y: y, dispersion: zeroVariables))
        case .exponential, .weibull, .logNormal, .logLogistic:
            return model(DurationRows(DurationDistribution(family)!, y, events: design.events!))
        default: preconditionFailure("\(family) has no random parameters")
        }
    }

    /// The variables of the ordinary model with these coefficients. In the multinomial model a variable is dropped for all categories.
    func ordinaryMatrix(_ columns: [Int]) -> Matrix { Matrix(columns: columns.filter { $0 < design.x.columns }.map(design.x.column)) }

    /// The coefficients of each variable, and those that are constants.
    var coefficientsByTerm: [Set<Int>] { design.terms.map { design.places(of: $0.columns) } + [design.places(of: [0])] }

    /// The mean and the standard deviation of a coefficient; (96).
    static func moments(_ distribution: CoefficientDistribution, _ b: Double, _ sigma: Double) -> (mean: Double, deviation: Double) {
        guard distribution.isLognormal else { return (b, sigma) }
        let mean = exp(b + sigma * sigma / 2)
        return (distribution.sign * mean, mean * expm1(sigma * sigma).squareRoot())
    }

    /// The root mean square of a column, which turns a coefficient into its effect on the index of a typical row.
    func size(ofColumn j: Int) -> Double {
        let column = design.x.column(j % design.x.columns)
        return (column.reduce(0) { $0 + $1 * $1 } / Double(column.count)).squareRoot()
    }

    /// `near` holds the parameters of the full model without those of the dropped columns, but with every log σ.
    /// `isThorough` searches for a reduced model as for a full one, because more depends on it than a test.
    func fitRandomParameters(_ full: RandomParameterStructure, isReduced: Bool, near: [Double]?, dropped: Set<Int>, isThorough: Bool = false) throws -> Result {
        let columns = (0..<design.coefficientCount).filter { !dropped.contains($0) }, structure = full.without(dropped)
        let first = family.isOrdered ? 1 : 0, coefficients = columns.count - first
        // With different places, the likelihoods of two models are not simulated with the same error.
        let slack = structure.kind == .placed ? Self.placedSlack : Self.drawSlack
        let x = ordinaryMatrix(columns)
        // Random coefficients can keep ν from falling to zero.
        let ordinary = try fit(x, second: second, as: family, isReduced: isReduced || family.isCMP)
        guard !structure.entries.isEmpty else { return ordinary }

        var close: Peak?
        if let near {
            let logs = Dictionary(uniqueKeysWithValues: zip(full.entries.map(\.column), near.suffix(full.entries.count)))
            close = Peak(kind: .limit, value: 0, b: Dictionary(uniqueKeysWithValues: zip(columns.dropFirst(first), near)),
                         extra: Array(near.dropFirst(coefficients).dropLast(full.entries.count)), logs: logs)
        }
        var start = Peak(kind: .limit, value: ordinary.value)
        if ordinary.parameters.isEmpty {
            // Without a finite estimate in the ordinary model there may still be one here.
            start.b = close?.b.filter { j, _ in !(full.entries.first { $0.column == j }?.distribution.isLognormal ?? false) } ?? [:]
            start.extra = close?.extra ?? []
            if family.isCMP {
                start.b = Dictionary(uniqueKeysWithValues: zip(columns, try fit(x, as: .poisson).parameters))
                start.extra = [Double](repeating: 0, count: zeroVariables.columns)
            }
        } else {
            start.b = Dictionary(uniqueKeysWithValues: zip(columns.dropFirst(first), ordinary.parameters))
            start.extra = Array(ordinary.parameters.dropFirst(coefficients))
        }
        // Durations can be spread much more or less than 1.
        let unit = errorUnit(start.extra.last)
        let sizes = Dictionary(uniqueKeysWithValues: structure.entries.map { ($0.column, size(ofColumn: $0.column) / unit) })

        // The random coefficients can explain the zeros, or the variation that a small ν does, which is another place to start from.
        let few = family.isZeroInflated || family.isCMP ? try fewExtraZeros(structure, columns, sizes) : nil

        var known: [Set<Int>: Peak] = [[]: start]
        /// The simpler models that the climbs point to: without the spreads that were lost, and with all but one of them.
        /// Leaving out every column in turn would go through every combination of them, 1,024 for ten.
        func withoutLost(_ members: Set<Int>, _ ends: [Peak]) -> [Set<Int>] {
            var found: Set<Set<Int>> = []
            for end in ends {
                let lost: Set<Int>
                switch end.kind {
                case .zero(let columns), .endless(let columns), .wrongSign(let columns): lost = columns.intersection(members)
                default: continue
                }
                let kept = members.subtracting(lost)
                if !kept.isEmpty { found.insert(kept) }
                if lost.count > 1 { for j in lost { found.insert(kept.union([j])) } }
            }
            return found.filter { $0.count < members.count }.sorted { $0.sorted().lexicographicallyPrecedes($1.sorted()) }
        }

        /// The best result with random coefficients for these columns only.
        func best(_ members: Set<Int>) throws -> Peak {
            if let peak = known[members] { return peak }
            defer { if !isReduced || isThorough { finishedModel(members, of: structure) } }
            let part = structure.without(structure.columns.subtracting(members))
            let exact = simulated(columns, part, draws: full.draws)
            // Most of the way is climbed with the first fifth of the draws.
            let rough = full.draws >= 200 ? simulated(columns, part, draws: full.roughDraws) : exact
            var ends: [Peak] = [], starts: [[Double]] = []
            func climb(from peak: Peak, size: Double, isClose: Bool = false) throws {
                var p = columns.dropFirst(first).map { j -> Double in
                    let value = peak.b[j] ?? 0
                    guard let entry = part.entries.first(where: { $0.column == j }), entry.distribution.isLognormal, peak.logs[j] == nil else { return value }
                    return value * entry.distribution.sign > 0 ? log(abs(value)) : log(0.1 / sizes[j]!)
                }
                p += peak.extra
                p += part.entries.map { e in peak.logs[e.column] ?? log(e.distribution.isLognormal ? size : size / sizes[e.column]!) }
                guard p.count == exact.parameterCount else { return }
                let end = isClose ? p : try approach(rough, part, columns, from: p, sizes: sizes)
                // Climbs that have met go on as one.
                guard starts.allSatisfy({ zip($0, end).contains { abs($0 - $1) > 0.05 * max(1, abs($0)) } }) else { return }
                starts.append(end)
                ends.append(try finish(exact, part, columns, from: end, sizes: sizes))
            }
            if let close { try climb(from: close, size: 0.3, isClose: true) }
            try climb(from: start, size: 0.5)
            if close == nil || !(ends.first?.isInterior ?? false) { try climb(from: start, size: 0.1) }
            if var few {
                // Those that are random only in the larger model get the average of their coefficients.
                for e in structure.entries where !members.contains(e.column) && e.distribution.isLognormal {
                    few.b[e.column] = Self.moments(e.distribution, few.b[e.column]!, exp(few.logs[e.column]!)).mean
                }
                try climb(from: few, size: 0.3)
                // Draws that are not placed give these models many false peaks, so more spreads are tried,
                // with all draws, because the peaks of fewer draws lie elsewhere.
                if structure.kind == .halton, family.isZeroInflated {
                    few.logs = [:]
                    for e in part.entries where e.distribution.isLognormal {  // back to a coefficient, which the climb turns into a logarithm
                        few.b[e.column] = e.distribution.sign * exp(few.b[e.column]!)
                    }
                    for size in [0.1, 0.3, 0.6, 1] {
                        try climb(from: start, size: size, isClose: true)
                        try climb(from: few, size: size, isClose: true)
                    }
                }
            }

            // The simpler models: they give more places to start from, and no result may fit worse than they do.
            var simpler: [Peak] = [start]
            if (!isReduced || isThorough) && members == structure.columns || !ends.contains(where: \.isInterior) {
                if structure.kind == .placed && members != structure.columns {
                    simpler += try withoutLost(members, ends).map(best)
                } else if members.count > 1 { simpler = try members.sorted().map { try best(members.subtracting([$0])) } }
                for peak in simpler where members.count > 1 && !(structure.kind == .placed && peak.logs.isEmpty) { try climb(from: peak, size: 0.3) }
                if !ends.contains(where: \.isInterior) { for size in [0.02, 2] { try climb(from: start, size: size) } }
            }
            // The smaller models of the tests can also fit best without a spread that is small for its standard error.
            if isReduced && !isThorough || members != structure.columns, structure.kind != .placed, members.count > 1,
               let top = ends.filter(\.isInterior).max(by: { $0.value < $1.value }), case .interior(let hessian) = top.kind {
                let errors = Self.covariance(hessian, backend).diagonal.suffix(part.entries.count)
                for (e, variance) in zip(part.entries, errors) where !(variance.squareRoot() < Self.clearSpread) {
                    simpler.append(try best(members.subtracting([e.column])))
                }
            }
            let floor = simpler.max { $0.value < $1.value }!
            var chosen = floor
            if let top = ends.filter(\.isInterior).max(by: { $0.value < $1.value }), top.value >= floor.value - slack {
                chosen = top
            } else if case .interior = floor.kind { chosen.kind = .zero(members.subtracting(floor.logs.keys)) }
            else if case .zero(let more) = floor.kind { chosen.kind = .zero(more.union(members.subtracting(floor.logs.keys))) }
            else if case .limit = floor.kind { chosen.kind = .zero(members) }
            // A climb that was lost at a higher point shows that there is more to find.
            for end in ends where !end.isInterior && end.value > chosen.value + slack {
                if case .zero = end.kind { continue }
                chosen = end
            }
            // A sign that does not fit takes the variable out of the model, which is worse than the ordinary model.
            if !chosen.isInterior, let end = ends.first(where: { if case .wrongSign = $0.kind { true } else { false } }) { chosen.kind = end.kind }
            if case .interior = chosen.kind, exact.usesPlaces {
                let end = try finish(exact, part, columns, from: chosen.parameters, sizes: sizes, isExact: true)
                if end.isInterior { chosen = end }
            }
            known[members] = chosen
            return chosen
        }

        var peak = try best(structure.columns), hasSeveralPeaks = false
        if case .interior(let hessian) = peak.kind, !isReduced || isThorough {
            let exact = simulated(columns, structure, draws: full.draws).placed(at: peak.parameters)
            // Where few draws carry the likelihood of a unit it is rough, and can have many false peaks; (103).
            if exact.effectiveDraws(at: peak.parameters).contains(where: { $0 < Self.fewDraws }) {
                for p in otherPlaces(around: peak.parameters, hessian) {
                    let other = try finish(exact, structure, columns, from: p, sizes: sizes, isExact: true)
                    guard other.isInterior else { continue }
                    if abs(other.value - peak.value) > (exact.usesPlaces ? 1e-2 : 1e-4) { hasSeveralPeaks = true }
                    if other.value > peak.value { peak = other }
                }
                known[structure.columns] = peak
            }
        }
        guard case .interior(let hessian) = peak.kind else {
            if isReduced {
                // Only the likelihood is needed, and that is known unless the search was lost.
                if case .failed = peak.kind { throw ModelError.didNotConverge }
                return Result(parameters: [], value: peak.value, covariance: Matrix(rows: 0, columns: 0), iterations: peak.iterations)
            }
            func names(_ columns: Set<Int>) -> [String] { columns.sorted().map { design.name(ofPlace: $0, inSentence: true) } }
            switch peak.kind {
            case .zero(let columns): throw ModelError.randomParametersAreFixed(names(columns), useInstead: columns == structure.columns ? family : nil)
            case .endless(let columns): throw ModelError.randomParametersAreEndless(names(columns))
            case .wrongSign(let columns): throw ModelError.lognormalSignDoesNotFit(names(columns))
            case .failed(let status): throw failure(status, family)
            default: throw limitError(peak.extra)
            }
        }
        var result = Result(parameters: peak.parameters, value: peak.value, covariance: Self.covariance(hessian, backend), iterations: peak.iterations)
        result.hasSeveralPeaks = hasSeveralPeaks
        guard !isReduced else { return result }
        result.shortUnits = simulated(columns, structure, draws: full.draws).placed(at: peak.parameters).effectiveDraws(at: peak.parameters).filter { $0 < Self.enoughDraws }
        result.uncertainErrors = uncertainErrors(structure, result)
        // The models in which one variable, or the constant, has the same coefficient for everyone.
        for columns in skipsSpreadTests ? [] : coefficientsByTerm where !columns.isDisjoint(with: structure.columns) {
            let kept = structure.columns.subtracting(columns), simpler = try best(kept)
            if case .failed = simpler.kind { continue }
            // A lognormal coefficient has a sign, which the fixed one must share for this to be a simpler model.
            let agrees = structure.entries.allSatisfy { e in
                !e.distribution.isLognormal || !columns.contains(e.column) || (simpler.b[e.column] ?? 0) * e.distribution.sign > 0
            }
            if agrees { result.valuesByEffects[kept] = simpler.value }
        }
        let agrees = structure.entries.allSatisfy { !$0.distribution.isLognormal || (start.b[$0.column] ?? 0) * $0.distribution.sign > 0 }
        if agrees { result.valuesByEffects[[]] = ordinary.value }
        return result
    }

    /// Starting values for more climbs, up to three standard errors away in each parameter and beyond.
    func otherPlaces(around middle: [Double], _ hessian: Matrix) -> [[Double]] {
        let errors = Self.covariance(hessian, backend).diagonal.map { $0.isNaN ? 0.3 : min(1, 3 * $0.squareRoot()) }
        return (1...Self.moreStarts).map { k in
            middle.indices.map { j in
                middle[j] + errors[j] * CoefficientDistribution.normal.draw(HaltonDraws.element(j % HaltonDraws.primes.count, 100 * (1 + j / HaltonDraws.primes.count) + k))
            }
        }
    }

    /// One climb with more draws, from the estimates. For the stability check.
    func climbAgain(_ structure: RandomParameterStructure, from p: [Double]) throws -> Result {
        if structure.isCorrelated { return try climbCorrelatedAgain(structure, from: p) }
        let columns = Array(0..<design.coefficientCount), first = family.isOrdered ? 1 : 0
        let unit = errorUnit(p[columns.count - first])
        let sizes = Dictionary(uniqueKeysWithValues: structure.entries.map { ($0.column, size(ofColumn: $0.column) / unit) })
        let peak = try finish(simulated(columns, structure, draws: structure.draws), structure, columns, from: p, sizes: sizes, isExact: true)
        guard case .interior(let hessian) = peak.kind else { throw ModelError.didNotConverge }
        return Result(parameters: peak.parameters, value: peak.value, covariance: Self.covariance(hessian, backend), iterations: peak.iterations)
    }

    /// The parameters whose standard error changes by more than a quarter with four times the draws, placed for the same estimates.
    func uncertainErrors(_ structure: RandomParameterStructure, _ result: Result) -> [Int] {
        guard structure.kind == .placed, !isCancelled() else { return [] }
        var more = structure
        more.draws *= 4
        var other = self
        other.drawSource = OASModels.drawSource(more, units: design.unitCount)
        let columns = Array(0..<design.coefficientCount), p = result.parameters
        let objective = other.simulated(columns, more, draws: more.draws).placed(at: p)
        let errors = Self.covariance(objective.hessian(at: p), backend).diagonal
        return zip(errors, result.covariance.diagonal).enumerated().filter { _, pair in
            let ratio = (pair.1 / pair.0).squareRoot()
            return !(ratio > 0.8 && ratio < 1.25)
        }.map(\.offset)
    }

    // MARK: Climbing

    /// What has gone too far at these parameters: spreads, on the scale of the index, that are next to zero or enormous.
    private func escape(_ p: [Double], _ part: RandomParameterStructure, _ columns: [Int], _ sizes: [Int: Double]) -> Peak.Kind? {
        let first = family.isOrdered ? 1 : 0
        var zero: Set<Int> = [], endless: Set<Int> = [], wrong: Set<Int> = []
        for (e, log) in zip(part.entries, p.suffix(part.entries.count)) {
            let mean = e.column == 0 && first == 1 ? 0 : p[columns.firstIndex(of: e.column)! - first], size = sizes[e.column]!
            let (center, deviation) = Self.moments(e.distribution, mean, exp(log))
            if e.distribution.isLognormal, abs(center) * size < 1e-3 { wrong.insert(e.column) }
            // For a lognormal coefficient that is fixed or not, what counts is the spread of its logarithm.
            else if e.distribution.isLognormal ? exp(log) < 1e-3 : deviation * size < 1e-3 { zero.insert(e.column) }
            if !(deviation * size < 100) { endless.insert(e.column) }
        }
        return !endless.isEmpty ? .endless(endless) : !wrong.isEmpty ? .wrongSign(wrong) : !zero.isEmpty ? .zero(zero) : nil
    }

    private func approach(_ objective: any DrawObjective, _ part: RandomParameterStructure, _ columns: [Int], from start: [Double],
                          sizes: [Int: Double]) throws -> [Double] {
        var optimizer = self.optimizer(method, maxIterations: 60, tolerance: 1e-4)
        startClimb()
        optimizer.shouldStop = { self.escape($0, part, columns, sizes) != nil }
        let end = maximize(optimizer, objective, from: start, isRough: true)
        if isCancelled() { throw CancellationError() }
        // Fewer draws can lead somewhere that more draws would not.
        return end.value.isFinite && end.status != .stopped && end.status != .invalidStart ? end.parameters : start
    }

    private func finish(_ objective: any DrawObjective, _ part: RandomParameterStructure, _ columns: [Int], from start: [Double],
                        sizes: [Int: Double], isExact: Bool = false) throws -> Peak {
        let first = family.isOrdered ? 1 : 0, coefficients = columns.count - first
        func run(_ method: Optimizer.Method) -> OptimizationResult {
            var optimizer = self.optimizer(method)
            optimizer.shouldStop = { p in
                self.escape(p, part, columns, sizes) != nil || self.reachesLimit(p, coefficients)
            }
            return maximize(optimizer, objective, from: start, isExact: isExact)
        }
        var result = run(method)
        if !result.converged, result.status != .stopped, !(objective.usesPlaces && result.status == .iterationLimit) { result = run(method == .bfgs ? .newtonRaphson : .bfgs) }
        if isCancelled() { throw CancellationError() }
        let p = result.parameters
        var peak = Peak(kind: .failed(result.status), value: result.value, b: Dictionary(uniqueKeysWithValues: zip(columns.dropFirst(first), p)),
                        extra: Array(p.dropFirst(coefficients).dropLast(part.entries.count)),
                        logs: Dictionary(uniqueKeysWithValues: zip(part.entries.map(\.column), p.suffix(part.entries.count))),
                        parameters: p, iterations: result.iterations)
        if result.converged { peak.kind = .interior(result.hessian) }
        else if let kind = escape(p, part, columns, sizes) { peak.kind = kind }
        else if reachesLimit(p, coefficients) || endsLevel(result) { peak.kind = .limit }
        return peak
    }

    /// The variables of the extra zeros, or of the dispersion.
    private var zeroVariables: Matrix { family == .cmp ? Matrix(columns: [design.x.column(0)]) : second ?? design.second!.x }

    /// Whether a parameter besides the spreads runs to infinity: log α, or the constant of the extra zeros if it stands alone.
    func reachesLimit(_ p: [Double], _ coefficients: Int) -> Bool {
        if family == .linear { return p[coefficients] < lowestError }
        if family == .negativeBinomial || family == .negativeBinomialLindley { return p[coefficients] < -12 }
        if family.isCMP {
            let z = zeroVariables
            return (0..<z.rows).contains { i in (0..<z.columns).reduce(0) { $0 + z[i, $1] * p[coefficients + $1] } < -12 }
        }
        guard family.isZeroInflated else { return false }
        let width = zeroVariables.columns
        return family == .zeroInflatedNegativeBinomial && p[coefficients + width] < -12 || width == 1 && p[coefficients] < -12
    }

    /// Whether the likelihood of a zero-inflated model has reached its limit while a coefficient still grows.
    func endsLevel(_ r: OptimizationResult) -> Bool {
        (family.isZeroInflated || family.isCMP) && r.status != .stopped && r.value.isFinite && zip(r.gradient, r.parameters).allSatisfy { abs($0 * max(1, abs($1))) < 1e-7 }
    }

    /// Why there is no maximum, from the parameters between the coefficients and the spreads.
    func limitError(_ extra: [Double]) -> ModelError {
        if family == .linear { return .noErrorLeft }
        if family.isCMP { return family == .cmp ? .tooDispersed : .tooDispersedInPart }
        if family == .negativeBinomialLindley { return .noVariationBeyondLindleyLeft }
        guard family.isZeroInflated, !extra.isEmpty else { return .noOverdispersionLeft }
        let z = zeroVariables
        if family == .zeroInflatedNegativeBinomial, extra.last! < -12 { return .noOverdispersionLeftBesidesZeros }
        if z.columns == 1, extra[0] < -12 { return .noExcessZerosLeft }
        return hasPartWithoutZeros(extra, z) ? .noExcessZerosInPart : failure(.noFiniteMaximum, family)
    }

    /// The count model with the same random coefficients, near its top, and few extra zeros or ν = 1.
    private func fewExtraZeros(_ structure: RandomParameterStructure, _ columns: [Int], _ sizes: [Int: Double]) throws -> Peak {
        let hasAlpha = family == .zeroInflatedNegativeBinomial, x = ordinaryMatrix(columns)
        var counts = Estimator(family: hasAlpha ? .negativeBinomial : .poisson, design: design, groupName: groupName, outcomeName: outcomeName, backend: backend,
                               method: method, isCancelled: isCancelled, drawSource: drawSource)
        counts.progress = progress
        var p = try counts.fit(x, as: counts.family, isReduced: true).parameters
        if p.isEmpty { p = try counts.fit(x, as: .poisson).parameters + [-2] }
        for (k, j) in columns.enumerated() {
            guard let e = structure.entries.first(where: { $0.column == j }), e.distribution.isLognormal else { continue }
            p[k] = p[k] * e.distribution.sign > 0 ? log(abs(p[k])) : log(0.1 / sizes[j]!)
        }
        p += structure.entries.map { log($0.distribution.isLognormal ? 0.5 : 0.5 / sizes[$0.column]!) }
        let end = try counts.approach(counts.simulated(columns, structure, draws: structure.draws >= 200 ? structure.roughDraws : structure.draws), structure, columns, from: p, sizes: sizes)
        let share = [family.isCMP ? 0 : -3] + [Double](repeating: 0, count: zeroVariables.columns - 1)
        return Peak(kind: .limit, value: 0, b: Dictionary(uniqueKeysWithValues: zip(columns, end)), extra: share + (hasAlpha ? [max(end[columns.count], -3)] : []),
                    logs: Dictionary(uniqueKeysWithValues: zip(structure.entries.map(\.column), end.suffix(structure.entries.count))))
    }

    /// The inverse information, or NaN throughout if the matrix is nearly singular: then no standard error can be trusted.
    static func covariance(_ hessian: Matrix, _ backend: any LinearAlgebraBackend) -> Matrix {
        let information = Matrix(rows: hessian.rows, columns: hessian.columns, columnMajor: hessian.storage.map { -$0 })
        let none = Matrix(rows: hessian.rows, columns: hessian.columns, repeating: .nan)
        guard let smallest = scaledEigen(information, backend)?.value, smallest > 1e-6,
              let inverse = try? LinearAlgebra.inversePositiveDefinite(information, backend: backend) else { return none }
        return inverse
    }

    /// The smallest eigenvalue of the information scaled to ones on its diagonal, and the parameter with most weight in it.
    private static func scaledEigen(_ information: Matrix, _ backend: any LinearAlgebraBackend) -> (value: Double, parameter: Int)? {
        guard information.diagonal.allSatisfy({ $0 > 0 }) else { return nil }
        let d = information.diagonal.map { 1 / $0.squareRoot() }
        var scaled = information
        for j in d.indices { for i in d.indices { scaled[i, j] *= d[i] * d[j] } }
        guard let (values, vectors) = try? backend.symmetricEigen(scaled),
              let k = values.indices.min(by: { values[$0] < values[$1] }) else { return nil }
        let vector = vectors.column(k)
        return (values[k], vector.indices.max { abs(vector[$0]) < abs(vector[$1]) }!)
    }

    // MARK: What to report

    /// The coefficients of the model. A lognormal one is shown by its mean, whose limits are set on the log scale; (97).
    func estimates(_ structure: RandomParameterStructure, _ result: Result, ordinary: [Estimate]) -> [Estimate] {
        let first = family.isOrdered ? 1 : 0
        return ordinary.map { e in
            guard let a = structure.entries.firstIndex(where: { $0.column == e.id + first }), structure.entries[a].distribution.isLognormal else { return e }
            let distribution = structure.entries[a].distribution, spread = spread(structure, result, a)
            let sigma = exp(spread.log), mean = Self.moments(distribution, e.value, sigma).mean
            let error = deltaError([(e.id, 1)] + spread.weights.map { ($0, $1 * sigma * sigma) }, result.covariance), margin = Distributions.normalQuantile(0.975) * error
            let ends = [mean * exp(-margin), mean * exp(margin)]
            return Estimate(id: e.id, category: e.category, variable: e.variable, isConstant: false, level: e.level, reference: e.reference,
                            value: mean, standardError: abs(mean) * error, statistic: .nan, pValue: .nan,
                            lower: min(ends[0], ends[1]), upper: max(ends[0], ends[1]))
        }
    }

    /// log σ of a coefficient, with its derivatives in the parameters; (52).
    private func spread(_ structure: RandomParameterStructure, _ result: Result, _ a: Int) -> (log: Double, weights: [(Int, Double)]) {
        let covariance = structure.covariance, first = result.parameters.count - covariance.entries.count
        guard structure.isCorrelated else { return (result.parameters[first + a], [(first + a, 1)]) }
        let (value, byEntry) = randomSpread(structure, result).deviation(a)
        return (log(value), byEntry.enumerated().filter { $0.element != 0 }.map { (first + $0.offset, $0.element) })
    }

    private func randomSpread(_ structure: RandomParameterStructure, _ result: Result) -> RandomSpread {
        RandomSpread(columns: structure.entries.map(\.column), structure.covariance, Array(result.parameters.suffix(structure.covariance.entries.count)))
    }

    /// The correlations of the coefficients and, where they differ, of their logarithms; (53), (107) and (108).
    private func correlations(_ structure: RandomParameterStructure, _ result: Result) -> [ExtraParameter] {
        guard structure.isCorrelated else { return [] }
        let spread = randomSpread(structure, result), first = result.parameters.count - structure.covariance.entries.count
        func error(_ byEntry: [Double]) -> Double {
            quadraticForm([Double](repeating: 0, count: first) + byEntry, result.covariance).squareRoot()
        }
        return structure.covariance.entries.filter { $0.row != $0.column }.flatMap { l, k -> [ExtraParameter] in
            let names = (design.name(ofPlace: structure.entries[k].column), design.name(ofPlace: structure.entries[l].column)), rho = spread.correlation(k, l)
            let own = [k, l].map { (distribution: structure.entries[$0].distribution, sigma: spread.deviation($0)) }
            let logs = own.filter(\.distribution.isLognormal)
            guard !logs.isEmpty else { return [ExtraParameter(.coefficientCorrelation(names.0, names.1), correlation: rho.value, standardError: error(rho.byEntry))] }
            let widths = logs.map { expm1($0.sigma.value * $0.sigma.value).squareRoot() }.reduce(1, *), sign = logs.reduce(1) { $0 * $1.distribution.sign }
            let sizes = logs.reduce(1) { $0 * $1.sigma.value }
            // κ, its derivative in ρ, and that in each log σ without the part from the width of the lognormal distribution.
            let value, slope, bySize: Double
            if logs.count == 1 {
                slope = sign * sizes / widths
                value = slope * rho.value
                bySize = value
            } else {
                value = sign * expm1(rho.value * sizes) / widths
                slope = sign * sizes * exp(rho.value * sizes) / widths
                bySize = rho.value * slope
            }
            var byEntry = rho.byEntry.map { slope * $0 }
            for log in logs {
                let s2 = log.sigma.value * log.sigma.value, change = bySize - value * s2 * exp(s2) / expm1(s2)
                for e in byEntry.indices { byEntry[e] += change * log.sigma.byEntry[e] }
            }
            return [ExtraParameter(.coefficientCorrelation(names.0, names.1), correlation: value, standardError: error(byEntry)),
                    ExtraParameter(.logCorrelation(names.0, names.1), correlation: rho.value, standardError: error(rho.byEntry))]
        }
    }

    private func deltaError(_ weights: [(Int, Double)], _ v: Matrix) -> Double {
        let sum = weights.reduce(0) { sum, a in weights.reduce(sum) { $0 + a.1 * $1.1 * v[a.0, $1.0] } }
        return sum.squareRoot()
    }

    func randomParameters(_ structure: RandomParameterStructure, _ result: Result) -> (coefficients: [RandomCoefficient], extra: [ExtraParameter]) {
        let first = family.isOrdered ? 1 : 0, p = result.parameters, v = result.covariance
        let unit = errorUnit(family.isMultinomial ? nil : p[design.x.columns - first])
        var coefficients: [RandomCoefficient] = [], extra: [ExtraParameter] = []
        for (a, e) in structure.entries.enumerated() {
            let spread = spread(structure, result, a), sigma = exp(spread.log), s2 = sigma * sigma
            let place = e.column >= first ? e.column - first : nil, name = design.name(ofPlace: e.column)
            let (mean, deviation) = Self.moments(e.distribution, place.map { p[$0] } ?? 0, sigma)
            coefficients.append(RandomCoefficient(id: e.column, name: name, distribution: e.distribution, mean: mean, deviation: deviation,
                                                  sharePositive: e.distribution.sharePositive(mean: mean, deviation: deviation),
                                                  size: deviation * size(ofColumn: e.column) / unit))
            let error = structure.isCorrelated ? deltaError(spread.weights, v) : v[spread.weights[0].0, spread.weights[0].0].squareRoot()
            guard e.distribution.isLognormal, let place else {
                extra.append(ExtraParameter(.coefficientDeviation(name), log: spread.log, standardError: error))
                continue
            }
            let growth = s2 + s2 * exp(s2) / expm1(s2)
            extra.append(ExtraParameter(.coefficientDeviation(name), log: log(deviation), standardError: deltaError([(place, 1)] + spread.weights.map { ($0, $1 * growth) }, v)))
            extra.append(ExtraParameter(.logMean(name), value: p[place], standardError: v[place, place].squareRoot()))
            extra.append(ExtraParameter(.logDeviation(name), log: spread.log, standardError: error))
        }
        return (coefficients, extra + correlations(structure, result))
    }

    func warnings(_ structure: RandomParameterStructure, _ result: Result, _ coefficients: [RandomCoefficient]) -> [RandomParameterWarning] {
        var warnings: [RandomParameterWarning] = []
        let hasPanel = design.panelVariable != nil, first = family.isOrdered ? 1 : 0
        /// The coefficient that a parameter belongs to.
        func name(_ k: Int) -> String {
            let entries = structure.covariance.entries, spreads = result.parameters.count - entries.count
            return k >= spreads ? coefficients[entries[k - spreads].row].name : k + first < design.coefficientCount ? design.name(ofPlace: k + first)
                : family == .cmp ? "dispersion"
                : design.second.flatMap { z in k - design.coefficientCount < z.x.columns ? "\(Design.label(k - design.coefficientCount, z.terms)), \(family.isCMP ? "dispersion" : "extra zeros")" : nil } ?? ""
        }
        if family.isMultinomial, !hasPanel { warnings.append(.weakSpreads) }
        if structure.columns.contains(0), !hasPanel, family.absorbsRandomConstant { warnings.append(.weakConstant) }
        for term in design.terms where !structure.columns.isDisjoint(with: design.places(of: term.columns)) {
            if hasPanel, let units = design.groupsWithVariation[term.id], units < 20 { warnings.append(.rarelyVaries(term.name, units: units)) }
            if !hasPanel, term.columns.allSatisfy({ Set(design.x.column($0)).count == 2 }) { warnings.append(.twoValues(term.name)) }
            else if !hasPanel, family == .linear { warnings.append(.likeUnequalErrors(term.name)) }
        }
        if family == .linear, hasPanel, design.unitCount < 20 { warnings.append(.fewPanelUnits(design.unitCount)) }
        if result.hasSeveralPeaks { warnings.append(.severalPeaks) }
        else if let fewest = result.shortUnits.min() { warnings.append(.fewDraws(units: result.shortUnits.count, fewest: max(1, Int(fewest)))) }
        for (a, c) in coefficients.enumerated() {
            let weights = spread(structure, result, a).weights
            let error = structure.isCorrelated ? deltaError(weights, result.covariance) : result.covariance[weights[0].0, weights[0].0].squareRoot()
            if c.size < 0.01 { warnings.append(.tinySpread(c.name)) }
            else if error > 1 { warnings.append(.looseSpread(c.name)) }
        }
        if structure.isCorrelated {
            if !hasPanel { warnings.append(.weakCorrelations) }
            let spread = randomSpread(structure, result), count = structure.covariance.entries.count
            let others = ([result.parameters] + result.rivals).map { RandomSpread(columns: structure.entries.map(\.column), structure.covariance, Array($0.suffix(count))) }
            let ranges = structure.covariance.entries.filter { $0.row != $0.column }.compactMap { e -> (k: Int, l: Int, low: Double, high: Double)? in
                let values = others.map { $0.correlation(e.row, e.column).value }.filter(\.isFinite)
                return values.min().map { (e.row, e.column, $0, values.max()!) }
            }
            if let widest = ranges.max(by: { $0.high - $0.low < $1.high - $1.low }), widest.high - widest.low > 0.1 {
                warnings.append(.severalCorrelations(coefficients[widest.l].name, coefficients[widest.k].name, widest.low, widest.high))
            }
            for (l, k) in structure.covariance.entries where l != k && abs(spread.correlation(k, l).value) > 0.95 {
                warnings.append(.nearlyPerfect(coefficients[k].name, coefficients[l].name))
            }
        }
        if result.covariance.storage.contains(where: \.isNaN) {
            let h = simulated(Array(0..<design.coefficientCount), structure, draws: structure.draws).placed(at: result.parameters).hessian(at: result.parameters)
            let k = Self.scaledEigen(Matrix(rows: h.rows, columns: h.columns, columnMajor: h.storage.map { -$0 }), backend)?.parameter
            warnings.append(.noStandardErrors(k.map(name) ?? ""))
        } else if !result.uncertainErrors.isEmpty {
            var names: [String] = []
            for own in result.uncertainErrors.map(name) where !own.isEmpty && !names.contains(own) { names.append(own) }
            warnings.append(.uncertainErrors(names))
        }
        let spreadCount = structure.covariance.entries.count, isWide = structure.entries.count > ModelSpecification.mostWithHaltonDraws
        if isWide, design.unitCount < RandomParameterWarning.unitsPerSpread * spreadCount { warnings.append(.fewUnits(units: design.unitCount, spreads: spreadCount)) }
        return warnings
    }
}
