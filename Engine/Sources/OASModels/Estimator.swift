import Foundation
import OASCore

/// Runs the shared optimiser on the likelihood of one model family, for the full design
/// matrix or for one with columns removed.
struct Estimator {
    struct Result {
        let parameters: [Double]
        let value: Double
        var covariance: Matrix
        let iterations: Int
        /// Models with random slopes: the log-likelihood of every model with only some of the random effects,
        /// by the columns that keep theirs.
        var valuesByEffects: [Set<Int>: Double] = [:]
        /// Models with random parameters: climbs from elsewhere ended at other peaks.
        var hasSeveralPeaks = false
        /// Correlated random parameters: the parameters of other maxima that fit almost as well.
        var rivals: [[Double]] = []
        /// The effective draws of the units that have fewer than they need.
        var shortUnits: [Double] = []
        /// Placed draws: the parameters whose standard error is not certain.
        var uncertainErrors: [Int] = []
        /// Models with correlated random parameters, and multinomial ones with correlated random effects: the log-likelihood if they are independent.
        var independentValue: Double?
    }

    var family: ModelFamily
    let design: Design
    let groupName: String
    let outcomeName: String
    let backend: any LinearAlgebraBackend
    let method: Optimizer.Method
    let isCancelled: @Sendable () -> Bool
    /// Models with random parameters: the draws, which stay the same for every model and every step.
    var drawSource: (any DrawSource)?
    var skipsSpreadTests = false
    var progress: FitProgress?
    /// Whether this fits the model itself, and not one of those for the tests.
    var isMain = false
    /// Zero-inflated models with random parameters: the variables of the extra zeros, if some are left out.
    var second: Matrix?

    /// An optimizer that can be stopped and reports its steps.
    func optimizer(_ method: Optimizer.Method, maxIterations: Int = 200, tolerance: Double = 1e-12) -> Optimizer {
        var optimizer = Optimizer(method: method, maxIterations: maxIterations, tolerance: tolerance, backend: backend, isCancelled: isCancelled)
        let isDrawn = isMain
        if let progress { optimizer.onStep = { progress.step(isDrawn ? $0 : nil) } }
        return optimizer
    }

    func startClimb() { if isMain { progress?.startClimb() } }

    /// How many models the search for the model itself goes through, as `finishedModel` counts them.
    var modelCount: Int {
        guard let structure = design.randomParameters else { return 1 }
        let count = structure.entries.count, search = count > 1 ? count + 1 : 1
        guard structure.isCorrelated else { return search }
        guard count > ModelSpecification.mostWithHaltonDraws else { return 2 * search }
        // The wide models with one random coefficient fewer are only fitted for the tests of the spreads.
        return 1 + (skipsSpreadTests ? 0 : coefficientsByTerm.count { structure.columns.intersection($0).count == 1 })
    }

    /// Counts the model with all random coefficients and those with one fewer.
    func finishedModel(_ members: Set<Int>, of structure: RandomParameterStructure) {
        if isMain, members.count >= structure.entries.count - 1 { progress?.finish(.model) }
    }

    private var hasRandomEffects: Bool { design.random != nil }
    private var offset: [Double]? { design.exposure?.map { log($0) } }

    /// x′b plus any offset, for every row.
    func index(_ p: [Double]) -> [Double] {
        let index = backend.multiply(design.x, transposeA: false, Matrix(vector: Array(p.prefix(design.x.columns))),
                                     transposeB: false).storage
        return offset.map { zip(index, $0).map(+) } ?? index
    }

    /// `x` includes the constant as its first column. `second` replaces the matrix of the
    /// second part. A reduced model is fitted only for its likelihood, so it may
    /// end on the boundary, as when it finds no extra zeros.
    /// `near` holds parameters of the full model that also exist in this one, as a starting point, and
    /// all those of the random effects. Random slopes of the design's columns `dropped` are left out too.
    func fit(_ x: Matrix, second: Matrix? = nil, isReduced: Bool = false, near: [Double]? = nil,
             dropped: some Sequence<Int> = EmptyCollection<Int>()) throws -> Result {
        if let random = design.random, family == .mixed {
            var kept = random
            kept.columns.removeAll(where: Set(dropped).contains)
            if kept.columns.isEmpty { return try fitWithoutEffects(x, isReduced: isReduced) }
            let old = near.map { RandomSpread(random, MixedSlopesLikelihood.relative($0, random.covariance)).matrix }
            let positions = kept.columns.map { random.columns.firstIndex(of: $0)! }
            let head = [Double](repeating: 0, count: x.columns + 1)
            return try fitRandomSlopes(x, kept, isReduced: isReduced, near: old.map { s in (head, positions.map { i in positions.map { s[i][$0] } }) })
        }
        if let random = design.random {
            if family == .cox { return Set(dropped).contains(0) ? try fit(x, as: .cox, isReduced: isReduced) : try fitCoxFrailty(x, isReduced: isReduced, near: near) }
            let z = random.isByPart ? second ?? design.second!.x : nil, dispersion = family.isCMP ? second : nil
            var start = near.map { (head: Array($0.dropLast(random.covariance.entries.count)), spread: RandomSpread(random, $0)) }
            var kept = random
            kept.columns.removeAll(where: Set(dropped).contains)
            if kept.columns.isEmpty { return try fit(x, second: z ?? dispersion, as: family, isReduced: isReduced) }
            if let s = start?.spread.matrix, let positions = Optional(kept.columns.map { random.columns.firstIndex(of: $0)! }) {
                let matrix = positions.map { i in positions.map { s[i][$0] } }
                if let z, kept.hasOnlyIntercepts {
                    let logs = positions.map { 0.5 * log(s[$0][$0]) }
                    return try fitZeroInflatedGroups(x, second: z, kept, isReduced: isReduced, near: start!.head + logs)
                }
                if kept.isIntercept { start?.head.append(0.5 * log(matrix[0][0])) }
                else { return try fitRandomSlopes(x, second: z, dispersion: dispersion, kept, isReduced: isReduced, near: (start!.head, matrix)) }
            }
            if let z, kept.hasOnlyIntercepts { return try fitZeroInflatedGroups(x, second: z, kept, isReduced: isReduced, near: nil) }
            if family.isCMP, kept.isIntercept { return try fitCMPGroups(x, second: dispersion, isReduced: isReduced, near: start?.head) }
            return kept.isIntercept ? try fitRandomIntercept(x, isReduced: isReduced, near: start?.head)
                : try fitRandomSlopes(x, second: z, dispersion: dispersion, kept, isReduced: isReduced, near: nil)
        }
        if let structure = design.randomParameters {
            var own = self
            own.second = second ?? design.second?.x
            if structure.isCorrelated { return try own.fitCorrelatedParameters(structure, isReduced: isReduced, near: near, dropped: Set(dropped)) }
            return try own.fitRandomParameters(structure, isReduced: isReduced, near: near, dropped: Set(dropped))
        }
        return try fit(x, second: second, as: family, isReduced: isReduced, near: near)
    }

    /// `x` includes the constant, which the ordered models leave out. The linear mixed-effects model has the
    /// entries of Δ = Γ/σₑ in place of those of Γ, and is fitted to least-squares residuals.
    func grouped(_ x: Matrix, second: Matrix? = nil, _ random: RandomStructure) -> any GroupedObjective {
        if random.isByPart { return groupedByPart(x, second ?? design.second!.x, random) }
        if family == .mixed {
            let y = (try? leastSquares(x)).map(\.residuals) ?? design.y
            return MixedSlopesLikelihood(x: x, z: Matrix(columns: random.columns.map(design.x.column)), isCorrelated: random.isCorrelated,
                                         y: y, groups: design.groups, count: design.groupNames.count)
        }
        if family.isMultinomial {
            return MultinomialGroupsLikelihood(x: x, y: design.y, z: Matrix(columns: random.columns.map(design.column(ofPlace:))),
                                               categoryOf: random.columns.map { $0 / design.x.columns }, equations: design.equations,
                                               isProbit: family == .multinomialProbit, isCorrelated: random.isCorrelated, groups: design.groups, count: design.groupNames.count, backend: backend)
        }
        if family.isCMP {
            let z = dispersionMatrix(x, second), count = design.groupNames.count
            guard random.isIntercept else {
                return CMPSlopesLikelihood(x: x, offset: offset, z: z, u: random.columns.map(design.x.column), covariance: random.covariance,
                                           y: design.y, groups: design.groups, count: count, backend: backend)
            }
            return CMPGroupsLikelihood(x: x, offset: offset, z: z, y: design.y, groups: design.groups, count: count, backend: backend)
        }
        func model(_ rows: some RowLikelihood, _ x: Matrix) -> any GroupedObjective {
            guard random.isIntercept else {
                return RandomSlopesLikelihood(x: x, z: Matrix(columns: random.columns.map(design.x.column)), isCorrelated: random.isCorrelated,
                                              offset: offset, rows: rows, groups: design.groups, count: design.groupNames.count, backend: backend)
            }
            return RandomInterceptLikelihood(x: x, offset: offset, rows: rows, groups: design.groups,
                                      count: design.groupNames.count, backend: backend)
        }
        let y = design.y
        switch family {
        case .logit, .probit: return model(BinaryRows(y: y, link: BinaryLink(family)!), x)
        case .poisson: return model(PoissonRows(y), x)
        case .negativeBinomial: return model(NegativeBinomialRows(y), x)
        case .poissonLindley: return model(PoissonLindleyRows(y), x)
        case .negativeBinomialLindley: return model(LindleyCurveRows(y), x)
        case .orderedLogit, .orderedProbit:
            let rows = OrderedRows(y: y, categoryCount: design.categories.count, link: BinaryLink(family)!, reachesTails: true)
            return model(rows, Matrix(columns: (1..<x.columns).map(x.column), rows: x.rows))
        case .exponential, .weibull, .logNormal, .logLogistic:
            return model(DurationRows(DurationDistribution(family)!, y, events: design.events!), x)
        default: preconditionFailure("\(family) has no random effects")
        }
    }

    /// Data for which the likelihood rises for ever, whatever the variables; Docs/Maths.md, section 2.
    func checkVariationWithinGroups() throws {
        var rows = [[Int]](repeating: [], count: design.groupNames.count)
        for (i, g) in design.groups.enumerated() { rows[g].append(i) }
        if family.isBinary || family.isOrdered {
            // σ grows if no group holds two different outcomes.
            if rows.allSatisfy({ Set($0.map { design.y[$0] }).count == 1 }) {
                throw ModelError.noVariationWithinGroups(group: groupName, outcome: outcomeName)
            }
        } else if DurationDistribution(family)?.hasShape == true {
            // The spread within groups shrinks to zero if ended durations are equal in every group.
            let ended = rows.map { $0.filter { design.events![$0] == 1 }.map { design.y[$0] } }
            let isExact = zip(rows, ended).allSatisfy { rows, ended in
                guard let first = ended.first else { return true }
                return ended.allSatisfy { $0 == first } && rows.allSatisfy { design.y[$0] <= first }
            }
            if isExact, ended.contains(where: { $0.count > 1 }) {
                throw ModelError.sameDurationsWithinGroups(group: groupName, outcome: outcomeName)
            }
        }
    }

    /// The model without its random effects.
    func fitWithoutEffects(_ x: Matrix, isReduced: Bool) throws -> Result {
        guard family == .mixed else { return try fit(x, as: family, isReduced: isReduced) }
        let (b, residuals) = try leastSquares(x), sum = residuals.reduce(0) { $0 + $1 * $1 }
        return Result(parameters: [Double](repeating: 0, count: b.count) + [0.5 * log(sum / Double(residuals.count))],
                      value: linearLogLikelihood(sum), covariance: Matrix(rows: 0, columns: 0), iterations: 0)
    }

    func leastSquares(_ x: Matrix) throws -> (coefficients: [Double], residuals: [Double]) {
        guard case .solved(let ols) = try LinearAlgebra.leastSquares(x: x, y: design.y, backend: backend) else {
            throw ModelError.didNotConverge
        }
        let fitted = backend.multiply(x, transposeA: false, Matrix(vector: ols.coefficients), transposeB: false).storage
        return (ols.coefficients, zip(design.y, fitted).map(-))
    }

    private func fitRandomIntercept(_ x: Matrix, isReduced: Bool, near: [Double]?) throws -> Result {
        let ordinary = try fit(x, as: family, isReduced: isReduced)
        try checkVariationWithinGroups()
        let likelihood = grouped(x, RandomStructure(columns: [0], isCorrelated: true))
        // An empty result means that the ordinary model has no finite estimates, only a limit.
        let b = ordinary.parameters.isEmpty ? near.map { Array($0.dropLast()) } ?? [Double](repeating: 0, count: likelihood.parameterCount - 1)
            : ordinary.parameters
        let differ = likelihood.slopeAtZero(b) > 0
        // Durations can be spread much more or less than 1, so σ starts in units of 1/p.
        let unit = DurationDistribution(family)?.hasShape == true ? -b.last! : 0
        var starts = [log(0.5) + unit, log(2) + unit]
        if let near { starts.insert(near.last!, at: 0) }
        // If the groups differ, some σ above zero fits better, however small.
        if differ { starts += [log(0.1) + unit, log(0.02) + unit] }
        var failure: (any Error)?
        for start in starts {
            do {
                let result = try maximize(likelihood, family, from: b + [start], isReduced: isReduced)
                // Rising only towards σ = 0 ends at the ordinary model.
                if result.value > ordinary.value + 1e-9 * max(1, abs(ordinary.value)) { return result }
            } catch let error as ModelError { failure = failure ?? error }
        }
        if isReduced {
            return Result(parameters: [], value: ordinary.value, covariance: Matrix(rows: 0, columns: 0), iterations: 0)
        }
        if differ, let failure { throw failure }
        throw ModelError.noGroupVariation(groupName, useInstead: family)
    }

    func fit(_ x: Matrix, second: Matrix? = nil, as family: ModelFamily, isReduced: Bool = false,
                     near: [Double]? = nil) throws -> Result {
        let y = design.y
        var start = [Double](repeating: 0, count: x.columns)
        switch family {
        case .linear: return try fitLinear(x)
        case .logit, .probit:
            return try maximize(BinaryLikelihood(x: x, y: y, link: BinaryLink(family)!, backend: backend), family, from: start)
        case .poisson, .negativeBinomial, .poissonLindley, .negativeBinomialLindley:
            start[0] = log(y.reduce(0, +) / (design.exposure?.reduce(0, +) ?? Double(y.count)))
            if family == .poisson {
                return try maximize(IndexLikelihood(x: x, offset: offset, rows: PoissonRows(y), backend: backend), family, from: start)
            }
            if family == .negativeBinomialLindley {
                return try maximize(IndexLikelihood(x: x, offset: offset, rows: NegativeBinomialLindleyRows(y), backend: backend),
                                    family, from: start + [-1], isReduced: isReduced)
            }
            if family == .poissonLindley {
                return try maximize(IndexLikelihood(x: x, offset: offset, rows: PoissonLindleyRows(y), backend: backend), family, from: start)
            }
            return try maximize(IndexLikelihood(x: x, offset: offset, rows: NegativeBinomialRows(y), backend: backend),
                                family, from: start + [0])
        case .zeroInflatedPoisson:
            let poisson = try fit(x, as: .poisson)
            let z = second ?? design.second!.x
            // Starts from a quarter of the observed zeros being extra ones.
            let zeros = Double(y.count { $0 == 0 }) / Double(y.count)
            let part = [log(0.25 * zeros + 0.01) - log(0.99 - 0.25 * zeros)] + [Double](repeating: 0, count: z.columns - 1)
            let rows = ZeroInflatedRows(y: y, counts: PoissonRows(y))
            return try maximize(TwoPartLikelihood(x: x, offset: offset, z: z, rows: rows, backend: backend),
                                family, from: poisson.parameters + part, isReduced: isReduced, boundary: z.columns == 1 ? x.columns : nil, second: z)
        case .zeroInflatedNegativeBinomial:
            let z = second ?? design.second!.x
            let rows = ZeroInflatedRows(y: y, counts: NegativeBinomialRows(y))
            let likelihood = TwoPartLikelihood(x: x, offset: offset, z: z, rows: rows, backend: backend)
            // The likelihood can have several peaks, such as one with many extra zeros and one with a
            // wide distribution instead, so it is climbed from several sides.
            let poisson = try fit(x, as: .poisson).parameters
            let zeros = [Double](repeating: 0, count: z.columns - 1)
            var starts = [poisson + [-3] + zeros + [0]]
            if let inflated = try? fit(x, second: z, as: .zeroInflatedPoisson), !inflated.parameters.isEmpty {
                starts.append(inflated.parameters + [-1])
            }
            // The extra zeros may also belong mostly to the low or the high values of one variable.
            for j in 1..<max(1, z.columns) {
                let column = z.column(j), mean = column.reduce(0, +) / Double(z.rows)
                let spread = (column.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Double(z.rows)).squareRoot()
                guard spread > 0 else { continue }
                // Gradually along the variable, or only at one end of it.
                for (slope, center): (Double, Double) in [(-2, mean), (2, mean), (-8, column.min()!), (8, column.max()!)] {
                    var part = [(abs(slope) == 8 ? 0.0 : -1.0) - slope / spread * center] + zeros
                    part[j] = slope / spread
                    starts.append(poisson + part + [-1])
                }
            }
            if let near { starts.append(near) }
            // With variables for the extra zeros there are more peaks, and the two methods can
            // climb different ones from the same start.
            let methods = z.columns > 1 ? [Optimizer.Method.newtonRaphson, .bfgs] : [method]
            let results = starts.flatMap { start in
                methods.map { method in
                    Swift.Result {
                        try maximize(likelihood, family, from: start, isReduced: isReduced,
                                     boundary: z.columns == 1 ? x.columns : nil, second: z, method: method)
                    }
                }
            }
            if isCancelled() { throw CancellationError() }
            let fits = results.compactMap { try? $0.get() }
            guard let best = fits.max(by: { $0.value < $1.value }) else {
                // A start that ended at a limit says more than one that got lost.
                for case .failure(let error as ModelError) in results where error != .didNotConverge { throw error }
                return try results[0].get()
            }
            return best
        case .cmp, .heterogeneousCMP:
            let z = family == .cmp ? Matrix(columns: [x.column(0)]) : second ?? design.second!.x
            let start = try fit(x, as: .poisson).parameters + [Double](repeating: 0, count: z.columns)
            return try maximize(TwoPartLikelihood(x: x, offset: offset, z: z, rows: CMPRows(y), backend: backend),
                                family, from: start, isReduced: isReduced, boundary: z.columns == 1 ? x.columns : nil,
                                second: z)
        case .orderedLogit, .orderedProbit:
            let link = BinaryLink(family)!, slopes = Matrix(columns: (1..<x.columns).map(x.column), rows: x.rows)
            let rows = OrderedRows(y: y, categoryCount: design.categories.count, link: link)
            return try maximize(IndexLikelihood(x: slopes, offset: nil, rows: rows, backend: backend),
                                family, from: Array(start.dropFirst()) + rows.startingCutpoints)
        case .mixed: return try fitMixed(x)
        case .exponential, .weibull, .logNormal, .logLogistic:
            let rows = DurationRows(DurationDistribution(family)!, y, events: design.events!)
            start[0] = y.reduce(0) { $0 + log($1) } / Double(y.count)
            return try maximize(IndexLikelihood(x: x, offset: nil, rows: rows, backend: backend),
                                family, from: start + [Double](repeating: 0, count: rows.extraCount))
        case .cox:
            let likelihood = CoxLikelihood(Matrix(columns: (1..<x.columns).map(x.column), rows: x.rows), times: y, events: design.events!)
            guard x.columns > 1 else {
                return Result(parameters: [], value: likelihood.value(at: []), covariance: Matrix(rows: 0, columns: 0), iterations: 0)
            }
            return try maximize(likelihood, family, from: Array(start.dropFirst()))
        case .multinomial:
            let objective = MultinomialLikelihood(x: x, y: y, categoryCount: design.categories.count, backend: backend)
            return try maximize(objective, family, from: [Double](repeating: 0, count: objective.parameterCount))
        case .multinomialProbit:
            let objective = MultinomialProbitLikelihood(x: x, y: y.map { Int($0) }, equations: design.categories.count - 1, backend: backend)
            return try maximize(objective, family, from: [Double](repeating: 0, count: objective.parameterCount))
        }
    }

    /// `boundary` is the position of the constant of the second part if it stands alone.
    /// `second` is the matrix of the second part.
    func maximize(_ objective: some Objective, _ family: ModelFamily, from start: [Double],
                          isReduced: Bool = false, boundary: Int? = nil, second: Matrix? = nil,
                          method: Optimizer.Method? = nil) throws -> Result {
        if isCancelled() { throw CancellationError() }
        startClimb()
        var optimizer = self.optimizer(method ?? self.method)
        // ν can fall to zero, the lowest value that can be computed is 1e-8, and there the climb would go on in ever smaller steps.
        var atLimit = 0
        /// The smallest log ν of any row. σ comes last in a model with a random intercept.
        let lowestDispersion: (([Double]) -> Double)? = family.isCMP ? second.map { z in
            { p in
                let g = Array(p.dropLast(objective is any GroupedObjective ? 1 : 0).suffix(z.columns))
                return (0..<z.rows).reduce(Double.infinity) { lowest, i in min(lowest, (0..<z.columns).reduce(0) { $0 + z[i, $1] * g[$1] }) }
            }
        } : nil
        if let lowestDispersion {
            optimizer.shouldStop = {
                atLimit = lowestDispersion($0) < -18 ? atLimit + 1 : 0
                return atLimit >= 10
            }
        }
        let result = optimizer.maximize(DirectObjective(objective), from: start)
        if isCancelled() { throw CancellationError() }
        // Without overdispersion the likelihood keeps rising as α falls to zero. The same
        // happens to the share of extra zeros, and to ν if the counts vary too much.
        var problem: ModelError?
        if hasRandomEffects, family == .negativeBinomial || family == .negativeBinomialLindley, objective is any GroupedObjective {
            // log α comes before log σ.
            if result.parameters[result.parameters.count - 2] < -12 {
                problem = family == .negativeBinomial ? .noOverdispersionWithinGroups : .noVariationBeyondLindleyWithinGroups
            }
        } else if family == .negativeBinomial || family == .zeroInflatedNegativeBinomial, result.parameters.last! < -12 {
            problem = .noOverdispersion(useInstead: family == .negativeBinomial ? .poisson : .zeroInflatedPoisson)
        } else if family == .negativeBinomialLindley, result.parameters.last! < -12 {
            problem = .noVariationBeyondLindley
        }
        if let boundary {
            if family.isZeroInflated, result.parameters[boundary] < -12 {
                problem = .noExcessZeros(useInstead: family == .zeroInflatedPoisson ? .poisson : .negativeBinomial)
            } else if family.isCMP, result.parameters[boundary] < -8 {
                problem = .tooDispersed
            }
        }
        if result.status == .stopped, problem == nil { problem = .tooDispersedInPart }
        if let problem {
            guard isReduced, result.value.isFinite else { throw problem }
            return Result(parameters: [], value: result.value, covariance: Matrix(rows: 0, columns: 0), iterations: result.iterations)
        }
        guard result.converged, let covariance = try? result.covariance(backend: backend) else {
            // Some parameters are heading to infinity and the likelihood has reached its limit,
            // which is all that is needed of a reduced model.
            let isLevel = zip(result.gradient, result.parameters).allSatisfy { abs($0 * max(1, abs($1))) < 1e-7 }
            if isReduced, result.value.isFinite, isLevel {
                return Result(parameters: [], value: result.value, covariance: Matrix(rows: 0, columns: 0), iterations: result.iterations)
            }
            // One method can get stuck where the other does not.
            if isReduced, method == nil {
                return try maximize(objective, family, from: start, isReduced: true, boundary: boundary, second: second,
                                    method: self.method == .bfgs ? .newtonRaphson : .bfgs)
            }
            // ν or the share of extra zeros has fallen towards zero in some of the rows.
            if let z = second, z.columns > 1, !isReduced {
                // α comes last in the zero-inflated negative binomial model.
                let p = result.parameters.dropLast(family == .zeroInflatedNegativeBinomial ? 1 : 0).suffix(z.columns)
                let lowest = (0..<z.rows).map { i in zip(0..<z.columns, p).reduce(0) { $0 + z[i, $1.0] * $1.1 } }.min()!
                if let lowestDispersion, lowestDispersion(result.parameters) < -8 { throw ModelError.tooDispersedInPart }
                if family.isZeroInflated, lowest < -8 { throw ModelError.noExcessZerosInPart }
            }
            throw failure(result.status, family)
        }
        return Result(parameters: result.parameters, value: result.value, covariance: covariance,
                      iterations: result.iterations)
    }

    /// Why a climb ended without a maximum.
    func failure(_ status: OptimizationResult.Status, _ family: ModelFamily) -> ModelError {
        // Near-separation can stop the search in several ways.
        let levels = design.levelsWithoutVariation(family)
        guard status == .noFiniteMaximum || !levels.isEmpty else { return .didNotConverge }
        if hasRandomEffects, family.isAcceleratedTime, levels.isEmpty { return .perfectFit }
        return family.isBinary ? .separation(levels) : .noFiniteEstimate(levels)
    }

    private func fitMixed(_ x: Matrix) throws -> Result {
        // Estimated on the residuals of least squares, which keeps the sums of squares accurate.
        let (ols, residuals) = try leastSquares(x), k = x.columns
        let total = residuals.reduce(0) { $0 + $1 * $1 }, n = Double(residuals.count)
        guard total > 1e-20 * design.y.reduce(0, { $0 + $1 * $1 }) else { throw ModelError.perfectFit }
        let likelihood = MixedLikelihood(x, residuals, groups: design.groups, count: design.groupNames.count)
        if !likelihood.groupsVary {
            // The maximum is at zero variance between groups, which is linear regression.
            guard k < design.x.columns else { throw ModelError.noGroupVariation(groupName, useInstead: .linear) }
            return Result(parameters: [], value: linearLogLikelihood(total), covariance: Matrix(rows: 0, columns: 0), iterations: 0)
        }
        let start = [Double](repeating: 0, count: k) + [0.5 * log(0.3 * total / n), 0.5 * log(0.7 * total / n)]
        let result = try maximize(likelihood, .mixed, from: start)

        // As in R and other software, coefficients and variances are treated as
        // independent, which they are in large samples.
        let h = likelihood.hessian(at: result.parameters)
        var information = Matrix(rows: k, columns: k)
        for j in 0..<k { for i in 0..<k { information[i, j] = -h[i, j] } }
        let block = try LinearAlgebra.inversePositiveDefinite(information, backend: backend)
        var covariance = result.covariance
        for j in 0..<(k + 2) {
            for i in 0..<(k + 2) where i < k || j < k { covariance[i, j] = i < k && j < k ? block[i, j] : 0 }
        }
        return Result(parameters: zip(result.parameters, ols + [0, 0]).map(+), value: result.value,
                      covariance: covariance, iterations: result.iterations)
    }

    /// Normal log-likelihood of a linear regression with this residual sum of squares.
    func linearLogLikelihood(_ sum: Double) -> Double {
        let n = Double(design.y.count)
        return -n / 2 * (log(2 * .pi) + log(sum / n) + 1)
    }

    /// Fitted values including the group effects, and those effects.
    func groupFit(_ p: [Double]) -> (fitted: [Double], effects: [GroupEffect]) {
        let index = index(p), k = p.count - 2, between = exp(2 * p[k]), within = exp(2 * p[k + 1])
        var sums = [Double](repeating: 0, count: design.groupNames.count), counts = sums
        for i in index.indices {
            sums[design.groups[i]] += design.y[i] - index[i]
            counts[design.groups[i]] += 1
        }
        let effects = zip(sums, counts).map { between * $0 / (within + $1 * between) }
        return (index.indices.map { index[$0] + effects[design.groups[$0]] },
                effects.indices.map { GroupEffect(name: design.groupNames[$0], rows: Int(counts[$0]), value: effects[$0]) })
    }

    /// The expected random effects of each group given its data: for each effect, those of all groups.
    func randomEffects(_ random: RandomStructure, _ p: [Double]) -> [[GroupEffect]] {
        let effects: [[Double]]
        if family == .mixed, let (b, _) = try? leastSquares(design.x) {
            // The likelihood is that of the least-squares residuals.
            let own = zip(p, b + [Double](repeating: 0, count: p.count - b.count)).map(-)
            effects = grouped(design.x, random).effects(at: MixedSlopesLikelihood.relative(own, random.covariance))
        } else if family == .cox { effects = coxGroupEffects(p).map { [$0] } }
        else { effects = grouped(design.x, random).effects(at: p) }
        return random.columns.indices.map { k in
            zip(effects, zip(design.groupNames, design.groupSizes)).map { GroupEffect(name: $1.0, rows: $1.1, value: $0[k]) }
        }
    }

    /// The standard deviations and correlations of random slopes and what goes with them; Docs/Maths.md, (52) and (53).
    private func spreadParameters(_ random: RandomStructure, _ result: Result) -> [ExtraParameter] {
        let spread = RandomSpread(random, result.parameters), first = result.parameters.count - random.covariance.entries.count
        func standardError(_ byEntry: [Double]) -> Double {
            quadraticForm([Double](repeating: 0, count: first) + byEntry, result.covariance).squareRoot()
        }
        let names = random.columns.map(design.effectName)
        let deviations = names.indices.map { k in
            let deviation = spread.deviation(k)
            let isInZeros = random.isInZeros(random.columns[k])
            return ExtraParameter(names[k].isEmpty ? (isInZeros ? .extraZeroDeviation : .groupDeviation)
                                      : isInZeros ? .extraZeroSlopeDeviation(names[k]) : .slopeDeviation(names[k]),
                                  log: log(deviation.value), standardError: standardError(deviation.byEntry))
        }
        guard random.isCorrelated else { return deviations }
        return deviations + names.indices.flatMap { l in
            (0..<l).filter { random.isInZeros(random.columns[$0]) == random.isInZeros(random.columns[l]) }.map { k in
                let r = spread.correlation(k, l)
                return ExtraParameter(random.isInZeros(random.columns[l]) ? .extraZeroCorrelation(names[k], names[l]) : .correlation(names[k], names[l]), correlation: r.value, standardError: standardError(r.byEntry))
            }
        }
    }

    func extraParameters(_ result: Result) -> [ExtraParameter] {
        let spread = design.random.map { spreadParameters($0, result) } ?? []
        // The family's own parameters come before those of the random effects.
        let k = result.parameters.count - 1 - (design.random?.covariance.entries.count ?? design.randomParameters?.covariance.entries.count ?? 0)
        let own: [ExtraParameter] = switch family {
        case .cmp:
            [ExtraParameter(.cmpDispersion, log: result.parameters[k], standardError: result.covariance[k, k].squareRoot())]
        case .negativeBinomial, .zeroInflatedNegativeBinomial, .negativeBinomialLindley:
            [ExtraParameter(.overdispersion, log: result.parameters[k], standardError: result.covariance[k, k].squareRoot(), residualDF: design.clusterCount.map { $0 - 1 })]
        case .linear:
            [ExtraParameter(.errorDeviation, log: result.parameters[k], standardError: result.covariance[k, k].squareRoot())]
        case .mixed where design.random != nil:
            [ExtraParameter(.residualDeviation, log: result.parameters[k], standardError: result.covariance[k, k].squareRoot())]
        case .mixed:
            [ExtraParameter(.groupDeviation, log: result.parameters[k - 1], standardError: result.covariance[k - 1, k - 1].squareRoot()),
             ExtraParameter(.residualDeviation, log: result.parameters[k], standardError: result.covariance[k, k].squareRoot())]
        case .logNormal, .logLogistic:
            // Reported as σ = 1/p, the spread of the log durations.
            [ExtraParameter(.durationScale, log: -result.parameters[k], standardError: result.covariance[k, k].squareRoot())]
        case .weibull:
            [ExtraParameter(.weibullShape, log: result.parameters[k], standardError: result.covariance[k, k].squareRoot())]
        case .orderedLogit, .orderedProbit:
            (0..<(design.categories.count - 1)).map { c in
                let j = design.x.columns - 1 + c
                return ExtraParameter(.cutpoint(below: design.categories[c], above: design.categories[c + 1]),
                                      value: result.parameters[j], standardError: result.covariance[j, j].squareRoot())
            }
        default: []
        }
        if let structure = design.randomParameters { return own + randomParameters(structure, result).extra }
        return family == .mixed ? spread + own : own + spread
    }

    func extraTest(_ result: Result) throws -> SignificanceTest? {
        if family == .mixed, design.random == nil {
            return SignificanceTest(boundaryLikelihoodRatio: 2 * (result.value - (try fitWithoutEffects(design.x, isReduced: true).value)))
        }
        func gain(over family: ModelFamily, second: Matrix? = nil) throws -> Double {
            2 * (result.value - (try fit(design.x, second: second, as: family, isReduced: true).value))
        }
        if let random = design.random {
            let effects = random.columns.count
            let ratio = 2 * (result.value - (try fitWithoutEffects(design.x, isReduced: true).value))
            return SignificanceTest(likelihoodRatio: ratio, others: random.covariance.entries.count - effects, effects: effects)
        }
        if let structure = design.randomParameters {
            return result.valuesByEffects[[]].map { SignificanceTest(likelihoodRatio: 2 * (result.value - $0), others: structure.covariance.entries.count - structure.entries.count,
                                                                          effects: structure.entries.count) }
        }
        switch family {
        case .negativeBinomial: return SignificanceTest(boundaryLikelihoodRatio: try gain(over: .poisson))
        case .zeroInflatedPoisson:
            // With variables in the second part there is no valid simple test.
            return design.second!.terms.isEmpty ? SignificanceTest(boundaryLikelihoodRatio: try gain(over: .poisson)) : nil
        case .zeroInflatedNegativeBinomial:
            return SignificanceTest(boundaryLikelihoodRatio: try gain(over: .zeroInflatedPoisson))
        case .cmp: return SignificanceTest(likelihoodRatio: try gain(over: .poisson), df: 1)
        case .heterogeneousCMP:
            return SignificanceTest(likelihoodRatio: try gain(over: .cmp), df: design.second!.x.columns - 1)
        default: return nil
        }
    }
}

/// Calls a likelihood through closures. The optimiser is in another module and would
/// otherwise run the generic versions of the loops over rows, which are several times slower.
struct DirectObjective: Objective {
    let parameterCount: Int
    let valueAt: ([Double]) -> Double, gradientAt: ([Double]) -> [Double], hessianAt: ([Double]) -> Matrix

    init(_ objective: some Objective) {
        parameterCount = objective.parameterCount
        valueAt = { objective.value(at: $0) }
        gradientAt = { objective.gradient(at: $0) }
        hessianAt = { objective.hessian(at: $0) }
    }

    func value(at p: [Double]) -> Double { valueAt(p) }
    func gradient(at p: [Double]) -> [Double] { gradientAt(p) }
    func hessian(at p: [Double]) -> Matrix { hessianAt(p) }
}

/// The same for a likelihood with random effects of groups.
struct DirectGroupedObjective: GroupedObjective {
    let direct: DirectObjective, effectsAt: ([Double]) -> [[Double]], slopeAt: ([Double]) -> Double
    let rough: any GroupedObjective

    init(_ objective: some GroupedObjective, rough: any GroupedObjective) {
        direct = DirectObjective(objective)
        effectsAt = { objective.effects(at: $0) }
        slopeAt = { objective.slopeAtZero($0) }
        self.rough = rough
    }

    var parameterCount: Int { direct.parameterCount }
    func value(at p: [Double]) -> Double { direct.valueAt(p) }
    func gradient(at p: [Double]) -> [Double] { direct.gradientAt(p) }
    func hessian(at p: [Double]) -> Matrix { direct.hessianAt(p) }
    func effects(at p: [Double]) -> [[Double]] { effectsAt(p) }
    func slopeAtZero(_ p: [Double]) -> Double { slopeAt(p) }
}

extension Matrix {
    /// Keeps the number of rows even when there are no columns.
    init(columns: [[Double]], rows: Int) {
        self.init(rows: rows, columns: columns.count, columnMajor: columns.flatMap { $0 })
    }
}

extension Design {
    /// Categories in which the outcome takes a value that leaves their effect without a
    /// finite estimate: always the same for a binary outcome, always zero for a count,
    /// always the lowest or highest if ordered, some category missing if multinomial, and
    /// always censored for a duration.
    func levelsWithoutVariation(_ family: ModelFamily) -> [String] {
        family == .linear ? [] : terms.filter { !$0.isNumeric }.flatMap { term -> [String] in
            var seen = [Set<Double>](repeating: [], count: term.levels.count + 1)
            for i in y.indices {
                let k = term.columns.first { x[i, $0] == 1 }.map { $0 - term.columns.lowerBound + 1 } ?? 0
                seen[k].insert(events?[i] ?? y[i])
            }
            let top = Double(categories.count - 1)
            return seen.enumerated().filter {
                if family.isCount || family.isSurvival { return $0.element == [0] }
                if family.isOrdered { return $0.element == [0] || $0.element == [top] }
                return $0.element.count < max(2, categories.count)
            }.map {
                "\(term.name) = \($0.offset == 0 ? term.reference! : term.levels[$0.offset - 1])"
            }
        }
    }
}
