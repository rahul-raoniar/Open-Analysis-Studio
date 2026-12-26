import Foundation
import OASCore

/// Runs the shared optimiser on the likelihood of one model family, for the full design
/// matrix or for one with columns removed.
struct Estimator {
    struct Result {
        let parameters: [Double]
        let value: Double
        let covariance: Matrix
        let iterations: Int
    }

    let family: ModelFamily
    let design: Design
    let groupName: String
    let backend: any LinearAlgebraBackend
    let method: Optimizer.Method
    let isCancelled: @Sendable () -> Bool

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
    /// `near` holds parameters of the full model that also exist in this one, as a starting point.
    func fit(_ x: Matrix, second: Matrix? = nil, isReduced: Bool = false, near: [Double]? = nil) throws -> Result {
        try fit(x, second: second, as: family, isReduced: isReduced, near: near)
    }

    private func fit(_ x: Matrix, second: Matrix? = nil, as family: ModelFamily, isReduced: Bool = false,
                     near: [Double]? = nil) throws -> Result {
        let y = design.y
        var start = [Double](repeating: 0, count: x.columns)
        switch family {
        case .linear: preconditionFailure("linear regression has a closed form")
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
        }
    }

    /// `boundary` is the position of the constant of the second part if it stands alone.
    /// `second` is the matrix of the second part.
    private func maximize(_ objective: some Objective, _ family: ModelFamily, from start: [Double],
                          isReduced: Bool = false, boundary: Int? = nil, second: Matrix? = nil,
                          method: Optimizer.Method? = nil) throws -> Result {
        if isCancelled() { throw CancellationError() }
        let result = Optimizer(method: method ?? self.method, backend: backend, isCancelled: isCancelled).maximize(DirectObjective(objective), from: start)
        if isCancelled() { throw CancellationError() }
        // Without overdispersion the likelihood keeps rising as α falls to zero. The same
        // happens to the share of extra zeros, and to ν if the counts vary too much.
        var problem: ModelError?
        if family == .negativeBinomial || family == .zeroInflatedNegativeBinomial, result.parameters.last! < -12 {
            problem = .noOverdispersion(useInstead: family == .negativeBinomial ? .poisson : .zeroInflatedPoisson)
        }
        if family == .negativeBinomialLindley, result.parameters.last! < -12 { problem = .noVariationBeyondLindley }
        if let boundary {
            if family.isZeroInflated, result.parameters[boundary] < -12 {
                problem = .noExcessZeros(useInstead: family == .zeroInflatedPoisson ? .poisson : .negativeBinomial)
            } else if family.isCMP, result.parameters[boundary] < -8 {
                problem = .tooDispersed
            }
        }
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
                if family.isCMP, lowest < -8 { throw ModelError.tooDispersedInPart }
                if family.isZeroInflated, lowest < -8 { throw ModelError.noExcessZerosInPart }
            }
            // Near-separation can stop the search in several ways.
            let levels = design.levelsWithoutVariation(family)
            guard result.status == .noFiniteMaximum || !levels.isEmpty else { throw ModelError.didNotConverge }
            throw family.isBinary ? ModelError.separation(levels) : ModelError.noFiniteEstimate(levels)
        }
        return Result(parameters: result.parameters, value: result.value, covariance: covariance,
                      iterations: result.iterations)
    }

    private func fitMixed(_ x: Matrix) throws -> Result {
        guard case .solved(let ols) = try LinearAlgebra.leastSquares(x: x, y: design.y, backend: backend) else {
            throw ModelError.didNotConverge
        }
        // Estimated on the residuals of least squares, which keeps the sums of squares accurate.
        let fitted = backend.multiply(x, transposeA: false, Matrix(vector: ols.coefficients), transposeB: false).storage
        let residuals = zip(design.y, fitted).map(-), k = x.columns
        let total = residuals.reduce(0) { $0 + $1 * $1 }, n = Double(residuals.count)
        guard total > 1e-20 * design.y.reduce(0, { $0 + $1 * $1 }) else { throw ModelError.perfectFit }
        let likelihood = MixedLikelihood(x, residuals, groups: design.groups, count: design.groupNames.count)
        if !likelihood.groupsVary {
            // The maximum is at zero variance between groups, which is linear regression.
            guard k < design.x.columns else { throw ModelError.noGroupVariation(groupName) }
            return Result(parameters: [], value: linearLogLikelihood(total), covariance: Matrix(rows: 0, columns: 0), iterations: 0)
        }
        let start = [Double](repeating: 0, count: k) + [0.5 * log(0.3 * total / n), 0.5 * log(0.7 * total / n)]
        let result = try maximize(likelihood, .mixed, from: start)

        // As in Stata, R and other software, coefficients and variances are treated as
        // independent, which they are in large samples.
        let h = likelihood.hessian(at: result.parameters)
        var information = Matrix(rows: k, columns: k)
        for j in 0..<k { for i in 0..<k { information[i, j] = -h[i, j] } }
        let block = try LinearAlgebra.inversePositiveDefinite(information, backend: backend)
        var covariance = result.covariance
        for j in 0..<(k + 2) {
            for i in 0..<(k + 2) where i < k || j < k { covariance[i, j] = i < k && j < k ? block[i, j] : 0 }
        }
        return Result(parameters: zip(result.parameters, ols.coefficients + [0, 0]).map(+), value: result.value,
                      covariance: covariance, iterations: result.iterations)
    }

    /// Normal log-likelihood of a linear regression with this residual sum of squares.
    private func linearLogLikelihood(_ sum: Double) -> Double {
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

    func extraParameters(_ result: Result) -> [ExtraParameter] {
        let k = result.parameters.count - 1
        return switch family {
        case .cmp:
            [ExtraParameter(.cmpDispersion, log: result.parameters[k], standardError: result.covariance[k, k].squareRoot())]
        case .negativeBinomial, .zeroInflatedNegativeBinomial, .negativeBinomialLindley:
            [ExtraParameter(.overdispersion, log: result.parameters[k], standardError: result.covariance[k, k].squareRoot())]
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
    }

    func extraTest(_ result: Result) throws -> SignificanceTest? {
        if family == .mixed, case .solved(let ols) = try LinearAlgebra.leastSquares(x: design.x, y: design.y, backend: backend) {
            let fitted = index(ols.coefficients)
            let sum = zip(design.y, fitted).reduce(0) { $0 + ($1.0 - $1.1) * ($1.0 - $1.1) }
            return SignificanceTest(boundaryLikelihoodRatio: 2 * (result.value - linearLogLikelihood(sum)))
        }
        func gain(over family: ModelFamily, second: Matrix? = nil) throws -> Double {
            2 * (result.value - (try fit(design.x, second: second, as: family, isReduced: true).value))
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
private struct DirectObjective: Objective {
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

private extension Matrix {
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
        terms.filter { !$0.isNumeric }.flatMap { term -> [String] in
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
