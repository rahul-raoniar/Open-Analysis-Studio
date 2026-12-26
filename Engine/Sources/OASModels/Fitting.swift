import Foundation
import OASCore
import OASData

extension FittedModel {
    /// Estimates the model, or throws a `ModelError` written for the user. `isCancelled` is asked
    /// often, possibly from several threads; once it returns true this throws `CancellationError`.
    public init(_ spec: ModelSpecification, columns: [DataColumn],
                backend: any LinearAlgebraBackend = LinearAlgebra.defaultBackend,
                method: Optimizer.Method = .newtonRaphson,
                isCancelled: @escaping @Sendable () -> Bool = { false }) throws {
        let design = try Design(spec, columns: columns)
        let n = Double(design.y.count)

        // Least squares also serves the other models as a check for collinearity.
        let ols: LinearAlgebra.LeastSquaresSolution
        switch try LinearAlgebra.leastSquares(x: design.x, y: design.y, backend: backend) {
        case .solved(let solution): ols = solution
        case .collinear(let columns): throw ModelError.collinear(columns.map(design.label))
        }

        if let second = design.second,
           case .collinear(let columns) = try LinearAlgebra.leastSquares(x: second.x, y: design.y, backend: backend) {
            throw ModelError.collinear(columns.map { Design.label($0, second.terms) })
        }

        specification = spec
        outcomeName = columns.first { $0.id == spec.outcome }!.name
        self.design = design
        let vifs = try Self.inflationFactors(design, backend: backend)
        func diagnostics(_ test: (Design.Term) throws -> SignificanceTest) rethrows -> [VariableDiagnostics] {
            try design.terms.map {
                VariableDiagnostics(id: $0.id, name: $0.name, test: try test($0), vif: vifs[$0.id])
            }
        }
        // The multinomial model has a set of coefficients for each category but the base.
        let equations = spec.family == .multinomial ? design.categories.count - 1 : 1
        let slopes = (design.x.columns - 1) * equations

        if !spec.family.isLeastSquares {
            let estimator = Estimator(family: spec.family, hasRandomIntercept: spec.effects == .mixed, design: design,
                                      groupName: columns.first { $0.id == spec.group }?.name ?? "", outcomeName: outcomeName,
                                      backend: backend, method: method,
                                      isCancelled: isCancelled)
            let result = try estimator.fit(design.x)
            let v = result.covariance, p = result.parameters
            // Cut-points, or the baseline hazard in Cox, take the place of the constant.
            let first = spec.family.isOrdered || spec.family == .cox ? 1 : 0
            /// The estimates without those of the columns `dropped`, for a model that lacks them.
            func remaining(_ dropped: some Sequence<Int>) -> [Double] {
                let dropped = Set(dropped.map { $0 - first })
                return p.indices.filter { !dropped.contains($0) }.map { p[$0] }
            }
            let null = slopes == 0 ? result
                : try estimator.fit(Matrix(columns: [design.x.column(0)]), isReduced: true, near: remaining(1..<(slopes + 1)))

            parameters = p
            covariance = v
            coefficients = Self.estimates(design, spec.family, p, v, residualDF: nil)
            extraParameters = estimator.extraParameters(result)
            logLikelihood = result.value
            nullLogLikelihood = null.value
            parameterCount = p.count
            iterations = result.iterations
            overallTest = slopes == 0 ? nil
                : SignificanceTest(likelihoodRatio: 2 * (result.value - null.value), df: slopes)
            // Models whose rows are not computed in parallel have their tests done side by side.
            let cost = spec.family.computesRowsInParallel || spec.effects == .mixed ? 0 : design.x.rows * design.x.columns
            let reduced = Parallel.map(design.terms.count, cost: cost) { k in
                Swift.Result { try estimator.fit(design.matrix(without: design.terms[k]), isReduced: true, near: remaining(design.terms[k].columns)).value }
            }
            self.diagnostics = try diagnostics { term in
                let value = try reduced[design.terms.firstIndex { $0.id == term.id }!].get()
                return SignificanceTest(likelihoodRatio: 2 * (result.value - value),
                                        df: term.columns.count * equations)
            }
            extraTest = try estimator.extraTest(result)
            secondCoefficients = design.second.map { second in
                (0..<second.x.columns).map { j in
                    let k = design.x.columns + j
                    return Self.estimate(id: k, term: second.terms.first { $0.columns.contains(j) }, column: j,
                                         value: p[k], standardError: v[k, k].squareRoot(), residualDF: nil)
                }
            } ?? []
            secondDiagnostics = try design.second?.terms.map { term in
                let reduced = try estimator.fit(design.x, second: Design.matrix(design.second!.x, without: term), isReduced: true,
                                                near: remaining(term.columns.map { $0 + design.x.columns }))
                return VariableDiagnostics(id: term.id, name: term.name, test: SignificanceTest(
                    likelihoodRatio: 2 * (result.value - reduced.value), df: term.columns.count), vif: nil)
            } ?? []
            let index = spec.family.isCount ? estimator.index(p) : []
            let secondIndex: [Double] = if let z = design.second?.x {
                (0..<z.rows).map { i in (0..<z.columns).reduce(0) { $0 + z[i, $1] * p[design.x.columns + $1] } }
            } else if spec.family == .cmp { index.map { _ in p.last! } } else { [] }
            countIndex = (index, secondIndex)
            extraZeroShare = spec.family.isZeroInflated
                ? secondIndex.reduce(0) { $0 + BinaryLink.logit.probability($1) } / n : nil
            var effects: [GroupEffect] = []
            var ranking: [Double]?
            // The random intercept's standard deviation. Results are then averages over the groups.
            let sigma = spec.effects == .mixed ? exp(p.last!) : nil
            if sigma != nil {
                effects = estimator.randomIntercepts(p)
                // The average rises with the index, so it ranks the rows in the same way.
                if spec.family.isBinary { ranking = estimator.index(p).map(BinaryLink(spec.family)!.probability) }
            }
            if spec.family == .mixed {
                (fitted, effects) = estimator.groupFit(p)
                marginalEffects = []
                categoryProbabilities = []
                shareCorrect = nil
            } else if spec.family.isZeroInflated {
                fitted = zip(index, secondIndex).map { exp($0) * BinaryLink.logit.probability(-$1) }
                marginalEffects = Self.inflatedMarginalEffects(design, p, v, (index, secondIndex))
                categoryProbabilities = []
                shareCorrect = nil
            } else if let response = SingleResponse(spec.family, sigma: sigma) {
                let index = estimator.index(p)
                fitted = index.map(response.mean)
                marginalEffects = Self.marginalEffects(design, response, p, v, index)
                categoryProbabilities = []
                shareCorrect = nil
            } else if spec.family.isSurvival {
                fitted = []
                marginalEffects = []
                categoryProbabilities = []
                shareCorrect = nil
            } else {
                let response = CategoryResponse(spec.family, design, sigma: sigma)
                let probabilities = response.probabilities(design.x, p)
                fitted = []
                marginalEffects = Self.marginalEffects(design, response, p, v)
                categoryProbabilities = probabilities
                shareCorrect = Double(design.y.indices.count { i in
                    let observed = probabilities[Int(design.y[i])][i]
                    return probabilities.allSatisfy { $0[i] <= observed }
                }) / n
            }
            groupEffects = effects
            survival = design.events.map { SurvivalCurves(design, spec.family, p, events: $0, sigma: sigma) }
            rSquared = nil
            adjustedRSquared = nil
            residualStandardError = spec.family == .mixed ? extraParameters[1].value : nil
            areaUnderROC = spec.family.isBinary ? Self.areaUnderROC(ranking ?? fitted, design.y) : nil
            pearsonDispersion = spec.family == .poisson && sigma == nil
                ? zip(design.y, fitted).reduce(0) { $0 + ($1.0 - $1.1) * ($1.0 - $1.1) / $1.1 }
                    / Double(design.y.count - design.x.columns) : nil
            return
        }

        func residualSum(_ x: Matrix, _ b: [Double]) -> (Double, [Double]) {
            let fitted = backend.multiply(x, transposeA: false, Matrix(vector: b), transposeB: false).storage
            return (zip(design.y, fitted).reduce(0) { $0 + ($1.0 - $1.1) * ($1.0 - $1.1) }, fitted)
        }
        func normalLogLikelihood(_ rss: Double) -> Double { -n / 2 * (log(2 * .pi) + log(rss / n) + 1) }
        let mean = design.y.reduce(0, +) / n
        let total = design.y.reduce(0) { $0 + ($1 - mean) * ($1 - mean) }
        let (rss, fitted) = residualSum(design.x, ols.coefficients)
        guard rss > 1e-20 * total else { throw ModelError.perfectFit }
        let df = design.y.count - design.x.columns
        let variance = rss / Double(df)
        let inverse = ols.inverseCrossProduct
        covariance = Matrix(rows: inverse.rows, columns: inverse.columns,
                            columnMajor: inverse.storage.map { $0 * variance })
        parameters = ols.coefficients
        coefficients = Self.estimates(design, .linear, ols.coefficients, covariance, residualDF: df)
        extraParameters = []
        extraTest = nil
        pearsonDispersion = nil
        shareCorrect = nil
        survival = nil
        extraZeroShare = nil
        secondCoefficients = []
        secondDiagnostics = []
        countIndex = ([], [])
        groupEffects = []
        categoryProbabilities = []
        logLikelihood = normalLogLikelihood(rss)
        nullLogLikelihood = normalLogLikelihood(total)
        parameterCount = design.x.columns + 1
        iterations = 0
        self.fitted = fitted
        overallTest = slopes == 0 ? nil
            : SignificanceTest(f: (total - rss) / Double(slopes) / variance, df: slopes, residualDF: df)
        self.diagnostics = try diagnostics { term in
            let x = design.matrix(without: term)
            guard case .solved(let reduced) = try LinearAlgebra.leastSquares(x: x, y: design.y, backend: backend)
            else { throw ModelError.collinear([term.name]) }
            let q = term.columns.count
            return SignificanceTest(f: (residualSum(x, reduced.coefficients).0 - rss) / Double(q) / variance,
                                    df: q, residualDF: df)
        }
        marginalEffects = []
        rSquared = 1 - rss / total
        adjustedRSquared = 1 - variance / (total / (n - 1))
        residualStandardError = variance.squareRoot()
        areaUnderROC = nil
    }

    // MARK: Parts

    /// `column` is the design matrix column; `residualDF` selects the t distribution, nil means normal.
    static func estimate(id: Int, category: String? = nil, term: Design.Term?, column: Int, value: Double,
                         standardError: Double, residualDF: Int?) -> Estimate {
        let statistic = value / standardError
        let margin = standardError * (residualDF.map {
            Distributions.studentTwoSidedQuantile(0.05, df: Double($0))
        } ?? Distributions.normalQuantile(0.975))
        return Estimate(
            id: id, category: category, variable: term?.name ?? "Constant", isConstant: term == nil,
            level: term.flatMap { $0.isNumeric ? nil : $0.levels[column - $0.columns.lowerBound] },
            reference: term?.reference, value: value, standardError: standardError, statistic: statistic,
            pValue: residualDF.map { Distributions.studentTwoSidedP(statistic, df: Double($0)) }
                ?? Distributions.normalTwoSidedP(statistic),
            lower: value - margin, upper: value + margin)
    }

    private static func estimates(_ design: Design, _ family: ModelFamily, _ b: [Double], _ v: Matrix,
                                  residualDF: Int?) -> [Estimate] {
        let p = design.x.columns
        // Cut-points, or the baseline hazard in Cox, take the place of the constant.
        let first = family.isOrdered || family == .cox ? 1 : 0
        let equations: [String?] = family == .multinomial ? Array(design.categories.dropFirst()) : [nil]
        return equations.enumerated().flatMap { e, category in
            (first..<p).map { j in
                let k = e * p + j - first
                return estimate(id: k, category: category, term: design.terms.first { $0.columns.contains(j) },
                                column: j, value: b[k], standardError: v[k, k].squareRoot(), residualDF: residualDF)
            }
        }
    }

    /// Generalised variance inflation: det(R₁)·det(R₂)/det(R) for the correlation
    /// matrix R of the design (Fox & Monette, 1992), raised to 1/df.
    private static func inflationFactors(_ design: Design, backend: any LinearAlgebraBackend) throws -> [Int: Double] {
        guard design.terms.count > 1 else { return [:] }
        let p = design.x.columns - 1
        let standardised = (1...p).map { j in
            let c = design.x.column(j), mean = c.reduce(0, +) / Double(c.count)
            let size = c.reduce(0) { $0 + ($1 - mean) * ($1 - mean) }.squareRoot()
            return c.map { ($0 - mean) / size }
        }
        func logDeterminant(_ columns: [Int]) throws -> Double {
            let z = Matrix(columns: columns.map { standardised[$0] })
            guard let l = backend.cholesky(backend.multiply(z, transposeA: true, z, transposeB: false)) else {
                throw ModelError.collinear(columns.map { design.label($0 + 1) })
            }
            return 2 * l.diagonal.reduce(0) { $0 + log($1) }
        }
        let all = try logDeterminant(Array(0..<p))
        var result: [Int: Double] = [:]
        for term in design.terms {
            let own = term.columns.map { $0 - 1 }
            let others = (0..<p).filter { !own.contains($0) }
            result[term.id] = exp((try logDeterminant(own) + logDeterminant(others) - all) / Double(own.count))
        }
        return result
    }

    /// Whether two fitted probabilities are the same. Rows with the same values can differ in
    /// the last digit, because fast matrix routines round by position.
    public static func areTied(_ a: Double, _ b: Double) -> Bool {
        abs(a - b) <= 1e-11 * max(abs(a), abs(b))
    }

    /// The chance that a random event row has a higher fitted probability than a random
    /// non-event row, counting ties as half (the Mann–Whitney form).
    private static func areaUnderROC(_ p: [Double], _ y: [Double]) -> Double {
        let order = p.indices.sorted { p[$0] < p[$1] }
        var rankSum = 0.0, i = 0
        while i < order.count {
            var j = i
            while j < order.count, areTied(p[order[i]], p[order[j]]) { j += 1 }
            let rank = Double(i + j + 1) / 2
            for k in i..<j where y[order[k]] == 1 { rankSum += rank }
            i = j
        }
        let events = y.reduce(0, +)
        return (rankSum - events * (events + 1) / 2) / (events * (Double(y.count) - events))
    }
}
