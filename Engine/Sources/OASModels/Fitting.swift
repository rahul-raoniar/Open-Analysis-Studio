import Foundation
import OASCore
import OASData

extension FittedModel {
    /// Estimates the model, or throws a `ModelError` written for the user.
    public init(_ spec: ModelSpecification, columns: [DataColumn],
                backend: any LinearAlgebraBackend = LinearAlgebra.defaultBackend,
                method: Optimizer.Method = .newtonRaphson) throws {
        let design = try Design(spec, columns: columns)
        let n = Double(design.y.count)

        // Least squares also serves the binary models as a check for collinearity.
        let ols: LinearAlgebra.LeastSquaresSolution
        switch try LinearAlgebra.leastSquares(x: design.x, y: design.y, backend: backend) {
        case .solved(let solution): ols = solution
        case .collinear(let columns): throw ModelError.collinear(columns.map(design.label))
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
        let slopes = design.x.columns - 1

        if let link = BinaryLink(spec.family) {
            func fit(_ x: Matrix) throws -> (OptimizationResult, BinaryLikelihood) {
                let likelihood = BinaryLikelihood(x: x, y: design.y, link: link, backend: backend)
                let result = Optimizer(method: method, backend: backend)
                    .maximize(likelihood, from: [Double](repeating: 0, count: x.columns))
                switch result.status {
                case .converged: return (result, likelihood)
                case .noFiniteMaximum: throw ModelError.separation(design.separatingLevels)
                default:
                    // Near-separation can also stop the search in other ways.
                    let levels = design.separatingLevels
                    throw levels.isEmpty ? ModelError.didNotConverge : ModelError.separation(levels)
                }
            }
            let (result, likelihood) = try fit(design.x)
            guard let covariance = try? result.covariance(backend: backend) else { throw ModelError.didNotConverge }
            let share = design.y.reduce(0, +) / n
            let index = likelihood.index(result.parameters)

            self.covariance = covariance
            coefficients = Self.estimates(design, result.parameters, covariance, residualDF: nil)
            logLikelihood = result.value
            nullLogLikelihood = n * (share * log(share) + (1 - share) * log(1 - share))
            parameterCount = design.x.columns
            iterations = result.iterations
            fitted = index.map(link.probability)
            overallTest = slopes == 0 ? nil
                : SignificanceTest(likelihoodRatio: 2 * (result.value - nullLogLikelihood), df: slopes)
            self.diagnostics = try diagnostics { term in
                let reduced = try fit(design.matrix(without: term)).0.value
                return SignificanceTest(likelihoodRatio: 2 * (result.value - reduced), df: term.columns.count)
            }
            marginalEffects = Self.marginalEffects(design, link, result.parameters, covariance, index)
            rSquared = nil
            adjustedRSquared = nil
            residualStandardError = nil
            areaUnderROC = Self.areaUnderROC(fitted, design.y)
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
        coefficients = Self.estimates(design, ols.coefficients, covariance, residualDF: df)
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

    /// `residualDF` selects the t distribution; nil means normal.
    private static func estimate(id: Int, term: Design.Term?, level: String?, value: Double,
                                 standardError: Double, residualDF: Int?) -> Estimate {
        let statistic = value / standardError
        let margin = standardError * (residualDF.map {
            Distributions.studentTwoSidedQuantile(0.05, df: Double($0))
        } ?? Distributions.normalQuantile(0.975))
        return Estimate(
            id: id, variable: term?.name ?? "Constant", level: level, reference: term?.reference,
            value: value, standardError: standardError, statistic: statistic,
            pValue: residualDF.map { Distributions.studentTwoSidedP(statistic, df: Double($0)) }
                ?? Distributions.normalTwoSidedP(statistic),
            lower: value - margin, upper: value + margin)
    }

    private static func estimates(_ design: Design, _ b: [Double], _ v: Matrix, residualDF: Int?) -> [Estimate] {
        b.indices.map { j in
            let term = design.terms.first { $0.columns.contains(j) }
            let level = term.flatMap { $0.isNumeric ? nil : $0.levels[j - $0.columns.lowerBound] }
            return estimate(id: j, term: term, level: level, value: b[j],
                            standardError: v[j, j].squareRoot(), residualDF: residualDF)
        }
    }

    /// Average marginal effects with delta-method standard errors: the mean slope for a
    /// numeric variable, and for a category the mean change in probability when every
    /// row moves from the reference to that category.
    private static func marginalEffects(_ design: Design, _ link: BinaryLink, _ b: [Double],
                                        _ v: Matrix, _ index: [Double]) -> [Estimate] {
        let n = index.count, x = design.x
        return design.terms.flatMap { term in
            term.columns.map { j in
                var effect = 0.0
                var jacobian = [Double](repeating: 0, count: b.count)
                if term.isNumeric {
                    for i in 0..<n {
                        let density = link.density(index[i]), slope = link.densitySlope(index[i])
                        effect += density * b[j]
                        for k in b.indices { jacobian[k] += slope * x[i, k] * b[j] }
                        jacobian[j] += density
                    }
                } else {
                    for i in 0..<n {
                        let base = index[i] - term.columns.reduce(0) { $0 + x[i, $1] * b[$1] }
                        let moved = base + b[j]
                        effect += link.probability(moved) - link.probability(base)
                        let after = link.density(moved), before = link.density(base)
                        for k in b.indices where !term.columns.contains(k) {
                            jacobian[k] += (after - before) * x[i, k]
                        }
                        jacobian[j] += after
                    }
                }
                let se = quadraticForm(jacobian.map { $0 / Double(n) }, v).squareRoot()
                return estimate(id: j, term: term,
                                level: term.isNumeric ? nil : term.levels[j - term.columns.lowerBound],
                                value: effect / Double(n), standardError: se, residualDF: nil)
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

    /// The chance that a random event row has a higher fitted probability than a random
    /// non-event row, counting ties as half (the Mann–Whitney form).
    private static func areaUnderROC(_ p: [Double], _ y: [Double]) -> Double {
        let order = p.indices.sorted { p[$0] < p[$1] }
        var rankSum = 0.0, i = 0
        while i < order.count {
            var j = i
            while j < order.count, p[order[j]] == p[order[i]] { j += 1 }
            let rank = Double(i + j + 1) / 2
            for k in i..<j where y[order[k]] == 1 { rankSum += rank }
            i = j
        }
        let events = y.reduce(0, +)
        return (rankSum - events * (events + 1) / 2) / (events * (Double(y.count) - events))
    }
}

extension Design {
    /// Categories in which the binary outcome never varies.
    var separatingLevels: [String] {
        terms.filter { !$0.isNumeric }.flatMap { term -> [String] in
            var counts = [[Int]](repeating: [0, 0], count: term.levels.count + 1)
            for i in y.indices {
                let k = term.columns.first { x[i, $0] == 1 }.map { $0 - term.columns.lowerBound + 1 } ?? 0
                counts[k][Int(y[i])] += 1
            }
            return counts.enumerated().filter { $0.element.contains(0) }.map {
                "\(term.name) = \($0.offset == 0 ? term.reference! : term.levels[$0.offset - 1])"
            }
        }
    }
}
