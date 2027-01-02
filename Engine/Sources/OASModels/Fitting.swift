import Foundation
import OASCore
import OASData

extension FittedModel {
    /// Estimates the model, or throws a `ModelError` written for the user. `isCancelled` is asked
    /// often, possibly from several threads; once it returns true this throws `CancellationError`.
    /// `progress` is told how far the fit has come.
    public init(_ spec: ModelSpecification, columns: [DataColumn],
                backend: any LinearAlgebraBackend = LinearAlgebra.defaultBackend,
                method: Optimizer.Method = .newtonRaphson, progress: FitProgress? = nil,
                isCancelled: @escaping @Sendable () -> Bool = { false }) throws {
        // A difference-in-differences is an ordinary model of the same data with a few columns more.
        let chosen = spec, source = columns, plan = try spec.beforeAfter.map { try BeforeAfterPlan($0, spec, columns) }
        let spec = plan?.specification ?? spec, columns = plan?.columns ?? columns
        func compare() throws {
            guard let plan else { return }
            beforeAfter = try BeforeAfterResult(plan, self, source) { check, columns in
                var check = check
                check.skipsVariableTests = true
                return try FittedModel(check, columns: columns, backend: backend, method: method, isCancelled: isCancelled)
            }
        }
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

        specification = chosen
        outcomeName = columns.first { $0.id == spec.outcome }!.name
        self.design = design
        let vifs = try Self.inflationFactors(design, backend: backend)
        let tested = design.tested
        // With clusters, tests of coefficients take the place of comparisons of likelihoods; (266).
        let clusterDF = design.clusterCount.map { $0 - 1 }, unsupported = design.unsupportedColumns
        func clusterTest(_ columns: [Int], _ b: [Double], _ v: Matrix) -> SignificanceTest? {
            unsupported.isDisjoint(with: columns) ? ClusterCovariance.test(columns, b, v, clusters: clusterDF! + 1, backend: backend) : nil
        }
        func diagnostics(_ test: (_ columns: [Int], _ name: String) throws -> SignificanceTest) rethrows -> [VariableDiagnostics] {
            try tested.map { t in
                let products = design.products.filter { $0.first.id == t.id || $0.second.id == t.id }.map(\.name)
                return VariableDiagnostics(id: t.id, name: t.name, test: try test(t.columns, t.name), vif: vifs[t.id], interactions: products.isEmpty ? nil : products)
            }
        }
        // The multinomial model has a set of coefficients for each category but the base.
        let equations = design.equations
        let slopes = (design.x.columns - 1) * equations

        if !spec.isLeastSquares {
            if design.randomParameters != nil { precondition(spec.hasValidDraws, "too few or too many draws") }
            var estimator = Estimator(family: spec.family, design: design,
                                      groupName: columns.first { $0.id == spec.group }?.name ?? "", outcomeName: outcomeName,
                                      backend: backend, method: method, isCancelled: isCancelled,
                                      drawSource: design.randomParameters.map { OASModels.drawSource($0, units: design.unitCount) },
                                      skipsSpreadTests: spec.skipsSpreadTests == true)
            let testCount = spec.skipsVariableTests ? 0 : (slopes == 0 ? 0 : 1) + (design.clusterCount == nil ? tested.count : 0)
            estimator.progress = progress
            progress?.plan([.model: estimator.modelCount, .tests: testCount + (design.second?.terms.count ?? 0),
                            .effects: design.randomParameters == nil || spec.family.isSurvival || spec.family == .linear ? 0 : design.x.columns - 1
                                + (design.second?.terms.filter { t in !design.terms.contains { $0.id == t.id } }.reduce(0) { $0 + $1.columns.count } ?? 0)])
            try estimator.checkErrorWithinUnits()
            var main = estimator
            main.isMain = true
            var result: Estimator.Result
            do { result = try main.fit(design.x) } catch ModelError.didNotConverge where design.randomParameters != nil {
                // Near the top, few draws can be too rough for the climb to come to rest.
                throw ModelError.drawsDidNotConverge(spec.draws)
            }
            progress?.complete(.model)
            if let count = design.clusterCount {
                // (264) and (265)
                result.covariance = ClusterCovariance.matrix(inverse: result.covariance, scores: main.rowScores(result.parameters), clusters: design.clusters,
                                                             count: count, factor: Double(count) / Double(count - 1), backend: backend)
            }
            let v = result.covariance, p = result.parameters
            // Cut-points, or the baseline hazard in Cox, take the place of the constant.
            let first = spec.family.isOrdered || spec.family == .cox ? 1 : 0
            /// The estimates without those of the columns `dropped`, for a model that lacks them.
            func remaining(_ dropped: some Sequence<Int>) -> [Double] {
                let dropped = Set(dropped.map { $0 - first })
                return p.indices.filter { !dropped.contains($0) }.map { p[$0] }
            }
            let all = design.places(of: 1..<design.x.columns)
            let null = slopes == 0 || spec.skipsVariableTests ? result
                : try estimator.fit(Matrix(columns: [design.x.column(0)]), isReduced: true, near: remaining(all), dropped: all)
            if testCount > 0, slopes != 0 { progress?.finish(.tests) }
            /// The number of covariances that go with the random coefficients of these columns.
            func covariances(_ structure: RandomParameterStructure, without columns: some Sequence<Int>) -> Int {
                let kept = structure.without(columns)
                return structure.covariance.entries.count - structure.entries.count - (kept.covariance.entries.count - kept.entries.count)
            }
            /// The same for the random effects of groups.
            func covariances(_ random: RandomStructure, without columns: some Sequence<Int>) -> Int {
                var kept = random
                kept.columns.removeAll(where: Set(columns).contains)
                return random.covariance.entries.count - random.columns.count - (kept.covariance.entries.count - kept.columns.count)
            }
            /// Compares with a model that lacks these columns and their random slopes.
            func test(_ value: Double, without columns: some Collection<Int>) -> SignificanceTest {
                let ratio = 2 * (result.value - value), df = columns.count * equations
                if let structure = design.randomParameters {
                    let columns = design.places(of: columns), removed = structure.entries.filter { columns.contains($0.column) }
                    // Without a lognormal coefficient m is infinite and σ has no meaning, so the usual results do not apply.
                    if removed.contains(where: \.distribution.isLognormal) { return SignificanceTest(unknownLikelihoodRatio: ratio, df: df + removed.count) }
                    return SignificanceTest(likelihoodRatio: ratio, others: df + covariances(structure, without: columns), effects: removed.count)
                }
                guard let random = design.random else { return SignificanceTest(likelihoodRatio: ratio, df: df) }
                var kept = random
                kept.columns.removeAll(where: design.places(of: columns).contains)
                let effects = random.columns.count - kept.columns.count
                let covariances = random.covariance.entries.count - kept.covariance.entries.count - effects
                return SignificanceTest(likelihoodRatio: ratio, others: df + covariances, effects: effects)
            }

            parameters = p
            covariance = v
            let ordinary = Self.estimates(design, spec.family, p, v, residualDF: clusterDF), structure = design.randomParameters
            coefficients = structure.map { estimator.estimates($0, result, ordinary: ordinary) } ?? ordinary
            let groupAverages = design.random?.width == nil ? nil : GroupAverages(design, p, isProbit: spec.family == .multinomialProbit)
            let averages = structure.map { DrawAverages(design, spec.family, $0, p, estimator.drawSource!) }
            self.averages = averages
            let random = structure.map { estimator.randomParameters($0, result).coefficients } ?? []
            randomCoefficients = random
            var warnings = structure.map { estimator.warnings($0, result, random) } ?? []
            if design.random?.isByPart == true || spec.family.isCMP, result.hasSeveralPeaks { warnings.append(.severalMaxima) }
            if let name = averages?.endlessVariable { warnings.append(.noExpectedCount(name)) }
            self.warnings = warnings
            assumption = AssumptionTest(design, spec, p, backend: backend)
            extraParameters = estimator.extraParameters(result)
            logLikelihood = result.value
            nullLogLikelihood = null.value
            parameterCount = p.count
            iterations = result.iterations
            overallTest = slopes == 0 ? nil : design.clusterCount != nil ? clusterTest(Array(1..<design.x.columns), p, v)
                : test(null.value, without: 1..<(design.x.columns))
            // Models whose rows are not computed in parallel have their tests done side by side.
            let cost = spec.family.computesRowsInParallel || spec.effects != .none && spec.family != .cox ? 0 : design.x.rows * design.x.columns
            let reduced = Parallel.map(design.clusterCount == nil ? tested.count : 0, cost: cost) { k in
                let dropped = design.places(of: tested[k].columns)
                defer { if testCount > 0 { progress?.finish(.tests) } }
                return Swift.Result { try spec.skipsVariableTests ? result.value : estimator.fit(design.matrix(without: tested[k].columns), isReduced: true, near: remaining(dropped),
                                                        dropped: dropped).value }
            }
            var results = reduced.makeIterator()
            self.diagnostics = try diagnostics { columns, _ in design.clusterCount != nil ? clusterTest(columns, p, v) ?? .unavailable(df: columns.count) : test(try results.next()!.get(), without: columns) }
            extraTest = design.clusterCount == nil ? try estimator.extraTest(result) : nil
            secondCoefficients = design.second.map { second in
                (0..<second.x.columns).map { j in
                    let k = design.x.columns + j
                    return Self.estimate(id: k, term: second.terms.first { $0.columns.contains(j) }, column: j,
                                         value: p[k], standardError: v[k, k].squareRoot(), residualDF: nil)
                }
            } ?? []
            secondDiagnostics = try design.second?.terms.map { term in
                defer { progress?.finish(.tests) }
                let places = term.columns.map { $0 + design.x.columns }
                let reduced = try estimator.fit(design.x, second: Design.matrix(design.second!.x, without: term.columns), isReduced: true,
                                                near: remaining(places), dropped: places)
                let ratio = 2 * (result.value - reduced.value), effects = design.random?.columns.count(where: places.contains) ?? 0
                return VariableDiagnostics(id: term.id, name: term.name, test: effects == 0 ? SignificanceTest(likelihoodRatio: ratio, df: term.columns.count)
                    : SignificanceTest(likelihoodRatio: ratio, others: term.columns.count + covariances(design.random!, without: places), effects: effects), vif: nil)
            } ?? []
            let index = spec.family.isCount ? estimator.index(p) : []
            let secondIndex: [Double] = if let z = design.second?.x {
                (0..<z.rows).map { i in (0..<z.columns).reduce(0) { $0 + z[i, $1] * p[design.x.columns + $1] } }
            } else if spec.family == .cmp { index.map { _ in p[design.x.columns] } } else { [] }
            countIndex = (index, secondIndex)
            let byPart = InflatedMean.Spread(design, p)
            let rowsByPart = spec.family.isZeroInflated ? design.y.indices.map { byPart.row(design, $0) } : []
            extraZeroShare = spec.family.isZeroInflated ? Parallel.map(rowsByPart.count, cost: 1000) { byPart.extraZero(secondIndex[$0], rowsByPart[$0]) }.reduce(0, +) / n : nil
            var zeroSlopes: [RandomSlope] = [], zeroTests: [DataColumn.ID: SignificanceTest] = [:]
            var effects: [GroupEffect] = []
            var ranking: [Double]?
            var ownSlopes: [RandomSlope] = [], ownTests: [DataColumn.ID: SignificanceTest] = [:]
            // With random effects, results are averages over the groups.
            let spread = design.random.map { RandomSpread($0, p) }
            var zeroEffects: [GroupEffect] = [], ownInterceptTests: [ExtraParameter.Kind: SignificanceTest] = [:]
            var deviations: [Double] = [], ownEffects: [CategoryEffect] = []
            // Effects of a linear model have the units of the outcome, so their size is judged by its error.
            let residual = extraParameters.first { $0.kind == .residualDeviation }?.value ?? 1
            if let random = design.random, random.width != nil {
                ownEffects = estimator.categoryEffects(random, result)
            } else if let random = design.random, random.isByPart {
                let start = random.zeroStart!
                for (k, group) in estimator.randomEffects(random, p).enumerated() {
                    let place = random.columns[k], isInZeros = random.isInZeros(place)
                    if place == 0 || place == start {
                        if isInZeros { zeroEffects = group } else { effects = group }
                        let isAlone = random.columns.count { random.isInZeros($0) == isInZeros } == 1
                        if isAlone, random.columns.count > 1, let value = result.valuesByEffects[Set(random.columns).subtracting([place])] {
                            ownInterceptTests[isInZeros ? .extraZeroDeviation : .groupDeviation] = SignificanceTest(boundaryLikelihoodRatio: 2 * (result.value - value))
                        }
                        continue
                    }
                    let mean = p[place], column = design.column(ofPlace: place), deviation = spread!.deviation(k).value
                    let slope = RandomSlope(id: place, name: design.effectName(place), mean: mean, deviation: deviation,
                                            size: deviation * (column.reduce(0) { $0 + $1 * $1 } / n).squareRoot(),
                                            groups: group.map { GroupEffect(name: $0.name, rows: $0.rows, value: mean + $0.value) })
                    if isInZeros { zeroSlopes.append(slope) } else { ownSlopes.append(slope) }
                }
                func tests(_ terms: [Design.Term], from start: Int) -> [DataColumn.ID: SignificanceTest] {
                    var tests: [DataColumn.ID: SignificanceTest] = [:]
                    for term in terms {
                        let places = Set(term.columns.map { $0 + start }), removed = places.intersection(random.columns).count
                        guard removed > 0, let value = result.valuesByEffects[Set(random.columns).subtracting(places)] else { continue }
                        tests[term.id] = SignificanceTest(likelihoodRatio: 2 * (result.value - value), others: covariances(random, without: places), effects: removed)
                    }
                    return tests
                }
                ownTests = tests(design.terms, from: 0)
                zeroTests = tests(design.second!.terms, from: start)
            } else if let spread, let random = design.random {
                deviations = (0..<design.x.rows).map { i in spread.row { design.x[i, $0] }.deviation }
                // With a random intercept alone the average rises with the index, so it ranks the rows in the same way.
                if spec.family.isBinary, random.isIntercept { ranking = estimator.index(p).map(BinaryLink(spec.family)!.probability) }
                for (k, group) in estimator.randomEffects(random, p).enumerated() {
                    let j = random.columns[k]
                    guard j > 0 else { effects = group; continue }
                    let mean = p[j - first], column = design.x.column(j)
                    ownSlopes.append(RandomSlope(
                        id: j, name: design.label(j), mean: mean, deviation: spread.deviation(k).value,
                        size: spread.deviation(k).value / residual * (column.reduce(0) { $0 + $1 * $1 } / n).squareRoot(),
                        groups: group.map { GroupEffect(name: $0.name, rows: $0.rows, value: mean + $0.value) }))
                }
                for term in design.terms where term.columns.contains(where: random.columns.contains) {
                    var kept = random
                    kept.columns.removeAll(where: term.columns.contains)
                    guard let value = result.valuesByEffects[Set(kept.columns)] else { continue }
                    let removed = random.columns.count - kept.columns.count
                    ownTests[term.id] = SignificanceTest(
                        likelihoodRatio: 2 * (result.value - value),
                        others: random.covariance.entries.count - kept.covariance.entries.count - removed, effects: removed)
                }
            }
            var constantTest: SignificanceTest?
            if let structure {
                for (k, columns) in estimator.coefficientsByTerm.enumerated() {
                    let removed = structure.columns.intersection(columns).count
                    guard removed > 0, let value = result.valuesByEffects[structure.columns.subtracting(columns)] else { continue }
                    let test = SignificanceTest(likelihoodRatio: 2 * (result.value - value), others: covariances(structure, without: columns), effects: removed)
                    if k == design.terms.count { constantTest = test } else { ownTests[design.terms[k].id] = test }
                }
            }
            randomConstantTest = constantTest
            correlationTest = result.independentValue.map {
                SignificanceTest(likelihoodRatio: 2 * (result.value - $0), df: structure.map { $0.covariance.entries.count - $0.entries.count }
                    ?? design.random!.covariance.entries.count - design.random!.columns.count)
            }
            randomSlopes = ownSlopes
            (zeroRandomSlopes, zeroSlopeTests) = (zeroSlopes, zeroTests)
            categoryEffects = ownEffects
            slopeTests = ownTests
            rowDeviations = deviations
            if spec.family == .mixed {
                if let random = design.random {
                    let own = estimator.randomEffects(random, p), index = estimator.index(p)
                    fitted = index.indices.map { i in
                        random.columns.indices.reduce(index[i]) { $0 + design.x[i, random.columns[$1]] * own[$1][design.groups[i]].value }
                    }
                } else { (fitted, effects) = estimator.groupFit(p) }
                marginalEffects = []
                categoryProbabilities = []
                shareCorrect = nil
            } else if spec.family.isZeroInflated, averages == nil {
                fitted = Parallel.map(index.count, cost: 1000) { InflatedMean(index[$0], secondIndex[$0], rowsByPart[$0]).value }
                marginalEffects = Self.inflatedMarginalEffects(design, p, v, (index, secondIndex))
                categoryProbabilities = []
                shareCorrect = nil
            } else if let averages, spec.family == .linear {
                fitted = averages.linearFitted(design)
                marginalEffects = []
                categoryProbabilities = []
                shareCorrect = nil
            } else if let averages, !spec.family.isSurvival {
                let values = averages.fitted(design)
                fitted = spec.family.isCategorical || averages.endlessVariable != nil ? [] : values[0]
                categoryProbabilities = spec.family.isCategorical ? values : []
                marginalEffects = try averages.marginalEffects(design, v, progress, isCancelled: isCancelled)
                shareCorrect = spec.family.isCategorical ? Double(design.y.indices.count { i in
                    values.allSatisfy { $0[i] <= values[Int(design.y[i])][i] }
                }) / n : nil
            } else if let groupAverages {
                let values = groupAverages.fitted(design)
                fitted = []
                marginalEffects = try groupAverages.marginalEffects(design, v, isCancelled: isCancelled)
                categoryProbabilities = values
                shareCorrect = Double(design.y.indices.count { i in
                    values.allSatisfy { $0[i] <= values[Int(design.y[i])][i] }
                }) / n
            } else if let response = SingleResponse(spec.family) {
                let index = estimator.index(p)
                if let spread {
                    fitted = Parallel.map(index.count, cost: 1000) { SingleResponse(spec.family, sigma: deviations[$0])!.mean(index[$0]) }
                    marginalEffects = Self.marginalEffects(design, spec.family, spread, p, v, index)
                } else {
                    fitted = index.map(response.mean)
                    marginalEffects = Self.marginalEffects(design, response, p, v, index, residualDF: clusterDF, without: Set([spec.comparisonGroup].compactMap { $0 }).union(design.comparisonParts))
                }
                categoryProbabilities = []
                shareCorrect = nil
            } else if spec.family.isSurvival {
                fitted = []
                marginalEffects = []
                categoryProbabilities = []
                shareCorrect = nil
            } else {
                let response = CategoryResponse(spec.family, design, p)
                let probabilities = response.probabilities(design.x, p)
                fitted = []
                marginalEffects = Self.marginalEffects(design, response, p, v)
                categoryProbabilities = probabilities
                shareCorrect = Double(design.y.indices.count { i in
                    let observed = probabilities[Int(design.y[i])][i]
                    return probabilities.allSatisfy { $0[i] <= observed }
                }) / n
            }
            if let test = try estimator.dispersionTest(result) { ownInterceptTests[.cmpDispersion] = test }
            groupEffects = effects
            zeroGroupEffects = zeroEffects
            interceptTests = ownInterceptTests
            survival = design.events.map { SurvivalCurves(design, spec.family, p, events: $0, deviations: deviations, averages: averages,
                                                               groupIndex: spec.family == .cox && !effects.isEmpty ? design.groups.map { g in effects[g].value } : []) }
            rSquared = nil
            adjustedRSquared = nil
            residualStandardError = extraParameters.first { $0.kind == .residualDeviation || $0.kind == .errorDeviation }?.value
            areaUnderROC = spec.family.isBinary ? Self.areaUnderROC(ranking ?? fitted, design.y) : nil
            pearsonDispersion = spec.family == .poisson && spread == nil && averages == nil
                ? zip(design.y, fitted).reduce(0) { $0 + ($1.0 - $1.1) * ($1.0 - $1.1) / $1.1 }
                    / Double(design.y.count - design.x.columns) : nil
            try compare()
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
        covariance = design.clusterCount.map { count in
            let errors = zip(design.y, fitted).map(-), k = design.x.columns
            return ClusterCovariance.matrix(inverse: inverse, scores: Matrix(columns: (0..<k).map { j in errors.enumerated().map { design.x[$0, j] * $1 } }),
                                            clusters: design.clusters, count: count, factor: Double(count) / Double(count - 1) * (n - 1) / (n - Double(k - design.nestedColumns(spec.unitEffects))), backend: backend)
        } ?? Matrix(rows: inverse.rows, columns: inverse.columns, columnMajor: inverse.storage.map { $0 * variance })
        parameters = ols.coefficients
        coefficients = Self.estimates(design, .linear, ols.coefficients, covariance, residualDF: clusterDF ?? df)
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
        zeroGroupEffects = []
        interceptTests = [:]
        randomSlopes = []
        (zeroRandomSlopes, zeroSlopeTests) = ([], [:])
        categoryEffects = []
        correlationTest = nil
        randomCoefficients = []
        randomConstantTest = nil
        warnings = []
        averages = nil
        assumption = nil
        slopeTests = [:]
        rowDeviations = []
        categoryProbabilities = []
        logLikelihood = normalLogLikelihood(rss)
        nullLogLikelihood = normalLogLikelihood(total)
        parameterCount = design.x.columns + 1
        iterations = 0
        self.fitted = fitted
        let (b, v) = (ols.coefficients, covariance)
        overallTest = slopes == 0 ? nil : design.clusterCount != nil ? clusterTest(Array(1..<design.x.columns), b, v)
            : SignificanceTest(f: (total - rss) / Double(slopes) / variance, df: slopes, residualDF: df)
        self.diagnostics = try diagnostics { columns, name in
            if design.clusterCount != nil { return clusterTest(columns, b, v) ?? .unavailable(df: columns.count) }
            let x = design.matrix(without: columns)
            guard case .solved(let reduced) = try LinearAlgebra.leastSquares(x: x, y: design.y, backend: backend)
            else { throw ModelError.collinear([name]) }
            let q = columns.count
            return SignificanceTest(f: (residualSum(x, reduced.coefficients).0 - rss) / Double(q) / variance,
                                    df: q, residualDF: df)
        }
        // Without products the average effects are the coefficients.
        marginalEffects = design.products.isEmpty ? [] : Self.marginalEffects(design, .identity, ols.coefficients, covariance, fitted, residualDF: clusterDF ?? df)
        rSquared = 1 - rss / total
        adjustedRSquared = 1 - variance / (total / (n - 1))
        residualStandardError = variance.squareRoot()
        areaUnderROC = nil
        try compare()
    }

    // MARK: Parts

    /// `column` is the design matrix column; `residualDF` selects the t distribution, nil means normal.
    static func estimate(id: Int, category: String? = nil, term: Design.Term?, product: Design.Product? = nil, column: Int, value: Double,
                         standardError: Double, residualDF: Int?) -> Estimate {
        let statistic = value / standardError
        let margin = standardError * (residualDF.map {
            Distributions.studentTwoSidedQuantile(0.05, df: Double($0))
        } ?? Distributions.normalQuantile(0.975))
        return Estimate(
            id: id, category: category, variable: term?.name ?? product?.name ?? "Constant", isConstant: term == nil && product == nil,
            level: term.flatMap { $0.isNumeric ? nil : $0.levels[column - $0.columns.lowerBound] } ?? product?.level(of: column),
            reference: term?.reference ?? product?.reference, value: value, standardError: standardError, statistic: statistic,
            pValue: residualDF.map { Distributions.studentTwoSidedP(statistic, df: Double($0)) }
                ?? Distributions.normalTwoSidedP(statistic),
            lower: value - margin, upper: value + margin, isInteraction: product == nil ? nil : true)
    }

    private static func estimates(_ design: Design, _ family: ModelFamily, _ b: [Double], _ v: Matrix,
                                  residualDF: Int?) -> [Estimate] {
        let p = design.x.columns, unsupported = design.unsupportedColumns
        // Cut-points, or the baseline hazard in Cox, take the place of the constant.
        let first = family.isOrdered || family == .cox ? 1 : 0
        let equations: [String?] = family.isMultinomial ? Array(design.categories.dropFirst()) : [nil]
        return equations.enumerated().flatMap { e, category in
            (first..<p).map { j in
                let k = e * p + j - first
                return estimate(id: k, category: category, term: design.terms.first { $0.columns.contains(j) },
                                product: design.products.first { $0.columns.contains(j) }, column: j, value: b[k], standardError: unsupported.contains(j) ? .nan : v[k, k].squareRoot(), residualDF: residualDF)
            }
        }
    }

    /// Generalised variance inflation: det(R₁)·det(R₂)/det(R) for the correlation
    /// matrix R of the design (Fox & Monette, 1992), raised to 1/df.
    private static func inflationFactors(_ design: Design, backend: any LinearAlgebraBackend) throws -> [Int: Double] {
        // By construction a product overlaps with its variables, so these have no factor.
        let terms = design.terms.filter { !design.hasInteraction($0.id) }
        guard design.terms.count > 1, !terms.isEmpty else { return [:] }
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
        for term in terms {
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
