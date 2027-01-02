import Foundation
import OASCore
import OASData

public struct Estimate: Sendable, Codable, Identifiable {
    public let id: Int
    /// The outcome category this belongs to, in models with several.
    public let category: String?
    public let variable: String
    public let isConstant: Bool
    /// Set for a category's coefficient, with the category it is compared to.
    public let level: String?
    public let reference: String?
    public let value: Double
    public let standardError: Double
    /// t for linear regression, z otherwise.
    public let statistic: Double
    public let pValue: Double
    /// 95% confidence limits.
    public let lower: Double
    public let upper: Double
    /// Belongs to the product of two variables; missing for all others.
    public var isInteraction: Bool?
}

public struct SignificanceTest: Sendable, Codable {
    public enum Kind: Sendable, Codable { case f, likelihoodRatio }
    public let kind: Kind
    public let statistic: Double
    public let df: Int
    /// Denominator degrees of freedom of an F test.
    public let residualDF: Int?
    public let pValue: Double
    /// What the statistic is compared with. Variances cannot be negative, which changes the usual distribution.
    public enum Reference: Sendable, Codable {
        case usual
        /// Half of the probability of `df` degrees of freedom and half of one fewer (Stram & Lee, 1994).
        case mixture
        /// The p-value is the largest possible one (Shapiro, 1988).
        case upperBound
        /// Not known, so there is no p-value.
        case unknown
    }
    public var reference = Reference.usual

    /// For models that differ by some coefficients and by random effects. `others` is the number of parameters
    /// removed besides the variances of `effects` random effects. Docs/Maths.md, section 3, *Tests*.
    init(likelihoodRatio statistic: Double, others: Int, effects: Int) {
        kind = .likelihoodRatio
        self.statistic = max(0, statistic)
        df = others + effects
        residualDF = nil
        func p(_ df: Int) -> Double { df == 0 ? 0 : Distributions.chiSquaredUpperP(statistic, df: Double(df)) }
        switch effects {
        case 0: reference = .usual
        case 1: reference = .mixture
        default: reference = .upperBound
        }
        pValue = statistic <= 0 ? 1 : effects == 1 ? (p(df) + p(df - 1)) / 2 : p(df)
    }

    /// A statistic whose distribution is not known.
    init(unknownLikelihoodRatio statistic: Double, df: Int) {
        kind = .likelihoodRatio
        self.statistic = max(0, statistic)
        self.df = df
        residualDF = nil
        pValue = .nan
        reference = .unknown
    }

    /// For a variance that cannot be negative, tested against zero. Half of the chi-squared
    /// probability applies because zero is on the boundary (Self & Liang, 1987).
    init(boundaryLikelihoodRatio statistic: Double) {
        kind = .likelihoodRatio
        self.statistic = max(0, statistic)
        df = 1
        residualDF = nil
        pValue = statistic > 0 ? Distributions.chiSquaredUpperP(statistic, df: 1) / 2 : 1
    }

    /// For a test that the number of clusters does not allow.
    static func unavailable(df: Int) -> SignificanceTest { SignificanceTest(unavailable: df) }
    private init(unavailable df: Int) {
        kind = .f
        statistic = .nan
        self.df = df
        residualDF = nil
        pValue = .nan
        reference = .unknown
    }

    init(f: Double, df: Int, residualDF: Int) {
        kind = .f
        statistic = f
        self.df = df
        self.residualDF = residualDF
        pValue = Distributions.fUpperP(f, df1: Double(df), df2: Double(residualDF))
    }

    init(likelihoodRatio: Double, df: Int) {
        kind = .likelihoodRatio
        statistic = max(0, likelihoodRatio)
        self.df = df
        residualDF = nil
        pValue = Distributions.chiSquaredUpperP(statistic, df: Double(df))
    }
}

/// What the whole variable adds, given the others.
public struct VariableDiagnostics: Sendable, Codable, Identifiable {
    public let id: DataColumn.ID
    public let name: String
    /// Compares the model with and without this variable.
    public let test: SignificanceTest
    /// Variance inflation factor. For a variable with several coefficients this is
    /// GVIF^(1/df) (Fox & Monette, 1992), which reads on the same scale. Nil when
    /// there is only one explanatory variable, and for interactions and their variables, where it is high by construction.
    public let vif: Double?
    /// The interactions that are tested together with the variable, by name. Missing if it is in none.
    public var interactions: [String]?
    /// With clusters there may be too few of them for the test, which is then missing its values.
    public var isAvailable: Bool { test.statistic.isFinite }
}

public struct Prediction: Sendable {
    /// The expected outcome or count, or the event probability. For accelerated time models it is the median
    /// duration. For Cox it is the hazard relative to a row with average numbers and
    /// reference categories.
    public let value: Double
    /// 95% confidence limits for `value`.
    public let lower: Double
    public let upper: Double
    /// 95% limits for one new observation; linear regression only.
    public let observation: ClosedRange<Double>?
    /// One probability per outcome category, for models with several.
    public var categories: [CategoryProbability] = []

    public struct CategoryProbability: Sendable, Identifiable {
        public let category: String
        public let value: Double
        /// 95% confidence limits by the delta method. They can pass 0 or 1 slightly.
        public let lower: Double
        public let upper: Double
        public var id: String { category }
    }
}

/// An estimated quantity other than a coefficient, such as the overdispersion.
public struct ExtraParameter: Sendable, Codable, Identifiable {
    public enum Kind: Hashable, Sendable, Codable {
        /// The boundary between two neighbouring categories of an ordered outcome.
        case cutpoint(below: String, above: String)
        /// α in Var(y) = μ + αμ².
        case overdispersion
        /// ν of the Conway–Maxwell–Poisson distribution: 1 is Poisson, and above 1 the
        /// counts vary less than that.
        case cmpDispersion
        /// p in the Weibull hazard, which rises with time if p > 1 and falls if p < 1.
        case weibullShape
        /// σ in the log-normal and log-logistic models. The hazard of the log-logistic rises and
        /// then falls if σ < 1.
        case durationScale
        /// Standard deviation of the group effects, and of the rows within a group.
        case groupDeviation, residualDeviation
        /// Linear regression with random parameters.
        case errorDeviation
        /// Zero-inflated models: standard deviation of the group effects on the logit of the chance of an extra zero.
        case extraZeroDeviation
        /// Standard deviation between groups of the effect of a variable or category.
        case slopeDeviation(String)
        /// Correlation of two random effects of a group. An empty name stands for the intercept.
        case correlation(String, String)
        /// The same two in the extra-zero part of a zero-inflated model.
        case extraZeroSlopeDeviation(String), extraZeroCorrelation(String, String)
        /// Standard deviation of a coefficient between rows or panel units.
        case coefficientDeviation(String)
        /// Mean and standard deviation of the logarithm of a lognormal coefficient, without its sign.
        case logMean(String), logDeviation(String)
        /// Correlation of two random coefficients, and of their logarithms where they are lognormal.
        case coefficientCorrelation(String, String), logCorrelation(String, String)
    }
    public let kind: Kind
    public let value: Double
    public let standardError: Double
    /// 95% confidence limits. Those of positive quantities are set on the log scale.
    public let lower: Double
    public let upper: Double

    public var id: Kind { kind }

    init(_ kind: Kind, value: Double, standardError: Double) {
        let margin = Distributions.normalQuantile(0.975) * standardError
        self.kind = kind
        self.value = value
        self.standardError = standardError
        lower = value - margin
        upper = value + margin
    }

    /// A correlation, with limits on the scale of its inverse hyperbolic tangent.
    init(_ kind: Kind, correlation r: Double, standardError: Double) {
        let margin = Distributions.normalQuantile(0.975) * standardError / (1 - r * r)
        self.kind = kind
        value = r
        self.standardError = standardError
        lower = tanh(atanh(r) - margin)
        upper = tanh(atanh(r) + margin)
    }

    /// A positive quantity exp(log), given the standard error of its logarithm.
    init(_ kind: Kind, log value: Double, standardError: Double, residualDF: Int? = nil) {
        let margin = (residualDF.map { Distributions.studentTwoSidedQuantile(0.05, df: Double($0)) } ?? Distributions.normalQuantile(0.975)) * standardError
        self.kind = kind
        self.value = exp(value)
        self.standardError = exp(value) * standardError
        lower = exp(value - margin)
        upper = exp(value + margin)
    }
}

public struct GroupEffect: Sendable, Codable, Identifiable {
    public let name: String
    public let rows: Int
    public let value: Double
    public var id: String { name }
}

/// The effect of a variable, or of one of its categories, that differs between groups.
public struct RandomSlope: Sendable, Codable, Identifiable {
    /// The column of the design matrix.
    public let id: Int
    /// The variable, with its category if it has any.
    public let name: String
    /// The average effect over the groups, its standard deviation between them, and how far that spreads the
    /// index of a typical row; in a linear model, compared with the error within groups.
    public let mean: Double, deviation: Double, size: Double
    /// The share of all groups in which the effect is above zero, under the model's normal distribution.
    public var sharePositive: Double { Distributions.normalCDF(mean / deviation) }
    /// Each group's own effect given its data: the average plus the expected random part.
    public let groups: [GroupEffect]
}

/// An intercept or an effect of a multinomial model that differs between groups, for one outcome category against the base.
public struct CategoryEffect: Sendable, Codable, Identifiable {
    /// The coefficient it belongs to, counted as `FittedModel.coefficients`.
    public let id: Int
    public let category: String
    /// The variable, with its category if it has any. Nil for the intercept.
    public let variable: String?
    /// "bus: intercept", as in `extraParameters`.
    public let name: String
    /// As in `RandomSlope`.
    public let mean: Double, deviation: Double, size: Double
    public var sharePositive: Double { Distributions.normalCDF(mean / deviation) }
    /// For an intercept how far each group lies from the average, and for a variable each group's own effect.
    public let groups: [GroupEffect]
    /// Whether it differs between groups at all.
    public let test: SignificanceTest?
    /// For an intercept without random slopes of the same category; Docs/Maths.md, (135).
    public let intraclass: Share?

    public struct Share: Sendable, Codable {
        public let value: Double, lower: Double, upper: Double
    }
}

public struct FittedModel: Sendable {
    public let specification: ModelSpecification
    public let outcomeName: String
    public let design: Design
    public let coefficients: [Estimate]
    /// What a difference-in-differences says about the intervention.
    public internal(set) var beforeAfter: BeforeAfterResult?
    /// Coefficients of the second part, for models that have one: on the logit of the chance
    /// of an extra zero, or on log ν in the heterogeneous CMP model.
    public let secondCoefficients: [Estimate]
    public let extraParameters: [ExtraParameter]
    /// Every estimated parameter: the coefficients, then any others on the scale used
    /// for estimation (a logarithm for positive quantities).
    let parameters: [Double]
    /// Covariance of `parameters`.
    public let covariance: Matrix

    public let logLikelihood: Double
    /// Log-likelihood of the model with only a constant.
    public let nullLogLikelihood: Double
    /// Parameters counted in AIC and BIC. Linear regression includes the error
    /// variance, as R does; statsmodels leaves it out.
    public let parameterCount: Int
    /// Tests all explanatory variables together; nil without any.
    public let overallTest: SignificanceTest?
    public let diagnostics: [VariableDiagnostics]
    /// The same for the variables of the second part.
    public let secondDiagnostics: [VariableDiagnostics]
    /// Compares the model with the simpler one it extends, such as negative binomial with Poisson.
    public let extraTest: SignificanceTest?
    /// Average marginal effects on the event probability or the expected count.
    public let marginalEffects: [Estimate]

    /// Linear regression, except that the mixed-effects model also has a residual error.
    public let rSquared: Double?
    public let adjustedRSquared: Double?
    public let residualStandardError: Double?
    /// Binary models only.
    public let areaUnderROC: Double?
    /// Poisson only: Pearson χ² per residual degree of freedom. Well above 1 means the
    /// counts vary more than the model allows.
    public let pearsonDispersion: Double?

    /// Share of rows whose most likely category is the one observed; models with several
    /// outcome categories only.
    public let shareCorrect: Double?
    /// Zero-inflated models: the average fitted chance of an extra zero.
    public let extraZeroShare: Double?
    /// Fitted probability of each category, one array per category.
    public let categoryProbabilities: [[Double]]

    /// Models with a random intercept: how far each group's intercept lies from the average, shrunk towards zero:
    /// the expected effect given the data. In a linear model it is the best linear unbiased prediction.
    public let groupEffects: [GroupEffect]
    /// The same for the extra zeros of a zero-inflated model, on the logit scale.
    public let zeroGroupEffects: [GroupEffect]
    /// Zero-inflated models with two or more random effects: whether an intercept that is the only effect of its part differs between groups at all.
    public let interceptTests: [ExtraParameter.Kind: SignificanceTest]
    /// Models with random slopes: one for each variable or category.
    public let randomSlopes: [RandomSlope]
    /// The same for the extra zeros of a zero-inflated model, on the logit scale, and whether each differs between groups.
    public let zeroRandomSlopes: [RandomSlope], zeroSlopeTests: [DataColumn.ID: SignificanceTest]
    /// The multinomial model with random effects of groups, in place of the group effects and random slopes.
    public let categoryEffects: [CategoryEffect]
    /// Whether the effect of each variable with a random slope differs between groups, by column id.
    public let slopeTests: [DataColumn.ID: SignificanceTest]
    /// Survival models: the share still ongoing over time, as observed and as fitted.
    public let survival: SurvivalCurves?

    /// Fitted values (including the group effects), event probabilities or expected counts, in the order of `design.rows`.
    /// Empty for models with several outcome categories and for survival models.
    public let fitted: [Double]
    /// Count models: the main index of each row with its exposure, and that of the second part.
    let countIndex: (first: [Double], second: [Double])
    /// Models with random effects: the standard deviation of each row's index between groups.
    let rowDeviations: [Double]
    public let iterations: Int
    /// Models with random parameters.
    public let randomCoefficients: [RandomCoefficient]
    /// Whether the constant differs between rows. The tests of the variables are in `slopeTests`.
    public let randomConstantTest: SignificanceTest?
    /// Whether the random coefficients are correlated at all, for models that allow it.
    public let correlationTest: SignificanceTest?
    public let warnings: [RandomParameterWarning]
    let averages: DrawAverages?
    /// For Cox and the ordered models without random effects.
    public let assumption: AssumptionTest?

    public var family: ModelFamily { specification.family }
    public var observations: Int { design.y.count }
    public var residualDF: Int { observations - design.x.columns }
    /// Degrees of freedom of t for the limits and tests of a coefficient, or nil for the normal distribution: clusters minus 1, or those of
    /// the residuals in linear regression.
    public var inferenceDF: Int? { design.clusterCount.map { $0 - 1 } ?? (specification.isLeastSquares ? residualDF : nil) }
    public var aic: Double { -2 * logLikelihood + 2 * Double(parameterCount) }
    public var bic: Double { -2 * logLikelihood + Double(parameterCount) * log(Double(observations)) }
    /// McFadden's pseudo R².
    public var pseudoRSquared: Double? { specification.isLeastSquares || specification.usesGroups || averages != nil || family.hasSecondPart ? nil : 1 - logLikelihood / nullLogLikelihood }

    /// Models with a random intercept: the share of the unexplained variance that lies between groups.
    /// For binary and ordered outcomes it refers to the unobserved variable behind the outcome, and for
    /// durations to their logarithm. Counts have no single value, because their variance depends on the mean.
    public var intraclassCorrelation: Double? {
        if specification.effects == .mixed { return latentCorrelation?.value }  // Nil with random slopes, where it varies.
        guard family == .mixed, design.random == nil else { return nil }
        let between = extraParameters[0].value, within = extraParameters[1].value
        return between * between / (between * between + within * within)
    }

    /// 95% confidence limits of the above; not for linear models.
    public var intraclassLimits: (lower: Double, upper: Double)? {
        guard specification.effects == .mixed, let r = latentCorrelation else { return nil }
        return (r.lower, r.upper)
    }

    /// The limits are set on the logit scale, 2 log σ + 2 log p − log Var(W); Docs/Maths.md, (16) and (42).
    private var latentCorrelation: (value: Double, lower: Double, upper: Double)? {
        guard design.random?.isIntercept == true else { return nil }
        let duration = DurationDistribution(family)
        let within: Double
        if let link = BinaryLink(family) { within = link == .logit ? Double.pi * .pi / 3 : 1 }
        else if let duration { within = duration.variance }
        else { return nil }
        // log p, where the model has it, comes just before log σ.
        let used = duration?.hasShape == true ? 2 : 1, last = parameters.count
        let middle = 2 * parameters.suffix(used).reduce(0, +) - log(within)
        var variance = 0.0
        for i in (last - used)..<last { for j in (last - used)..<last { variance += 4 * covariance[i, j] } }
        let margin = Distributions.normalQuantile(0.975) * variance.squareRoot()
        func share(_ logit: Double) -> Double { 1 / (1 + exp(-logit)) }
        return (share(middle), share(middle - margin), share(middle + margin))
    }

    /// Count models: the average fitted probability of each count from 0 to `largest`.
    public func countShares(upTo largest: Int) -> [Double] {
        guard family.isCount else { return [] }
        if let averages { return averages.countShares(design, upTo: largest) }
        let first = countIndex.first, second = countIndex.second, n = Double(first.count)
        if family.isCMP {
            if let widest = rowDeviations.max() {
                // Averaged over the groups too; Docs/Maths.md, section 14.
                return averageOverGroups(step: 1 / (max(0.1, widest) * Double(largest + 1).squareRoot())) { v in
                    let rows = Parallel.map(first.count, cost: CMPRows.cost) { i -> [Double] in
                        let nu = exp(second[i]), table = CMPTable(nu: nu)
                        guard let root = table.root(mean: exp(first[i] + rowDeviations[i] * v)) else { return [Double](repeating: 0, count: largest + 1) }
                        return (0...largest).map { exp(Double($0) * root.tau - root.logTotal - nu * CMPTable.logFactorial(Double($0))) }
                    }
                    var shares = [Double](repeating: 0, count: largest + 1)
                    for row in rows { for count in 0...largest { shares[count] += row[count] / n } }
                    return shares
                }
            }
            // Solving for λ is the slow part, so it is done once per row.
            var shares = [Double](repeating: 0, count: largest + 1)
            let rows = Parallel.map(first.count, cost: CMPRows.cost) { i in
                let row = CMPDistribution(mean: exp(first[i]), nu: exp(second[i]))
                return (0...largest).map { count in row.map { exp($0.logProbability(Double(count))) } ?? 0 }
            }
            for row in rows { for count in 0...largest { shares[count] += row[count] / n } }
            return shares
        }
        if design.random?.isByPart == true {
            let spread = InflatedMean.Spread(design, parameters), y = (0...largest).map(Double.init), rows = first.indices.map { spread.row(design, $0) }
            let zeros = Parallel.map(rows.count, cost: 1000) { spread.extraZero(second[$0], rows[$0]) }, deviations = rows.map { $0.counts?.deviation ?? 0 }
            let widest = deviations.max()!, logAlpha = parameters[design.x.columns + design.second!.x.columns]
            func shares<Rows: RowEvaluator>(_ rows: Rows) -> [Double] {
                averageOverGroups(step: 1 / (max(0.1, widest) * Double(largest + 1).squareRoot())) { v in
                    Parallel.map(y.count, cost: first.count) { count in
                        first.indices.reduce(0) { $0 + (1 - zeros[$1]) * exp(rows.value(row: count, index: first[$1] + deviations[$1] * v)) } / n
                    }
                }
            }
            var all = family == .zeroInflatedPoisson ? shares(PoissonRows(y)) : shares(NegativeBinomialRows(y).evaluator([logAlpha])!)
            all[0] += zeros.reduce(0, +) / n
            return all
        }
        if specification.effects == .mixed {
            // Averaged over the groups too, for all counts together.
            let widest = rowDeviations.max()!, y = (0...largest).map(Double.init)
            // The first parameter after the coefficients, if the model has any besides those of the random effects.
            let logAlpha = parameters[design.x.columns]
            func shares<Rows: RowEvaluator>(_ rows: Rows) -> [Double] {
                averageOverGroups(step: 1 / (widest * Double(largest + 1).squareRoot())) { v in
                    Parallel.map(y.count, cost: first.count) { count in
                        first.indices.reduce(0) { $0 + exp(rows.value(row: count, index: first[$1] + rowDeviations[$1] * v)) } / n
                    }
                }
            }
            return switch family {
            case .negativeBinomial: shares(NegativeBinomialRows(y).evaluator([logAlpha])!)
            case .poissonLindley: shares(PoissonLindleyRows(y))
            case .negativeBinomialLindley: shares(LindleyCurveRows(y).evaluator([logAlpha])!)
            default: shares(PoissonRows(y))
            }
        }
        let extra = parameters.last ?? 0
        return (0...largest).map { count in
            // Each row's likelihood if its count had been this one.
            let y = [Double(count)]
            func single<Rows: RowEvaluator>(_ rows: Rows) -> Double {
                Parallel.map(first.count, cost: Rows.cost) { exp(rows.value(row: 0, index: first[$0])) }.reduce(0, +) / n
            }
            func double(_ rows: some TwoPartEvaluator) -> Double {
                zip(first, second).reduce(0) { $0 + exp(rows.value(row: 0, $1.0, $1.1)) } / n
            }
            return switch family {
            case .negativeBinomial: single(NegativeBinomialRows(y).evaluator([extra])!)
            case .negativeBinomialLindley: single(NegativeBinomialLindleyRows(y).evaluator([extra])!)
            case .poissonLindley: single(PoissonLindleyRows(y))
            case .zeroInflatedPoisson: double(ZeroInflatedRows(y: y, counts: PoissonRows(y)).evaluator(nil)!)
            case .zeroInflatedNegativeBinomial: double(ZeroInflatedRows(y: y, counts: NegativeBinomialRows(y)).evaluator(extra)!)
            default: single(PoissonRows(y))
            }
        }
    }

    public enum Value: Equatable, Sendable {
        case number(Double)
        case level(String)
    }

    /// Predicts the outcome for one combination of values, keyed by column id. The
    /// exposure is 1 unless its column is given a value.
    public func predict(_ values: [DataColumn.ID: Value]) throws -> Prediction {
        func row(_ terms: [Design.Term], _ columns: Int) throws -> [Double] {
            var x = [Double](repeating: 0, count: columns)
            x[0] = 1
            for term in terms {
                switch values[term.id] {
                case .number(let v) where term.isNumeric && v.isFinite: x[term.columns.lowerBound] = v
                case .level(let l) where l == term.reference: break
                case .level(let l):
                    guard let k = term.levels.firstIndex(of: l) else { throw ModelError.unknownValue(term.name) }
                    x[term.columns.lowerBound + k] = 1
                default: throw ModelError.unknownValue(term.name)
                }
            }
            return x
        }
        var x = try row(design.terms, design.x.columns)
        design.setProducts(&x)
        let spread = design.random.flatMap { $0.width == nil && !$0.isByPart ? RandomSpread($0, parameters).row { x[$0] } : nil }
        var offset = 0.0
        if let id = specification.exposure, let value = values[id] {
            guard case .number(let v) = value, v > 0, v.isFinite else {
                throw ModelError.unknownValue(design.exposureName ?? "")
            }
            offset = log(v)
        }
        if design.random?.width != nil { return GroupAverages(design, parameters, isProbit: family == .multinomialProbit).predict(x, covariance, design) }
        if let averages, family == .linear { return averages.linearPrediction(x, covariance) }
        if let averages {
            return try averages.predict(x, zeros: design.second.map { try row($0.terms, $0.x.columns) } ?? [], offset: offset, covariance, design)
        }
        if family.isCategorical {
            let response = CategoryResponse(family, design, parameters)
            let margin = Distributions.normalQuantile(0.975)
            let (p, jacobian) = response.probabilities(x, parameters)
            var result = Prediction(value: .nan, lower: .nan, upper: .nan, observation: nil)
            result.categories = design.categories.indices.map { c in
                let se = quadraticForm(jacobian[c], covariance).squareRoot()
                return .init(category: design.categories[c], value: p[c], lower: p[c] - margin * se, upper: p[c] + margin * se)
            }
            return result
        }
        if family.isSurvival {
            let z = Distributions.normalQuantile(0.975)
            var weights = x, middle: Double
            if let distribution = DurationDistribution(family) {
                // log median = x′b + median of W/p, and the last parameter is log p.
                var shift = distribution.median
                if let spread {
                    // The median over all groups; Docs/Maths.md, (41) and (63).
                    let shape = distribution.hasShape ? exp(parameters[x.count]) : 1
                    let median = distribution.groupMedian(shape: shape, sigma: spread.deviation)
                    shift = median.shift
                    weights += (distribution.hasShape ? [median.byShape] : []) + spread.weights.map { $0 * median.byVariance }
                } else if distribution.hasShape {
                    shift /= exp(parameters.last!)
                    weights.append(-shift)
                }
                middle = zip(x, parameters).reduce(shift) { $0 + $1.0 * $1.1 }
            } else {
                for term in design.terms where term.isNumeric {
                    let j = term.columns.lowerBound
                    weights[j] -= design.x.column(j).reduce(0, +) / Double(observations)
                }
                weights.removeFirst()
                middle = zip(weights, parameters).reduce(0) { $0 + $1.0 * $1.1 }
                // The ratio compares two rows of the same group, whatever its effect is.
                if spread != nil { weights.append(0) }
            }
            let margin = z * quadraticForm(weights, covariance).squareRoot()
            return Prediction(value: exp(middle), lower: exp(middle - margin), upper: exp(middle + margin), observation: nil)
        }
        let index = zip(x, parameters).reduce(offset) { $0 + $1.0 * $1.1 }
        if family.isZeroInflated, let second = design.second {
            // The mean is (1−π)·exp(index), and its limits are set on the log scale.
            let z = try row(second.terms, second.x.columns)
            let other = zip(z, parameters.dropFirst(x.count)).reduce(0) { $0 + $1.0 * $1.1 }
            if design.random?.isByPart == true {
                // Docs/Maths.md, (174) and (175)
                let spread = InflatedMean.Spread(design, parameters), at = InflatedMean(index, other, spread.row({ x[$0] }, { z[$0] }))
                let extra = [Double](repeating: 0, count: parameters.count - x.count - z.count - spread.count)
                let weights = x + z.map { at.bySecond / at.value * $0 } + extra + at.byEntry.map { $0 / at.value }
                let margin = Distributions.normalQuantile(0.975) * quadraticForm(weights, covariance).squareRoot(), log = log(at.value)
                return Prediction(value: at.value, lower: exp(log - margin), upper: exp(log + margin), observation: nil)
            }
            let share = BinaryLink.logit.probability(other)
            let log = index + BinaryLink.logit.logLikelihood(other, y: 0)
            let margin = Distributions.normalQuantile(0.975)
                * quadraticForm(x + z.map { -share * $0 }, covariance).squareRoot()
            return Prediction(value: exp(log), lower: exp(log - margin), upper: exp(log + margin), observation: nil)
        }
        if let spread, let link = BinaryLink(family) {
            // Averaged over the groups, with limits on the scale of the link; Docs/Maths.md, (21) and (58).
            let sigma = spread.deviation, at = SingleResponse.averaged(link, sigma: sigma).derivatives(index)
            let middle: Double, slope: Double, byVariance: Double
            switch link {
            case .logit:
                let density = at.mean * (1 - at.mean)
                (middle, slope, byVariance) = (log(at.mean / (1 - at.mean)), at.slope / density, at.bend / density)
            case .probit:
                let a = 1 / (1 + sigma * sigma).squareRoot()
                (middle, slope, byVariance) = (a * index, a, -a * a * a * index)
            }
            let margin = Distributions.normalQuantile(0.975)
                * quadraticForm(x.map { slope * $0 } + spread.weights.map { $0 * byVariance }, covariance).squareRoot()
            return Prediction(value: at.mean, lower: link.probability(middle - margin),
                              upper: link.probability(middle + margin), observation: nil)
        }
        if let spread, family.isCount {
            // The average over the groups is exp(index + s²/2), with limits on the log scale; Docs/Maths.md, (37) and (62).
            let middle = index + spread.deviation * spread.deviation / 2
            let others = [Double](repeating: 0, count: parameters.count - x.count - spread.weights.count)
            let margin = Distributions.normalQuantile(0.975) * quadraticForm(x + others + spread.weights, covariance).squareRoot()
            return Prediction(value: exp(middle), lower: exp(middle - margin), upper: exp(middle + margin), observation: nil)
        }
        let variance = quadraticForm(x, covariance)
        if let response = SingleResponse(family) {
            // Limits are set on the index and then transformed, so they stay in range.
            let margin = (inferenceDF.map { Distributions.studentTwoSidedQuantile(0.05, df: Double($0)) } ?? Distributions.normalQuantile(0.975)) * variance.squareRoot()
            return Prediction(value: response.mean(index), lower: response.mean(index - margin),
                              upper: response.mean(index + margin), observation: nil)
        }
        if family == .mixed {
            // For an average group. The variance parameters do not affect this variance.
            let margin = Distributions.normalQuantile(0.975) * variance.squareRoot()
            return Prediction(value: index, lower: index - margin, upper: index + margin, observation: nil)
        }
        let t = Distributions.studentTwoSidedQuantile(0.05, df: Double(inferenceDF!))
        let margin = t * variance.squareRoot()
        let sigma = residualStandardError!
        let wide = t * (variance + sigma * sigma).squareRoot()
        return Prediction(value: index, lower: index - margin, upper: index + margin,
                          // The range for one row needs an error with the same spread in every row.
                          observation: design.clusterCount == nil ? (index - wide)...(index + wide) : nil)
    }
}

/// x′Vx over the first `x.count` parameters.
func quadraticForm(_ x: [Double], _ v: Matrix) -> Double {
    var sum = 0.0
    for j in x.indices { for i in x.indices { sum += x[i] * v[i, j] * x[j] } }
    return sum.isNaN ? .nan : max(0, sum)
}
