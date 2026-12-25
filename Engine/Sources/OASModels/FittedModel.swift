import Foundation
import OASCore
import OASData

public struct Estimate: Sendable, Identifiable {
    public let id: Int
    public let variable: String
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
}

public struct SignificanceTest: Sendable {
    public enum Kind: Sendable { case f, likelihoodRatio }
    public let kind: Kind
    public let statistic: Double
    public let df: Int
    /// Denominator degrees of freedom of an F test.
    public let residualDF: Int?
    public let pValue: Double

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
public struct VariableDiagnostics: Sendable, Identifiable {
    public let id: DataColumn.ID
    public let name: String
    /// Compares the model with and without this variable.
    public let test: SignificanceTest
    /// Variance inflation factor. For a variable with several coefficients this is
    /// GVIF^(1/df) (Fox & Monette, 1992), which reads on the same scale. Nil when
    /// there is only one explanatory variable.
    public let vif: Double?
}

public struct Prediction: Sendable {
    /// The expected outcome, or the event probability.
    public let value: Double
    /// 95% confidence limits for `value`.
    public let lower: Double
    public let upper: Double
    /// 95% limits for one new observation; linear regression only.
    public let observation: ClosedRange<Double>?
}

public struct FittedModel: Sendable {
    public let specification: ModelSpecification
    public let outcomeName: String
    public let design: Design
    public let coefficients: [Estimate]
    public let covariance: Matrix

    public let logLikelihood: Double
    /// Log-likelihood of the model with only a constant.
    public let nullLogLikelihood: Double
    /// Parameters counted in AIC and BIC. Linear regression includes the error
    /// variance, as R does; Stata and statsmodels leave it out.
    public let parameterCount: Int
    /// Tests all explanatory variables together; nil without any.
    public let overallTest: SignificanceTest?
    public let diagnostics: [VariableDiagnostics]
    /// Average marginal effects on the event probability; binary models only.
    public let marginalEffects: [Estimate]

    /// Linear regression only.
    public let rSquared: Double?
    public let adjustedRSquared: Double?
    public let residualStandardError: Double?
    /// Binary models only.
    public let areaUnderROC: Double?

    /// Fitted values, or event probabilities, in the order of `design.rows`.
    public let fitted: [Double]
    public let iterations: Int

    public var family: ModelFamily { specification.family }
    public var observations: Int { design.y.count }
    public var residualDF: Int { observations - design.x.columns }
    public var aic: Double { -2 * logLikelihood + 2 * Double(parameterCount) }
    public var bic: Double { -2 * logLikelihood + Double(parameterCount) * log(Double(observations)) }
    /// McFadden's pseudo R².
    public var pseudoRSquared: Double? { family.isBinary ? 1 - logLikelihood / nullLogLikelihood : nil }

    public enum Value: Equatable, Sendable {
        case number(Double)
        case level(String)
    }

    /// Predicts the outcome for one combination of values, keyed by column id.
    public func predict(_ values: [DataColumn.ID: Value]) throws -> Prediction {
        var x = [Double](repeating: 0, count: design.x.columns)
        x[0] = 1
        for term in design.terms {
            switch values[term.id] {
            case .number(let v) where term.isNumeric && v.isFinite: x[term.columns.lowerBound] = v
            case .level(let l) where l == term.reference: break
            case .level(let l):
                guard let k = term.levels.firstIndex(of: l) else { throw ModelError.unknownValue(term.name) }
                x[term.columns.lowerBound + k] = 1
            default: throw ModelError.unknownValue(term.name)
            }
        }
        let index = zip(x, coefficients).reduce(0) { $0 + $1.0 * $1.1.value }
        let variance = quadraticForm(x, covariance)
        if let link = BinaryLink(family) {
            // Limits are set on the index and then transformed, so they stay within 0 and 1.
            let margin = Distributions.normalQuantile(0.975) * variance.squareRoot()
            return Prediction(value: link.probability(index), lower: link.probability(index - margin),
                              upper: link.probability(index + margin), observation: nil)
        }
        let t = Distributions.studentTwoSidedQuantile(0.05, df: Double(residualDF))
        let margin = t * variance.squareRoot()
        let sigma = residualStandardError!
        let wide = t * (variance + sigma * sigma).squareRoot()
        return Prediction(value: index, lower: index - margin, upper: index + margin,
                          observation: (index - wide)...(index + wide))
    }
}

func quadraticForm(_ x: [Double], _ v: Matrix) -> Double {
    var sum = 0.0
    for j in x.indices { for i in x.indices { sum += x[i] * v[i, j] * x[j] } }
    return max(0, sum)
}
