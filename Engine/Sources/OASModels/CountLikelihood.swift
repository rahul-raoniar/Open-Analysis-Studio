import Foundation

/// Poisson with mean exp(index) (Cameron & Trivedi, "Regression Analysis of Count Data", ch. 3).
struct PoissonRows: RowLikelihood, RowEvaluator {
    let y: [Double]
    let constant: [Double]

    init(_ y: [Double]) {
        self.y = y
        constant = y.map { lgamma($0 + 1) }
    }

    var extraCount: Int { 0 }
    func evaluator(_ extra: [Double]) -> PoissonRows? { self }

    func value(row i: Int, index: Double) -> Double { y[i] * index - exp(index) - constant[i] }
    func derivatives(row i: Int, index: Double) -> RowDerivatives {
        let mean = exp(index)
        return RowDerivatives(index: y[i] - mean, indexIndex: -mean)
    }
    func scale(row i: Int, index: Double) -> Double { y[i] * abs(index) }
}

/// Negative binomial with variance μ + αμ² ("NB2"; Cameron & Trivedi, section 3.3).
/// The extra parameter is log α. For whole-number y the gamma functions reduce to
/// Σ log(1 + αj) for j < y, which stays accurate as α approaches zero.
struct NegativeBinomialRows: RowLikelihood {
    let y: [Double]
    let constant: [Double]
    private let largest: Int

    init(_ y: [Double]) {
        self.y = y
        constant = y.map { lgamma($0 + 1) }
        largest = Int(y.max() ?? 0)
    }

    var extraCount: Int { 1 }

    func evaluator(_ extra: [Double]) -> Evaluator? {
        let alpha = exp(extra[0])
        guard alpha > 0, alpha.isFinite else { return nil }
        var logs = [0.0], ratios = [0.0], squares = [0.0]
        for j in 0..<largest {
            let j = Double(j), d = 1 + alpha * j
            logs.append(logs.last! + log1p(alpha * j))
            ratios.append(ratios.last! + j / d)
            squares.append(squares.last! + j / (d * d))
        }
        return Evaluator(y: y, constant: constant, alpha: alpha, logs: logs, ratios: ratios, squares: squares)
    }

    struct Evaluator: RowEvaluator {
        let y: [Double], constant: [Double]
        let alpha: Double
        /// Running sums over j < y of log(1 + αj), j/(1 + αj) and j/(1 + αj)².
        let logs: [Double], ratios: [Double], squares: [Double]

        func value(row i: Int, index: Double) -> Double {
            logs[Int(y[i])] - constant[i] + y[i] * index - (y[i] + 1 / alpha) * log1p(alpha * exp(index))
        }

        func derivatives(row i: Int, index: Double) -> RowDerivatives {
            let y = y[i], m = exp(index), d = 1 + alpha * m, l = log1p(alpha * m) / alpha
            let residual = (y - m) / d
            return RowDerivatives(
                index: residual, indexIndex: -m * (1 + alpha * y) / (d * d),
                a: 0, dA: alpha * ratios[Int(y)] + l - (alpha * y + 1) * m / d,
                indexA: -residual * alpha * m / d,
                dAA: alpha * squares[Int(y)] + m / d - l - alpha * m * residual / d)
        }

        func scale(row i: Int, index: Double) -> Double { y[i] * abs(index) }
    }
}

/// Poisson–Lindley (Sankaran, 1970): Poisson counts whose means vary between rows by a
/// Lindley distribution. P(y) = θ²(y + θ + 2)/(1 + θ)^(y+3). The mean (θ + 2)/(θ(θ + 1)) is
/// exp(index), which fixes θ for each row, so there is no extra parameter. The variance is
/// between μ + μ²/2 and μ + μ².
struct PoissonLindleyRows: RowLikelihood, RowEvaluator {
    let y: [Double]

    init(_ y: [Double]) { self.y = y }

    var extraCount: Int { 0 }
    func evaluator(_ extra: [Double]) -> PoissonLindleyRows? { self }

    /// The positive root of μθ² + (μ − 1)θ − 2 = 0, in the form that loses no digits.
    static func theta(_ mean: Double) -> Double {
        let b = mean - 1, root = (b * b + 8 * mean).squareRoot()
        return b > 0 ? 4 / (b + root) : (root - b) / (2 * mean)
    }

    // Beyond these limits, which only a random intercept reaches, θ is so large or small that its
    // powers leave the range of a Double. θ is then 1/μ or 2/μ to the last digit.
    private static let lowest = -115.0, highest = 115.0

    func value(row i: Int, index: Double) -> Double {
        if index < Self.lowest { return y[i] * index }
        if index > Self.highest { return 2 * (log(2) - index) + log(y[i] + 2) }
        let t = Self.theta(exp(index))
        return 2 * log(t) + log(y[i] + t + 2) - (y[i] + 3) * log1p(t)
    }

    func derivatives(row i: Int, index: Double) -> RowDerivatives {
        if index < Self.lowest { return RowDerivatives(index: y[i]) }
        if index > Self.highest { return RowDerivatives(index: -2) }
        let t = Self.theta(exp(index)), s = y[i] + t + 2
        // Of the index by θ, and from those the derivatives of θ by the index.
        let slope = 1 / (t + 2) - 1 / t - 1 / (t + 1)
        let curve = 1 / (t * t) + 1 / ((t + 1) * (t + 1)) - 1 / ((t + 2) * (t + 2))
        let first = 1 / slope, second = -curve / (slope * slope * slope)
        let byTheta = 2 / t + 1 / s - (y[i] + 3) / (1 + t)
        let byThetaTwice = -2 / (t * t) - 1 / (s * s) + (y[i] + 3) / ((1 + t) * (1 + t))
        return RowDerivatives(index: byTheta * first, indexIndex: byThetaTwice * first * first + byTheta * second)
    }
}

/// Negative binomial–Lindley (Zamani & Ismail, 2010; Geedipally, Lord & Dhavala, 2012): a
/// negative binomial whose mean is multiplied in each row by ε, which follows a Lindley
/// distribution. The mean of ε is held at 1, which makes θ = √2 and exp(index) the expected
/// count. θ cannot be estimated alongside the constant: both scale the mean, and the
/// likelihood is almost flat in what remains. The extra parameter is log α.
///
/// ε is integrated out by the trapezoidal rule on log ε, whose error falls exponentially with
/// the step for a smooth integrand that vanishes at both ends.
struct NegativeBinomialLindleyRows: RowLikelihood {
    static let theta = 2.0.squareRoot()
    /// Var(ε), so the variance of a count is μ + μ²(α(1 + v) + v).
    static let spread = (theta * theta + 4 * theta + 2) / ((theta + 2) * (theta + 2))

    let y: [Double]
    private let counts: NegativeBinomialRows

    init(_ y: [Double]) {
        self.y = y
        counts = NegativeBinomialRows(y)
    }

    var extraCount: Int { 1 }

    func evaluator(_ extra: [Double]) -> Evaluator? {
        // A climb may try a huge α for a moment. Nothing fits there, and α times the mean would overflow.
        guard extra[0] < 50 else { return nil }
        return counts.evaluator(extra).map { Evaluator(y: y, counts: $0) }
    }

    struct Evaluator: RowEvaluator {
        static var cost: Int { 200 }

        let y: [Double]
        let counts: NegativeBinomialRows.Evaluator

        /// log of the step times the density of log ε, at log ε = u.
        private static func logWeight(_ u: Double, _ logStep: Double) -> Double {
            let e = exp(u)
            return logStep + 2 * log(theta) - log1p(theta) + log1p(e) - theta * e + u
        }

        /// The points that matter for this row, with the log of each one's contribution.
        private func points(_ i: Int, _ index: Double) -> [(u: Double, log: Double)] {
            // Close to ε at the peak: the root of αμθε² + (θ + μ)ε = y + 2, in the stable form.
            let mean = exp(index), b = theta + mean
            let peak = 2 * (y[i] + 2) / (b + (b * b + 4 * counts.alpha * mean * theta * (y[i] + 2)).squareRoot())
            // The curvature there sets the width of the peak, and the step must be narrower.
            let curvature = theta * peak + 1 / (1 / max(y[i], 1) + counts.alpha)
            let step = min(0.2, 1 / (1.6 * curvature.squareRoot())), logStep = log(step)
            func point(_ k: Double) -> (u: Double, log: Double) {
                let u = k * step
                return (u, Self.logWeight(u, logStep) + counts.value(row: i, index: index + u))
            }
            // For an index in the hundreds the peak is lost to overflow. The walk below must still start somewhere and end.
            let start = (log(max(peak, 1e-280)) / step).rounded()
            var found = [point(start)], largest = found[0].log
            for direction in [1.0, -1] {
                var k = start, last = found[0].log
                while true {
                    k += direction
                    let next = point(k)
                    found.append(next)
                    largest = max(largest, next.log)
                    if !(next.log >= last || next.log > largest - 40) || !next.log.isFinite || found.count > 20_000 { break }
                    last = next.log
                }
            }
            return found
        }

        func value(row i: Int, index: Double) -> Double {
            let points = points(i, index), largest = points.reduce(-Double.infinity) { max($0, $1.log) }
            return largest + log(points.reduce(0) { $0 + exp($1.log - largest) })
        }

        /// The derivatives of log ∫ are averages, over ε given the count, of those inside.
        func derivatives(row i: Int, index: Double) -> RowDerivatives {
            let points = points(i, index), largest = points.reduce(-Double.infinity) { max($0, $1.log) }
            var total = 0.0, d1 = 0.0, d2 = 0.0, d11 = 0.0, d12 = 0.0, d22 = 0.0
            for p in points {
                let w = exp(p.log - largest)
                guard w > 1e-18 else { continue }
                let d = counts.derivatives(row: i, index: index + p.u)
                total += w
                d1 += w * d.index
                d2 += w * d.dA
                d11 += w * (d.indexIndex + d.index * d.index)
                d12 += w * (d.indexA + d.index * d.dA)
                d22 += w * (d.dAA + d.dA * d.dA)
            }
            d1 /= total
            d2 /= total
            return RowDerivatives(index: d1, indexIndex: d11 / total - d1 * d1,
                                  a: 0, dA: d2, indexA: d12 / total - d1 * d2, dAA: d22 / total - d2 * d2)
        }
    }
}
