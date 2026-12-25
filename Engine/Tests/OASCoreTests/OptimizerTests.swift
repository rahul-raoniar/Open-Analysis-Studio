import Foundation
import Testing
@testable import OASCore

/// −Rosenbrock: a curved, narrow ridge with its maximum at (1, 1).
struct NegativeRosenbrock: Objective {
    let parameterCount = 2
    func value(at x: [Double]) -> Double {
        -(100 * pow(x[1] - x[0] * x[0], 2) + pow(1 - x[0], 2))
    }
    func gradient(at x: [Double]) -> [Double] {
        [400 * x[0] * (x[1] - x[0] * x[0]) + 2 * (1 - x[0]), -200 * (x[1] - x[0] * x[0])]
    }
}

/// Normal log-likelihood in (μ, log σ): the maximum is known exactly.
struct NormalLikelihood: Objective {
    let y: [Double]
    let parameterCount = 2
    func value(at x: [Double]) -> Double {
        let n = Double(y.count), v = exp(2 * x[1])
        return -n / 2 * log(2 * .pi) - n * x[1] - y.reduce(0) { $0 + pow($1 - x[0], 2) } / (2 * v)
    }
    func gradient(at x: [Double]) -> [Double] {
        let v = exp(2 * x[1])
        return [y.reduce(0) { $0 + $1 - x[0] } / v,
                -Double(y.count) + y.reduce(0) { $0 + pow($1 - x[0], 2) } / v]
    }
}

/// A one-variable logistic curve, used only to provoke separation.
struct LogisticSlope: Objective {
    let x: [Double], y: [Double]
    let parameterCount = 1
    func value(at b: [Double]) -> Double {
        zip(x, y).reduce(0) { $0 - log1p(exp(-(2 * $1.1 - 1) * $1.0 * b[0])) }
    }
    func gradient(at b: [Double]) -> [Double] {
        [zip(x, y).reduce(0) { sum, p in
            let sign = 2 * p.1 - 1
            return sum + sign * p.0 / (1 + exp(sign * p.0 * b[0]))
        }]
    }
}

/// Convex, so it has no maximum.
struct Unbounded: Objective {
    let parameterCount = 1
    func value(at x: [Double]) -> Double { x[0] * x[0] }
    func gradient(at x: [Double]) -> [Double] { [2 * x[0]] }
}

@Suite struct OptimizerTests {
    static let methods: [Optimizer.Method] = [.newtonRaphson, .bfgs]

    @Test(arguments: methods, backends)
    func rosenbrock(method: Optimizer.Method, backend: any LinearAlgebraBackend) throws {
        let result = Optimizer(method: method, backend: backend)
            .maximize(NegativeRosenbrock(), from: [-1.2, 1])
        #expect(result.converged)
        #expect(abs(result.parameters[0] - 1) < 1e-9)
        #expect(abs(result.parameters[1] - 1) < 1e-9)
        // Exact inverse Hessian at (1, 1) is [[0.5, 1], [1, 2.005]].
        let covariance = try result.covariance(backend: backend)
        #expect(largestDifference(covariance, Matrix(columns: [[0.5, 1], [1, 2.005]])) < 1e-6)
    }

    @Test(arguments: methods, [1e-6, 1, 1e6])
    func answerDoesNotDependOnUnits(method: Optimizer.Method, unit: Double) throws {
        var random = TestRandom()
        let y = (0..<200).map { _ in (5 + random.next()) * unit }
        let n = Double(y.count)
        let mean = y.reduce(0, +) / n
        let sd = (y.reduce(0) { $0 + pow($1 - mean, 2) } / n).squareRoot()
        let result = Optimizer(method: method)
            .maximize(NormalLikelihood(y: y), from: [y[0], log(3 * unit)])
        #expect(result.converged)
        #expect(abs(result.parameters[0] / mean - 1) < 1e-9)
        #expect(abs(exp(result.parameters[1]) / sd - 1) < 1e-9)
        // Theory: Var(μ̂) = σ̂²/n and Var(log σ̂) = 1/(2n).
        let covariance = try result.covariance()
        #expect(abs(covariance[0, 0] / (sd * sd / n) - 1) < 1e-7)
        #expect(abs(covariance[1, 1] * 2 * n - 1) < 1e-7)
    }

    @Test(arguments: methods) func separationIsReported(method: Optimizer.Method) {
        let result = Optimizer(method: method)
            .maximize(LogisticSlope(x: [-2, -1, 1, 2], y: [0, 0, 1, 1]), from: [0])
        #expect(result.status == .noFiniteMaximum)
        #expect(throws: OptimizationError.self) { try result.covariance() }
    }

    @Test(arguments: methods) func unboundedFunctionNeverConverges(method: Optimizer.Method) {
        #expect(!Optimizer(method: method).maximize(Unbounded(), from: [1]).converged)
    }

    @Test func invalidStartIsReported() {
        let result = Optimizer().maximize(NormalLikelihood(y: [1, 2]), from: [.nan, 0])
        #expect(result.status == .invalidStart)
    }

    @Test func analyticGradientsMatchNumerical() {
        let objective = NormalLikelihood(y: [1, 2, 4, 7])
        let x = [2.5, 0.4]
        for (a, b) in zip(objective.gradient(at: x),
                          NumericalDerivatives.gradient(at: x, value: objective.value)) {
            #expect(abs(a - b) < 1e-7)
        }
    }
}
