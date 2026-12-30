public struct OptimizationResult: Sendable {
    public enum Status: Equatable, Sendable {
        case converged
        /// The function keeps rising ever more slowly, so at least one parameter is
        /// heading to infinity. In a logit model this means separation.
        case noFiniteMaximum
        case iterationLimit
        case lineSearchFailed
        case invalidStart
        /// `isCancelled` returned true.
        case cancelled
        /// `shouldStop` returned true. The Hessian is not computed.
        case stopped
    }

    public package(set) var status: Status
    public package(set) var parameters: [Double]
    public let value: Double
    public let gradient: [Double]
    public let hessian: Matrix
    public var iterations: Int

    package init(status: Status, parameters: [Double], value: Double, gradient: [Double], hessian: Matrix, iterations: Int) {
        self.status = status
        self.parameters = parameters
        self.value = value
        self.gradient = gradient
        self.hessian = hessian
        self.iterations = iterations
    }

    public var converged: Bool { status == .converged }

    /// Inverse of the negative Hessian: the covariance matrix of maximum
    /// likelihood estimates. Throws unless the optimiser converged.
    public func covariance(backend: any LinearAlgebraBackend = LinearAlgebra.defaultBackend) throws -> Matrix {
        guard converged else { throw OptimizationError.notConverged(status) }
        var information = hessian
        for i in information.storage.indices { information.storage[i].negate() }
        return try LinearAlgebra.inversePositiveDefinite(information, backend: backend)
    }
}

public enum OptimizationError: Error, Equatable, Sendable {
    case notConverged(OptimizationResult.Status)
}

/// The one optimiser shared by every likelihood-based model. It maximises.
///
/// Convergence is judged by the Newton decrement g′(−H)⁻¹g, which is the squared
/// distance to the maximum in standard-error units and so does not depend on how
/// variables are scaled. See Nocedal & Wright, "Numerical Optimization", 2nd ed.
public struct Optimizer {
    public enum Method: Sendable {
        case newtonRaphson
        /// Gradient-only climb, then Newton steps to finish and confirm the maximum.
        case bfgs
    }

    public var method: Method
    public var maxIterations: Int
    public var tolerance: Double
    public var backend: any LinearAlgebraBackend
    /// Asked before every step, possibly from several threads, so that a slow fit can be stopped.
    public var isCancelled: @Sendable () -> Bool
    /// Told the value after every step, to show how far a climb has come.
    package var onStep: (@Sendable (Double) -> Void)?
    /// Ends the climb at the first point for which this returns true.
    public var shouldStop: ([Double]) -> Bool = { _ in false }

    /// What BFGS has learned about the curvature, for a climb that goes on with a slightly different function.
    package final class Curvature {
        var inverse: Matrix?
        package init() {}
    }

    /// Where BFGS begins and what it leaves behind. Without it every climb starts afresh.
    package var curvature: Curvature?

    public init(method: Method = .newtonRaphson, maxIterations: Int = 200, tolerance: Double = 1e-12,
                backend: any LinearAlgebraBackend = LinearAlgebra.defaultBackend,
                isCancelled: @escaping @Sendable () -> Bool = { false }) {
        self.method = method
        self.maxIterations = maxIterations
        self.tolerance = tolerance
        self.backend = backend
        self.isCancelled = isCancelled
    }

    public func maximize(_ objective: some Objective, from start: [Double]) -> OptimizationResult {
        precondition(start.count == objective.parameterCount && !start.isEmpty)
        let value = objective.value(at: start)
        let gradient = objective.gradient(at: start)
        guard value.isFinite, gradient.allSatisfy(\.isFinite) else {
            return OptimizationResult(
                status: .invalidStart, parameters: start, value: value, gradient: gradient,
                hessian: Matrix(rows: start.count, columns: start.count, repeating: .nan), iterations: 0)
        }
        var point = Point(x: start, value: value, gradient: gradient)
        var used = 0
        if method == .bfgs { used = climbWithBFGS(objective, &point) }
        return newton(objective, from: point, iterationsUsed: used)
    }

    private struct Point {
        var x: [Double]
        var value: Double
        var gradient: [Double]
    }

    // MARK: Newton-Raphson

    private func newton(_ objective: some Objective, from start: Point, iterationsUsed: Int) -> OptimizationResult {
        var point = start
        var iteration = iterationsUsed
        var previousDecrement = Double.infinity
        var slowSteps = 0

        while true {
            if shouldStop(point.x) {
                return OptimizationResult(status: .stopped, parameters: point.x, value: point.value, gradient: point.gradient,
                                          hessian: Matrix(rows: point.x.count, columns: point.x.count, repeating: .nan), iterations: iteration)
            }
            if curvature != nil, method == .bfgs, iteration >= maxIterations {
                // This climb will go on, and does not need the Hessian yet.
                return OptimizationResult(status: .iterationLimit, parameters: point.x, value: point.value, gradient: point.gradient,
                                          hessian: Matrix(rows: point.x.count, columns: point.x.count, repeating: .nan), iterations: iteration)
            }
            let hessian = objective.hessian(at: point.x)
            func finish(_ status: OptimizationResult.Status) -> OptimizationResult {
                OptimizationResult(status: status, parameters: point.x, value: point.value,
                                   gradient: point.gradient, hessian: hessian, iterations: iteration)
            }
            if isCancelled() { return finish(.cancelled) }
            guard let (step, exact) = ascentStep(hessian: hessian, gradient: point.gradient) else {
                return finish(.lineSearchFailed)
            }
            let decrement = dot(point.gradient, step)

            if exact, decrement <= tolerance {
                // At a true maximum Newton's error collapses from one step to the next.
                // If it only shrinks by a constant factor, the maximum is at infinity.
                if decrement <= 1e-2 * previousDecrement, previousDecrement <= tolerance {
                    return finish(.converged)
                }
                if decrement <= 1e-20, slowSteps == 0 { return finish(.converged) }
                // No longer shrinking at all: rounding error is the limit.
                if previousDecrement <= tolerance, decrement >= 0.9 * previousDecrement {
                    return finish(.converged)
                }
                if previousDecrement <= tolerance { slowSteps += 1 }
                if slowSteps >= 3 { return finish(.noFiniteMaximum) }
            }
            guard iteration < maxIterations else { return finish(.iterationLimit) }
            previousDecrement = exact ? decrement : .infinity

            guard let next = backtrack(objective, from: point, along: step, slope: decrement) else {
                return finish(.lineSearchFailed)
            }
            point = next
            iteration += 1
            onStep?(point.value)
        }
    }

    /// Solves (−H)·step = g. Away from the maximum −H may not be positive definite;
    /// a ridge is then added so the step still points uphill (`exact` is false).
    private func ascentStep(hessian: Matrix, gradient: [Double]) -> (step: [Double], exact: Bool)? {
        guard hessian.storage.allSatisfy(\.isFinite) else { return nil }
        let d = hessian.diagonal.map { $0 == 0 ? 1 : 1 / abs($0).squareRoot() }
        var information = LinearAlgebra.scaled(hessian, by: d)
        for i in information.storage.indices { information.storage[i].negate() }
        let rhs = Matrix(vector: zip(gradient, d).map(*))

        var ridge = 0.0
        while ridge < 1e12 {
            var trial = information
            for i in 0..<d.count { trial[i, i] += ridge }
            if let l = backend.cholesky(trial), l.diagonal.allSatisfy({ $0 * $0 > 1e-13 }) {
                let half = backend.solveTriangular(l, lower: true, transpose: false, rhs)
                let solution = backend.solveTriangular(l, lower: true, transpose: true, half)
                let step = zip(solution.storage, d).map(*)
                return step.allSatisfy(\.isFinite) ? (step, ridge == 0) : nil
            }
            ridge = ridge == 0 ? 1e-3 : ridge * 10
        }
        return nil
    }

    private func backtrack(_ objective: some Objective, from point: Point,
                           along step: [Double], slope: Double) -> Point? {
        // Close to the maximum, real improvements are smaller than rounding error.
        let slack = 1e-13 * (1 + abs(point.value))
        var t = 1.0
        for _ in 0..<60 {
            if isCancelled() { return nil }
            let x = moved(point.x, by: t, along: step)
            let value = objective.value(at: x)
            if value.isFinite, value >= point.value + 1e-4 * t * slope - slack {
                let gradient = objective.gradient(at: x)
                if gradient.allSatisfy(\.isFinite) { return Point(x: x, value: value, gradient: gradient) }
            }
            t /= 2
        }
        return nil
    }

    // MARK: BFGS

    /// Climbs until close to the maximum or out of progress, and returns the number
    /// of iterations. The Newton phase that follows decides whether it converged.
    private func climbWithBFGS(_ objective: some Objective, _ point: inout Point) -> Int {
        let n = point.x.count
        // Start from a diagonal guess in the natural units of each parameter.
        var b: Matrix  // approximates (−H)⁻¹
        if let known = curvature?.inverse, known.rows == n { b = known } else {
            let scales = NumericalDerivatives.curvatureScales(at: point.x, gradient: objective.gradient)
            b = Matrix(rows: n, columns: n)
            for i in 0..<n { b[i, i] = scales[i] * scales[i] }
        }
        defer { curvature?.inverse = b }

        for iteration in 0..<maxIterations {
            if isCancelled() || shouldStop(point.x) { return iteration }
            let step = backend.multiply(b, transposeA: false, Matrix(vector: point.gradient), transposeB: false).storage
            let slope = dot(point.gradient, step)
            guard slope > 1e-8, slope.isFinite else { return iteration }
            guard let next = wolfeSearch(objective, from: point, along: step, slope: slope) else { return iteration }

            let s = zip(next.x, point.x).map(-)
            let y = zip(point.gradient, next.gradient).map(-)  // gradient change of −f
            let sy = dot(s, y)
            if sy > 0 {
                let by = backend.multiply(b, transposeA: false, Matrix(vector: y), transposeB: false).storage
                let scale = (1 + dot(y, by) / sy) / sy
                for j in 0..<n {
                    for i in 0..<n {
                        b[i, j] += scale * s[i] * s[j] - (by[i] * s[j] + s[i] * by[j]) / sy
                    }
                }
            }
            point = next
            onStep?(point.value)
        }
        return maxIterations
    }

    /// Bracketing search for a step satisfying the weak Wolfe conditions.
    private func wolfeSearch(_ objective: some Objective, from point: Point,
                             along step: [Double], slope: Double) -> Point? {
        var low = 0.0, high = Double.infinity, t = 1.0
        var fallback: Point?
        for _ in 0..<60 {
            if isCancelled() { return nil }
            let x = moved(point.x, by: t, along: step)
            let value = objective.value(at: x)
            if !value.isFinite || value < point.value + 1e-4 * t * slope {
                high = t
            } else {
                let candidate = Point(x: x, value: value, gradient: objective.gradient(at: x))
                if !candidate.gradient.allSatisfy(\.isFinite) {
                    high = t
                } else if dot(candidate.gradient, step) > 0.9 * slope {
                    fallback = candidate
                    low = t
                } else {
                    return candidate
                }
            }
            t = high.isFinite ? (low + high) / 2 : 2 * low
        }
        return fallback
    }

    private func dot(_ a: [Double], _ b: [Double]) -> Double {
        zip(a, b).reduce(0) { $0 + $1.0 * $1.1 }
    }

    private func moved(_ x: [Double], by t: Double, along step: [Double]) -> [Double] {
        zip(x, step).map { $0 + t * $1 }
    }
}
