/// A smooth function to be maximised, normally a log-likelihood.
public protocol Objective {
    var parameterCount: Int { get }
    /// May return −∞ or NaN outside the valid region; the optimiser backs off.
    func value(at x: [Double]) -> Double
    func gradient(at x: [Double]) -> [Double]
    /// Defaults to numerical differentiation of the gradient.
    func hessian(at x: [Double]) -> Matrix
}

extension Objective {
    public func hessian(at x: [Double]) -> Matrix {
        NumericalDerivatives.hessian(at: x, gradient: gradient)
    }
}

public enum NumericalDerivatives {
    /// Central differences of the gradient with one Richardson extrapolation.
    /// Steps are a small fraction of 1/√curvature (one standard error, for a
    /// likelihood), so the result does not depend on the units of the variables.
    public static func hessian(at x: [Double], gradient: ([Double]) -> [Double]) -> Matrix {
        let n = x.count
        var h = Matrix(rows: n, columns: n)
        let scales = curvatureScales(at: x, gradient: gradient)
        for j in 0..<n {
            let step = scales[j] * 2e-3
            let wide = difference(at: x, coordinate: j, step: step, gradient: gradient)
            let narrow = difference(at: x, coordinate: j, step: step / 2, gradient: gradient)
            for i in 0..<n { h[i, j] = (4 * narrow[i] - wide[i]) / 3 }
        }
        for j in 0..<n {
            for i in 0..<j {
                let mean = (h[i, j] + h[j, i]) / 2
                h[i, j] = mean
                h[j, i] = mean
            }
        }
        return h
    }

    /// Central-difference gradient, for checking analytic gradients in tests.
    public static func gradient(at x: [Double], value: ([Double]) -> Double) -> [Double] {
        x.indices.map { j in
            let step = 6e-6 * max(abs(x[j]), 1e-2)
            var up = x, down = x
            up[j] += step
            down[j] -= step
            return (value(up) - value(down)) / (up[j] - down[j])
        }
    }

    /// 1/√|∂²f/∂xⱼ²| for each coordinate, found by a short fixed-point search.
    static func curvatureScales(at x: [Double], gradient: ([Double]) -> [Double]) -> [Double] {
        x.indices.map { j in
            let fallback = max(abs(x[j]), 1)
            var scale = fallback
            for _ in 0..<12 {
                let d = abs(difference(at: x, coordinate: j, step: scale * 1e-3, gradient: gradient)[j])
                guard d.isFinite else { scale /= 100; continue }
                guard d > 0 else { return fallback }
                let next = 1 / d.squareRoot()
                defer { scale = next }
                if next / scale < 2, scale / next < 2 { break }
            }
            return scale
        }
    }

    private static func difference(
        at x: [Double], coordinate j: Int, step: Double, gradient: ([Double]) -> [Double]
    ) -> [Double] {
        var up = x, down = x
        up[j] += step
        down[j] -= step
        let width = up[j] - down[j]
        return zip(gradient(up), gradient(down)).map { ($0 - $1) / width }
    }
}
