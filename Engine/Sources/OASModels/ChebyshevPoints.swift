import Foundation

/// The points and weights of an interpolation by Chebyshev polynomials. In small typed steps, because older Swift compilers
/// give up on long formulas.
enum ChebyshevPoints {
    /// cos(π(j + ½)/n).
    static func nodes(_ n: Int) -> [Double] {
        (0..<n).map { (j: Int) -> Double in
            let angle: Double = Double.pi * (Double(j) + 0.5) / Double(n)
            return cos(angle)
        }
    }

    /// From values at these points to coefficients, one row for each coefficient.
    static func transform(_ n: Int) -> [Double] {
        var matrix: [Double] = []
        for k in 0..<n {
            let scale: Double = (k == 0 ? 1.0 : 2.0) / Double(n)
            let frequency: Double = Double.pi * Double(k)
            for j in 0..<n {
                let angle: Double = frequency * (Double(j) + 0.5) / Double(n)
                matrix.append(scale * cos(angle))
            }
        }
        return matrix
    }
}
