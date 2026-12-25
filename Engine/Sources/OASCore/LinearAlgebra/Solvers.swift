/// Solvers shared by the models. They rescale variables to a common size first,
/// so a column of traffic volumes next to a 0/1 dummy causes no loss of accuracy.
extension LinearAlgebra {
    /// Inverse of a symmetric positive definite matrix, such as an information matrix.
    public static func inversePositiveDefinite(
        _ a: Matrix, backend: any LinearAlgebraBackend = defaultBackend
    ) throws -> Matrix {
        precondition(a.rows == a.columns)
        let n = a.rows
        guard a.storage.allSatisfy(\.isFinite) else { throw LinearAlgebraError.nonFiniteInput }
        guard a.diagonal.allSatisfy({ $0 > 0 }) else { throw LinearAlgebraError.notPositiveDefinite }
        let d = a.diagonal.map { 1 / $0.squareRoot() }
        guard let l = backend.cholesky(scaled(a, by: d)) else {
            throw LinearAlgebraError.notPositiveDefinite
        }
        // After scaling, a squared pivot is 1 − R² of that variable on the previous ones.
        guard l.diagonal.allSatisfy({ $0 * $0 > 1e-13 }) else { throw LinearAlgebraError.nearlySingular }
        let inverseL = backend.solveTriangular(l, lower: true, transpose: false, .identity(n))
        let inverse = backend.multiply(inverseL, transposeA: true, inverseL, transposeB: false)
        return scaled(inverse, by: d)
    }

    public struct LeastSquaresSolution: Sendable {
        public let coefficients: [Double]
        /// (XᵀX)⁻¹
        public let inverseCrossProduct: Matrix
    }

    public enum LeastSquaresOutcome: Sendable {
        case solved(LeastSquaresSolution)
        /// These columns are exact linear combinations of the others. The caller
        /// must tell the user; nothing is dropped silently.
        case collinear(columns: [Int])
    }

    /// Minimises ‖y − Xb‖ by pivoted QR (never by forming XᵀX, which squares the
    /// condition number).
    public static func leastSquares(
        x: Matrix, y: [Double], tolerance: Double = 1e-7,
        backend: any LinearAlgebraBackend = defaultBackend
    ) throws -> LeastSquaresOutcome {
        precondition(x.rows == y.count)
        guard x.rows >= x.columns else {
            throw LinearAlgebraError.tooFewRows(rows: x.rows, columns: x.columns)
        }
        guard x.storage.allSatisfy(\.isFinite), y.allSatisfy(\.isFinite) else {
            throw LinearAlgebraError.nonFiniteInput
        }
        let p = x.columns
        var scaledX = x
        var scale = [Double](repeating: 0, count: p)
        for j in 0..<p {
            let largest = x.column(j).reduce(0) { max($0, abs($1)) }
            guard largest > 0 else { continue }  // an all-zero column is caught by the rank check
            let norm = largest * x.column(j).reduce(0) { $0 + ($1 / largest) * ($1 / largest) }.squareRoot()
            scale[j] = 1 / norm
            for i in 0..<x.rows { scaledX[i, j] *= scale[j] }
        }

        let qr = try backend.pivotedQR(scaledX, applyingTransposedQTo: Matrix(vector: y))
        let dependent = (0..<p).filter { abs(qr.r[$0, $0]) <= tolerance }
        guard dependent.isEmpty else {
            return .collinear(columns: dependent.map { qr.pivots[$0] }.sorted())
        }

        let solution = backend.solveTriangular(qr.r, lower: false, transpose: false, qr.qTransposeB)
        let inverseR = backend.solveTriangular(qr.r, lower: false, transpose: false, .identity(p))
        let product = backend.multiply(inverseR, transposeA: false, inverseR, transposeB: true)

        var coefficients = [Double](repeating: 0, count: p)
        var inverse = Matrix(rows: p, columns: p)
        for k in 0..<p {
            let j = qr.pivots[k]
            coefficients[j] = solution[k, 0] * scale[j]
            for l in 0..<p {
                inverse[j, qr.pivots[l]] = product[k, l] * scale[j] * scale[qr.pivots[l]]
            }
        }
        return .solved(LeastSquaresSolution(coefficients: coefficients, inverseCrossProduct: inverse))
    }

    /// D·a·D for diagonal D.
    static func scaled(_ a: Matrix, by d: [Double]) -> Matrix {
        var s = a
        for j in 0..<a.columns { for i in 0..<a.rows { s[i, j] *= d[i] * d[j] } }
        return s
    }
}
