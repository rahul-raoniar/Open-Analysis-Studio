/// The swappable layer: everything the engine needs from a numerical library.
///
/// To port the engine to another platform, implement this protocol (or use
/// `PureSwiftBackend`, which has no dependencies).
public protocol LinearAlgebraBackend: Sendable {
    var name: String { get }

    /// op(a)·op(b), where op optionally transposes.
    func multiply(_ a: Matrix, transposeA: Bool, _ b: Matrix, transposeB: Bool) -> Matrix

    /// Lower Cholesky factor, or nil if `a` is not numerically positive definite.
    /// Only the lower triangle of `a` is read.
    func cholesky(_ a: Matrix) -> Matrix?

    /// Solves op(t)·x = b for triangular `t`.
    func solveTriangular(_ t: Matrix, lower: Bool, transpose: Bool, _ b: Matrix) -> Matrix

    /// Householder QR with column pivoting, for matrices with rows >= columns.
    func pivotedQR(_ a: Matrix, applyingTransposedQTo b: Matrix) throws -> PivotedQR

    /// Eigenvalues (ascending) and matching eigenvector columns of a symmetric matrix.
    func symmetricEigen(_ a: Matrix) throws -> (values: [Double], vectors: Matrix)
}

public struct PivotedQR: Sendable {
    /// Upper triangular, columns × columns.
    public let r: Matrix
    /// `pivots[k]` is the original index of the k-th factored column.
    public let pivots: [Int]
    /// The first `columns` rows of Qᵀb.
    public let qTransposeB: Matrix
}

public enum LinearAlgebraError: Error, Equatable, Sendable {
    case notPositiveDefinite
    case nearlySingular
    case tooFewRows(rows: Int, columns: Int)
    case nonFiniteInput
    case factorisationFailed(String)
}

public enum LinearAlgebra {
    /// Accelerate where it exists, otherwise plain Swift.
    public static let defaultBackend: any LinearAlgebraBackend = {
        #if canImport(Accelerate)
        AccelerateBackend()
        #else
        PureSwiftBackend()
        #endif
    }()
}
