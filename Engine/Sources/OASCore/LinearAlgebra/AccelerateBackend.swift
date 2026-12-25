#if canImport(Accelerate)
import CAccelerateShim

public struct AccelerateBackend: LinearAlgebraBackend {
    public let name = "Accelerate"
    public init() {}

    public func multiply(_ a: Matrix, transposeA: Bool, _ b: Matrix, transposeB: Bool) -> Matrix {
        let m = transposeA ? a.columns : a.rows
        let k = transposeA ? a.rows : a.columns
        let kb = transposeB ? b.columns : b.rows
        let n = transposeB ? b.rows : b.columns
        precondition(k == kb, "matrix dimensions do not match")
        var c = Matrix(rows: m, columns: n)
        guard m > 0, n > 0, k > 0 else { return c }
        oas_gemm(transposeA ? 1 : 0, transposeB ? 1 : 0, Int32(m), Int32(n), Int32(k),
                 a.storage, Int32(a.rows), b.storage, Int32(b.rows), &c.storage)
        return c
    }

    public func cholesky(_ a: Matrix) -> Matrix? {
        precondition(a.rows == a.columns)
        guard a.rows > 0 else { return a }
        var l = a
        guard oas_potrf_lower(Int32(a.rows), &l.storage) == 0 else { return nil }
        for j in 0..<l.columns { for i in 0..<j { l[i, j] = 0 } }
        return l.diagonal.allSatisfy(\.isFinite) ? l : nil
    }

    public func solveTriangular(_ t: Matrix, lower: Bool, transpose: Bool, _ b: Matrix) -> Matrix {
        precondition(t.rows == t.columns && t.rows == b.rows)
        var x = b
        guard b.rows > 0, b.columns > 0 else { return x }
        oas_trsm(lower ? 1 : 0, transpose ? 1 : 0, Int32(t.rows), Int32(b.columns),
                 t.storage, &x.storage)
        return x
    }

    public func pivotedQR(_ a: Matrix, applyingTransposedQTo b: Matrix) throws -> PivotedQR {
        guard a.rows >= a.columns else {
            throw LinearAlgebraError.tooFewRows(rows: a.rows, columns: a.columns)
        }
        precondition(a.rows == b.rows)
        let m = a.rows, n = a.columns
        guard n > 0, b.columns > 0 else {
            return PivotedQR(r: Matrix(rows: n, columns: n), pivots: Array(0..<n),
                             qTransposeB: Matrix(rows: n, columns: b.columns))
        }
        var qr = a, c = b
        var pivots = [Int32](repeating: 0, count: n)
        var tau = [Double](repeating: 0, count: n)
        var info = oas_geqp3(Int32(m), Int32(n), &qr.storage, &pivots, &tau)
        guard info == 0 else { throw LinearAlgebraError.factorisationFailed("dgeqp3 info \(info)") }
        info = oas_ormqr_transposed(Int32(m), Int32(b.columns), Int32(n), &qr.storage, tau, &c.storage)
        guard info == 0 else { throw LinearAlgebraError.factorisationFailed("dormqr info \(info)") }

        var r = Matrix(rows: n, columns: n)
        for j in 0..<n { for i in 0...j { r[i, j] = qr[i, j] } }
        var qtb = Matrix(rows: n, columns: b.columns)
        for j in 0..<b.columns { for i in 0..<n { qtb[i, j] = c[i, j] } }
        return PivotedQR(r: r, pivots: pivots.map { Int($0) - 1 }, qTransposeB: qtb)
    }

    public func symmetricEigen(_ a: Matrix) throws -> (values: [Double], vectors: Matrix) {
        precondition(a.rows == a.columns)
        guard a.rows > 0 else { return ([], a) }
        var vectors = a
        var values = [Double](repeating: 0, count: a.rows)
        let info = oas_syevd(Int32(a.rows), &vectors.storage, &values)
        guard info == 0 else { throw LinearAlgebraError.factorisationFailed("dsyevd info \(info)") }
        return (values, vectors)
    }
}
#endif
