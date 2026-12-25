/// A dependency-free backend: slower than Accelerate, but portable, and an
/// independent check on it in the tests.
///
/// Textbook algorithms (Golub & Van Loan, "Matrix Computations"): Cholesky,
/// Householder QR with column pivoting, and cyclic Jacobi for eigenvalues.
public struct PureSwiftBackend: LinearAlgebraBackend {
    public let name = "Pure Swift"
    public init() {}

    public func multiply(_ a: Matrix, transposeA: Bool, _ b: Matrix, transposeB: Bool) -> Matrix {
        let left = transposeA ? a.transposed : a
        let right = transposeB ? b.transposed : b
        precondition(left.columns == right.rows, "matrix dimensions do not match")
        let m = left.rows
        var c = Matrix(rows: m, columns: right.columns)
        for j in 0..<right.columns {
            for k in 0..<left.columns {
                let scale = right[k, j]
                for i in 0..<m {
                    c.storage[j * m + i] += left.storage[k * m + i] * scale
                }
            }
        }
        return c
    }

    public func cholesky(_ a: Matrix) -> Matrix? {
        precondition(a.rows == a.columns)
        let n = a.rows
        var l = Matrix(rows: n, columns: n)
        for j in 0..<n {
            var d = a[j, j]
            for k in 0..<j { d -= l[j, k] * l[j, k] }
            guard d > 0, d.isFinite else { return nil }
            let root = d.squareRoot()
            l[j, j] = root
            for i in (j + 1)..<max(n, j + 1) {
                var s = a[i, j]
                for k in 0..<j { s -= l[i, k] * l[j, k] }
                l[i, j] = s / root
            }
        }
        return l
    }

    public func solveTriangular(_ t: Matrix, lower: Bool, transpose: Bool, _ b: Matrix) -> Matrix {
        precondition(t.rows == t.columns && t.rows == b.rows)
        let n = t.rows
        var x = b
        // A transposed lower triangle is solved from the bottom, like an upper one.
        let forward = lower != transpose
        for c in 0..<b.columns {
            for step in 0..<n {
                let i = forward ? step : n - 1 - step
                var s = x[i, c]
                for k in forward ? 0..<i : (i + 1)..<n {
                    s -= (transpose ? t[k, i] : t[i, k]) * x[k, c]
                }
                x[i, c] = s / t[i, i]
            }
        }
        return x
    }

    public func pivotedQR(_ a: Matrix, applyingTransposedQTo b: Matrix) throws -> PivotedQR {
        guard a.rows >= a.columns else {
            throw LinearAlgebraError.tooFewRows(rows: a.rows, columns: a.columns)
        }
        precondition(a.rows == b.rows)
        let m = a.rows, n = a.columns
        var q = a, c = b
        var pivots = Array(0..<n)

        for k in 0..<n {
            // Bring the column with the largest remaining norm to position k.
            let norms = (k..<n).map { j in (k..<m).reduce(0.0) { $0 + q[$1, j] * q[$1, j] } }
            let best = k + norms.indices.max { norms[$0] < norms[$1] }!
            if best != k {
                for i in 0..<m {
                    let swap = q[i, k]
                    q[i, k] = q[i, best]
                    q[i, best] = swap
                }
                pivots.swapAt(k, best)
            }
            let norm = norms[best - k].squareRoot()
            guard norm > 0 else { continue }

            // Reflect column k onto a multiple of the k-th unit vector.
            let alpha = q[k, k] > 0 ? -norm : norm
            var v = (k..<m).map { q[$0, k] }
            v[0] -= alpha
            let vv = v.reduce(0) { $0 + $1 * $1 }
            guard vv > 0 else { continue }
            func reflect(_ target: inout Matrix, column j: Int) {
                var dot = 0.0
                for i in k..<m { dot += v[i - k] * target[i, j] }
                let scale = 2 * dot / vv
                for i in k..<m { target[i, j] -= scale * v[i - k] }
            }
            for j in k..<n { reflect(&q, column: j) }
            for j in 0..<c.columns { reflect(&c, column: j) }
        }

        var r = Matrix(rows: n, columns: n)
        for j in 0..<n { for i in 0...j { r[i, j] = q[i, j] } }
        var qtb = Matrix(rows: n, columns: b.columns)
        for j in 0..<b.columns { for i in 0..<n { qtb[i, j] = c[i, j] } }
        return PivotedQR(r: r, pivots: pivots, qTransposeB: qtb)
    }

    public func symmetricEigen(_ a: Matrix) throws -> (values: [Double], vectors: Matrix) {
        precondition(a.rows == a.columns)
        let n = a.rows
        var s = a
        // Read the lower triangle only, as LAPACK does.
        for j in 0..<n { for i in 0..<j { s[i, j] = s[j, i] } }
        guard s.storage.allSatisfy(\.isFinite) else { throw LinearAlgebraError.nonFiniteInput }
        var v = Matrix.identity(n)
        let total = s.storage.reduce(0) { $0 + $1 * $1 }

        for _ in 0..<100 {
            var off = 0.0
            for j in 0..<n { for i in 0..<j { off += s[i, j] * s[i, j] } }
            if off <= total * 1e-32 {
                let order = (0..<n).sorted { s[$0, $0] < s[$1, $1] }
                return (order.map { s[$0, $0] }, Matrix(rows: n, columns: n,
                        columnMajor: order.flatMap { v.column($0) }))
            }
            for p in 0..<n {
                for q in (p + 1)..<max(n, p + 1) where s[p, q] != 0 {
                    let theta = (s[q, q] - s[p, p]) / (2 * s[p, q])
                    let t = (theta >= 0 ? 1.0 : -1.0) / (abs(theta) + (theta * theta + 1).squareRoot())
                    let cos = 1 / (t * t + 1).squareRoot(), sin = t * cos
                    for k in 0..<n {
                        let kp = s[k, p], kq = s[k, q]
                        s[k, p] = cos * kp - sin * kq
                        s[k, q] = sin * kp + cos * kq
                    }
                    for k in 0..<n {
                        let pk = s[p, k], qk = s[q, k]
                        s[p, k] = cos * pk - sin * qk
                        s[q, k] = sin * pk + cos * qk
                        let vp = v[k, p], vq = v[k, q]
                        v[k, p] = cos * vp - sin * vq
                        v[k, q] = sin * vp + cos * vq
                    }
                }
            }
        }
        throw LinearAlgebraError.factorisationFailed("Jacobi iteration did not converge")
    }
}
