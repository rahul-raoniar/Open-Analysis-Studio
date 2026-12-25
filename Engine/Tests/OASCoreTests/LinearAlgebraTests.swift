import Testing
@testable import OASCore

let backends: [any LinearAlgebraBackend] = {
    #if canImport(Accelerate)
    [AccelerateBackend(), PureSwiftBackend()]
    #else
    [PureSwiftBackend()]
    #endif
}()

func largestDifference(_ a: Matrix, _ b: Matrix) -> Double {
    guard a.rows == b.rows, a.columns == b.columns else { return .infinity }
    return zip(a.storage, b.storage).reduce(0) { max($0, abs($1.0 - $1.1)) }
}

/// Reproducible pseudo-random numbers in (−1, 1).
struct TestRandom {
    var state: UInt64 = 42
    mutating func next() -> Double {
        state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return Double(state >> 11) / Double(1 << 52) - 1
    }
    mutating func matrix(_ rows: Int, _ columns: Int) -> Matrix {
        Matrix(rows: rows, columns: columns, columnMajor: (0..<(rows * columns)).map { _ in next() })
    }
}

@Suite struct LinearAlgebraTests {
    @Test(arguments: backends) func multiplyKnownValues(backend: any LinearAlgebraBackend) {
        let a = Matrix(columns: [[1, 4], [2, 5], [3, 6]])
        let b = Matrix(columns: [[7, 9, 11], [8, 10, 12]])
        #expect(backend.multiply(a, transposeA: false, b, transposeB: false)
                == Matrix(columns: [[58, 139], [64, 154]]))
        #expect(backend.multiply(a, transposeA: true, b, transposeB: true)
                == backend.multiply(b, transposeA: false, a, transposeB: false).transposed)
    }

    @Test(arguments: backends) func choleskyRebuildsMatrix(backend: any LinearAlgebraBackend) throws {
        var random = TestRandom()
        let x = random.matrix(40, 8)
        let a = backend.multiply(x, transposeA: true, x, transposeB: false)
        let l = try #require(backend.cholesky(a))
        #expect(largestDifference(backend.multiply(l, transposeA: false, l, transposeB: true), a) < 1e-12)
        #expect(backend.cholesky(Matrix(columns: [[1, 2], [2, 1]])) == nil)
    }

    @Test(arguments: backends, [(true, true), (true, false), (false, true), (false, false)])
    func triangularSolve(backend: any LinearAlgebraBackend, options: (lower: Bool, transpose: Bool)) {
        var random = TestRandom()
        var t = random.matrix(7, 7)
        for j in 0..<7 {
            for i in 0..<7 where options.lower ? i < j : i > j { t[i, j] = 0 }
            t[j, j] = 3
        }
        let b = random.matrix(7, 3)
        let x = backend.solveTriangular(t, lower: options.lower, transpose: options.transpose, b)
        #expect(largestDifference(
            backend.multiply(t, transposeA: options.transpose, x, transposeB: false), b) < 1e-12)
    }

    @Test(arguments: backends) func pivotedQRIsConsistent(backend: any LinearAlgebraBackend) throws {
        var random = TestRandom()
        let x = random.matrix(30, 6), b = random.matrix(30, 2)
        let qr = try backend.pivotedQR(x, applyingTransposedQTo: b)
        #expect(qr.pivots.sorted() == Array(0..<6))
        // RᵀR = (XP)ᵀ(XP) and Rᵀ(Qᵀb) = (XP)ᵀb.
        let xp = Matrix(columns: qr.pivots.map { x.column($0) })
        #expect(largestDifference(
            backend.multiply(qr.r, transposeA: true, qr.r, transposeB: false),
            backend.multiply(xp, transposeA: true, xp, transposeB: false)) < 1e-12)
        #expect(largestDifference(
            backend.multiply(qr.r, transposeA: true, qr.qTransposeB, transposeB: false),
            backend.multiply(xp, transposeA: true, b, transposeB: false)) < 1e-12)
    }

    @Test(arguments: backends) func eigenDecomposition(backend: any LinearAlgebraBackend) throws {
        var random = TestRandom()
        let x = random.matrix(9, 9)
        let a = backend.multiply(x, transposeA: true, x, transposeB: false)
        let (values, v) = try backend.symmetricEigen(a)
        #expect(values == values.sorted())
        var scaled = v
        for j in 0..<9 { for i in 0..<9 { scaled[i, j] *= values[j] } }
        #expect(largestDifference(backend.multiply(scaled, transposeA: false, v, transposeB: true), a) < 1e-11)
    }

    @Test(arguments: backends) func inverseSurvivesVeryDifferentScales(backend: any LinearAlgebraBackend) throws {
        // Like an information matrix with traffic volume (1e10) beside a small rate (1e-8).
        let a = Matrix(columns: [[2e10, 3], [3, 5e-8]])
        let inverse = try LinearAlgebra.inversePositiveDefinite(a, backend: backend)
        let determinant = 2e10 * 5e-8 - 9
        #expect(abs(inverse[0, 0] / (5e-8 / determinant) - 1) < 1e-12)
        #expect(abs(inverse[0, 1] / (-3 / determinant) - 1) < 1e-12)
        #expect(abs(inverse[1, 1] / (2e10 / determinant) - 1) < 1e-12)
    }

    @Test(arguments: backends) func singularMatricesAreRefused(backend: any LinearAlgebraBackend) {
        #expect(throws: LinearAlgebraError.self) {
            try LinearAlgebra.inversePositiveDefinite(Matrix(columns: [[1, 1], [1, 1]]), backend: backend)
        }
    }

    @Test(arguments: backends) func leastSquaresNamesCollinearColumns(backend: any LinearAlgebraBackend) throws {
        var random = TestRandom()
        let a = (0..<20).map { _ in random.next() }, b = (0..<20).map { _ in random.next() * 1e5 }
        let one = [Double](repeating: 1, count: 20)
        let y = zip(a, b).map { 2 + 3 * $0 - 4e-5 * $1 }

        guard case .solved(let fit) = try LinearAlgebra.leastSquares(
            x: Matrix(columns: [one, a, b]), y: y, backend: backend) else {
            Issue.record("a full-rank design was called collinear")
            return
        }
        #expect(abs(fit.coefficients[0] - 2) < 1e-12)
        #expect(abs(fit.coefficients[1] - 3) < 1e-12)
        #expect(abs(fit.coefficients[2] + 4e-5) < 1e-16)

        let sum = zip(a, b).map { $0 + $1 / 1e5 }
        guard case .collinear(let columns) = try LinearAlgebra.leastSquares(
            x: Matrix(columns: [one, a, b, sum]), y: y, backend: backend) else {
            Issue.record("collinearity was not detected")
            return
        }
        #expect(columns.count == 1 && columns[0] > 0)
    }
}
