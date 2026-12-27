/// A dense matrix stored column by column (the layout BLAS and LAPACK expect).
public struct Matrix: Equatable, Sendable {
    public let rows: Int
    public let columns: Int
    public internal(set) var storage: [Double]

    public init(rows: Int, columns: Int, columnMajor storage: [Double]) {
        precondition(rows >= 0 && columns >= 0 && storage.count == rows * columns,
                     "storage does not match the matrix dimensions")
        self.rows = rows
        self.columns = columns
        self.storage = storage
    }

    public init(rows: Int, columns: Int, repeating value: Double = 0) {
        self.init(rows: rows, columns: columns,
                  columnMajor: Array(repeating: value, count: rows * columns))
    }

    /// Builds a matrix from its columns, which must all have the same length.
    public init(columns: [[Double]]) {
        let rows = columns.first?.count ?? 0
        precondition(columns.allSatisfy { $0.count == rows }, "columns differ in length")
        self.init(rows: rows, columns: columns.count, columnMajor: columns.flatMap { $0 })
    }

    /// Builds an n×1 matrix.
    public init(vector: [Double]) {
        self.init(rows: vector.count, columns: 1, columnMajor: vector)
    }

    public static func identity(_ n: Int) -> Matrix {
        var m = Matrix(rows: n, columns: n)
        for i in 0..<n { m[i, i] = 1 }
        return m
    }

    @inline(__always)
    public subscript(row: Int, column: Int) -> Double {
        get {
            precondition(row >= 0 && row < rows && column >= 0 && column < columns)
            return storage[column * rows + row]
        }
        set {
            precondition(row >= 0 && row < rows && column >= 0 && column < columns)
            storage[column * rows + row] = newValue
        }
    }

    public func column(_ j: Int) -> [Double] {
        Array(storage[(j * rows)..<((j + 1) * rows)])
    }

    public var diagonal: [Double] { (0..<min(rows, columns)).map { self[$0, $0] } }

    public var transposed: Matrix {
        var t = Matrix(rows: columns, columns: rows)
        for j in 0..<columns { for i in 0..<rows { t[j, i] = self[i, j] } }
        return t
    }
}

extension Matrix: Codable {
    private enum CodingKeys: CodingKey { case rows, columns, storage }

    public init(from decoder: any Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        let rows = try values.decode(Int.self, forKey: .rows), columns = try values.decode(Int.self, forKey: .columns), storage = try values.decode([Double].self, forKey: .storage)
        let size = rows.multipliedReportingOverflow(by: columns)
        guard rows >= 0, columns >= 0, !size.overflow, storage.count == size.partialValue else {
            throw DecodingError.dataCorruptedError(forKey: .storage, in: values, debugDescription: "The numbers do not match the size of the matrix.")
        }
        self.init(rows: rows, columns: columns, columnMajor: storage)
    }
}
