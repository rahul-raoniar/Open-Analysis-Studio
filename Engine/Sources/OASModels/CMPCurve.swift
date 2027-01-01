import Foundation

/// The root and the moments of `CMPTable` for one ν as functions of η = log μ, kept as Chebyshev series on short intervals. Every row
/// with this ν shares them. An interval is halved until its series has settled; where that does not happen, or where the distribution is
/// too wide, there is no series and the caller computes the distribution itself. Docs/Maths.md, section 14, *Cost*.
final class CMPCurve: @unchecked Sendable {
    /// The number of terms, and of functions: log λ, log Z, then the moments.
    fileprivate static let terms = 16, functions = 9
    fileprivate static let width = 0.5, lowest = -40.0
    private static let intervals = 104, deepest = 12

    final class Cell: @unchecked Sendable {
        let low: Double, high: Double
        fileprivate(set) var series: [Double] = []
        fileprivate(set) var halves: (Cell, Cell)?

        fileprivate init(low: Double, high: Double) { (self.low, self.high) = (low, high) }

        /// The interval with a series that holds `eta`, if there is one.
        func holding(_ eta: Double) -> Cell? {
            var cell = self
            while let halves = cell.halves { cell = eta < halves.1.low ? halves.0 : halves.1 }
            return cell.series.isEmpty ? nil : cell
        }

        private func sum(_ series: UnsafePointer<Double>, _ t: Double) -> Double {
            var b1 = 0.0, b2 = 0.0
            var k = CMPCurve.terms - 1
            while k > 0 {
                (b1, b2) = (2 * t * b1 - b2 + series[k], b1)
                k -= 1
            }
            return t * b1 - b2 + series[0]
        }
        private func place(_ eta: Double) -> Double { (2 * eta - low - high) / (high - low) }

        func root(_ eta: Double) -> CMPTable.Root {
            let t = place(eta)
            return series.withUnsafeBufferPointer { s in
                let at = s.baseAddress!, n = CMPCurve.terms
                return CMPTable.Root(tau: sum(at, t), logTotal: sum(at + n, t), variance: sum(at + 2 * n, t))
            }
        }
        func moments(_ eta: Double) -> CMPTable.Moments {
            let t = place(eta)
            return series.withUnsafeBufferPointer { s in
                let at = s.baseAddress!, n = CMPCurve.terms
                func f(_ k: Int) -> Double { sum(at + k * n, t) }
                return CMPTable.Moments(mean: exp(eta), L: f(4), V: f(2), C: f(3), W: f(5), k30: f(6), k21: f(7), k12: f(8))
            }
        }
    }

    let nu: Double
    private let locks: [NSLock]
    /// Whether the series come from those of `CMPSurface`, for models in which many rows have a ν of their own.
    private let readsSurface: Bool

    init(nu: Double, readsSurface: Bool = false) {
        self.nu = nu
        self.readsSurface = readsSurface
        locks = (0..<(readsSurface ? 1 : Self.intervals)).map { _ in NSLock() }
        storage = .allocate(capacity: Self.intervals)
        storage.initialize(repeating: nil, count: Self.intervals)
    }
    /// Each place is only touched while its own lock is held.
    private let storage: UnsafeMutablePointer<Cell?>
    deinit {
        storage.deinitialize(count: Self.intervals)
        storage.deallocate()
    }

    static func place(_ eta: Double) -> Int? {
        let k = ((eta - lowest) / width).rounded(.down)
        return k >= 0 && k < Double(intervals) ? Int(k) : nil
    }
    static var placeCount: Int { intervals }

    func cell(_ place: Int) -> Cell {
        let lock = locks[readsSurface ? 0 : place]
        lock.lock()
        defer { lock.unlock() }
        if let known = storage[place] { return known }
        if readsSurface, let cell = CMPSurface.shared.cell(place, log(nu)) {
            storage[place] = cell
            return cell
        }
        let low = Self.lowest + Double(place) * Self.width, cell = Cell(low: low, high: low + Self.width)
        // With means this large rounding can keep a series from settling. A single row needs too few values there to try.
        if !readsSurface || low < 10 { fill(cell, CMPTable(nu: nu), depth: 0) }
        storage[place] = cell
        return cell
    }

    /// cos(π(j + ½)/n) and the matrix from values at these points to coefficients.
    fileprivate static let nodes: [Double] = (0..<terms).map { cos(.pi * (Double($0) + 0.5) / Double(terms)) }
    fileprivate static let transform: [Double] = (0..<terms).flatMap { k in
        (0..<terms).map { j in (k == 0 ? 1.0 : 2.0) / Double(terms) * cos(.pi * Double(k) * (Double(j) + 0.5) / Double(terms)) }
    }

    /// The functions at the points of one interval, or nil where the distribution is too wide.
    fileprivate static func values(_ low: Double, _ high: Double, _ table: CMPTable) -> [Double]? {
        let n = terms, m = functions
        var values = [Double](repeating: 0, count: m * n), last: (eta: Double, root: CMPTable.Root, bend: Double)?
        for j in 0..<n {
            let eta = (low + high) / 2 + (high - low) / 2 * nodes[j]
            // log λ rises by a = μ/V for each unit of η, and a itself by a(1 − a·k₃₀/V).
            let near = last.map { $0.root.tau + (eta - $0.eta) * (exp($0.eta) / $0.root.variance + (eta - $0.eta) / 2 * $0.bend) }
            guard let root = table.root(mean: exp(eta), near: near), let q = table.moments(root) else { return nil }
            let a = exp(eta) / q.V
            last = (eta, root, a * (1 - a * q.k30 / q.V))
            for (f, value) in [root.tau, root.logTotal, q.V, q.C, q.L, q.W, q.k30, q.k21, q.k12].enumerated() { values[f * n + j] = value }
        }
        return values
    }

    private func fill(_ cell: Cell, _ table: CMPTable, depth: Int) {
        guard let values = Self.values(cell.low, cell.high, table) else { return }
        let n = Self.terms, m = Self.functions
        var series = [Double](repeating: 0, count: m * n), isSettled = true
        for f in 0..<m {
            var largest = 0.0
            for j in 0..<n { largest = max(largest, abs(values[f * n + j])) }
            for k in 0..<n {
                var sum = 0.0
                for j in 0..<n { sum += Self.transform[k * n + j] * values[f * n + j] }
                series[f * n + k] = sum
            }
            let tail = max(abs(series[f * n + n - 1]), abs(series[f * n + n - 2]))
            // Later terms are smaller still.
            let allowed = f < 2 ? 1e-13 * max(1, largest) : 1e-11 * largest
            if tail > allowed { isSettled = false }
        }
        if isSettled {
            cell.series = series
        } else if depth < Self.deepest {
            let middle = (cell.low + cell.high) / 2, halves = (Cell(low: cell.low, high: middle), Cell(low: middle, high: cell.high))
            fill(halves.0, table, depth: depth + 1)
            fill(halves.1, table, depth: depth + 1)
            cell.halves = halves
        }
    }
}

/// The series of `CMPCurve` as functions of ζ = log ν too. They do not depend on the data or the parameters, so all fits share them.
/// They are Chebyshev series in both directions, with 16 terms each. Where one does not settle there is none, and `CMPCurve` makes its own.
final class CMPSurface: @unchecked Sendable {
    static let shared = CMPSurface()
    private static let width = 0.25, lowest = -4.0, intervals = 28, deepest = 5
    /// Each takes 18 KB.
    private static let most = 6_000

    private final class Piece {
        let low: Double, high: Double
        /// For each function, each term in η and each term in ζ.
        var series: [Double] = []
        var halves: (Piece, Piece)?
        init(low: Double, high: Double) { (self.low, self.high) = (low, high) }
    }
    private final class Entry: @unchecked Sendable {
        let lock = NSLock()
        var isKnown = false, piece: Piece?
    }
    private let lock = NSLock()
    private var entries: [Int: Entry] = [:], count = 0

    /// The series of one place of `CMPCurve` at this ζ, or nil if there are none.
    func cell(_ place: Int, _ zeta: Double) -> CMPCurve.Cell? {
        let k = ((zeta - Self.lowest) / Self.width).rounded(.down)
        guard k >= 0, k < Double(Self.intervals) else { return nil }
        let entry = lock.withLock { () -> Entry in
            let key = Int(k) * CMPCurve.placeCount + place
            if let known = entries[key] { return known }
            let new = Entry()
            entries[key] = new
            return new
        }
        let low = Self.lowest + k * Self.width
        let piece = entry.lock.withLock { () -> Piece? in
            if !entry.isKnown {
                (entry.isKnown, entry.piece) = (true, make(place, low))
            }
            return entry.piece
        }
        guard let piece else { return nil }
        let n = CMPCurve.terms, t = 2 * (zeta - low) / Self.width - 1
        var polynomials = [1, t]
        for l in 2..<n { polynomials.append(2 * t * polynomials[l - 1] - polynomials[l - 2]) }
        return cell(piece, polynomials)
    }

    private func cell(_ piece: Piece, _ polynomials: [Double]) -> CMPCurve.Cell {
        let cell = CMPCurve.Cell(low: piece.low, high: piece.high), n = CMPCurve.terms
        if let halves = piece.halves {
            cell.halves = (self.cell(halves.0, polynomials), self.cell(halves.1, polynomials))
            return cell
        }
        var series = [Double](repeating: 0, count: CMPCurve.functions * n)
        piece.series.withUnsafeBufferPointer { all in
            polynomials.withUnsafeBufferPointer { t in
                for k in series.indices {
                    var sum = 0.0
                    for l in 0..<n { sum += all[k * n + l] * t[l] }
                    series[k] = sum
                }
            }
        }
        cell.series = series
        return cell
    }

    private func make(_ place: Int, _ zeta: Double) -> Piece? {
        let low = CMPCurve.lowest + Double(place) * CMPCurve.width
        let tables = CMPCurve.nodes.map { CMPTable(nu: exp(zeta + Self.width * (1 + $0) / 2)) }
        return make(low, low + CMPCurve.width, tables, depth: 0)
    }

    private func make(_ low: Double, _ high: Double, _ tables: [CMPTable], depth: Int) -> Piece? {
        guard lock.withLock({ count += 1; return count <= Self.most }) else { return nil }
        let n = CMPCurve.terms, m = CMPCurve.functions, transform = CMPCurve.transform
        // The values at the points of both directions become terms in η, then in ζ.
        var values = [Double](repeating: 0, count: m * n * n), half = values
        for (l, table) in tables.enumerated() {
            guard let own = CMPCurve.values(low, high, table) else { return nil }
            for k in 0..<(m * n) { values[k * n + l] = own[k] }
        }
        for f in 0..<m {
            for k in 0..<n { for l in 0..<n {
                var sum = 0.0
                for j in 0..<n { sum += transform[k * n + j] * values[(f * n + j) * n + l] }
                half[(f * n + k) * n + l] = sum
            } }
        }
        let piece = Piece(low: low, high: high)
        piece.series = [Double](repeating: 0, count: m * n * n)
        var settles = (eta: true, zeta: true)
        for f in 0..<m {
            let largest = values[(f * n * n)..<((f + 1) * n * n)].reduce(0) { max($0, abs($1)) }
            let allowed = f < 2 ? 1e-13 * max(1, largest) : 1e-11 * largest
            for k in 0..<n { for l in 0..<n {
                var sum = 0.0
                for j in 0..<n { sum += transform[l * n + j] * half[(f * n + k) * n + j] }
                piece.series[(f * n + k) * n + l] = sum
                if abs(sum) > allowed {
                    if k >= n - 2 { settles.eta = false }
                    if l >= n - 2 { settles.zeta = false }
                }
            } }
        }
        if settles.eta && settles.zeta { return piece }
        // A shorter interval of η can also help in ζ, as the narrow peaks of large ν move with both.
        guard depth < Self.deepest else { return nil }
        piece.series = []
        let middle = (low + high) / 2
        guard let first = make(low, middle, tables, depth: depth + 1), let second = make(middle, high, tables, depth: depth + 1) else { return nil }
        piece.halves = (first, second)
        return piece
    }
}

/// The distributions of one ν for one thread: from the curve, if there is one, or computed.
final class CMPSource {
    let table: CMPTable, curve: CMPCurve?
    private var known: [CMPCurve.Cell?]

    init(nu: Double, curve: CMPCurve?) {
        table = CMPTable(nu: nu)
        self.curve = curve
        known = curve == nil ? [] : [CMPCurve.Cell?](repeating: nil, count: CMPCurve.placeCount)
    }

    private func cell(_ eta: Double) -> CMPCurve.Cell? {
        guard let curve, let place = CMPCurve.place(eta) else { return nil }
        if let cell = known[place] { return cell.holding(eta) }
        let cell = curve.cell(place)
        known[place] = cell
        return cell.holding(eta)
    }

    func root(_ eta: Double, near: Double? = nil) -> CMPTable.Root? {
        if let cell = cell(eta) { return cell.root(eta) }
        return table.root(mean: exp(eta), near: near)
    }
    func moments(_ eta: Double, _ root: CMPTable.Root) -> CMPTable.Moments? {
        if let cell = cell(eta) { return cell.moments(eta) }
        return table.moments(root)
    }
    func moments(_ eta: Double) -> CMPTable.Moments? {
        if let cell = cell(eta) { return cell.moments(eta) }
        return table.root(mean: exp(eta)).flatMap(table.moments)
    }
}
