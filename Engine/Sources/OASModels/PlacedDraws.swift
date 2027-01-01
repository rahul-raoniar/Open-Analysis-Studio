import Foundation
import OASCore

/// The numbers a model with random parameters is simulated with. Docs/Maths.md, section 10.
public enum DrawKind: String, Sendable, Codable {
    /// Halton draws of the random terms themselves.
    case halton
    /// Scrambled Sobol draws, most of them placed around the values that fit each unit.
    case placed
}

/// Draws of the random terms w for one unit after another.
protocol DrawSource: Sendable {
    /// Draws for each unit.
    var count: Int { get }
    var units: Int { get }
    /// The first `draws` draws of a unit, one coefficient after another, and the logarithm of the weight of each draw.
    func fill(_ w: UnsafeMutablePointer<Double>, weights: UnsafeMutablePointer<Double>, draws: Int, _ entries: [RandomParameterStructure.Entry], unit: Int)
}

extension HaltonDraws: DrawSource {
    func fill(_ w: UnsafeMutablePointer<Double>, weights: UnsafeMutablePointer<Double>, draws: Int, _ entries: [RandomParameterStructure.Entry], unit: Int) {
        for (a, entry) in entries.enumerated() {
            fill(UnsafeMutableBufferPointer(start: w + a * draws, count: draws), position: entry.position, unit: unit)
        }
        for d in 0..<draws { weights[d] = 0 }
    }
}

func drawSource(_ structure: RandomParameterStructure, units: Int) -> any DrawSource {
    structure.kind == .placed ? SobolDraws(structure, units: units) : HaltonDraws(structure, units: units)
}

extension CoefficientDistribution {
    /// w = T(v) for a standard normal v, and its slope; (121).
    func term(_ v: Double) -> (value: Double, slope: Double) {
        switch self {
        case .normal, .lognormal, .negativeLognormal: return (v, 1)
        case .uniform:
            let width = 3.0.squareRoot()
            return (width * (Distributions.normalCDF(v) - Distributions.normalCDF(-v)), 2 * width * Distributions.normalDensity(v))
        case .triangular:
            let root = (2 * Distributions.normalCDF(-abs(v))).squareRoot(), width = 6.0.squareRoot()
            return (width * (v < 0 ? root - 1 : 1 - root), width * Distributions.normalDensity(v) / max(root, 1e-300))
        }
    }
}

/// Park & Miller (1988). Only used to choose a scrambling.
private struct Lehmer {
    var x: Int
    init(seed: Int, dimension: Int) {
        x = 1_000_003 * seed + 7919 * (dimension + 1)
        for _ in 0..<10 { _ = below(1) }
    }
    mutating func below(_ n: Int) -> Int {
        x = 16807 * x % 2_147_483_647
        return x * n / 2_147_483_647
    }
}

/// One coordinate of a Sobol sequence, with the scrambling of Matoušek (1998): a random lower triangular matrix of bits and a random shift.
struct ScrambledSobol: Sendable {
    static let bits = 30
    /// Joe & Kuo (2008), dimensions 2 to 10: the degree and the coefficients of the polynomial, and the first direction numbers.
    private static let numbers: [(degree: Int, polynomial: Int, first: [Int])] = [
        (1, 0, [1]), (2, 1, [1, 3]), (3, 1, [1, 3, 1]), (3, 2, [1, 1, 1]), (4, 1, [1, 1, 3, 3]), (4, 4, [1, 3, 5, 13]),
        (5, 2, [1, 1, 5, 5, 17]), (5, 4, [1, 1, 5, 5, 5]), (5, 7, [1, 1, 7, 11, 19]),
    ]
    private let directions: [Int], shift: Int

    init(dimension: Int, seed: Int) {
        let b = Self.bits
        var random = Lehmer(seed: seed, dimension: dimension), rows: [Int] = [], shift = 0
        for r in 0..<b {
            var row = 1 << (b - 1 - r)
            for c in 0..<r { row += random.below(2) << (b - 1 - c) }
            rows.append(row)
        }
        for k in 0..<b { shift += random.below(2) << k }
        directions = Self.directions(dimension).map { v in
            var out = 0
            for r in 0..<b where (rows[r] & v).nonzeroBitCount % 2 == 1 { out |= 1 << (b - 1 - r) }
            return out
        }
        self.shift = shift
    }

    private static func directions(_ dimension: Int) -> [Int] {
        guard dimension > 0 else { return (0..<bits).map { 1 << (bits - 1 - $0) } }
        let (s, polynomial, first) = numbers[dimension - 1]
        var v = (0..<s).map { first[$0] << (bits - 1 - $0) }
        for i in s..<bits {
            var new = v[i - s] ^ (v[i - s] >> s)
            for k in 1..<s where polynomial >> (s - 1 - k) & 1 == 1 { new ^= v[i - k] }
            v.append(new)
        }
        return v
    }

    func element(_ t: Int) -> Double {
        var t = t & (1 << Self.bits - 1), x = shift
        while t > 0 {
            x ^= directions[t.trailingZeroBitCount]
            t &= t - 1
        }
        return (Double(x) + 0.5) / Double(1 << Self.bits)
    }
}

/// One coordinate of a Halton sequence with a random permutation of the digits at every place (Owen, 2017).
struct ScrambledHalton: Sendable {
    static let primes = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]
    private let prime: Int, tables: [[Double]], middle: Double

    init(dimension: Int, seed: Int) {
        let p = Self.primes[dimension]
        var random = Lehmer(seed: seed, dimension: dimension), tables: [[Double]] = [], power = 1, place = 1 / Double(p)
        // Until a place is worth less than 2⁻⁴⁰.
        while power < 1 << 40 {
            var digits = Array(0..<p)
            for i in stride(from: p - 1, to: 0, by: -1) { digits.swapAt(i, random.below(i + 1)) }
            tables.append(digits.map { Double($0) * place })
            power *= p
            place /= Double(p)
        }
        prime = p
        self.tables = tables
        // The middle of the last cell, so that 0 never occurs.
        middle = 0.5 / Double(power)
    }

    func element(_ t: Int) -> Double {
        var t = t, value = middle
        for table in tables {
            value += table[t % prime]
            t /= prime
        }
        return value
    }
}

/// Standard normal numbers from scrambled Sobol sequences, each unit with its own stretch, and from scrambled Halton sequences for finding
/// the places. As a source of draws they stay where they are, which is what averages over the population need.
final class SobolDraws: DrawSource {
    static let seed = 1, placingSeed = 77
    /// Draws with which the places are improved.
    static let placingCount = 512

    let count: Int, units: Int
    private let sobol: [Int: ScrambledSobol], halton: [Int: ScrambledHalton]
    /// All numbers by position, or nothing if they would take more than 200 MB.
    private let stored: [Int: [Double]], storedPlacing: [Int: [Double]]

    init(_ structure: RandomParameterStructure, units: Int) {
        let count = structure.draws, positions = structure.entries.map(\.position), placing = Self.placingCount
        let sobol = Dictionary(uniqueKeysWithValues: positions.map { ($0, ScrambledSobol(dimension: $0, seed: Self.seed)) })
        let halton = Dictionary(uniqueKeysWithValues: positions.map { ($0, ScrambledHalton(dimension: $0, seed: Self.placingSeed)) })
        (self.count, self.units, self.sobol, self.halton) = (count, units, sobol, halton)
        func all(_ count: Int, _ element: @escaping (Int, Int) -> Double) -> [Int: [Double]] {
            guard count * units * positions.count <= 25_000_000 else { return [:] }
            return Dictionary(uniqueKeysWithValues: positions.map { position in
                (position, Parallel.map(units, cost: 20 * count) { unit in
                    (0..<count).map { Distributions.fastNormalQuantile(element(position, unit * count + $0)) }
                }.flatMap { $0 })
            })
        }
        stored = all(count) { sobol[$0]!.element($1) }
        storedPlacing = all(placing) { halton[$0]!.element($1) }
    }

    /// The first `draws` numbers of a unit.
    func normals(_ buffer: UnsafeMutablePointer<Double>, draws: Int, position: Int, unit: Int) {
        if let all = stored[position] {
            all.withUnsafeBufferPointer { for d in 0..<draws { buffer[d] = $0[unit * count + d] } }
        } else {
            let sequence = sobol[position]!
            for d in 0..<draws { buffer[d] = Distributions.fastNormalQuantile(sequence.element(unit * count + d)) }
        }
    }

    func placingNormals(_ buffer: UnsafeMutablePointer<Double>, position: Int, unit: Int) {
        let count = Self.placingCount
        if let all = storedPlacing[position] {
            all.withUnsafeBufferPointer { for d in 0..<count { buffer[d] = $0[unit * count + d] } }
        } else {
            let sequence = halton[position]!
            for d in 0..<count { buffer[d] = Distributions.fastNormalQuantile(sequence.element(unit * count + d)) }
        }
    }

    func fill(_ w: UnsafeMutablePointer<Double>, weights: UnsafeMutablePointer<Double>, draws: Int, _ entries: [RandomParameterStructure.Entry], unit: Int) {
        for (a, entry) in entries.enumerated() {
            let own = w + a * draws
            normals(own, draws: draws, position: entry.position, unit: unit)
            PlacedDraws.transform(own, draws, entry.distribution)
        }
        for d in 0..<draws { weights[d] = 0 }
    }
}

/// Where the draws of one unit are placed: a normal distribution with this mean and Cholesky factor, row by row; (122).
struct DrawPlace: Sendable {
    /// Wider than the curvature at the peak says, because too narrow is worse than too wide.
    static let wider = 1.2
    /// One draw in so many stays where it was.
    static let staying = 4

    var mean: [Double], factor: [Double]

    /// Turns standard normal numbers, one coefficient after another, into draws of (122), and gives the logarithm of their weights; (123).
    func move(_ z: UnsafeMutablePointer<Double>, weights: UnsafeMutablePointer<Double>, draws: Int) {
        let k = mean.count, stay = draws / Self.staying
        let share = log(Double(stay) / Double(draws)), other = log(1 - Double(stay) / Double(draws))
        var logs = 0.0
        for a in 0..<k { logs += log(factor[a * k + a]) }
        withUnsafeTemporaryAllocation(of: Double.self, capacity: k) { old in
            for d in 0..<draws {
                var own = 0.0, near = 0.0
                if d < stay {
                    for a in 0..<k {
                        let v = z[a * draws + d]
                        own += v * v
                        var rest = v - mean[a]
                        for b in 0..<a { rest -= factor[a * k + b] * old[b] }
                        old[a] = rest / factor[a * k + a]
                        near += old[a] * old[a]
                    }
                } else {
                    for a in 0..<k {
                        old[a] = z[a * draws + d]
                        near += old[a] * old[a]
                    }
                    for a in 0..<k {
                        var v = mean[a]
                        for b in 0...a { v += factor[a * k + b] * old[b] }
                        z[a * draws + d] = v
                        own += v * v
                    }
                }
                let first = share - own / 2, second = other - near / 2 - logs, top = max(first, second)
                weights[d] = -own / 2 - top - log1p(exp(min(first, second) - top))
            }
        }
    }
}

/// Draws around the values that fit each unit, for certain parameters of a model.
struct PlacedDraws: DrawSource {
    let base: SobolDraws
    let places: [DrawPlace]
    var count: Int { base.count }
    var units: Int { base.units }

    func fill(_ w: UnsafeMutablePointer<Double>, weights: UnsafeMutablePointer<Double>, draws: Int, _ entries: [RandomParameterStructure.Entry], unit: Int) {
        for (a, entry) in entries.enumerated() { base.normals(w + a * draws, draws: draws, position: entry.position, unit: unit) }
        places[unit].move(w, weights: weights, draws: draws)
        for (a, entry) in entries.enumerated() { Self.transform(w + a * draws, draws, entry.distribution) }
    }

    static func transform(_ v: UnsafeMutablePointer<Double>, _ draws: Int, _ distribution: CoefficientDistribution) {
        guard distribution == .uniform || distribution == .triangular else { return }
        for d in 0..<draws { v[d] = distribution.term(v[d]).value }
    }
}

/// The log-likelihood of the rows of one unit as a function of its own random parts, one for each random coefficient. Used by one thread.
protocol UnitCurve: AnyObject {
    func move(to unit: Int)
    func value(_ parts: UnsafePointer<Double>) -> Double
    /// Adds the gradient, and minus the second derivatives, of which none may be below zero in any direction.
    func add(_ parts: UnsafePointer<Double>, gradient: inout [Double], curvature: inout [Double])
}

/// Finds the places of the draws; (124) and (125).
struct DrawPlacer {
    let base: SobolDraws
    let entries: [RandomParameterStructure.Entry]
    /// m of the lognormal coefficients, and Γ.
    let means: [Double], factor: [[Double]]

    /// The random part of each coefficient, and its derivatives in v.
    private func parts(_ v: UnsafePointer<Double>, _ parts: UnsafeMutablePointer<Double>, slopes: UnsafeMutablePointer<Double>? = nil) {
        let k = entries.count
        withUnsafeTemporaryAllocation(of: (value: Double, slope: Double).self, capacity: k) { terms in
            for a in 0..<k { terms[a] = entries[a].distribution.term(v[a]) }
            for a in 0..<k {
                var sum = 0.0
                for b in 0...a { sum += factor[a][b] * terms[b].value }
                var scale = 1.0
                if entries[a].distribution.isLognormal {
                    sum = entries[a].distribution.sign * exp(means[a] + sum)
                    scale = sum
                }
                parts[a] = sum
                guard let slopes else { continue }
                for b in 0..<k { slopes[a * k + b] = b <= a ? scale * factor[a][b] * terms[b].slope : 0 }
            }
        }
    }

    func find(cost: Int, _ makeCurve: () -> any UnitCurve) -> PlacedDraws {
        let size = UnitSums.size, units = base.units
        let places = Parallel.map((units + size - 1) / size, cost: cost) { piece in
            let curve = makeCurve()
            return (piece * size..<min(units, (piece + 1) * size)).map { unit in
                curve.move(to: unit)
                return place(curve, unit)
            }
        }
        return PlacedDraws(base: base, places: places.flatMap { $0 })
    }

    private func place(_ curve: any UnitCurve, _ unit: Int) -> DrawPlace {
        var place = peak(curve)
        let k = entries.count, count = SobolDraws.placingCount
        var v = [Double](repeating: 0, count: k * count), g = [Double](repeating: 0, count: count)
        var own = [Double](repeating: 0, count: k), part = own
        for _ in 0..<2 {
            v.withUnsafeMutableBufferPointer { v in
                g.withUnsafeMutableBufferPointer { g in
                    let v = v.baseAddress!, g = g.baseAddress!
                    for (a, entry) in entries.enumerated() { base.placingNormals(v + a * count, position: entry.position, unit: unit) }
                    place.move(v, weights: g, draws: count)
                    for d in 0..<count {
                        for a in 0..<k { own[a] = v[a * count + d] }
                        parts(own, &part)
                        let value = curve.value(part)
                        g[d] = value.isNaN ? -.infinity : g[d] + value
                    }
                }
            }
            renew(&place, v, g)
        }
        return place
    }

    /// The peak of g(v) − v′v/2, and its width.
    private func peak(_ curve: any UnitCurve) -> DrawPlace {
        let k = entries.count
        var v = [Double](repeating: 0, count: k), part = v, slopes = [Double](repeating: 0, count: k * k)
        func height(_ v: [Double]) -> Double {
            parts(v, &part)
            return curve.value(part) - v.reduce(0) { $0 + $1 * $1 } / 2
        }
        /// The gradient, and the Cholesky factor of (124).
        func derivatives() -> (gradient: [Double], factor: [Double])? {
            parts(v, &part, slopes: &slopes)
            var gradient = [Double](repeating: 0, count: k), curvature = slopes.map { _ in 0.0 }
            curve.add(part, gradient: &gradient, curvature: &curvature)
            var all = v.map { -$0 }, h = curvature.map { _ in 0.0 }
            for a in 0..<k {
                for l in 0..<k { all[l] += slopes[a * k + l] * gradient[a] }
                for b in 0..<k {
                    let c = curvature[a * k + b]
                    guard c != 0 else { continue }
                    for l in 0..<k { for m in 0...l { h[l * k + m] += slopes[a * k + l] * c * slopes[b * k + m] } }
                }
            }
            for l in 0..<k { h[l * k + l] += 1 }
            guard all.allSatisfy(\.isFinite), let factor = Self.cholesky(h, k) else { return nil }
            return (all, factor)
        }
        var now = height(v)
        for _ in 0..<100 {
            guard now.isFinite, let (gradient, l) = derivatives() else { break }
            let step = Self.solve(l, gradient, k)
            var share = 1.0, next = v, found = false
            for _ in 0..<30 {
                next = zip(v, step).map { $0 + share * $1 }
                let value = height(next)
                if value >= now - 1e-12 { (now, found) = (value, true); break }
                share /= 2
            }
            guard found else { break }
            v = next
            if share * step.reduce(0, { max($0, abs($1)) }) < 1e-10 { break }
        }
        var place = DrawPlace(mean: v, factor: (0..<(k * k)).map { $0 % (k + 1) == 0 ? DrawPlace.wider : 0 })
        if let (_, l) = derivatives() {
            var inverse = l
            for a in 0..<k {
                let column = Self.solve(l, (0..<k).map { $0 == a ? DrawPlace.wider * DrawPlace.wider : 0 }, k)
                for b in 0..<k { inverse[b * k + a] = column[b] }
            }
            if let factor = Self.cholesky(inverse, k) { place.factor = factor }
        }
        return place
    }

    /// (125), from draws with these log weights.
    private func renew(_ place: inout DrawPlace, _ v: [Double], _ g: [Double]) {
        let k = entries.count, count = g.count, top = g.max()!
        guard top.isFinite else { return }
        let raw = g.map { exp($0 - top) }, total = raw.reduce(0, +), share = raw.map { $0 / total }
        let effective = 1 / share.reduce(0) { $0 + $1 * $1 }, trust = effective / (effective + 2 * Double(k))
        var mean = [Double](repeating: 0, count: k), spread = [Double](repeating: 0, count: k * k)
        for a in 0..<k { for d in 0..<count { mean[a] += share[d] * v[a * count + d] } }
        for a in 0..<k {
            for b in 0...a {
                var own = 0.0, old = 0.0
                for d in 0..<count { own += share[d] * (v[a * count + d] - mean[a]) * (v[b * count + d] - mean[b]) }
                for l in 0...b { old += place.factor[a * k + l] * place.factor[b * k + l] }
                spread[a * k + b] = trust * own * DrawPlace.wider * DrawPlace.wider + (1 - trust) * old
            }
        }
        guard mean.allSatisfy(\.isFinite), let factor = Self.cholesky(spread, k) else { return }
        place = DrawPlace(mean: zip(mean, place.mean).map { trust * $0 + (1 - trust) * $1 }, factor: factor)
    }

    // MARK: Small matrices, row by row

    /// The lower factor, from the lower half.
    static func cholesky(_ s: [Double], _ k: Int) -> [Double]? {
        var l = [Double](repeating: 0, count: k * k)
        for i in 0..<k {
            for j in 0...i {
                var rest = s[i * k + j]
                for m in 0..<j { rest -= l[i * k + m] * l[j * k + m] }
                if i == j {
                    guard rest > 0, rest.isFinite else { return nil }
                    l[i * k + i] = rest.squareRoot()
                } else { l[i * k + j] = rest / l[j * k + j] }
            }
        }
        return l
    }

    /// Solves LL′x = b.
    private static func solve(_ l: [Double], _ b: [Double], _ k: Int) -> [Double] {
        var x = b
        for i in 0..<k {
            for j in 0..<i { x[i] -= l[i * k + j] * x[j] }
            x[i] /= l[i * k + i]
        }
        for i in stride(from: k - 1, through: 0, by: -1) {
            for j in (i + 1)..<max(k, i + 1) { x[i] -= l[j * k + i] * x[j] }
            x[i] /= l[i * k + i]
        }
        return x
    }
}

extension Estimator {
    /// Steps with the same places, and the share of effective draws below which a step is only taken halfway.
    static let stepsPerPlacing = 10, leastShare = 0.2
    /// How much simulated log-likelihoods with different places can differ by chance.
    static let placedSlack = 0.5

    /// The last part of a climb: steps with one Hessian, each with new places, until the places belong to the estimates
    /// as closely as `limit`, in standard errors. New places can push the estimates back and forth, so the last few steps are combined into a shorter one (Anderson, 1965).
    /// Nothing if the steps do not get short.
    private func settle(_ optimizer: Optimizer, _ objective: any DrawObjective, from start: OptimizationResult,
                        _ target: (any DrawObjective) -> DirectObjective, _ full: ([Double]) -> [Double], limit: Double) -> OptimizationResult? {
        let n = start.parameters.count, memory = 6
        // The Hessian only shapes the steps, not where they end. With few draws for some unit it can fail to be negative definite,
        // and gets a ridge.
        var information = start.hessian, covariance: Matrix?
        for i in 0..<n { for j in 0..<n { information[i, j] = -information[i, j] } }
        guard information.storage.allSatisfy(\.isFinite) else { return nil }
        let diagonal = information.diagonal
        for ridge in [0, 0.01, 0.1, 1] where covariance == nil {
            for i in 0..<n { information[i, i] = diagonal[i] + ridge * abs(diagonal[i]) }
            covariance = try? LinearAlgebra.inversePositiveDefinite(information, backend: backend)
        }
        guard let covariance else { return nil }
        /// The product of two steps in standard errors.
        func product(_ a: [Double], _ b: [Double]) -> Double {
            var sum = 0.0
            for i in 0..<n { for j in 0..<n { sum += a[i] * information[i, j] * b[j] } }
            return sum
        }
        var p = start.parameters, points: [[Double]] = [], steps: [[Double]] = [], shortest = Double.infinity
        for turn in 0..<60 {
            if isCancelled() || optimizer.shouldStop(p) { return nil }
            let placed = target(objective.placed(at: full(p))), gradient = placed.gradient(at: p)
            guard gradient.allSatisfy(\.isFinite) else { return nil }
            let step = (0..<n).map { i in (0..<n).reduce(0) { $0 + covariance[i, $1] * gradient[$1] } }
            let length = max(0, product(step, step)).squareRoot()
            if length < limit || length < 100 * limit && turn > 30 {
                var end = optimizer
                end.method = .newtonRaphson
                let result = end.maximize(placed, from: p)
                return result.converged ? result : nil
            }
            // The first steps can go too far, which the later ones make good.
            guard length < (turn == 0 ? 2 : 10), length < 20 * shortest else { return nil }
            shortest = min(shortest, length)
            // The value is not computed here, only that there was a step.
            progress?.step(nil)
            points.append(p)
            steps.append(step)
            if points.count > memory { points.removeFirst(); steps.removeFirst() }
            p = zip(p, step).map(+)
            let m = points.count - 1
            guard m > 0 else { continue }
            // How much of each earlier change leaves the shortest step.
            let changes = (0..<m).map { k in zip(steps[k + 1], steps[k]).map(-) }
            let moves = (0..<m).map { k in zip(points[k + 1], points[k]).map(-) }
            var a = Matrix(rows: m, columns: m)
            for k in 0..<m { for l in 0..<m { a[k, l] = product(changes[k], changes[l]) } }
            for k in 0..<m { a[k, k] *= 1 + 1e-10 }
            guard let l = backend.cholesky(a) else { continue }
            let half = backend.solveTriangular(l, lower: true, transpose: false, Matrix(vector: changes.map { product($0, step) }))
            let shares = backend.solveTriangular(l, lower: true, transpose: true, half).storage
            guard shares.allSatisfy(\.isFinite) else { continue }
            for k in 0..<m { for i in 0..<n { p[i] -= shares[k] * (moves[k][i] + changes[k][i]) } }
        }
        return nil
    }

    /// One climb of a simulated likelihood. Placed draws are placed again after every few steps, until nothing changes. With `isExact` this
    /// goes on until the places belong to the estimates to the last digits, so that the result does not depend on the way there.
    /// With `isRough` it ends near the top. `free` are the parameters that move, and `point` holds the others.
    func maximize(_ optimizer: Optimizer, _ objective: any DrawObjective, from start: [Double], point: [Double]? = nil, free: [Int]? = nil,
                  isExact: Bool = false, isRough: Bool = false) -> OptimizationResult {
        func full(_ p: [Double]) -> [Double] {
            guard var all = point, let free else { return p }
            for (k, value) in zip(free, p) { all[k] = value }
            return all
        }
        func target(_ objective: any DrawObjective) -> DirectObjective {
            guard family.isCMP else {
                guard let point, let free else { return DirectObjective(objective) }
                return DirectObjective(RestrictedObjective(base: objective, point: point, free: free))
            }
            let inner = point.flatMap { point in free.map { DirectObjective(RestrictedObjective(base: objective, point: point, free: $0)) } } ?? DirectObjective(objective)
            return DirectObjective(SteadySteps(base: inner) { objective.allows(from: full($0), to: full($1)) })
        }
        guard objective.usesPlaces else { return optimizer.maximize(target(objective), from: start) }
        var p = start, last = -Double.infinity, lastDistance = Double.infinity, iterations = 0
        var result: OptimizationResult!, unfinished: [Double] = [], flatRounds = 0
        let curvature = Optimizer.Curvature()
        /// Notes a round that ended before the top. Where the top is flat or narrow this can
        /// go on without getting there, and the other method is tried.
        func isLost(at value: Double) -> Bool {
            unfinished.append(value)
            if flatRounds > 0 || unfinished.count > 5 && unfinished.suffix(3).max()! < unfinished.dropLast(3).max()! + 0.1 { flatRounds += 1 }
            return flatRounds > 12
        }
        for _ in 0..<(isRough ? 25 : 80) {
            let placed = objective.placed(at: full(p)), first = p
            let least = Self.leastShare * Double(objective.draws), before = placed.effectiveDraws(at: full(p))
            var climb = optimizer, previous = p, halfway: [Double]?
            climb.maxIterations = Self.stepsPerPlacing
            climb.curvature = curvature
            if flatRounds > 0 { climb.method = optimizer.method == .bfgs ? .newtonRaphson : .bfgs }
            climb.shouldStop = { x in
                if optimizer.shouldStop(x) { return true }
                guard x != previous else { return false }
                // The draws no longer fit some unit, so what is seen from here cannot be trusted.
                if zip(placed.effectiveDraws(at: full(x)), before).contains(where: { $0 < least && $0 < $1 / 2 }) {
                    halfway = zip(previous, x).map { ($0 + $1) / 2 }
                    return true
                }
                previous = x
                return false
            }
            result = climb.maximize(target(placed), from: p)
            iterations += result.iterations
            result.iterations = iterations
            if result.status == .cancelled || isCancelled() { return result }
            if let halfway, result.status == .stopped, !optimizer.shouldStop(result.parameters) {
                p = halfway
                last = -.infinity
                // If the rounds end here, this is where the climb has come to.
                result.parameters = p
                result.status = .iterationLimit
                // A rough climb that no longer rises is as near the top as its few draws can tell.
                if isRough, unfinished.count > 4, result.value < unfinished[unfinished.count - 5] + 1 { return result }
                // Where one unit says a lot about its coefficients, even a tiny step can be too long for its draws. Close to the top the
                // climb then ends with new places for every step.
                if !isRough, let before = unfinished.last, abs(result.value - before) < 2 {
                    let near = target(objective.placed(at: full(p)))
                    let here = OptimizationResult(status: .converged, parameters: p, value: near.value(at: p), gradient: near.gradient(at: p),
                                                  hessian: near.hessian(at: p), iterations: 0)
                    if var end = settle(optimizer, objective, from: here, target, full, limit: isExact ? 1e-9 : 1e-3) {
                        iterations += end.iterations
                        end.iterations = iterations
                        return end
                    }
                }
                if isLost(at: result.value) { return result }
                continue
            }
            p = result.parameters
            guard result.converged else {
                guard result.status == .iterationLimit else { return result }
                last = -.infinity
                if isLost(at: result.value) { return result }
                continue
            }
            // How far the climb went, in standard errors.
            let step = zip(p, first).map(-)
            var square = 0.0
            for i in step.indices { for j in step.indices { square -= step[i] * step[j] * result.hessian[i, j] } }
            let distance = max(0, square).squareRoot()
            if isRough, distance < 0.1 { return result }
            if distance < 0.5, let end = settle(optimizer, objective, from: result, target, full, limit: isExact ? 1e-9 : 1e-3) {
                iterations += end.iterations
                var end = end
                end.iterations = iterations
                return end
            }
            if distance < 1e-2, abs(result.value - last) < 1e-3 {
                if !isExact || distance < 1e-8 || distance < 1e-5 && distance > lastDistance / 2 { return result }
            }
            (last, lastDistance) = (result.value, distance)
        }
        return result
    }
}
