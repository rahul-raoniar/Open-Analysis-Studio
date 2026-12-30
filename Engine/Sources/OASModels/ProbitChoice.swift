import Foundation
import OASCore

/// The normal distribution at eight places at once.
enum NormalLanes {
    /// Φ(z), and φ(z)/Φ(z). Φ is 0 where it is too small for a Double, the ratio is right there too.
    ///
    /// The Mills ratio Φ(−x)/φ(x), times 1 + x, is a smooth function of (x − 5)/(x + 5) for all x ≥ 0, as in Shepherd and Laframboise
    /// (1981). The polynomial was fitted for this app in 40-digit arithmetic, with a relative error below 3·10⁻¹⁷.
    @inline(__always)
    static func normal(_ z: SIMD8<Double>, needsRatio: Bool = true) -> (below: SIMD8<Double>, ratio: SIMD8<Double>) {
        let isNegative = z .< 0, x = z.replacing(with: -z, where: isNegative), t = (x - 5) / (x + 5)
        // Neighbours are joined first and the pairs after them, so that the processor can work on many parts at once (Estrin, 1960).
        @inline(__always) func join(_ low: SIMD8<Double>, _ high: SIMD8<Double>, _ x: SIMD8<Double>) -> SIMD8<Double> { low.addingProduct(high, x) }
        @inline(__always) func pair(_ low: Double, _ high: Double) -> SIMD8<Double> { SIMD8(repeating: low).addingProduct(SIMD8(repeating: high), t) }
        let c = coefficients, t2 = t * t, t4 = t2 * t2, t8 = t4 * t4
        let part0 = join(pair(c.0, c.1), pair(c.2, c.3), t2)
        let part1 = join(pair(c.4, c.5), pair(c.6, c.7), t2)
        let part2 = join(pair(c.8, c.9), pair(c.10, c.11), t2)
        let part3 = join(pair(c.12, c.13), pair(c.14, c.15), t2)
        let part4 = join(pair(c.16, c.17), pair(c.18, c.19), t2)
        let part5 = join(pair(c.20, c.21), pair(c.22, c.23), t2)
        let sum = join(join(part0, part1, t4), join(join(part2, part3, t4), join(part4, part5, t4), t8), t8)
        let mills = sum / (1 + x), density = exponential(-0.5 * x * x) * 0.3989422804014327, tail = density * mills
        let below = (1 - tail).replacing(with: tail, where: isNegative)
        guard needsRatio else { return (below, below) }
        return (below, (density / below).replacing(with: 1 / mills, where: isNegative))
    }

    private typealias D = Double
    private static let coefficients: (D, D, D, D, D, D, D, D, D, D, D, D, D, D, D, D, D, D, D, D, D, D, D, D) = (
        1.1568486282918946, -0.2294875382521129, 0.07778159886873764, 0.02507217930161715, -0.06617760077909461, 0.06150504584074597,
        -0.03802659218586716, 0.016348231274349995, -0.004201290328986137, 1.9530682704044506e-05, 0.0004570439226607097, -0.00013437445842161608,
        -2.480583582896586e-05, 2.2710081536681393e-05, -1.763372114427709e-07, -3.2780889333502824e-06, 3.2054886347499866e-07, 4.928894128619449e-07,
        -6.58939332539766e-08, -7.821049228350347e-08, 9.094218464193487e-09, 1.12816455605078e-08, -7.077031903035162e-10, -9.998022476366233e-10)

    /// exp(y) for y ≤ 0, and 0 below −700.
    @inline(__always)
    static func exponential(_ y: SIMD8<Double>) -> SIMD8<Double> {
        let isTiny = y .< -700, y = y.replacing(with: 0, where: isTiny)
        // y = k log 2 + r with |r| ≤ log(2)/2, and the series of exp(r). Adding this large number rounds y / log 2 to a whole number, which
        // is then in the last bits.
        let shifted = y * 1.4426950408889634 + 6755399441055744, k = shifted - 6755399441055744
        let r = y.addingProduct(k, SIMD8(repeating: -0.693147180369123816490)).addingProduct(k, SIMD8(repeating: -1.90821492927058770002e-10))
        @inline(__always) func pair(_ low: Double, _ high: Double) -> SIMD8<Double> { SIMD8(repeating: low).addingProduct(SIMD8(repeating: high), r) }
        let r2 = r * r, r4 = r2 * r2
        let first = pair(1, 1).addingProduct(pair(1 / 2, 1 / 6), r2), second = pair(1 / 24, 1 / 120).addingProduct(pair(1 / 720, 1 / 5040), r2)
        let third = pair(1 / 40320, 1 / 362880).addingProduct(pair(1 / 3628800, 1 / 39916800), r2), fourth = pair(1 / 479001600, 1 / 6227020800)
        let sum = first.addingProduct(second, r4).addingProduct(third.addingProduct(fourth, r4), r4 * r4)
        let bits = unsafeBitCast(shifted, to: SIMD8<Int64>.self) &- 0x4338000000000000 &+ 1023
        return (sum * unsafeBitCast(bits &<< 52, to: SIMD8<Double>.self)).replacing(with: 0, where: isTiny)
    }
}

/// The multinomial probit with independent errors: the probability of one outcome category as a function of the indices of a row, those of
/// the categories without the base. Docs/Maths.md, section 12, (136) to (139). Used by one thread.
final class ProbitChoice {
    let equations: Int
    /// The derivatives of log P in the indices, the second ones row after row.
    let gradient: UnsafeMutablePointer<Double>, curvature: UnsafeMutablePointer<Double>
    /// After `setShares`: the probabilities of all categories, the base first, and their first and second derivatives in the indices.
    let shares: UnsafeMutablePointer<Double>, first: UnsafeMutablePointer<Double>, second: UnsafeMutablePointer<Double>
    /// a_m and the category m it belongs to, 0 for the base.
    private let gaps: UnsafeMutablePointer<Double>, others: UnsafeMutablePointer<Int>
    private let ratios: UnsafeMutablePointer<SIMD8<Double>>, mean: UnsafeMutablePointer<Double>, square: UnsafeMutablePointer<Double>
    private let step: Double, blocks: Int

    private static let root = 2.0.squareRoot(), constant = 1 / (2 * Double.pi).squareRoot()

    init(equations c: Int) {
        equations = c
        // (138) with E = 25.
        step = .pi * (2 / (25 * Double(c + 1))).squareRoot()
        // At least 8.5 to each side of the peak, in blocks of eight points.
        blocks = Int(((17 / step + 1) / 8).rounded(.up))
        func room(_ count: Int) -> UnsafeMutablePointer<Double> {
            let new = UnsafeMutablePointer<Double>.allocate(capacity: count)
            new.initialize(repeating: 0, count: count)
            return new
        }
        gradient = room(c)
        curvature = room(c * c)
        shares = room(c + 1)
        first = room((c + 1) * c)
        second = room((c + 1) * c * c)
        gaps = room(c)
        ratios = .allocate(capacity: c)
        ratios.initialize(repeating: .zero, count: c)
        mean = room(c)
        square = room(c * c)
        others = .allocate(capacity: c)
        others.initialize(repeating: 0, count: c)
    }

    deinit {
        for own in [gradient, curvature, shares, first, second, gaps, mean, square] { own.deallocate() }
        others.deallocate()
        ratios.deallocate()
    }

    /// Sets a_m for an outcome and returns the first point of the sum, or nil if an index is not finite.
    private func findStart(_ index: UnsafePointer<Double>, _ category: Int) -> Double? {
        let own = category > 0 ? index[category - 1] : 0
        var at = 0
        for m in 0...equations where m != category {
            others[at] = m
            gaps[at] = Self.root * (own - (m > 0 ? index[m - 1] : 0))
            at += 1
        }
        // The slope falls and is convex in t, so that Newton's steps from 0 come from the left and never pass the peak. The sum does not
        // depend on where the points lie, so a step of 0.01 is close enough.
        var t = 0.0
        for _ in 0..<100 {
            var slope = -t, bend = 1.0
            for m in 0..<equations {
                let z = t + gaps[m], r = Distributions.inverseMillsRatio(z)
                slope += r
                bend += r * (z + r)
            }
            let move = slope / bend
            t += move
            if !(move > 0.01) { break }
        }
        return t.isFinite ? t - 0.5 * Double(8 * blocks - 1) * step : nil
    }

    /// The logarithm of the integrand without its constant.
    private func height(_ t: Double) -> Double {
        var sum = -t * t / 2
        for m in 0..<equations { sum += Distributions.logNormalCDF(t + gaps[m]) }
        return sum
    }

    private static let places = SIMD8<Double>(0, 1, 2, 3, 4, 5, 6, 7)

    /// Eight points of the integrand of (137) from number 8`block`, with φ/Φ in `ratios`. Without `scale` the factors are multiplied, which is
    /// faster, and otherwise the logarithms are added and `scale` is taken out.
    @inline(__always)
    private func weights(_ start: Double, _ block: Int, _ scale: Double?, needsRatios: Bool) -> SIMD8<Double> {
        let t = (Self.places + Double(8 * block)) * step + start
        var weight = NormalLanes.exponential(-0.5 * t * t)
        if let scale { for k in 0..<8 { weight[k] = exp(height(t[k]) - scale) } }
        for m in 0..<equations {
            let normal = NormalLanes.normal(t + gaps[m], needsRatio: needsRatios)
            if needsRatios { ratios[m] = normal.ratio }
            if scale == nil { weight *= normal.below }
        }
        return weight
    }

    /// The sum of (138) without its constant, and what was taken out of it. `body` is called with every block of weights.
    @inline(__always)
    private func sum(_ start: Double, needsRatios: Bool, _ clear: () -> Void, _ body: (SIMD8<Double>, SIMD8<Double>) -> Void) -> (sum: Double, scale: Double) {
        func run(_ scale: Double?) -> Double {
            clear()
            var sum = 0.0
            for block in 0..<blocks {
                let weight = weights(start, block, scale, needsRatios: needsRatios)
                sum += weight.sum()
                body(weight, (Self.places + Double(8 * block)) * step + start)
            }
            return sum
        }
        let plain = run(nil)
        // Below this, products are too small for a Double.
        if !(plain < 1e-250) { return (plain, 0) }
        let scale = height(start + 0.5 * Double(8 * blocks - 1) * step)
        return (run(scale), scale)
    }

    /// log P of a category, counted from 0 for the base.
    func logProbability(_ index: UnsafePointer<Double>, _ category: Int) -> Double {
        guard let start = findStart(index, category) else { return .nan }
        let (sum, scale) = sum(start, needsRatios: false, {}, { _, _ in })
        return scale + log(sum * step * Self.constant)
    }

    /// log P with `gradient` and `curvature`; (139).
    func setDerivatives(_ index: UnsafePointer<Double>, _ category: Int) -> Double {
        let c = equations
        guard let start = findStart(index, category) else {
            for m in 0..<c { gradient[m] = .nan }
            for m in 0..<(c * c) { curvature[m] = .nan }
            return .nan
        }
        let (sum, scale) = sum(start, needsRatios: true, {
            for m in 0..<c { mean[m] = 0 }
            for m in 0..<(c * c) { square[m] = 0 }
        }, { weight, t in
            for m in 0..<c {
                let part = weight * ratios[m]
                mean[m] += part.sum()
                for k in 0..<m { square[m * c + k] += (part * ratios[k]).sum() }
                // r² of the covariance and that of the last term cancel.
                square[m * c + m] -= (part * (t + gaps[m])).sum()
            }
        })
        for m in 0..<c { mean[m] /= sum }
        for m in 0..<c {
            for k in 0...m {
                let own = square[m * c + k] / sum - mean[m] * mean[k]
                square[m * c + k] = own
                square[k * c + m] = own
            }
        }
        // From a to the indices: a_m falls with the index of m and rises with that of the outcome.
        for m in 0..<c { gradient[m] = 0 }
        for m in 0..<(c * c) { curvature[m] = 0 }
        for m in 0..<c {
            let row = others[m] - 1
            if row >= 0 { gradient[row] -= Self.root * mean[m] }
            if category > 0 { gradient[category - 1] += Self.root * mean[m] }
            for k in 0..<c {
                let column = others[k] - 1, own = 2 * square[m * c + k]
                if row >= 0, column >= 0 { curvature[row * c + column] += own }
                guard category > 0 else { continue }
                if row >= 0 { curvature[row * c + category - 1] -= own }
                if column >= 0 { curvature[(category - 1) * c + column] -= own }
                curvature[(category - 1) * c + category - 1] += own
            }
        }
        return scale + log(sum * step * Self.constant)
    }

    /// Fills `shares`, and `first` and `second` if asked; (144).
    func setShares(_ index: UnsafePointer<Double>, needsDerivatives: Bool = true) {
        let c = equations
        for a in 0...c {
            guard needsDerivatives else {
                shares[a] = exp(logProbability(index, a))
                continue
            }
            let p = exp(setDerivatives(index, a))
            shares[a] = p
            for m in 0..<c {
                first[a * c + m] = p * gradient[m]
                for k in 0..<c { second[(a * c + m) * c + k] = p * (curvature[m * c + k] + gradient[m] * gradient[k]) }
            }
        }
    }
}

/// The ordinary multinomial probit. Category 0 is the base, and the parameters are the coefficients of category 1, then category 2, and so on.
struct MultinomialProbitLikelihood: Objective {
    let x: Matrix
    let y: [Int]
    let equations: Int
    let backend: any LinearAlgebraBackend

    var parameterCount: Int { x.columns * equations }

    /// Row after row, the indices of the categories without the base.
    private func indices(_ b: [Double]) -> [Double] {
        let n = x.rows, c = equations
        let product = backend.multiply(x, transposeA: false, Matrix(rows: x.columns, columns: c, columnMajor: b), transposeB: false).storage
        var index = product
        for e in 0..<c { for i in 0..<n { index[i * c + e] = product[e * n + i] } }
        return index
    }

    /// For every row log P, then its gradient and its second derivatives in the indices if asked.
    private func rows(_ b: [Double], needsDerivatives: Bool) -> [[Double]] {
        let index = indices(b), n = x.rows, c = equations, size = 32
        return Parallel.map((n + size - 1) / size, cost: size * c * 100) { piece -> [Double] in
            let choice = ProbitChoice(equations: c)
            var result: [Double] = []
            index.withUnsafeBufferPointer { index in
                for i in (piece * size)..<min(n, (piece + 1) * size) {
                    let own = index.baseAddress! + i * c
                    guard needsDerivatives else {
                        result.append(choice.logProbability(own, y[i]))
                        continue
                    }
                    result.append(choice.setDerivatives(own, y[i]))
                    result.append(contentsOf: UnsafeBufferPointer(start: choice.gradient, count: c))
                    result.append(contentsOf: UnsafeBufferPointer(start: choice.curvature, count: c * c))
                }
            }
            return result
        }
    }

    /// Number `place` of every row.
    private func column(_ rows: [[Double]], _ place: Int) -> [Double] {
        let width = 1 + equations + equations * equations
        return rows.flatMap { piece in stride(from: place, to: piece.count, by: width).map { piece[$0] } }
    }

    func value(at b: [Double]) -> Double { rows(b, needsDerivatives: false).reduce(0) { $1.reduce($0, +) } }

    func gradient(at b: [Double]) -> [Double] {
        let rows = rows(b, needsDerivatives: true)
        return backend.multiply(x, transposeA: true, Matrix(columns: (0..<equations).map { column(rows, 1 + $0) }), transposeB: false).storage
    }

    func hessian(at b: [Double]) -> Matrix {
        let rows = rows(b, needsDerivatives: true), k = x.columns, c = equations
        var h = Matrix(rows: parameterCount, columns: parameterCount)
        for e in 0..<c {
            for f in 0...e {
                let block = weightedCrossProduct(x, column(rows, 1 + c + e * c + f), x, backend)
                for j in 0..<k {
                    for i in 0..<k {
                        h[e * k + i, f * k + j] = block[i, j]
                        h[f * k + j, e * k + i] = block[i, j]
                    }
                }
            }
        }
        return h
    }
}
