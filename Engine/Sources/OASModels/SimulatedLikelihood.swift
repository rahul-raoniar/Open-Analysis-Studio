import Foundation
import OASCore

protocol DrawObjective: Objective {
    /// The number of draws used.
    var draws: Int { get }
    func effectiveDraws(at p: [Double]) -> [Double]
    /// Whether the draws are placed around each unit. Then only `placed` gives the likelihood that counts.
    var usesPlaces: Bool { get }
    /// The same likelihood with draws placed for these parameters. Halton draws stay where they are.
    func placed(at p: [Double]) -> any DrawObjective
    /// Whether a climb may step from one point to the other at once.
    func allows(from: [Double], to: [Double]) -> Bool
}

extension DrawObjective {
    func allows(from: [Double], to: [Double]) -> Bool { true }
}

/// A log-likelihood with its derivatives, or the part of it from some units.
struct SimulatedSums {
    var value = 0.0, gradient: [Double] = [], hessian: [Double] = []
}

/// The work of one thread on units, one after another.
protocol UnitWork: AnyObject {
    var sums: SimulatedSums { get }
    /// Of the unit added last, without derivatives.
    var effectiveDraws: Double { get }
    func add(_ unit: Int, needsDerivatives: Bool)
}

/// Adds up the units on several threads. The gradient and the Hessian are asked for one after another, and share nearly all
/// their work, so the last result is kept.
final class UnitSums: @unchecked Sendable {
    /// Pieces of a fixed size, added up in order, so that the result does not depend on the number of cores.
    static let size = 16
    private let lock = NSLock()
    private var parameters: [Double] = [], recent = SimulatedSums()

    /// `cost` is that of one piece. Without `make`, the parameters are impossible.
    func sums(_ p: [Double], units: Int, needsDerivatives: Bool, cost: Int, _ make: (() -> any UnitWork)?) -> SimulatedSums {
        if needsDerivatives, let known = lock.withLock({ p == parameters && !p.isEmpty ? recent : nil }) { return known }
        let n = p.count, size = Self.size
        guard let make else { return SimulatedSums(value: -.infinity, gradient: p.map { _ in .nan }, hessian: [Double](repeating: .nan, count: n * n)) }
        var total = SimulatedSums()
        if needsDerivatives {
            total.gradient = [Double](repeating: 0, count: n)
            total.hessian = [Double](repeating: 0, count: n * n)
        }
        for piece in Parallel.map((units + size - 1) / size, cost: cost, { piece in
            let work = make()
            for u in (piece * size)..<min(units, (piece + 1) * size) { work.add(u, needsDerivatives: needsDerivatives) }
            return work.sums
        }) {
            total.value += piece.value
            guard needsDerivatives else { continue }
            for i in 0..<n { total.gradient[i] += piece.gradient[i] }
            for i in 0..<(n * n) { total.hessian[i] += piece.hessian[i] }
        }
        if needsDerivatives { lock.withLock { (parameters, recent) = (p, total) } }
        return total
    }

    static func effectiveDraws(units: Int, cost: Int, _ make: () -> any UnitWork) -> [Double] {
        let pieces = (units + size - 1) / size
        return Parallel.map(pieces, cost: cost / pieces) { piece in
            let work = make()
            return (piece * size..<min(units, (piece + 1) * size)).map { u in
                work.add(u, needsDerivatives: false)
                return work.effectiveDraws
            }
        }.flatMap { $0 }
    }
}

/// The simulated log-likelihood of any row model in which some coefficients differ between units:
/// single rows or the members of a panel. Docs/Maths.md, section 5, (83) to (89), and section 6 if they are correlated. Parameters are b, with the mean or
/// m of each random coefficient in the place of its variable, then the extra ones of the row model, then log σ
/// or, for correlated coefficients, the entries of Γ.
struct SimulatedLikelihood<Rows: RowLikelihood>: DrawObjective {
    let rows: Rows
    let offset: [Double]?
    /// The rows of each unit.
    let members: [[Int]]
    private(set) var source: any DrawSource
    /// The number of draws used, which can be fewer than there are.
    let draws: Int
    private let layout: DrawLayout
    /// Row after row: the variables of all coefficients, and once more those of the random ones for each entry of Γ.
    private let loads: [Double]
    /// Row after row, the variables of the second index if the model has one, and their number.
    private let second: [Double], secondCount: Int
    private var units = UnitSums()

    /// `x` lacks the columns that are not in the model, and the constant in ordered models. `places` says where
    /// each random coefficient has its mean in it, and `z` holds their variables.
    init(x: Matrix, z: Matrix, places: [Int?], _ structure: RandomParameterStructure, offset: [Double]?, rows: Rows,
         members: [[Int]], source: any DrawSource, draws: Int) {
        self.rows = rows
        self.offset = offset
        self.members = members
        self.source = source
        self.draws = draws
        layout = DrawLayout(columns: x.columns, places: places, structure)
        let spreads = layout.spreads
        loads = (0..<x.rows).flatMap { i in (0..<x.columns).map { x[i, $0] } + spreads.map { z[i, $0.row] } }
        let other = rows.second
        secondCount = other?.columns ?? 0
        second = other.map { t in (0..<t.rows).flatMap { i in (0..<t.columns).map { t[i, $0] } } } ?? []
    }

    var parameterCount: Int { layout.loadCount + rows.extraCount }

    func value(at p: [Double]) -> Double { sums(p, needsDerivatives: false).value }
    func gradient(at p: [Double]) -> [Double] { sums(p, needsDerivatives: true).gradient }
    func hessian(at p: [Double]) -> Matrix {
        Matrix(rows: parameterCount, columns: parameterCount, columnMajor: sums(p, needsDerivatives: true).hessian)
    }

    /// For every unit, 1/Σπ²: the number of draws that would carry its likelihood if each counted equally; (103).
    func effectiveDraws(at p: [Double]) -> [Double] {
        let k = layout.columns, q = rows.extraCount
        guard let evaluator = rows.evaluator(Array(p[k..<(k + q)])) else { return members.map { _ in .nan } }
        return UnitSums.effectiveDraws(units: members.count, cost: 2 * draws * loads.count / layout.loadCount) {
            Work(self, evaluator, DrawnCoefficients(layout, Array(p.prefix(k)), Array(p.suffix(layout.spreads.count)), source, draws: draws))
        }
    }

    var usesPlaces: Bool { !(source is HaltonDraws) }

    /// No log ν may move by more than 1, as in `SteadyObjective`.
    func allows(from: [Double], to: [Double]) -> Bool {
        guard rows is CMPDrawRows else { return true }
        let k = layout.columns, s = secondCount, count = second.count / s
        for i in 0..<count {
            var change = 0.0
            for j in 0..<s { change += second[i * s + j] * (to[k + j] - from[k + j]) }
            if abs(change) > 1 { return false }
        }
        return true
    }

    func placed(at p: [Double]) -> any DrawObjective {
        let k = layout.columns, q = rows.extraCount
        guard let base = source as? SobolDraws ?? (source as? PlacedDraws)?.base, let evaluator = rows.evaluator(Array(p[k..<(k + q)])) else { return self }
        let coefficients = DrawnCoefficients(layout, Array(p.prefix(k)), Array(p.suffix(layout.spreads.count)), base, draws: 1)
        let placer = DrawPlacer(base: base, entries: layout.entries, means: coefficients.means, factor: coefficients.factor)
        let cost = 3 * SobolDraws.placingCount * UnitSums.size * max(1, loads.count / layout.loadCount / max(1, members.count))
        var other = self
        other.units = UnitSums()
        // Every thread has a curve of its own, and none changes the coefficients.
        nonisolated(unsafe) let fixed = coefficients
        other.source = placer.find(cost: cost) { Curve(self, evaluator, fixed) }
        return other
    }

    /// One unit as a function of its own random parts.
    private final class Curve: UnitCurve {
        let model: SimulatedLikelihood, evaluator: Rows.Evaluator, coefficients: DrawnCoefficients
        private var own: [Int] = [], index: [Double] = []
        /// The variables of the random coefficients, row after row.
        private var z: [Double] = []
        private let k: Int

        init(_ model: SimulatedLikelihood, _ evaluator: Rows.Evaluator, _ coefficients: DrawnCoefficients) {
            self.model = model
            self.evaluator = evaluator.forThread()
            self.coefficients = coefficients
            k = model.layout.entries.count
        }

        func move(to unit: Int) {
            let m = model.layout.loadCount, layout = model.layout
            own = model.members[unit]
            index = model.loads.withUnsafeBufferPointer { loads in
                own.map { coefficients.index(loads.baseAddress! + $0 * m) + (model.offset?[$0] ?? 0) }
            }
            z = own.flatMap { i in layout.diagonal.map { model.loads[i * m + layout.columns + $0] } }
        }

        private func index(_ t: Int, _ parts: UnsafePointer<Double>) -> Double {
            var sum = index[t]
            for a in 0..<k { sum += z[t * k + a] * parts[a] }
            return sum
        }

        func value(_ parts: UnsafePointer<Double>) -> Double {
            var sum = 0.0
            let evaluator = self.evaluator
            for t in own.indices { sum += evaluator.value(row: own[t], index: index(t, parts)) }
            return sum
        }

        func add(_ parts: UnsafePointer<Double>, gradient: inout [Double], curvature: inout [Double]) {
            let evaluator = self.evaluator
            for t in own.indices {
                let index = index(t, parts), at = evaluator.derivatives(row: own[t], index: index), bend = evaluator.bend(row: own[t], index: index, at)
                for a in 0..<k {
                    gradient[a] += at.index * z[t * k + a]
                    for b in 0..<k { curvature[a * k + b] += bend * z[t * k + a] * z[t * k + b] }
                }
            }
        }
    }

    private func sums(_ p: [Double], needsDerivatives: Bool) -> SimulatedSums {
        let k = layout.columns, q = rows.extraCount
        let evaluator = rows.evaluator(Array(p[k..<(k + q)])), b = Array(p.prefix(k)), logs = Array(p.suffix(layout.spreads.count))
        let cost = draws * UnitSums.size * max(1, loads.count / layout.loadCount / max(1, members.count)) * (needsDerivatives ? 6 : 2)
        return units.sums(p, units: members.count, needsDerivatives: needsDerivatives, cost: cost, evaluator.map { evaluator in
            { Work(self, evaluator, DrawnCoefficients(layout, b, logs, source, draws: draws)) }
        })
    }

    /// The work of one thread.
    private final class Work: UnitWork {
        let model: SimulatedLikelihood, evaluator: Rows.Evaluator, coefficients: DrawnCoefficients
        var sums = SimulatedSums()
        private let r: Int, f: Int, m: Int, q: Int, k: Int
        /// Extra parameters by themselves, or one index for the first `s` of them, and what each parameter is multiplied with there.
        private let s: Int, h: Int
        private var lift: [(channel: Int, value: Double)]
        /// The log-likelihood of the unit for each draw, then the weight π of the draw.
        private var weights: [Double]
        /// The variables of one row times their scales, for correlated coefficients.
        private var scaled: [Double] = []

        init(_ model: SimulatedLikelihood, _ evaluator: Rows.Evaluator, _ coefficients: DrawnCoefficients) {
            self.model = model
            self.evaluator = evaluator.forThread()
            self.coefficients = coefficients
            (r, f, m, q, k) = (model.draws, model.layout.factorCount, model.layout.loadCount, model.rows.extraCount, model.layout.columns)
            s = model.secondCount
            h = s == 0 ? q : q - s + 1
            let s = s
            lift = (0..<q).map { (s == 0 ? $0 : $0 < s ? 0 : $0 - s + 1, 1) }
            weights = [Double](repeating: 0, count: r)
            sums.gradient = [Double](repeating: 0, count: m + q)
            sums.hessian = [Double](repeating: 0, count: (m + q) * (m + q))
        }

        /// Of the unit added last, without derivatives: its weights still have a largest value of 1.
        var effectiveDraws: Double {
            let sum = weights.reduce(0, +)
            return sum * sum / weights.reduce(0) { $0 + $1 * $1 }
        }

        /// The place of a load among the parameters: the extra ones come before log σ.
        private func place(_ j: Int) -> Int { j < k ? j : j + q }

        func add(_ u: Int, needsDerivatives: Bool) {
            // Read once: the evaluator of a type parameter is slow to reach inside the loops.
            let own = model.members[u], evaluator = self.evaluator
            coefficients.move(to: u)
            for d in 0..<r { weights[d] = coefficients.weights[d] }
            model.loads.withUnsafeBufferPointer { loads in
                weights.withUnsafeMutableBufferPointer { weights in
                    for i in own {
                        let index = coefficients.index(loads.baseAddress! + i * m) + (model.offset?[i] ?? 0)
                        coefficients.withShifts(loads.baseAddress! + i * m + k) { shifts in
                            for d in 0..<r { weights[d] += evaluator.value(row: i, index: index + shifts[d]) }
                        }
                    }
                }
            }
            let top = weights.max()!
            // max() skips over NaN, which must not pass for a value.
            var total = 0.0
            for d in 0..<r {
                weights[d] = exp(weights[d] - top)
                total += weights[d]
            }
            guard top.isFinite, total.isFinite else { sums.value = -.infinity; return }
            sums.value += top + log(total / Double(r))
            guard needsDerivatives else { return }
            for d in 0..<r { weights[d] /= total }
            model.loads.withUnsafeBufferPointer { addDerivatives(own, $0.baseAddress!) }
        }

        private func addDerivatives(_ own: [Int], _ loads: UnsafePointer<Double>) {
            let evaluator = self.evaluator
            let n = m + q, isSingle = own.count == 1, factorOf = model.layout.factorOf, pairs = model.layout.bends, e = pairs.count
            // Scores of each draw, for units with several rows.
            var scores = [Double](repeating: 0, count: isSingle ? 0 : r * n)
            let placeOf = (0..<m).map(place)
            // Averages over the draws of one row: of ℓ′c, (ℓ″ + ℓ′²)cc′, ℓ′ times the second derivatives of the index in Γ,
            // and the same with the extra parameters. For units with several rows the squares are added draw by draw instead.
            var first = [Double](repeating: 0, count: f), second = [Double](repeating: 0, count: f * f)
            var bend = [Double](repeating: 0, count: e)
            var extra = [Double](repeating: 0, count: h), extraFirst = [Double](repeating: 0, count: h * f), extraSecond = [Double](repeating: 0, count: h * h)
            let c = coefficients.factors, bends = coefficients.bends
            for i in own {
                let own = loads + i * m, index = coefficients.index(own) + (model.offset?[i] ?? 0)
                if let scales = coefficients.scales { scaled = scales.indices.map { own[$0] * scales[$0] } }
                scaled.withUnsafeBufferPointer { scaled in
                let row = coefficients.scales == nil ? own : scaled.baseAddress!
                for a in 0..<f { first[a] = 0 }
                for a in 0..<(f * f) { second[a] = 0 }
                for a in 0..<e { bend[a] = 0 }
                if q > 0 {
                    for a in 0..<h { extra[a] = 0 }
                    for a in 0..<(h * f) { extraFirst[a] = 0 }
                    for a in 0..<(h * h) { extraSecond[a] = 0 }
                    for a in 0..<s { lift[a].value = model.second[i * s + a] }
                }
                coefficients.withShifts(own + k) { shifts in
                    first.withUnsafeMutableBufferPointer { first in
                        second.withUnsafeMutableBufferPointer { second in
                            for d in 0..<r where weights[d] > 1e-20 {
                                let w = weights[d], at = evaluator.derivatives(row: i, index: index + shifts[d]), c = c + d * f
                                let slope = w * at.index, square = w * (at.indexIndex + (isSingle ? at.index * at.index : 0))
                                for a in 0..<f {
                                    first[a] += slope * c[a]
                                    let part = square * c[a]
                                    for b in 0...a { second[a * f + b] += part * c[b] }
                                }
                                for a in 0..<e { bend[a] += slope * bends[d * e + a] }
                                if at.a >= 0 {
                                    let mixed = w * (at.indexA + (isSingle ? at.index * at.dA : 0))
                                    extra[at.a] += w * at.dA
                                    for a in 0..<f { extraFirst[at.a * f + a] += mixed * c[a] }
                                    extraSecond[at.a * h + at.a] += w * (at.dAA + (isSingle ? at.dA * at.dA : 0))
                                }
                                if at.b >= 0 {
                                    let mixed = w * (at.indexB + (isSingle ? at.index * at.dB : 0)), both = w * (at.dAB + (isSingle ? at.dA * at.dB : 0))
                                    extra[at.b] += w * at.dB
                                    for a in 0..<f { extraFirst[at.b * f + a] += mixed * c[a] }
                                    extraSecond[at.b * h + at.b] += w * (at.dBB + (isSingle ? at.dB * at.dB : 0))
                                    extraSecond[at.a * h + at.b] += both
                                    extraSecond[at.b * h + at.a] += both
                                }
                                if !isSingle {
                                    scores.withUnsafeMutableBufferPointer { scores in
                                        placeOf.withUnsafeBufferPointer { placeOf in
                                            factorOf.withUnsafeBufferPointer { factorOf in
                                                let own = scores.baseAddress! + d * n
                                                for j in 0..<m { own[placeOf[j]] += at.index * row[j] * c[factorOf[j]] }
                                            }
                                        }
                                    }
                                    if s > 0 {
                                        for a in 0..<s { scores[d * n + k + a] += at.dA * lift[a].value }
                                        if at.b >= 0 { scores[d * n + k + s] += at.dB }
                                    } else {
                                        if at.a >= 0 { scores[d * n + k + at.a] += at.dA }
                                        if at.b >= 0 { scores[d * n + k + at.b] += at.dB }
                                    }
                                }
                            }
                        }
                    }
                }
                // Back to the parameters, each of which goes with one variable and one factor.
                func gradient(_ j: Int) -> Double { row[j] * first[factorOf[j]] }
                for j in 0..<m {
                    let a = factorOf[j], at = place(j)
                    sums.gradient[at] += gradient(j)
                    for l in 0...j {
                        let b = factorOf[l], low = min(a, b), high = max(a, b)
                        let sum = row[j] * row[l] * second[high * f + low] - (isSingle ? gradient(j) * gradient(l) : 0)
                        addPair(at, place(l), sum)
                    }
                    for a in 0..<q {
                        let (c, t) = lift[a]
                        addPair(k + a, at, t * (row[j] * extraFirst[c * f + factorOf[j]] - (isSingle ? gradient(j) * extra[c] : 0)))
                    }
                }
                for a in 0..<q {
                    let (c, t) = lift[a]
                    sums.gradient[k + a] += t * extra[c]
                    for b in 0..<q {
                        let (e, u) = lift[b]
                        sums.hessian[(k + a) * n + k + b] += t * u * (extraSecond[c * h + e] - (isSingle ? extra[c] * extra[e] : 0))
                    }
                }
                // The second derivatives of the index itself; (87) and (106).
                for a in 0..<e { addPair(place(k + pairs[a].0), place(k + pairs[a].1), row[k + pairs[a].0] * bend[a]) }
                for (s, spread) in model.layout.spreads.enumerated() {
                    guard let mean = model.layout.places[spread.row], factorOf[mean] > 0 else { continue }
                    if spread.row == spread.column { sums.hessian[mean * n + mean] += row[k + s] * first[factorOf[mean]] }
                    addPair(mean, place(k + s), row[k + s] * first[factorOf[k + s]])
                }
                }
            }
            guard !isSingle else { return }
            ScoreSquares.add(scores, weights, n, to: &sums.hessian)
        }

        private func addPair(_ i: Int, _ j: Int, _ value: Double) {
            let n = m + q
            sums.hessian[i * n + j] += value
            if i != j { sums.hessian[j * n + i] += value }
        }
    }
}

enum ScoreSquares {
    /// Adds the covariance of the scores over the draws of one unit to a symmetric matrix of n by n. `scores` has one draw after another.
    static func add(_ scores: [Double], _ weights: [Double], _ n: Int, to hessian: inout [Double]) {
        var average = [Double](repeating: 0, count: n)
        hessian.withUnsafeMutableBufferPointer { hessian in
            average.withUnsafeMutableBufferPointer { average in
                scores.withUnsafeBufferPointer { scores in
                    let h = hessian.baseAddress!, average = average.baseAddress!
                    for d in weights.indices where weights[d] > 1e-20 {
                        let own = scores.baseAddress! + d * n
                        for j in 0..<n {
                            let part = weights[d] * own[j], line = h + j * n
                            average[j] += part
                            for l in 0...j { line[l] += part * own[l] }
                        }
                    }
                    for j in 0..<n {
                        for l in 0...j {
                            h[j * n + l] -= average[j] * average[l]
                            h[l * n + j] = h[j * n + l]
                        }
                    }
                }
            }
        }
    }
}

/// Which variable and which factor go with each parameter. The derivative of the index in a parameter is its variable,
/// from the matrix columns followed by those of the random coefficients, times one of a few factors that depend only
/// on the draw: 1, then β for each lognormal mean, then σw or σwβ for each log σ. Docs/Maths.md, (87).
/// Correlated coefficients have one parameter for each entry of Γ. The normal ones share the factors w, and that of a diagonal
/// entry also has a scale, σ; (106).
struct DrawLayout: Sendable {
    /// The number of columns, each with a coefficient of its own.
    let columns: Int
    /// Where each random coefficient has its mean among the columns. Nil for the constant of an ordered model.
    let places: [Int?]
    let entries: [RandomParameterStructure.Entry]
    let covariance: RandomCovariance
    let factorOf: [Int]
    let factorCount: Int
    /// The factor that is w itself, for each coefficient whose draws enter those of a correlated normal one.
    let ownDraws: [Int?]
    /// The place of each coefficient's diagonal entry among those of Γ.
    let diagonal: [Int]
    /// Pairs of entries of Γ in which the index has second derivatives.
    let bends: [(Int, Int)]
    let isCorrelated: Bool

    /// The estimated entries of Γ.
    var spreads: [(row: Int, column: Int)] { covariance.entries }
    var loadCount: Int { columns + covariance.entries.count }
    func isCorrelated(_ a: Int) -> Bool { isCorrelated && entries[a].distribution.canBeCorrelated }

    init(columns: Int, places: [Int?], _ structure: RandomParameterStructure) {
        self.columns = columns
        self.places = places
        entries = structure.entries
        covariance = structure.covariance
        isCorrelated = structure.isCorrelated
        var factors = [Int](repeating: 0, count: columns), count = 1, bends: [(Int, Int)] = []
        var draws = [Int?](repeating: nil, count: structure.entries.count)
        for (e, place) in zip(structure.entries, places) where e.distribution.isLognormal {
            factors[place!] = count
            count += 1
        }
        let spreads = structure.covariance.entries
        for (s, spread) in spreads.enumerated() {
            let distribution = structure.entries[spread.row].distribution
            let isShared = structure.isCorrelated && distribution == .normal
            if isShared, let known = draws[spread.column] { factors.append(known) } else {
                if isShared { draws[spread.column] = count }
                factors.append(count)
                count += 1
            }
            if distribution.isLognormal { bends += (0..<s).filter { spreads[$0].row == spread.row }.map { (s, $0) } }
            if distribution.isLognormal || spread.row == spread.column { bends.append((s, s)) }
        }
        factorOf = factors
        factorCount = count
        ownDraws = draws
        diagonal = structure.entries.indices.map { a in spreads.firstIndex { $0.row == a && $0.column == a }! }
        self.bends = bends
    }

    /// What each variable is multiplied with besides its factor. Nil if nothing.
    func scales(_ factor: [[Double]]) -> [Double]? {
        guard isCorrelated else { return nil }
        return [Double](repeating: 1, count: columns) + spreads.map { s in
            s.row == s.column && entries[s.row].distribution == .normal ? factor[s.row][s.row] : 1
        }
    }
}

/// The random coefficients of one unit after another, for all its draws. Used by one thread.
final class DrawnCoefficients {
    let layout: DrawLayout
    private let source: any DrawSource, count: Int
    /// b, with zero for lognormal coefficients, which have no fixed part.
    private let fixed: [Double]
    /// Γ
    let means: [Double], factor: [[Double]]
    let scales: [Double]?
    /// The draws, one coefficient after another, and the logarithm of the weight of each.
    private let w: UnsafeMutablePointer<Double>
    let weights: UnsafeMutablePointer<Double>
    private let shifts: UnsafeMutableBufferPointer<Double>
    /// The random part of each coefficient, one coefficient after another: σw, or β if it is lognormal.
    private let parts: UnsafeMutablePointer<Double>
    /// The factors of `DrawLayout`, draw after draw.
    let factors: UnsafeMutablePointer<Double>
    /// The second derivatives of the coefficients in the pairs of `DrawLayout`, draw after draw.
    let bends: UnsafeMutablePointer<Double>

    init(_ layout: DrawLayout, _ b: [Double], _ spreads: [Double], _ source: any DrawSource, draws: Int) {
        self.layout = layout
        self.source = source
        count = draws
        means = layout.places.map { $0.map { b[$0] } ?? 0 }
        fixed = b.indices.map { layout.factorOf[$0] == 0 ? b[$0] : 0 }
        factor = layout.covariance.factor(spreads)
        scales = layout.scales(factor)
        let e = layout.entries.count
        w = .allocate(capacity: draws * e)
        weights = .allocate(capacity: draws)
        shifts = .allocate(capacity: draws)
        parts = .allocate(capacity: draws * e)
        factors = .allocate(capacity: draws * layout.factorCount)
        bends = .allocate(capacity: draws * layout.bends.count)
    }

    deinit {
        w.deallocate()
        weights.deallocate()
        shifts.deallocate()
        parts.deallocate()
        factors.deallocate()
        bends.deallocate()
    }

    func move(to unit: Int) {
        let f = layout.factorCount, bendCount = layout.bends.count
        for d in 0..<count { factors[d * f] = 1 }
        source.fill(w, weights: weights, draws: count, layout.entries, unit: unit)
        for (a, entry) in layout.entries.enumerated() where !layout.isCorrelated(a) {
            let w = w + a * count
            let s = layout.diagonal[a], sigma = factor[a][a], own = layout.factorOf[layout.columns + s]
            let bend = layout.bends.firstIndex { $0 == (s, s) }!
            if entry.distribution.isLognormal {
                let mean = means[a], sign = entry.distribution.sign, place = layout.factorOf[layout.places[a]!]
                for d in 0..<count {
                    let t = sigma * w[d], beta = sign * exp(mean + t)
                    parts[a * count + d] = beta
                    factors[d * f + place] = beta
                    factors[d * f + own] = t * beta
                    bends[d * bendCount + bend] = (t + t * t) * beta
                }
            } else {
                for d in 0..<count {
                    let t = sigma * w[d]
                    parts[a * count + d] = t
                    factors[d * f + own] = t
                    bends[d * bendCount + bend] = t
                }
            }
        }
        if layout.isCorrelated { moveCorrelated() }
    }

    /// a = m + Γw and the derivatives (106).
    private func moveCorrelated() {
        let f = layout.factorCount, bendCount = layout.bends.count
        for (a, entry) in layout.entries.enumerated() where layout.isCorrelated(a) {
            let own = w + a * count, part = parts + a * count
            if let place = layout.ownDraws[a] { for d in 0..<count { factors[d * f + place] = own[d] } }
            for d in 0..<count { part[d] = 0 }
            for l in 0...a where layout.isCorrelated(l) {
                let gamma = factor[a][l], draws = w + l * count
                for d in 0..<count { part[d] += gamma * draws[d] }
            }
            guard entry.distribution.isLognormal else {
                // The variable is already multiplied by σ.
                let bend = layout.bends.firstIndex { $0 == (layout.diagonal[a], layout.diagonal[a]) }!
                for d in 0..<count { bends[d * bendCount + bend] = own[d] }
                continue
            }
            let mean = means[a], sign = entry.distribution.sign, place = layout.factorOf[layout.places[a]!]
            for d in 0..<count {
                part[d] = sign * exp(mean + part[d])
                factors[d * f + place] = part[d]
            }
            for (s, spread) in layout.spreads.enumerated() where spread.row == a {
                let scale = spread.column == a ? factor[a][a] : 1, draws = w + spread.column * count, own = layout.factorOf[layout.columns + s]
                for d in 0..<count { factors[d * f + own] = part[d] * scale * draws[d] }
            }
            for (k, pair) in layout.bends.enumerated() where layout.spreads[pair.0].row == a {
                let first = layout.factorOf[layout.columns + pair.0], column = layout.spreads[pair.1].column, draws = w + column * count
                let scale = column == a ? factor[a][a] : 1, isDiagonal = pair.0 == pair.1 && column == a
                for d in 0..<count {
                    let slope = factors[d * f + first]
                    bends[d * bendCount + k] = slope * scale * draws[d] + (isDiagonal ? slope : 0)
                }
            }
        }
    }

    /// The part of the index that is the same for all draws.
    func index(_ x: UnsafePointer<Double>) -> Double {
        var sum = 0.0
        for j in fixed.indices { sum += x[j] * fixed[j] }
        return sum
    }

    /// What the random parts add to the index of a row, for every draw.
    func withShifts<T>(_ z: UnsafePointer<Double>, _ body: (UnsafeMutableBufferPointer<Double>) -> T) -> T {
        for d in 0..<count { shifts[d] = 0 }
        for a in layout.entries.indices where z[layout.diagonal[a]] != 0 {
            let z = z[layout.diagonal[a]], part = parts + a * count
            for d in 0..<count { shifts[d] += z * part[d] }
        }
        return body(shifts)
    }

    /// Adds the random part of one coefficient times its variable, for every draw.
    func add(_ a: Int, times z: Double, to total: UnsafeMutablePointer<Double>) {
        guard z != 0 else { return }
        let part = parts + a * count
        for d in 0..<count { total[d] += z * part[d] }
    }

    /// The coefficient of the variable in column `j` for one draw.
    func coefficient(_ j: Int, _ d: Int, _ b: [Double]) -> Double {
        guard let a = layout.places.firstIndex(of: j) else { return b[j] }
        let part = parts[a * count + d]
        return layout.entries[a].distribution.isLognormal ? part : b[j] + part
    }
}
