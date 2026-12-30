import Foundation
import OASCore

/// The coefficients of a multinomial logit or probit in the order of its parameters: all of category 1, then of category 2, and so on.
/// Each parameter moves the index of one category. Docs/Maths.md, section 7, (110) and (113).
struct MultinomialLayout: Sendable {
    let draws: DrawLayout
    /// The number of outcome categories without the base.
    let equations: Int
    /// For each parameter, the column of the design matrix with its variable, and the category it belongs to, counted from 0 without the base.
    let variableOf: [Int], equationOf: [Int]
    /// The pairs of a category and a factor of `DrawLayout` that occur. The derivative of an index in a parameter is its variable times
    /// one of these factors, so averages over the draws are needed only for them.
    let slots: [(equation: Int, factor: Int)]
    let slotOf: [Int]
    /// The category of each pair of `DrawLayout.bends`.
    let bendEquations: [Int]
    /// The random coefficients of each category.
    let randomOf: [[Int]]
    /// Normal errors in place of those of the logit; section 12.
    let isProbit: Bool

    /// `places` are the coefficients in the model, counted over the `width` columns of the design matrix for each category in turn.
    init(places: [Int], width: Int, equations: Int, isProbit: Bool, _ structure: RandomParameterStructure) {
        let draws = DrawLayout(columns: places.count, places: structure.entries.map { places.firstIndex(of: $0.column)! }, structure)
        let all = places + draws.spreads.map { structure.entries[$0.row].column }
        let own = all.map { $0 / width }
        var slots: [(equation: Int, factor: Int)] = [], slotOf: [Int] = []
        for (equation, factor) in zip(own, draws.factorOf) {
            if let known = slots.firstIndex(where: { $0 == (equation, factor) }) { slotOf.append(known) } else {
                slotOf.append(slots.count)
                slots.append((equation, factor))
            }
        }
        self.draws = draws
        self.equations = equations
        self.isProbit = isProbit
        variableOf = all.map { $0 % width }
        equationOf = own
        self.slots = slots
        self.slotOf = slotOf
        bendEquations = draws.bends.map { own[places.count + $0.0] }
        randomOf = (0..<equations).map { e in structure.entries.indices.filter { structure.entries[$0].column / width == e } }
    }

    var parameterCount: Int { draws.loadCount }
    /// How much longer one probability takes than with the logit.
    var workOfRow: Int { isProbit ? 40 : 1 }
    /// The variable of every parameter, from a row of the design matrix.
    func loads(_ x: (Int) -> Double) -> [Double] { variableOf.map(x) }
}

/// The probabilities of one row after another, for all draws of its unit. Used by one thread.
final class DrawnProbabilities {
    let layout: MultinomialLayout, coefficients: DrawnCoefficients
    /// b, with zero for lognormal coefficients, which have no fixed part.
    let fixed: [Double]
    private let count: Int
    /// For each category but the base, first the index and then the probability for every draw.
    let p: UnsafeMutablePointer<Double>
    private let largest: UnsafeMutablePointer<Double>, sum: UnsafeMutablePointer<Double>
    /// For the probit, with room for the indices of one draw.
    let choice: ProbitChoice?
    private let index: UnsafeMutablePointer<Double>

    init(_ layout: MultinomialLayout, _ parameters: [Double], _ source: any DrawSource, draws: Int) {
        let columns = layout.draws.columns
        self.layout = layout
        count = draws
        fixed = (0..<columns).map { layout.draws.factorOf[$0] == 0 ? parameters[$0] : 0 }
        coefficients = DrawnCoefficients(layout.draws, Array(parameters.prefix(columns)), Array(parameters.dropFirst(columns)), source, draws: draws)
        p = .allocate(capacity: draws * layout.equations)
        largest = .allocate(capacity: draws)
        sum = .allocate(capacity: draws)
        choice = layout.isProbit ? ProbitChoice(equations: layout.equations) : nil
        index = .allocate(capacity: layout.equations)
    }

    /// The indices of one draw, after `setIndices`.
    func indices(_ d: Int) -> UnsafePointer<Double> {
        for e in 0..<layout.equations { index[e] = p[e * count + d] }
        return UnsafePointer(index)
    }

    deinit {
        p.deallocate()
        largest.deallocate()
        sum.deallocate()
        index.deallocate()
    }

    func setIndices(_ loads: UnsafePointer<Double>) {
        for d in 0..<count { largest[d] = 0 }
        for e in 0..<layout.equations { for d in 0..<count { p[e * count + d] = 0 } }
        var middle = [Double](repeating: 0, count: layout.equations)
        for j in fixed.indices { middle[layout.equationOf[j]] += loads[j] * fixed[j] }
        for e in 0..<layout.equations {
            let own = p + e * count
            for d in 0..<count { own[d] = middle[e] }
            for a in layout.randomOf[e] { coefficients.add(a, times: loads[layout.draws.columns + layout.draws.diagonal[a]], to: own) }
            for d in 0..<count { largest[d] = max(largest[d], own[d]) }
        }
        if choice != nil { return }
        // The largest index is taken out before the exponentials, so that they cannot overflow.
        for d in 0..<count { sum[d] = exp(-largest[d]) }
        for e in 0..<layout.equations {
            let own = p + e * count
            for d in 0..<count { sum[d] += exp(own[d] - largest[d]) }
        }
    }

    /// Adds log p of the category that occurred, for every draw; (111).
    func addLogProbability(_ loads: UnsafePointer<Double>, category: Int, to total: UnsafeMutablePointer<Double>) {
        setIndices(loads)
        if let choice {
            for d in 0..<count { total[d] += choice.logProbability(indices(d), category) }
            return
        }
        for d in 0..<count { total[d] -= largest[d] + log(sum[d]) }
        guard category > 0 else { return }
        let own = p + (category - 1) * count
        for d in 0..<count { total[d] += own[d] }
    }

    /// Fills `p` with probabilities.
    func setProbabilities(_ loads: UnsafePointer<Double>) {
        setIndices(loads)
        if let choice {
            for d in 0..<count {
                choice.setShares(indices(d), needsDerivatives: false)
                for e in 0..<layout.equations { p[e * count + d] = choice.shares[e + 1] }
            }
            return
        }
        for e in 0..<layout.equations {
            let own = p + e * count
            for d in 0..<count { own[d] = exp(own[d] - largest[d]) / sum[d] }
        }
    }
}

/// The simulated log-likelihood of the multinomial logit, or probit, with random coefficients. Docs/Maths.md, section 7, (110) to (113), and
/// section 12, (140).
/// The parameters are the coefficients, with the mean or m of each random one in its place, then log σ or the entries of Γ.
struct SimulatedMultinomial: DrawObjective {
    let y: [Int]
    /// The rows of each unit.
    let members: [[Int]]
    private(set) var source: any DrawSource
    let draws: Int
    let layout: MultinomialLayout
    /// Row after row, the variable of every parameter.
    private let loads: [Double]
    private var units = UnitSums()

    init(x: Matrix, y: [Double], places: [Int], equations: Int, isProbit: Bool, _ structure: RandomParameterStructure, members: [[Int]],
         source: any DrawSource, draws: Int) {
        self.y = y.map { Int($0) }
        self.members = members
        self.source = source
        self.draws = draws
        let layout = MultinomialLayout(places: places, width: x.columns, equations: equations, isProbit: isProbit, structure)
        self.layout = layout
        loads = (0..<x.rows).flatMap { i in layout.loads { x[i, $0] } }
    }

    var parameterCount: Int { layout.parameterCount }

    func value(at p: [Double]) -> Double { sums(p, needsDerivatives: false).value }
    func gradient(at p: [Double]) -> [Double] { sums(p, needsDerivatives: true).gradient }
    func hessian(at p: [Double]) -> Matrix {
        Matrix(rows: parameterCount, columns: parameterCount, columnMajor: sums(p, needsDerivatives: true).hessian)
    }
    func effectiveDraws(at p: [Double]) -> [Double] {
        UnitSums.effectiveDraws(units: members.count, cost: 2 * draws * y.count * layout.equations * layout.workOfRow) { Work(self, p) }
    }

    var usesPlaces: Bool { !(source is HaltonDraws) }

    func placed(at p: [Double]) -> any DrawObjective {
        guard let base = source as? SobolDraws ?? (source as? PlacedDraws)?.base else { return self }
        let drawn = DrawnProbabilities(layout, p, base, draws: 1)
        let placer = DrawPlacer(base: base, entries: layout.draws.entries, means: drawn.coefficients.means, factor: drawn.coefficients.factor)
        let cost = 3 * SobolDraws.placingCount * UnitSums.size * max(1, y.count / max(1, members.count)) * layout.equations * layout.workOfRow
        var other = self
        other.units = UnitSums()
        let fixed = drawn.fixed
        other.source = placer.find(cost: cost) { Curve(self, fixed) }
        return other
    }

    /// One unit as a function of its own random parts.
    private final class Curve: UnitCurve {
        let model: SimulatedMultinomial, fixed: [Double]
        private var own: [Int] = []
        /// Row after row: the index of each category without the random parts, and the variables of the random coefficients.
        private var middle: [Double] = [], z: [Double] = []
        private var index: [Double]
        private let k: Int, equations: Int, equationOf: [Int], choice: ProbitChoice?

        init(_ model: SimulatedMultinomial, _ fixed: [Double]) {
            self.model = model
            self.fixed = fixed
            let layout = model.layout
            (k, equations) = (layout.draws.entries.count, layout.equations)
            equationOf = layout.draws.diagonal.map { layout.equationOf[layout.draws.columns + $0] }
            index = [Double](repeating: 0, count: equations)
            choice = layout.isProbit ? ProbitChoice(equations: equations) : nil
        }

        func move(to unit: Int) {
            let layout = model.layout, n = model.parameterCount
            own = model.members[unit]
            middle = [Double](repeating: 0, count: own.count * equations)
            for t in own.indices { for j in fixed.indices { middle[t * equations + layout.equationOf[j]] += model.loads[own[t] * n + j] * fixed[j] } }
            z = own.flatMap { i in layout.draws.diagonal.map { model.loads[i * n + layout.draws.columns + $0] } }
        }

        /// Fills `index` and returns the largest one, or 0 for the base, and the sum of the exponentials without it.
        private func setIndex(_ t: Int, _ parts: UnsafePointer<Double>) -> (largest: Double, sum: Double) {
            for e in 0..<equations { index[e] = middle[t * equations + e] }
            for a in 0..<k { index[equationOf[a]] += z[t * k + a] * parts[a] }
            if choice != nil { return (0, 0) }
            var largest = 0.0
            for e in 0..<equations { largest = max(largest, index[e]) }
            var sum = exp(-largest)
            for e in 0..<equations { sum += exp(index[e] - largest) }
            return (largest, sum)
        }

        func value(_ parts: UnsafePointer<Double>) -> Double {
            var total = 0.0
            for t in own.indices {
                let (largest, sum) = setIndex(t, parts), category = model.y[own[t]]
                if let choice {
                    total += choice.logProbability(index, category)
                    continue
                }
                total += (category > 0 ? index[category - 1] : 0) - largest - log(sum)
            }
            return total
        }

        func add(_ parts: UnsafePointer<Double>, gradient: inout [Double], curvature: inout [Double]) {
            for t in own.indices {
                let (largest, sum) = setIndex(t, parts), category = model.y[own[t]]
                if let choice {
                    _ = choice.setDerivatives(index, category)
                    for a in 0..<k {
                        let e = equationOf[a], za = z[t * k + a]
                        gradient[a] += za * choice.gradient[e]
                        for b in 0..<k { curvature[a * k + b] -= za * z[t * k + b] * choice.curvature[e * equations + equationOf[b]] }
                    }
                    continue
                }
                for e in 0..<equations { index[e] = exp(index[e] - largest) / sum }
                for a in 0..<k {
                    let e = equationOf[a], za = z[t * k + a]
                    gradient[a] += za * ((category == e + 1 ? 1 : 0) - index[e])
                    for b in 0..<k {
                        let f = equationOf[b]
                        curvature[a * k + b] += za * z[t * k + b] * index[e] * ((e == f ? 1 : 0) - index[f])
                    }
                }
            }
        }
    }

    private func sums(_ p: [Double], needsDerivatives: Bool) -> SimulatedSums {
        let cost = draws * UnitSums.size * max(1, y.count / max(1, members.count)) * layout.equations * layout.workOfRow * (needsDerivatives ? 6 : 2)
        return units.sums(p, units: members.count, needsDerivatives: needsDerivatives, cost: cost) { Work(self, p) }
    }

    private final class Work: UnitWork {
        let model: SimulatedMultinomial, drawn: DrawnProbabilities
        var sums = SimulatedSums()
        private let r: Int, n: Int
        /// The log-likelihood of the unit for each draw, then the weight π of the draw.
        private var weights: [Double]

        init(_ model: SimulatedMultinomial, _ p: [Double]) {
            self.model = model
            drawn = DrawnProbabilities(model.layout, p, model.source, draws: model.draws)
            (r, n) = (model.draws, model.parameterCount)
            weights = [Double](repeating: 0, count: r)
            sums.gradient = [Double](repeating: 0, count: n)
            sums.hessian = [Double](repeating: 0, count: n * n)
        }

        var effectiveDraws: Double {
            let sum = weights.reduce(0, +)
            return sum * sum / weights.reduce(0) { $0 + $1 * $1 }
        }

        func add(_ u: Int, needsDerivatives: Bool) {
            let own = model.members[u]
            drawn.coefficients.move(to: u)
            for d in 0..<r { weights[d] = drawn.coefficients.weights[d] }
            model.loads.withUnsafeBufferPointer { loads in
                weights.withUnsafeMutableBufferPointer { weights in
                    for i in own { drawn.addLogProbability(loads.baseAddress! + i * n, category: model.y[i], to: weights.baseAddress!) }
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

        /// (89) with (113).
        private func addDerivatives(_ own: [Int], _ loads: UnsafePointer<Double>) {
            let layout = model.layout, isSingle = own.count == 1, slots = layout.slots, q = slots.count, equations = layout.equations
            let pairs = layout.draws.bends, e = pairs.count, f = layout.draws.factorCount, k = layout.draws.columns
            let factors = drawn.coefficients.factors, bends = drawn.coefficients.bends, p = drawn.p
            var scores = [Double](repeating: 0, count: isSingle ? 0 : r * n)
            let equationOf = layout.equationOf, slotOf = layout.slotOf
            // Averages over the draws of one row: of the first and second derivatives by category and factor, and of the first ones times the
            // second derivatives of the index in Γ. For units with several rows the squares are added draw by draw instead.
            var first = [Double](repeating: 0, count: q), second = [Double](repeating: 0, count: q * q), bend = [Double](repeating: 0, count: e)
            var slope = [Double](repeating: 0, count: equations), curve = [Double](repeating: 0, count: equations * equations), at = first
            for i in own {
                let own = loads + i * n
                if drawn.choice == nil { drawn.setProbabilities(own) } else { drawn.setIndices(own) }
                var row = Array(UnsafeBufferPointer(start: own, count: n))
                if let scales = drawn.coefficients.scales { for j in 0..<n { row[j] *= scales[j] } }
                for a in 0..<q { first[a] = 0 }
                for a in 0..<(q * q) { second[a] = 0 }
                for a in 0..<e { bend[a] = 0 }
                for d in 0..<r where weights[d] > 1e-20 {
                    let w = weights[d], c = factors + d * f
                    if let choice = drawn.choice {
                        _ = choice.setDerivatives(drawn.indices(d), model.y[i])
                        for m in 0..<equations { slope[m] = choice.gradient[m] }
                    } else {
                        for m in 0..<equations { slope[m] = (model.y[i] == m + 1 ? 1 : 0) - p[m * r + d] }
                    }
                    for m in 0..<equations {
                        for l in 0...m {
                            let bend = drawn.choice.map { $0.curvature[m * equations + l] } ?? p[m * r + d] * (p[l * r + d] - (l == m ? 1 : 0))
                            let square = bend + (isSingle ? slope[m] * slope[l] : 0)
                            curve[m * equations + l] = w * square
                            curve[l * equations + m] = w * square
                        }
                    }
                    for a in 0..<q {
                        at[a] = c[slots[a].factor]
                        first[a] += w * slope[slots[a].equation] * at[a]
                        let row = slots[a].equation * equations
                        for b in 0...a { second[a * q + b] += curve[row + slots[b].equation] * at[a] * at[b] }
                    }
                    for a in 0..<e { bend[a] += w * slope[layout.bendEquations[a]] * bends[d * e + a] }
                    if !isSingle {
                        scores.withUnsafeMutableBufferPointer { scores in
                            let own = scores.baseAddress! + d * n
                            for j in 0..<n { own[j] += slope[equationOf[j]] * row[j] * at[slotOf[j]] }
                        }
                    }
                }
                // Back to the parameters, each of which goes with one variable, one category and one factor.
                func gradient(_ j: Int) -> Double { row[j] * first[layout.slotOf[j]] }
                for j in 0..<n {
                    let a = layout.slotOf[j], own = gradient(j)
                    sums.gradient[j] += own
                    for l in 0...j {
                        let b = layout.slotOf[l]
                        addPair(j, l, row[j] * row[l] * second[max(a, b) * q + min(a, b)] - (isSingle ? own * gradient(l) : 0))
                    }
                }
                // The second derivatives of the index itself; (87) and (106).
                for a in 0..<e { addPair(k + pairs[a].0, k + pairs[a].1, row[k + pairs[a].0] * bend[a]) }
                for (s, spread) in layout.draws.spreads.enumerated() {
                    guard let mean = layout.draws.places[spread.row], layout.draws.factorOf[mean] > 0 else { continue }
                    if spread.row == spread.column { sums.hessian[mean * n + mean] += row[k + s] * first[layout.slotOf[mean]] }
                    addPair(mean, k + s, row[k + s] * first[layout.slotOf[k + s]])
                }
            }
            guard !isSingle else { return }
            ScoreSquares.add(scores, weights, n, to: &sums.hessian)
        }

        private func addPair(_ i: Int, _ j: Int, _ value: Double) {
            sums.hessian[i * n + j] += value
            if i != j { sums.hessian[j * n + i] += value }
        }
    }
}
