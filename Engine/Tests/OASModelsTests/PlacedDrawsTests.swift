import Foundation
import OASCore
import OASData
import Testing
@testable import OASModels

/// Draws placed around each unit, and more than five random coefficients. Docs/Maths.md, section 10.
struct PlacedDrawsTests {
    typealias Entries = [(Int, CoefficientDistribution)]
    private static let n = 48
    private static let x = Matrix(columns: [
        [Double](repeating: 1, count: n), (0..<n).map { sin(Double($0) * 1.7) }, (0..<n).map { Double($0 * 7 % 3 == 0 ? 1 : 0) },
    ])
    private static let panel: [[Int]] = {
        let starts = [0, 1, 3, 8, 13, 20, 29, 38, 48]
        return zip(starts, starts.dropFirst()).map { Array($0..<$1) }
    }()
    private static let counts = (0..<n).map { Double($0 * $0 % 5) }

    private static func structure(_ entries: Entries, draws: Int, isCorrelated: Bool = false) -> RandomParameterStructure {
        RandomParameterStructure(entries: entries.enumerated().map { .init(column: $1.0, distribution: $1.1, position: $0) }, draws: draws, kind: .placed,
                                 allowsCorrelation: isCorrelated)
    }
    private static func model(_ rows: some RowLikelihood, _ entries: Entries, draws: Int = 512, isOrdered: Bool = false, isCorrelated: Bool = false) -> any DrawObjective {
        let used = structure(entries, draws: draws, isCorrelated: isCorrelated), first = isOrdered ? 1 : 0
        return SimulatedLikelihood(x: Matrix(columns: (first..<3).map(x.column)), z: Matrix(columns: used.entries.map { x.column($0.column) }),
                                   places: used.entries.map { $0.column >= first ? $0.column - first : nil }, used, offset: nil, rows: rows,
                                   members: panel, source: SobolDraws(used, units: panel.count), draws: draws)
    }

    /// Numbers from Validation/maths/many_draws.py, whose Sobol sequence is that of SciPy before the scrambling.
    @Test func sequences() {
        let sobol: [[Double]] = [
            [0x1.9ef0575p-3, 0x1.47141404p-1, 0x1.cc918138p-2], [0x1.ce5603dcp-1, 0x1.d4641428p-2, 0x1.24d1e7p-7], [0x1.fce5c87p-3, 0x1.0900102cp-1, 0x1.af9f939cp-1],
            [0x1.accbc238p-2, 0x1.8c2ace14p-1, 0x1.04dcd844p-1], [0x1.388be39cp-1, 0x1.45b84ec8p-2, 0x1.d600393cp-1], [0x1.e4f294p-9, 0x1.acc77974p-1, 0x1.6ea2e538p-2],
            [0x1.5041c828p-2, 0x1.454f068cp-1, 0x1.9c8f0af4p-1], [0x1.511e3d54p-1, 0x1.314f2af8p-2, 0x1.e2d1e584p-1], [0x1.fee61de8p-2, 0x1.64b7cbb4p-1, 0x1.1602ceap-4],
            [0x1.5af47bfp-3, 0x1.a9259004p-1, 0x1.06672af8p-2],
        ]
        let halton: [[Double]] = [
            [0.8001342761549495, 0.19954833865494948, 0.9417634952101253], [0.20380055675009828, 0.5371338900834317, 0.006005630627850805],
            [0.6145021187678538, 0.8145021187678537, 0.3280780547678535], [0.72033815454506, 0.0060524402593458955, 0.17078180385749955],
            [0.38881964304326094, 0.025183279406897276, 0.7234132585044277], [0.7334183513539713, 0.42572604366166356, 0.7375183685703144],
            [0.5703503279525858, 0.7468209161878798, 0.6043100858718692], [0.681051228225371, 0.20736701769905516, 0.11073396708193528],
            [0.9750985788750026, 0.5837942310489156, 0.6585424226850669], [0.11413259977886994, 0.6658567377099043, 0.9547783871016571],
        ]
        for d in 0..<10 {
            let own = ScrambledSobol(dimension: d, seed: 1), other = ScrambledHalton(dimension: d, seed: 77)
            #expect([0, 1, 2].map(own.element) == sobol[d])
            for (t, value) in zip([511, 512, 1_000_003], halton[d]) { #expect(abs(other.element(t) - value) < 1e-14) }
            // Each block of 512 has one number in each of 512 equal cells.
            #expect(Set((1024..<1536).map { Int(own.element($0) * 512) }).count == 512)
        }
    }

    /// With two random coefficients a fine grid gives the integral almost exactly.
    @Test(arguments: [CoefficientDistribution.normal, .lognormal, .uniform, .triangular], [false, true])
    func approachesTheIntegral(distribution: CoefficientDistribution, isCount: Bool) {
        let y = isCount ? Self.counts : Self.counts.map { min($0, 1) }, b = [0.2, 0.3, -0.5], sigma = [0.6, 0.5]
        func log(_ i: Int, _ index: Double) -> Double {
            isCount ? y[i] * index - exp(index) - lgamma(y[i] + 1) : -log1p(exp(y[i] == 1 ? -index : index))
        }
        let step = 0.04, grid = (-200...200).map { Double($0) * step }
        let parts = grid.map { v in
            let w = distribution.term(v).value
            return (constant: 0.6 * v, slope: distribution.isLognormal ? exp(-0.5 + sigma[1] * w) : -0.5 + sigma[1] * w, height: exp(-v * v / 2) * step / (2 * Double.pi).squareRoot())
        }
        var exact = 0.0
        for rows in Self.panel {
            var sum = 0.0
            for a in parts { for c in parts {
                let value = rows.reduce(0) { $0 + log($1, b[0] + a.constant + b[1] * Self.x[$1, 1] + c.slope * Self.x[$1, 2]) }
                sum += exp(value) * a.height * c.height
            } }
            exact += Foundation.log(sum)
        }
        let entries: Entries = [(0, .normal), (2, distribution)], p = b + sigma.map { Foundation.log($0) }
        let model = isCount ? Self.model(PoissonRows(y), entries, draws: 4096) : Self.model(BinaryRows(y: y, link: .logit), entries, draws: 4096)
        #expect(abs(model.placed(at: p).value(at: p) - exact) < 2e-3)
        #expect(model.placed(at: p).effectiveDraws(at: p).allSatisfy { $0 > 1000 })
    }

    /// The places stay fixed, so the derivatives are those of a plain sum.
    @Test(arguments: [0, 1, 2], [false, true])
    func derivatives(kind: Int, isCorrelated: Bool) {
        for entries: Entries in [[(1, .normal), (2, .negativeLognormal)], isCorrelated ? [(1, .lognormal), (2, .normal)] : [(1, .uniform), (2, .triangular)]] {
            let model = switch kind {
            case 0: Self.model(BinaryRows(y: Self.counts.map { min($0, 1) }, link: .probit), entries, isCorrelated: isCorrelated)
            case 1: Self.model(NegativeBinomialRows(Self.counts), entries, isCorrelated: isCorrelated)
            default: Self.model(OrderedRows(y: Self.counts.map { min($0, 3) }, categoryCount: 4, link: .logit), entries, isOrdered: true, isCorrelated: isCorrelated)
            }
            let head = [[0.1, 0.3, -0.4], [0.1, 0.3, -0.4, -0.7], [0.3, -0.4, -1, 0.2, 0.9]][kind], p = head + (isCorrelated ? [-0.6, 0.2, -0.4] : [-0.6, -0.4])
            let placed = model.placed(at: p.map { $0 + 0.05 })
            for (a, b) in zip(placed.gradient(at: p), NumericalDerivatives.gradient(at: p, value: placed.value)) { #expect(abs(a - b) < 1e-6 * max(1, abs(a))) }
            let numeric = NumericalDerivatives.hessian(at: p, gradient: placed.gradient)
            for (a, b) in zip(placed.hessian(at: p).storage, numeric.storage) { #expect(abs(a - b) < 2e-6 * max(1, abs(a))) }
        }
    }

    /// With two categories the multinomial logit is the binary one, places included.
    @Test(arguments: [false, true])
    func twoCategoriesAreBinary(isCorrelated: Bool) {
        let entries: Entries = [(0, .normal), (1, .lognormal), (2, .normal)], own = Self.structure(entries, draws: 512, isCorrelated: isCorrelated)
        let y = Self.counts.map { min($0, 1) }, binary = Self.model(BinaryRows(y: y, link: .logit), entries, isCorrelated: isCorrelated)
        let model = SimulatedMultinomial(x: Self.x, y: y, places: [0, 1, 2], equations: 1, isProbit: false, own, members: Self.panel,
                                         source: SobolDraws(own, units: Self.panel.count), draws: 512)
        let p = [0.2, -0.7, 0.4, -0.5, 0.3, -0.8] + (isCorrelated ? [0.2, -0.1, -0.6] : [])
        #expect(p.count == model.parameterCount)
        #expect(abs(model.placed(at: p).value(at: p) - binary.placed(at: p).value(at: p)) < 1e-9)
    }

    // MARK: Fits

    /// Units with ten rows and seven variables, the first `random` of which have effects that differ.
    static func data(units: Int, random: Int, isCount: Bool = false) -> [DataColumn] {
        let own = (0..<7).map { ScrambledHalton(dimension: $0, seed: 5) }, other = (0..<8).map { ScrambledHalton(dimension: $0, seed: 6) }
        var cells = [[Cell]](repeating: [], count: 9)
        for i in 0..<(units * 10) {
            let x = (0..<7).map { Distributions.normalQuantile(other[$0].element(i)) }
            var index = 0.2
            for k in 0..<7 { index += x[k] * (0.3 + (k < random ? 0.7 * Distributions.normalQuantile(own[k].element(i / 10)) : 0)) }
            let u = other[7].element(i)
            if isCount {
                var count = 0.0, p = exp(-exp(0.5 * index)), left = u
                while left > p, count < 100 { left -= p; count += 1; p *= exp(0.5 * index) / count }
                cells[0].append(.number(count))
            } else { cells[0].append(.text(log(u / (1 - u)) < index ? "Yes" : "No")) }
            for k in 0..<7 { cells[k + 1].append(.number(x[k])) }
            cells[8].append(.text("u\(i / 10)"))
        }
        return (["y"] + (1...7).map { "x\($0)" } + ["unit"]).enumerated().map { DataColumn(id: $0, name: $1, cells: cells[$0]) }
    }
    static func specification(_ family: ModelFamily = .logit, random: Int, draws: Int = 512) -> ModelSpecification {
        var spec = ModelSpecification(family: family, outcome: 0, event: "Yes", predictors: (1...7).map { .init(column: $0) })
        spec.effects = .randomParameters
        spec.randomCoefficients = Dictionary(uniqueKeysWithValues: (1...random).map { ($0, .normal) })
        spec.panel = 8
        spec.drawKind = .placed
        spec.draws = draws
        spec.skipsVariableTests = true
        return spec
    }

    /// The places belong to the estimates, so neither the method nor the way there matters.
    @Test(arguments: [false, true])
    func methodsAgree(isCount: Bool) throws {
        let data = Self.data(units: 120, random: 3, isCount: isCount), spec = Self.specification(isCount ? .poisson : .logit, random: 3)
        let a = try FittedModel(spec, columns: data), b = try FittedModel(spec, columns: data, backend: PureSwiftBackend(), method: .bfgs)
        #expect(abs(a.logLikelihood - b.logLikelihood) < 1e-6)
        for (p, q) in zip(a.parameters, b.parameters) { #expect(abs(p - q) < 1e-6) }
        for (p, q) in zip(a.covariance.diagonal, b.covariance.diagonal) { #expect(abs(p - q) < 1e-6) }
        #expect(a.randomCoefficients.allSatisfy { $0.deviation > 0.1 && $0.deviation < 1.2 })
    }

    @Test func sixCoefficients() throws {
        let data = Self.data(units: 100, random: 6), fit = try FittedModel(Self.specification(random: 6), columns: data)
        #expect(fit.randomCoefficients.count == 6 && fit.slopeTests.count == 6)
        // 6 parameters of spread and only 100 units.
        #expect(fit.warnings.contains(.fewUnits(units: 100, spreads: 6)))
        #expect(fit.fitted.allSatisfy { $0 > 0 && $0 < 1 })
    }

    @Test func limits() throws {
        let data = Self.data(units: 40, random: 1)
        var spec = Self.specification(random: 6)
        spec.panel = nil
        #expect(throws: ModelError.manyRandomParametersNeedPanel(6)) { try Design(spec, columns: data) }
        spec = Self.specification(random: 6)
        spec.drawKind = .halton
        #expect(throws: ModelError.manyRandomParametersNeedPlacedDraws(6)) { try Design(spec, columns: data) }
        #expect(!Self.specification(random: 6, draws: 1000).hasValidDraws && Self.specification(random: 6, draws: 1024).hasValidDraws)
    }

    /// Files from earlier versions have no kind of draw, and models with Halton draws are still written without one.
    @Test func earlierFiles() throws {
        var spec = Self.specification(random: 2)
        #expect(try JSONDecoder().decode(ModelSpecification.self, from: JSONEncoder().encode(spec)).drawKind == .placed)
        spec.drawKind = .halton
        let text = String(decoding: try JSONEncoder().encode(spec), as: UTF8.self)
        #expect(!text.contains("rawKind") && !text.contains("DrawKind"))
        #expect(try JSONDecoder().decode(ModelSpecification.self, from: Data(text.utf8)).drawKind == .halton)
    }
}
