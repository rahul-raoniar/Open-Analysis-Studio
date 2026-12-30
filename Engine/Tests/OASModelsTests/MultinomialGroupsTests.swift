import Foundation
import Testing
@testable import OASCore
@testable import OASData
@testable import OASModels

/// The multinomial logit with random intercepts and slopes. Docs/Maths.md, section 11. The comparison with R and Python is in ReferenceTests.
struct MultinomialGroupsTests {
    static let n = 40
    static let x = Matrix(columns: [[Double](repeating: 1, count: n), (0..<n).map { sin(Double($0) * 1.7) }, (0..<n).map { Double($0 * 7 % 5) - 2 }])
    /// Seven groups of different size, the first with a single row.
    static let groups = (0..<n).map { i in [0, 1, 4, 9, 16, 24, 31].lastIndex { $0 <= i }! }

    /// `effects` are pairs of a column and a category, counted from 0 without the base.
    static func model(_ effects: [(Int, Int)], categories: Int, isCorrelated: Bool = true, isProbit: Bool = false) -> MultinomialGroupsLikelihood {
        MultinomialGroupsLikelihood(x: x, y: (0..<n).map { Double($0 * $0 % 11 % categories) }, z: Matrix(columns: effects.map { x.column($0.0) }),
                                    categoryOf: effects.map(\.1), equations: categories - 1, isProbit: isProbit, isCorrelated: isCorrelated, groups: groups, count: 7,
                                    backend: LinearAlgebra.defaultBackend)
    }
    static func point(_ model: MultinomialGroupsLikelihood) -> [Double] { (0..<model.parameterCount).map { 0.6 * sin(1.7 * Double($0) + 0.4) } }

    @Test(arguments: [false, true])
    func derivatives(isCorrelated: Bool) {
        for (categories, effects): (Int, [(Int, Int)]) in [
            (3, [(0, 1)]), (3, [(0, 0), (0, 1)]), (3, [(0, 0), (1, 0)]), (4, [(1, 0), (2, 2)]), (3, [(0, 0), (0, 1), (1, 1)]), (4, [(0, 0), (0, 1), (0, 2)]),
        ] {
            let model = Self.model(effects, categories: categories, isCorrelated: isCorrelated), p = Self.point(model)
            for (a, b) in zip(model.gradient(at: p), NumericalDerivatives.gradient(at: p, value: model.value)) { #expect(abs(a - b) < 1e-5 * max(1, abs(a))) }
            let numeric = NumericalDerivatives.hessian(at: p, gradient: model.gradient)
            for (a, b) in zip(model.hessian(at: p).storage, numeric.storage) { #expect(abs(a - b) < 2e-6 * max(1, abs(a))) }
        }
    }

    /// With two categories this is the binary logit of section 3.
    @Test(arguments: [false, true])
    func twoCategoriesAreBinary(isCorrelated: Bool) {
        let model = Self.model([(0, 0), (1, 0), (2, 0)], categories: 2, isCorrelated: isCorrelated), p = Self.point(model)
        let binary = RandomSlopesLikelihood(x: Self.x, z: Self.x, isCorrelated: isCorrelated, offset: nil, rows: BinaryRows(y: model.y.map(Double.init), link: .logit),
                                            groups: Self.groups, count: 7, backend: LinearAlgebra.defaultBackend)
        #expect(p.count == binary.parameterCount && abs(model.value(at: p) - binary.value(at: p)) < 1e-9)
        for (a, b) in zip(model.gradient(at: p), binary.gradient(at: p)) { #expect(abs(a - b) < 1e-8) }
        for (a, b) in zip(model.hessian(at: p).storage, binary.hessian(at: p).storage) { #expect(abs(a - b) < 1e-7) }
        for (a, b) in zip(model.effects(at: p).joined(), binary.effects(at: p).joined()) { #expect(abs(a - b) < 1e-8) }
        #expect(abs(model.slopeAtZero(Array(p.prefix(3))) - binary.slopeAtZero(Array(p.prefix(3)))) < 1e-10)
    }

    /// The rule (131) against a finer one.
    @Test func integralsSettle() {
        for scale in [0.0, 1.2] {
            let model = Self.model([(0, 0), (0, 1)], categories: 3)
            var fine = model, p = Self.point(model)
            fine.tolerance = 1e-12
            p[6] += scale
            p[8] += scale
            #expect(abs(model.value(at: p) - fine.value(at: p)) < 1e-8)
        }
    }

    /// 60 people with 8 rows each.
    static let columns: [DataColumn] = {
        func wave(_ i: Int, _ a: Double) -> Double { let x = sin(Double(i + 1) * a) * 43758.5453; return x - x.rounded(.down) }
        let rows = 0..<480, person = rows.map { $0 / 8 }, x = rows.map { 4 * wave($0, 12.9898) - 2 }
        let choice = rows.map { i -> String in
            let u = person[i], a = 3 * (wave(u, 3.17) - 0.5), b = 4 * (wave(u, 7.77) - 0.5) + 0.5 * a
            let p = exp(0.2 + a + 0.6 * x[i]), q = exp(-0.3 + b - 0.4 * x[i]), total = 1 + p + q, draw = wave(i, 78.233)
            return draw < 1 / total ? "car" : draw < (1 + p) / total ? "bus" : "train"
        }
        let cells: [(String, [Cell])] = [
            ("person", person.map { .text("P\($0)") }), ("x", x.map { .number($0) }), ("choice", choice.map { .text($0) }),
            ("fixed", person.map { .text($0 % 2 == 0 ? "no" : "yes") }), ("always", rows.map { .text(person[$0] < 20 ? "bus" : choice[$0] == "bus" ? "car" : choice[$0]) }),
            ("kind", rows.map { .text(["a", "b", "c"][$0 * 7 % 3]) }),
        ]
        return cells.enumerated().map { DataColumn(id: $0, name: $1.0, cells: $1.1) }
    }()

    static func fit(_ effects: [(Int?, String)], base: String = "car", outcome: Int = 2, isCorrelated: Bool = true,
                    predictors: [ModelSpecification.Predictor] = [.init(column: 1)]) throws -> FittedModel {
        var spec = ModelSpecification(family: .multinomial, outcome: outcome, baseOutcome: base, group: 0, predictors: predictors)
        spec.effects = .mixed
        spec.randomCategoryEffects = Set(effects.map { .init(variable: $0.0, category: $0.1) })
        spec.correlatesRandomEffects = isCorrelated
        return try FittedModel(spec, columns: columns)
    }

    /// (114): correlated intercepts in all categories give the same model with any base.
    @Test func baseDoesNotMatter() throws {
        let a = try Self.fit([(nil, "bus"), (nil, "train")]), b = try Self.fit([(nil, "bus"), (nil, "car")], base: "train")
        #expect(abs(a.logLikelihood - b.logLikelihood) < 1e-6)
        let p = try a.predict([1: .number(0.4)]), q = try b.predict([1: .number(0.4)])
        for one in p.categories { #expect(abs(one.value - q.categories.first { $0.category == one.category }!.value) < 1e-6) }
        #expect(a.categoryEffects.map(\.name) == ["bus: intercept", "train: intercept"] && a.extraParameters.count == 3 && a.correlationTest?.df == 1)
        #expect(a.categoryEffects.allSatisfy { $0.groups.count == 60 && $0.intraclass != nil && $0.test?.reference == .mixture })
    }

    /// Averages over new groups, their slopes and all derivatives against differences.
    @Test func averages() throws {
        var spec = ModelSpecification(family: .multinomial, outcome: 2, baseOutcome: "car", group: 0, predictors: [.init(column: 1), .init(column: 5, reference: "a")])
        spec.effects = .mixed
        spec.randomCategoryEffects = [.init(variable: nil, category: "bus"), .init(variable: 1, category: "bus"), .init(variable: 1, category: "train")]
        let design = try Design(spec, columns: Self.columns), x = [1, 0.7, 1, 0], h = 1e-4
        // Two sets of four coefficients, then Γ for three correlated effects.
        let p = [0.2, 0.6, -0.3, 0.4, -0.3, -0.4, 0.5, 0.1, -0.2, 0.3, -0.5, -0.4, 0.2, -0.6]
        let own = GroupAverages(design, p, isProbit: false).average(x, slopesIn: [1])
        #expect(abs(own.values.reduce(0, +) - 1) < 1e-8 && abs(own.slopes[0].reduce(0, +)) < 1e-8)
        func moved(_ size: Double) -> [Double] { GroupAverages(design, p, isProbit: false).average([1, 0.7 + size, 1, 0]).values }
        for (a, b) in zip(own.slopes[0], zip(moved(h), moved(-h)).map { ($0 - $1) / (2 * h) }) { #expect(abs(a - b) < 1e-6) }
        for k in p.indices {
            var up = p, down = p
            up[k] += h
            down[k] -= h
            let high = GroupAverages(design, up, isProbit: false).average(x, slopesIn: [1]), low = GroupAverages(design, down, isProbit: false).average(x, slopesIn: [1])
            for c in 0..<3 {
                #expect(abs(own.gradients[c][k] - (high.values[c] - low.values[c]) / (2 * h)) < 1e-6)
                #expect(abs(own.slopeGradients[0][c][k] - (high.slopes[0][c] - low.slopes[0][c]) / (2 * h)) < 1e-6)
            }
        }
    }

    @Test func refusals() {
        #expect(throws: ModelError.needsRandomEffect) { try Self.fit([]) }
        #expect(throws: ModelError.tooManyCategoryEffects(4)) { try Self.fit([(nil, "bus"), (nil, "train"), (1, "bus"), (1, "train")]) }
        // A yes/no variable that is constant within groups, with the intercept of the same category.
        #expect(throws: ModelError.inseparableGroupEffects(["bus: intercept", "bus: fixed = yes"], areCorrelated: true)) {
            try Self.fit([(nil, "bus"), (3, "bus")], predictors: [.init(column: 1), .init(column: 3, reference: "no")])
        }
        // (133): the people who take the bus never take anything else.
        #expect(throws: ModelError.categoriesNeverMeet(group: "person", outcome: "always", ["bus"])) { try Self.fit([(nil, "bus")], outcome: 4) }
        #expect(throws: ModelError.categoriesNeverMeet(group: "person", outcome: "always", ["car", "train"])) {
            try Self.fit([(nil, "car"), (nil, "train")], base: "bus", outcome: 4)
        }
    }
}
