import Foundation
import OASCore
import OASData
import Testing
@testable import OASModels

/// Docs/Maths.md, section 31.
@Suite struct InteractionTests {
    static let families: [ModelFamily] = [.linear, .logit, .probit, .poisson, .negativeBinomial]
    private static let n = 400
    private static func number(_ id: Int, _ name: String, _ values: [Double]) -> DataColumn {
        var c = DataColumn(id: id, name: name, cells: values.map(Cell.number))
        c.setKind(.numeric)
        return c
    }
    private static func label(_ id: Int, _ name: String, _ values: [String]) -> DataColumn {
        DataColumn(id: id, name: name, cells: values.map { .text($0) })
    }
    private static let v: [Double] = (0..<n).map { sin(Double($0) * 1.7) * 1.5 }
    private static let w: [Double] = (0..<n).map { i in Double((i * 7) % 23) / 10 }
    private static let g: [String] = (0..<n).map { i in ["a", "b", "c"][((i * 5) % 7) % 3] }
    private static let h: [String] = (0..<n).map { i in (i * 11) % 13 < 6 ? "yes" : "no" }

    /// Outcome 0, then v, w, g and h, and v·w made by hand. `shift` is added to w.
    private static func columns(_ family: ModelFamily, shift: Double = 0) -> [DataColumn] {
        let index: [Double] = (0..<n).map { i in
            let inB: Double = g[i] == "b" ? 0.3 : 0, yes: Double = h[i] == "yes" ? 0.4 : 0
            let both: Double = g[i] == "c" && h[i] == "yes" ? 0.5 : 0
            let line: Double = 0.2 + 0.4 * v[i] - 0.3 * w[i] + 0.35 * v[i] * w[i]
            return line + inB + yes - both
        }
        let noise: [Double] = (0..<n).map { Double($0 * 37 % 101) / 101 }, shifted: [Double] = w.map { $0 + shift }
        let outcome = switch family {
        case .linear: number(0, "y", zip(index, noise).map { $0 + 2 * $1 })
        case .logit, .probit: label(0, "y", zip(index, noise).map { $1 < 1 / (1 + exp(-$0)) ? "Yes" : "No" })
        default: number(0, "y", zip(index, noise).map { (exp($0) * 2.2 * $1 * $1 * 1.4).rounded() })
        }
        return [outcome, number(1, "v", v), number(2, "w", shifted), label(3, "g", g), label(4, "h", h), number(5, "product", zip(v, shifted).map(*))]
    }
    private static func fit(_ family: ModelFamily, _ columns: [DataColumn], _ predictors: [Int], _ interactions: [Interaction],
                            references: [Int: String] = [3: "a", 4: "no"]) throws -> FittedModel {
        var spec = ModelSpecification(family: family, outcome: 0, event: family.isBinary ? "Yes" : nil,
                                      predictors: predictors.map { .init(column: $0, reference: references[$0]) })
        spec.interactions = interactions
        return try FittedModel(spec, columns: columns)
    }

    @Test(arguments: families) func aColumnMadeByHandGivesTheSameModel(family: ModelFamily) throws {
        let data = Self.columns(family)
        let own = try Self.fit(family, data, [1, 2], [.init(1, 2)]), byHand = try Self.fit(family, data, [1, 2, 5], [])
        #expect(abs(own.logLikelihood - byHand.logLikelihood) < 1e-10 * abs(byHand.logLikelihood))
        for (a, b) in zip(own.coefficients, byHand.coefficients) {
            #expect(abs(a.value - b.value) < 1e-9 && abs(a.standardError - b.standardError) < 1e-9)
        }
        #expect(own.coefficients[3].variable == "v × w" && own.coefficients[3].isInteraction == true && !own.coefficients[3].isConstant)
        #expect(own.diagnostics.map(\.name) == ["v", "w", "v × w"] && own.diagnostics.map(\.interactions) == [["v × w"], ["v × w"], nil])
        #expect(abs(own.diagnostics[2].test.statistic - byHand.diagnostics[2].test.statistic) < 1e-8)
        #expect(own.diagnostics.allSatisfy { $0.vif == nil })
    }

    @Test(arguments: families) func testsDoNotDependOnWhereZeroIs(family: ModelFamily) throws {
        let interactions = [Interaction(1, 2), .init(3, 4), .init(1, 4)], all = [1, 2, 3, 4]
        let a = try Self.fit(family, Self.columns(family), all, interactions)
        let b = try Self.fit(family, Self.columns(family, shift: 5), all, interactions, references: [3: "c", 4: "yes"])
        #expect(abs(a.logLikelihood - b.logLikelihood) < 1e-9 * abs(a.logLikelihood))
        for (x, y) in zip(a.diagnostics, b.diagnostics) {
            #expect(x.test.df == y.test.df)
            #expect(abs(x.test.statistic - y.test.statistic) < 1e-6 * max(1, x.test.statistic))
        }
        // The coefficient of v is that at the zero of w and the reference of h; the average effect is not.
        let c = a.coefficients, d = b.coefficients
        func at(_ e: [Estimate], _ name: String) -> Double { e.first { $0.variable == name }!.value }
        #expect(abs(at(d, "v") - (at(c, "v") - 5 * at(c, "v × w") + at(c, "v × h"))) < 1e-6)
        #expect(abs(at(a.marginalEffects, "v") - at(b.marginalEffects, "v")) < 1e-7)
        #expect(abs(at(a.marginalEffects, "v × w") - at(b.marginalEffects, "v × w")) < 1e-7)
    }

    @Test func inLinearRegressionEachInteractionEffectIsItsCoefficient() throws {
        let fit = try Self.fit(.linear, Self.columns(.linear), [1, 2, 3, 4], [.init(1, 2), .init(1, 3), .init(3, 4)])
        let products = fit.coefficients.filter { $0.isInteraction == true }
        #expect(products.count == 5)
        for a in products {
            let b = try #require(fit.marginalEffects.first { $0.id == a.id })
            #expect(abs(a.value - b.value) < 1e-10 && abs(a.standardError - b.standardError) < 1e-10 && abs(a.upper - b.upper) < 1e-10)
            #expect(a.variable == b.variable && a.level == b.level && a.reference == b.reference)
        }
        #expect(products.last!.level == "c × yes" && products.last!.reference == "a × no")
        // Without an interaction there is nothing to add to the coefficients.
        #expect(try Self.fit(.linear, Self.columns(.linear), [1, 2], []).marginalEffects.isEmpty)
    }

    @Test(arguments: families) func predictionsUseTheProducts(family: ModelFamily) throws {
        let fit = try Self.fit(family, Self.columns(family), [1, 2, 3, 4], [.init(4, 1), .init(2, 1), .init(3, 4)])
        for i in [0, 17, 133, 399] {
            let p = try fit.predict([1: .number(Self.v[i]), 2: .number(Self.w[i]), 3: .level(Self.g[i]), 4: .level(Self.h[i])])
            #expect(abs(p.value - fit.fitted[i]) < 1e-10 * max(1, abs(p.value)))
        }
    }

    @Test func problemsAreExplained() throws {
        let data = Self.columns(.linear), all = [1, 2, 3, 4]
        #expect(throws: ModelError.unsuitableInteraction) { try Self.fit(.linear, data, [1, 2], [.init(1, 3)]) }
        #expect(throws: ModelError.unsuitableInteraction) { try Self.fit(.linear, data, all, [.init(1, 1)]) }
        #expect(throws: ModelError.unsuitableInteraction) { try Self.fit(.linear, data, all, [.init(1, 2), .init(2, 1)]) }
        #expect(throws: ModelError.unsupportedInteractions) { try Self.fit(.poissonLindley, Self.columns(.poisson), [1, 2], [.init(1, 2)]) }
        // Every pair of categories is checked, also those with a reference.
        for (a, b) in [("c", "yes"), ("a", "no"), ("b", "no"), ("a", "yes")] {
            var changed = data
            changed[4] = Self.label(4, "h", zip(Self.g, Self.h).map { $0 == a && $1 == b ? (b == "yes" ? "no" : "yes") : $1 })
            #expect(throws: ModelError.emptyCombination("g = \(a)", "h = \(b)")) { try Self.fit(.linear, changed, all, [.init(3, 4)]) }
        }
        for level in ["yes", "no"] {
            var changed = data
            changed[1] = Self.number(1, "v", zip(Self.v, Self.h).map { $1 == level ? 2 : $0 })
            #expect(throws: ModelError.constantWithin(variable: "v", category: "h = \(level)")) { try Self.fit(.linear, changed, all, [.init(4, 1)]) }
        }
        // Refused before a huge matrix is made.
        var wide = data
        wide[3] = Self.label(3, "g", (0..<Self.n).map { "g\($0 % 30)" })
        wide[4] = Self.label(4, "h", (0..<Self.n).map { "h\($0 % 29)" })
        #expect(throws: ModelError.tooFewRows(complete: 400, coefficients: 1 + 29 + 28 + 29 * 28)) {
            try Self.fit(.linear, wide, [3, 4], [.init(3, 4)], references: [3: "g0", 4: "h0"])
        }
    }

    @Test(arguments: families) func savedModelsOpenAgain(family: ModelFamily) throws {
        let data = Self.columns(family)
        let fit = try Self.fit(family, data, [1, 2, 3, 4], [.init(1, 2), .init(3, 4)]), plain = try Self.fit(family, data, [1, 2], [])
        func version(_ fit: FittedModel) throws -> Int {
            let file = try SavedModels(dataName: "data", models: [.init(name: "One", fit: fit, columns: data)]).encoded()
            return try #require(try JSONSerialization.jsonObject(with: file) as? [String: Any])["version"] as! Int
        }
        // Earlier versions of the app can still open models without interactions.
        #expect(try version(fit) == 3 && version(plain) == 1)
        let opened = try #require(try SavedModels(SavedModels(dataName: "data", models: [.init(name: "One", fit: fit, columns: data)]).encoded()).models[0].fit)
        #expect(opened.specification == fit.specification && opened.design.products.map(\.name) == ["v × w", "g × h"])
        #expect(opened.coefficients.map(\.isInteraction) == fit.coefficients.map(\.isInteraction))
        #expect(opened.diagnostics.map(\.interactions) == fit.diagnostics.map(\.interactions))
        let at: [Int: FittedModel.Value] = [1: .number(0.4), 2: .number(1), 3: .level("c"), 4: .level("yes")]
        #expect(try opened.predict(at).upper == fit.predict(at).upper)
    }

    @Test func modelsThatCannotHaveInteractionsAreComparedWithoutThem() {
        var spec = ModelSpecification(family: .poisson, outcome: 0, predictors: [.init(column: 1), .init(column: 2)])
        spec.interactions = [.init(1, 2)]
        let all = ModelComparison.specifications(spec, families: [.poisson, .poissonLindley, .negativeBinomial])
        #expect(all.map(\.interactions.count) == [1, 0, 1])
    }

    /// Deaths of tobacco budworms by sex and dose, 20 moths in each of 12 groups (Collett, 1991), analysed by Venables & Ripley (2002),
    /// section 7.2. The values are those that R's glm prints for the models of that section.
    @Test func budworms() throws {
        let dead = [1, 4, 9, 13, 18, 20, 0, 2, 6, 10, 12, 16]
        func fit(centre: Double) throws -> FittedModel {
            var y: [String] = [], sex: [String] = [], dose: [Double] = []
            for (k, d) in dead.enumerated() { for i in 0..<20 { y.append(i < d ? "Yes" : "No"); sex.append(k < 6 ? "M" : "F"); dose.append(Double(k % 6) - centre) } }
            var spec = ModelSpecification(family: .logit, outcome: 0, event: "Yes", predictors: [.init(column: 1, reference: "F"), .init(column: 2)])
            spec.interactions = [.init(1, 2)]
            return try FittedModel(spec, columns: [Self.label(0, "dead", y), Self.label(1, "sex", sex), Self.number(2, "ldose", dose)])
        }
        func check(_ fit: FittedModel, _ printed: [(Double, Double)]) {
            for (e, p) in zip(fit.coefficients, printed) { #expect(abs(e.value - p.0) < 5.1e-5 && abs(e.standardError - p.1) < 5.1e-5, "\(e.variable)") }
        }
        check(try fit(centre: 0), [(-2.9935, 0.5527), (0.1750, 0.7783), (0.9060, 0.1671), (0.3529, 0.2700)])
        // With the zero at a dose of 8 the difference between the sexes is large, although the model is the same.
        check(try fit(centre: 3), [(-0.2754, 0.2305), (1.2337, 0.3770), (0.9060, 0.1671), (0.3529, 0.2700)])
    }
}
