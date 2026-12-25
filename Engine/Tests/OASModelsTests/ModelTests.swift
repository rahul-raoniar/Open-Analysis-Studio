import Foundation
import OASCore
import OASData
import Testing
@testable import OASModels

private func numbers(_ id: Int, _ name: String, _ values: [Double]) -> DataColumn {
    var column = DataColumn(id: id, name: name, cells: values.map(Cell.number))
    column.setKind(.numeric)
    return column
}
private func labels(_ id: Int, _ name: String, _ values: [String]) -> DataColumn {
    DataColumn(id: id, name: name, cells: values.map { $0.isEmpty ? .empty : .text($0) })
}

@Suite struct ModelTests {
    static let binary: [ModelFamily] = [.logit, .probit]
    let y = ["No", "Yes", "No", "Yes", "No", "Yes", "Yes", "No", "Yes", "No", "No", "Yes"]
    let x: [Double] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]

    private func fit(_ family: ModelFamily, _ columns: [DataColumn], event: String? = "Yes",
                     references: [Int: String] = [:]) throws -> FittedModel {
        try FittedModel(
            ModelSpecification(family: family, outcome: 0, event: family.isBinary ? event : nil,
                               predictors: columns.dropFirst().map { .init(column: $0.id, reference: references[$0.id]) }),
            columns: columns)
    }

    @Test(arguments: binary) func swappingTheEventFlipsSigns(family: ModelFamily) throws {
        let columns = [labels(0, "y", y), numbers(1, "x", x)]
        let yes = try fit(family, columns), no = try fit(family, columns, event: "No")
        #expect(abs(yes.logLikelihood - no.logLikelihood) < 1e-12)
        for (a, b) in zip(yes.coefficients, no.coefficients) {
            #expect(abs(a.value + b.value) < 1e-10)
            #expect(abs(a.standardError - b.standardError) < 1e-10)
        }
    }

    @Test func changingTheReferenceKeepsTheFit() throws {
        let group = ["a", "b", "c", "a", "b", "c", "a", "b", "c", "a", "b", "c"]
        let columns = [labels(0, "y", y), labels(1, "g", group), numbers(2, "x", x)]
        let a = try fit(.logit, columns, references: [1: "a"]), c = try fit(.logit, columns, references: [1: "c"])
        #expect(abs(a.logLikelihood - c.logLikelihood) < 1e-12)
        #expect(a.coefficients[1].level == "b" && a.coefficients[1].reference == "a")
        #expect(abs(a.coefficients[2].value + c.coefficients[1].value) < 1e-10)  // c vs a = −(a vs c)
        #expect(abs(a.diagnostics[0].vif! - c.diagnostics[0].vif!) < 1e-10)
    }

    @Test(arguments: binary) func separationIsExplained(family: ModelFamily) throws {
        // Complete: the outcome switches at a threshold.
        let threshold = labels(0, "y", x.map { $0 > 6 ? "Yes" : "No" })
        #expect(throws: ModelError.separation([])) { try fit(family, [threshold, numbers(1, "x", x)]) }
        // Quasi-complete: one category always has the event.
        let group = zip(y, x).map { $0 == "Yes" && $1 > 8 ? "always" : "mixed" }
        #expect(throws: ModelError.separation(["g = always"])) {
            try fit(family, [labels(0, "y", y), labels(1, "g", group), numbers(2, "x", x)], references: [1: "mixed"])
        }
    }

    @Test func badSpecificationsAreRefused() throws {
        let outcome = numbers(0, "y", [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8]), a = numbers(1, "a", x)
        #expect(throws: ModelError.collinear(["b"]).self) {
            do { _ = try fit(.linear, [outcome, a, numbers(2, "b", x.map { 2 * $0 + 1 })]) }
            catch ModelError.collinear(let names) {
                #expect(names.count == 1)
                throw ModelError.collinear(["b"])  // either of the two may be named
            }
        }
        #expect(throws: ModelError.perfectFit) { try fit(.linear, [numbers(0, "y", x.map { 3 * $0 - 1 }), a]) }
        #expect(throws: ModelError.constantPredictor("c")) {
            try fit(.linear, [outcome, numbers(1, "c", x.map { _ in 2 })])
        }
        #expect(throws: ModelError.needsReference("g")) { try fit(.linear, [outcome, labels(1, "g", y)]) }
        #expect(throws: ModelError.needsEvent("y")) { try fit(.logit, [labels(0, "y", y), a], event: nil) }
        #expect(throws: ModelError.unsuitableOutcome("y")) { try fit(.logit, [outcome, a]) }
        #expect(throws: ModelError.unsuitableOutcome("y")) { try fit(.linear, [labels(0, "y", y), a]) }
        #expect(throws: ModelError.tooFewRows(complete: 2, coefficients: 2)) {
            try fit(.linear, [numbers(0, "y", [1, 3]), numbers(1, "a", [1, 2])])
        }
        // An ID used as a category must fail at once rather than build a huge matrix.
        #expect(throws: ModelError.self) {
            try fit(.linear, [outcome, labels(1, "id", x.map { "site \($0)" })], references: [1: "site 1.0"])
        }
    }

    @Test func missingRowsAndUnusedCategoriesAreReported() throws {
        var outcome = (0..<12).map { Double($0 * $0 % 7) }
        outcome[11] = 30
        let group = ["a", "b", "a", "b", "a", "b", "a", "b", "a", "", "rare", "b"]
        var column = DataColumn(id: 0, name: "y", cells: outcome.enumerated().map { $0 == 10 ? .empty : .number($1) })
        column.setKind(.numeric)
        let model = try fit(.linear, [column, labels(1, "g", group)], references: [1: "a"])
        #expect(model.observations == 10)
        #expect(model.design.droppedRows == 2)
        #expect(model.design.notes == ["No complete row has g = rare, so it is left out."])
        #expect(throws: ModelError.emptyReference(variable: "g", level: "rare")) {
            try fit(.linear, [column, labels(1, "g", group)], references: [1: "rare"])
        }
    }

    @Test func constantOnlyModel() throws {
        let model = try fit(.logit, [labels(0, "y", y)])
        #expect(model.overallTest == nil && model.coefficients.count == 1)
        #expect(abs(model.logLikelihood - model.nullLogLikelihood) < 1e-12)
    }

    @Test(arguments: [BinaryLink.logit, .probit]) func derivativesAreConsistentInTheTails(link: BinaryLink) {
        for y in [0.0, 1] {
            for index in [-45, -30.5, -29.5, -8, -1, 0, 0.3, 5, 29.5, 30.5, 45] {
                let h = 1e-4 * max(1, abs(index) / 10)
                let slope = (link.logLikelihood(index + h, y: y) - link.logLikelihood(index - h, y: y)) / (2 * h)
                let bend = (link.derivatives(index + h, y: y).score - link.derivatives(index - h, y: y).score) / (2 * h)
                let (score, curvature) = link.derivatives(index, y: y)
                #expect(abs(score - slope) < 1e-6 * max(1, abs(score)))
                #expect(abs(curvature + bend) < 1e-6)
            }
        }
    }
}

@Suite struct DistributionTests {
    @Test func matchesR() {
        func check(_ value: Double, _ expected: Double, _ label: String) {
            #expect(abs(value / expected - 1) < 1e-10, "\(label): \(value), R gives \(expected)")
        }
        // Expected values printed by R 4.5.1.
        check(Distributions.normalTwoSidedP(38), 5.770856702007929e-316, "normalTwoSidedP(38)")
        check(Distributions.logNormalCDF(-60), -1805.013560680567, "logNormalCDF(-60)")
        check(Distributions.logNormalCDF(6), -9.8658764552437559e-10, "logNormalCDF(6)")
        check(Distributions.normalQuantile(0.975), 1.9599639845400534, "normalQuantile(0.975)")
        check(Distributions.normalQuantile(1e-12), -7.0344838253011321, "normalQuantile(1e-12)")
        check(Distributions.studentTwoSidedP(0.5, df: 1), 0.70483276469913358, "studentTwoSidedP(0.5, df: 1)")
        check(Distributions.studentTwoSidedP(2, df: 3), 0.13932596855884313, "studentTwoSidedP(2, df: 3)")
        check(Distributions.studentTwoSidedP(2.1, df: 250), 0.036731158760071221, "studentTwoSidedP(2.1, df: 250)")
        check(Distributions.studentTwoSidedP(60, df: 40), 8.3109904237214471e-41, "studentTwoSidedP(60, df: 40)")
        check(Distributions.studentTwoSidedP(0.001, df: 7), 0.99923001724499882, "studentTwoSidedP(0.001, df: 7)")
        check(Distributions.studentTwoSidedP(2, df: 1000000), 0.045500533851319164, "studentTwoSidedP(2, df: 1000000)")
        check(Distributions.studentTwoSidedQuantile(0.05, df: 1), 12.706204736174692, "studentTwoSidedQuantile(0.05, df: 1)")
        check(Distributions.studentTwoSidedQuantile(0.05, df: 2), 4.3026527297494619, "studentTwoSidedQuantile(0.05, df: 2)")
        check(Distributions.studentTwoSidedQuantile(0.05, df: 9), 2.2621571627982049, "studentTwoSidedQuantile(0.05, df: 9)")
        check(Distributions.studentTwoSidedQuantile(0.05, df: 50000), 1.9600114310936794, "studentTwoSidedQuantile(0.05, df: 50000)")
        check(Distributions.fUpperP(0.4, df1: 1, df2: 1), 0.64098296402862398, "fUpperP(0.4, df1: 1, df2: 1)")
        check(Distributions.fUpperP(3, df1: 5, df2: 240), 0.012015753045312116, "fUpperP(3, df1: 5, df2: 240)")
        check(Distributions.fUpperP(900, df1: 6, df2: 9), 5.5734958195758448e-12, "fUpperP(900, df1: 6, df2: 9)")
        check(Distributions.fUpperP(1.01, df1: 30, df2: 100000), 0.4503860943332148, "fUpperP(1.01, df1: 30, df2: 100000)")
        check(Distributions.chiSquaredUpperP(0.01, df: 1), 0.92034432544594202, "chiSquaredUpperP(0.01, df: 1)")
        check(Distributions.chiSquaredUpperP(3.84, df: 1), 0.050043521248705002, "chiSquaredUpperP(3.84, df: 1)")
        check(Distributions.chiSquaredUpperP(12, df: 12), 0.4456796413646113, "chiSquaredUpperP(12, df: 12)")
        check(Distributions.chiSquaredUpperP(900, df: 3), 8.851690237125584e-195, "chiSquaredUpperP(900, df: 3)")
        check(Distributions.chiSquaredUpperP(80, df: 100), 0.92966493334060507, "chiSquaredUpperP(80, df: 100)")
    }
}
