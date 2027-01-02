import Foundation
import OASCore
import OASData
import Testing
@testable import OASModels

/// Docs/Maths.md, section 32.
@Suite struct ClusterTests {
    static let families: [ModelFamily] = [.linear, .logit, .probit, .poisson, .negativeBinomial]
    private static let n = 240

    private static func number(_ id: Int, _ name: String, _ values: [Double]) -> DataColumn {
        var c = DataColumn(id: id, name: name, cells: values.map(Cell.number))
        c.setKind(.numeric)
        return c
    }

    /// Outcome 0, x, a category that differs within clusters, one that does not, and clusters of 12 rows.
    private static func columns(_ family: ModelFamily, clusters: Int = 20, treated: Int = 10) -> [DataColumn] {
        let x: [Double] = (0..<n).map { sin(Double($0) * 1.7) }, g: [Int] = (0..<n).map { $0 * clusters / n }
        let index: [Double] = (0..<n).map { i in
            let late: Double = i % 3 == 0 ? 0.3 : 0, site: Double = 0.4 * sin(Double(g[i]) * 2.3)
            return 0.3 + 0.5 * x[i] + late + site
        }
        let noise: [Double] = (0..<n).map { Double($0 * 37 % 101) / 101 }
        let values: [Double] = switch family {
        case .linear: zip(index, noise).map { $0 + $1 }
        case .logit, .probit: zip(index, noise).map { $1 < 1 / (1 + exp(-$0)) ? 1 : 0 }
        default: zip(index, noise).map { (exp($0) * 3 * $1 * $1 * 1.2).rounded() }
        }
        return [family.isBinary ? DataColumn(id: 0, name: "y", cells: values.map { .text($0 == 1 ? "Yes" : "No") }) : number(0, "y", values), number(1, "x", x),
                DataColumn(id: 2, name: "late", cells: (0..<n).map { .text($0 % 3 == 0 ? "Yes" : "No") }),
                DataColumn(id: 3, name: "treated", cells: g.map { .text($0 < treated ? "Yes" : "No") }), number(4, "site", g.map(Double.init)),
                number(5, "row", (0..<n).map(Double.init)), number(6, "all", Array(repeating: 1, count: n))]
    }

    private static func fit(_ family: ModelFamily, _ columns: [DataColumn], _ predictors: [Int], cluster: Int?) throws -> FittedModel {
        var spec = ModelSpecification(family: family, outcome: 0, event: family.isBinary ? "Yes" : nil,
                                      predictors: predictors.map { .init(column: $0, reference: $0 == 1 ? nil : "No") })
        spec.cluster = cluster
        return try FittedModel(spec, columns: columns)
    }

    private static func close(_ a: Double, _ b: Double, _ tolerance: Double = 1e-8) -> Bool { abs(a - b) <= tolerance * max(1, abs(b)) }

    @Test(arguments: families) func onlyTheErrorsChange(family: ModelFamily) throws {
        let columns = Self.columns(family)
        let plain = try Self.fit(family, columns, [1, 2, 3], cluster: nil), clustered = try Self.fit(family, columns, [1, 2, 3], cluster: 4)
        for (a, b) in zip(plain.coefficients, clustered.coefficients) {
            #expect(a.value == b.value)
            #expect(a.standardError != b.standardError)
        }
        #expect(plain.logLikelihood == clustered.logLikelihood)
        #expect(clustered.inferenceDF == 19)
        // One coefficient: F is the square of t, with the same p-value.
        let x = clustered.coefficients.first { $0.variable == "x" }!, test = clustered.diagnostics.first { $0.name == "x" }!.test
        #expect(test.kind == .f && test.df == 1 && test.residualDF == 19)
        #expect(Self.close(test.statistic, x.statistic * x.statistic))
        #expect(Self.close(test.pValue, x.pValue))
        #expect(clustered.extraTest == nil)
    }

    /// The order of the rows, and of the clusters, has no meaning.
    @Test(arguments: families) func orderDoesNotMatter(family: ModelFamily) throws {
        let columns = Self.columns(family), order = (0..<Self.n).map { $0 * 77 % Self.n }
        let moved = columns.map { c in
            var new = DataColumn(id: c.id, name: c.name, cells: order.map { c.cells[$0] })
            new.setKind(c.kind)
            return new
        }
        for (a, b) in zip(try Self.fit(family, columns, [1, 2], cluster: 4).coefficients, try Self.fit(family, moved, [1, 2], cluster: 4).coefficients) {
            #expect(Self.close(a.standardError, b.standardError, 1e-7))
        }
    }

    /// With one row in every cluster, (264) in linear regression is White's covariance times n/(n − k).
    @Test func singleRowsGiveErrorsForUnequalVariances() throws {
        let columns = Self.columns(.linear), fit = try Self.fit(.linear, columns, [1], cluster: 5)
        let x = (0..<Self.n).map { sin(Double($0) * 1.7) }, n = Double(Self.n), mean = x.reduce(0, +) / n
        let sxx = x.reduce(0) { $0 + ($1 - mean) * ($1 - mean) }
        let y = columns[0].cells.map { cell -> Double in if case .number(let v) = cell { v } else { .nan } }
        let b = fit.coefficients
        let meat = zip(x, y).reduce(0) { sum, row in
            let e = row.1 - b[0].value - b[1].value * row.0
            let d: Double = row.0 - mean
            return sum + d * d * e * e
        }
        #expect(Self.close(b[1].standardError, (meat * n / (n - 2)).squareRoot() / sxx))
    }

    /// The coefficient is the mean of a group, so its error follows from the means of the clusters by hand.
    @Test func twoGroupsOfClustersByHand() throws {
        let y: [Double] = [1, 3, 2, 6, 4, 4, 9, 7, 8, 12, 9, 11], g: [Double] = [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6]
        let treated = DataColumn(id: 1, name: "treated", cells: g.map { .text($0 > 3 ? "Yes" : "No") })
        var spec = ModelSpecification(family: .linear, outcome: 0, predictors: [.init(column: 1, reference: "No")])
        spec.cluster = 2
        let fit = try FittedModel(spec, columns: [Self.number(0, "y", y), treated, Self.number(2, "g", g)])
        // Means 10/3 and 28/3. Sums of residuals by cluster: −8/3, 4/3, 4/3 and −8/3, 4/3, 4/3, so Σ of squares is 32/3 in each group.
        let variance = 6.0 / 5 * 11 / 10 * (32.0 / 3 / 36 + 32.0 / 3 / 36)
        #expect(Self.close(fit.coefficients[1].value, 6))
        #expect(Self.close(fit.coefficients[1].standardError, variance.squareRoot()))
    }

    @Test func tooFewClustersLeaveOutTheJointTest() throws {
        let fit = try Self.fit(.poisson, Self.columns(.poisson, clusters: 3, treated: 1), [1, 2, 3], cluster: 4)
        // Three coefficients and two degrees of freedom.
        #expect(fit.overallTest == nil)
        #expect(fit.diagnostics.first { $0.name == "x" }!.isAvailable)
        // One treated cluster has residuals that add up to 0, which looks like no error at all.
        #expect(!fit.diagnostics.first { $0.name == "treated" }!.isAvailable)
        #expect(fit.coefficients.last!.standardError.isNaN)
        #expect(fit.marginalEffects.last!.standardError.isNaN)
        #expect(fit.design.clusterWarnings.contains(.fewClusters(3)))
        #expect(fit.design.clusterWarnings.contains(.oneCluster("treated = Yes")))
    }

    @Test func warnings() throws {
        #expect(try Self.fit(.linear, Self.columns(.linear, clusters: 40, treated: 20), [1, 2, 3], cluster: 4).design.clusterWarnings.isEmpty)
        #expect(try Self.fit(.linear, Self.columns(.linear, clusters: 40, treated: 3), [1, 2, 3], cluster: 4).design.clusterWarnings == [.fewClustersWith("treated = Yes", 3)])
        // Few without the intervention are as bad.
        #expect(try Self.fit(.linear, Self.columns(.linear, clusters: 40, treated: 36), [1, 2, 3], cluster: 4).design.clusterWarnings == [.fewClustersWith("treated = No", 4)])
        #expect(try Self.fit(.linear, Self.columns(.linear), [1], cluster: nil).design.clusterWarnings.isEmpty)
    }

    @Test func refusals() throws {
        let columns = Self.columns(.poisson)
        #expect(throws: ModelError.unsuitableClusters("all")) { try Self.fit(.poisson, columns, [1], cluster: 6) }
        #expect(throws: ModelError.usedTwice("y")) { try Self.fit(.poisson, columns, [1], cluster: 0) }
        var spec = ModelSpecification(family: .poisson, outcome: 0, group: 4, predictors: [.init(column: 1)])
        spec.effects = .mixed
        spec.cluster = 4
        #expect(throws: ModelError.unsupportedClusters) { try FittedModel(spec, columns: columns) }
    }

    @Test func rowsWithoutAClusterAreLeftOut() throws {
        var columns = Self.columns(.linear)
        var cells = columns[4].cells
        cells[0] = .empty
        columns[4] = DataColumn(id: 4, name: "site", cells: cells)
        columns[4].setKind(.numeric)
        #expect(try Self.fit(.linear, columns, [1], cluster: 4).observations == Self.n - 1)
    }

    @Test func aPredictionUsesTheSameErrors() throws {
        let fit = try Self.fit(.linear, Self.columns(.linear), [1], cluster: 4)
        let p = try fit.predict([1: .number(0)])
        #expect(Self.close(p.upper - p.value, Distributions.studentTwoSidedQuantile(0.05, df: 19) * fit.coefficients[0].standardError))
        #expect(p.observation == nil)
    }
}
