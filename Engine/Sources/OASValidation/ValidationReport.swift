import Foundation
import OASCore
import OASData
import OASModels

/// Every engine quantity that is compared with R and Python, as key-value pairs.
/// The same analyses are written independently in Validation/validate.R and validate.py.
public func validationReport(
    dataFolder: URL, method: Optimizer.Method, backend: any LinearAlgebraBackend
) throws -> [(key: String, value: Double)] {
    var results: [(key: String, value: Double)] = []
    func out(_ key: String, _ value: Double) { results.append((key, value)) }
    func load(_ name: String) throws -> DataTable {
        let workbook = try ExcelWorkbook(contentsOf: dataFolder.appending(path: name))
        return try DataTable(workbook: workbook, sheet: workbook.sheets[0])
    }
    let table = try load("crashes.xlsx")

    // Data summary
    out("data.rows", Double(table.rowCount))
    for column in table.columns {
        out("data.\(column.name).missing", Double(column.missingCount))
        if let numbers = column.numbers {
            let x = numbers.compactMap { $0 }, n = Double(x.count)
            let mean = x.reduce(0, +) / n
            out("data.\(column.name).mean", mean)
            out("data.\(column.name).sd", (x.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / (n - 1)).squareRoot())
        } else if column.kind == .date {
            out("data.\(column.name).sum", column.cells.reduce(0) {
                if case .date(let date) = $1 { $0 + date.serial } else { $0 }
            })
        } else {
            for (i, level) in column.levels.enumerated() {
                out("data.\(column.name).n[\(level)]", Double(column.levelIndices.count { $0 == i }))
            }
        }
    }

    // Matrix layer
    let hilbert = Matrix(columns: (0..<6).map { j in (0..<6).map { i in 1 / Double(i + j + 1) } })
    let inverse = try LinearAlgebra.inversePositiveDefinite(hilbert, backend: backend)
    let eigenvalues = try backend.symmetricEigen(hilbert).values
    let factor = backend.cholesky(hilbert)!
    for i in 0..<6 {
        out("matrix.eigenvalue[\(i + 1)]", eigenvalues[i])
        out("matrix.cholesky[\(i + 1);\(i + 1)]", factor[i, i])
        out("matrix.inverse[\(i + 1);\(i + 1)]", inverse[i, i])
    }
    let t = (1...20).map(Double.init)
    let powers = Matrix(columns: (0..<6).map { j in t.map { pow($0 / 10, Double(j)) } })
    guard case .solved(let ls) = try LinearAlgebra.leastSquares(
        x: powers, y: t.map { sin($0) + $0 / 10 }, backend: backend) else { fatalError("collinear") }
    for j in 0..<6 {
        out("matrix.leastsquares.coef[\(j)]", ls.coefficients[j])
        out("matrix.leastsquares.xtxinv[\(j)]", ls.inverseCrossProduct[j, j])
    }

    // Models
    func report(_ name: String, _ table: DataTable, _ family: ModelFamily, outcome: String, event: String? = nil,
                _ predictors: [(name: String, reference: String?, at: FittedModel.Value)]) throws {
        func put(_ key: String, _ value: Double) { out("\(name).\(key)", value) }
        let spec = ModelSpecification(
            family: family, outcome: table[outcome]!.id, event: event,
            predictors: predictors.map { .init(column: table[$0.name]!.id, reference: $0.reference) })
        let fit = try FittedModel(spec, columns: table.columns, backend: backend, method: method)
        put("n", Double(fit.observations))
        put("loglik", fit.logLikelihood)
        put("loglik.null", fit.nullLogLikelihood)
        put("aic", fit.aic)
        put("bic", fit.bic)
        put("overall.stat", fit.overallTest!.statistic)
        put("overall.p", fit.overallTest!.pValue)
        if family.isBinary {
            put("pseudo.r2", fit.pseudoRSquared!)
            put("auc", fit.areaUnderROC!)
        } else {
            put("r2", fit.rSquared!)
            put("adj.r2", fit.adjustedRSquared!)
            put("sigma", fit.residualStandardError!)
        }
        func label(_ e: Estimate) -> String { e.level.map { "[\(e.variable)=\($0)]" } ?? "[\(e.variable)]" }
        for e in fit.coefficients {
            put("coef" + label(e), e.value)
            put("se" + label(e), e.standardError)
            put("stat" + label(e), e.statistic)
            put("p" + label(e), e.pValue)
            put("lower" + label(e), e.lower)
            put("upper" + label(e), e.upper)
        }
        for d in fit.diagnostics {
            put("test.stat[\(d.name)]", d.test.statistic)
            put("test.p[\(d.name)]", d.test.pValue)
            put("vif[\(d.name)]", d.vif!)
        }
        for e in fit.marginalEffects {
            put("ame" + label(e), e.value)
            put("ame.se" + label(e), e.standardError)
        }
        let p = try fit.predict(Dictionary(uniqueKeysWithValues: predictors.map { (table[$0.name]!.id, $0.at) }))
        put("predict", p.value)
        put("predict.lower", p.lower)
        put("predict.upper", p.upper)
        if let observation = p.observation {
            put("predict.new.lower", observation.lowerBound)
            put("predict.new.upper", observation.upperBound)
        }
    }

    try report("linear.speeds", load("speeds.xlsx"), .linear, outcome: "speed85", [
        ("speed_limit", nil, .number(80)), ("lane_width", nil, .number(3.5)), ("heavy_share", nil, .number(10)),
        ("road_type", "Rural", .level("Urban")), ("median", "No", .level("Yes")),
    ])
    let longley = try load("longley.xlsx")
    try report("linear.longley", longley, .linear, outcome: "Employed",
               longley.columns.filter { $0.name != "Employed" }.map { ($0.name, nil, .number($0.numbers![15]!)) })
    for family in [ModelFamily.logit, .probit] {
        try report("\(family.rawValue).injury", table, family, outcome: "injury", event: "1", [
            ("speed_limit", nil, .number(80)), ("aadt", nil, .number(20000)), ("lane_width", nil, .number(3.5)),
            ("lighting", "Daylight", .level("Dark - unlit")), ("helmet", "No", .level("Yes")),
        ])
    }
    return results
}
