import Foundation
import OASCore
import OASData

/// Fitted models with their data, as a file that opens again without fitting anything. The file is JSON, so other programs can read it too.
/// It holds the data and every result. The design matrix and the draws are made again from the data and the choices, which always gives the same ones.
public struct SavedModels: Sendable {
    public struct Model: Sendable {
        public enum Result: Sendable { case model(FittedModel), series(SeriesFit) }

        public let name: String
        public let result: Result
        /// The data as they were read for this model.
        public let columns: [DataColumn]

        public init(name: String, fit: FittedModel, columns: [DataColumn]) {
            self.init(name: name, result: .model(fit), columns: columns)
        }

        public init(name: String, result: Result, columns: [DataColumn]) {
            (self.name, self.result, self.columns) = (name, result, columns)
        }

        /// Nil for a time series model.
        public var fit: FittedModel? { if case .model(let fit) = result { fit } else { nil } }
        /// Nil for every other model.
        public var series: SeriesFit? { if case .series(let fit) = result { fit } else { nil } }
    }

    public enum Problem: LocalizedError, Equatable {
        case notSavedModels, newerVersion, damaged

        public var errorDescription: String? {
            switch self {
            case .notSavedModels: "This is not a file of saved models."
            case .newerVersion: "This file was saved by a newer version of the app. Update the app to open it."
            case .damaged: "This file is damaged, so its models cannot be opened."
            }
        }
    }

    public static let fileExtension = "oasmodel"
    private static let format = "Open Analysis Studio models", version = 3

    public let dataName: String
    public let models: [Model]
    /// The data are made up, as in the examples in Help.
    public let isExample: Bool

    /// All models must have been fitted to the same data. The types of its variables may differ.
    public init(dataName: String, models: [Model], isExample: Bool = false) {
        self.isExample = isExample
        self.dataName = dataName
        self.models = models
    }

    public func encoded() throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        encoder.nonConformingFloatEncodingStrategy = .convertToString(positiveInfinity: "Infinity", negativeInfinity: "-Infinity", nan: "NaN")
        return try encoder.encode(File(
            // Versions of the app before interactions, clustered errors, difference-in-differences or time series models can still open files without them.
            format: Self.format, version: models.contains { $0.fit?.design.products.isEmpty == false || $0.fit?.specification.cluster != nil || $0.fit?.specification.beforeAfter != nil || $0.series?.model.isInterrupted == true } ? 3 : models.contains { $0.series != nil } ? 2 : 1, dataName: dataName,
            variables: (models.first?.columns ?? []).map { .init(name: $0.name, cells: $0.cells) },
            models: models.map { .init(name: $0.name, types: $0.columns.map(\.kind), fit: $0.fit.map(StoredFit.init), series: $0.series.map(StoredSeries.init)) }, isExample: isExample ? true : nil))
    }

    public init(_ data: Data) throws {
        let decoder = JSONDecoder()
        decoder.nonConformingFloatDecodingStrategy = .convertFromString(positiveInfinity: "Infinity", negativeInfinity: "-Infinity", nan: "NaN")
        guard let header = try? decoder.decode(Header.self, from: data), header.format == Self.format else { throw Problem.notSavedModels }
        guard header.version <= Self.version else { throw Problem.newerVersion }
        guard let file = try? decoder.decode(File.self, from: data), let rows = file.variables.first?.cells.count, !file.models.isEmpty,
              file.variables.allSatisfy({ $0.cells.count == rows }) else { throw Problem.damaged }
        let plain = file.variables.enumerated().map { DataColumn(id: $0, name: $1.name, cells: $1.cells) }
        dataName = file.dataName
        isExample = file.isExample ?? false
        models = try file.models.map { model in
            var columns = plain
            guard model.types.count == columns.count else { throw Problem.damaged }
            for i in columns.indices { guard columns[i].setKind(model.types[i]) else { throw Problem.damaged } }
            switch (model.fit, model.series) {
            case (let fit?, nil): return Model(name: model.name, fit: try FittedModel(fit, columns: columns), columns: columns)
            case (nil, let series?): return Model(name: model.name, result: .series(try SeriesFit(series, columns: columns)), columns: columns)
            default: throw Problem.damaged
            }
        }
    }

    private struct Header: Decodable {
        let format: String, version: Int
    }

    private struct File: Codable {
        struct Variable: Codable {
            let name: String, cells: [Cell]
        }
        struct Model: Codable {
            let name: String, types: [ColumnKind]
            /// One of the two.
            let fit: StoredFit?, series: StoredSeries?
        }
        let format: String, version: Int, dataName: String, variables: [Variable], models: [Model]
        /// Only in files of examples.
        let isExample: Bool?
    }
}

/// The parts of a fitted model that cannot be made again quickly.
struct StoredFit: Codable {
    let specification: ModelSpecification
    let coefficients, secondCoefficients: [Estimate]
    let extraParameters: [ExtraParameter]
    let parameters: [Double]
    let covariance: Matrix
    let logLikelihood, nullLogLikelihood: Double
    let parameterCount: Int
    let overallTest: SignificanceTest?
    let diagnostics, secondDiagnostics: [VariableDiagnostics]
    let extraTest: SignificanceTest?
    let marginalEffects: [Estimate]
    let rSquared, adjustedRSquared, residualStandardError, areaUnderROC, pearsonDispersion, shareCorrect, extraZeroShare: Double?
    let categoryProbabilities: [[Double]]
    let groupEffects: [GroupEffect]
    let randomSlopes: [RandomSlope]
    let slopeTests: [DataColumn.ID: SignificanceTest]
    let survival: SurvivalCurves?
    let fitted, firstIndex, secondIndex, rowDeviations: [Double]
    let iterations: Int
    let randomCoefficients: [RandomCoefficient]
    let randomConstantTest, correlationTest: SignificanceTest?
    let warnings: [RandomParameterWarning]
    /// Missing in files of earlier versions.
    let categoryEffects: [CategoryEffect]?
    let zeroGroupEffects: [GroupEffect]?
    let interceptTests: [ExtraParameter.Kind: SignificanceTest]?
    let zeroRandomSlopes: [RandomSlope]?
    let zeroSlopeTests: [DataColumn.ID: SignificanceTest]?
    let beforeAfter: BeforeAfterResult?

    init(_ fit: FittedModel) {
        specification = fit.specification
        coefficients = fit.coefficients
        secondCoefficients = fit.secondCoefficients
        extraParameters = fit.extraParameters
        parameters = fit.parameters
        covariance = fit.covariance
        logLikelihood = fit.logLikelihood
        nullLogLikelihood = fit.nullLogLikelihood
        parameterCount = fit.parameterCount
        overallTest = fit.overallTest
        diagnostics = fit.diagnostics
        secondDiagnostics = fit.secondDiagnostics
        extraTest = fit.extraTest
        marginalEffects = fit.marginalEffects
        rSquared = fit.rSquared
        adjustedRSquared = fit.adjustedRSquared
        residualStandardError = fit.residualStandardError
        areaUnderROC = fit.areaUnderROC
        pearsonDispersion = fit.pearsonDispersion
        shareCorrect = fit.shareCorrect
        extraZeroShare = fit.extraZeroShare
        categoryProbabilities = fit.categoryProbabilities
        groupEffects = fit.groupEffects
        randomSlopes = fit.randomSlopes
        slopeTests = fit.slopeTests
        survival = fit.survival
        fitted = fit.fitted
        firstIndex = fit.countIndex.first
        secondIndex = fit.countIndex.second
        rowDeviations = fit.rowDeviations
        iterations = fit.iterations
        randomCoefficients = fit.randomCoefficients
        randomConstantTest = fit.randomConstantTest
        correlationTest = fit.correlationTest
        warnings = fit.warnings
        categoryEffects = fit.categoryEffects.isEmpty ? nil : fit.categoryEffects
        zeroGroupEffects = fit.zeroGroupEffects.isEmpty ? nil : fit.zeroGroupEffects
        interceptTests = fit.interceptTests.isEmpty ? nil : fit.interceptTests
        zeroRandomSlopes = fit.zeroRandomSlopes.isEmpty ? nil : fit.zeroRandomSlopes
        zeroSlopeTests = fit.zeroSlopeTests.isEmpty ? nil : fit.zeroSlopeTests
        beforeAfter = fit.beforeAfter
    }
}

extension FittedModel {
    /// Throws `SavedModels.Problem.damaged` if the results cannot belong to these data.
    init(_ stored: StoredFit, columns: [DataColumn]) throws {
        let damaged = SavedModels.Problem.damaged, chosen = stored.specification
        let used = [chosen.outcome] + [chosen.status, chosen.cluster, chosen.group, chosen.exposure, chosen.panel].compactMap { $0 }
            + (chosen.predictors + chosen.secondPredictors).map(\.column) + chosen.alsoComplete + chosen.interactions.flatMap { [$0.first, $0.second] } + (chosen.beforeAfter?.columns ?? []) + chosen.randomSlopes + chosen.randomZeroSlopes
            + chosen.randomCoefficients.keys + chosen.randomCategoryCoefficients.keys.compactMap(\.variable)
            + chosen.randomCategoryEffects.compactMap(\.variable)
        guard used.allSatisfy(columns.indices.contains), chosen.effects != .randomParameters || chosen.hasValidDraws,
              stored.beforeAfter?.form == chosen.beforeAfter else { throw damaged }
        var spec = chosen, all = columns
        if let form = chosen.beforeAfter {
            guard let plan = try? BeforeAfterPlan(form, chosen, columns) else { throw damaged }
            (spec, all) = (plan.specification, plan.columns)
        }
        guard let design = try? Design(spec, columns: all) else { throw damaged }
        let n = design.y.count, count = stored.parameters.count
        let first = spec.family.isOrdered || spec.family == .cox ? 1 : 0
        func fits(_ rows: [Double]) -> Bool { rows.isEmpty || rows.count == n }
        guard stored.covariance.rows == count, stored.covariance.columns == count,
              count >= design.x.columns * design.equations - first + (design.second?.x.columns ?? 0),
              stored.coefficients.count == design.x.columns * design.equations - first,
              stored.secondCoefficients.count == design.second?.x.columns ?? 0,
              stored.diagnostics.count == design.tested.count,
              fits(stored.fitted), fits(stored.firstIndex), fits(stored.secondIndex), fits(stored.rowDeviations),
              spec.family.isCategorical ? stored.categoryProbabilities.count == design.categories.count && stored.categoryProbabilities.allSatisfy({ $0.count == n })
                  : stored.categoryProbabilities.isEmpty,
              !spec.family.isCount || stored.firstIndex.count == n, !spec.family.isBinary || stored.fitted.count == n,
              stored.categoryEffects?.count ?? 0 == (design.random?.width == nil ? 0 : design.random!.columns.count),
              design.random.map({ count >= $0.covariance.entries.count }) ?? true,
              stored.randomCoefficients.isEmpty == (design.randomParameters == nil),
              design.randomParameters.map({ count >= $0.covariance.entries.count }) ?? true else { throw damaged }

        specification = chosen
        outcomeName = columns[spec.outcome].name
        self.design = design
        averages = design.randomParameters.map { DrawAverages(design, spec.family, $0, stored.parameters, drawSource($0, units: design.unitCount)) }
        coefficients = stored.coefficients
        secondCoefficients = stored.secondCoefficients
        extraParameters = stored.extraParameters
        parameters = stored.parameters
        covariance = stored.covariance
        logLikelihood = stored.logLikelihood
        nullLogLikelihood = stored.nullLogLikelihood
        parameterCount = stored.parameterCount
        overallTest = stored.overallTest
        diagnostics = stored.diagnostics
        secondDiagnostics = stored.secondDiagnostics
        extraTest = stored.extraTest
        marginalEffects = stored.marginalEffects
        rSquared = stored.rSquared
        adjustedRSquared = stored.adjustedRSquared
        residualStandardError = stored.residualStandardError
        areaUnderROC = stored.areaUnderROC
        pearsonDispersion = stored.pearsonDispersion
        shareCorrect = stored.shareCorrect
        extraZeroShare = stored.extraZeroShare
        categoryProbabilities = stored.categoryProbabilities
        groupEffects = stored.groupEffects
        randomSlopes = stored.randomSlopes
        slopeTests = stored.slopeTests
        survival = stored.survival
        fitted = stored.fitted
        countIndex = (stored.firstIndex, stored.secondIndex)
        rowDeviations = stored.rowDeviations
        iterations = stored.iterations
        randomCoefficients = stored.randomCoefficients
        randomConstantTest = stored.randomConstantTest
        correlationTest = stored.correlationTest
        warnings = stored.warnings
        assumption = AssumptionTest(design, spec, stored.parameters)
        categoryEffects = stored.categoryEffects ?? []
        zeroGroupEffects = stored.zeroGroupEffects ?? []
        interceptTests = stored.interceptTests ?? [:]
        zeroRandomSlopes = stored.zeroRandomSlopes ?? []
        zeroSlopeTests = stored.zeroSlopeTests ?? [:]
        beforeAfter = stored.beforeAfter
    }
}
