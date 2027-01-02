import Foundation
import Testing
@testable import OASData
@testable import OASModels

/// A saved model opens with exactly the same results, and a damaged file is refused.
struct SavedModelsTests {
    /// 40 people with 6 rows each, one of them incomplete.
    static let columns: [DataColumn] = {
        func wave(_ i: Int, _ a: Double) -> Double { let x = sin(Double(i + 1) * a) * 43758.5453; return x - x.rounded(.down) }
        let rows = 0..<240, person = rows.map { $0 / 6 }
        let x = rows.map { 4 * wave($0, 12.9898) - 2 }
        let index = rows.map { 0.3 + (0.8 + 1.2 * (wave(person[$0], 3.17) - 0.5) * 2) * x[$0] + 2 * (wave(person[$0], 7.77) - 0.5) }
        let uniform = rows.map { wave($0, 78.233) }
        let cells: [(String, [Cell])] = [
            ("person", person.map { .text("P\($0)") }), ("x", rows.map { $0 == 17 ? .empty : .number(x[$0]) }),
            ("kind", rows.map { .text(["a", "b", "c"][$0 * 7 % 3]) }), ("yes", rows.map { .bool(uniform[$0] < 1 / (1 + exp(-index[$0]))) }),
            ("count", rows.map { .number((3 * uniform[$0] * exp(0.3 * x[$0])).rounded(.down)) }), ("time", rows.map { .number(exp(0.4 * x[$0]) * -log(uniform[$0])) }),
            ("choice", rows.map { .text(uniform[$0] < 0.3 ? "p" : uniform[$0] + 0.1 * x[$0] < 0.7 ? "q" : "r") }), ("day", rows.map { .date(ExcelDate(serial: 45000 + Double($0))) }),
            ("travel", rows.map { i in
                let habit = 3 * (wave(person[i], 5.91) - 0.5)
                return .text(uniform[i] < 0.35 + 0.25 * habit ? "bus" : wave(i, 3.7) < 0.5 ? "car" : "walk")
            }),
        ]
        return cells.enumerated().map { DataColumn(id: $0, name: $1.0, cells: $1.1) }
    }()
    static let predictors = [ModelSpecification.Predictor(column: 1), .init(column: 2, reference: "a")]

    static var specifications: [ModelSpecification] {
        var slopes = ModelSpecification(family: .logit, outcome: 3, event: "TRUE", group: 0, predictors: predictors)
        slopes.effects = .mixed
        slopes.randomSlopes = [1]
        slopes.correlatesRandomEffects = false
        var parameters = ModelSpecification(family: .logit, outcome: 3, event: "TRUE", predictors: predictors)
        parameters.effects = .randomParameters
        parameters.panel = 0
        parameters.draws = 200
        parameters.randomCoefficients = [1: .normal]
        var choice = ModelSpecification(family: .multinomial, outcome: 8, baseOutcome: "car", group: 0, predictors: predictors)
        choice.effects = .mixed
        choice.randomCategoryEffects = [.init(variable: nil, category: "bus")]
        return [.init(family: .linear, outcome: 5, predictors: predictors), .init(family: .poisson, outcome: 4, predictors: predictors),
                .init(family: .multinomial, outcome: 6, baseOutcome: "p", predictors: predictors), .init(family: .weibull, outcome: 5, predictors: predictors),
                .init(family: .cox, outcome: 5, predictors: predictors), slopes, parameters, choice]
    }

    @Test(arguments: specifications.indices)
    func opensUnchanged(_ i: Int) throws {
        let spec = Self.specifications[i], fit = try FittedModel(spec, columns: Self.columns)
        let data = try SavedModels(dataName: "test.csv", models: [.init(name: "One", fit: fit, columns: Self.columns)]).encoded()
        let saved = try SavedModels(data), model = try #require(saved.models.first), opened = try #require(model.fit)
        #expect(saved.dataName == "test.csv" && model.name == "One" && opened.specification == spec)
        #expect(zip(model.columns, Self.columns).allSatisfy { $0.name == $1.name && $0.kind == $1.kind && $0.cells == $1.cells })
        // Saving what was opened gives the same results again, in any order of the keys.
        #expect(String(reflecting: StoredFit(opened)).count == String(reflecting: StoredFit(fit)).count)
        #expect(opened.parameters == fit.parameters && opened.covariance == fit.covariance && opened.logLikelihood == fit.logLikelihood)
        let values: [Int: FittedModel.Value] = [1: .number(0.7), 2: .level("b")], a = try fit.predict(values), b = try opened.predict(values)
        #expect(a.value == b.value || a.value.isNaN && b.value.isNaN)
        #expect(a.categories.map(\.upper) == b.categories.map(\.upper))
        #expect(opened.countShares(upTo: 5) == fit.countShares(upTo: 5))
    }

    /// Files without the mark, as earlier versions wrote them, hold real data.
    @Test func remembersExamples() throws {
        let fit = try FittedModel(Self.specifications[0], columns: Self.columns)
        let model = SavedModels.Model(name: "m", fit: fit, columns: Self.columns)
        let real = try SavedModels(dataName: "d", models: [model]).encoded()
        #expect(!String(decoding: real, as: UTF8.self).contains("isExample"))
        #expect(try !SavedModels(real).isExample)
        #expect(try SavedModels(SavedModels(dataName: "d", models: [model], isExample: true).encoded()).isExample)
    }

    @Test func refusesDamagedFiles() throws {
        let fit = try FittedModel(Self.specifications[6], columns: Self.columns)
        let data = try SavedModels(dataName: "d", models: [.init(name: "m", fit: fit, columns: Self.columns)]).encoded(), text = String(decoding: data, as: UTF8.self)
        func open(_ old: String, _ new: String) throws {
            try #require(text.contains(old))
            _ = try SavedModels(Data(text.replacingOccurrences(of: old, with: new).utf8))
        }
        #expect(throws: SavedModels.Problem.notSavedModels) { _ = try SavedModels(Data("a,b\n1,2".utf8)) }
        #expect(throws: SavedModels.Problem.notSavedModels) { _ = try SavedModels(data.prefix(data.count / 2)) }
        #expect(throws: SavedModels.Problem.newerVersion) { try open("\"version\":1", "\"version\":4") }
        #expect(throws: SavedModels.Problem.damaged) { try open("\"outcome\":3", "\"outcome\":30") }
        #expect(throws: SavedModels.Problem.damaged) { try open("\"draws\":200", "\"draws\":2000000") }
        #expect(throws: SavedModels.Problem.damaged) { try open("\"columns\":5", "\"columns\":4") }
    }

    /// A file that version 0.7.0 of the app wrote. It opens, and saving it again gives the same file, so that version can still read it.
    @Test func opensFilesOfEarlierVersions() throws {
        var files = [dataFolder.appending(path: "saved_models_0.7.0.oasmodel")]
        // More of them can be checked from a folder.
        if let folder = ProcessInfo.processInfo.environment["OAS_EARLIER_FILES"] {
            files += try FileManager.default.contentsOfDirectory(at: URL(filePath: folder), includingPropertiesForKeys: nil)
        }
        for file in files {
            let data = try Data(contentsOf: file), saved = try SavedModels(data)
            #expect(saved.models.allSatisfy { $0.fit != nil && $0.series == nil })
            #expect(try saved.encoded() == data, "\(file.lastPathComponent)")
        }
        let first = try #require(try SavedModels(Data(contentsOf: files[0])).models.first?.fit)
        #expect(abs(first.coefficients[1].value - 30.5 / 17.5) < 1e-12)
    }

    static let months = try! TextTable.read(contentsOf: dataFolder.appending(path: "series.csv")).columns
    static var seriesSpecifications: [SeriesSpecification] {
        func at(_ name: String) -> Int { months.first { $0.name == name }!.id }
        func make(_ model: SeriesModel, _ predictors: [String] = [], holdout: Int = 0, _ change: (inout SeriesChoice) -> Void = { _ in }) -> SeriesSpecification {
            var choice = SeriesChoice(value: at("effect"), time: at("month"))
            choice.predictors = predictors.map(at)
            change(&choice)
            var s = SeriesSpecification(data: choice, model: model)
            (s.horizon, s.holdout) = (7, holdout)
            return s
        }
        return [make(.arima(ARIMAOrders(1, 1, 1), hasConstant: true), ["stable"]), make(.automaticARIMA(season: 1), holdout: 5),
                make(.automaticSmoothing(season: 1)) { $0.spacing = .rows }, make(.smoothing(SmoothingForm(trend: .damped))) { ($0.spacing, $0.measure) = (.period(.month), .sum) },
                make(.neweyWest(lags: nil), ["stable"]), make(.ardl(p: 2, q: [1]), ["stable"]), make(.automaticARDL(most: 2), ["stable"], holdout: 6), make(.errorCorrection(lags: 1), ["stable"]),
                make(.volatility(.init(.garch, variances: 0))) { $0.value = at("bursts") },
                make(.vectorAutoregression(lags: nil), ["stable"]), make(.vectorCorrection(lags: 1, rank: 1), ["stable"], holdout: 4),
                make(.structural(StructuralForm(.slope)), []), make(.structural(StructuralForm(.level, changesCoefficients: true)), ["stable"], holdout: 4),
                make(.regimes(RegimeForm()), []), make(.threshold(ThresholdForm(lags: 2)), [], holdout: 4), make(.counts(CountForm(isNegativeBinomial: false)), ["stable"]) { $0.value = at("count") },
                make(.interrupted(InterventionForm(start: try! SeriesData(SeriesChoice(value: at("effect"), time: at("month")), columns: months).places[40]))) { $0.comparison = at("stable") }]
    }

    @Test(arguments: seriesSpecifications.indices)
    func opensTimeSeriesUnchanged(_ i: Int) throws {
        let spec = Self.seriesSpecifications[i], fit = try SeriesFit.fit(spec, columns: Self.months)
        let other = SavedModels.Model(name: "Line", fit: try FittedModel(.init(family: .linear, outcome: Self.months.first { $0.name == "effect" }!.id, predictors: [.init(column: Self.months.first { $0.name == "stable" }!.id)]), columns: Self.months), columns: Self.months)
        let data = try SavedModels(dataName: "series.csv", models: [.init(name: "One", result: .series(fit), columns: Self.months), other]).encoded()
        let saved = try SavedModels(data), copy = try #require(saved.models[0].series)
        #expect(saved.models.map(\.name) == ["One", "Line"] && saved.models[1].fit != nil && saved.models[0].fit == nil)
        #expect(copy.specification == spec && copy.model == fit.model && copy.name == fit.name)
        // Everything that is shown, except the roots, whose type has no useful description.
        #expect(copy.data.labels == fit.data.labels && copy.data.values == fit.data.values && copy.data.predictors == fit.data.predictors && copy.data.futurePredictors == fit.data.futurePredictors)
        #expect(copy.forecasts.map(\.mean) == fit.forecasts.map(\.mean) && copy.forecasts.map(\.label) == fit.forecasts.map(\.label))
        #expect(copy.roots.autoregressive == fit.roots.autoregressive && copy.roots.movingAverage == fit.roots.movingAverage)
        #expect(String(reflecting: copy) == String(reflecting: fit))
        #expect(try saved.encoded() == data)
    }

    @Test func refusesDamagedTimeSeries() throws {
        let fit = try SeriesFit.fit(Self.seriesSpecifications[1], columns: Self.months)
        let text = String(decoding: try SavedModels(dataName: "d", models: [.init(name: "m", result: .series(fit), columns: Self.months)]).encoded(), as: UTF8.self)
        // Earlier versions of the app say that they are too old for it, and not that it is damaged.
        #expect(text.contains("\"version\":2"))
        for (old, new) in [("\"holdout\":5", "\"holdout\":4"), ("\"holdout\":5", "\"holdout\":5000"), ("\"holdout\":5", "\"holdout\":-1"), ("\"value\":\(fit.specification.data.value)}", "\"value\":99}"), ("\"series\":{", "\"other\":{")] {
            try #require(text.contains(old), "\(old)")
            #expect(throws: SavedModels.Problem.damaged, "\(new)") { _ = try SavedModels(Data(text.replacingOccurrences(of: old, with: new).utf8)) }
        }
    }
}
