import OASCore
import OASData

/// The numeric design matrix built from the user's choices.
public struct Design: Sendable {
    /// One explanatory variable and the matrix columns it occupies.
    public struct Term: Sendable, Identifiable {
        public let id: DataColumn.ID
        public let name: String
        /// Categories with their own coefficient; empty for a numeric variable.
        public let levels: [String]
        public let reference: String?
        public let columns: Range<Int>

        public var isNumeric: Bool { reference == nil }
    }

    /// Column 0 is the constant.
    public let x: Matrix
    /// The outcome. 1 marks the event in binary models; for an outcome with several
    /// categories it is the position in `categories`.
    public let y: [Double]
    /// Outcome categories that occur in the rows used: in order for ordered models, and
    /// with the base first for the multinomial model. Empty for other models.
    public let categories: [String]
    /// Models with a random intercept: the names of the groups, and the position of each row's group.
    public let groupNames: [String]
    /// The variable that forms the groups.
    public let groupVariable: String?
    let groups: [Int]
    /// The number of rows in each group.
    public var groupSizes: [Int] {
        var sizes = groupNames.map { _ in 0 }
        for g in groups { sizes[g] += 1 }
        return sizes
    }
    /// Survival models: 1 where the duration ended, 0 where it was censored.
    public let events: [Double]?
    /// Exposure of each row in a count model.
    public let exposure: [Double]?
    public let exposureName: String?
    public let terms: [Term]
    /// The second part of a model that has one: its own matrix, with a constant, and terms.
    public let second: (x: Matrix, terms: [Term])?
    /// For each matrix row, the row of the data table it came from.
    public let rows: [Int]
    public let droppedRows: Int
    /// Things done to the data that the user should know about.
    public let notes: [String]

    init(_ spec: ModelSpecification, columns: [DataColumn]) throws {
        func column(_ id: Int) -> DataColumn { columns.first { $0.id == id }! }
        let outcome = column(spec.outcome)
        guard spec.family.supports(spec.effects) else { throw ModelError.unsupportedEffects }

        let response: [Double?]
        var categories: [String] = []
        if spec.family.isBinary {
            guard outcome.kind == .binary else { throw ModelError.unsuitableOutcome(outcome.name) }
            guard let event = spec.event.flatMap({ outcome.levels.firstIndex(of: $0) }) else {
                throw ModelError.needsEvent(outcome.name)
            }
            response = outcome.levelIndices.map { $0.map { $0 == event ? 1 : 0 } }
        } else if spec.family.isCategorical {
            guard outcome.kind == .categorical else { throw ModelError.unsuitableOutcome(outcome.name) }
            if spec.family.isOrdered {
                guard spec.order.count == outcome.levels.count, Set(spec.order) == Set(outcome.levels) else {
                    throw ModelError.needsOrder(outcome.name)
                }
                categories = spec.order
            } else {
                guard let base = spec.baseOutcome, outcome.levels.contains(base) else {
                    throw ModelError.needsBaseOutcome(outcome.name)
                }
                categories = [base] + outcome.levels.filter { $0 != base }
            }
            let position = outcome.levels.map { Double(categories.firstIndex(of: $0)!) }
            response = outcome.levelIndices.map { $0.map { position[$0] } }
        } else {
            guard outcome.kind == .numeric, let numbers = outcome.numbers else {
                throw ModelError.unsuitableOutcome(outcome.name)
            }
            response = numbers
        }

        // Other columns the model needs; rows must be complete in these too.
        var groupColumn: DataColumn?
        if spec.usesGroups {
            guard let id = spec.group else { throw ModelError.needsGroup }
            let c = column(id)
            guard id != spec.outcome, !spec.predictors.contains(where: { $0.column == id }) else {
                throw ModelError.usedTwice(c.name)
            }
            groupColumn = c
        }
        let groupValues = groupColumn?.levelIndices
        var eventValues: [Double?]?
        if spec.family.isSurvival, let id = spec.status {
            let c = column(id)
            guard id != spec.outcome, !spec.predictors.contains(where: { $0.column == id }) else {
                throw ModelError.usedTwice(c.name)
            }
            guard c.kind == .binary else { throw ModelError.unsuitableStatus(c.name) }
            guard let event = spec.event.flatMap({ c.levels.firstIndex(of: $0) }) else {
                throw ModelError.needsEvent(c.name)
            }
            eventValues = c.levelIndices.map { $0.map { $0 == event ? 1 : 0 } }
        }
        var exposureValues: [Double?]?
        if spec.family.isCount, let id = spec.exposure {
            let c = column(id)
            guard id != spec.outcome, !spec.predictors.contains(where: { $0.column == id }) else {
                throw ModelError.usedTwice(c.name)
            }
            guard c.kind == .numeric, let numbers = c.numbers else { throw ModelError.unsuitableExposure(c.name) }
            exposureValues = numbers
        }

        enum Source { case numbers([Double?]), levels([Int?]) }
        typealias Variable = (DataColumn, Source, String?)
        func source(_ predictor: ModelSpecification.Predictor) throws -> Variable {
            let c = column(predictor.column)
            guard c.id != outcome.id else { throw ModelError.outcomeIsPredictor(c.name) }
            switch c.kind {
            case .numeric: return (c, .numbers(c.numbers!), nil)
            case .binary, .categorical:
                guard let reference = predictor.reference, c.levels.contains(reference) else {
                    throw ModelError.needsReference(c.name)
                }
                return (c, .levels(c.levelIndices), reference)
            case .date, .empty: throw ModelError.unsuitablePredictor(c.name)
            }
        }
        let sources = try spec.predictors.map(source)
        let secondSources = spec.family.hasSecondPart ? try spec.secondPredictors.map(source) : []
        if spec.family == .heterogeneousCMP, secondSources.isEmpty { throw ModelError.needsDispersionPredictors }
        if let id = spec.exposure, spec.family.isCount, spec.secondPredictors.contains(where: { $0.column == id }) {
            throw ModelError.usedTwice(column(id).name)
        }

        // Use only rows that are complete for every chosen variable.
        let others = columns.filter { spec.alsoComplete.contains($0.id) }.map(\.levelIndices)
        let complete = response.indices.filter { i in
            response[i] != nil && others.allSatisfy { $0[i] != nil } && groupValues.map { $0[i] != nil } ?? true && exposureValues.map { $0[i] != nil } ?? true
                && eventValues.map { $0[i] != nil } ?? true && (sources + secondSources).allSatisfy {
                switch $0.1 {
                case .numbers(let v): v[i] != nil
                case .levels(let v): v[i] != nil
                }
            }
        }
        var y = complete.map { response[$0]! }
        guard let first = y.first else { throw ModelError.tooFewRows(complete: 0, coefficients: 1) }
        if spec.family.isCount, !y.allSatisfy({ $0 >= 0 && $0 == $0.rounded() && $0 <= 1e6 }) {
            throw ModelError.notCounts(outcome.name)
        }
        let rowGroups = groupValues.map { values in complete.map { values[$0]! } } ?? []
        let usedGroups = Set(rowGroups).sorted()
        if let groupColumn, usedGroups.count < 2 || usedGroups.count == y.count {
            throw ModelError.unsuitableGroup(groupColumn.name)
        }
        let groupPosition = Dictionary(uniqueKeysWithValues: usedGroups.enumerated().map { ($1, $0) })
        groups = rowGroups.map { groupPosition[$0]! }
        groupVariable = groupColumn?.name
        groupNames = usedGroups.map { groupColumn!.levels[$0] }
        var events: [Double]?
        if spec.family.isSurvival {
            guard y.allSatisfy({ $0 > 0 }) else { throw ModelError.notDurations(outcome.name) }
            events = eventValues.map { values in complete.map { values[$0]! } } ?? y.map { _ in 1 }
            guard events!.contains(1) else { throw ModelError.noEvents }
        }
        let exposure = exposureValues.map { values in complete.map { values[$0]! } }
        if let exposure, !exposure.allSatisfy({ $0 > 0 }) {
            throw ModelError.unsuitableExposure(column(spec.exposure!).name)
        }

        var notes: [String] = []
        if spec.family.isCategorical {
            let present = Set(y).sorted()
            if !present.contains(0), !spec.family.isOrdered {
                throw ModelError.emptyReference(variable: outcome.name, level: categories[0])
            }
            guard present.count >= 3 else { throw ModelError.tooFewCategories(outcome.name) }
            if present.count < categories.count {
                let absent = categories.indices.filter { !present.contains(Double($0)) }.map { categories[$0] }
                notes.append("No complete row has \(outcome.name) = \(absent.joined(separator: ", ")), so it is left out.")
                categories = present.map { categories[Int($0)] }
                let position = Dictionary(uniqueKeysWithValues: present.enumerated().map { ($1, Double($0)) })
                y = y.map { position[$0]! }
            }
        }
        func matrix(_ variables: [Variable]) throws -> (data: [[Double]], terms: [Term]) {
            var data = [[Double](repeating: 1, count: y.count)], terms: [Term] = []
            for (c, source, reference) in variables {
                let start = data.count
                switch source {
                case .numbers(let v):
                    let values = complete.map { v[$0]! }
                    guard values.contains(where: { $0 != values[0] }) else { throw ModelError.constantPredictor(c.name) }
                    data.append(values)
                    terms.append(Term(id: c.id, name: c.name, levels: [], reference: nil, columns: start..<data.count))
                case .levels(let v):
                    let values = complete.map { v[$0]! }
                    let present = Set(values), base = c.levels.firstIndex(of: reference!)!
                    guard present.count > 1 else { throw ModelError.constantPredictor(c.name) }
                    guard present.contains(base) else {
                        throw ModelError.emptyReference(variable: c.name, level: reference!)
                    }
                    let absent = c.levels.indices.filter { !present.contains($0) }.map { c.levels[$0] }
                    if !absent.isEmpty {
                        let note = "No complete row has \(c.name) = \(absent.joined(separator: ", ")), so it is left out."
                        if !notes.contains(note) { notes.append(note) }
                    }
                    let used = c.levels.indices.filter { $0 != base && present.contains($0) }
                    // Refuse before building a matrix far too large, such as one from an ID column.
                    guard data.count + used.count < y.count else {
                        throw ModelError.tooFewRows(complete: y.count, coefficients: data.count + used.count)
                    }
                    for level in used { data.append(values.map { $0 == level ? 1 : 0 }) }
                    terms.append(Term(id: c.id, name: c.name, levels: used.map { c.levels[$0] },
                                      reference: reference, columns: start..<data.count))
                }
            }
            return (data, terms)
        }
        let (data, terms) = try matrix(sources)
        let second = spec.family.hasSecondPart ? try matrix(secondSources) : nil
        let coefficients = data.count + (second?.data.count ?? 0)
        guard y.count > coefficients else {
            throw ModelError.tooFewRows(complete: y.count, coefficients: coefficients)
        }
        guard y.contains(where: { $0 != first }) else { throw ModelError.constantOutcome(outcome.name) }

        self.x = Matrix(columns: data)
        self.y = y
        self.categories = categories
        self.events = events
        self.exposure = exposure
        exposureName = exposure == nil ? nil : spec.exposure.map { column($0).name }
        self.terms = terms
        self.second = second.map { (Matrix(columns: $0.data), $0.terms) }
        self.rows = complete
        self.droppedRows = response.count - complete.count
        self.notes = notes
    }

    /// "speed_limit" or "lighting = Dark"
    func label(_ column: Int) -> String { Self.label(column, terms) }
    static func label(_ column: Int, _ terms: [Term]) -> String {
        guard let term = terms.first(where: { $0.columns.contains(column) }) else { return "Constant" }
        return term.isNumeric ? term.name : "\(term.name) = \(term.levels[column - term.columns.lowerBound])"
    }

    /// The design matrix without one term, for testing that term.
    func matrix(without term: Term) -> Matrix { Self.matrix(x, without: term) }
    static func matrix(_ x: Matrix, without term: Term) -> Matrix {
        Matrix(columns: (0..<x.columns).filter { !term.columns.contains($0) }.map(x.column))
    }
}
