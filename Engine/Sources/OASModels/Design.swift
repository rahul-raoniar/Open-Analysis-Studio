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
    /// The outcome; 1 marks the event in binary models.
    public let y: [Double]
    public let terms: [Term]
    /// For each matrix row, the row of the data table it came from.
    public let rows: [Int]
    public let droppedRows: Int
    /// Things done to the data that the user should know about.
    public let notes: [String]

    init(_ spec: ModelSpecification, columns: [DataColumn]) throws {
        func column(_ id: Int) -> DataColumn { columns.first { $0.id == id }! }
        let outcome = column(spec.outcome)

        let response: [Double?]
        if spec.family.isBinary {
            guard outcome.kind == .binary else { throw ModelError.unsuitableOutcome(outcome.name) }
            guard let event = spec.event.flatMap({ outcome.levels.firstIndex(of: $0) }) else {
                throw ModelError.needsEvent(outcome.name)
            }
            response = outcome.levelIndices.map { $0.map { $0 == event ? 1 : 0 } }
        } else {
            guard outcome.kind == .numeric, let numbers = outcome.numbers else {
                throw ModelError.unsuitableOutcome(outcome.name)
            }
            response = numbers
        }

        enum Source { case numbers([Double?]), levels([Int?]) }
        var sources: [(DataColumn, Source, String?)] = []
        for predictor in spec.predictors {
            let c = column(predictor.column)
            guard c.id != outcome.id else { throw ModelError.outcomeIsPredictor(c.name) }
            switch c.kind {
            case .numeric: sources.append((c, .numbers(c.numbers!), nil))
            case .binary, .categorical:
                guard let reference = predictor.reference, c.levels.contains(reference) else {
                    throw ModelError.needsReference(c.name)
                }
                sources.append((c, .levels(c.levelIndices), reference))
            case .date, .empty: throw ModelError.unsuitablePredictor(c.name)
            }
        }

        // Use only rows that are complete for every chosen variable.
        let complete = response.indices.filter { i in
            response[i] != nil && sources.allSatisfy {
                switch $0.1 {
                case .numbers(let v): v[i] != nil
                case .levels(let v): v[i] != nil
                }
            }
        }
        let y = complete.map { response[$0]! }
        guard let first = y.first else { throw ModelError.tooFewRows(complete: 0, coefficients: 1) }

        var data = [[Double](repeating: 1, count: y.count)]
        var terms: [Term] = [], notes: [String] = []
        for (c, source, reference) in sources {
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
                    notes.append("No complete row has \(c.name) = \(absent.joined(separator: ", ")), so it is left out.")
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
        guard y.count > data.count else {
            throw ModelError.tooFewRows(complete: y.count, coefficients: data.count)
        }
        guard y.contains(where: { $0 != first }) else { throw ModelError.constantOutcome(outcome.name) }

        self.x = Matrix(columns: data)
        self.y = y
        self.terms = terms
        self.rows = complete
        self.droppedRows = response.count - complete.count
        self.notes = notes
    }

    /// "speed_limit" or "lighting = Dark"
    func label(_ column: Int) -> String {
        guard let term = terms.first(where: { $0.columns.contains(column) }) else { return "Constant" }
        return term.isNumeric ? term.name : "\(term.name) = \(term.levels[column - term.columns.lowerBound])"
    }

    /// The design matrix without one term, for testing that term.
    func matrix(without term: Term) -> Matrix {
        Matrix(columns: (0..<x.columns).filter { !term.columns.contains($0) }.map(x.column))
    }
}
