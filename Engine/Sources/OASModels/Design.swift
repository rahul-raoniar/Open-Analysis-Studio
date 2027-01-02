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

    /// The product of two explanatory variables, with a column for each pair of their columns. Docs/Maths.md, section 31.
    public struct Product: Sendable, Identifiable {
        /// Below zero, so never that of a variable.
        public let id: Int
        public let first: Term, second: Term
        public let columns: Range<Int>

        public var name: String { "\(first.name) × \(second.name)" }
        /// The two columns that are multiplied.
        func factors(of column: Int) -> (first: Int, second: Int) {
            let (i, j) = (column - columns.lowerBound).quotientAndRemainder(dividingBy: second.columns.count)
            return (first.columns.lowerBound + i, second.columns.lowerBound + j)
        }
        /// "Dark", "Dark × Wet", or nil for two numbers.
        func level(of column: Int) -> String? {
            let factors = factors(of: column)
            let names = [(first, factors.first), (second, factors.second)].filter { !$0.0.isNumeric }.map { $0.levels[$1 - $0.columns.lowerBound] }
            return names.isEmpty ? nil : names.joined(separator: " × ")
        }
        var reference: String? {
            let names = [first.reference, second.reference].compactMap(\.self)
            return names.isEmpty ? nil : names.joined(separator: " × ")
        }
    }

    /// Column 0 is the constant.
    public let x: Matrix
    /// The outcome. 1 marks the event in binary models; for an outcome with several
    /// categories it is the position in `categories`.
    public let y: [Double]
    /// Outcome categories that occur in the rows used: in order for ordered models, and
    /// with the base first for the multinomial model. Empty for other models.
    public let categories: [String]
    /// The number of indices of a row: one for each category but the base in the multinomial model, otherwise one.
    public let equations: Int
    /// Models with a random intercept: the names of the groups, and the position of each row's group.
    public let groupNames: [String]
    /// The variable that forms the groups.
    public let groupVariable: String?
    let groups: [Int]
    /// The cluster of each row, counted from 0, if the standard errors allow for related rows.
    let clusters: [Int]
    public let clusterVariable: String?
    public let clusterCount: Int?
    /// The columns that the app made for a difference-in-differences.
    let comparisonParts: Set<DataColumn.ID>
    /// Models with random effects.
    let random: RandomStructure?
    /// Models with random parameters: which coefficients are random, the rows of each unit, and the variable that forms the units.
    let randomParameters: RandomParameterStructure?
    let unitRows: [[Int]]
    public let panelVariable: String?
    /// The number of rows with their own coefficients, or of panel units.
    public var unitCount: Int { unitRows.count }
    /// For each variable with a random slope or coefficient, by column id: the number of groups or panel units in which it varies.
    public let groupsWithVariation: [DataColumn.ID: Int]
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
    /// The products of two of them, if the model has interactions.
    public let products: [Product]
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
        var panelColumn: DataColumn?
        if spec.effects == .randomParameters, let id = spec.panel {
            let c = column(id)
            guard id != spec.outcome, !spec.predictors.contains(where: { $0.column == id }) else { throw ModelError.usedTwice(c.name) }
            panelColumn = c
        }
        let groupValues = (groupColumn ?? panelColumn)?.levelIndices
        var clusterValues: [Int?]?
        if let id = spec.cluster {
            guard spec.family.supportsClusters, spec.effects == .none else { throw ModelError.unsupportedClusters }
            guard id != spec.outcome, id != spec.exposure || !spec.family.isCount else { throw ModelError.usedTwice(column(id).name) }
            clusterValues = column(id).levelIndices
        }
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
            response[i] != nil && others.allSatisfy { $0[i] != nil } && groupValues.map { $0[i] != nil } ?? true && clusterValues.map { $0[i] != nil } ?? true && exposureValues.map { $0[i] != nil } ?? true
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
        if let groupColumn = groupColumn ?? panelColumn, usedGroups.count < 2 || usedGroups.count == y.count {
            throw ModelError.unsuitableGroup(groupColumn.name)
        }
        let groupPosition = Dictionary(uniqueKeysWithValues: usedGroups.enumerated().map { ($1, $0) })
        let positions = rowGroups.map { groupPosition[$0]! }
        groups = groupColumn == nil ? [] : positions
        panelVariable = panelColumn?.name
        if spec.effects != .randomParameters { unitRows = [] }
        else if panelColumn == nil { unitRows = y.indices.map { [$0] } }
        else {
            var members = [[Int]](repeating: [], count: usedGroups.count)
            for (i, g) in positions.enumerated() { members[g].append(i) }
            unitRows = members
        }
        groupVariable = groupColumn?.name
        let rowClusters = clusterValues.map { values in complete.map { values[$0]! } } ?? [], usedClusters = Set(rowClusters).sorted()
        if let id = spec.cluster, usedClusters.count < 2 { throw ModelError.unsuitableClusters(column(id).name) }
        let clusterPosition = Dictionary(uniqueKeysWithValues: usedClusters.enumerated().map { ($1, $0) })
        clusters = rowClusters.map { clusterPosition[$0]! }
        clusterVariable = spec.cluster.map { column($0).name }
        clusterCount = spec.cluster == nil ? nil : usedClusters.count
        comparisonParts = spec.comparisonParts ?? []
        groupNames = groupColumn.map { c in usedGroups.map { c.levels[$0] } } ?? []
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
        var (data, terms) = try matrix(sources)
        products = try Self.products(spec, terms, &data)
        let second = spec.family.hasSecondPart ? try matrix(secondSources) : nil
        let coefficients = data.count + (second?.data.count ?? 0)
        guard y.count > coefficients else {
            throw ModelError.tooFewRows(complete: y.count, coefficients: coefficients)
        }
        guard y.contains(where: { $0 != first }) else { throw ModelError.constantOutcome(outcome.name) }

        let equations = spec.family.isMultinomial ? categories.count - 1 : 1
        var varying: [DataColumn.ID: Int] = [:]
        let slopes = terms.filter { spec.usesGroups && spec.family.supportsRandomSlopes && spec.randomSlopes.contains($0.id) }
        var members = [[Int]](repeating: [], count: groupColumn == nil ? 0 : usedGroups.count)
        for (i, g) in groups.enumerated() { members[g].append(i) }
        // The linear mixed-effects model with a random intercept alone has its own, simpler form.
        if spec.usesGroups, spec.family.isMultinomial {
            let structure = RandomStructure(columns: (0..<equations).flatMap { e -> [Int] in
                func isRandom(_ variable: DataColumn.ID?) -> Bool { spec.randomCategoryEffects.contains(.init(variable: variable, category: categories[e + 1])) }
                return ((isRandom(nil) ? [0] : []) + terms.filter { isRandom($0.id) }.flatMap { Array($0.columns) }).map { e * data.count + $0 }
            }, isCorrelated: spec.correlatesRandomEffects, width: data.count)
            for term in terms where structure.columns.contains(where: { term.columns.contains($0 % data.count) }) {
                varying[term.id] = members.count { own in term.columns.contains { j in own.contains { data[j][$0] != data[j][own[0]] } } }
            }
            try Self.checkGroupEffects(structure, data, y, members, categories) { Self.effectName($0, terms, data.count, categories) } neverMeet: { ModelError.categoriesNeverMeet(group: groupColumn!.name, outcome: outcome.name, $0) }
            random = structure
        } else if spec.usesGroups, spec.family.isZeroInflated {
            let other = second!
            func effects(_ hasIntercept: Bool, _ data: [[Double]], _ terms: [Term], _ chosen: Set<DataColumn.ID>) throws -> [Int] {
                let slopes = terms.filter { chosen.contains($0.id) }
                for term in slopes {
                    varying[term.id] = members.count { own in term.columns.contains { j in own.contains { data[j][$0] != data[j][own[0]] } } }
                    let isFixed = term.columns.filter { j in Set(data[j]).count == 2 && members.allSatisfy { own in own.allSatisfy { data[j][$0] == data[j][own[0]] } } }
                    if spec.correlatesRandomEffects, isFixed.count > (hasIntercept ? 0 : 1) { throw ModelError.inseparableSlope(term.name) }
                }
                return (hasIntercept ? [0] : []) + slopes.flatMap { Array($0.columns) }
            }
            let counts = try effects(spec.hasRandomIntercept, data, terms, spec.randomSlopes)
            let zeros = try effects(spec.hasRandomZeroIntercept, other.data, other.terms, spec.randomZeroSlopes).map { $0 + data.count }
            let structure = RandomStructure(columns: counts + zeros, isCorrelated: spec.correlatesRandomEffects, zeroStart: data.count)
            guard !structure.columns.isEmpty else { throw ModelError.needsRandomEffect }
            guard structure.columns.count <= ModelSpecification.mostRandomEffects else { throw ModelError.tooManyRandomEffects(structure.columns.count) }
            if spec.hasRandomZeroIntercept, members.allSatisfy({ own in Set(own.map { y[$0] == 0 }).count == 1 }) {
                throw ModelError.zerosDoNotVaryWithinGroups(group: groupColumn!.name, outcome: outcome.name)
            }
            random = structure
        } else if spec.usesGroups, spec.family != .mixed || !slopes.isEmpty || !spec.hasRandomIntercept {
            // The Cox model has a random intercept only.
            let structure = RandomStructure(columns: (spec.hasRandomIntercept || spec.family == .cox ? [0] : []) + slopes.flatMap { Array($0.columns) },
                                            isCorrelated: spec.correlatesRandomEffects)
            let count = structure.columns.count
            guard count > 0 else { throw ModelError.needsRandomEffect }
            guard count <= ModelSpecification.mostRandomEffects else { throw ModelError.tooManyRandomEffects(count) }
            func groupsVarying(_ column: [Double]) -> Int { members.count { own in own.contains { column[$0] != column[own[0]] } } }
            for term in slopes {
                varying[term.id] = members.count { own in term.columns.contains { j in own.contains { data[j][$0] != data[j][own[0]] } } }
                let isFixed = term.columns.filter { groupsVarying(data[$0]) == 0 && Set(data[$0]).count == 2 }
                // Such a slope changes one variance between groups, whatever its covariances.
                if spec.correlatesRandomEffects, isFixed.count > (spec.hasRandomIntercept ? 0 : 1) {
                    throw ModelError.inseparableSlope(term.name)
                }
            }
            random = structure
        } else { random = nil }
        if spec.effects == .randomParameters {
            var entries: [RandomParameterStructure.Entry] = []
            for e in 0..<equations {
                /// How the coefficient of a variable, or of the constant, differs in this equation.
                func distribution(_ variable: DataColumn.ID?) -> CoefficientDistribution? {
                    if spec.family.isMultinomial { return spec.randomCategoryCoefficients[.init(variable: variable, category: categories[e + 1])] }
                    return variable.map { spec.randomCoefficients[$0] } ?? spec.randomConstant
                }
                func add(_ column: Int, _ distribution: CoefficientDistribution) {
                    entries.append(.init(column: e * data.count + column, distribution: distribution, position: entries.count))
                }
                if let distribution = distribution(nil) {
                    precondition(!distribution.isLognormal, "the constant cannot be lognormal")
                    add(0, distribution)
                }
                for term in terms {
                    guard let distribution = distribution(term.id) else { continue }
                    for j in term.columns { add(j, distribution) }
                    varying[term.id] = unitRows.count { own in term.columns.contains { j in own.contains { data[j][$0] != data[j][own[0]] } } }
                }
            }
            guard !entries.isEmpty else { throw ModelError.needsRandomParameter }
            if spec.family == .linear, spec.drawKind != .placed { throw ModelError.linearNeedsPlacedDraws }
            guard entries.count <= ModelSpecification.mostRandomParameters else { throw ModelError.tooManyRandomParameters(entries.count) }
            if entries.count > ModelSpecification.mostWithHaltonDraws {
                guard panelColumn != nil else { throw ModelError.manyRandomParametersNeedPanel(entries.count) }
                guard spec.drawKind == .placed else { throw ModelError.manyRandomParametersNeedPlacedDraws(entries.count) }
            }
            let structure = RandomParameterStructure(entries: entries, draws: spec.draws, kind: spec.drawKind, allowsCorrelation: spec.correlatesRandomParameters)
            func names(_ columns: [Int]) -> [String] { columns.map { Self.name(ofPlace: $0, terms, data.count, categories, equations, inSentence: true) } }
            if spec.family.isMultinomial {
                try Self.checkMultinomial(structure, data, y, unitRows, categories, outcome: outcome.name, panel: panelColumn?.name)
                // Rows and categories together behave as the rows of a model with one index; Docs/Maths.md, (115).
                let columns = entries.map { entry in
                    y.indices.flatMap { i in (0..<equations).map { $0 == entry.column / data.count ? data[entry.column % data.count][i] : 0 } }
                }
                let units = unitRows.map { own in own.flatMap { i in (0..<equations).map { i * equations + $0 } } }
                let local = RandomParameterStructure(entries: entries.enumerated().map { .init(column: $0, distribution: $1.distribution, position: $1.position) },
                                                     draws: structure.draws, kind: structure.kind, allowsCorrelation: structure.allowsCorrelation)
                if !structure.isCorrelated, let alike = Self.withoutSpread(local, columns, units) { throw ModelError.inseparableSpreads(names(alike.map { entries[$0].column })) }
                if structure.isCorrelated, let alike = Self.withoutCorrelation(local, columns, units, hasNormalError: false) {
                    throw ModelError.inseparableCorrelations(names(alike.map { entries[$0].column }))
                }
            }
            if panelColumn == nil, spec.family == .negativeBinomialLindley, structure.columns.contains(0) { throw ModelError.randomConstantNeedsPanel }
            if panelColumn == nil, spec.family.hasNormalError, let columns = Self.inseparable(structure, data) {
                throw ModelError.inseparableRandomParameters(names(columns))
            }
            if !spec.family.isMultinomial, structure.isCorrelated, let columns = Self.withoutCorrelation(structure, data, unitRows, hasNormalError: spec.family.hasNormalError) {
                throw ModelError.inseparableCorrelations(names(columns))
            }
            randomParameters = structure
        } else { randomParameters = nil }
        groupsWithVariation = varying
        self.x = Matrix(columns: data)
        self.y = y
        self.categories = categories
        self.equations = equations
        self.events = events
        self.exposure = exposure
        exposureName = exposure == nil ? nil : spec.exposure.map { column($0).name }
        self.terms = terms
        self.second = second.map { (Matrix(columns: $0.data), $0.terms) }
        self.rows = complete
        self.droppedRows = response.count - complete.count
        self.notes = notes
    }

    /// Normal coefficients whose squared variables add up to a constant only change the error of a model with normal
    /// errors; Docs/Maths.md, (92). Returns the columns of one such set.
    private static func inseparable(_ structure: RandomParameterStructure, _ data: [[Double]]) -> [Int]? {
        let columns = structure.entries.filter { $0.distribution == .normal }.map(\.column)
        if columns.contains(0) { return [0] }
        guard !columns.isEmpty else { return nil }
        // Scaled, so that the units of the variables do not matter.
        let squares = columns.map { j in
            let largest = data[j].reduce(0) { max($0, abs($1)) }
            return data[j].map { ($0 / largest) * ($0 / largest) }
        }
        let ones = [Double](repeating: 1, count: data[0].count)
        for count in 1...columns.count {
            guard case .collinear? = try? LinearAlgebra.leastSquares(x: Matrix(columns: [ones] + squares.prefix(count)), y: ones, backend: LinearAlgebra.defaultBackend)
            else { continue }
            return Array(columns.prefix(count))
        }
        return nil
    }

    /// What a multinomial model with random parameters needs; Docs/Maths.md, section 7, *Limits of what the data can tell*.
    private static func checkMultinomial(_ structure: RandomParameterStructure, _ data: [[Double]], _ y: [Double], _ units: [[Int]], _ categories: [String],
                                         outcome: String, panel: String?) throws {
        let constants = structure.entries.filter { $0.column % data.count == 0 }, equations = categories.count - 1
        guard let panel else {
            guard constants.isEmpty else { throw ModelError.randomConstantsNeedPanel }
            let parameters = data.count * equations + structure.covariance.entries.count
            var combinations = Set<[Double]>()
            for i in y.indices where combinations.count * equations < parameters { combinations.insert(data.map { $0[i] }) }
            guard combinations.count * equations >= parameters else {
                throw ModelError.moreParametersThanShares(parameters: parameters, shares: combinations.count * equations)
            }
            return
        }
        // With correlated normal constants for all categories the base has the same part as any other; (114).
        let includesBase = structure.isCorrelated && constants.count == equations && constants.allSatisfy { $0.distribution == .normal }
        for c in (includesBase ? [0] : []) + constants.map({ $0.column / data.count + 1 }) {
            let changes = units.contains { own in own.contains { y[$0] == Double(c) } && own.contains { y[$0] != Double(c) } }
            guard changes else { throw ModelError.categoryNeverChanges(panel: panel, outcome: outcome, category: categories[c]) }
        }
    }

    /// What a multinomial model with random effects of groups needs; Docs/Maths.md, section 11, *Limits of what the data can tell*.
    private static func checkGroupEffects(_ structure: RandomStructure, _ data: [[Double]], _ y: [Double], _ groups: [[Int]], _ categories: [String],
                                          name: (Int) -> String, neverMeet: ([String]) -> ModelError) throws {
        let places = structure.columns, equations = categories.count - 1
        guard !places.isEmpty else { throw ModelError.needsRandomEffect }
        guard places.count <= ModelSpecification.mostRandomEffects else { throw ModelError.tooManyCategoryEffects(places.count) }
        // Categories that share a group belong together; (133).
        var part = Array(categories.indices)
        for own in groups {
            let present = Set(own.map { part[Int(y[$0])] }), lowest = present.min()!
            for c in part.indices where present.contains(part[c]) { part[c] = lowest }
        }
        for lowest in Set(part).sorted() where lowest != part[0] {
            let own = categories.indices.filter { part[$0] == lowest }
            if own.allSatisfy({ places.contains(($0 - 1) * data.count) }), own.count == 1 || structure.isCorrelated { throw neverMeet(own.map { categories[$0] }) }
        }
        // Rows and categories together behave as the rows of a model with one index; (115).
        let columns = places.map { place in
            y.indices.flatMap { i in (0..<equations).map { $0 == place / data.count ? data[place % data.count][i] : 0 } }
        }
        let units = groups.map { own in own.flatMap { i in (0..<equations).map { i * equations + $0 } } }
        let local = RandomParameterStructure(entries: places.indices.map { .init(column: $0, distribution: .normal, position: $0) }, draws: 0, kind: .halton,
                                             allowsCorrelation: structure.isCorrelated)
        let alike = structure.isCorrelated ? withoutCorrelation(local, columns, units, hasNormalError: false) : withoutSpread(local, columns, units)
        if let alike { throw ModelError.inseparableGroupEffects(alike.map { name(places[$0]) }, areCorrelated: structure.isCorrelated) }
    }

    /// The columns of independent normal coefficients whose variances have no effect of their own on the likelihood; Docs/Maths.md, (115).
    private static func withoutSpread(_ structure: RandomParameterStructure, _ data: [[Double]], _ units: [[Int]]) -> [Int]? {
        let columns = structure.entries.filter { $0.distribution == .normal }.map(\.column)
        guard columns.count > 1 else { return nil }
        // Scaled, so that the units of the variables do not matter.
        let z = columns.map { j in
            let largest = data[j].reduce(0) { max($0, abs($1)) }
            return data[j].map { $0 / largest }
        }
        var found = RowSpace(dimension: columns.count)
        for own in units {
            for (j, b) in own.enumerated() {
                for a in own.prefix(j + 1) { found.add(z.map { $0[a] * $0[b] }) }
                if found.isFull { return nil }
            }
        }
        return columns
    }

    /// The columns of correlated coefficients whose covariances have no effect of their own on the likelihood;
    /// Docs/Maths.md, (109).
    private static func withoutCorrelation(_ structure: RandomParameterStructure, _ data: [[Double]], _ units: [[Int]], hasNormalError: Bool) -> [Int]? {
        let tied = structure.entries.filter(\.distribution.canBeCorrelated)
        for (b, second) in tied.enumerated() {
            for first in tied.prefix(b) where first.distribution.isLognormal || second.distribution.isLognormal {
                let meets = units.contains { own in own.contains { data[first.column][$0] != 0 } && own.contains { data[second.column][$0] != 0 } }
                if !meets { return [first.column, second.column] }
            }
        }
        let normal = tied.filter { $0.distribution == .normal }.map(\.column)
        guard normal.count > 1 else { return nil }
        // A pair that cannot be told apart says more than the whole list.
        for (b, second) in normal.enumerated() {
            for first in normal.prefix(b) where !separates([first, second], data, units, hasNormalError: hasNormalError) { return [first, second] }
        }
        return normal.count == 2 || separates(normal, data, units, hasNormalError: hasNormalError) ? nil : normal
    }

    /// Whether every matrix Σ gives different covariances of the rows; (109).
    private static func separates(_ columns: [Int], _ data: [[Double]], _ units: [[Int]], hasNormalError: Bool) -> Bool {
        let size = columns.count
        // A linear change of the variables does not change the answer, so they are made orthogonal first. Otherwise a year such as 2020
        // would hardly differ from the constant.
        var z = columns.map { data[$0] }
        for _ in 0..<2 {
            for k in 0..<size {
                for l in 0..<k {
                    let shared = zip(z[k], z[l]).reduce(0) { $0 + $1.0 * $1.1 } / Double(z[l].count)
                    for i in z[k].indices { z[k][i] -= shared * z[l][i] }
                }
                let length = (z[k].reduce(0) { $0 + $1 * $1 } / Double(z[k].count)).squareRoot()
                if length > 0 { for i in z[k].indices { z[k][i] /= length } }
            }
        }
        // With more rows than coefficients in some unit, the error of a row cannot stand in for the coefficients.
        let countsError = hasNormalError && units.allSatisfy { $0.count <= size }
        let pairs = (0..<size).flatMap { k in (0...k).map { ($0, k) } }
        var found = RowSpace(dimension: pairs.count + (countsError ? 1 : 0))
        for own in units {
            var rows = own.map { i in z.map { $0[i] } }
            if !countsError {
                // All products of rows are combinations of the products of a few that span them.
                var span = RowSpace(dimension: size)
                for row in rows where !span.isFull { span.add(row) }
                rows = span.basis
            }
            for (j, b) in rows.enumerated() {
                for (i, a) in rows.prefix(j + 1).enumerated() {
                    found.add(pairs.map { k, l in k == l ? a[k] * b[k] : a[k] * b[l] + a[l] * b[k] } + (countsError ? [i == j ? 1 : 0] : []))
                }
            }
            if found.isFull { return true }
        }
        return false
    }

    /// The space spanned by some vectors, as an orthonormal basis.
    private struct RowSpace {
        let dimension: Int
        private(set) var basis: [[Double]] = []
        var isFull: Bool { basis.count == dimension }

        init(dimension: Int) { self.dimension = dimension }

        mutating func add(_ vector: [Double]) {
            var rest = vector
            for _ in 0..<2 {
                for b in basis {
                    let shared = zip(rest, b).reduce(0) { $0 + $1.0 * $1.1 }
                    for i in rest.indices { rest[i] -= shared * b[i] }
                }
            }
            let length = rest.reduce(0) { $0 + $1 * $1 }.squareRoot()
            let scale = vector.reduce(1e-8) { max($0, abs($1)) }
            if length > 1e-7 * scale { basis.append(rest.map { $0 / length }) }
        }
    }

    /// "speed_limit" or "lighting = Dark", and "speed_limit × lighting = Dark" for a product.
    func label(_ column: Int) -> String {
        guard let product = products.first(where: { $0.columns.contains(column) }) else { return Self.label(column, terms) }
        let factors = product.factors(of: column)
        return "\(Self.label(factors.first, terms)) × \(Self.label(factors.second, terms))"
    }
    static func label(_ column: Int, _ terms: [Term]) -> String {
        guard let term = terms.first(where: { $0.columns.contains(column) }) else { return "Constant" }
        return term.isNumeric ? term.name : "\(term.name) = \(term.levels[column - term.columns.lowerBound])"
    }

    /// Coefficients are counted over the columns of the design matrix, once for each equation.
    var coefficientCount: Int { x.columns * equations }
    /// The coefficients of these columns in all equations.
    func places(of columns: some Sequence<Int>) -> Set<Int> { Set(columns.flatMap { j in (0..<equations).map { $0 * x.columns + j } }) }
    /// "speed_limit", or "bus: speed_limit" for the coefficient of an outcome category.
    func name(ofPlace place: Int, inSentence: Bool = false) -> String {
        Self.name(ofPlace: place, terms, x.columns, categories, equations, inSentence: inSentence)
    }
    private static func name(ofPlace place: Int, _ terms: [Term], _ width: Int, _ categories: [String], _ equations: Int, inSentence: Bool) -> String {
        let j = place % width, name = inSentence && j == 0 ? "constant" : label(j, terms)
        return equations == 1 ? name : "\(categories[place / width + 1]): \(name)"
    }

    /// The variable of a coefficient, counted as in `coefficientCount`.
    func column(ofPlace place: Int) -> [Double] {
        if let second, place >= x.columns { return second.x.column(place - x.columns) }
        return x.column(place % x.columns)
    }
    /// A random effect of a group: empty for the intercept, or "bus: intercept" and "bus: speed_limit" in the multinomial model.
    func effectName(_ place: Int) -> String {
        if let second, place >= x.columns { return place == x.columns ? "" : Self.label(place - x.columns, second.terms) }
        return equations == 1 ? (place == 0 ? "" : label(place)) : Self.effectName(place, terms, x.columns, categories)
    }
    private static func effectName(_ place: Int, _ terms: [Term], _ width: Int, _ categories: [String]) -> String {
        "\(categories[place / width + 1]): \(place % width == 0 ? "intercept" : label(place % width, terms))"
    }

    /// The rows and the groups or panel units, or rows again without either, that have each outcome category.
    public var categoryCounts: [(category: String, rows: Int, units: Int)] {
        var unitRows = unitRows
        if !groups.isEmpty {
            unitRows = groupNames.map { _ in [] }
            for (i, g) in groups.enumerated() { unitRows[g].append(i) }
        }
        return categories.enumerated().map { c, name in
            (name, y.count { $0 == Double(c) }, unitRows.count { own in own.contains { y[$0] == Double(c) } })
        }
    }

    /// The columns that go together in the test of a variable, which are also those of its products, or of a product. Docs/Maths.md, section 31, *Tests*.
    var tested: [(id: Int, name: String, columns: [Int])] {
        terms.map { term in
            (term.id, term.name, Array(term.columns) + products.filter { $0.first.id == term.id || $0.second.id == term.id }.flatMap(\.columns))
        } + products.map { ($0.id, $0.name, Array($0.columns)) }
    }
    /// Whether the variable is in a product.
    public func hasInteraction(_ variable: DataColumn.ID) -> Bool { products.contains { $0.first.id == variable || $0.second.id == variable } }
    /// The design matrix without some columns, for testing them.
    func matrix(without columns: [Int]) -> Matrix { Self.matrix(x, without: columns) }
    static func matrix(_ x: Matrix, without columns: some Collection<Int>) -> Matrix {
        Matrix(columns: (0..<x.columns).filter { !columns.contains($0) }.map(x.column))
    }

    /// Sets the columns of products in a row whose other columns are known.
    func setProducts(_ row: inout [Double]) {
        for product in products {
            for column in product.columns {
                let factors = product.factors(of: column)
                row[column] = row[factors.first] * row[factors.second]
            }
        }
    }

    /// Adds the columns of the products, or says why one cannot be estimated.
    private static func products(_ spec: ModelSpecification, _ terms: [Term], _ data: inout [[Double]]) throws -> [Product] {
        guard !spec.interactions.isEmpty else { return [] }
        guard spec.family.supportsInteractions, spec.effects == .none else { throw ModelError.unsupportedInteractions }
        guard Set(spec.interactions.map { Set([$0.first, $0.second]) }).count == spec.interactions.count else { throw ModelError.unsuitableInteraction }
        let rows = data[0].count
        /// The rows in each category, with the reference first.
        func categories(_ term: Term) -> [(name: String, contains: (Int) -> Bool)] {
            let data = data
            return [("\(term.name) = \(term.reference!)", { i in term.columns.allSatisfy { data[$0][i] == 0 } })]
                + term.columns.map { j in (label(j, terms), { data[j][$0] == 1 }) }
        }
        return try spec.interactions.enumerated().map { k, interaction in
            guard interaction.first != interaction.second, let first = terms.first(where: { $0.id == interaction.first }),
                  let second = terms.first(where: { $0.id == interaction.second }) else { throw ModelError.unsuitableInteraction }
            let product = Product(id: -1 - k, first: first, second: second, columns: data.count..<data.count + first.columns.count * second.columns.count)
            guard product.columns.upperBound < rows else { throw ModelError.tooFewRows(complete: rows, coefficients: product.columns.upperBound) }
            switch (first.isNumeric, second.isNumeric) {
            case (true, true): break
            case (false, false):
                let others = categories(second)
                for a in categories(first) {
                    let own = (0..<rows).filter(a.contains)
                    for b in others where !own.contains(where: b.contains) { throw ModelError.emptyCombination(a.name, b.name) }
                }
            default:
                let number = first.isNumeric ? first : second, values = data[number.columns.lowerBound]
                for category in categories(first.isNumeric ? second : first) {
                    let own = (0..<rows).filter(category.contains)
                    if own.allSatisfy({ values[$0] == values[own[0]] }) { throw ModelError.constantWithin(variable: number.name, category: category.name) }
                }
            }
            for column in product.columns {
                let factors = product.factors(of: column)
                data.append(zip(data[factors.first], data[factors.second]).map(*))
            }
            return product
        }
    }
}
