// Work that is too slow for the unit tests, or that is compared with other packages.
//   oas-study interactions [repetitions] [family...]  models with interactions: the average effects, and how often the tests are wrong
//   oas-study simulate [repetitions] [family...]     simulation study of random intercepts, prints a table
//   oas-study slopes [repetitions] [family...]       the same with a random slope too
//   oas-study parameters [repetitions] [family...]   random parameters, with single rows and with a panel
//   oas-study linear-parameters [repetitions] [case...]  linear regression with random parameters; the cases are numbered from 1
//   oas-study correlated [repetitions] [family...]   panels with correlated random parameters; correlated-few has few units
//   oas-study multinomial [repetitions] [case...]    multinomial logit with random parameters; the cases are numbered from 1
//   oas-study groups [repetitions] [case...]         the same with random intercepts and slopes by group; the cases are numbered from 1
//   oas-study probit [repetitions] [case...]         multinomial probit with random parameters and with groups; the cases are numbered from 1
//   oas-study inflated [repetitions] [case...]       zero-inflated counts with random intercepts; the cases are numbered from 1
//   oas-study inflated-slopes [repetitions] [case...]  the same with random slopes
//   oas-study cmp-parameters [repetitions] [case...]  the same with random parameters
//   oas-study inflated-parameters [repetitions] [case...]  the same with random parameters and a panel
//   oas-study cmp [repetitions] [case...]            CMP counts with random intercepts; the cases are numbered from 1
//   oas-study many [repetitions] [case...]           panels with 6 or 10 random parameters and placed draws; the cases are numbered from 1
//                 [draws=1024] [sets=3,17]        with more draws than 512, or only some of the data sets
//   oas-study draws [data sets] [draws] [family...]  panels fitted with draws and with exact integration, and whether the app warns
//   oas-study distributions <csv> [speed|pvalues|size] [data sets]  distributions of one variable: the time, the p-values, and how often they reject the truth
//   oas-study fit <csv> <family> <outcome> <group> [--event value] [--status column] [--exposure column]
//                 [--order lowest,...,highest] [--slope variable]... [--independent] [--no-intercept] [--zeros variable[=reference]]... [--random-zeros] <variable[=reference]>...
//   Random parameters: [--random variable:distribution]... [--draws number] [--placed] [--correlated] [--no-tests] [--base category]. The group is then the panel variable, or - for none.
import Foundation
import OASCore
import OASData
import OASModels

let arguments = CommandLine.arguments

/// SplitMix64 (Steele, Lea & Flood, 2014), so that a seed always gives the same data.
struct SeededGenerator: RandomNumberGenerator {
    var state: UInt64
    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
    mutating func uniform() -> Double { Double.random(in: Double.leastNormalMagnitude..<1, using: &self) }
    mutating func normal() -> Double { Distributions.normalQuantile(uniform()) }
    /// Events at rate 1 that happen before a time of length `mean`.
    mutating func events(_ mean: Double) -> Double {
        var count = 0.0, time = -log(uniform())
        while time < mean { count += 1; time -= log(uniform()) }
        return count
    }
}

func text(_ value: Double, _ digits: Int = 3) -> String { String(format: "%.\(digits)f", value) }

/// How the estimates of all fits compare with the truth, in the order of the output.
func printTable(_ truth: [(name: String, value: Double)], _ fits: [FittedModel]) {
    print("  parameter       true   mean est.     bias   spread   mean se   95% covers")
    for (k, parameter) in truth.enumerated() {
        let truth = parameter.value
        let e = fits.map { fit -> (value: Double, se: Double, lower: Double, upper: Double) in
            if k < fit.coefficients.count { let c = fit.coefficients[k]; return (c.value, c.standardError, c.lower, c.upper) }
            let s = fit.extraParameters[k - fit.coefficients.count]
            return (s.value, s.standardError, s.lower, s.upper)
        }
        let n = Double(e.count), mean = e.reduce(0) { $0 + $1.value } / n
        let spread = (e.reduce(0) { $0 + ($1.value - mean) * ($1.value - mean) } / (n - 1)).squareRoot()
        let covered = 100 * Double(e.count { $0.lower <= truth && truth <= $0.upper }) / n
        let cells = [text(truth), text(mean), text(mean - truth), text(spread), text(e.reduce(0) { $0 + $1.se } / n), text(covered, 1) + "%"]
        print("  " + parameter.name.padding(toLength: 14, withPad: " ", startingAt: 0)
            + zip(cells, [6, 11, 8, 8, 9, 12]).map { String(repeating: " ", count: max(0, $1 - $0.count)) + $0 }.joined())
    }
}

/// A multinomial logit or probit with the categories A, B and C, where A is the base, a variable of the row, and a yes or no of the unit.
struct ChoiceScenario {
    let name: String, units: Int, sizes: ClosedRange<Int>
    /// The coefficients that differ: true for the constant, and the category.
    let random: [(isConstant: Bool, category: String)]
    let sigma: Double
    var correlation: Double?
    /// Random effects of groups, with exact integration, instead of random parameters.
    var hasGroups = false
    /// The multinomial probit: each category gets a normal error with variance 1/2, and the largest sum is chosen.
    var isProbit = false
    static let b = ["B": [0.3, 0.6, 0.5], "C": [-0.2, -0.5, 0.3]]

    var truth: [(name: String, value: Double)] {
        ["B", "C"].flatMap { c in zip(["constant", "row variable", "unit yes/no"], Self.b[c]!).map { ("\(c) \($0)", $1) } }
            + random.map { ("sigma \($0.category) \($0.isConstant ? "con" : "row")", sigma) } + (correlation.map { [("correlation", $0)] } ?? [])
    }

    func fit(seed: UInt64) throws -> FittedModel {
        var numbers = SeededGenerator(state: seed), columns: [[Cell]] = [[], [], [], []]
        for unit in 0..<units {
            let first = numbers.normal(), rho = correlation ?? 0, v = [first, rho * first + (1 - rho * rho).squareRoot() * numbers.normal()] + (random.count > 2 ? [numbers.normal()] : [])
            for _ in 0..<Int.random(in: sizes, using: &numbers) {
                let x = [1, numbers.normal(), unit % 2 == 0 ? 1 : 0]
                let index = [0] + ["B", "C"].map { c in
                    zip(Self.b[c]!, x).reduce(0) { $0 + $1.0 * $1.1 }
                        + random.enumerated().reduce(0) { $0 + ($1.element.category == c ? sigma * v[$1.offset] * ($1.element.isConstant ? 1 : x[1]) : 0) }
                }
                let choice: Int
                if isProbit {
                    let sums = index.map { $0 + 0.5.squareRoot() * numbers.normal() }
                    choice = sums.firstIndex(of: sums.max()!)!
                } else {
                    let weights = index.map(exp), u = numbers.uniform() * weights.reduce(0, +)
                    choice = u < 1 ? 0 : u < 1 + weights[1] ? 1 : 2
                }
                let row: [Cell] = [.text(["A", "B", "C"][choice]), .number(x[1]), .text(x[2] == 1 ? "Yes" : "No"), .text("g\(unit)")]
                for (k, cell) in row.enumerated() { columns[k].append(cell) }
            }
        }
        var spec = ModelSpecification(family: isProbit ? .multinomialProbit : .multinomial, outcome: 0, baseOutcome: "A", predictors: [.init(column: 1), .init(column: 2, reference: "No")])
        spec.effects = .randomParameters
        spec.panel = sizes.upperBound > 1 ? 3 : nil
        spec.randomCategoryCoefficients = Dictionary(uniqueKeysWithValues: random.map { (.init(variable: $0.isConstant ? nil : 1, category: $0.category), .normal) })
        spec.correlatesRandomParameters = correlation != nil
        spec.skipsVariableTests = true
        if hasGroups {
            (spec.effects, spec.group, spec.panel, spec.randomCategoryCoefficients) = (.mixed, 3, nil, [:])
            spec.randomCategoryEffects = Set(random.map { .init(variable: $0.isConstant ? nil : 1, category: $0.category) })
            spec.correlatesRandomEffects = correlation != nil
        }
        return try FittedModel(spec, columns: zip(["y", "x", "z", "g"], columns).enumerated().map { DataColumn(id: $0, name: $1.0, cells: $1.1) })
    }

    func run(_ repetitions: Int, seed: UInt64) {
        let results = Parallel.map(repetitions, cost: 1_000_000) { r in Result { try fit(seed: seed &* 1_000_003 &+ UInt64(r)) } }
        let fits = results.compactMap { try? $0.get() }
        var refused: [String: Int] = [:]
        for case .failure(let error) in results { refused[String("\(error)".prefix { $0 != "(" }), default: 0] += 1 }
        print("\n\(name): \(units) units of \(sizes.lowerBound) to \(sizes.upperBound) rows, true sigma \(sigma)")
        print("  \(repetitions) data sets: \(fits.count) fitted\(refused.sorted { $0.key < $1.key }.map { ", \($0.value) \($0.key)" }.joined())")
        func share(_ holds: (FittedModel) -> Bool) -> String { text(100 * Double(fits.count(where: holds)) / Double(repetitions), 1) + "%" }
        print("  no random coefficients rejected at 5%: \(share { $0.extraTest!.pValue < 0.05 }) of all data sets")
        if correlation != nil { print("  independence rejected at 5%: \(share { ($0.correlationTest?.pValue ?? 1) < 0.05 })") }
        let warned = fits.count { $0.warnings.contains { if case .fewDraws = $0 { true } else { $0 == .severalPeaks } } }
        print("  warned of too few draws or several solutions: \(warned); without standard errors: \(fits.count { $0.coefficients[0].standardError.isNaN })")
        if sigma > 0 { printTable(truth, fits.filter { !$0.coefficients[0].standardError.isNaN }) }
    }
}

/// Two numbers, a number with a category and two categories, all in one model. The last product has no effect, so its test should be
/// significant in 5% of the data sets.
struct InteractionStudy {
    let family: ModelFamily, rows: Int
    private let error = 1.0, alpha = 0.5
    private struct Row { var v, w, g, h: Double }
    private var b: [Double] { family.isCount ? [0.3, 0.3, -0.2, 0.3, 0.2, 0.2, -0.25, 0] : [-0.2, 0.5, -0.3, 0.5, 0.3, 0.3, -0.5, 0] }

    private func mean(_ r: Row) -> Double {
        let index = b[0] + b[1] * r.v + b[2] * r.w + b[3] * r.g + b[4] * r.h + b[5] * r.v * r.w + b[6] * r.v * r.g + b[7] * r.g * r.h
        return switch family {
        case .logit: 1 / (1 + exp(-index))
        case .probit: Distributions.normalCDF(index)
        case .linear: index
        default: exp(index)
        }
    }

    func run(_ repetitions: Int) {
        var random = SeededGenerator(state: UInt64(rows) * 31 + UInt64(family.rawValue.count))
        let data = (0..<rows).map { _ in Row(v: random.normal(), w: random.uniform() * 2, g: random.uniform() < 0.5 ? 1 : 0, h: random.uniform() < 0.4 ? 1 : 0) }
        func average(_ change: (Row) -> Row) -> Double { data.reduce(0) { $0 + mean(change($1)) } / Double(rows) }
        // The true averages for these rows, by differences.
        let s = 1e-3
        func slope(_ g: Double?) -> Double {
            (average { var r = $0; r.v += s; r.g = g ?? r.g; return r } - average { var r = $0; r.v -= s; r.g = g ?? r.g; return r }) / (2 * s)
        }
        func corner(_ a: Double, _ c: Double) -> Double { average { var r = $0; r.v += a * s; r.w += c * s; return r } }
        func state(_ g: Double, _ h: Double) -> Double { average { var r = $0; r.g = g; r.h = h; return r } }
        let truth = [("v", slope(nil)), ("v × w", (corner(1, 1) - corner(1, -1) - corner(-1, 1) + corner(-1, -1)) / (4 * s * s)),
                     ("v × g", slope(1) - slope(0)), ("g × h", state(1, 1) - state(0, 1) - state(1, 0) + state(0, 0))]
        let seeds = (0..<repetitions).map { _ in random.next() }
        func column(_ id: Int, _ name: String, _ values: [Double]) -> DataColumn {
            var c = DataColumn(id: id, name: name, cells: values.map(Cell.number))
            c.setKind(.numeric)
            return c
        }
        func label(_ id: Int, _ name: String, _ values: [Double]) -> DataColumn { DataColumn(id: id, name: name, cells: values.map { .text($0 == 1 ? "Yes" : "No") }) }
        let inputs = [column(1, "v", data.map(\.v)), column(2, "w", data.map(\.w)), label(3, "g", data.map(\.g)), label(4, "h", data.map(\.h))]
        let fits = Parallel.map(repetitions, cost: 100_000) { k -> FittedModel? in
            var random = SeededGenerator(state: seeds[k])
            func poisson(_ mean: Double) -> Double {
                var product = random.uniform(), count = 0.0, left = exp(-mean)
                while product > left { product *= random.uniform(); count += 1; if left == 0 { left = .leastNormalMagnitude } }
                return count
            }
            let y = data.map { r -> Double in
                let m = mean(r)
                switch family {
                case .linear: return m + error * random.normal()
                case .poisson: return poisson(m)
                case .negativeBinomial:
                    // With alpha = 1/2 the gamma distribution is a sum of two exponentials.
                    return poisson(m * alpha * -(log(random.uniform()) + log(random.uniform())))
                default: return random.uniform() < m ? 1 : 0
                }
            }
            var spec = ModelSpecification(family: family, outcome: 0, event: "Yes", predictors: [.init(column: 1), .init(column: 2), .init(column: 3, reference: "No"), .init(column: 4, reference: "No")])
            spec.interactions = [.init(1, 2), .init(1, 3), .init(3, 4)]
            return try? FittedModel(spec, columns: [family.isBinary ? label(0, "y", y) : column(0, "y", y)] + inputs)
        }.compactMap(\.self)
        print("\(family.rawValue), \(rows) rows, \(fits.count) of \(repetitions) fitted")
        print("  average effect       true   mean est.   spread   mean se   95% covers")
        for (name, value) in truth {
            let e = fits.map { f in f.marginalEffects.first { $0.variable == name }! }, n = Double(e.count), mean = e.reduce(0) { $0 + $1.value } / n
            let spread = (e.reduce(0) { $0 + ($1.value - mean) * ($1.value - mean) } / (n - 1)).squareRoot()
            let covered = 100 * Double(e.count { $0.lower <= value && value <= $0.upper }) / n
            print("  " + name.padding(toLength: 15, withPad: " ", startingAt: 0) + zip([text(value, 4), text(mean, 4), text(spread, 4), text(e.reduce(0) { $0 + $1.standardError } / n, 4), text(covered, 1) + "%"], [10, 12, 9, 10, 13])
                .map { String(repeating: " ", count: max(0, $1 - $0.count)) + $0 }.joined())
        }
        let wrong = fits.count { f in f.diagnostics.first { $0.name == "g × h" }!.test.pValue < 0.05 }
        print("  the test of g × h, which is 0, is significant in \(text(100 * Double(wrong) / Double(fits.count), 1))%\n")
    }
}

/// How well 95% limits with clustered errors work, by the number of clusters and of those with the intervention. Docs/Maths.md, section 32.
struct ClusterStudy {
    let family: ModelFamily, clusters: Int, treated: Int
    /// Rows for each cluster, half of them before and half after.
    private let size = 10, effect = 0.3

    func run(_ repetitions: Int) {
        var random = SeededGenerator(state: UInt64(clusters) * 101 + UInt64(treated) * 7 + UInt64(family.rawValue.count))
        let seeds = (0..<repetitions).map { _ in random.next() }, n = clusters * size
        func label(_ id: Int, _ name: String, _ value: (Int) -> Bool) -> DataColumn { DataColumn(id: id, name: name, cells: (0..<n).map { .text(value($0) ? "Yes" : "No") }) }
        func number(_ id: Int, _ name: String, _ values: [Double]) -> DataColumn {
            var c = DataColumn(id: id, name: name, cells: values.map(Cell.number))
            c.setKind(.numeric)
            return c
        }
        let inputs = [label(1, "treated") { $0 / size < treated }, label(2, "after") { $0 % size >= size / 2 }, number(3, "cluster", (0..<n).map { Double($0 / size) })]
        // Limits with and without the clusters, for the extra change of the treated.
        let limits = Parallel.map(repetitions, cost: 100_000) { k -> [(Estimate, Bool)] in
            var random = SeededGenerator(state: seeds[k])
            let level = (0..<clusters).map { _ in 0.3 * random.normal() }, change = (0..<clusters).map { _ in 0.3 * random.normal() }
            let y = (0..<n).map { i -> Double in
                let g = i / size, after = i % size >= size / 2
                let index = 0.5 + level[g] + (after ? 0.1 + change[g] + (g < treated ? effect : 0) : 0)
                if family == .linear { return index + 0.5 * random.normal() }
                var product = random.uniform(), count = 0.0
                while product > exp(-exp(index)) { product *= random.uniform(); count += 1 }
                return count
            }
            var spec = ModelSpecification(family: family, outcome: 0, predictors: [.init(column: 1, reference: "No"), .init(column: 2, reference: "No")])
            spec.interactions = [.init(1, 2)]
            return [nil, 3].compactMap { cluster in
                spec.cluster = cluster
                return (try? FittedModel(spec, columns: [number(0, "y", y)] + inputs)).map { ($0.coefficients.last!, cluster != nil) }
            }
        }.flatMap(\.self)
        func covered(_ isClustered: Bool) -> String {
            let own = limits.filter { $0.1 == isClustered }.map(\.0)
            return text(100 * Double(own.count { $0.lower <= effect && effect <= $0.upper }) / Double(own.count), 1) + "% of \(own.count)"
        }
        print("\(family.rawValue), \(clusters) clusters, \(treated) treated: covers \(covered(true)), and \(covered(false)) without clusters")
    }
}

/// How often 95% limits of an interrupted time series hold the true effect, by the kind of errors. Docs/Maths.md, section 33.
struct InterruptedStudy {
    let before: Int, after: Int, rho: Double

    func run(_ repetitions: Int) {
        var random = SeededGenerator(state: UInt64(before * 1000 + after) + UInt64(rho * 100))
        let seeds = (0..<repetitions).map { _ in random.next() }, n = before + after, level = -2.0, slope = -0.1
        func column(_ id: Int, _ name: String, _ values: [Double]) -> DataColumn {
            var c = DataColumn(id: id, name: name, cells: values.map(Cell.number))
            c.setKind(.numeric)
            return c
        }
        let time = column(1, "t", (0..<n).map(Double.init)), last = level + slope * Double(after - 1)
        let held = Parallel.map(repetitions, cost: 1_000_000) { k -> [[Bool]?] in
            var random = SeededGenerator(state: seeds[k]), e = random.normal() / (1 - rho * rho).squareRoot()
            let y = (0..<n).map { t -> Double in
                if t > 0 { e = rho * e + random.normal() }
                return 20 + 0.1 * Double(t) + (t >= before ? level + slope * Double(t - before) : 0) + e
            }
            return InterventionForm.Errors.allCases.map { errors in
                var form = InterventionForm(start: Double(before))
                form.errors = errors
                guard let fit = try? SeriesFit.fit(SeriesSpecification(data: SeriesChoice(value: 0, time: 1), model: .interrupted(form)), columns: [column(0, "y", y), time]) else { return nil }
                let effects = fit.estimates.filter { $0.part == .effect }.dropFirst()
                return zip([effects.first!, effects.last!], [level, last]).map { $0.lower! <= $1 && $1 <= $0.upper! }
            }
        }
        print("\(before) + \(after) values, ρ = \(rho): share of limits that hold the change in level / the effect at the last time")
        for (i, errors) in InterventionForm.Errors.allCases.enumerated() {
            let own = held.compactMap { $0[i] }
            func share(_ j: Int) -> String { text(100 * Double(own.count { $0[j] }) / Double(own.count), 1) }
            print("  " + errors.rawValue.padding(toLength: 13, withPad: " ", startingAt: 0) + "\(share(0)) / \(share(1))   (\(own.count) of \(repetitions) fitted)")
        }
    }
}

/// Limits of a difference-in-differences, and how often it says that the groups differed before when they did not. Docs/Maths.md, section 34.
struct BeforeAfterStudy {
    let units: Int, treated: Int, before: Int
    /// How much more the treated units rise in each period, without any intervention.
    var drift = 0.0

    func run(_ family: ModelFamily, _ repetitions: Int) {
        let after = 3, periods = before + after, n = units * periods, effect = family == .linear ? -0.5 : -0.3, drift = drift * (family == .linear ? 1 : 0.5), (units, treated, before) = (units, treated, before)
        var random = SeededGenerator(state: UInt64(units * 1000 + treated * 10 + before))
        let seeds = (0..<repetitions).map { _ in random.next() }
        func column(_ id: Int, _ name: String, _ kind: ColumnKind, _ cell: (Int) -> Cell) -> DataColumn {
            var c = DataColumn(id: id, name: name, cells: (0..<n).map(cell))
            c.setKind(kind)
            return c
        }
        let fixed = [column(1, "group", .binary) { .text($0 / periods < treated ? "yes" : "no") }, column(2, "time", .numeric) { .number(Double($0 % periods)) }, column(3, "unit", .categorical) { .text("u\($0 / periods)") }]
        var spec = ModelSpecification(family: family, outcome: 0, predictors: [])
        var form = BeforeAfterForm(group: 1, treated: "yes", time: 2)
        (form.start, form.unit) = (Double(before), 3)
        (spec.beforeAfter, spec.cluster, spec.skipsVariableTests) = (form, 3, true)
        let all = Parallel.map(repetitions, cost: 1_000_000) { k -> (value: Double, holds: Bool, gap: Double?, trend: Double?)? in
            var random = SeededGenerator(state: seeds[k]), y: [Double] = []
            let shocks = (0..<periods).map { _ in 0.3 * random.normal() }
            for unit in 0..<units {
                let level = 0.5 * random.normal(), isTreated = unit < treated
                var e = random.normal()
                for t in 0..<periods {
                    if t > 0 { e = 0.5 * e + 0.75.squareRoot() * random.normal() }
                    let index = level + shocks[t] + (isTreated ? 0.3 + drift * Double(t) + (t >= before ? effect : 0) : 0)
                    y.append(family == .linear ? index + e : random.events(exp(1 + index + 0.3 * e)))
                }
            }
            guard let r = try? FittedModel(spec, columns: [column(0, "y", .numeric) { .number(y[$0]) }] + fixed).beforeAfter else { return nil }
            return (r.coefficient.value, r.coefficient.lower <= effect && effect <= r.coefficient.upper, r.gapTest?.pValue, r.gapTrend?.pValue)
        }.compactMap { $0 }
        func share(_ count: Int, _ total: Int) -> String { total == 0 ? "–" : text(100 * Double(count) / Double(total), 1) }
        let gaps = all.compactMap { $0.gap }
        let trends = all.compactMap { $0.trend }
        let holding = all.count { $0.holds }
        print("\(family.rawValue), \(units) units, \(treated) with it, \(before) periods before\(drift == 0 ? "" : ", drift \(drift)"): mean \(text(all.reduce(0) { $0 + $1.value } / Double(all.count), 3)) (true \(effect)), "
            + "limits hold it \(share(holding, all.count)), p < 0.05 for the gaps \(share(gaps.count { $0 < 0.05 }, gaps.count)), for their trend \(share(trends.count { $0 < 0.05 }, trends.count)) (\(all.count) fitted)")
    }
}

struct Scenario {
    let name: String, family: ModelFamily, groups: Int, sizes: ClosedRange<Int>, sigma: Double
    /// With a random slope of the row variable: its standard deviation, and its correlation with the intercept.
    var slope: (sigma: Double, correlation: Double)?
    /// Of the constant, a variable of the row, and a yes or no that belongs to the group.
    var b: [Double] { family.isBinary ? [-0.4, 0.7, 0.5] : family.isCount ? [0.4, 0.4, 0.5] : family.isOrdered ? [0, 0.7, 0.5] : [2, 0.4, 0.5] }
    /// α of the negative binomial and p of the durations.
    var shape: Double { family == .negativeBinomial ? 0.6 : family == .negativeBinomialLindley ? 0.5 : family == .exponential ? 1 : 1.5 }
    /// Random parameters instead of random effects: the groups are then a panel, or single rows without a panel variable.
    var distributions: (constant: CoefficientDistribution?, row: CoefficientDistribution?)?
    /// Random parameters that are correlated with each other.
    var isCorrelated = false
    /// The number of draws, or nil to fit the same model with exact integration.
    var draws: Int? = 500, kind = DrawKind.halton
    /// The standard deviation of the error of linear regression.
    var error = 1.0
    static let cuts = [-1.0, 0.3, 1.5]

    /// The true value of each parameter in the order of the output.
    var truth: [(name: String, value: Double)] {
        let own: [(String, Double)] = switch family {
        case .negativeBinomial, .negativeBinomialLindley: [("alpha", shape)]
        case .weibull: [("shape p", shape)]
        case .linear: [("error", error)]
        case .logNormal, .logLogistic: [("scale 1/p", 1 / shape)]
        case .orderedLogit, .orderedProbit: Self.cuts.enumerated().map { ("cut-point \($0 + 1)", $1) }
        default: []
        }
        var all: [(String, Double)] = []
        if !family.isOrdered && family != .cox { all.append(("constant", b[0])) }
        all.append(("row variable", b[1]))
        all.append(("group yes/no", b[2]))
        all += own
        if distributions == nil || distributions!.constant != nil { all.append(("sigma", sigma)) }
        if let slope {
            all.append(("slope sigma", slope.sigma))
            if distributions == nil || isCorrelated { all.append(("correlation", slope.correlation)) }
        }
        if family == .mixed { all.append(("error", 1 / shape)) }
        return all
    }

    /// A Poisson count by multiplying uniforms, in pieces that keep the product in range.
    private func poisson(_ mean: Double, _ random: inout SeededGenerator) -> Double {
        var left = mean, count = 0.0
        while left > 0 {
            let part = min(left, 100), limit = exp(-part)
            var product = random.uniform()
            while product > limit { count += 1; product *= random.uniform() }
            left -= part
        }
        return count
    }

    /// A gamma variate with mean 1 and variance `spread` (Marsaglia & Tsang, 2000).
    private func gamma(_ spread: Double, _ random: inout SeededGenerator) -> Double {
        let a = 1 / spread, d = a + 1 - 1.0 / 3, c = 1 / (9 * d).squareRoot()
        while true {
            let z = random.normal(), v = pow(1 + c * z, 3)
            guard v > 0, log(random.uniform()) < 0.5 * z * z + d - d * v + d * log(v) else { continue }
            // Drawn for a + 1, then brought back to a.
            return d * v * pow(random.uniform(), spread) * spread
        }
    }

    /// The outcome of one row, and whether it was observed to its end.
    private func outcome(_ index: Double, _ random: inout SeededGenerator) -> (Cell, Bool) {
        func logistic() -> Double { let u = random.uniform(); return log(u / (1 - u)) }
        switch family {
        case .mixed: return (.number(index + random.normal() / shape), true)
        case .linear: return (.number(index + error * random.normal()), true)
        case .logit: return (.text(random.uniform() < 1 / (1 + exp(-index)) ? "Yes" : "No"), true)
        case .probit: return (.text(random.uniform() < Distributions.normalCDF(index) ? "Yes" : "No"), true)
        case .poisson: return (.number(poisson(exp(index), &random)), true)
        case .negativeBinomial: return (.number(poisson(exp(index) * gamma(shape, &random), &random)), true)
        case .negativeBinomialLindley:
            // Lindley with mean 1, so θ is the square root of 2.
            let theta = 2.0.squareRoot()
            var factor = -log(random.uniform()) / theta
            if random.uniform() > theta / (1 + theta) { factor -= log(random.uniform()) / theta }
            return (.number(poisson(exp(index) * factor * gamma(shape, &random), &random)), true)
        case .poissonLindley:
            // Lindley: exponential with chance θ/(1 + θ), otherwise gamma of shape 2.
            let m = exp(index), theta = (1 - m + ((m - 1) * (m - 1) + 8 * m).squareRoot()) / (2 * m)
            var rate = -log(random.uniform()) / theta
            if random.uniform() > theta / (1 + theta) { rate -= log(random.uniform()) / theta }
            return (.number(poisson(rate, &random)), true)
        case .cox:
            // The hazard is that of an exponential duration times exp(index), and about a fifth of the rows are censored.
            let time = log(-log(random.uniform())) - index, limit = 0.7 * random.uniform() - b[0]
            return (.number(exp(min(time, limit))), time <= limit)
        case .orderedLogit, .orderedProbit:
            let latent = index + (family == .orderedLogit ? logistic() : random.normal())
            return (.text("L\(Self.cuts.count { latent > $0 })"), true)
        default:
            let w = family == .logNormal ? random.normal() : family == .logLogistic ? logistic() : log(-log(random.uniform()))
            let time = index + w / shape, limit = 2 + 1.5 * random.uniform() + 0.8
            return (.number(exp(min(time, limit))), time <= limit)
        }
    }

    /// One simulated data set.
    func fit(seed: UInt64) throws -> FittedModel {
        var random = SeededGenerator(state: seed)
        var y: [Cell] = [], x: [Cell] = [], z: [Cell] = [], g: [Cell] = [], ended: [Cell] = []
        for group in 0..<groups {
            let v = random.normal(), effect = sigma * v, marked = group % 2 == 0
            let tilt = slope.map { $0.sigma * ($0.correlation * v + (1 - $0.correlation * $0.correlation).squareRoot() * random.normal()) } ?? 0
            for _ in 0..<Int.random(in: sizes, using: &random) {
                let value = random.normal(), index = b[0] + (b[1] + tilt) * value + (marked ? b[2] : 0) + effect
                let (result, isOver) = outcome(index, &random)
                y.append(result)
                ended.append(.text(isOver ? "Yes" : "No"))
                x.append(.number(value))
                z.append(.text(marked ? "Yes" : "No"))
                g.append(.text("g\(group)"))
            }
        }
        var spec = ModelSpecification(family: family, outcome: 0, event: "Yes", order: (0...3).map { "L\($0)" },
                                      status: ended.contains(.text("No")) ? 4 : nil, group: 3,
                                      predictors: [.init(column: 1), .init(column: 2, reference: "No")])
        if family != .mixed { spec.effects = .mixed }
        if slope != nil { spec.randomSlopes = [1] }
        if let distributions {
            spec.effects = .randomParameters
            spec.group = nil
            spec.panel = sizes.upperBound > 1 ? 3 : nil
            spec.randomConstant = distributions.constant
            spec.randomCoefficients = [1: distributions.row!]
            spec.randomSlopes = []
            spec.correlatesRandomParameters = isCorrelated
            spec.skipsVariableTests = isCorrelated
            if let draws { (spec.draws, spec.drawKind) = (draws, kind) } else {
                (spec.effects, spec.group, spec.panel, spec.randomConstant, spec.randomCoefficients) = (.mixed, 3, nil, nil, [:])
                (spec.randomSlopes, spec.correlatesRandomEffects) = ([1], isCorrelated)
            }
        }
        return try FittedModel(spec, columns: [("y", y), ("x", x), ("z", z), ("g", g), ("ended", ended)].enumerated().map {
            DataColumn(id: $0, name: $1.0, cells: $1.1)
        })
    }

    /// Whether the draws move the results far from those of exact integration, and whether the fit warns of that.
    func compareWithExact(_ sets: Int, seed: UInt64) -> [(isFar: Bool, isWarned: Bool)] {
        func numbers(_ fit: FittedModel) -> [(value: Double, error: Double)] {
            fit.coefficients.map { ($0.value, $0.standardError) } + fit.extraParameters.map { ($0.value, $0.standardError) }
        }
        var other = self
        other.draws = nil
        return Parallel.map(sets, cost: 1_000_000) { [other] r -> (isFar: Bool, isWarned: Bool)? in
            let seed = seed &* 1_000_003 &+ UInt64(r)
            guard let fit = try? fit(seed: seed), let exact = try? other.fit(seed: seed) else { return nil }
            let isFar = zip(numbers(fit), numbers(exact)).contains { !(abs($0.value - $1.value) <= 0.5 * $1.error && $0.error >= 0.85 * $1.error) }
            return (isFar, fit.warnings.contains { if case .fewDraws = $0 { true } else { $0 == .severalPeaks } })
        }.compactMap { $0 }
    }

    func run(_ repetitions: Int, seed: UInt64) {
        let results = Parallel.map(repetitions, cost: 1_000_000) { r in Result { try fit(seed: seed &* 1_000_003 &+ UInt64(r)) } }
        let fits = results.compactMap { try? $0.get() }
        var none = 0, zero = 0, overlap = 0, endless = 0, other = 0, atLimit = 0
        for case .failure(let error) in results {
            switch error as? ModelError {
            case .noGroupVariation: none += 1
            case .randomEffectsAreZero where slope != nil: zero += 1
            case .randomParametersAreFixed: zero += 1
            case .randomParametersAreEndless: endless += 1
            case .noOverdispersionLeft: none += 1
            case .noVariationBeyondLindley, .noVariationBeyondLindleyWithinGroups, .noVariationBeyondLindleyLeft: atLimit += 1
            case .randomEffectsOverlap where slope != nil: overlap += 1
            case .randomParametersOverlap: overlap += 1
            default: other += 1; print("  failed: \(error)")
            }
        }
        print("\n\(name): \(family.rawValue), \(groups) groups of \(sizes.lowerBound) to \(sizes.upperBound) rows, true sigma \(sigma)")
        print("  \(repetitions) data sets: \(fits.count) fitted, \(none) with sigma estimated as zero, \(other) failed")
        if family == .negativeBinomialLindley { print("  \(atLimit) with alpha at its limit of zero") }
        if let slope, distributions != nil {
            print("  \(zero) with a standard deviation estimated as zero, \(endless) with one that has no finite estimate, \(fits.count { $0.coefficients[0].standardError.isNaN }) without standard errors")
            let rejected = Double(fits.count { $0.slopeTests[1]!.pValue < 0.05 }) / Double(repetitions)
            print("  slope sigma \(slope.sigma): zero rejected at 5%: \(text(100 * rejected, 1))% of all data sets")
            if isCorrelated, draws != nil {
                let rejected = Double(fits.count { ($0.correlationTest?.pValue ?? 1) < 0.05 }) / Double(repetitions)
                print("  correlation \(slope.correlation): zero rejected at 5%: \(text(100 * rejected, 1))%; \(overlap) without a correlation inside the limits, \(fits.count { $0.warnings.contains { if case .nearlyPerfect = $0 { true } else { false } } }) beyond ±0.95")
                print("  warned of too few draws or several solutions: \(fits.count { $0.warnings.contains { if case .fewDraws = $0 { true } else { $0 == .severalPeaks } } }) of \(fits.count)")
            }
            if slope.sigma == 0 { return }
        } else if let slope {
            print("  slope sigma \(slope.sigma), correlation \(slope.correlation); \(zero) with one variance estimated as zero, \(overlap) with a correlation of 1 or -1")
            let rejected = Double(fits.count { $0.slopeTests[1]!.pValue < 0.05 }) / Double(repetitions)
            print("  slope sigma = 0 rejected at 5%: \(text(100 * rejected, 1))% of all data sets")
            if slope.sigma == 0 { return }
        }
        if distributions == nil {
            let rejected = Double(fits.count { $0.extraTest!.pValue < 0.05 }) / Double(repetitions)
            print("  sigma = 0 rejected at 5%: \(text(100 * rejected, 1))%")
            guard sigma > 0 else { return }
        }
        printTable(truth, fits)
        if none > 0, distributions == nil {
            let mean = fits.reduce(0) { $0 + $1.extraParameters.last!.value } / Double(fits.count + none)
            print("  mean sigma counting the \(none) as zero: \(text(mean)), bias \(text(mean - sigma))")
        }
    }
}

/// Panels with more than five random parameters: the constant and all but the last of the row variables.
struct ManyScenario {
    let name: String, family: ModelFamily, count: Int, units: Int, rows: Int, sigma: Double
    /// The correlation of any two, with alternating signs, or nil for a model without correlations.
    var correlation: Double?
    var draws = 512

    func fit(seed: UInt64) throws -> FittedModel {
        var numbers = SeededGenerator(state: seed), columns = [[Cell]](repeating: [], count: count + 2)
        let rho = abs(correlation ?? 0)
        for unit in 0..<units {
            let shared = numbers.normal()
            let own = (0..<count).map { k in mean(k) + sigma * (sign(k) * rho.squareRoot() * shared + (1 - rho).squareRoot() * numbers.normal()) }
            for _ in 0..<rows {
                let x = (0..<count).map { _ in numbers.normal() }
                var index = own[0] + 0.3 * x[count - 1]
                for k in 1..<count { index += own[k] * x[k - 1] }
                var y = 0.0
                if family == .logit { y = numbers.uniform() < 1 / (1 + exp(-index)) ? 1 : 0 } else {
                    let limit = exp(-exp(min(index, 5)))
                    var product = numbers.uniform()
                    while product > limit { y += 1; product *= numbers.uniform() }
                }
                columns[0].append(.number(y))
                for k in 0..<count { columns[k + 1].append(.number(x[k])) }
                columns[count + 1].append(.text("g\(unit)"))
            }
        }
        if family == .logit { columns[0] = columns[0].map { $0 == .number(1) ? .text("Yes") : .text("No") } }
        var spec = ModelSpecification(family: family, outcome: 0, event: "Yes", predictors: (1...count).map { .init(column: $0) })
        spec.effects = .randomParameters
        spec.panel = count + 1
        spec.randomConstant = .normal
        spec.randomCoefficients = Dictionary(uniqueKeysWithValues: (1..<count).map { ($0, .normal) })
        spec.correlatesRandomParameters = correlation != nil
        spec.drawKind = .placed
        spec.draws = draws
        spec.skipsVariableTests = true
        spec.skipsSpreadTests = true
        return try FittedModel(spec, columns: columns.enumerated().map { i, cells in
            DataColumn(id: i, name: i == 0 ? "y" : i == count + 1 ? "g" : "x\(i)", cells: cells)
        })
    }

    private func sign(_ k: Int) -> Double { k % 2 == 0 ? 1 : -1 }
    private func mean(_ k: Int) -> Double { k == 0 ? 0.2 : family == .logit ? 0.5 * sign(k) : 0.2 * sign(k) }

    func run(_ sets: [Int], seed: UInt64) {
        let start = ContinuousClock.now, repetitions = sets.count
        let results = Parallel.map(repetitions, cost: 1_000_000) { r in Result { try fit(seed: seed &* 1_000_003 &+ UInt64(sets[r])) } }
        let fits = results.compactMap { try? $0.get() }
        var refused: [String: Int] = [:]
        for case .failure(let error) in results { refused[String("\(error)".prefix { $0 != "(" }), default: 0] += 1 }
        print("\n\(name): \(family.rawValue), \(count) random parameters\(correlation == nil ? "" : ", correlated"), \(units) units of \(rows) rows, true sigma \(sigma), \(draws) draws")
        print("  \(repetitions) data sets in \(start.duration(to: .now).components.seconds) s: \(fits.count) fitted\(refused.sorted { $0.key < $1.key }.map { ", \($0.value) \($0.key)" }.joined())")
        let lost = zip(sets, results).compactMap { set, result -> String? in if case .failure = result { "\(set)" } else { nil } }
        if !lost.isEmpty { print("  not fitted: data sets \(lost.joined(separator: ", "))") }
        guard fits.count > 1 else { return }
        func warned(_ test: (RandomParameterWarning) -> Bool) -> Int { fits.count { $0.warnings.contains(where: test) } }
        print("  warned: few draws \(warned { if case .fewDraws = $0 { true } else { false } }), several solutions \(warned { $0 == .severalPeaks }), few units \(warned { if case .fewUnits = $0 { true } else { false } }), uncertain standard errors \(warned { if case .uncertainErrors = $0 { true } else { false } }), no standard errors \(warned { if case .noStandardErrors = $0 { true } else { false } })")
        // Every parameter with its true value, in three groups.
        var groups: [(name: String, sets: [[(error: Double, se: Double, isCovered: Bool)]])] = [("means", []), ("sigmas", []), ("correlations", [])]
        for k in 0...count {
            let truth = k == count ? 0.3 : mean(k)
            groups[0].sets.append(fits.map { let c = $0.coefficients[k]; return (c.value - truth, c.standardError, c.lower <= truth && truth <= c.upper) })
        }
        for k in fits.first?.extraParameters.indices ?? 0..<0 {
            var truth = sigma, group = 1
            if case .coefficientCorrelation(let a, let b) = fits[0].extraParameters[k].kind {
                func place(_ name: String) -> Int { Int(name.dropFirst()) ?? 0 }
                (truth, group) = (sign(place(a)) * sign(place(b)) * rho, 2)
            }
            groups[group].sets.append(fits.map { let c = $0.extraParameters[k]; return (c.value - truth, c.standardError, c.lower <= truth && truth <= c.upper) })
        }
        print("  parameters      number  mean bias  spread  median se  95% covers  lowest to highest")
        // Those whose standard errors the app warns about, against all the others.
        var flagged = (count: 0, covered: 0), others = flagged
        for (f, fit) in fits.enumerated() {
            let names = Set(fit.warnings.flatMap { if case .uncertainErrors(let names) = $0 { names } else { [String]() } })
            func add(_ isFlagged: Bool, _ isCovered: Bool) {
                if isFlagged { flagged.count += 1; flagged.covered += isCovered ? 1 : 0 } else { others.count += 1; others.covered += isCovered ? 1 : 0 }
            }
            for k in 0...count { add(names.contains(k == count ? "x\(k)" : fit.randomCoefficients[k].name), groups[0].sets[k][f].isCovered) }
            var place = [0, 0, 0]
            for extra in fit.extraParameters {
                var own: [String] = [], group = 1
                if case .coefficientDeviation(let name) = extra.kind { own = [name] }
                if case .coefficientCorrelation(let a, let b) = extra.kind { (own, group) = ([a, b], 2) }
                add(!names.isDisjoint(with: own), groups[group].sets[place[group]][f].isCovered)
                place[group] += 1
            }
        }
        for group in groups where !group.sets.isEmpty {
            let n = Double(fits.count), all = group.sets.map { set in
                let bias = set.reduce(0) { $0 + $1.error } / n
                return (bias: abs(bias), spread: (set.reduce(0) { $0 + pow($1.error - bias, 2) } / (n - 1)).squareRoot(),
                        se: set.map(\.se).sorted { $1.isNaN || $0 < $1 }[set.count / 2], covered: 100 * Double(set.count(where: \.isCovered)) / n)
            }
            func average(_ v: [Double]) -> Double { v.reduce(0, +) / Double(v.count) }
            print("  \(group.name.padding(toLength: 16, withPad: " ", startingAt: 0))\(all.count)       \(text(average(all.map(\.bias))))     \(text(average(all.map(\.spread))))    \(text(average(all.map(\.se))))      \(text(average(all.map(\.covered)), 1))%       \(text(all.map(\.covered).min()!, 0)) to \(text(all.map(\.covered).max()!, 0))")
        }
        for (name, part) in [("warned", flagged), ("others", others)] where part.count > 0 {
            print("  standard errors \(name): \(part.count) intervals, \(text(100 * Double(part.covered) / Double(part.count), 1))% cover the truth")
        }
    }
    private var rho: Double { abs(correlation ?? 0) }
}

/// Zero-inflated counts of groups, with a variable of the row, a yes or no of the group, and one more variable for the extra zeros.
struct InflatedScenario {
    let name: String, family: ModelFamily, groups: Int, sizes: ClosedRange<Int>
    /// The true standard deviations, and which of the two are fitted.
    let sigma: (count: Double, zeros: Double)
    var fitted = (count: true, zeros: true)
    /// Standard deviations of the slopes of the row variable and of the variable of the extra zeros. Zero without one.
    var slope = (count: 0.0, zeros: 0.0)
    /// Slopes that are fitted although they do not differ.
    var fitsEqualSlopes = (count: false, zeros: false)
    /// With draws, the units are a panel with independent random parameters instead of groups with correlated random effects.
    var draws: (kind: DrawKind, count: Int)?
    static let correlation = 0.4
    private var hasSlope: (count: Bool, zeros: Bool) { (slope.count > 0 || fitsEqualSlopes.count, slope.zeros > 0 || fitsEqualSlopes.zeros) }
    static let b = [1, 0.4, 0.3], g = [-0.6, 0.5], alpha = 0.5

    var truth: [(name: String, value: Double)] {
        [("constant", Self.b[0]), ("row variable", Self.b[1]), ("group yes/no", Self.b[2]), ("zeros constant", Self.g[0]), ("zeros variable", Self.g[1])]
            + (family == .zeroInflatedNegativeBinomial ? [("alpha", Self.alpha)] : [])
            + (fitted.count ? [("sigma counts", sigma.count)] : []) + (hasSlope.count ? [("slope counts", slope.count)] : [])
            + (fitted.zeros ? [("sigma zeros", sigma.zeros)] : []) + (hasSlope.zeros ? [("slope zeros", slope.zeros)] : [])
            + (fitted.count && hasSlope.count && draws == nil ? [("cor counts", Self.correlation)] : [])
            + (fitted.zeros && hasSlope.zeros ? [("cor zeros", Self.correlation)] : [])
    }

    func fit(seed: UInt64) throws -> FittedModel {
        var numbers = SeededGenerator(state: seed), columns: [[Cell]] = [[], [], [], [], []]
        for group in 0..<groups {
            let one = numbers.normal(), two = numbers.normal(), more = sigma.count * one, often = sigma.zeros * two, marked = group % 2 == 0
            func along(_ size: Double, _ first: Double) -> Double {
                let shared = draws == nil ? Self.correlation : 0
                return size == 0 ? 0 : size * (shared * first + (1 - shared * shared).squareRoot() * numbers.normal())
            }
            let steeper = along(slope.count, one), sharper = along(slope.zeros, two)
            for _ in 0..<Int.random(in: sizes, using: &numbers) {
                let x = numbers.normal(), w = numbers.normal()
                var mean = exp(Self.b[0] + (Self.b[1] + steeper) * x + (marked ? Self.b[2] : 0) + more)
                // A gamma variate with shape 1/α = 2 and mean 1.
                if family == .zeroInflatedNegativeBinomial { mean *= -log(numbers.uniform() * numbers.uniform()) * Self.alpha }
                var count = 0.0, time = -log(numbers.uniform())
                while time < mean { count += 1; time -= log(numbers.uniform()) }
                if numbers.uniform() < 1 / (1 + exp(-(Self.g[0] + (Self.g[1] + sharper) * w + often))) { count = 0 }
                let row: [Cell] = [.number(count), .number(x), .text(marked ? "Yes" : "No"), .number(w), .text("g\(group)")]
                for (k, cell) in row.enumerated() { columns[k].append(cell) }
            }
        }
        var spec = ModelSpecification(family: family, outcome: 0, group: 4, predictors: [.init(column: 1), .init(column: 2, reference: "No")], secondPredictors: [.init(column: 3)])
        if let draws {
            (spec.effects, spec.group, spec.panel, spec.drawKind, spec.draws) = (.randomParameters, nil, 4, draws.kind, draws.count)
            spec.randomConstant = fitted.count ? .normal : nil
            if hasSlope.count { spec.randomCoefficients = [1: .normal] }
        } else {
            spec.effects = .mixed
            spec.hasRandomIntercept = fitted.count
            spec.hasRandomZeroIntercept = fitted.zeros
            if hasSlope.count { spec.randomSlopes = [1] }
            if hasSlope.zeros { spec.randomZeroSlopes = [3] }
        }
        spec.skipsVariableTests = true
        return try FittedModel(spec, columns: zip(["y", "x", "z", "w", "g"], columns).enumerated().map { DataColumn(id: $0, name: $1.0, cells: $1.1) })
    }

    func run(_ repetitions: Int, seed: UInt64) {
        let start = ContinuousClock.now
        let results = Parallel.map(repetitions, cost: 1_000_000) { r in Result { try fit(seed: seed &* 1_000_003 &+ UInt64(r)) } }
        let fits = results.compactMap { try? $0.get() }
        var refused: [String: Int] = [:]
        for case .failure(let error) in results { refused[String("\(error)".prefix { $0 != "(" }), default: 0] += 1 }
        print("\n\(name): \(family.rawValue), \(groups) groups of \(sizes.lowerBound) to \(sizes.upperBound) rows, true sigma \(sigma.count) for the counts and \(sigma.zeros) for the extra zeros")
        print("  \(repetitions) data sets in \(start.duration(to: .now).components.seconds) s: \(fits.count) fitted\(refused.sorted { $0.key < $1.key }.map { ", \($0.value) \($0.key)" }.joined())")
        func share(_ test: (FittedModel) -> SignificanceTest?) -> String { text(100 * Double(fits.count { (test($0)?.pValue ?? 1) < 0.05 }) / Double(repetitions), 1) + "%" }
        if hasSlope.count { print("  true sigma of the slope of the counts \(slope.count); equal slopes rejected: \(share { $0.slopeTests[1] })") }
        if hasSlope.zeros { print("  true sigma of the slope of the extra zeros \(slope.zeros); equal slopes rejected: \(share { $0.zeroSlopeTests[3] })") }
        print("  no random effects rejected at 5%: \(share { $0.extraTest }) of all data sets")
        // A part with a slope has no separate test of its intercept.
        if fitted.count, fitted.zeros, !hasSlope.count { print("  zero rejected for the counts: \(share { $0.interceptTests[.groupDeviation] })") }
        if fitted.count, fitted.zeros, !hasSlope.zeros { print("  zero rejected for the extra zeros: \(share { $0.interceptTests[.extraZeroDeviation] })") }
        print("  warned of several solutions: \(fits.count { $0.warnings.contains(.severalMaxima) }); without standard errors: \(fits.count { $0.coefficients[0].standardError.isNaN })")
        if draws != nil { print("  warned of too few draws: \(fits.count { $0.warnings.contains { if case .fewDraws = $0 { true } else { false } } })") }
        guard fits.count > 1, !fitsEqualSlopes.count, !fitsEqualSlopes.zeros, sigma.count > 0 || !fitted.count, sigma.zeros > 0 || !fitted.zeros else { return }
        let names = truth.map(\.name), split = 3
        // The table takes the coefficients in one list, so those of the extra zeros are shown on their own.
        func rows(_ range: Range<Int>, _ value: (FittedModel, Int) -> (value: Double, se: Double, lower: Double, upper: Double)) {
            for k in range {
                let truth = truth[k].value, e = fits.map { value($0, k) }.filter { !$0.se.isNaN }, n = Double(e.count), mean = e.reduce(0) { $0 + $1.value } / n
                let spread = (e.reduce(0) { $0 + ($1.value - mean) * ($1.value - mean) } / (n - 1)).squareRoot(), covered = 100 * Double(e.count { $0.lower <= truth && truth <= $0.upper }) / n
                let cells = [text(truth), text(mean), text(mean - truth), text(spread), text(e.reduce(0) { $0 + $1.se } / n), text(covered, 1) + "%"]
                print("  " + names[k].padding(toLength: 14, withPad: " ", startingAt: 0) + zip(cells, [6, 11, 8, 8, 9, 12]).map { String(repeating: " ", count: max(0, $1 - $0.count)) + $0 }.joined())
            }
        }
        print("  parameter       true   mean est.     bias   spread   mean se   95% covers")
        rows(0..<split) { let c = $0.coefficients[$1]; return (c.value, c.standardError, c.lower, c.upper) }
        rows(split..<5) { let c = $0.secondCoefficients[$1 - split]; return (c.value, c.standardError, c.lower, c.upper) }
        rows(5..<names.count) { let c = $0.extraParameters[$1 - 5]; return (c.value, c.standardError, c.lower, c.upper) }
    }
}

/// CMP counts of groups, with a variable of the row and a yes or no of the group.
struct CMPScenario {
    let name: String, groups: Int, sizes: ClosedRange<Int>, nu: Double, sigma: Double
    /// The effect of the row variable on log ν, which makes the model heterogeneous.
    var dispersionSlope: Double?
    /// The standard deviation of the row variable's effect between groups, whose correlation with the intercept is 0.4.
    var slope = 0.0
    var fitsSlope = false
    /// Random parameters instead of random effects: how the draws are made, and their number. Their effects are not correlated.
    var draws: (kind: DrawKind, count: Int)?
    static let b = [1.2, 0.4, 0.3]

    var truth: [(name: String, value: Double)] {
        let own: [(String, Double)] = dispersionSlope.map { [("log nu constant", log(nu)), ("log nu row", $0)] } ?? [("nu", nu)]
        var all: [(String, Double)] = [("constant", Self.b[0]), ("row variable", Self.b[1]), ("group yes/no", Self.b[2])]
        all += own
        if sigma > 0 { all.append(("sigma", sigma)) }
        if slope > 0 { all.append(("sigma of the slope", slope)) }
        if slope > 0 && draws == nil { all.append(("correlation", 0.4)) }
        return all
    }

    /// A CMP count with this mean: log λ by halving, then the first count whose cumulative probability passes a uniform draw.
    private func count(_ mean: Double, _ nu: Double, _ numbers: inout SeededGenerator) -> Double {
        let most = Int(mean + 20 * (mean / min(1, nu)).squareRoot() + 60)
        let logs = (0..<most).map { nu * lgamma(Double($0) + 1) }
        func chances(_ t: Double) -> [Double] {
            let heights = logs.enumerated().map { Double($0) * t - $1 }, top = heights.max()!
            let raw = heights.map { exp($0 - top) }, total = raw.reduce(0, +)
            return raw.map { $0 / total }
        }
        var low = -40.0, high = 40.0
        for _ in 0..<50 {
            let middle = (low + high) / 2
            var own = 0.0
            for (value, chance) in chances(middle).enumerated() { own += Double(value) * chance }
            if own > mean { high = middle } else { low = middle }
        }
        var left = numbers.uniform()
        for (k, chance) in chances(low).enumerated() {
            left -= chance
            if left < 0 { return Double(k) }
        }
        return Double(most)
    }

    /// `isExact` fits the model of the random parameters with exact integration.
    func fit(seed: UInt64, isExact: Bool = false) throws -> FittedModel {
        var numbers = SeededGenerator(state: seed), columns: [[Cell]] = [[], [], [], []]
        let correlation = draws == nil ? 0.4 : 0
        for group in 0..<groups {
            let first = numbers.normal(), more = sigma * first, marked = group % 2 == 0
            var own: Double = Self.b[1]
            if slope > 0 {
                let rest: Double = (1 - correlation * correlation).squareRoot()
                let second: Double = correlation * first + rest * numbers.normal()
                own += slope * second
            }
            for _ in 0..<Int.random(in: sizes, using: &numbers) {
                let x = numbers.normal(), shift: Double = marked ? Self.b[2] : 0
                let index: Double = Self.b[0] + own * x + shift + more, mean = exp(index)
                let y = count(mean, nu * exp((dispersionSlope ?? 0) * x), &numbers)
                let row: [Cell] = [.number(y), .number(x), .text(marked ? "Yes" : "No"), .text("g\(group)")]
                for (k, cell) in row.enumerated() { columns[k].append(cell) }
            }
        }
        var spec = ModelSpecification(family: dispersionSlope == nil ? .cmp : .heterogeneousCMP, outcome: 0, group: 3,
                                      predictors: [.init(column: 1), .init(column: 2, reference: "No")], secondPredictors: dispersionSlope == nil ? [] : [.init(column: 1)])
        spec.effects = .mixed
        if slope > 0 || fitsSlope { spec.randomSlopes.insert(1) }
        spec.skipsVariableTests = !fitsSlope
        if draws != nil, isExact {
            spec.correlatesRandomEffects = false
            spec.hasRandomIntercept = sigma > 0
        } else if let draws {
            spec.effects = .randomParameters
            spec.group = nil
            spec.randomSlopes = []
            spec.panel = sizes.upperBound > 1 ? 3 : nil
            if slope > 0 || fitsSlope { spec.randomCoefficients = [1: .normal] }
            spec.randomConstant = sigma > 0 ? .normal : nil
            (spec.drawKind, spec.draws) = draws
        }
        return try FittedModel(spec, columns: zip(["y", "x", "z", "g"], columns).enumerated().map { DataColumn(id: $0, name: $1.0, cells: $1.1) })
    }

    func run(_ repetitions: Int, seed: UInt64) {
        let start = ContinuousClock.now
        let results = Parallel.map(repetitions, cost: 1_000_000) { r in Result { try fit(seed: seed &* 1_000_003 &+ UInt64(r)) } }
        let fits = results.compactMap { try? $0.get() }
        var refused: [String: Int] = [:]
        for case .failure(let error) in results { refused[String("\(error)".prefix { $0 != "(" }), default: 0] += 1 }
        print("\n\(name): \(groups) groups of \(sizes.lowerBound) to \(sizes.upperBound) rows, true nu \(nu) and sigma \(sigma)")
        print("  \(repetitions) data sets in \(start.duration(to: .now).components.seconds) s: \(fits.count) fitted\(refused.sorted { $0.key < $1.key }.map { ", \($0.value) \($0.key)" }.joined())")
        func share(_ test: (FittedModel) -> SignificanceTest?) -> String { text(100 * Double(fits.count { (test($0)?.pValue ?? 1) < 0.05 }) / Double(repetitions), 1) + "%" }
        print("  equal groups rejected at 5%: \(share { $0.extraTest }) of all data sets; \(dispersionSlope == nil ? "Poisson" : "one dispersion") rejected: \(share { $0.interceptTests[.cmpDispersion] })")
        if fitsSlope { print("  equal slopes rejected at 5%: \(share { $0.slopeTests[1] }) of all data sets") }
        print("  warned of several solutions: \(fits.count { $0.warnings.contains(.severalMaxima) }); without standard errors: \(fits.count { $0.coefficients[0].standardError.isNaN })")
        if draws != nil {
            let warned = fits.count { $0.warnings.contains { if case .fewDraws = $0 { true } else { $0 == .severalPeaks } } }
            print("  warned of too few draws or several peaks: \(warned)")
            if sizes.upperBound > 1, !fitsSlope {
                let pairs = Parallel.map(repetitions, cost: 1_000_000) { r -> (gap: Double, move: Double)? in
                    guard let fit = try? results[r].get(), let exact = try? self.fit(seed: seed &* 1_000_003 &+ UInt64(r), isExact: true) else { return nil }
                    func numbers(_ fit: FittedModel) -> [(value: Double, error: Double)] {
                        (fit.coefficients + fit.secondCoefficients).map { ($0.value, $0.standardError) } + fit.extraParameters.map { ($0.value, $0.standardError) }
                    }
                    let moves: [Double] = zip(numbers(fit), numbers(exact)).map { abs($0.value - $1.value) / $1.error }
                    return (gap: fit.logLikelihood - exact.logLikelihood, move: moves.max()!)
                }.compactMap { $0 }
                let gaps: [Double] = pairs.map { abs($0.gap) }, moves: [Double] = pairs.map { $0.move }.sorted()
                var sum = 0.0
                for gap in gaps { sum += gap * gap }
                let size = (sum / Double(gaps.count)).squareRoot()
                print("  against exact integration, \(pairs.count) fits: log-likelihood, root mean square \(text(size, 4)) and largest \(text(gaps.max()!, 4)); "
                    + "largest move of an estimate in standard errors, middle \(text(moves[moves.count / 2], 4)) and largest \(text(moves.last!, 4))")
            }
        }
        guard fits.count > 1, !fitsSlope || sigma > 0 else { return }
        print("  parameter       true   mean est.     bias   spread   mean se   95% covers")
        for (k, parameter) in truth.enumerated() {
            let e = fits.map { fit -> (value: Double, se: Double, lower: Double, upper: Double) in
                let c = fit.coefficients + fit.secondCoefficients
                if k < c.count { return (c[k].value, c[k].standardError, c[k].lower, c[k].upper) }
                let s = fit.extraParameters[k - c.count]
                return (s.value, s.standardError, s.lower, s.upper)
            }
            let truth = parameter.value, n = Double(e.count), mean = e.reduce(0) { $0 + $1.value } / n
            var squares = 0.0
            for one in e { squares += (one.value - mean) * (one.value - mean) }
            let deviation: Double = (squares / (n - 1)).squareRoot()
            let covered = 100 * Double(e.count { $0.lower <= truth && truth <= $0.upper }) / n
            let cells = [text(truth), text(mean), text(mean - truth), text(deviation), text(e.reduce(0) { $0 + $1.se } / n), text(covered, 1) + "%"]
            print("  " + parameter.name.padding(toLength: 16, withPad: " ", startingAt: 0)
                + zip(cells, [6, 11, 8, 8, 9, 12]).map { String(repeating: " ", count: max(0, $1 - $0.count)) + $0 }.joined())
        }
    }
}

switch arguments.dropFirst().first {
case "distributions" where arguments.count > 2: try studyDistributions(Array(arguments.dropFirst(2)))
case "cmp":
    let repetitions = arguments.count > 2 ? Int(arguments[2])! : 500
    let scenarios = [
        CMPScenario(name: "Steady counts", groups: 50, sizes: 8...24, nu: 2, sigma: 0.5),
        CMPScenario(name: "Variable counts", groups: 50, sizes: 8...24, nu: 0.5, sigma: 0.5),
        CMPScenario(name: "Poisson within groups", groups: 50, sizes: 8...24, nu: 1, sigma: 0.5),
        CMPScenario(name: "Few groups", groups: 8, sizes: 15...45, nu: 2, sigma: 0.5),
        CMPScenario(name: "No differences", groups: 50, sizes: 8...24, nu: 2, sigma: 0),
        CMPScenario(name: "Dispersion varies", groups: 50, sizes: 8...24, nu: 1.5, sigma: 0.5, dispersionSlope: 0.3),
    ]
    let chosen = Set(arguments.dropFirst(3).compactMap { Int($0) })
    for (k, scenario) in scenarios.enumerated() where chosen.isEmpty || chosen.contains(k + 1) { scenario.run(repetitions, seed: UInt64(k + 900)) }
case "cmp-slopes":
    let repetitions = arguments.count > 2 ? Int(arguments[2])! : 200, chosen = arguments.dropFirst(3).compactMap { Int($0) }
    for (k, scenario) in [
        CMPScenario(name: "Steady counts", groups: 50, sizes: 8...24, nu: 2, sigma: 0.5, slope: 0.3),
        CMPScenario(name: "Variable counts", groups: 50, sizes: 8...24, nu: 0.5, sigma: 0.5, slope: 0.3),
        CMPScenario(name: "Few groups", groups: 12, sizes: 15...45, nu: 2, sigma: 0.5, slope: 0.3),
        CMPScenario(name: "Equal slopes", groups: 50, sizes: 8...24, nu: 2, sigma: 0.5, fitsSlope: true),
        CMPScenario(name: "Dispersion varies", groups: 50, sizes: 8...24, nu: 1.5, sigma: 0.5, dispersionSlope: 0.3, slope: 0.3),
    ].enumerated() where chosen.isEmpty || chosen.contains(k + 1) { scenario.run(repetitions, seed: UInt64(k + 950)) }
case "cmp-parameters":
    let repetitions = arguments.count > 2 ? Int(arguments[2])! : 100, chosen = arguments.dropFirst(3).compactMap { Int($0) }
    let placed = (kind: DrawKind.placed, count: 512), halton = (kind: DrawKind.halton, count: 500)
    for (k, scenario) in [
        CMPScenario(name: "Constant and number", groups: 100, sizes: 10...10, nu: 2, sigma: 0.5, slope: 0.4, draws: placed),
        CMPScenario(name: "Constant and number", groups: 100, sizes: 10...10, nu: 0.5, sigma: 0.5, slope: 0.4, draws: placed),
        CMPScenario(name: "Constant and number, Halton draws", groups: 100, sizes: 10...10, nu: 2, sigma: 0.5, slope: 0.4, draws: halton),
        CMPScenario(name: "Constant and number, few units", groups: 20, sizes: 10...10, nu: 2, sigma: 0.5, slope: 0.4, draws: placed),
        CMPScenario(name: "Equal coefficients", groups: 100, sizes: 10...10, nu: 2, sigma: 0, fitsSlope: true, draws: placed),
        CMPScenario(name: "Single rows, number", groups: 1500, sizes: 1...1, nu: 2, sigma: 0, slope: 0.4, draws: placed),
        CMPScenario(name: "Single rows, number", groups: 1500, sizes: 1...1, nu: 0.5, sigma: 0, slope: 0.4, draws: placed),
        CMPScenario(name: "Single rows, constant", groups: 1500, sizes: 1...1, nu: 2, sigma: 0.5, draws: placed),
        CMPScenario(name: "Single rows, constant", groups: 1500, sizes: 1...1, nu: 0.5, sigma: 0.5, draws: placed),
        CMPScenario(name: "Dispersion varies", groups: 100, sizes: 10...10, nu: 1.5, sigma: 0.5, dispersionSlope: 0.3, slope: 0.4, draws: placed),
    ].enumerated() where chosen.isEmpty || chosen.contains(k + 1) { scenario.run(repetitions, seed: UInt64(k + 980)) }
case "inflated":
    let repetitions = arguments.count > 2 ? Int(arguments[2])! : 200, chosen = arguments.dropFirst(3).compactMap { Int($0) }
    let zip = ModelFamily.zeroInflatedPoisson, zinb = ModelFamily.zeroInflatedNegativeBinomial
    for (k, scenario) in [
        InflatedScenario(name: "Counts differ", family: zip, groups: 50, sizes: 8...24, sigma: (0.5, 0), fitted: (true, false)),
        InflatedScenario(name: "Extra zeros differ", family: zip, groups: 50, sizes: 8...24, sigma: (0, 1), fitted: (false, true)),
        InflatedScenario(name: "Both differ", family: zip, groups: 50, sizes: 8...24, sigma: (0.5, 1)),
        InflatedScenario(name: "Both differ, few groups", family: zip, groups: 12, sizes: 15...45, sigma: (0.5, 1)),
        InflatedScenario(name: "Counts do not differ", family: zip, groups: 50, sizes: 8...24, sigma: (0, 0), fitted: (true, false)),
        InflatedScenario(name: "Extra zeros do not differ", family: zip, groups: 50, sizes: 8...24, sigma: (0, 0), fitted: (false, true)),
        InflatedScenario(name: "Counts differ", family: zinb, groups: 50, sizes: 8...24, sigma: (0.5, 0), fitted: (true, false)),
        InflatedScenario(name: "Both differ", family: zinb, groups: 50, sizes: 8...24, sigma: (0.5, 1)),
        InflatedScenario(name: "Neither differs", family: zip, groups: 50, sizes: 8...24, sigma: (0, 0)),
    ].enumerated() where chosen.isEmpty || chosen.contains(k + 1) { scenario.run(repetitions, seed: UInt64(10_000 + k)) }
case "inflated-slopes":
    let repetitions = arguments.count > 2 ? Int(arguments[2])! : 200, chosen = arguments.dropFirst(3).compactMap { Int($0) }
    let zip = ModelFamily.zeroInflatedPoisson, zinb = ModelFamily.zeroInflatedNegativeBinomial, count = (true, false), zeros = (false, true)
    for (k, scenario) in [
        InflatedScenario(name: "Count slopes", family: zip, groups: 50, sizes: 8...24, sigma: (0.5, 0), fitted: count, slope: (0.3, 0)),
        InflatedScenario(name: "Count slopes, few groups", family: zip, groups: 12, sizes: 15...45, sigma: (0.5, 0), fitted: count, slope: (0.3, 0)),
        InflatedScenario(name: "Zero slopes", family: zip, groups: 100, sizes: 8...24, sigma: (0, 1), fitted: zeros, slope: (0, 0.7)),
        InflatedScenario(name: "Zero slopes, 50 groups", family: zip, groups: 50, sizes: 8...24, sigma: (0, 1), fitted: zeros, slope: (0, 0.7)),
        InflatedScenario(name: "Equal count slopes", family: zip, groups: 50, sizes: 8...24, sigma: (0.5, 0), fitted: count, fitsEqualSlopes: (true, false)),
        InflatedScenario(name: "Count slopes", family: zinb, groups: 50, sizes: 8...24, sigma: (0.5, 0), fitted: count, slope: (0.3, 0)),
        InflatedScenario(name: "Slopes in both parts, no intercepts", family: zip, groups: 100, sizes: 8...24, sigma: (0, 0), fitted: (false, false), slope: (0.3, 0.7)),
        InflatedScenario(name: "Three effects", family: zip, groups: 50, sizes: 8...24, sigma: (0.5, 1), slope: (0.3, 0)),
        InflatedScenario(name: "Zero slopes", family: zinb, groups: 100, sizes: 8...24, sigma: (0, 1), fitted: zeros, slope: (0, 0.7)),
    ].enumerated() where chosen.isEmpty || chosen.contains(k + 1) { scenario.run(repetitions, seed: UInt64(11_000 + k)) }
case "inflated-parameters":
    let repetitions = arguments.count > 2 ? Int(arguments[2])! : 100, chosen = arguments.dropFirst(3).compactMap { Int($0) }
    let zip = ModelFamily.zeroInflatedPoisson, zinb = ModelFamily.zeroInflatedNegativeBinomial, count = (true, false), none = (false, false)
    for (k, scenario) in [
        InflatedScenario(name: "Constant and number", family: zip, groups: 100, sizes: 10...10, sigma: (0.5, 0), fitted: count, slope: (0.4, 0), draws: (.placed, 512)),
        InflatedScenario(name: "Constant and number", family: zinb, groups: 100, sizes: 10...10, sigma: (0.5, 0), fitted: count, slope: (0.4, 0), draws: (.placed, 512)),
        InflatedScenario(name: "Constant and number, Halton draws", family: zip, groups: 100, sizes: 10...10, sigma: (0.5, 0), fitted: count, slope: (0.4, 0), draws: (.halton, 500)),
        InflatedScenario(name: "Constant and number, few units", family: zip, groups: 20, sizes: 10...10, sigma: (0.5, 0), fitted: count, slope: (0.4, 0), draws: (.placed, 512)),
        InflatedScenario(name: "Equal coefficients", family: zip, groups: 100, sizes: 10...10, sigma: (0, 0), fitted: none, fitsEqualSlopes: (true, false), draws: (.placed, 512)),
    ].enumerated() where chosen.isEmpty || chosen.contains(k + 1) { scenario.run(repetitions, seed: UInt64(12_000 + k)) }
case "many":
    // Last arguments such as draws=1024 and sets=3,17 change the number of draws, and fit only these data sets.
    func option(_ name: String) -> String? { arguments.first { $0.hasPrefix(name + "=") }.map { String($0.dropFirst(name.count + 1)) } }
    let chosen = arguments.dropFirst(3).compactMap { Int($0) }
    let sets = option("sets")?.split(separator: ",").compactMap { Int($0) } ?? Array(0..<(arguments.count > 2 ? Int(arguments[2])! : 100))
    for (k, var scenario) in [
        ManyScenario(name: "Independent", family: .logit, count: 6, units: 200, rows: 10, sigma: 0.8),
        ManyScenario(name: "Independent", family: .logit, count: 10, units: 300, rows: 10, sigma: 0.8),
        ManyScenario(name: "Correlated", family: .logit, count: 6, units: 550, rows: 10, sigma: 0.8, correlation: 0.4),
        ManyScenario(name: "Correlated, few units", family: .logit, count: 6, units: 200, rows: 10, sigma: 0.8, correlation: 0.4),
        ManyScenario(name: "Independent", family: .poisson, count: 6, units: 200, rows: 10, sigma: 0.4),
        ManyScenario(name: "Independent", family: .poisson, count: 10, units: 300, rows: 10, sigma: 0.4),
        ManyScenario(name: "Correlated", family: .poisson, count: 6, units: 550, rows: 10, sigma: 0.4, correlation: 0.4),
        ManyScenario(name: "Correlated, few units", family: .poisson, count: 6, units: 200, rows: 10, sigma: 0.4, correlation: 0.4),
    ].enumerated() where chosen.isEmpty || chosen.contains(k + 1) {
        if let draws = option("draws").flatMap({ Int($0) }) { scenario.draws = draws }
        scenario.run(sets, seed: UInt64(7000 + k))
    }
case "simulate":
    let repetitions = arguments.count > 2 ? Int(arguments[2])! : 500
    let scenarios = [
        Scenario(name: "Typical", family: .logit, groups: 50, sizes: 5...35, sigma: 0.8),
        Scenario(name: "Few groups", family: .logit, groups: 8, sizes: 15...45, sigma: 0.8),
        Scenario(name: "Small groups", family: .logit, groups: 150, sizes: 2...6, sigma: 1),
        Scenario(name: "Strong differences", family: .logit, groups: 60, sizes: 10...30, sigma: 2.5),
        Scenario(name: "No differences", family: .logit, groups: 50, sizes: 5...35, sigma: 0),
        Scenario(name: "Typical", family: .probit, groups: 50, sizes: 5...35, sigma: 0.5),
        Scenario(name: "Few groups", family: .probit, groups: 8, sizes: 15...45, sigma: 0.5),
        Scenario(name: "Strong differences", family: .probit, groups: 60, sizes: 10...30, sigma: 1.5),
        Scenario(name: "No differences", family: .probit, groups: 50, sizes: 5...35, sigma: 0),
    ]
    // The other models, each with many groups, few groups and none that differ.
    let others: [ModelFamily] = [.poisson, .negativeBinomial, .poissonLindley, .orderedLogit, .orderedProbit, .exponential, .weibull, .logNormal, .logLogistic]
    let more = others.flatMap { [
        Scenario(name: "Typical", family: $0, groups: 50, sizes: 5...35, sigma: 0.5),
        Scenario(name: "Few groups", family: $0, groups: 8, sizes: 15...45, sigma: 0.5),
        Scenario(name: "No differences", family: $0, groups: 50, sizes: 5...35, sigma: 0),
    ] }
    let chosen = arguments.dropFirst(3)
    for (seed, scenario) in (scenarios + more).enumerated() where chosen.isEmpty || chosen.contains(scenario.family.rawValue) {
        scenario.run(repetitions, seed: UInt64(seed + 1))
    }
case "before-after":
    let repetitions = arguments.count > 2 ? Int(arguments[2])! : 2000
    for family in [ModelFamily.linear, .poisson] where arguments.count < 4 || arguments[3] == family.rawValue {
        for (units, treated, before) in [(12, 6, 3), (12, 6, 5), (20, 10, 3), (20, 10, 5), (20, 10, 8), (30, 15, 4), (30, 15, 6), (50, 3, 3), (50, 5, 3), (50, 10, 3), (50, 10, 5), (50, 20, 5), (50, 20, 8), (50, 20, 12)] {
            BeforeAfterStudy(units: units, treated: treated, before: before).run(family, repetitions)
        }
        for units in [20, 50] { BeforeAfterStudy(units: units, treated: units / 2, before: 5, drift: 0.1).run(family, repetitions) }
    }
case "interrupted":
    let repetitions = arguments.count > 2 ? Int(arguments[2])! : 4000
    for (before, after) in [(12, 12), (24, 24), (60, 36)] { for rho in [0, 0.3, 0.6] { InterruptedStudy(before: before, after: after, rho: rho).run(repetitions) } }
case "clusters":
    let repetitions = arguments.count > 2 ? Int(arguments[2])! : 4000
    for family in [ModelFamily.linear, .poisson] {
        for (clusters, treated) in [(6, 3), (10, 5), (20, 10), (30, 15), (50, 25), (20, 2), (50, 3), (50, 5), (50, 10)] {
            ClusterStudy(family: family, clusters: clusters, treated: treated).run(repetitions)
        }
    }
case "interactions":
    let repetitions = arguments.count > 2 ? Int(arguments[2])! : 2000, chosen = arguments.dropFirst(3)
    for family in [ModelFamily.linear, .logit, .probit, .poisson, .negativeBinomial] where chosen.isEmpty || chosen.contains(family.rawValue) {
        for rows in [150, 600] { InteractionStudy(family: family, rows: rows).run(repetitions) }
    }
case "frailty":
    // The Cox model with a random intercept. The last arguments choose some of the cases by number.
    let repetitions = arguments.count > 2 ? Int(arguments[2])! : 1000, chosen = arguments.dropFirst(3).compactMap { Int($0) }
    for (k, scenario) in [
        Scenario(name: "50 groups", family: .cox, groups: 50, sizes: 8...24, sigma: 0.5),
        Scenario(name: "50 groups, wide", family: .cox, groups: 50, sizes: 8...24, sigma: 1),
        Scenario(name: "Few groups", family: .cox, groups: 12, sizes: 15...45, sigma: 0.5),
        Scenario(name: "Small groups", family: .cox, groups: 200, sizes: 3...5, sigma: 0.5),
        Scenario(name: "Pairs", family: .cox, groups: 300, sizes: 2...2, sigma: 0.5),
        Scenario(name: "Pairs, wide", family: .cox, groups: 300, sizes: 2...2, sigma: 1),
        Scenario(name: "Equal groups", family: .cox, groups: 50, sizes: 8...24, sigma: 0),
        Scenario(name: "3,000 rows", family: .cox, groups: 300, sizes: 10...10, sigma: 0.5),
        Scenario(name: "10,000 rows", family: .cox, groups: 1000, sizes: 10...10, sigma: 0.5),
    ].enumerated() where chosen.isEmpty ? k < 7 : chosen.contains(k + 1) {
        let start = ContinuousClock.now
        scenario.run(repetitions, seed: UInt64(9500 + k))
        print("  \(start.duration(to: .now).components.seconds) s")
    }
case "lindley":
    // Negative binomial–Lindley with random effects and random parameters. The last arguments choose some of the cases by number.
    let repetitions = arguments.count > 2 ? Int(arguments[2])! : 200, chosen = arguments.dropFirst(3).compactMap { Int($0) }
    let family = ModelFamily.negativeBinomialLindley, both = (constant: CoefficientDistribution?.some(.normal), row: CoefficientDistribution?.some(.normal))
    for (k, scenario) in [
        Scenario(name: "Intercept", family: family, groups: 50, sizes: 8...24, sigma: 0.5),
        Scenario(name: "Intercept, few groups", family: family, groups: 12, sizes: 15...45, sigma: 0.5),
        Scenario(name: "Equal groups", family: family, groups: 50, sizes: 8...24, sigma: 0),
        Scenario(name: "Slopes", family: family, groups: 50, sizes: 8...24, sigma: 0.5, slope: (0.4, 0.4)),
        Scenario(name: "Equal slopes", family: family, groups: 50, sizes: 8...24, sigma: 0.5, slope: (0, 0)),
        Scenario(name: "Panel", family: family, groups: 100, sizes: 5...15, sigma: 0.5, slope: (0.4, 0), distributions: both, draws: 512, kind: .placed),
        Scenario(name: "Panel, Halton draws", family: family, groups: 100, sizes: 5...15, sigma: 0.5, slope: (0.4, 0), distributions: both),
        Scenario(name: "Single rows", family: family, groups: 1500, sizes: 1...1, sigma: 0, slope: (0.6, 0), distributions: (nil, .normal), draws: 512, kind: .placed),
    ].enumerated() where chosen.isEmpty || chosen.contains(k + 1) {
        let start = ContinuousClock.now
        scenario.run(repetitions, seed: UInt64(9000 + k))
        print("  \(start.duration(to: .now).components.seconds) s")
    }
case "slopes":
    let repetitions = arguments.count > 2 ? Int(arguments[2])! : 200, chosen = arguments.dropFirst(3)
    let families = ModelFamily.allCases.filter { $0 != .mixed && $0.supportsRandomSlopes && !$0.isCMP && $0 != .negativeBinomialLindley && !$0.isMultinomial && !$0.isZeroInflated } + [.mixed]
    for (seed, family) in families.enumerated() where chosen.isEmpty || chosen.contains(family.rawValue) {
        let sigma = family == .logit ? 0.8 : 0.5
        for (k, scenario) in [
            Scenario(name: "Typical", family: family, groups: 50, sizes: 8...24, sigma: sigma, slope: (sigma, 0.4)),
            Scenario(name: "Few groups", family: family, groups: 10, sizes: 15...45, sigma: sigma, slope: (sigma, 0.4)),
            Scenario(name: "Equal slopes", family: family, groups: 50, sizes: 8...24, sigma: sigma, slope: (0, 0)),
        ].enumerated() { scenario.run(repetitions, seed: UInt64(1000 + 10 * seed + k)) }
    }
case "parameters":
    let repetitions = arguments.count > 2 ? Int(arguments[2])! : 200, chosen = arguments.dropFirst(3)
    for (seed, family) in ModelFamily.allCases.filter({ $0.supports(.randomParameters) && $0 != .linear && !$0.isMultinomial && !$0.isZeroInflated && !$0.isCMP && $0 != .negativeBinomialLindley }).enumerated() where chosen.isEmpty || chosen.contains(family.rawValue) {
        let sigma = family == .logit ? 0.8 : 0.5, isCoarse = family.isBinary || family.isOrdered
        for (k, scenario) in [
            // Binary and ordered outcomes say little about one row, so they need a stronger effect and more rows.
            Scenario(name: "Single rows", family: family, groups: isCoarse ? 3000 : 1500, sizes: 1...1, sigma: 0, slope: (isCoarse ? 1.2 : 0.6, 0), distributions: (nil, .normal)),
            Scenario(name: "Panel", family: family, groups: 100, sizes: 5...15, sigma: sigma, slope: (sigma, 0), distributions: (.normal, .normal)),
            Scenario(name: "Few units", family: family, groups: 12, sizes: 15...45, sigma: sigma, slope: (sigma, 0), distributions: (.normal, .normal)),
            Scenario(name: "Equal coefficients", family: family, groups: 1500, sizes: 1...1, sigma: 0, slope: (0, 0), distributions: (nil, .normal)),
        ].enumerated() { scenario.run(repetitions, seed: UInt64(2000 + 10 * seed + k)) }
    }
case "linear-parameters":
    let repetitions = arguments.count > 2 ? Int(arguments[2])! : 200, chosen = arguments.dropFirst(3).compactMap { Int($0) }
    for (k, scenario) in [
        Scenario(name: "Panel", family: .linear, groups: 100, sizes: 5...15, sigma: 0.5, slope: (0.5, 0), distributions: (.normal, .normal), draws: 512, kind: .placed),
        Scenario(name: "Precise measurements", family: .linear, groups: 100, sizes: 5...15, sigma: 0.5, slope: (0.5, 0), distributions: (.normal, .normal), draws: 512, kind: .placed, error: 0.3),
        Scenario(name: "Correlated", family: .linear, groups: 100, sizes: 5...15, sigma: 0.5, slope: (0.5, 0.4), distributions: (.normal, .normal), isCorrelated: true, draws: 512, kind: .placed),
        Scenario(name: "Few units", family: .linear, groups: 12, sizes: 15...45, sigma: 0.5, slope: (0.5, 0), distributions: (.normal, .normal), draws: 512, kind: .placed),
        Scenario(name: "Single rows", family: .linear, groups: 1500, sizes: 1...1, sigma: 0, slope: (0.5, 0), distributions: (nil, .normal), draws: 512, kind: .placed, error: 0.5),
        Scenario(name: "Equal coefficients", family: .linear, groups: 100, sizes: 5...15, sigma: 0, slope: (0, 0), distributions: (nil, .normal), draws: 512, kind: .placed),
    ].enumerated() where chosen.isEmpty || chosen.contains(k + 1) { scenario.run(repetitions, seed: UInt64(9500 + k)) }
case "multinomial":
    let repetitions = arguments.count > 2 ? Int(arguments[2])! : 200, chosen = arguments.dropFirst(3).compactMap { Int($0) }
    let constants = [(true, "B"), (true, "C")], effects = [(false, "B"), (false, "C")]
    for (k, scenario) in [
        ChoiceScenario(name: "Panel, constants", units: 100, sizes: 5...15, random: constants, sigma: 1),
        ChoiceScenario(name: "Panel, correlated constants", units: 100, sizes: 5...15, random: constants, sigma: 1, correlation: 0.5),
        ChoiceScenario(name: "Panel, uncorrelated constants fitted as correlated", units: 100, sizes: 5...15, random: constants, sigma: 1, correlation: 0),
        ChoiceScenario(name: "Panel, row variable", units: 100, sizes: 5...15, random: effects, sigma: 0.6),
        ChoiceScenario(name: "Single rows, row variable", units: 3000, sizes: 1...1, random: effects, sigma: 1.2),
        ChoiceScenario(name: "Panel, one constant that does not differ", units: 100, sizes: 5...15, random: [(true, "B")], sigma: 0),
    ].enumerated() where chosen.isEmpty || chosen.contains(k + 1) { scenario.run(repetitions, seed: UInt64(6000 + k)) }
case "probit":
    let repetitions = arguments.count > 2 ? Int(arguments[2])! : 200, chosen = arguments.dropFirst(3).compactMap { Int($0) }
    let intercepts = [(true, "B"), (true, "C")], effects = [(false, "B"), (false, "C")]
    for (k, scenario) in [
        ChoiceScenario(name: "Panel, correlated constants", units: 100, sizes: 5...15, random: intercepts, sigma: 0.7, correlation: 0.5, isProbit: true),
        ChoiceScenario(name: "Panel, row variable", units: 100, sizes: 5...15, random: effects, sigma: 0.5, isProbit: true),
        ChoiceScenario(name: "Single rows, row variable", units: 3000, sizes: 1...1, random: effects, sigma: 0.8, isProbit: true),
        ChoiceScenario(name: "Panel, one constant that does not differ", units: 100, sizes: 5...15, random: [(true, "B")], sigma: 0, isProbit: true),
        ChoiceScenario(name: "Groups, correlated intercepts", units: 50, sizes: 8...24, random: intercepts, sigma: 0.6, correlation: 0.4, hasGroups: true, isProbit: true),
        ChoiceScenario(name: "Groups, correlated intercepts, few groups", units: 12, sizes: 15...45, random: intercepts, sigma: 0.6, correlation: 0.4, hasGroups: true, isProbit: true),
        ChoiceScenario(name: "Groups, intercept and slope of one category", units: 50, sizes: 8...24, random: [(true, "B"), (false, "B")], sigma: 0.6, correlation: 0.4, hasGroups: true, isProbit: true),
        ChoiceScenario(name: "Groups, one intercept that does not differ", units: 50, sizes: 8...24, random: [(true, "B")], sigma: 0, hasGroups: true, isProbit: true),
    ].enumerated() where chosen.isEmpty || chosen.contains(k + 1) { scenario.run(repetitions, seed: UInt64(9000 + k)) }
case "groups":
    let repetitions = arguments.count > 2 ? Int(arguments[2])! : 200, chosen = arguments.dropFirst(3).compactMap { Int($0) }
    let intercepts = [(true, "B"), (true, "C")]
    for (k, scenario) in [
        ChoiceScenario(name: "Correlated intercepts", units: 50, sizes: 8...24, random: intercepts, sigma: 0.8, correlation: 0.4, hasGroups: true),
        ChoiceScenario(name: "Correlated intercepts, few groups", units: 12, sizes: 15...45, random: intercepts, sigma: 0.8, correlation: 0.4, hasGroups: true),
        ChoiceScenario(name: "Independent intercepts", units: 50, sizes: 8...24, random: intercepts, sigma: 0.8, hasGroups: true),
        ChoiceScenario(name: "Intercept and slope of one category", units: 50, sizes: 8...24, random: [(true, "B"), (false, "B")], sigma: 0.8, correlation: 0.4, hasGroups: true),
        ChoiceScenario(name: "Two intercepts and a slope", units: 50, sizes: 8...24, random: intercepts + [(false, "C")], sigma: 0.8, hasGroups: true),
        ChoiceScenario(name: "One intercept that does not differ", units: 50, sizes: 8...24, random: [(true, "B")], sigma: 0, hasGroups: true),
    ].enumerated() where chosen.isEmpty || chosen.contains(k + 1) { scenario.run(repetitions, seed: UInt64(8000 + k)) }
case "correlated-draws":
    let sets = arguments.count > 2 ? Int(arguments[2])! : 20, draws = arguments.count > 3 ? Int(arguments[3])! : 500, chosen = arguments.dropFirst(4)
    for (seed, family) in ModelFamily.allCases.filter({ $0.supports(.randomParameters) && $0 != .linear && !$0.isMultinomial && !$0.isZeroInflated && !$0.isCMP && $0 != .negativeBinomialLindley }).enumerated() where chosen.isEmpty || chosen.contains(family.rawValue) {
        let sigma = family == .logit ? 0.8 : 0.5
        let scenario = Scenario(name: "", family: family, groups: 100, sizes: 5...15, sigma: sigma, slope: (sigma, 0.4), distributions: (.normal, .normal), isCorrelated: true, draws: draws)
        let all = scenario.compareWithExact(sets, seed: UInt64(5000 + seed)), far = all.filter(\.isFar)
        print("\(family.rawValue), \(draws) draws: \(all.count) fits, \(far.count) far off, \(far.count { $0.isWarned }) of them warned; \(all.count { !$0.isFar && $0.isWarned }) of \(all.count - far.count) close ones warned")
    }
case "correlated", "correlated-few":
    // A last argument such as draws=2000 changes the number of draws; draws=0 fits the same data with exact integration.
    let draws = arguments.last!.hasPrefix("draws=") ? Int(arguments.last!.dropFirst(6))! : 500
    let repetitions = arguments.count > 2 ? Int(arguments[2])! : 200, chosen = arguments.dropFirst(3).filter { !$0.hasPrefix("draws=") }
    for (seed, family) in ModelFamily.allCases.filter({ $0.supports(.randomParameters) && $0 != .linear && !$0.isMultinomial && !$0.isZeroInflated && !$0.isCMP && $0 != .negativeBinomialLindley }).enumerated() where chosen.isEmpty || chosen.contains(family.rawValue) {
        let sigma = family == .logit ? 0.8 : 0.5
        for (k, scenario) in [
            Scenario(name: "Correlated", family: family, groups: 100, sizes: 5...15, sigma: sigma, slope: (sigma, 0.4), distributions: (.normal, .normal), isCorrelated: true),
            Scenario(name: "No correlation", family: family, groups: 100, sizes: 5...15, sigma: sigma, slope: (sigma, 0), distributions: (.normal, .normal), isCorrelated: true),
            Scenario(name: "Strong correlation, few units", family: family, groups: 25, sizes: 15...45, sigma: sigma, slope: (sigma, -0.7), distributions: (.normal, .normal), isCorrelated: true),
        ].enumerated() where (k == 2) == (arguments[1] == "correlated-few") {
            var scenario = scenario
            scenario.draws = draws == 0 ? nil : draws
            scenario.run(repetitions, seed: UInt64(4000 + 10 * seed + k))
        }
    }
case "draws":
    let sets = arguments.count > 2 ? Int(arguments[2])! : 20, draws = arguments.count > 3 ? Int(arguments[3])! : 500, chosen = arguments.dropFirst(4)
    print("Far off: an estimate moves by more than half a standard error, or a standard error is more than 15% too small.")
    print("family             units   fits   far off   of those warned   warned though close")
    for (seed, family) in ModelFamily.allCases.filter({ $0.supports(.randomParameters) && $0 != .linear && !$0.isMultinomial && !$0.isZeroInflated && !$0.isCMP && $0 != .negativeBinomialLindley }).enumerated() where chosen.isEmpty || chosen.contains(family.rawValue) {
        let sigma = family == .logit ? 0.8 : 0.5
        for (k, sizes) in [(100, 5...15), (12, 15...45)].enumerated() {
            let scenario = Scenario(name: "", family: family, groups: sizes.0, sizes: sizes.1, sigma: sigma, slope: (sigma, 0), distributions: (.normal, .normal), draws: draws)
            let results = scenario.compareWithExact(sets, seed: UInt64(3000 + 10 * seed + k))
            let far = results.filter(\.isFar), counts = [results.count, far.count, far.count(where: \.isWarned), results.count { $0.isWarned && !$0.isFar }]
            print(family.rawValue.padding(toLength: 17, withPad: " ", startingAt: 0)
                + zip([sizes.0] + counts, [7, 7, 10, 18, 22]).map { String(repeating: " ", count: $1 - "\($0)".count) + "\($0)" }.joined())
        }
    }
case "interrupt" where arguments.count > 7:
    // An interrupted time series: file, value, time, the year and month of the start, related, neweyWest or independent, the length of a season or 0, and predictors.
    let table = try TextTable.read(contentsOf: URL(fileURLWithPath: arguments[2]))
    var choice = SeriesChoice(value: table[arguments[3]]!.id, time: table[arguments[4]]!.id)
    let month = arguments[5].split(separator: "-").map { Int($0)! }
    var form = InterventionForm(start: TimePeriod.month.start(of: 12 * month[0] + month[1] - 1))
    (form.errors, form.season) = (.init(rawValue: arguments[6])!, Int(arguments[7])! == 0 ? nil : Int(arguments[7])!)
    choice.predictors = arguments.dropFirst(8).map { table[$0]!.id }
    for e in try SeriesFit.fit(SeriesSpecification(data: choice, model: .interrupted(form)), columns: table.columns).estimates {
        print("\(e.part) \(e.name.replacing(",", with: "")),\(e.value),\(e.standardError ?? .nan)")
    }
case "compare" where arguments.count > 9:
    // A difference-in-differences: file, family, outcome, group, its value with the intervention, time, start and unit, and then options and predictors.
    let table = try TextTable.read(contentsOf: URL(fileURLWithPath: arguments[2]))
    var spec = ModelSpecification(family: ModelFamily(rawValue: arguments[3])!, outcome: table[arguments[4]]!.id, predictors: [])
    var form = BeforeAfterForm(group: table[arguments[5]]!.id, treated: arguments[6], time: table[arguments[7]]!.id)
    (form.start, form.unit, spec.cluster) = (Double(arguments[8]), table[arguments[9]]!.id, table[arguments[9]]!.id)
    var rest = Array(arguments.dropFirst(10))
    while let option = rest.first {
        rest.removeFirst()
        switch option {
        case "--both": (form.hasPeriodEffects, form.hasUnitEffects) = (true, true)
        case "--event": spec.event = rest.removeFirst()
        default: spec.predictors.append(.init(column: table[option]!.id))
        }
    }
    spec.beforeAfter = form
    let result = try FittedModel(spec, columns: table.columns).beforeAfter!
    for (name, e) in [("coefficient", result.coefficient), ("effect", result.effect)] + (result.gapTrend.map { [("trend", $0)] } ?? []) { print("\(name),\(e.value),\(e.standardError),\(e.pValue)") }
    if let test = result.gapTest { print("gap,\(test.statistic),0,\(test.pValue)") }
case "fit" where arguments.count > 6:
    let table = try TextTable.read(contentsOf: URL(fileURLWithPath: arguments[2]))
    var spec = ModelSpecification(family: ModelFamily(rawValue: arguments[3])!, outcome: table[arguments[4]]!.id,
                                  group: table[arguments[5]]?.id, predictors: [])
    var rest = Array(arguments.dropFirst(6)), effects: Set<CategoryCoefficient> = []
    while let option = rest.first {
        rest.removeFirst()
        switch option {
        case "--interact":
            // Such as curvature:surface.
            let parts = rest.removeFirst().split(separator: ":").map(String.init)
            spec.interactions.append(.init(table[parts[0]]!.id, table[parts[1]]!.id))
        case "--cluster": spec.cluster = table[rest.removeFirst()]!.id
        case "--event": spec.event = rest.removeFirst()
        case "--status": spec.status = table[rest.removeFirst()]!.id
        case "--exposure": spec.exposure = table[rest.removeFirst()]!.id
        case "--order": spec.order = rest.removeFirst().split(separator: ",").map(String.init)
        case "--slope": spec.randomSlopes.insert(table[rest.removeFirst()]!.id)
        case "--independent": spec.correlatesRandomEffects = false
        case "--no-intercept": spec.hasRandomIntercept = false
        case "--zeros":
            let parts = rest.removeFirst().split(separator: "=").map(String.init)
            spec.secondPredictors.append(.init(column: table[parts[0]]!.id, reference: parts.count > 1 ? parts[1] : nil))
        case "--random-zeros": spec.hasRandomZeroIntercept = true
        case "--zero-slope": spec.randomZeroSlopes.insert(table[rest.removeFirst()]!.id)
        case "--correlated": spec.correlatesRandomParameters = true
        case "--draws": spec.draws = Int(rest.removeFirst())!
        case "--placed": spec.drawKind = .placed
        case "--no-tests": spec.skipsVariableTests = true
        case "--base": spec.baseOutcome = rest.removeFirst()
        case "--effect":
            // A random effect of the groups in a multinomial model, such as Constant:Bus.
            let parts = rest.removeFirst().split(separator: ":").map(String.init)
            effects.insert(.init(variable: parts[0] == "Constant" ? nil : table[parts[0]]!.id, category: parts[1]))
        case "--random":
            // Such as curvature:normal, or curvature:normal:Bus for the category Bus of a multinomial logit.
            let parts = rest.removeFirst().split(separator: ":").map(String.init), distribution = CoefficientDistribution(rawValue: parts[1])!
            if parts.count > 2 {
                spec.randomCategoryCoefficients[.init(variable: parts[0] == "Constant" ? nil : table[parts[0]]!.id, category: parts[2])] = distribution
                continue
            }
            if parts[0] == "Constant" { spec.randomConstant = distribution } else { spec.randomCoefficients[table[parts[0]]!.id] = distribution }
        default:
            let parts = option.split(separator: "=").map(String.init)
            spec.predictors.append(.init(column: table[parts[0]]!.id, reference: parts.count > 1 ? parts[1] : nil))
        }
    }
    if spec.randomConstant != nil || !spec.randomCoefficients.isEmpty || !spec.randomCategoryCoefficients.isEmpty {
        spec.effects = .randomParameters
        (spec.panel, spec.group) = (spec.group, nil)
    } else if spec.family != .mixed, spec.group != nil {
        spec.effects = .mixed
        if !effects.isEmpty { spec.randomCategoryEffects = effects }
    }
    let clock = ContinuousClock(), start = clock.now
    let fit = try FittedModel(spec, columns: table.columns)
    FileHandle.standardError.write(Data("\(clock.now - start)\n".utf8))
    for c in fit.coefficients { print("\(c.category.map { $0 + ": " } ?? "")\(c.variable)\(c.level ?? ""),\(c.value),\(c.standardError)") }
    for c in fit.secondCoefficients { print("second \(c.variable)\(c.level ?? ""),\(c.value),\(c.standardError)") }
    for e in fit.extraParameters {
        let name = switch e.kind {
        case .cutpoint(let below, let above): "\(below)|\(above)"
        case .groupDeviation: "sigma"
        case .slopeDeviation(let name), .coefficientDeviation(let name): "sigma \(name)"
        case .coefficientCorrelation(let a, let b): "cor \(a) \(b)"
        case .correlation(let a, let b): "cor \(a.isEmpty ? "intercept" : a) \(b)"
        default: "\(e.kind)"
        }
        print("\(name),\(e.value),\(e.standardError)")
    }
    print("loglik,\(fit.logLikelihood),0")
    if !spec.interactions.isEmpty { for e in fit.marginalEffects { print("effect \(e.variable)\(e.level ?? ""),\(e.value),\(e.standardError)") } }
    if let test = fit.randomConstantTest { print("test random constant,\(test.statistic),\(test.pValue)") }
    for warning in fit.warnings { print("warning,\(warning)") }
    if let test = fit.correlationTest { print("test of correlations,\(test.statistic),\(test.pValue)") }
    if let test = fit.extraTest { print("test of random effects,\(test.statistic),\(test.pValue)") }
    for d in fit.diagnostics { print("test \(d.name),\(d.test.statistic),\(d.test.pValue)") }
    for (id, test) in fit.slopeTests.sorted(by: { $0.key < $1.key }) { print("test slope \(table.columns.first { $0.id == id }!.name),\(test.statistic),\(test.pValue)") }
    for d in fit.secondDiagnostics { print("test of extra zeros \(d.name),\(d.test.statistic),\(d.test.pValue)") }
    for (id, test) in fit.zeroSlopeTests { print("test slope of extra zeros \(table.columns.first { $0.id == id }!.name),\(test.statistic),\(test.pValue)") }
    for (kind, test) in fit.interceptTests { print("test \(kind),\(test.statistic),\(test.pValue)") }
    for e in fit.marginalEffects { print("ame \(e.category ?? "") \(e.variable)\(e.level ?? ""),\(e.value),\(e.standardError)") }
default:
    print("usage: oas-study cmp|cmp-slopes|cmp-parameters|simulate|slopes|parameters|multinomial|groups|probit|inflated|inflated-slopes|correlated|correlated-few|correlated-draws|draws [repetitions] [family...] | fit <csv> <family> <outcome> <group> [options] <variable[=reference]>...")
    exit(2)
}
