import Foundation
import OASCore
import OASData

/// The hypothesis tests of the app, in the order in which they are listed.
public enum HypothesisTest: String, CaseIterable, Identifiable, Sendable {
    // One sample
    case oneSampleZ, oneSampleT, oneSampleEquivalence, signedRank, signTest, oneProportion, binomial, goodnessOfFit, oneVariance, oneRate
    // Two samples
    case twoSampleZ, pooledT, welchT, twoSampleEquivalence, mannWhitney, brunnerMunzel, twoSampleKS
    case pairedT, pairedEquivalence, pairedSignedRank, pairedSign
    case twoProportions, mcNemar, twoVariances, ansariBradley, moodScale, twoRates
    // More than two samples
    case anova, welchAnova, twoWayAnova, kruskalWallis, medianTest, jonckheere
    case repeatedAnova, friedman, quade, page
    case severalProportions, proportionTrend, cochranQ
    case levene, brownForsythe, bartlett, fligner
    // Relationships
    case pearson, partialCorrelation, spearman, kendall
    case chiSquared, gTest, fisherExact, cramersV, theilsU, mantelHaenszel, kappa
    // Checks of the data
    case shapiroWilk, andersonDarling, lilliefors, dagostino, jarqueBera
    // Time series
    case dickeyFuller, phillipsPerron, kpss, mannKendall, pettitt, runs, ljungBox, durbinWatson, archEffect, granger, cointegration
    // Several outcomes, and survival
    case hotellingOne, hotellingTwo, manova, boxM, bartlettSphericity, logRank

    public var id: Self { self }

    public enum Family: CaseIterable, Sendable { case oneSample, twoSamples, moreSamples, relationships, checks, timeSeries, severalOutcomes }
    /// What the test is about, within its family.
    public enum Topic: Sendable { case mean, median, proportion, variance, rate, distribution, pairs, repeated, numbers, categories, normality, stationarity, trend, dependence, twoSeries, outcomes, survival }

    public var family: Family {
        switch self {
        case .oneSampleZ, .oneSampleT, .oneSampleEquivalence, .signedRank, .signTest, .oneProportion, .binomial, .goodnessOfFit, .oneVariance, .oneRate: .oneSample
        case .twoSampleZ, .pooledT, .welchT, .twoSampleEquivalence, .mannWhitney, .brunnerMunzel, .twoSampleKS, .pairedT, .pairedEquivalence, .pairedSignedRank, .pairedSign,
             .twoProportions, .mcNemar, .twoVariances, .ansariBradley, .moodScale, .twoRates: .twoSamples
        case .anova, .welchAnova, .twoWayAnova, .kruskalWallis, .medianTest, .jonckheere, .repeatedAnova, .friedman, .quade, .page, .severalProportions, .proportionTrend, .cochranQ,
             .levene, .brownForsythe, .bartlett, .fligner: .moreSamples
        case .pearson, .partialCorrelation, .spearman, .kendall, .chiSquared, .gTest, .fisherExact, .cramersV, .theilsU, .mantelHaenszel, .kappa: .relationships
        case .shapiroWilk, .andersonDarling, .lilliefors, .dagostino, .jarqueBera: .checks
        case .dickeyFuller, .phillipsPerron, .kpss, .mannKendall, .pettitt, .runs, .ljungBox, .durbinWatson, .archEffect, .granger, .cointegration: .timeSeries
        case .hotellingOne, .hotellingTwo, .manova, .boxM, .bartlettSphericity, .logRank: .severalOutcomes
        }
    }

    public var topic: Topic {
        switch self {
        case .oneSampleZ, .oneSampleT, .oneSampleEquivalence, .twoSampleZ, .pooledT, .welchT, .twoSampleEquivalence, .anova, .welchAnova, .twoWayAnova: .mean
        case .signedRank, .signTest, .mannWhitney, .brunnerMunzel, .kruskalWallis, .medianTest, .jonckheere: .median
        case .oneProportion, .binomial, .goodnessOfFit, .twoProportions, .mcNemar, .severalProportions, .proportionTrend, .cochranQ: .proportion
        case .oneVariance, .twoVariances, .ansariBradley, .moodScale, .levene, .brownForsythe, .bartlett, .fligner: .variance
        case .oneRate, .twoRates: .rate
        case .twoSampleKS: .distribution
        case .pairedT, .pairedEquivalence, .pairedSignedRank, .pairedSign: .pairs
        case .repeatedAnova, .friedman, .quade, .page: .repeated
        case .pearson, .partialCorrelation, .spearman, .kendall: .numbers
        case .chiSquared, .gTest, .fisherExact, .cramersV, .theilsU, .mantelHaenszel, .kappa: .categories
        case .shapiroWilk, .andersonDarling, .lilliefors, .dagostino, .jarqueBera: .normality
        case .dickeyFuller, .phillipsPerron, .kpss: .stationarity
        case .mannKendall, .pettitt: .trend
        case .runs, .ljungBox, .durbinWatson, .archEffect: .dependence
        case .granger, .cointegration: .twoSeries
        case .hotellingOne, .hotellingTwo, .manova, .boxM, .bartlettSphericity: .outcomes
        case .logRank: .survival
        }
    }

    /// Whether the test assumes a family of distributions for the values, usually the normal one. Nil for checks of the data, where the words do not help.
    public var isParametric: Bool? {
        switch self {
        case .oneSampleZ, .oneSampleT, .oneSampleEquivalence, .oneProportion, .binomial, .oneVariance, .oneRate, .twoSampleZ, .pooledT, .welchT, .twoSampleEquivalence, .pairedT, .pairedEquivalence,
             .twoProportions, .twoVariances, .twoRates, .anova, .welchAnova, .twoWayAnova, .repeatedAnova, .levene, .brownForsythe, .bartlett, .pearson, .partialCorrelation,
             .hotellingOne, .hotellingTwo, .manova, .boxM, .bartlettSphericity, .durbinWatson, .granger: true
        case .shapiroWilk, .andersonDarling, .lilliefors, .dagostino, .jarqueBera, .ljungBox, .dickeyFuller, .phillipsPerron, .kpss, .archEffect, .cointegration: nil
        default: false
        }
    }

    /// The test of the other kind for the same question.
    public var counterparts: [HypothesisTest] {
        switch self {
        case .oneSampleZ, .oneSampleT: [.signedRank, .signTest]
        case .signedRank, .signTest: [.oneSampleT]
        case .twoSampleZ, .pooledT, .welchT: [.mannWhitney, .brunnerMunzel]
        case .mannWhitney, .brunnerMunzel: [.welchT]
        case .pairedT: [.pairedSignedRank, .pairedSign]
        case .pairedSignedRank, .pairedSign: [.pairedT]
        case .twoVariances: [.ansariBradley, .moodScale]
        case .ansariBradley, .moodScale: [.twoVariances]
        case .anova, .welchAnova: [.kruskalWallis, .medianTest]
        case .kruskalWallis, .medianTest, .jonckheere: [.welchAnova]
        case .repeatedAnova: [.friedman, .quade]
        case .friedman, .quade, .page: [.repeatedAnova]
        case .levene, .brownForsythe, .bartlett: [.fligner]
        case .fligner: [.brownForsythe]
        case .pearson: [.spearman, .kendall]
        case .spearman, .kendall: [.pearson]
        case .twoProportions: [.fisherExact]
        case .durbinWatson: [.runs]
        case .runs: [.durbinWatson]
        default: []
        }
    }

    /// What the test asks for.
    public enum Input: Sendable {
        case number, count, category, twoGroups, groups, orderedGroups, pairOfNumbers, twoNumbers, numbers, yesNoGroups, twoYesNoGroups, orderedYesNoGroups, twoCategories, sameCategories, stratified, factors, yesNoColumns
        case controlled, numbersAgainst, numbersTwoGroups, numbersGroups, survival, series, twoSeries
    }
    public var input: Input {
        switch self {
        case .oneRate: .count
        case .oneProportion, .binomial, .goodnessOfFit: .category
        case .twoSampleZ, .pooledT, .welchT, .twoSampleEquivalence, .mannWhitney, .brunnerMunzel, .twoSampleKS, .twoVariances, .ansariBradley, .moodScale, .twoRates: .twoGroups
        case .anova, .welchAnova, .kruskalWallis, .medianTest, .levene, .brownForsythe, .bartlett, .fligner: .groups
        case .jonckheere: .orderedGroups
        case .pairedT, .pairedEquivalence, .pairedSignedRank, .pairedSign: .pairOfNumbers
        case .pearson, .spearman, .kendall: .twoNumbers
        case .repeatedAnova, .friedman, .quade, .page, .bartlettSphericity: .numbers
        case .twoProportions: .twoYesNoGroups
        case .severalProportions: .yesNoGroups
        case .proportionTrend: .orderedYesNoGroups
        case .chiSquared, .gTest, .fisherExact, .cramersV, .theilsU: .twoCategories
        case .mcNemar, .kappa: .sameCategories
        case .mantelHaenszel: .stratified
        case .twoWayAnova: .factors
        case .cochranQ: .yesNoColumns
        case .partialCorrelation: .controlled
        case .hotellingOne: .numbersAgainst
        case .hotellingTwo: .numbersTwoGroups
        case .manova, .boxM: .numbersGroups
        case .logRank: .survival
        case .granger, .cointegration: .twoSeries
        case _ where family == .timeSeries: .series
        default: .number
        }
    }

    public var hasDirection: Bool {
        switch self {
        case .oneSampleZ, .oneSampleT, .signedRank, .signTest, .oneProportion, .binomial, .oneVariance, .oneRate, .twoSampleZ, .pooledT, .welchT, .mannWhitney, .brunnerMunzel, .pairedT, .pairedSignedRank,
             .pairedSign, .twoProportions, .twoVariances, .ansariBradley, .moodScale, .twoRates, .jonckheere, .page, .pearson, .partialCorrelation, .spearman, .kendall, .fisherExact, .mannKendall, .durbinWatson: true
        default: false
        }
    }

    /// How many lags it takes unless told otherwise. Nil where the data decide.
    public var usualLags: Int? {
        switch self {
        case .ljungBox: 10
        case .archEffect: 5
        case .granger: 2
        default: nil
        }
    }
    public var hasLags: Bool { [.ljungBox, .archEffect, .granger, .dickeyFuller, .phillipsPerron, .kpss, .cointegration].contains(self) }
    /// Whether the series can be compared with a level or with a straight trend.
    public var hasTrendChoice: Bool { [.dickeyFuller, .phillipsPerron, .kpss, .cointegration].contains(self) }

    /// Whether the confidence level changes anything in the result.
    public var hasLimits: Bool {
        switch self {
        case .oneSampleZ, .oneSampleT, .oneProportion, .binomial, .oneVariance, .oneRate, .twoSampleZ, .pooledT, .welchT, .pairedT, .twoProportions, .twoVariances, .twoRates, .anova, .welchAnova,
             .pearson, .partialCorrelation, .fisherExact, .theilsU, .mantelHaenszel, .kappa: true
        default: false
        }
    }
}

/// A test with its variables and settings. Columns are given by their place in the sheet.
public struct TestChoice: Sendable, Equatable {
    public var test: HypothesisTest
    /// The numeric variable, or the one whose answers are counted.
    public var variable: Int?
    /// The second variable of a pair, or the event of a survival time.
    public var second: Int?
    public var group: Int?
    /// The second factor, or the strata.
    public var factor: Int?
    public var columns: [Int] = []
    /// Two samples in two columns instead of one column of values and one of groups.
    public var isInTwoColumns = false
    /// The answer that is counted, the event of a survival time, or nil for the last category.
    public var level: String?
    public var firstGroup: String?, secondGroup: String?
    /// The order of the groups, for tests of a trend.
    public var order: [String]?
    /// The hypothesized mean, median, standard deviation, proportion, rate or difference. Nil takes 0, 0.5 or 1.
    public var reference: Double?
    public var references: [Int: Double] = [:]
    public var knownDeviation: Double?, secondDeviation: Double?
    public var margin: Double?
    /// Expected shares by category. Equal if empty.
    public var shares: [String: Double] = [:]
    public var alternative = Alternative.twoSided
    public var confidence = 0.95
    /// How many steps back a test of a series looks. Nil takes the usual number, or lets the data decide.
    public var lags: Int?
    /// Whether the series may follow a straight trend instead of a level.
    public var hasTrend = false
    /// The date or number that orders the rows of a series. Nil keeps the order of the sheet.
    public var time: Int?

    public init(_ test: HypothesisTest) { self.test = test }

    public var defaultReference: Double {
        switch test {
        case .oneProportion, .binomial: 0.5
        case .oneVariance, .oneRate: 1
        default: 0
        }
    }

    public func run(_ all: [DataColumn]) throws -> TestResult {
        var data = Reader(all: all)
        let side = test.hasDirection ? alternative : .twoSided, m0 = reference ?? defaultReference
        func required(_ c: Int?, _ what: String) throws -> Int {
            guard let c, all.indices.contains(c) else { throw TestProblem("Choose \(what).") }
            return c
        }
        var result: TestResult
        switch test {
        case .oneSampleZ, .oneSampleT, .oneSampleEquivalence, .signedRank, .signTest, .oneVariance, .oneRate, .shapiroWilk, .andersonDarling, .lilliefors, .dagostino, .jarqueBera:
            let s = try data.sample(required(variable, "a variable"))
            switch test {
            case .oneSampleZ: result = try Tests.oneMean(s, against: m0, known: known(knownDeviation), side, confidence)
            case .oneSampleT: result = try Tests.oneMean(s, against: m0, known: nil, side, confidence)
            case .oneSampleEquivalence: result = try Tests.equivalence(s, nil, margin: margin ?? 0, isPaired: false, against: m0)
            case .signedRank: result = try Tests.signedRank(s.name, s.values, median: m0, side)
            case .signTest: result = try Tests.sign(s.name, s.values, median: m0, side)
            case .oneVariance: result = try Tests.oneVariance(s, against: m0 * m0, side, confidence)
            case .oneRate: result = try Tests.oneRate(s.values, against: m0, side, confidence)
            case .shapiroWilk: result = try Tests.shapiroWilk(s)
            case .andersonDarling: result = try Tests.andersonDarling(s)
            case .lilliefors: result = try Tests.lilliefors(s)
            case .dagostino: result = try Tests.dagostino(s)
            default: result = try Tests.jarqueBera(s)
            }
        case .dickeyFuller, .phillipsPerron, .kpss, .mannKendall, .pettitt, .runs, .ljungBox, .durbinWatson, .archEffect:
            let c = try required(variable, "a variable"), (series, times, rows) = try data.series([c], time), x = series[0], s = Sample(name: all[c].name, values: x)
            switch test {
            case .dickeyFuller: result = try Tests.dickeyFuller(x, lags: lags, hasTrend: hasTrend)
            case .phillipsPerron: result = try Tests.phillipsPerron(x, lags: lags, hasTrend: hasTrend)
            case .kpss: result = try Tests.kpss(x, lags: lags, hasTrend: hasTrend)
            case .mannKendall: result = try Tests.mannKendall(x, times: times, side)
            case .pettitt: result = try Tests.pettitt(x) { i in time.map { all[$0].text(row: rows[i]) } ?? "\(rows[i] + 1)" }
            case .runs: result = try Tests.runs(x, about: reference ?? s.median)
            case .ljungBox: result = try Tests.ljungBox(s, lags: lags ?? 10)
            case .durbinWatson: result = try Tests.durbinWatson(s, side)
            default: result = try Tests.archEffect(s, lags: lags ?? 5)
            }
        case .granger, .cointegration:
            let i = try required(variable, "the first series"), j = try required(second, "the second series")
            try Tests.needs(i != j, "Choose two different variables.")
            let v = try data.series([i, j], time).values
            result = test == .granger ? try Tests.granger(v[0], v[1], names: (all[i].name, all[j].name), lags: lags ?? 2) : try Tests.cointegration(v[0], v[1], lags: lags, hasTrend: hasTrend)
        case .twoSampleZ, .pooledT, .welchT, .twoSampleEquivalence, .mannWhitney, .brunnerMunzel, .twoSampleKS, .twoVariances, .ansariBradley, .moodScale, .twoRates:
            let a: Sample, b: Sample
            if isInTwoColumns {
                let i = try required(variable, "the first sample"), j = try required(second, "the second sample")
                a = data.sample(i)
                b = data.sample(j)
                // Samples in columns of their own seldom have the same length.
                data.leftOut = 0
            } else { (a, b) = try data.two(required(variable, "a variable"), required(group, "the groups"), firstGroup, secondGroup) }
            switch test {
            case .twoSampleZ: result = try Tests.twoMeans(a, b, difference: m0, .known(known(knownDeviation), known(secondDeviation)), side, confidence)
            case .pooledT: result = try Tests.twoMeans(a, b, difference: m0, .equal, side, confidence)
            case .welchT: result = try Tests.twoMeans(a, b, difference: m0, .unequal, side, confidence)
            case .twoSampleEquivalence: result = try Tests.equivalence(a, b, margin: margin ?? 0, isPaired: false)
            case .mannWhitney: result = try Tests.mannWhitney(a, b, side)
            case .brunnerMunzel: result = try Tests.brunnerMunzel(a, b, side)
            case .twoSampleKS: result = try Tests.kolmogorovSmirnov(a, b)
            case .twoVariances: result = try Tests.twoVariances(a, b, side, confidence)
            case .ansariBradley: result = try Tests.scale(a, b, isMood: false, side)
            case .moodScale: result = try Tests.scale(a, b, isMood: true, side)
            default: result = try Tests.twoRates(a, b, side, confidence)
            }
        case .pairedT, .pairedEquivalence, .pairedSignedRank, .pairedSign:
            let i = try required(variable, "the first variable"), j = try required(second, "the second variable"), rows = data.rows([i, j])
            let name = "\(all[i].name) − \(all[j].name)", d = rows.map { $0[0] - $0[1] }
            switch test {
            case .pairedT: result = try Tests.oneMean(Sample(name: name, values: d), against: m0, known: nil, side, confidence, isPaired: true)
            case .pairedEquivalence: result = try Tests.equivalence(Sample(name: name, values: d), nil, margin: margin ?? 0, isPaired: true)
            case .pairedSignedRank: result = try Tests.signedRank(name, d, median: m0, side)
            default: result = try Tests.sign(name, d, median: m0, side)
            }
            result.groups = [i, j].enumerated().map { k, c in Sample(name: all[c].name, values: rows.map { $0[k] }).summary } + result.groups
        case .anova, .welchAnova, .kruskalWallis, .medianTest, .levene, .brownForsythe, .bartlett, .fligner, .jonckheere:
            let s = try data.samples(required(variable, "a variable"), required(group, "the groups"), order: test == .jonckheere ? order : nil)
            switch test {
            case .anova: result = try Tests.anova(s, confidence)
            case .welchAnova: result = try Tests.welchAnova(s, confidence)
            case .kruskalWallis: result = try Tests.kruskalWallis(s)
            case .medianTest: result = try Tests.medianTest(s)
            case .levene: result = try Tests.levene(s, aboutMedian: false)
            case .brownForsythe: result = try Tests.levene(s, aboutMedian: true)
            case .bartlett: result = try Tests.bartlett(s)
            case .fligner: result = try Tests.fligner(s)
            default: result = try Tests.jonckheere(s, side)
            }
        case .twoWayAnova:
            let y = try required(variable, "a variable"), a = try required(group, "the first factor"), b = try required(factor, "the second factor")
            try Tests.needs(a != b, "Choose two different factors.")
            let v = data.numbers(y), ga = all[a].levelIndices, gb = all[b].levelIndices, rows = data.keep { v[$0] != nil && ga[$0] != nil && gb[$0] != nil }
            result = try Tests.twoWay(rows.map { v[$0]! }, rows.map { ga[$0]! }, rows.map { gb[$0]! }, names: (all[a].name, all[b].name), levels: (all[a].levels, all[b].levels))
        case .repeatedAnova, .friedman, .quade, .page, .bartlettSphericity:
            try Tests.needs(columns.count > 1, "Choose at least two variables.")
            let rows = data.rows(columns), names = columns.map { all[$0].name }
            switch test {
            case .repeatedAnova: result = try Tests.repeatedAnova(rows, names)
            case .friedman: result = try Tests.friedman(rows, names)
            case .quade: result = try Tests.quade(rows, names)
            case .page: result = try Tests.page(rows, names, side)
            default: result = try Tests.sphericity(rows)
            }
        case .cochranQ:
            try Tests.needs(columns.count > 1, "Choose at least two variables.")
            for c in columns where all[c].levels.count != 2 { throw TestProblem("“\(all[c].name)” needs exactly two categories.") }
            let known = columns.map { all[$0].levelIndices }, rows = data.keep { i in known.allSatisfy { $0[i] != nil } }
            // The second category counts, or the chosen one where a column has it.
            let counted = columns.map { c in level.flatMap { all[c].levels.firstIndex(of: $0) } ?? 1 }
            result = try Tests.cochranQ(rows.map { i in columns.indices.map { known[$0][i]! == counted[$0] ? 1 : 0 } }, columns.map { all[$0].name })
        case .oneProportion, .binomial, .goodnessOfFit:
            let c = try required(variable, "a variable"), counts = all[c].levelCounts
            data.leftOut = all[c].missingCount
            if test == .goodnessOfFit { result = try Tests.goodnessOfFit(all[c].levels, counts, shares: shares.isEmpty ? nil : all[c].levels.map { shares[$0] ?? 0 }) } else {
                result = try Tests.oneProportion(counts[data.answer(c, level)], of: counts.reduce(0, +), against: m0, side, confidence, isExact: test == .binomial)
            }
        case .twoProportions, .severalProportions, .proportionTrend:
            let c = try required(variable, "a variable"), g = try required(group, "the groups")
            try Tests.needs(c != g, "Choose two different variables.")
            let answer = try data.answer(c, level), full = data.table(c, g), places = test == .proportionTrend ? data.places(g, order) : Array(all[g].levels.indices)
            let used = places.filter { p in full.counts.contains { $0[p] > 0 } }
            let yes = used.map { Int(full.counts[answer][$0]) }, n = used.map { p in Int(full.counts.reduce(0) { $0 + $1[p] }) }, names = used.map { all[g].levels[$0] }
            try Tests.needs(used.count > 1, "The test needs at least two groups with rows.")
            if test == .twoProportions {
                let (i, j) = try data.twoLevels(names, firstGroup, secondGroup)
                result = try Tests.twoProportions((yes[i], n[i]), (yes[j], n[j]), names: (names[i], names[j]), side, confidence)
            } else if test == .proportionTrend { result = try Tests.proportionTrend(yes, of: n, names: names) } else {
                result = try Tests.chiSquared(.init(rows: [all[c].levels[answer], "Other"], columns: names, counts: [yes.map(Double.init), zip(n, yes).map { Double($0 - $1) }]), isG: false)
                result.estimates += names.indices.map { .init(quantity: .proportion, value: Double(yes[$0]) / Double(n[$0]), term: names[$0]) }
            }
        case .chiSquared, .gTest, .fisherExact, .cramersV, .theilsU:
            let a = try required(variable, "the first variable"), b = try required(group, "the second variable")
            try Tests.needs(a != b, "Choose two different variables.")
            let t = data.table(a, b).withoutEmpty
            result = switch test {
            case .fisherExact: try Tests.fisher(t, side, confidence)
            case .cramersV: try Tests.cramersV(t)
            case .theilsU: try Tests.theilsU(t, first: all[a].name, second: all[b].name, confidence)
            default: try Tests.chiSquared(t, isG: test == .gTest)
            }
        case .mcNemar, .kappa:
            let a = try required(variable, "the first variable"), b = try required(second, "the second variable")
            try Tests.needs(a != b, "Choose two different variables.")
            let t = data.table(a, b), names = t.rows + t.columns.filter { !t.rows.contains($0) }
            let counts = names.map { r in names.map { c in t.rows.firstIndex(of: r).flatMap { i in t.columns.firstIndex(of: c).map { t.counts[i][$0] } } ?? 0 } }
            let square = TestResult.Table(rows: names, columns: names, counts: counts)
            result = test == .mcNemar ? try Tests.symmetry(square) : try Tests.kappa(square, confidence)
        case .mantelHaenszel:
            let a = try required(variable, "the first variable"), b = try required(group, "the second variable"), s = try required(factor, "the strata")
            try Tests.needs(Set([a, b, s]).count == 3, "Choose three different variables.")
            try Tests.needs(all[a].levels.count == 2 && all[b].levels.count == 2, "The first two variables need exactly two categories each.")
            let x = all[a].levelIndices, y = all[b].levelIndices, z = all[s].levelIndices, rows = data.keep { x[$0] != nil && y[$0] != nil && z[$0] != nil }
            var counts = [[[Double]]](repeating: [[0, 0], [0, 0]], count: all[s].levels.count)
            for i in rows { counts[z[i]!][x[i]!][y[i]!] += 1 }
            result = try Tests.mantelHaenszel(counts.map { .init(rows: all[a].levels, columns: all[b].levels, counts: $0) }, confidence)
        case .pearson, .spearman, .kendall, .partialCorrelation:
            let i = try required(variable, "the first variable"), j = try required(second, "the second variable")
            try Tests.needs(i != j && !columns.contains(i) && !columns.contains(j), "Choose different variables.")
            if test == .partialCorrelation {
                try Tests.needs(!columns.isEmpty, "Choose at least one variable to hold the same.")
                result = try Tests.partial(data.rows([i, j] + columns), side, confidence)
            } else {
                let rows = data.rows([i, j]), x = rows.map { $0[0] }, y = rows.map { $0[1] }
                result = test == .pearson ? try Tests.pearson(x, y, side, confidence) : test == .spearman ? try Tests.spearman(x, y, side) : try Tests.kendall(x, y, side)
            }
        case .hotellingOne:
            try Tests.needs(!columns.isEmpty, "Choose the variables.")
            let rows = data.rows(columns)
            result = try Tests.hotelling(rows, nil, against: columns.map { references[$0] ?? 0 })
            result.groups = columns.indices.map { j in Sample(name: all[columns[j]].name, values: rows.map { $0[j] }).summary }
        case .hotellingTwo, .manova, .boxM:
            let g = try required(group, "the groups")
            try Tests.needs(!columns.isEmpty && !columns.contains(g), "Choose the variables.")
            let v = columns.map(data.numbers), places = all[g].levelIndices, rows = data.keep { i in places[i] != nil && v.allSatisfy { $0[i] != nil } }, split = Dictionary(grouping: rows) { places[$0]! }
            let groups = split.keys.sorted().map { k in (name: all[g].levels[k], rows: split[k]!.map { i in v.map { $0[i]! } }) }
            try Tests.needs(groups.count > 1, "The test needs at least two groups with rows.")
            if test == .hotellingTwo {
                let (i, j) = try data.twoLevels(groups.map(\.name), firstGroup, secondGroup)
                data.leftOut += groups.enumerated().reduce(0) { $0 + ($1.offset == i || $1.offset == j ? 0 : $1.element.rows.count) }
                result = try Tests.hotelling(groups[i].rows, groups[j].rows, against: columns.map { _ in 0 })
            } else { result = test == .manova ? try Tests.manova(groups) : try Tests.boxM(groups) }
        case .logRank:
            let t = try required(variable, "the time"), e = try required(second, "the event"), g = try required(group, "the groups")
            let time = data.numbers(t), event = all[e].levelIndices, place = all[g].levelIndices, answer = try data.answer(e, level)
            let rows = data.keep { time[$0] != nil && event[$0] != nil && place[$0] != nil }, used = Set(rows.map { place[$0]! }).sorted(), index = Dictionary(uniqueKeysWithValues: used.enumerated().map { ($1, $0) })
            result = try Tests.logRank(rows.map { time[$0]! }, rows.map { event[$0]! == answer }, rows.map { index[place[$0]!]! }, used.map { all[g].levels[$0] })
        }
        if data.leftOut > 0 { result.notes.append(.rowsLeftOut(data.leftOut)) }
        return result
    }

    private func known(_ sigma: Double?) throws -> Double {
        guard let sigma, sigma > 0 else { throw TestProblem("Enter the known standard deviation, above 0. If you do not know it, use a t-test.") }
        return sigma
    }
}

private extension TestResult.Table {
    var withoutEmpty: Self {
        let r = rows.indices.filter { counts[$0].contains { $0 > 0 } }, c = columns.indices.filter { j in counts.contains { $0[j] > 0 } }
        return .init(rows: r.map { rows[$0] }, columns: c.map { columns[$0] }, counts: r.map { i in c.map { counts[i][$0] } })
    }
}

/// Takes the values out of the sheet and counts the rows without them.
private struct Reader {
    let all: [DataColumn]
    var leftOut = 0
    private var rowCount: Int { all.first?.cells.count ?? 0 }

    init(all: [DataColumn]) { self.all = all }

    func numbers(_ c: Int) -> [Double?] {
        // Dates count in days.
        if all[c].kind == .date { return all[c].cells.map { if case .date(let day) = $0 { day.serial } else { nil } } }
        return all[c].numbers ?? all[c].cells.map { _ in nil }
    }

    mutating func keep(_ holds: (Int) -> Bool) -> [Int] {
        let rows = (0..<rowCount).filter(holds)
        leftOut = rowCount - rows.count
        return rows
    }

    mutating func sample(_ c: Int) -> Sample {
        let v = numbers(c)
        return Sample(name: all[c].name, values: keep { v[$0] != nil }.map { v[$0]! })
    }

    mutating func rows(_ columns: [Int]) -> [[Double]] {
        let v = columns.map(numbers)
        return keep { i in v.allSatisfy { $0[i] != nil } }.map { i in v.map { $0[i]! } }
    }

    /// The values of some columns in the order of time, with the times and the rows they come from.
    mutating func series(_ columns: [Int], _ time: Int?) throws -> (values: [[Double]], times: [Double], rows: [Int]) {
        if let time { try Tests.needs(all.indices.contains(time) && !columns.contains(time), "The time cannot be one of the tested variables.") }
        let v = columns.map(numbers), t = time.map(numbers)
        var rows = keep { i in v.allSatisfy { $0[i] != nil } && t.map { $0[i] != nil } != false }
        if let t {
            rows.sort { t[$0]! < t[$1]! }
            try Tests.needs(zip(rows.dropFirst(), rows).allSatisfy { t[$0]! > t[$1]! }, "Some rows have the same time. A series needs one row for each time.")
        }
        return (v.map { x in rows.map { x[$0]! } }, rows.enumerated().map { i, row in t.map { $0[row]! } ?? Double(i) }, rows)
    }

    func places(_ g: Int, _ order: [String]?) -> [Int] {
        let levels = all[g].levels, chosen = (order ?? []).compactMap(levels.firstIndex)
        return chosen + levels.indices.filter { !chosen.contains($0) }
    }

    mutating func samples(_ c: Int, _ g: Int, order: [String]? = nil) throws -> [Sample] {
        try Tests.needs(c != g, "Choose two different variables.")
        let v = numbers(c), place = all[g].levelIndices, split = Dictionary(grouping: keep { v[$0] != nil && place[$0] != nil }) { place[$0]! }
        let samples = places(g, order).compactMap { p in split[p].map { rows in Sample(name: all[g].levels[p], values: rows.map { v[$0]! }) } }
        try Tests.needs(samples.count > 1, "The test needs at least two groups with values.")
        return samples
    }

    func twoLevels(_ names: [String], _ first: String?, _ second: String?) throws -> (Int, Int) {
        let i = first.flatMap { names.firstIndex(of: $0) } ?? names.indices.first { names[$0] != second }, j = second.flatMap { names.firstIndex(of: $0) } ?? names.indices.first { $0 != i }
        guard let i, let j, i != j else { throw TestProblem("Choose two different groups with values.") }
        return (i, j)
    }

    mutating func two(_ c: Int, _ g: Int, _ first: String?, _ second: String?) throws -> (Sample, Sample) {
        let s = try samples(c, g), (i, j) = try twoLevels(s.map(\.name), first, second)
        // Rows of other groups are not missing; they are not part of the question.
        return (s[i], s[j])
    }

    func answer(_ c: Int, _ level: String?) throws -> Int {
        guard !all[c].levels.isEmpty else { throw TestProblem("“\(all[c].name)” has no values.") }
        return level.flatMap { all[c].levels.firstIndex(of: $0) } ?? all[c].levels.count - 1
    }

    mutating func table(_ a: Int, _ b: Int) -> TestResult.Table {
        let x = all[a].levelIndices, y = all[b].levelIndices
        var counts = [[Double]](repeating: [Double](repeating: 0, count: all[b].levels.count), count: all[a].levels.count)
        for i in keep({ x[$0] != nil && y[$0] != nil }) { counts[x[i]!][y[i]!] += 1 }
        return .init(rows: all[a].levels, columns: all[b].levels, counts: counts)
    }
}
