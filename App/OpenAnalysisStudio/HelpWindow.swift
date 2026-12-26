import OASModels
import SwiftUI

enum HelpTopic: String, CaseIterable, Identifiable {
    case start, data, models, results, otherSoftware

    var id: Self { self }

    var title: LocalizedStringResource {
        switch self {
        case .start: "Getting started"
        case .data: "Preparing your data"
        case .models: "Choosing a model"
        case .results: "Reading the results"
        case .otherSoftware: "Other software"
        }
    }

    var symbol: String {
        switch self {
        case .start: "play.circle"
        case .data: "tablecells"
        case .models: "function"
        case .results: "chart.bar.xaxis"
        case .otherSoftware: "arrow.left.arrow.right"
        }
    }
}

/// What the Help window shows. Every way of opening it goes through `show`.
struct HelpState {
    private(set) var topic = HelpTopic.start
    /// Changes each time a page is asked for, even the page already shown, so that a search ends.
    private(set) var requests = 0

    mutating func show(_ topic: HelpTopic) {
        self.topic = topic
        requests += 1
    }
}

struct HelpWindow: View {
    static let id = "help"
    @Binding var state: HelpState
    /// Kept here because a redraw of the whole app at each letter would lose fast typing.
    @State private var query = ""

    private var isSearching: Bool { !query.trimmingCharacters(in: .whitespaces).isEmpty }

    var body: some View {
        NavigationSplitView {
            List(HelpTopic.allCases, selection: Binding(
                get: { isSearching ? nil : state.topic },
                set: { if let topic = $0 { state.show(topic) } })) { topic in
                Label { Text(topic.title) } icon: { Image(systemName: topic.symbol) }
            }
            .navigationSplitViewColumnWidth(min: 190, ideal: 210, max: 260)
        } detail: {
            if isSearching {
                HelpResults(matches: HelpEntry.matches(query), query: query) { state.show($0) }
            } else {
                HelpScroll {
                    Text(state.topic.title).font(.largeTitle.bold())
                    HelpPage(topic: state.topic)
                }
                .id(state.topic)
            }
        }
        .searchable(text: $query, placement: .sidebar, prompt: "Search Help")
        .onChange(of: state.requests) { query = "" }
    }
}

private struct HelpScroll<Content: View>: View {
    @ViewBuilder let content: Content

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 22) { content }
                .frame(maxWidth: 640, alignment: .leading)
                .padding(28)
                .frame(maxWidth: .infinity, alignment: .leading)
                .textSelection(.enabled)
        }
    }
}

private struct HelpResults: View {
    let matches: [HelpEntry.Match]
    let query: String
    let show: (HelpTopic) -> Void

    var body: some View {
        if matches.isEmpty {
            ContentUnavailableView.search(text: query)
        } else {
            HelpScroll {
                Text(matches.count == 1 ? "1 result" : "\(matches.count) results").font(.largeTitle.bold())
                ForEach(matches) { match in
                    VStack(alignment: .leading, spacing: 6) {
                        HelpSection(entry: match.entry)
                        Button { show(match.topic) } label: {
                            Label { Text(match.topic.title) } icon: { Image(systemName: match.topic.symbol) }
                        }
                        .buttonStyle(.link)
                        .font(.callout)
                    }
                }
            }
        }
    }
}

/// One Help command per topic. They open the same window.
struct HelpCommands: View {
    @Binding var state: HelpState
    @Environment(\.openWindow) private var openWindow

    var body: some View {
        Button("Open Analysis Studio Help") { show(.start) }.keyboardShortcut("?")
        Divider()
        ForEach(HelpTopic.allCases.filter { $0 != .start }) { item in
            Button { show(item) } label: { Text(item.title) }
        }
    }

    private func show(_ topic: HelpTopic) {
        state.show(topic)
        openWindow(id: HelpWindow.id)
    }
}

/// A heading with its paragraph: the unit that pages are made of and that search finds.
struct HelpEntry {
    struct Match: Identifiable {
        let id: Int
        let topic: HelpTopic
        let entry: HelpEntry
    }

    let title: LocalizedStringResource
    let text: LocalizedStringResource

    init(_ title: LocalizedStringResource, _ text: LocalizedStringResource) {
        self.title = title
        self.text = text
    }

    /// The entries that contain every word of `query`, those with all of them in the title first.
    static func matches(_ query: String) -> [Match] {
        let words = query.split(whereSeparator: \.isWhitespace)
        func holds(_ text: String) -> Bool { words.allSatisfy { text.localizedStandardContains($0) } }
        let found = HelpTopic.allCases.flatMap { topic in topic.searchEntries.map { (topic, $0) } }.enumerated().compactMap { i, item in
            let title = String(localized: item.1.title)
            let text = String(localized: item.1.text).replacing("**", with: "")
            return holds(title + " " + text) ? (match: Match(id: i, topic: item.0, entry: item.1), isInTitle: holds(title)) : nil
        }
        return (found.filter(\.isInTitle) + found.filter { !$0.isInTitle }).map(\.match)
    }
}

private extension HelpTopic {
    /// The sections of the page.
    var entries: [HelpEntry] {
        switch self {
        case .start: HelpEntry.start
        case .data: HelpEntry.data
        case .models: HelpEntry.models
        case .results: HelpEntry.results
        case .otherSoftware: HelpEntry.otherSoftware
        }
    }

    /// Also the parts of a page that are laid out in their own way.
    var searchEntries: [HelpEntry] {
        switch self {
        case .models:
            entries + OutcomeType.allCases.flatMap(\.families).map { HelpEntry($0.title, $0.advice) }
        default: entries
        }
    }
}

private struct HelpPage: View {
    let topic: HelpTopic

    var body: some View {
        ForEach(topic.entries.indices, id: \.self) { HelpSection(entry: topic.entries[$0]) }
        if topic == .models { ModelAdvice() }
    }
}

private struct HelpSection: View {
    let entry: HelpEntry

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(entry.title).font(.headline)
            Text(entry.text).lineSpacing(3).fixedSize(horizontal: false, vertical: true)
        }
    }
}

private extension HelpEntry {
    static let start = [
        HelpEntry("1. Open your data", "Choose **File > Open Data File** (⌘O) and pick an Excel .xlsx or a CSV file. The first row must hold the variable names, with one observation in each row below. To use other data, click **Change File** above the table, or **Remove** to start again. Both clear the current model, and neither changes the file on your Mac."),
        HelpEntry("2. Check the variable types", "The Data Types screen shows what each column was read as. Change any type that is wrong, such as a severity code of 1, 2, 3 that was read as a number."),
        HelpEntry("3. Look at the numbers", "The Descriptive Statistics screen summarises every variable. Look for impossible values, such as a speed of 999, before you fit a model."),
        HelpEntry("4. Fit a model", "On the Model screen, open a group with **+** and select a model. Then choose the outcome and the explanatory variables, and click **Fit Model**. Select several models of the group to compare them. If something is missing, the bar at the bottom says what. **Stop** ends a fit that takes too long."),
        HelpEntry("5. Read the results", "The Results screen has the coefficients, tests, marginal effects where they apply, plots, and a form for predictions. After a comparison it shows the ranking first. Click **Open** to see one model, and **Back to Comparison** to return."),
        HelpEntry("Finding help", "Click the **?** icon at the top right of the main window to open the page for the screen you are on, or press ⌘?. To look something up, type in **Search Help** at the top of this window. Model names work too."),
        HelpEntry("Your file is safe", "The app only reads your file. It never changes it, and your data stays on this Mac."),
    ]

    static let data = [
        HelpEntry("Changing a type", "Use the menu on each card of the Data Types screen. The app offers only types that the column's values allow. A link on the card takes you back to the type it found."),
        HelpEntry("Numeric", "Measurements and counts, such as speed or the number of crashes."),
        HelpEntry("Binary", "Exactly two values, such as Yes and No, or 0 and 1."),
        HelpEntry("Categorical", "Several named groups. In a model, each category is compared with a reference category, which you can change on the Model screen."),
        HelpEntry("Ordered categories", "Some categories look ordered, such as injury severity. The app never decides the order for you. You set it yourself when you choose an ordered model."),
        HelpEntry("Descriptive statistics", "They use every value that is present in a column, so they can cover more rows than a model does. Quartiles are interpolated as in R, Python and Excel. Skewness is 0 for a symmetric variable and positive for one with a long right tail."),
        HelpEntry("CSV files", "Values can be separated by commas, semicolons or tabs. Put text that contains the separator in quotation marks. Write numbers without thousands separators, as 12000 and not 12,000. Write dates as 2024-03-01: other forms, such as 03/01/2024, mean different days in different countries, so they are read as text."),
        HelpEntry("Missing values", "Leave the cell empty. Rows with a missing value in any variable the model uses are left out, and the Results screen shows how many rows were used."),
    ]

    static let models = [
        HelpEntry("Start from the outcome", "The kind of outcome you want to explain decides which models fit."),
        HelpEntry("Compare models", "Select two or more models in a group, choose the outcome and variables once, and click **Compare**. Each model is fitted and ranked, and a progress bar shows how many are done. Only one group can be used at a time, because models of different kinds of outcome cannot be compared. Click **Clear** to use another group. Zero-inflated models and heterogeneous CMP have a second list of variables: for the extra zeros, and for the dispersion. A row with a missing value in any chosen variable is left out of every model, so that the ranking is fair."),
        HelpEntry("Random effects", "Use a random intercept when several rows come from the same site, driver or other group. Rows of one group are alike, and ignoring that usually makes standard errors too small. Open **Random effects** on the Model screen, select **Random intercept**, and choose the variable that names the groups. It is available for logit, probit, Poisson, negative binomial, Poisson–Lindley, ordered logit, ordered probit, exponential, Weibull, log-normal and log-logistic models. The groups need several rows each, and with fewer than about 20 groups the results are less reliable. If the groups do not differ, the app tells you to use the model without random effects."),
        HelpEntry("Models that are not ranked", "A model that does not suit the data is listed below the ranking with the reason. Cox is always listed there, because its likelihood is on a different scale. CMP and heterogeneous CMP often are for crash data: they cannot describe counts that vary much more than Poisson, and then they have no estimate at all. Negative binomial can."),
    ]

    static let results = [
        HelpEntry("Coefficient", "The change in the model's scale for a one-unit increase in a numeric variable, or for moving from the reference category to the one shown. The sign gives the direction. For most models the size is easier to read from the ratio or the marginal effect."),
        HelpEntry("Ratios", "Odds, rate, time and hazard ratios multiply. 1.20 means 20% higher and 0.80 means 20% lower, with the other variables held fixed."),
        HelpEntry("p-value and 95% interval", "A small p-value means the data would be surprising if the variable had no effect. It does not say that the effect is large or important. The interval shows the range of effects that fit the data."),
        HelpEntry("Average marginal effects", "The average change in the probability or the expected count, in the outcome's own units. They are often the clearest numbers to report."),
        HelpEntry("Random intercept", "Coefficients compare rows of the same group. For binary and ordered outcomes, odds ratios over all groups together are closer to 1 than those within a group; for counts and durations the ratios are the same. Marginal effects and predictions are averaged over the groups, so they describe the whole population. The standard deviation between groups shows how much the groups differ. The intraclass correlation is the share of the unexplained variance that lies between them. Counts have none, because their variance depends on the mean."),
        HelpEntry("Random intercept for durations", "It is a shared frailty on the log-time scale: every duration in a group is multiplied by the same factor, so some groups have longer durations throughout. Its standard deviation is on the scale of log time. Programs with frailty models often put the frailty on the hazard instead; for a Weibull model with a log-normal frailty, multiply this standard deviation by the shape p to get theirs. The predicted duration is the median over all groups."),
        HelpEntry("Extra zeros and dispersion", "Zero-inflated models have a second table for the chance that a row is zero for a separate reason. Heterogeneous CMP has one for the dispersion. A variable can appear in both parts. Marginal effects and predictions combine them."),
        HelpEntry("AIC and BIC", "Use them to compare models of the same outcome on the same rows. Lower is better."),
        HelpEntry("Comparing models", "A comparison fits every selected model with the same variables and the same rows, then ranks them. AIC and BIC reward fit and penalise extra parameters, BIC more strongly. The log-likelihood has no penalty, so it favours models with more parameters. An AIC difference below about 2 is too small to prefer one model. A better rank does not make a model right: check that its results and plots make sense too."),
        HelpEntry("Each variable", "A likelihood ratio test (F test in linear regression) of the whole variable, with all its categories together. Use it, not single categories, to decide whether a categorical variable matters."),
        HelpEntry("VIF", "How much a variable overlaps with the others. Above 5 to 10, its coefficient is hard to separate from theirs."),
        HelpEntry("Association, not cause", "In observational data such as crash records, an effect may come from something that was not measured."),
    ]

    static let otherSoftware = [
        HelpEntry("How the results were checked", "Every model is compared with R and Python on the same data, number by number. No package used for these checks has the two Lindley models, so they were compared with likelihoods written separately in R and Python."),
        HelpEntry("Why numbers can differ", "Statistics programs define a few things differently. If a result here does not match another program, look for one of the reasons below."),
        HelpEntry("Tied durations in Cox", "This app uses Efron's method, as R does. Some programs use Breslow's by default, so their results can differ slightly."),
        HelpEntry("Exponential and Weibull", "This app shows effects on the duration, so a positive coefficient means a longer one. Some programs show effects on the hazard instead, where a positive coefficient means a shorter one. Log-likelihoods of duration models can also differ by a constant, and then AIC and BIC differ too."),
        HelpEntry("AIC and BIC in linear regression", "This app counts the error variance as a parameter, as R does. Programs that leave it out show an AIC that is lower by 2."),
        HelpEntry("Mixed effects", "This app uses maximum likelihood. Some programs use REML by default, which gives slightly different variances."),
        HelpEntry("Random intercept", "The app integrates over the random intercept until the result no longer changes. Many programs use an approximation by default, such as the Laplace method of R's lme4, or a fixed number of points. Ask them for more points, such as nAGQ = 25 in lme4, before you compare."),
        HelpEntry("Dispersion in CMP", "Here ν above 1 means less variation than Poisson. Some programs report 1/ν instead."),
        HelpEntry("Quartiles", "They follow the rule used by R, Python and Excel. Other rules give slightly different values."),
        HelpEntry("NB–Lindley and Bayesian studies", "The Lindley parameter θ and the constant both set the average count, and data can hardly tell them apart. Bayesian studies handle this with a prior that keeps the Lindley mean near 1. This app holds it at exactly 1, which makes θ = √2, and estimates everything else by maximum likelihood."),
        HelpEntry("Reference categories", "The app starts with the first category. A program that starts with another one shows different coefficients for the same model. Change the reference on the Model screen."),
    ]
}

private struct ModelAdvice: View {
    var body: some View {
        ForEach(OutcomeType.allCases, id: \.self) { type in
            VStack(alignment: .leading, spacing: 8) {
                OutcomeTypeLabel(type: type).font(.headline)
                ForEach(type.families, id: \.self) { family in
                    VStack(alignment: .leading, spacing: 2) {
                        Text(family.title).fontWeight(.medium)
                        Text(family.advice).lineSpacing(3).fixedSize(horizontal: false, vertical: true)
                    }
                }
            }
        }
    }
}

private extension ModelFamily {
    var advice: LocalizedStringResource {
        switch self {
        case .linear: "For a measurement such as speed, when each row is independent of the others."
        case .mixed: "For measurements taken several times at the same site or on the same driver. Rows from one group are alike, and ignoring that usually makes standard errors too small. Each group gets its own random intercept."
        case .logit: "For an outcome with two values. Results can be read as odds ratios."
        case .probit: "Like logit, but with normal errors. The two usually lead to the same conclusions."
        case .poisson: "For counts. It assumes the variance equals the mean. Add an exposure, such as segment length, to model rates."
        case .negativeBinomial: "For counts that vary more than Poisson allows, which is common for crashes. If the app finds no extra variation, it tells you to use Poisson."
        case .poissonLindley: "For counts with many zeros and a long tail. The extra variation is fixed by the mean instead of estimated, so it suits some data very well and other data badly. Compare its AIC with negative binomial."
        case .negativeBinomialLindley: "Negative binomial–Lindley. For crash data with a great many zeros and a few very large counts. It adds a Lindley-distributed effect to the negative binomial, so it always assumes strong extra variation. If your data have less, the app tells you to use a simpler model. Compare its AIC with negative binomial."
        case .zeroInflatedPoisson: "For counts with more zeros than Poisson expects. It assumes some rows are zero for a separate reason, so use it only when such a reason makes sense. You can choose variables that explain it."
        case .zeroInflatedNegativeBinomial: "Zero-inflated, for counts that also vary more than Poisson allows. Compare its AIC with the plain negative binomial, which often explains many zeros on its own."
        case .cmp: "Conway–Maxwell–Poisson. For counts that vary less than Poisson allows, which negative binomial cannot describe, and also for moderate extra variation. It is slower than the other count models."
        case .heterogeneousCMP: "CMP in which the dispersion depends on variables you choose, for example when counts at signalised sites are steadier than elsewhere."
        case .orderedLogit: "For categories from low to high. It assumes each variable has the same effect at every step of the scale. The app does not test that yet."
        case .orderedProbit: "Like ordered logit, but with normal errors."
        case .multinomial: "For categories with no order, or when the ordered models' assumption looks wrong. It estimates a separate set of coefficients for each category except the base. It assumes that the odds between two categories do not depend on the others."
        case .exponential: "The simplest duration model. It assumes the chance of ending does not depend on how long the duration has lasted, which is rarely true. It can predict a median duration."
        case .logNormal: "For durations whose chance of ending first rises and then falls, as is common for incident clearance. Compare its AIC with the other duration models."
        case .logLogistic: "Similar to log-normal, but it allows for more very long durations."
        case .weibull: "For durations such as incident clearance time. It assumes the chance of ending rises or falls steadily over time, and it can predict a median duration."
        case .cox: "For durations, without assuming a shape over time. It assumes that hazard ratios stay constant over time. The app does not test that yet."
        }
    }
}
