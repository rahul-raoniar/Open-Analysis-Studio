"""Reference results from Python for the hypothesis tests, with all rows and with the first 40. Prints key,value pairs.

Where SciPy or statsmodels has the test, its own function is used. The others follow their published formulas.
Usage: validate_tests.py <data folder>
"""
import itertools
import sys
import warnings

import numpy as np
import pandas as pd
import scipy.stats as st
import statsmodels.api as sm
import statsmodels.formula.api as smf
import statsmodels.stats.api as sms
from statsmodels.multivariate.manova import MANOVA
from statsmodels.stats.contingency_tables import SquareTable, StratifiedTable, Table2x2, cochrans_q, mcnemar
from statsmodels.stats.diagnostic import acorr_ljungbox, lilliefors, normal_ad
from statsmodels.stats.inter_rater import cohens_kappa
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.multivariate import test_cov_oneway, test_mvmean, test_mvmean_2indep
from statsmodels.stats.oneway import anova_oneway
from statsmodels.stats.proportion import confint_proportions_2indep, proportion_confint, proportions_ztest

warnings.filterwarnings("ignore")
whole = pd.read_csv(sys.argv[1] + "/tests.csv")
Z95 = st.norm.ppf(0.975)
SIDES = {"two.sided": "two-sided", "less": "less", "greater": "greater"}


def tail(cdf, sf, side):
    return {"less": cdf, "greater": sf, "two-sided": min(1, 2 * min(cdf, sf))}[side]


def run(size, d):
    n = len(d)

    def show(key, value):
        print(f"tests.{size}.{key},{float(np.squeeze(value))!r}")

    def stat(test, word, i, value, df=(), p=None):
        show(f"{test}[{word}].stat{i}", value)
        for j, v in enumerate(np.atleast_1d(df)):
            show(f"{test}[{word}].df{i}.{j + 1}", v)
        if p is not None:
            show(f"{test}[{word}].p{i}", p)

    def est(test, i, value, limits=None):
        show(f"{test}.est{i}", value)
        if limits is not None:
            show(f"{test}.lower{i}", limits[0])
            show(f"{test}.upper{i}", limits[1])

    def compare(test, i, difference, s, p, limits=None):
        show(f"{test}.cmp{i}.diff", difference)
        show(f"{test}.cmp{i}.stat", s)
        show(f"{test}.cmp{i}.p", p)
        if limits is not None:
            show(f"{test}.cmp{i}.lower", limits[0])
            show(f"{test}.cmp{i}.upper", limits[1])

    def normal(z, side):
        return tail(st.norm.cdf(z), st.norm.sf(z), side)

    def student(t, df, side):
        return tail(st.t.cdf(t, df), st.t.sf(t, df), side)

    x, visits = d["after"].to_numpy(), d["visits"].to_numpy()
    s = [x[d["group"] == g] for g in "ABC"]
    v3 = [visits[d["group"] == g] for g in "ABC"]
    a, b = s[:2]
    na, nb, sizes = len(a), len(b), np.array([len(v) for v in s])
    before, diff = d["before"].to_numpy(), (d["before"] - d["after"]).to_numpy()
    Y = d[["before", "after", "later"]].to_numpy()
    yes = (d["answer_1"] == "Yes").to_numpy()
    k, small = yes.sum(), size == "small"
    method = "exact" if small else "approx"
    pairs = list(itertools.combinations(range(3), 2))

    def biserial(v):
        r = st.rankdata(abs(v[v != 0]))
        return 2 * r[v[v != 0] > 0].sum() / r.sum() - 1

    def signed(v):
        return st.rankdata(abs(v[v != 0]))[v[v != 0] > 0].sum()

    for word, side in SIDES.items():
        z = (x.mean() - 53) / (7 / n**0.5)
        stat("oneSampleZ", word, 0, z, p=normal(z, side))
        t = st.ttest_1samp(x, 53, alternative=side)
        stat("oneSampleT", word, 0, t.statistic, t.df, t.pvalue)
        stat("signedRank", word, 0, signed(x - 53), p=st.wilcoxon(x - 53, alternative=side, method=method, correction=True).pvalue)
        stat("signedRankTies", word, 0, signed(visits - 1.0), p=st.wilcoxon(visits - 1.0, alternative=side, method="approx", correction=True).pvalue)
        stat("signTest", word, 0, (x > 53).sum(), p=st.binomtest((x > 53).sum(), n, alternative=side).pvalue)
        z, p = proportions_ztest(k, n, 0.4, {"two-sided": "two-sided", "less": "smaller", "greater": "larger"}[side], prop_var=0.4)
        stat("oneProportion", word, 0, z, p=p)
        stat("binomial", word, 0, k, p=st.binomtest(k, n, 0.4, alternative=side).pvalue)
        c = (n - 1) * x.var(ddof=1) / 49
        stat("oneVariance", word, 0, c, n - 1, tail(st.chi2.cdf(c, n - 1), st.chi2.sf(c, n - 1), side))
        total, mean = visits.sum(), 1.6 * n
        chances = st.poisson.pmf(np.arange(5 * int(mean) + 100), mean)
        two = chances[chances <= st.poisson.pmf(total, mean) * (1 + 1e-7)].sum()
        stat("oneRate", word, 0, total, p={"two-sided": two, "less": st.poisson.cdf(total, mean), "greater": st.poisson.sf(total - 1, mean)}[side])
        z = (a.mean() - b.mean()) / (36 / na + 49 / nb) ** 0.5
        stat("twoSampleZ", word, 0, z, p=normal(z, side))
        for name, equal in (("pooledT", True), ("welchT", False)):
            t = st.ttest_ind(a, b, equal_var=equal, alternative=side)
            stat(name, word, 0, t.statistic, t.df, t.pvalue)
        u = st.mannwhitneyu(a, b, alternative=side, method="exact")
        stat("mannWhitney", word, 0, u.statistic, p=u.pvalue)
        u = st.mannwhitneyu(v3[0], v3[1], alternative=side, method="asymptotic")
        stat("mannWhitneyTies", word, 0, u.statistic, p=u.pvalue)
        # SciPy's statistic is positive if the second sample is larger, so the samples and the sides change places.
        w = st.brunnermunzel(b, a, alternative={"less": "greater", "greater": "less"}.get(side, side))
        ra, rb = np.split(st.rankdata(np.r_[a, b]), [na])
        p1, q1 = na * np.var(ra - st.rankdata(a), ddof=1), nb * np.var(rb - st.rankdata(b), ddof=1)
        stat("brunnerMunzel", word, 0, w.statistic, (p1 + q1) ** 2 / (p1**2 / (na - 1) + q1**2 / (nb - 1)), w.pvalue)
        f = a.var(ddof=1) / b.var(ddof=1)
        stat("twoVariances", word, 0, f, (na - 1, nb - 1), tail(st.f.cdf(f, na - 1, nb - 1), st.f.sf(f, na - 1, nb - 1), side))
        r = st.rankdata(np.r_[a, b])
        scores = np.minimum(r, na + nb - r + 1)
        z = (scores[:na].sum() - na * scores.mean()) / (na * nb / (na + nb) * scores.var(ddof=1)) ** 0.5
        stat("ansariBradley", word, 0, scores[:na].sum(), p=normal(-z, side))
        m = st.mood(a, b, alternative=side)
        stat("moodScale", word, 0, m.statistic, p=m.pvalue)
        c1, c2 = v3[0].sum(), v3[1].sum()
        stat("twoRates", word, 0, c1, p=st.binomtest(c1, c1 + c2, na / (na + nb), alternative=side).pvalue)
        t = st.ttest_rel(d["before"], d["after"], alternative=side)
        stat("pairedT", word, 0, t.statistic, t.df, t.pvalue)
        stat("pairedSignedRank", word, 0, signed(diff), p=st.wilcoxon(diff, alternative=side, method=method, correction=True).pvalue)
        stat("pairedSign", word, 0, (diff > 0).sum(), p=st.binomtest((diff > 0).sum(), n, alternative=side).pvalue)
        woman = (d["sex"] == "F").to_numpy()
        c, m = np.array([yes[woman].sum(), yes[~woman].sum()]), np.array([woman.sum(), (~woman).sum()])
        z, p = proportions_ztest(c, m, alternative={"two-sided": "two-sided", "less": "smaller", "greater": "larger"}[side])
        stat("twoProportions", word, 0, z, p=p)
        j = sum((s[q][:, None] < s[r]).sum() for q, r in pairs)
        z = (j - (n**2 - (sizes**2).sum()) / 4) / ((n**2 * (2 * n + 3) - (sizes**2 * (2 * sizes + 3)).sum()) / 72) ** 0.5
        stat("jonckheere", word, 0, z, p=normal(z, side))
        stat("jonckheere", word, 1, j)
        page = st.page_trend_test(Y, method="asymptotic").statistic
        z = (page - 12 * n) / (2 * n) ** 0.5
        stat("page", word, 0, z, p=normal(z, side))
        stat("page", word, 1, page)
        r = st.pearsonr(before, x, alternative=side)
        stat("pearson", word, 0, r.statistic * ((n - 2) / (1 - r.statistic**2)) ** 0.5, n - 2, r.pvalue)
        X = sm.add_constant(d[["other", "visits"]])
        partial = np.corrcoef(sm.OLS(before, X).fit().resid, sm.OLS(x, X).fit().resid)[0, 1]
        t = partial * ((n - 4) / (1 - partial**2)) ** 0.5
        stat("partialCorrelation", word, 0, t, n - 4, student(t, n - 4, side))
        rho = st.spearmanr(before, x, alternative=side)
        stat("spearman", word, 0, rho.statistic * ((n - 2) / (1 - rho.statistic**2)) ** 0.5, n - 2, rho.pvalue)
        for name, other in (("kendall", x), ("kendallTies", visits)):
            tau = st.kendalltau(before, other, alternative=side, method="exact" if small and name == "kendall" else "asymptotic")
            iu = np.triu_indices(n, 1)
            sign = np.sign(before[:, None] - before)[iu] * np.sign(other[:, None] - other)[iu]
            if small and name == "kendall":
                value = (sign > 0).sum()
            else:
                ties = np.unique(other, return_counts=True)[1]
                value = sign.sum() / ((n * (n - 1) * (2 * n + 5) - (ties * (ties - 1) * (2 * ties + 5)).sum()) / 18) ** 0.5
            stat(name, word, 0, value, p=tau.pvalue)
            if word == "two.sided":
                est(name, 0, tau.statistic)
        table = pd.crosstab(d["sex"], d["answer_1"]).to_numpy()
        stat("fisherExact", word, 0, table[0, 0], p=st.fisher_exact(table, alternative=side).pvalue)

    two = "two.sided"
    mean, sd = x.mean(), x.std(ddof=1)
    est("oneSampleZ", 0, mean, (mean - Z95 * 7 / n**0.5, mean + Z95 * 7 / n**0.5))
    est("oneSampleZ", 1, (mean - 53) / 7)
    est("oneSampleT", 0, mean, st.ttest_1samp(x, 0).confidence_interval())
    est("oneSampleT", 1, (mean - 53) / sd)
    est("signedRank", 0, np.median(x))
    est("signedRank", 1, biserial(x - 53))
    est("signedRankTies", 0, np.median(visits))
    est("signedRankTies", 1, biserial(visits - 1.0))
    est("signTest", 0, np.median(x))
    h = 2 * np.arcsin((k / n) ** 0.5) - 2 * np.arcsin(0.4**0.5)
    est("oneProportion", 0, k / n, proportion_confint(k, n, method="wilson"))
    est("oneProportion", 1, h)
    est("binomial", 0, k / n, proportion_confint(k, n, method="beta"))
    est("binomial", 1, h)
    limits = (n - 1) * sd**2 / st.chi2.ppf([0.975, 0.025], n - 1)
    est("oneVariance", 0, sd**2, limits)
    est("oneVariance", 1, sd, limits**0.5)
    total = visits.sum()
    est("oneRate", 0, total / n, (st.gamma.ppf(0.025, total) / n, st.gamma.ppf(0.975, total + 1) / n))
    gap, reach = a.mean() - b.mean(), Z95 * (36 / na + 49 / nb) ** 0.5
    est("twoSampleZ", 0, gap, (gap - reach, gap + reach))
    est("twoSampleZ", 1, gap / 42.5**0.5)
    pooled = (((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2)) ** 0.5
    for name, equal in (("pooledT", True), ("welchT", False)):
        est(name, 0, gap, st.ttest_ind(a, b, equal_var=equal).confidence_interval())
        est(name, 1, gap / pooled)
    for name, first, second in (("mannWhitney", a, b), ("mannWhitneyTies", v3[0], v3[1])):
        u = st.mannwhitneyu(first, second).statistic / (na * nb)
        est(name, 0, u)
        est(name, 1, 2 * u - 1)
    est("brunnerMunzel", 0, st.mannwhitneyu(a, b).statistic / (na * nb))
    f = a.var(ddof=1) / b.var(ddof=1)
    est("twoVariances", 0, f, (f / st.f.ppf(0.975, na - 1, nb - 1), f / st.f.ppf(0.025, na - 1, nb - 1)))
    c1, c2 = v3[0].sum(), v3[1].sum()
    limits = np.array(proportion_confint(c1, c1 + c2, method="beta"))
    est("twoRates", 0, c1 / na / (c2 / nb), limits / (1 - limits) * nb / na)
    est("pairedT", 0, diff.mean(), st.ttest_1samp(diff, 0).confidence_interval())
    est("pairedT", 1, diff.mean() / diff.std(ddof=1))
    est("pairedSignedRank", 0, np.median(diff))
    est("pairedSignedRank", 1, biserial(diff))
    est("pairedSign", 0, np.median(diff))
    q = c / m
    est("twoProportions", 0, q[0] - q[1], confint_proportions_2indep(c[0], m[0], c[1], m[1], method="wald"))
    est("twoProportions", 1, q[0])
    est("twoProportions", 2, q[1])
    est("twoProportions", 3, 2 * np.arcsin(q[0] ** 0.5) - 2 * np.arcsin(q[1] ** 0.5))
    D = sms.DescrStatsW
    for name, result, df, value, limits in (
        ("oneSampleEquivalence", D(x).ttost_mean(50, 56), n - 1, mean, D(x).tconfint_mean(0.1)),
        ("twoSampleEquivalence", sms.ttost_ind(a, b, -3, 3, usevar="unequal"), None, gap, sms.CompareMeans(D(a), D(b)).tconfint_diff(0.1, usevar="unequal")),
        ("pairedEquivalence", D(diff).ttost_mean(-3, 3), n - 1, diff.mean(), D(diff).tconfint_mean(0.1))):
        parts = sorted(result[1:], key=lambda r: -r[1])
        for i, r in enumerate(parts):
            stat(name, two, i, r[0], r[2] if df is None else df, r[1])
        est(name, 0, value, limits)

    counts = d["site"].value_counts().sort_index().to_numpy()
    c = st.chisquare(counts, np.array([0.3, 0.3, 0.4]) * n)
    stat("goodnessOfFit", two, 0, c.statistic, 2, c.pvalue)
    ks = st.ks_2samp(a, b, method="exact")
    stat("twoSampleKS", two, 0, ks.statistic, p=ks.pvalue)
    T = pd.crosstab(d["answer_1"], d["answer_2"]).to_numpy()
    c = mcnemar(T, exact=False, correction=True)
    stat("mcNemar", two, 0, c.statistic, 1, c.pvalue)
    stat("mcNemar", two, 1, T[0, 1], p=mcnemar(T, exact=True).pvalue)
    raters = pd.crosstab(d["rater_1"], d["rater_2"]).to_numpy()
    c = SquareTable(raters, shift_zeros=False).symmetry()
    stat("mcNemarBowker", two, 0, c.statistic, c.df, c.pvalue)
    fit = smf.ols("after ~ group", d).fit()
    A = sm.stats.anova_lm(fit)
    between, within, error = A["sum_sq"].iloc[0], A["sum_sq"].iloc[1], A["mean_sq"].iloc[1]
    stat("anova", two, 0, A["F"].iloc[0], (2, n - 3), A["PR(>F)"].iloc[0])
    est("anova", 0, between / (between + within))
    est("anova", 1, max(0, (between - 2 * error) / (between + within + error)))
    tukey = st.tukey_hsd(*s)
    limits = tukey.confidence_interval(0.95)
    # Games and Howell: the same distribution, with the variances and degrees of freedom of each pair.
    w = anova_oneway(s, use_var="unequal")
    stat("welchAnova", two, 0, w.statistic, w.df, w.pvalue)
    for i, (q, r) in enumerate(pairs):
        gap = s[q].mean() - s[r].mean()
        compare("anova", i, gap, abs(gap) / (error / 2 * (1 / sizes[q] + 1 / sizes[r])) ** 0.5, tukey.pvalue[q, r], (limits.low[q, r], limits.high[q, r]))
        t = st.ttest_ind(s[q], s[r], equal_var=False)
        se = abs(gap / t.statistic) / 2**0.5
        reach = st.studentized_range.ppf(0.95, 3, t.df) * se
        compare("welchAnova", i, gap, abs(gap) / se, st.studentized_range.sf(abs(gap) / se, 3, t.df), (gap - reach, gap + reach))
    A = sm.stats.anova_lm(smf.ols("after ~ C(group) * C(sex)", d).fit(), typ=2)
    rest = A.loc["Residual"]
    for i, term in enumerate(("C(group)", "C(sex)", "C(group):C(sex)")):
        stat("twoWayAnova", two, i, A.loc[term, "F"], (A.loc[term, "df"], rest["df"]), A.loc[term, "PR(>F)"])
        est("twoWayAnova", i, A.loc[term, "sum_sq"] / (A.loc[term, "sum_sq"] + rest["sum_sq"]))
    for name, groups in (("kruskalWallis", s), ("kruskalWallisTies", v3)):
        c = st.kruskal(*groups)
        stat(name, two, 0, c.statistic, 2, c.pvalue)
        est(name, 0, c.statistic / (n - 1))
        everything = np.concatenate(groups)
        means = [v.mean() for v in np.split(st.rankdata(everything), np.cumsum(sizes)[:-1])]
        ties = np.unique(everything, return_counts=True)[1].astype(float)
        spread = n * (n + 1) / 12 - (ties**3 - ties).sum() / (12 * (n - 1))
        z = [(means[q] - means[r]) / (spread * (1 / sizes[q] + 1 / sizes[r])) ** 0.5 for q, r in pairs]
        p = multipletests(2 * st.norm.sf(np.abs(z)), method="holm")[1]
        for i, (q, r) in enumerate(pairs):
            compare(name, i, means[q] - means[r], z[i], p[i])
    c = st.median_test(*s, correction=False)
    stat("medianTest", two, 0, c.statistic, 2, c.pvalue)

    long = pd.DataFrame({"y": Y.ravel(), "row": np.repeat(range(n), 3), "col": np.tile(range(3), n)})
    f = sm.stats.AnovaRM(long, "y", "row", ["col"]).fit().anova_table.iloc[0]
    C = np.linalg.qr(np.c_[np.ones(3), np.eye(3)[:, :2]])[0][:, 1:]
    W = C.T @ np.cov(Y.T) @ C
    eps = np.trace(W) ** 2 / (2 * (W * W).sum())
    F, d2 = f["F Value"], 2 * (n - 1)
    stat("repeatedAnova", two, 0, F, (2 * eps, d2 * eps), st.f.sf(F, 2 * eps, d2 * eps))
    stat("repeatedAnova", two, 1, F, (2, d2), f["Pr > F"])
    lam = np.linalg.det(W) / (np.trace(W) / 2) ** 2
    # With two contrasts the second term of the approximation is zero.
    z = -(n - 1 - 12 / 12) * np.log(lam)
    stat("repeatedAnova", two, 2, lam, p=st.chi2.sf(z, 2))
    est("repeatedAnova", 0, 2 * F / (2 * F + d2))
    est("repeatedAnova", 1, eps)
    t = [st.ttest_rel(Y[:, q], Y[:, r]) for q, r in pairs]
    p = multipletests([v.pvalue for v in t], method="holm")[1]
    for i, (q, r) in enumerate(pairs):
        compare("repeatedAnova", i, (Y[:, q] - Y[:, r]).mean(), t[i].statistic, p[i])
    c = st.friedmanchisquare(*Y.T)
    stat("friedman", two, 0, c.statistic, 2, c.pvalue)
    est("friedman", 0, c.statistic / (2 * n))
    S = st.rankdata(np.ptp(Y, axis=1))[:, None] * (st.rankdata(Y, axis=1) - 2)
    top = (S.sum(axis=0) ** 2).sum() / n
    f = (n - 1) * top / ((S**2).sum() - top)
    stat("quade", two, 0, f, (2, d2), st.f.sf(f, 2, d2))

    T = pd.crosstab(d["answer_1"], d["group"]).to_numpy()
    c = st.chi2_contingency(T, correction=False)
    stat("severalProportions", two, 0, c.statistic, c.dof, c.pvalue)
    est("severalProportions", 0, (c.statistic / n) ** 0.5)
    share = T[1] / T.sum(axis=0)
    weight = T.sum(axis=0) / (share_all := T[1].sum() / n) / (1 - share_all)
    line = sm.WLS(share, sm.add_constant([1.0, 2.0, 3.0]), weight).fit()
    c = line.ess
    stat("proportionTrend", two, 0, c, 1, st.chi2.sf(c, 1))
    for i in range(3):
        est("severalProportions", i + 1, share[i])
        est("proportionTrend", i, share[i])
    A = (d[["answer_1", "answer_2", "answer_3"]] == "Yes").to_numpy(int)
    c = cochrans_q(A)
    stat("cochranQ", two, 0, c.statistic, c.df, c.pvalue)
    for i in range(3):
        est("cochranQ", i, A[:, i].mean())
    for name, centre in (("levene", "mean"), ("brownForsythe", "median")):
        c = st.levene(*s, center=centre)
        stat(name, two, 0, c.statistic, (2, n - 3), c.pvalue)
    for name, function in (("bartlett", st.bartlett), ("fligner", st.fligner)):
        c = function(*s)
        stat(name, two, 0, c.statistic, 2, c.pvalue)
    T = pd.crosstab(d["site"], d["group"]).to_numpy()
    c = st.chi2_contingency(T, correction=False)
    v = (c.statistic / (2 * n)) ** 0.5
    stat("chiSquared", two, 0, c.statistic, c.dof, c.pvalue)
    est("chiSquared", 0, v)
    c = st.chi2_contingency(T, correction=False, lambda_="log-likelihood")
    stat("gTest", two, 0, c.statistic, c.dof, c.pvalue)
    est("gTest", 0, v)
    for name, T in (("", T), ("Strong", pd.crosstab(d["rater_1"], d["rater_2"]).to_numpy())):
        c = st.chi2_contingency(T, correction=False)
        stat("cramersV" + name, two, 0, c.statistic, c.dof, c.pvalue)
        est("cramersV" + name, 0, st.contingency.association(T, "cramer"))
        (r, q), phi = T.shape, c.statistic / n
        phi = max(0, phi - (r - 1) * (q - 1) / (n - 1))
        est("cramersV" + name, 1, (phi / min(r - (r - 1) ** 2 / (n - 1) - 1, q - (q - 1) ** 2 / (n - 1) - 1)) ** 0.5)
        c = st.chi2_contingency(T, correction=False, lambda_="log-likelihood")
        stat("theilsU" + name, two, 0, c.statistic, c.dof, c.pvalue)

        def shares(P):
            rows, columns = st.entropy(P.sum(axis=1)), st.entropy(P.sum(axis=0))
            both = rows + columns - st.entropy(P.ravel())
            return np.array([2 * both / (rows + columns), both / rows, both / columns])

        # Limits from complex steps through the entropies and the multinomial variance of the counts.
        def exact(P):
            def h(v):
                v = v[v.real > 0]
                v = v / v.sum()
                return -(v * np.log(v)).sum()
            rows, columns = h(P.sum(axis=1)), h(P.sum(axis=0))
            both = rows + columns - h(P.ravel())
            return np.array([2 * both / (rows + columns), both / rows, both / columns])

        variance = 0
        for i, j in zip(*np.nonzero(T)):
            P = T.astype(complex)
            P[i, j] += 1e-30j
            variance = variance + T[i, j] * (exact(P).imag / 1e-30) ** 2
        for i, (u, se) in enumerate(zip(shares(T.astype(float)), variance**0.5)):
            est("theilsU" + name, i, u, (max(0, u - Z95 * se), min(1, u + Z95 * se)))
    t = Table2x2(table)
    est("fisherExact", 0, t.oddsratio, t.oddsratio_confint())
    est("fisherExact", 1, t.riskratio, t.riskratio_confint())
    strata = [pd.crosstab(e["sex"], e["answer_1"]).to_numpy() for _, e in d.groupby("site")]
    t = StratifiedTable([v.astype(float) for v in strata])
    # The continuity correction is left out if the difference is smaller than it, as in R.
    distance = sum(v[0, 0] - v[0].sum() * v[:, 0].sum() / v.sum() for v in strata)
    c = t.test_null_odds(correction=bool(abs(distance) >= 0.5))
    stat("mantelHaenszel", two, 0, c.statistic, 1, c.pvalue)
    est("mantelHaenszel", 0, t.oddsratio_pooled, t.oddsratio_pooled_confint())
    c = cohens_kappa(raters)
    stat("kappa", two, 0, c.z_value, p=c.pvalue_two_sided)
    est("kappa", 0, c.kappa, (c.kappa_low, c.kappa_upp))

    w = st.shapiro(x)
    stat("shapiroWilk", two, 0, w.statistic, p=w.pvalue)
    for name, values in (("", x), ("Skewed", d["months"].to_numpy(float))):
        v, p = normal_ad(values)
        stat("andersonDarling" + name, two, 0, v, p=p)
        z = np.sort((values - values.mean()) / values.std(ddof=1))
        v = st.kstest(z, "norm").statistic
        kd, nd = (v * (n / 100) ** 0.49, 100) if n > 100 else (v, n)
        p = np.exp(-7.01256 * kd**2 * (nd + 2.78019) + 2.99587 * kd * (nd + 2.78019) ** 0.5 - 0.122119 + 0.974598 / nd**0.5 + 1.67997 / nd)
        stat("lilliefors" + name, two, 0, lilliefors(values)[0], p=p if p <= 0.1 else None)
        c = st.jarque_bera(values)
        stat("jarqueBera" + name, two, 0, c.statistic, 2, c.pvalue)
        c = st.normaltest(values)
        stat("dagostino" + name, two, 0, c.statistic, 2, c.pvalue)
        for i, function in enumerate((st.skewtest, st.kurtosistest)):
            stat("dagostino" + name, two, i + 1, function(values).statistic, p=function(values).pvalue)
        for test in ("jarqueBera", "dagostino"):
            est(test + name, 0, st.skew(values))
            est(test + name, 1, st.kurtosis(values))
    z, p = sm.stats.runstest_1samp(x, cutoff="median", correction=False)
    stat("runs", two, 0, z, p=p)
    stat("runs", two, 1, 1 + (np.diff((x > np.median(x)).astype(int)) != 0).sum())
    c = acorr_ljungbox(x, [5]).iloc[0]
    stat("ljungBox", two, 0, c["lb_stat"], 5, c["lb_pvalue"])

    M = d[["before", "after", "other"]].to_numpy()
    t = test_mvmean(M, [50, 53, 20])
    stat("hotellingOne", two, 0, t.statistic, t.df, t.pvalue)
    stat("hotellingOne", two, 1, t.t2)
    parts = [M[d["group"] == g] for g in "ABC"]
    t = test_mvmean_2indep(parts[0], parts[1])
    stat("hotellingTwo", two, 0, t.statistic, t.df, t.pvalue)
    stat("hotellingTwo", two, 1, t.t2)
    r = st.pearsonr(before, x)
    est("pearson", 0, r.statistic, r.confidence_interval())
    est("partialCorrelation", 0, partial, np.tanh(np.arctanh(partial) + np.array([-1, 1]) * Z95 / (n - 5) ** 0.5))
    est("spearman", 0, st.spearmanr(before, x).statistic)
    table = MANOVA.from_formula("before + after + other ~ group", d).mv_test().results["group"]["stat"]
    for i, name in enumerate(("Pillai's trace", "Wilks' lambda")):
        r = table.loc[name]
        stat("manova", two, i, r["F Value"], (r["Num DF"], r["Den DF"]), r["Pr > F"])
        stat("manova", two, i + 2, r["Value"])
    c = test_cov_oneway([np.cov(v.T) for v in parts], sizes)
    stat("boxM", two, 0, c.statistic_chi2, c.df_chi2, c.pvalue_chi2)
    stat("boxM", two, 1, c.statistic_base)
    v = -(n - 1 - 11 / 6) * np.log(np.linalg.det(np.corrcoef(M.T)))
    stat("bartlettSphericity", two, 0, v, 3, st.chi2.sf(v, 3))
    c, p = sm.duration.survdiff(d["months"], d["relapse"] == "Yes", d["group"])
    stat("logRank", two, 0, c, 2, p)


run("all", whole)
run("small", whole.iloc[:40])
