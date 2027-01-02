"""The true parameters behind data/distributions.csv, in the order and form of the app. Each column is drawn from one distribution."""
TRUTH = {
    "normal": (12, 3), "studentT": (5, 2, 3.5), "logistic": (-3, 1.5), "laplace": (1, 2), "cauchy": (0.5, 1.2),
    "gumbelMaximum": (20, 4), "gumbelMinimum": (20, 4), "generalizedExtremeValue": (10, 2, 0.2), "skewNormal": (2, 3, 4),
    "uniform": (-2, 7), "johnsonSU": (1, 2, -0.8, 1.4), "hyperbolicSecant": (4, 1.5), "asymmetricLaplace": (3, 2, 0.6),
    "exponentiallyModifiedNormal": (10, 1, 2.5), "generalizedLogistic": (1, 2, 0.4),
    "exponential": (4,), "gamma": (2.5, 3), "weibull": (1.8, 10), "lognormal": (1.2, 0.6), "logLogistic": (3, 5),
    "inverseGaussian": (4, 9), "rayleigh": (3,), "pareto": (1.5, 2.5), "burr": (3, 0.7, 5), "halfNormal": (2,), "maxwell": (2,),
    "dagum": (4, 0.5, 6), "generalizedGamma": (0.6, 2.5, 8), "inverseGamma": (4, 9), "frechet": (2.5, 3), "nakagami": (1.6, 4),
    "birnbaumSaunders": (0.7, 5), "gompertz": (0.3, 4), "exponentiatedWeibull": (0.5, 2.5, 6), "levy": (2,), "chiSquared": (5,),
    "generalizedPareto": (0.25, 3), "foldedNormal": (2, 1.5), "halfCauchy": (2,), "halfLogistic": (3,), "pearsonVI": (3, 4, 5),
    "beta": (2, 5), "kumaraswamy": (2, 3), "logitNormal": (0.5, 1),
    "poisson": (3.5,), "negativeBinomial": (2, 5), "geometric": (0.3,), "binomial": (8, 0.4), "zeroInflatedPoisson": (4, 0.3),
    "zeroInflatedNegativeBinomial": (4, 6, 0.25), "logarithmic": (0.8,), "zeta": (2.5,), "yuleSimon": (2.5,),
    "zeroTruncatedPoisson": (2,), "discreteUniform": (1, 6),
}


def frozen(kind, p):
    """The distribution of scipy.stats with the parameters of the app. None for those that scipy does not have."""
    import scipy.stats as st
    p = [float(v) for v in p]
    simple = {"normal": st.norm, "logistic": st.logistic, "laplace": st.laplace, "cauchy": st.cauchy, "gumbelMaximum": st.gumbel_r,
              "gumbelMinimum": st.gumbel_l, "hyperbolicSecant": st.hypsecant}
    last = {"studentT": st.t, "skewNormal": st.skewnorm, "asymmetricLaplace": st.laplace_asymmetric, "generalizedLogistic": st.genlogistic}
    scaled = {"exponential": st.expon, "gamma": st.gamma, "weibull": st.weibull_min, "logLogistic": st.fisk, "rayleigh": st.rayleigh,
              "burr": st.burr12, "halfNormal": st.halfnorm, "maxwell": st.maxwell, "dagum": st.burr, "generalizedGamma": st.gengamma,
              "inverseGamma": st.invgamma, "frechet": st.invweibull, "nakagami": st.nakagami, "birnbaumSaunders": st.fatiguelife,
              "gompertz": st.gompertz, "exponentiatedWeibull": st.exponweib, "levy": st.levy, "generalizedPareto": st.genpareto,
              "halfCauchy": st.halfcauchy, "halfLogistic": st.halflogistic, "pearsonVI": st.betaprime}
    plain = {"chiSquared": st.chi2, "beta": st.beta, "poisson": st.poisson, "logarithmic": st.logser,
             "zeta": st.zipf, "yuleSimon": st.yulesimon}
    if kind in simple: return simple[kind](p[0], p[1])
    if kind in last: return last[kind](p[2], p[0], p[1])
    if kind in scaled: return scaled[kind](*p[:-1], scale=p[-1])
    if kind in plain: return plain[kind](*p)
    import math
    return {
        "generalizedExtremeValue": lambda: st.genextreme(-p[2], p[0], p[1]),
        "uniform": lambda: st.uniform(p[0], p[1] - p[0]),
        "johnsonSU": lambda: st.johnsonsu(p[2], p[3], p[0], p[1]),
        "exponentiallyModifiedNormal": lambda: st.exponnorm(p[2] / p[1], p[0], p[1]),
        "lognormal": lambda: st.lognorm(p[1], scale=math.exp(p[0])),
        "inverseGaussian": lambda: st.invgauss(p[0] / p[1], scale=p[1]),
        "pareto": lambda: st.pareto(p[1], scale=p[0]),
        "foldedNormal": lambda: st.foldnorm(p[0] / p[1], scale=p[1]),
        "negativeBinomial": lambda: st.nbinom(p[0], p[0] / (p[0] + p[1])),
        "geometric": lambda: st.geom(p[0], loc=-1),
        "binomial": lambda: st.binom(int(p[0]), p[1]),
        "discreteUniform": lambda: st.randint(int(p[0]), int(p[1]) + 1),
    }.get(kind, lambda: None)()
