# Reference results from R for the hypothesis tests, with all rows and with the first 40. Prints key,value pairs.
# Where R has the test, its own function is used. The others follow their published formulas.
# Usage: Rscript validate_tests.R <data folder>
suppressPackageStartupMessages(library(survival))
whole <- read.csv(file.path(commandArgs(TRUE)[1], "tests.csv"), stringsAsFactors = FALSE)
sides <- c("two.sided", "less", "greater"); z95 <- qnorm(0.975)
for (size in c("all", "small")) {
  d <- if (size == "all") whole else whole[1:40, ]; n <- nrow(d)
  show <- function(key, value) cat(sprintf("tests.%s.%s,%.17g\n", size, key, as.numeric(value)), sep = "")
  stat <- function(test, side, i, value, df = NULL, p = NULL) { k <- paste0(test, "[", side, "]"); show(paste0(k, ".stat", i), value)
    for (j in seq_along(df)) show(paste0(k, ".df", i, ".", j), df[j]); if (!is.null(p)) show(paste0(k, ".p", i), p) }
  est <- function(test, i, value, limits = NULL) { show(paste0(test, ".est", i), value); if (!is.null(limits)) { show(paste0(test, ".lower", i), limits[1]); show(paste0(test, ".upper", i), limits[2]) } }
  cmp <- function(test, i, diff, s, p, limits = NULL) { k <- paste0(test, ".cmp", i); show(paste0(k, ".diff"), diff); show(paste0(k, ".stat"), s); show(paste0(k, ".p"), p)
    if (!is.null(limits)) { show(paste0(k, ".lower"), limits[1]); show(paste0(k, ".upper"), limits[2]) } }
  tail <- function(z, side) switch(side, two.sided = 2 * pnorm(-abs(z)), less = pnorm(z), greater = pnorm(-z))
  x <- d$after; g <- factor(d$group); a <- x[g == "A"]; b <- x[g == "B"]; na <- length(a); nb <- length(b); s <- split(x, g); k <- 3; ns <- lengths(s); pair <- list(c(1, 2), c(1, 3), c(2, 3))
  dif <- d$before - d$after; Y <- as.matrix(d[, c("before", "after", "later")]); exact <- size == "small"
  biserial <- function(v) { v <- v[v != 0]; m <- length(v); 2 * sum(rank(abs(v))[v > 0]) / (m * (m + 1) / 2) - 1 }
  for (side in sides) {
    v <- (mean(x) - 53) / (7 / sqrt(n)); stat("oneSampleZ", side, 0, v, p = tail(v, side))
    t <- t.test(x, mu = 53, alternative = side); stat("oneSampleT", side, 0, t$statistic, t$parameter, t$p.value)
    t <- wilcox.test(x, mu = 53, alternative = side, exact = exact); stat("signedRank", side, 0, t$statistic, p = t$p.value)
    t <- binom.test(sum(x > 53), n, alternative = side); stat("signTest", side, 0, t$statistic, p = t$p.value)
    t <- prop.test(sum(d$answer_1 == "Yes"), n, 0.4, alternative = side, correct = FALSE); stat("oneProportion", side, 0, sign(mean(d$answer_1 == "Yes") - 0.4) * sqrt(t$statistic), p = t$p.value)
    t <- binom.test(sum(d$answer_1 == "Yes"), n, 0.4, alternative = side); stat("binomial", side, 0, t$statistic, p = t$p.value)
    v <- (n - 1) * var(x) / 49; low <- pchisq(v, n - 1); up <- pchisq(v, n - 1, lower.tail = FALSE)
    stat("oneVariance", side, 0, v, n - 1, switch(side, two.sided = 2 * min(low, up), less = low, greater = up))
    t <- poisson.test(sum(d$visits), n, 1.6, alternative = side); stat("oneRate", side, 0, t$statistic, p = t$p.value)
    v <- (mean(a) - mean(b)) / sqrt(36 / na + 49 / nb); stat("twoSampleZ", side, 0, v, p = tail(v, side))
    t <- t.test(a, b, var.equal = TRUE, alternative = side); stat("pooledT", side, 0, t$statistic, t$parameter, t$p.value)
    t <- t.test(a, b, alternative = side); stat("welchT", side, 0, t$statistic, t$parameter, t$p.value)
    t <- wilcox.test(a, b, alternative = side, exact = TRUE); stat("mannWhitney", side, 0, t$statistic, p = t$p.value)
    ra <- rank(c(a, b))[1:na]; rb <- rank(c(a, b))[-(1:na)]; u <- na * var(ra - rank(a)); w <- nb * var(rb - rank(b)); v <- na * nb * (mean(ra) - mean(rb)) / ((na + nb) * sqrt(u + w))
    df <- (u + w)^2 / (u^2 / (na - 1) + w^2 / (nb - 1)); stat("brunnerMunzel", side, 0, v, df, switch(side, two.sided = 2 * pt(-abs(v), df), less = pt(v, df), greater = pt(-v, df)))
    t <- var.test(a, b, alternative = side); stat("twoVariances", side, 0, t$statistic, t$parameter, t$p.value)
    t <- ansari.test(a, b, alternative = side, exact = FALSE); stat("ansariBradley", side, 0, t$statistic, p = t$p.value)
    t <- mood.test(a, b, alternative = side); stat("moodScale", side, 0, t$statistic, p = t$p.value)
    va <- d$visits[g == "A"]; vb <- d$visits[g == "B"]; t <- poisson.test(c(sum(va), sum(vb)), c(na, nb), alternative = side); stat("twoRates", side, 0, t$statistic, p = t$p.value)
    if (side == "two.sided") est("twoRates", 0, t$estimate, t$conf.int)
    t <- t.test(d$before, d$after, paired = TRUE, alternative = side); stat("pairedT", side, 0, t$statistic, t$parameter, t$p.value)
    t <- wilcox.test(d$before, d$after, paired = TRUE, alternative = side, exact = exact); stat("pairedSignedRank", side, 0, t$statistic, p = t$p.value)
    t <- binom.test(sum(dif > 0), n, alternative = side); stat("pairedSign", side, 0, t$statistic, p = t$p.value)
    y <- d$answer_1 == "Yes"; f <- d$sex == "F"; c1 <- c(sum(y & f), sum(y & !f)); m1 <- c(sum(f), sum(!f)); t <- prop.test(c1, m1, alternative = side, correct = FALSE)
    stat("twoProportions", side, 0, sign(diff(rev(c1 / m1))) * sqrt(t$statistic), p = t$p.value)
    J <- 0; for (q in pair) J <- J + sum(outer(s[[q[1]]], s[[q[2]]], "<")) + sum(outer(s[[q[1]]], s[[q[2]]], "==")) / 2
    v <- (J - (n^2 - sum(ns^2)) / 4) / sqrt((n^2 * (2 * n + 3) - sum(ns^2 * (2 * ns + 3))) / 72); stat("jonckheere", side, 0, v, p = tail(v, side)); stat("jonckheere", side, 1, J)
    L <- sum(colSums(t(apply(Y, 1, rank))) * 1:3); v <- (L - n * 3 * 16 / 4) / sqrt(n * 9 * 16 * 2 / 144); stat("page", side, 0, v, p = tail(v, side)); stat("page", side, 1, L)
    t <- cor.test(d$before, d$after, alternative = side); stat("pearson", side, 0, t$statistic, t$parameter, t$p.value)
    if (side == "two.sided") est("pearson", 0, t$estimate, t$conf.int)
    e1 <- resid(lm(before ~ other + visits, d)); e2 <- resid(lm(after ~ other + visits, d)); r <- cor(e1, e2); df <- n - 4; v <- r * sqrt(df / (1 - r^2))
    stat("partialCorrelation", side, 0, v, df, switch(side, two.sided = 2 * pt(-abs(v), df), less = pt(v, df), greater = pt(-v, df)))
    if (side == "two.sided") est("partialCorrelation", 0, r, tanh(atanh(r) + c(-1, 1) * z95 / sqrt(n - 5)))
    t <- cor.test(rank(d$before), rank(d$after), alternative = side); stat("spearman", side, 0, t$statistic, t$parameter, t$p.value); if (side == "two.sided") est("spearman", 0, t$estimate)
    t <- cor.test(d$before, d$after, method = "kendall", alternative = side, exact = exact); stat("kendall", side, 0, t$statistic, p = t$p.value); if (side == "two.sided") est("kendall", 0, t$estimate)
    t <- cor.test(d$before, d$visits, method = "kendall", alternative = side, exact = FALSE); stat("kendallTies", side, 0, t$statistic, p = t$p.value); if (side == "two.sided") est("kendallTies", 0, t$estimate)
    t <- wilcox.test(va, vb, alternative = side, exact = FALSE); stat("mannWhitneyTies", side, 0, t$statistic, p = t$p.value); if (side == "two.sided") { u <- t$statistic / (na * nb); est("mannWhitneyTies", 0, u); est("mannWhitneyTies", 1, 2 * u - 1) }
    t <- wilcox.test(d$visits, mu = 1, alternative = side, exact = FALSE); stat("signedRankTies", side, 0, t$statistic, p = t$p.value); if (side == "two.sided") { est("signedRankTies", 0, median(d$visits)); est("signedRankTies", 1, biserial(d$visits - 1)) }
    T <- table(d$sex, d$answer_1); t <- fisher.test(T, alternative = side); stat("fisherExact", side, 0, T[1, 1], p = t$p.value)
  }
  two <- "two.sided"
  est("oneSampleZ", 0, mean(x), mean(x) + c(-1, 1) * z95 * 7 / sqrt(n)); est("oneSampleZ", 1, (mean(x) - 53) / 7)
  est("oneSampleT", 0, mean(x), t.test(x)$conf.int); est("oneSampleT", 1, (mean(x) - 53) / sd(x))
  est("signedRank", 0, median(x)); est("signedRank", 1, biserial(x - 53)); est("signTest", 0, median(x))
  p1 <- mean(d$answer_1 == "Yes"); h <- function(p, q) 2 * asin(sqrt(p)) - 2 * asin(sqrt(q))
  est("oneProportion", 0, p1, prop.test(sum(d$answer_1 == "Yes"), n, correct = FALSE)$conf.int); est("oneProportion", 1, h(p1, 0.4))
  est("binomial", 0, p1, binom.test(sum(d$answer_1 == "Yes"), n)$conf.int); est("binomial", 1, h(p1, 0.4))
  lim <- (n - 1) * var(x) / qchisq(c(0.975, 0.025), n - 1); est("oneVariance", 0, var(x), lim); est("oneVariance", 1, sd(x), sqrt(lim))
  t <- poisson.test(sum(d$visits), n); est("oneRate", 0, t$estimate, t$conf.int)
  D <- mean(a) - mean(b); est("twoSampleZ", 0, D, D + c(-1, 1) * z95 * sqrt(36 / na + 49 / nb)); est("twoSampleZ", 1, D / sqrt(85 / 2))
  sp <- sqrt(((na - 1) * var(a) + (nb - 1) * var(b)) / (na + nb - 2)); est("pooledT", 0, D, t.test(a, b, var.equal = TRUE)$conf.int); est("pooledT", 1, D / sp); est("welchT", 0, D, t.test(a, b)$conf.int); est("welchT", 1, D / sp)
  u <- wilcox.test(a, b)$statistic / (na * nb); est("mannWhitney", 0, u); est("mannWhitney", 1, 2 * u - 1); est("brunnerMunzel", 0, u)
  t <- var.test(a, b); est("twoVariances", 0, t$estimate, t$conf.int); est("pairedT", 0, mean(dif), t.test(dif)$conf.int); est("pairedT", 1, mean(dif) / sd(dif))
  est("pairedSignedRank", 0, median(dif)); est("pairedSignedRank", 1, biserial(dif)); est("pairedSign", 0, median(dif))
  q <- c1 / m1; est("twoProportions", 0, q[1] - q[2], prop.test(c1, m1, correct = FALSE)$conf.int); est("twoProportions", 1, q[1]); est("twoProportions", 2, q[2]); est("twoProportions", 3, h(q[1], q[2]))
  tost <- function(name, lo, hi, est1) { r <- list(lo, hi); if (hi$p.value > lo$p.value) r <- list(hi, lo); for (i in 1:2) stat(name, two, i - 1, r[[i]]$statistic, r[[i]]$parameter, r[[i]]$p.value); est(name, 0, est1$v, est1$ci) }
  tost("oneSampleEquivalence", t.test(x, mu = 50, alternative = "greater"), t.test(x, mu = 56, alternative = "less"), list(v = mean(x), ci = t.test(x, conf.level = 0.9)$conf.int))
  tost("twoSampleEquivalence", t.test(a, b, mu = -3, alternative = "greater"), t.test(a, b, mu = 3, alternative = "less"), list(v = D, ci = t.test(a, b, conf.level = 0.9)$conf.int))
  tost("pairedEquivalence", t.test(dif, mu = -3, alternative = "greater"), t.test(dif, mu = 3, alternative = "less"), list(v = mean(dif), ci = t.test(dif, conf.level = 0.9)$conf.int))
  t <- chisq.test(table(d$site), p = c(0.3, 0.3, 0.4)); stat("goodnessOfFit", two, 0, t$statistic, t$parameter, t$p.value)
  t <- ks.test(a, b, exact = TRUE); stat("twoSampleKS", two, 0, t$statistic, p = t$p.value)
  T <- table(d$answer_1, d$answer_2); t <- mcnemar.test(T); stat("mcNemar", two, 0, t$statistic, t$parameter, t$p.value); t <- binom.test(T[1, 2], T[1, 2] + T[2, 1]); stat("mcNemar", two, 1, t$statistic, p = t$p.value)
  t <- mcnemar.test(table(d$rater_1, d$rater_2)); stat("mcNemarBowker", two, 0, t$statistic, t$parameter, t$p.value)
  m <- aov(x ~ g); A <- summary(m)[[1]]; SS <- A$`Sum Sq`; e <- A$`Mean Sq`[2]; stat("anova", two, 0, A$`F value`[1], A$Df, A$`Pr(>F)`[1]); est("anova", 0, SS[1] / sum(SS)); est("anova", 1, max(0, (SS[1] - 2 * e) / (sum(SS) + e)))
  H <- TukeyHSD(m)$g; for (i in 1:3) { q <- pair[[i]]; dd <- mean(s[[q[1]]]) - mean(s[[q[2]]]); cmp("anova", i - 1, dd, abs(dd) / sqrt(e / 2 * sum(1 / ns[q])), H[i, 4], -H[i, 3:2]) }
  t <- oneway.test(x ~ g); stat("welchAnova", two, 0, t$statistic, t$parameter, t$p.value)
  for (i in 1:3) { q <- pair[[i]]; u <- t.test(s[[q[1]]], s[[q[2]]]); se <- u$stderr / sqrt(2); dd <- mean(s[[q[1]]]) - mean(s[[q[2]]]); cmp("welchAnova", i - 1, dd, abs(dd) / se, ptukey(abs(dd) / se, 3, u$parameter, lower.tail = FALSE), dd + c(-1, 1) * qtukey(0.95, 3, u$parameter) * se) }
  rss <- function(f) deviance(lm(f, d)); r2 <- rss(after ~ group * sex); d2 <- df.residual(lm(after ~ group * sex, d)); ab <- rss(after ~ group + sex); S <- c(rss(after ~ sex) - ab, rss(after ~ group) - ab, ab - r2); d1 <- c(2, 1, 2)
  for (i in 1:3) { F <- S[i] / d1[i] / (r2 / d2); stat("twoWayAnova", two, i - 1, F, c(d1[i], d2), pf(F, d1[i], d2, lower.tail = FALSE)); est("twoWayAnova", i - 1, S[i] / (S[i] + r2)) }
  t <- kruskal.test(x, g); stat("kruskalWallis", two, 0, t$statistic, t$parameter, t$p.value); est("kruskalWallis", 0, t$statistic / (n - 1))
  R <- tapply(rank(x), g, mean); v <- sapply(pair, function(q) (R[q[1]] - R[q[2]]) / sqrt(n * (n + 1) / 12 * sum(1 / ns[q]))); p <- p.adjust(2 * pnorm(-abs(v)), "holm"); for (i in 1:3) cmp("kruskalWallis", i - 1, R[pair[[i]][1]] - R[pair[[i]][2]], v[i], p[i])
  t <- kruskal.test(d$visits, g); stat("kruskalWallisTies", two, 0, t$statistic, t$parameter, t$p.value); est("kruskalWallisTies", 0, t$statistic / (n - 1))
  ties <- table(d$visits); R <- tapply(rank(d$visits), g, mean); v <- sapply(pair, function(q) (R[q[1]] - R[q[2]]) / sqrt((n * (n + 1) / 12 - sum(ties^3 - ties) / (12 * (n - 1))) * sum(1 / ns[q]))); p <- p.adjust(2 * pnorm(-abs(v)), "holm"); for (i in 1:3) cmp("kruskalWallisTies", i - 1, R[pair[[i]][1]] - R[pair[[i]][2]], v[i], p[i])
  t <- chisq.test(table(x > median(x), g), correct = FALSE); stat("medianTest", two, 0, t$statistic, t$parameter, t$p.value)
  M <- lm(Y ~ 1); t <- anova(M, X = ~1, test = "Spherical"); G <- t$`G-G Pr`[1]
  S <- cov(Y); C <- diag(3) - 1 / 3; W <- C %*% S %*% C; eps <- sum(diag(W))^2 / (2 * sum(W^2)); F <- t$F[1]
  stat("repeatedAnova", two, 0, F, eps * c(2, 2 * (n - 1)), G); stat("repeatedAnova", two, 1, F, c(2, 2 * (n - 1)), t$`Pr(>F)`[1]); t <- mauchly.test(M, X = ~1); stat("repeatedAnova", two, 2, t$statistic, p = t$p.value)
  est("repeatedAnova", 0, F * 2 / (F * 2 + 2 * (n - 1))); est("repeatedAnova", 1, eps); tt <- lapply(pair, function(q) t.test(Y[, q[1]], Y[, q[2]], paired = TRUE)); p <- p.adjust(sapply(tt, `[[`, "p.value"), "holm"); for (i in 1:3) cmp("repeatedAnova", i - 1, tt[[i]]$estimate, tt[[i]]$statistic, p[i])
  t <- friedman.test(Y); stat("friedman", two, 0, t$statistic, t$parameter, t$p.value); est("friedman", 0, t$statistic / (2 * n)); t <- quade.test(Y); stat("quade", two, 0, t$statistic, t$parameter, t$p.value)
  T <- table(d$answer_1, g); t <- chisq.test(T, correct = FALSE); stat("severalProportions", two, 0, t$statistic, t$parameter, t$p.value); est("severalProportions", 0, sqrt(t$statistic / n)); for (i in 1:3) est("severalProportions", i, T["Yes", i] / sum(T[, i]))
  t <- prop.trend.test(T["Yes", ], colSums(T)); stat("proportionTrend", two, 0, t$statistic, t$parameter, t$p.value); for (i in 1:3) est("proportionTrend", i - 1, T["Yes", i] / sum(T[, i]))
  A <- 1 * (d[, c("answer_1", "answer_2", "answer_3")] == "Yes"); t <- friedman.test(A); stat("cochranQ", two, 0, t$statistic, t$parameter, t$p.value); for (i in 1:3) est("cochranQ", i - 1, mean(A[, i]))
  for (w in c("levene", "brownForsythe")) { v <- abs(x - ave(x, g, FUN = if (w == "levene") mean else median)); u <- anova(lm(v ~ g)); stat(w, two, 0, u$`F value`[1], u$Df, u$`Pr(>F)`[1]) }
  t <- bartlett.test(x, g); stat("bartlett", two, 0, t$statistic, t$parameter, t$p.value); t <- fligner.test(x, g); stat("fligner", two, 0, t$statistic, t$parameter, t$p.value)
  T <- table(d$site, g); t <- suppressWarnings(chisq.test(T)); stat("chiSquared", two, 0, t$statistic, t$parameter, t$p.value); V <- sqrt(t$statistic / (2 * n)); est("chiSquared", 0, V)
  v <- 2 * sum(ifelse(T > 0, T * log(T / t$expected), 0)); stat("gTest", two, 0, v, 4, pchisq(v, 4, lower.tail = FALSE)); est("gTest", 0, V)
  for (w in c("", "Strong")) { T <- if (w == "") table(d$site, g) else table(d$rater_1, d$rater_2); r <- nrow(T); q <- ncol(T)
    t <- suppressWarnings(chisq.test(T, correct = FALSE)); f2 <- t$statistic / n; name <- paste0("cramersV", w); stat(name, two, 0, t$statistic, t$parameter, t$p.value)
    est(name, 0, sqrt(f2 / (min(r, q) - 1))); est(name, 1, sqrt(max(0, f2 - (r - 1) * (q - 1) / (n - 1)) / min(r - (r - 1)^2 / (n - 1) - 1, q - (q - 1)^2 / (n - 1) - 1)))
    # Limits from the multinomial variance of the counts and numerical derivatives.
    entropy <- function(v) { v <- v[v > 0] / sum(v); -sum(v * log(v)) }; on <- which(T > 0)
    share <- function(v) { P <- T; P[on] <- v; a <- entropy(rowSums(P)); b <- entropy(colSums(P)); i <- a + b - entropy(P); c(2 * i / (a + b), i / a, i / b) }
    J <- numDeriv::jacobian(share, as.numeric(T[on])); se <- sqrt(rowSums(sweep(J^2, 2, as.numeric(T[on]), "*"))); u <- share(as.numeric(T[on])); name <- paste0("theilsU", w)
    v <- 2 * sum(ifelse(T > 0, T * log(T / t$expected), 0)); stat(name, two, 0, v, t$parameter, pchisq(v, t$parameter, lower.tail = FALSE))
    for (i in 1:3) est(name, i - 1, u[i], c(max(0, u[i] - z95 * se[i]), min(1, u[i] + z95 * se[i]))) }
  T <- table(d$sex, d$answer_1); l <- log(T[1, 1] * T[2, 2] / T[1, 2] / T[2, 1]); est("fisherExact", 0, exp(l), exp(l + c(-1, 1) * z95 * sqrt(sum(1 / T)))); r <- T[, 1] / rowSums(T); est("fisherExact", 1, r[1] / r[2], r[1] / r[2] * exp(c(-1, 1) * z95 * sqrt(sum(1 / T[, 1]) - sum(1 / rowSums(T)))))
  t <- mantelhaen.test(table(d$sex, d$answer_1, d$site)); stat("mantelHaenszel", two, 0, t$statistic, t$parameter, t$p.value); est("mantelHaenszel", 0, t$estimate, t$conf.int)
  P <- table(d$rater_1, d$rater_2) / n; r <- rowSums(P); q <- colSums(P); po <- sum(diag(P)); pe <- sum(r * q); K <- (po - pe) / (1 - pe); s0 <- sqrt((pe + pe^2 - sum(r * q * (r + q))) / n) / (1 - pe)
  B <- outer(q, r, "+"); s1 <- sqrt((sum(diag(P) * (1 - (r + q) * (1 - K))^2) + (1 - K)^2 * (sum(P * B^2) - sum(diag(P * B^2))) - (K - pe * (1 - K))^2) / n) / (1 - pe); stat("kappa", two, 0, K / s0, p = 2 * pnorm(-abs(K / s0))); est("kappa", 0, K, K + c(-1, 1) * z95 * s1)
  t <- shapiro.test(x); stat("shapiroWilk", two, 0, t$statistic, p = t$p.value)
  for (w in c("after", "months")) { x2 <- d[[w]]; o <- sort((x2 - mean(x2)) / sd(x2)); nm <- if (w == "after") "" else "Skewed"
    A2 <- -n - mean((2 * 1:n - 1) * (pnorm(o, log.p = TRUE) + pnorm(rev(o), lower.tail = FALSE, log.p = TRUE))); aa <- A2 * (1 + 0.75 / n + 2.25 / n^2)
    p <- if (aa < 0.2) 1 - exp(-13.436 + 101.14 * aa - 223.73 * aa^2) else if (aa < 0.34) 1 - exp(-8.318 + 42.796 * aa - 59.938 * aa^2) else if (aa < 0.6) exp(0.9177 - 4.279 * aa - 1.38 * aa^2) else exp(1.2937 - 5.709 * aa + 0.0186 * aa^2); stat(paste0("andersonDarling", nm), two, 0, A2, p = p)
    D0 <- max(1:n / n - pnorm(o), pnorm(o) - 0:(n - 1) / n); K0 <- if (n > 100) D0 * (n / 100)^0.49 else D0; N0 <- min(n, 100); p <- exp(-7.01256 * K0^2 * (N0 + 2.78019) + 2.99587 * K0 * sqrt(N0 + 2.78019) - 0.122119 + 0.974598 / sqrt(N0) + 1.67997 / N0); stat(paste0("lilliefors", nm), two, 0, D0, p = if (p <= 0.1) p)
    m2 <- mean((x2 - mean(x2))^2); b1 <- mean((x2 - mean(x2))^3) / m2^1.5; b2 <- mean((x2 - mean(x2))^4) / m2^2; v <- n / 6 * (b1^2 + (b2 - 3)^2 / 4); stat(paste0("jarqueBera", nm), two, 0, v, 2, pchisq(v, 2, lower.tail = FALSE)); est(paste0("jarqueBera", nm), 0, b1); est(paste0("jarqueBera", nm), 1, b2 - 3)
    y1 <- b1 * sqrt((n + 1) * (n + 3) / (6 * (n - 2))); be <- 3 * (n^2 + 27 * n - 70) * (n + 1) * (n + 3) / ((n - 2) * (n + 5) * (n + 7) * (n + 9)); W2 <- sqrt(2 * (be - 1)) - 1; al <- sqrt(2 / (W2 - 1)); z1 <- log(y1 / al + sqrt((y1 / al)^2 + 1)) / sqrt(log(sqrt(W2)))
    xx <- (b2 - 3 * (n - 1) / (n + 1)) / sqrt(24 * n * (n - 2) * (n - 3) / ((n + 1)^2 * (n + 3) * (n + 5))); sb <- 6 * (n^2 - 5 * n + 2) / ((n + 7) * (n + 9)) * sqrt(6 * (n + 3) * (n + 5) / (n * (n - 2) * (n - 3))); A3 <- 6 + 8 / sb * (2 / sb + sqrt(1 + 4 / sb^2))
    qv <- (1 - 2 / A3) / (1 + xx * sqrt(2 / (A3 - 4))); z2 <- (1 - 2 / (9 * A3) - sign(qv) * abs(qv)^(1 / 3)) / sqrt(2 / (9 * A3)); v <- z1^2 + z2^2; w <- paste0("dagostino", nm); stat(w, two, 0, v, 2, pchisq(v, 2, lower.tail = FALSE)); stat(w, two, 1, z1, p = 2 * pnorm(-abs(z1))); stat(w, two, 2, z2, p = 2 * pnorm(-abs(z2))); est(w, 0, b1); est(w, 1, b2 - 3) }
  u <- x > median(x); m <- sum(u); l <- sum(!u); rn <- length(rle(u)$lengths); v <- (rn - 1 - 2 * m * l / n) / sqrt(2 * m * l * (2 * m * l - n) / (n^2 * (n - 1))); stat("runs", two, 0, v, p = 2 * pnorm(-abs(v))); stat("runs", two, 1, rn)
  t <- Box.test(x, 5, "Ljung-Box"); stat("ljungBox", two, 0, t$statistic, t$parameter, t$p.value)
  Z <- as.matrix(d[, c("before", "after", "other")]); mu <- c(50, 53, 20); T2 <- n * drop(t(colMeans(Z) - mu) %*% solve(cov(Z), colMeans(Z) - mu)); F <- T2 * (n - 3) / (3 * (n - 1)); stat("hotellingOne", two, 0, F, c(3, n - 3), pf(F, 3, n - 3, lower.tail = FALSE)); stat("hotellingOne", two, 1, T2)
  on <- g != "C"; t <- summary(manova(Z[on, ] ~ droplevels(g[on])), test = "Hotelling-Lawley")$stats[1, ]; stat("hotellingTwo", two, 0, t[3], t[4:5], t[6]); stat("hotellingTwo", two, 1, t[2] * (na + nb - 2))
  M <- manova(Z ~ g); u <- summary(M, test = "Pillai")$stats[1, ]; w <- summary(M, test = "Wilks")$stats[1, ]; stat("manova", two, 0, u[3], u[4:5], u[6]); stat("manova", two, 1, w[3], w[4:5], w[6]); stat("manova", two, 2, u[2]); stat("manova", two, 3, w[2])
  L <- lapply(levels(g), function(l) cov(Z[g == l, ])); pool <- Reduce(`+`, Map(`*`, L, ns - 1)) / (n - 3); m <- (n - 3) * log(det(pool)) - sum((ns - 1) * log(sapply(L, det))); cc <- (sum(1 / (ns - 1)) - 1 / (n - 3)) * (2 * 9 + 9 - 1) / (6 * 4 * 2); v <- (1 - cc) * m; stat("boxM", two, 0, v, 12, pchisq(v, 12, lower.tail = FALSE)); stat("boxM", two, 1, m)
  v <- -(n - 1 - 11 / 6) * log(det(cor(Z))); stat("bartlettSphericity", two, 0, v, 3, pchisq(v, 3, lower.tail = FALSE))
  v <- survdiff(Surv(months, relapse == "Yes") ~ group, d)$chisq; stat("logRank", two, 0, v, 2, pchisq(v, 2, lower.tail = FALSE))
}
