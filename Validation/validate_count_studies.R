# Reference results from R for counts before and after, with a comparison group and by Empirical Bayes. Prints key,value pairs.
#   Rscript --vanilla validate_count_studies.R <folder with programme_sites.csv>
#
# Written from Docs/Maths.md, sections 35 and 36. MASS::glm.nb fits the reference model. The variance of each site comes from the gamma distribution of its
# level, and the error of the reference model from numerical derivatives of the expected total.
suppressWarnings(suppressPackageStartupMessages({ library(MASS); library(numDeriv) }))
all <- read.csv(file.path(commandArgs(TRUE)[1], "programme_sites.csv"), stringsAsFactors = FALSE)
all <- all[!is.na(all$crashes), ]
report <- function(name, method, exposure = TRUE, units = TRUE, manual = FALSE, normal = FALSE, confidence = 0.95, more = character(), years = FALSE, error = TRUE, given = NULL, length = FALSE, early = FALSE) {
  put <- function(key, v) cat(sprintf("%s.%s,%.17g\n", name, key, v))
  d <- all; d$w <- if (exposure) d$months else 1; d$T <- d$programme == "yes"; d$A <- d$period == "after"
  seen <- ave(!d$A, d$site, FUN = any) == 1
  both <- ave(d$A, d$site, FUN = function(a) any(a) && any(!a)) == 1
  if (units) d <- if (method == "bayes") d[both | !d$T & (seen | !early), ] else d[both, ]
  t <- d[d$T, ]; o <- d[!d$T, ]; L <- sum(t$crashes[t$A]); K <- sum(t$crashes[!t$A])
  if (method == "bayes") {
    ids <- unique(t$site); n <- length(ids); k <- sapply(ids, function(s) sum(t$crashes[t$site == s & !t$A]))
    parts <- function(mu) list(P = sapply(ids, function(s) sum(mu[t$site == s & !t$A])), A = sapply(ids, function(s) sum(mu[t$site == s & t$A])))
    total <- function(mu, a) { q <- parts(mu); q$A * (1 / a + k) / (1 / a + q$P) }
    extra <- 0; trend <- 1; more.v <- 0
    if (is.null(given)) {
      f <- reformulate(c(more, if (years) "factor(year)" else if (!early) "A"), "crashes"); if (early) o <- d[!d$A, ]; X <- model.matrix(f, o)
      m <- glm.nb(update(f, . ~ . + offset(log(w))), o, control = glm.control(1e-15, 200)); c <- ncol(X)
      rows <- function(p) dnbinom(o$crashes, size = exp(-p[c + 1]), mu = o$w * exp(drop(X %*% p[1:c])), log = TRUE)
      p <- c(coef(m), -log(m$theta)); for (i in 1:3) p <- p - solve(hessian(function(p) sum(rows(p)), p), colSums(jacobian(rows, p)))
      H <- solve(-hessian(function(p) sum(rows(p)), p)); G <- length(unique(o$site)); V <- G / (G - 1) * H %*% crossprod(rowsum(jacobian(rows, p), o$site)) %*% H
      t$crashes <- t$crashes; Z <- model.matrix(reformulate(c(more, if (years) "factor(year)" else if (!early) "A")), t)
      mu <- function(p) t$w * exp(drop(Z %*% p[1:c])); a <- rep(exp(p[c + 1]), n); now <- mu(p)
      if (error) { g <- grad(function(p) sum(total(mu(p), exp(p[c + 1]))), p); extra <- drop(g %*% V %*% g) }
      if (early) {
        # (292) to (294). The derivatives of log(S_T / S_C) are numerical.
        s <- d[!d$T, ]; W <- model.matrix(reformulate(more), s); N <- sum(s$crashes[s$A])
        usual <- function(p) {
          m <- s$w * exp(drop(W %*% p[1:c])); r <- exp(-p[c + 1]); P <- tapply(m * !s$A, s$site, sum); A <- tapply(m * s$A, s$site, sum); k <- tapply(s$crashes * !s$A, s$site, sum)
          base::c(sum(A * (r + k) / (r + P)), sum(A^2 * (r + k) / (r + P)^2))
        }
        S <- usual(p); trend <- N / S[1]; more.v <- 1 / N + S[2] / S[1]^2
        g <- grad(function(p) log(sum(total(mu(p), exp(p[c + 1])))) - log(usual(p)[1]), p); extra <- if (error) drop(g %*% V %*% g) else 0
        put("trend", trend); put("usual", S[1])
      }
      put("constant", p[1]); put("constant.se", sqrt(V[1, 1]))
    } else { now <- t$expected; a <- given / if (length) sapply(ids, function(s) t$length[t$site == s][1]) else rep(1, n) }
    q <- parts(now); expect <- sapply(1:n, function(i) total(now, a[i])[i])
    # Mean and variance of the level given the count: a gamma distribution.
    shape <- 1 / a + k; speed <- 1 / a + q$P; V <- sum(q$A^2 * shape / speed^2)
    if (early) { V <- trend^2 * (V + sum(expect)^2 * more.v); expect <- trend * expect; extra <- extra * sum(expect)^2 }
    V <- V + extra
    i <- match("S13", ids); if (is.na(i)) i <- 2
    put("site.before", q$P[i]); put("site.ahead", q$A[i]); put("site.weight", 1 / (1 + a[i] * q$P[i])); put("site.estimate", q$P[i] * shape[i] / speed[i]); put("site.expected", expect[i])
    put("extra", extra); pi <- sum(expect); v <- V / pi^2; put("alpha", if (is.null(given)) a[1] else given)
    level <- shape / speed
    for (y in c(2018, 2023)) put(sprintf("expected[%d]", y), sum((now * level[match(t$site, ids)] * ifelse(t$A, trend, 1))[t$year == y]) / sum(t$w[t$year == y]))
  } else {
    if (!units) t$site <- "all"
    split <- by(t, t$site, function(s) { r <- sum(s$w[s$A]) / sum(s$w[!s$A]); b <- sum(s$crashes[!s$A]); base::c(r * b, r^2 * b) }); s <- do.call(rbind, split)
    pi <- sum(s[, 1]); v <- sum(s[, 2]) / pi^2
    if (method == "comparison") {
      M <- sum(o$crashes[!o$A]); N <- sum(o$crashes[o$A]); r <- N / (sum(o$w[o$A]) / sum(o$w[!o$A])) / (M + 1)
      table <- function(x) sapply(2018:2021, function(y) base::c(sum(x$crashes[x$year == y]), sum(x$w[x$year == y]))); kt <- table(t); mt <- table(o)
      ratio <- sapply(1:3, function(j) { raw <- exp(log(kt[1, j] / kt[2, j]) - log(kt[1, j + 1] / kt[2, j + 1]) - log(mt[1, j] / mt[2, j]) + log(mt[1, j + 1] / mt[2, j + 1])); raw / (1 + 1 / mt[1, j] + 1 / kt[1, j + 1]) })
      chance <- mean(sapply(1:3, function(j) sum(1 / base::c(kt[1, j:(j + 1)], mt[1, j:(j + 1)])))); drift <- max(0, var(ratio) - chance)
      put("change", r); put("odds", mean(ratio)); put("odds.lower", mean(ratio) - qnorm((1 + confidence) / 2) * sd(ratio) / sqrt(3)); put("drift", drift)
      pi <- pi * r; v <- v + 1 / M + 1 / N + drift
    }
  }
  raw <- L / pi; theta <- raw / (1 + v); q <- 1 / L + v; z <- qnorm((1 + confidence) / 2); se <- raw * sqrt(q / (1 + v)^(if (manual) 1 else 2))
  put("observed", L); put("count", K); put("total", pi); put("variance", v * pi^2); put("ratio", theta); put("ratio.se", se)
  put("lower", if (normal) theta - z * se else exp(log(theta) - z * sqrt(q))); put("upper", if (normal) theta + z * se else exp(log(theta) + z * sqrt(q)))
  put("p", 2 * pnorm(-abs(if (normal) (theta - 1) / se else log(theta) / sqrt(q))))
  put("rate[2018]", sum(t$crashes[t$year == 2018]) / sum(t$w[t$year == 2018]))
}
report("totals", "totals")
report("totals.together", "totals", units = FALSE, exposure = FALSE, normal = TRUE)
report("comparison", "comparison")
report("comparison.manual", "comparison", exposure = FALSE, manual = TRUE, normal = TRUE, confidence = 0.9)
report("comparison.together", "comparison", units = FALSE)
report("bayes", "bayes", more = base::c("log_volume", "terrain", "length"))
report("bayes.years", "bayes", more = "log_volume", years = TRUE, normal = TRUE)
report("bayes.usual", "bayes", more = "log_volume", error = FALSE, exposure = FALSE)
report("bayes.early", "bayes", more = base::c("log_volume", "terrain", "length"), early = TRUE)
report("bayes.early.usual", "bayes", more = "log_volume", early = TRUE, error = FALSE, exposure = FALSE, normal = TRUE, manual = TRUE)
report("bayes.given", "bayes", given = 0.4)
report("bayes.length", "bayes", given = 0.5, length = TRUE, manual = TRUE, normal = TRUE)
