# The Cox model with a normal random intercept, computed with the survival package. Docs/Maths.md, section 20.
# coxph fits the coefficients and group effects for a given standard deviation; the Laplace approximation is built from its results.
#   Rscript --vanilla validate_frailty.R <data folder>
suppressPackageStartupMessages(library(survival)); options(digits = 17); folder <- commandArgs(TRUE)[1]; crit <- qnorm(0.975)
control <- coxph.control(eps = 1e-14, iter.max = 200, toler.chol = 1e-18, toler.inf = 1e-3)
logdet <- function(m) as.numeric(determinant(m, logarithm = TRUE)$modulus)

fit <- function(time, ended, X, g, start = NULL) {
  S <- Surv(time, ended); k <- NCOL(X); plain <- if (k) coxph(S ~ X, ties = "efron", control = control) else coxph(S ~ 1, ties = "efron")
  ordinary <- tail(plain$loglik, 1)
  at <- function(s) { theta <- exp(2 * s)
    f <- if (k) coxph(S ~ X + frailty.gaussian(g, theta = theta, sparse = FALSE), ties = "efron", control = control)
      else coxph(S ~ frailty.gaussian(g, theta = theta, sparse = FALSE), ties = "efron", control = control)
    b <- unname(coef(f)); own <- seq_len(k); v <- b[(k + 1):length(b)]; V <- f$var
    # |H_vv| = |H| |V_bb|, and the determinant for u = v/sigma has sigma^2 for every group.
    inner <- -logdet(V) + (if (k) logdet(V[own, own, drop = FALSE]) else 0) + 2 * s * length(v)
    list(value = f$loglik[2] - sum(v^2) / 2 / theta - inner / 2, b = b[own], v = v, V = V[own, own, drop = FALSE]) }
  s <- optimize(function(s) at(s)$value, c(-3, 1), maximum = TRUE, tol = 1e-4)$maximum
  # Richardson's extrapolation of central differences.
  slopes <- function(s) { h <- 0.08 / 2^(0:3); mid <- at(s)$value; up <- sapply(h, function(d) at(s + d)$value); down <- sapply(h, function(d) at(s - d)$value)
    refine <- function(d) { for (j in 1:3) d <- (4^j * d[-1] - d[-length(d)]) / (4^j - 1); d }
    c(refine((up - down) / 2 / h), refine((up - 2 * mid + down) / h^2)) }
  repeat { d <- slopes(s); s <- s - d[1] / d[2]; if (abs(d[1] / d[2]) < 1e-9) break }
  c(at(s), list(s = s, var = -1 / d[2], ordinary = ordinary))
}

report <- function(name, d, time, vars, refs, point, group) {
  put <- function(key, value) cat(name, ".", key, ",", format(value, digits = 17), "\n", sep = "")
  d <- d[complete.cases(d[, c(time, "cleared", vars, group)]) & d[[group]] != "", ]
  for (v in names(refs)) d[[v]] <- relevel(factor(d[[v]]), ref = refs[[v]])
  M <- model.matrix(reformulate(vars), d); term <- attr(M, "assign")[-1]; X <- M[, -1, drop = FALSE]; time <- d[[time]]; ended <- d$cleared == "Yes"; g <- factor(d[[group]])
  n <- nrow(d); f <- fit(time, ended, X, g); null <- fit(time, ended, NULL, g); k <- ncol(X) + 1
  put("n", n); put("loglik", f$value); put("loglik.null", null$value); put("aic", 2 * k - 2 * f$value); put("bic", log(n) * k - 2 * f$value)
  put("overall.stat", 2 * (f$value - null$value)); put("overall.p", pchisq(2 * (f$value - null$value), k - 1, lower.tail = FALSE))
  labels <- sapply(seq_along(term), function(j) { v <- vars[term[j]]; if (v %in% names(refs)) paste0(v, "=", sub(v, "", colnames(X)[j], fixed = TRUE)) else v })
  for (j in 1:5) put(paste0("group[", levels(g)[j], "]"), f$v[j])
  # The rate of ending of all rows together, with Efron's correction.
  eta <- as.vector(X %*% f$b) + f$v[g]; w <- exp(eta); times <- sort(unique(time[ended]))
  steps <- sapply(times, function(t) { tied <- time == t & ended; m <- sum(tied); sum(1 / (sum(w[time >= t]) - (0:(m - 1)) / m * sum(w[tied]))) }); km <- survfit(Surv(time, ended) ~ 1)
  # The app draws the fitted curve at no more than 200 of the times; compared is the last point drawn.
  m <- length(times); drawn <- if (m <= 200) times else times[((0:199) * (m - 1)) %/% 199 + 1]
  for (t in c(10, 30, 60)) { put(paste0("km[", t, "]"), summary(km, times = t, extend = TRUE)$surv)
    put(paste0("survival[", t, "]"), mean(exp(-sum(steps[times <= max(drawn[drawn <= t])]) * w))) }
  se <- sqrt(diag(f$V)); z <- f$b / se
  for (j in seq_along(labels)) for (q in list(list("coef", f$b), list("se", se), list("stat", z), list("p", 2 * pnorm(-abs(z))), list("lower", f$b - crit * se), list("upper", f$b + crit * se)))
    put(paste0(q[[1]], "[", labels[j], "]"), q[[2]][j])
  sigma <- exp(f$s); own <- sqrt(f$var)
  put("extra[groupDeviation]", sigma); put("extra.se[groupDeviation]", sigma * own); put("extra.lower[groupDeviation]", sigma * exp(-crit * own)); put("extra.upper[groupDeviation]", sigma * exp(crit * own))
  put("extra.stat", 2 * (f$value - f$ordinary)); put("extra.p", pchisq(2 * (f$value - f$ordinary), 1, lower.tail = FALSE) / 2)
  C <- cor(X)
  for (i in seq_along(vars)) { o <- which(term == i); r <- fit(time, ended, X[, -o, drop = FALSE], g); ratio <- 2 * (f$value - r$value)
    put(paste0("test.stat[", vars[i], "]"), ratio); put(paste0("test.p[", vars[i], "]"), pchisq(ratio, length(o), lower.tail = FALSE))
    put(paste0("vif[", vars[i], "]"), (det(C[o, o, drop = FALSE]) * det(C[-o, -o, drop = FALSE]) / det(C))^(1 / length(o))) }
  x <- sapply(seq_along(term), function(j) { v <- vars[term[j]]; if (v %in% names(refs)) as.numeric(labels[j] == paste0(v, "=", point[[v]])) else point[[v]] - mean(X[, j]) })
  e <- sum(x * f$b); s <- sqrt(as.numeric(t(x) %*% f$V %*% x)); put("predict", exp(e)); put("predict.lower", exp(e - crit * s)); put("predict.upper", exp(e + crit * s))
}

four <- c("traffic_thousands", "curvature", "surface", "median"); refs <- list(surface = "Good", median = "No")
corridors <- read.csv(file.path(folder, "corridors.csv"), na.strings = c("NA", "")); routes <- read.csv(file.path(folder, "routes.csv"), na.strings = c("NA", ""))
report("cox.corridors", corridors, "clearance_min", four, refs, list(traffic_thousands = 12, curvature = 3, surface = "Poor", median = "Yes"), "corridor")
report("cox.routes", routes, "clearance_min", four, refs, list(traffic_thousands = 12, curvature = 2, surface = "Poor", median = "Yes"), "route")
corridors$steps <- ceiling(corridors$clearance_min / 15)
report("cox.tied", corridors, "steps", four[1:2], list(), list(traffic_thousands = 12, curvature = 3), "corridor")
