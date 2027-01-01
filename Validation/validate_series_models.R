# Reference results from R for the time series models. Prints key,value pairs.
# ARIMA: the normal likelihood with the whole covariance matrix of the differenced series, written here, from the estimates of arima().
# Exponential smoothing: the recursions written here, from the estimates of forecast::ets().
# Usage: Rscript validate_series_models.R <data folder>
suppressPackageStartupMessages({ library(forecast); library(parallel) })
source(file.path(dirname(sub("--file=", "", grep("--file=", commandArgs(), value = TRUE))), "helpers.R"))
folder <- commandArgs(TRUE)[1]
get <- function(f) { d <- read.csv(file.path(folder, f)); d[order(d$month), ] }
demand <- get("demand.csv"); series <- get("series.csv")
later <- demand[is.na(demand$sales), ]; demand <- demand[!is.na(demand$sales), ]
line <- function(name) function(key, v) if (length(v) && is.finite(v)) sprintf("%s.%s,%.17g", name, key, v)
z80 <- qnorm(.9); z95 <- qnorm(.975)
newton <- function(f, p) polish(f, p)$par

# What every model reports. y and fitted values are on the scale of the model, and `back` leads to that of the data.
common <- function(put, y, l, k, n, v, mean, sd, fit, res, lags, m, back, kept) {
  raw <- back(y); q <- back(fit); ok <- !is.na(q); e <- raw - q; u <- res[!is.na(res)]
  L <- max(lags + 3, if (m > 1) min(2 * m, length(u) %/% 5) else min(10, length(u) %/% 5)); b <- Box.test(u, L, "Ljung", fitdf = lags)
  naive <- mean(abs(diff(raw, m)))
  c(put("loglik", l), put("aic", 2 * k - 2 * l), put("aicc", 2 * k - 2 * l + 2 * k * (k + 1) / (n - k - 1)), put("bic", log(n) * k - 2 * l), put("variance", v),
    unlist(lapply(c(1, 2, 6, 12, 13, 24), function(h) if (h <= length(mean)) c(put(sprintf("ahead[%d].mean", h), back(mean[h])), put(sprintf("ahead[%d].lower80", h), back(mean[h] - z80 * sd[h])), put(sprintf("ahead[%d].upper95", h), back(mean[h] + z95 * sd[h]))))),
    unlist(lapply(c(30, 31, 100), function(t) c(put(sprintf("fitted[%d]", t), q[t]), put(sprintf("residual[%d]", t), res[t])))),
    put("box", b$statistic), put("box.p", pchisq(unname(b$statistic), L - lags, lower.tail = FALSE)), put("rmse", sqrt(mean(e[ok]^2))), put("mae", mean(abs(e[ok]))), put("mape", mean(abs(e[ok] / raw[ok]))), put("mase", mean(abs(e[ok])) / naive),
    if (!is.null(kept)) c(put("kept.rmse", sqrt(mean((kept - back(mean))^2))), put("kept.mase", mean(abs(kept - back(mean))) / naive)))
}

arima_ <- function(name, y, o, s = c(0, 0, 0), m = 12, constant = FALSE, x = NULL, future = NULL, log = FALSE, kept = 0, season = 12) function() {
  put <- line(paste0("arima.", name)); h <- 24; held <- NULL
  if (kept) { held <- tail(y, kept); y <- head(y, -kept); h <- kept }
  back <- if (log) exp else identity; if (log) y <- base::log(y)
  n <- length(y); d <- o[2] + s[2]; lost <- o[2] + m * s[2]
  A <- diag(n + h); for (i in seq_len(o[2])) A <- A - rbind(0, A[-(n + h), ]); for (i in seq_len(s[2])) A <- A - rbind(matrix(0, m, n + h), A[seq_len(n + h - m), ])
  X <- if (!is.null(x)) rbind(as.matrix(x), as.matrix(future)); if (length(X) && nrow(X) < n + h) X <- rbind(X, X[rep(nrow(X), n + h - nrow(X)), , drop = FALSE])
  if (constant) X <- cbind(constant = if (d == 0) rep(1, n + h) else seq_len(n + h), X)
  use <- (lost + 1):n; w <- drop(A[use, seq_len(n)] %*% y); W <- if (length(X)) (A %*% X)[use, , drop = FALSE]
  k <- o[1] + o[3] + s[1] + s[3]; p <- o[1]; q <- o[3]
  poly <- function(a, b, sign) { r <- c(1, sign * a); t <- numeric(m * length(b) + 1); t[1] <- 1; t[m * seq_along(b) + 1] <- sign * b; u <- numeric(length(r) + length(t) - 1); for (i in seq_along(r)) u[i - 1 + seq_along(t)] <- u[i - 1 + seq_along(t)] + r[i] * t; u[-1] }
  ar <- function(v) -poly(v[seq_len(p)], v[p + q + seq_len(s[1])], -1); ma <- function(v) poly(v[p + seq_len(q)], v[p + q + s[1] + seq_len(s[3])], 1)
  # Covariances of the process by many terms of its moving average.
  cov <- function(v, N) { psi <- if (k) c(1, ARMAtoMA(ar(v), ma(v), 3000)) else 1; psi <- c(psi, numeric(N)); toeplitz(sapply(0:(N - 1), function(j) sum(psi[seq_len(length(psi) - j)] * psi[j + seq_len(length(psi) - j)]))) }
  N <- length(use)
  ll <- function(v) {
    if (p + s[1] && any(Mod(polyroot(c(1, -ar(v)))) <= 1)) return(-Inf)
    R <- chol(cov(v, N)); e <- w - if (length(X)) drop(W %*% v[-seq_len(k)][seq_len(ncol(X))]) else 0; if (k == 0 && length(X)) e <- w - drop(W %*% v)
    u <- backsolve(R, e, transpose = TRUE); structure(-N / 2 * (base::log(2 * pi * mean(u^2)) + 1) - sum(base::log(diag(R))), u = u, R = R)
  }
  f <- function(v) as.numeric(ll(v)); est <- numeric(0); V <- NULL
  if (k + length(X)) {
    a <- suppressWarnings(arima(w, c(p, 0, q), list(order = c(s[1], 0, s[3]), period = m), xreg = W, include.mean = FALSE, method = "ML", optim.control = list(reltol = 1e-14, maxit = 2000)))
    stopifnot(abs(a$loglik - f(coef(a))) < 1e-6)
    best <- polish(f, unname(coef(a))); est <- best$par; V <- best$V; stopifnot(max(abs(est - coef(a)) / sqrt(diag(a$var.coef))) < 0.02)
  }
  L <- ll(est); u <- attr(L, "u"); v <- mean(u^2); scale <- diag(attr(L, "R")); arma <- est[seq_len(k)]; b <- if (k) est[-seq_len(k)] else est
  labels <- c(sprintf("AR %d", seq_len(p)), sprintf("MA %d", seq_len(q)), sprintf("Seasonal AR %d", seq_len(s[1])), sprintf("Seasonal MA %d", seq_len(s[3])), if (constant) if (d) "Drift" else "Mean", colnames(x))
  # Forecasts: the distribution of the later differences given the earlier ones, added up by the inverse of the differences.
  S <- cov(arma, N + h); a <- 1:N; z <- N + 1:h; e <- y - if (length(X)) drop(X[1:n, , drop = FALSE] %*% b) else 0
  mu <- S[z, a] %*% solve(S[a, a], drop(A[use, 1:n] %*% e)); C <- S[z, z] - S[z, a] %*% solve(S[a, a], S[a, z]); now <- n + 1:h; B <- solve(A[now, now])
  mean <- drop(B %*% (mu - A[now, 1:n] %*% e)) + if (length(X)) drop(X[now, , drop = FALSE] %*% b) else 0; sd <- sqrt(v * diag(B %*% C %*% t(B)))
  c(if (length(est)) unlist(lapply(seq_along(est), function(i) { se <- sqrt(V[i, i]); c(put(sprintf("coef[%s]", labels[i]), est[i]), put(sprintf("se[%s]", labels[i]), se), if (2 * pnorm(-abs(est[i] / se)) > 1e-30) put(sprintf("p[%s]", labels[i]), 2 * pnorm(-abs(est[i] / se)))) })),
    common(put, y, f(est), length(est) + 1, N, v, mean, sd, c(rep(NA, lost), y[use] - u * scale), c(rep(NA, lost), u), k, season, back, held))
}

smooth <- function(name, y, error, trend, season, damped = FALSE, m = 12, data_season = 12) function() {
  put <- line(paste0("smoothing.", name)); h <- 24; n <- length(y); T <- trend != "N"; S <- season != "N"; if (!S) m <- 1
  run <- function(p, all = FALSE) {
    a <- p[1]; i <- 1; b <- g <- 0; phi <- 1; if (T) b <- p[i <- i + 1]; if (S) g <- p[i <- i + 1]; if (damped) phi <- p[i <- i + 1]
    l <- p[i <- i + 1]; t <- if (T) p[i <- i + 1] else 0; s <- if (S) p[i + seq_len(m - 1)] else 0; if (S) s <- c(s, (season == "M") * m - sum(s))
    mu <- e <- numeric(n)
    for (j in 1:n) { k <- (j - 1) %% m + 1; r <- l + phi * t; mu[j] <- if (season == "M") r * s[k] else r + s[k]; d <- y[j] - mu[j]; c <- if (season == "M") s[k] else 1; if (S) s[k] <- s[k] + g * d / if (season == "M") r else 1; l <- r + a * d / c; t <- phi * t + b * d / c; e[j] <- if (error == "M") d / mu[j] else d }
    value <- -n / 2 * (log(2 * pi * mean(e^2)) + 1) - if (error == "M") sum(log(abs(mu))) else 0
    if (all) list(a = a, b = b, g = g, phi = phi, l = l, t = t, s = s, mu = mu, e = e, v = mean(e^2), value = value) else value
  }
  q <- 1 + T + S + damped; full <- function(x) { p <- x; i <- 1; if (T) { i <- i + 1; p[i] <- x[i] * x[1] }; if (S) { i <- i + 1; p[i] <- x[i] * (1 - x[1]) }; p }
  low <- c(rep(0, 1 + T + S), if (damped) .8); high <- c(rep(1, 1 + T + S), if (damped) .98)
  start <- ets(ts(y, frequency = m), paste0(error, trend, season), damped = damped, restrict = FALSE)$par; start <- start[!names(start) %in% c("alpha", "beta", "gamma", "phi")]; if (S) start <- { st <- start[seq_len(1 + T)]; z <- start[-seq_len(1 + T)]; z <- c((season == "M") * m - sum(z), z); c(st, head(rev(c(z[1], z[-1])), m - 1)) }
  best <- NULL; size <- c(rep(1, q), pmax(abs(start), .05))
  f <- function(x) { v <- run(full(x)); if (is.finite(v)) v else -1e10 }
  # There can be a peak inside the limits and a higher one where the slope or the season does not change, so these are held at 0 in some runs.
  # A damped trend can also start the other way.
  hold <- as.matrix(expand.grid(rep(list(c(FALSE, TRUE)), T + S))); if (!(T + S)) hold <- matrix(FALSE, 1, 0)
  for (a in c(.1, .5, .9)) for (slope in if (damped) c(1, -2) else 1) for (j in seq_len(nrow(hold))) {
    top <- high; top[1 + which(hold[j, ])] <- 0; first <- start; if (T) first[2] <- slope * start[2]; x <- c(a, ifelse(hold[j, ], 0, .2), if (damped) .9, first)
    for (i in 1:4) { r <- nlminb(x, function(x) -f(x), scale = 1 / size, lower = c(low, rep(-Inf, length(start))), upper = c(top, rep(Inf, length(start))), control = list(eval.max = 4000, iter.max = 2000, rel.tol = 1e-15, x.tol = 1e-12)); x <- r$par }
    if (is.null(best) || r$objective < best$objective) best <- r
  }
  # Newton's steps for the parameters that are not at a limit.
  x <- best$par; held <- c(x[1:q] - low < 1e-5 | high - x[1:q] < 1e-5, rep(FALSE, length(start))); x[1:q][held[1:q]] <- ifelse(x[1:q] - low < .1, low, high)[held[1:q]]
  x[!held] <- newton(function(v) run(full(replace(x, !held, v))), x[!held]); p <- full(x); r <- run(p, TRUE)
  stopifnot(r$value > -best$objective - 1e-7)
  w <- cumsum(r$phi^(1:h)); s <- rep(r$s, 40)[n %% m + 1:h]; base <- r$l + w * r$t; mean <- if (season == "M") base * s else base + s
  c1 <- r$a + r$b * w + r$g * (S & 1:h %% m == 0)
  if (season != "M") { th <- numeric(h); for (i in 1:h) th[i] <- mean[i]^2 + r$v * sum(c1[seq_len(i - 1)]^2 * if (error == "M") rev(th[seq_len(i - 1)]) else 1); sd <- if (error == "M") sqrt((1 + r$v) * th - mean^2) else sqrt(th - mean^2 + r$v)
  } else {
    # Exact moments with full matrices. The state is the level and slope times each seasonal figure.
    F1 <- rbind(c(1, r$phi), c(0, r$phi)); G1 <- rbind(c(r$a, r$a * r$phi), c(r$b, r$b * r$phi)); if (!T) { F1[2, ] <- 0; F1[, 2] <- 0; G1[, 2] <- 0 }
    F2 <- diag(m)[c(2:m, 1), ]; G2 <- matrix(0, m, m); G2[m, 1] <- r$g; A0 <- F2 %x% F1; A1 <- F2 %x% G1 + G2 %x% F1; A2 <- G2 %x% G1
    z <- rep(r$s, 40)[n %% m + 1:m] %x% c(r$l, r$t); M <- z %*% t(z); H <- c(1, if (T) r$phi else 0, numeric(2 * m - 2)); sd <- numeric(h)
    for (i in 1:h) { sd[i] <- sqrt((1 + r$v) * drop(t(H) %*% M %*% H) - sum(H * z)^2); z <- (A0 + r$v * A2) %*% z; M <- A0 %*% M %*% t(A0) + r$v * (A1 %*% M %*% t(A1) + A0 %*% M %*% t(A2) + A2 %*% M %*% t(A0)) + 3 * r$v^2 * A2 %*% M %*% t(A2) }
  }
  labels <- c("α (level)", if (T) "β (slope)", if (S) "γ (season)", if (damped) "φ (damping)", "First level", if (T) "First slope", if (S) sprintf("Season %d", 1:m))
  values <- c(p, if (S) (season == "M") * m - sum(tail(p, m - 1)))
  c(sapply(seq_along(values), function(i) put(sprintf("coef[%s]", labels[i]), values[i])), common(put, y, r$value, length(p) + 1, n, r$v, mean, sd, r$mu, r$e, 0, data_season, identity, NULL))
}
both <- c("price", "warmth")
jobs <- list(
  arima_("ar", series$stable, c(1, 0, 0), constant = TRUE, season = 1), arima_("arma", series$effect, c(2, 0, 1), constant = TRUE, season = 1), arima_("drift", series$walk, c(0, 1, 1), constant = TRUE, season = 1), arima_("walk", series$walk, c(0, 1, 0), season = 1),
  arima_("seasonal", demand$sales, c(0, 1, 1), c(0, 1, 1)), arima_("airline", demand$sales, c(1, 1, 1), c(1, 1, 0), log = TRUE, kept = 12),
  arima_("predictors", demand$trips, c(1, 0, 0), constant = TRUE, x = demand[both], future = later[both]), arima_("predictors.difference", demand$trips, c(1, 1, 1), constant = TRUE, x = demand[both], future = later[both]),
  smooth("ANN", series$walk, "A", "N", "N", data_season = 1), smooth("MNN", series$walk, "M", "N", "N", data_season = 1), smooth("AAN", series$walk, "A", "A", "N", data_season = 1), smooth("MAdN", demand$sales, "M", "A", "N", TRUE),
  smooth("ANA", demand$sales, "A", "N", "A"), smooth("AAdA", demand$sales, "A", "A", "A", TRUE), smooth("MAA", demand$sales, "M", "A", "A"), smooth("MNM", demand$sales, "M", "N", "M"), smooth("MAdM", demand$sales, "M", "A", "M", TRUE), smooth("MAM", demand$sales, "M", "A", "M"))
done <- mclapply(jobs, function(f) tryCatch(f(), error = function(e) paste("FAILED", conditionMessage(e))), mc.cores = 5, mc.preschedule = FALSE)
for (d in done) { bad <- startsWith(d[1], "FAILED"); if (bad) message(d[1]) else writeLines(d) }
if (any(sapply(done, function(d) startsWith(d[1], "FAILED")))) quit(status = 1)
