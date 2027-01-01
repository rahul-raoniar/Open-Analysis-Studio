# Reference results from R for models with regimes and for models of counts, written from their equations. Derivatives of the likelihood are exact:
# for hidden regimes from the smoothed chances (Fisher's identity), for counts by carrying them along. Usage: Rscript validate_regimes.R <data folder>
d <- read.csv(file.path(commandArgs(trailingOnly = TRUE)[1], "markets.csv")); d <- d[order(d$day), ]; n0 <- nrow(d); z95 <- qnorm(.975); N <- 10000
say <- function(key, value) cat(paste0(name, ".", key, ",", sprintf("%.15g", as.numeric(value)), "\n"), sep = "")
uniforms <- function(n) { s <- 20000; u <- numeric(n); for (i in seq_len(n)) { s <- (s * 48271) %% 2147483647; u[i] <- s }; u / 2147483647 }
row <- function(part, title, b, se = NA, test = TRUE, upper = b + z95 * se) { say(paste0(part, "[", title, "]"), b); if (!is.na(se)) { say(paste0(part, ".se[", title, "]"), se); p <- 2 * pnorm(-abs(b / se)); if (test && p > 1e-30) say(paste0(part, ".p[", title, "]"), p); say(paste0(part, ".upper[", title, "]"), upper) } }
score <- function(l, k, n) -2 * l + 2 * k + 2 * k * (k + 1) / (n - k - 1)
plain <- function(y, X) { e <- lm.fit(X, y)$residuals; n <- length(y); score(-n / 2 * (log(2 * pi * mean(e^2)) + 1), ncol(X) + 1, n) }
sums <- function(l, k, n) { say("loglik", l); say("aicc", score(l, k, n)); say("bic", -2 * l + log(n) * k) }
ljung <- function(r, k) { t <- Box.test(r, max(k + 3, min(10, length(r) %/% 5)), "Ljung-Box", fitdf = k); say("ljung", t$statistic); say("ljung.p", t$p.value) }
ahead <- function(means, sims, counts = FALSE) for (h in c(1, 2, 6, 12)) { q <- if (counts) sort(sims[h, ])[c(.1, .975) * N] else quantile(sims[h, ], c(.1, .975)); say(paste0("ahead[", h, "].mean"), means[h]); say(paste0("ahead[", h, "].lower80"), q[1]); say(paste0("ahead[", h, "].upper95"), q[2]) }
# The highest point and the curvature there, from exact derivatives.
climb <- function(f, starts) {
  best <- NULL
  for (s in starts) { o <- try(optim(s, function(p) { v <- f(p)$l; if (is.finite(v)) -v else 1e10 }, function(p) -f(p)$g, method = "BFGS", control = list(maxit = 500, reltol = 1e-13)), silent = TRUE); if (!inherits(o, "try-error") && (is.null(best) || o$value < best$value)) best <- o }
  best$par
}
polish <- function(f, p) {
  hess <- function(p) { k <- length(p); H <- sapply(1:k, function(j) { g <- function(h) (f(replace(p, j, p[j] + h))$g - f(replace(p, j, p[j] - h))$g) / (2 * h); (4 * g(5e-4) - g(1e-3)) / 3 }); (H + t(H)) / 2 }
  for (i in 1:5) p <- p - solve(hess(p), f(p)$g)
  list(p = p, v = solve(-hess(p)))
}
errors <- function(fit, g) { J <- numDeriv::jacobian(g, fit$p); list(b = g(fit$p), se = sqrt(pmax(0, diag(J %*% fit$v %*% t(J))))) }

switching <- function(what, value, K = 2, lags = 1, x = NULL, own = FALSE, spread = TRUE, kept = 0) {
  name <<- what; whole <- d[[value]]; n <- n0 - kept; H <- if (kept) kept else 12; use <- (lags + 1):n; y <- whole[use]
  X <- cbind(if (lags) sapply(1:lags, function(l) whole[use - l]), as.matrix(d[use, x, drop = FALSE])); m <- ncol(X); if (is.null(m)) { m <- 0; X <- matrix(0, length(y), 0) }; n1 <- length(y); nt <- K * (K - 1); off <- which(t(1 - diag(K)) == 1)
  nb <- m * (if (own) K else 1); ns <- if (spread) K else 1; never <- integer(0)
  moves <- function(p) { w <- t(diag(K)); a <- exp(p[1:nt]); a[never] <- 0; w[off] <- a; w <- t(w); w / rowSums(w) }
  start <- function(P) { A <- rbind(t(P) - diag(K), 1); drop(solve(crossprod(A), t(A) %*% c(rep(0, K), 1))) }
  f <- function(p, all = FALSE) {
    P <- moves(p); cj <- p[nt + 1:K]; B <- matrix(if (m) p[nt + K + seq_len(nb)] else 0, max(m, 1), K); s <- exp(p[nt + K + nb + 1:ns]); s <- rep_len(s, K); pi0 <- start(P)
    mu <- sapply(1:K, function(j) cj[j] + if (m) drop(X %*% B[, j]) else rep(0, n1)); Z <- (y - mu) / rep(s, each = n1); D <- exp(-Z^2 / 2) / rep(s, each = n1) / sqrt(2 * pi)
    before <- after <- matrix(0, n1, K); a <- pi0; l <- 0
    for (t in 1:n1) { before[t, ] <- a; w <- a * D[t, ]; tot <- sum(w); l <- l + log(tot); w <- w / tot; after[t, ] <- w; a <- drop(w %*% P) }
    S <- after; joint <- matrix(0, K, K)
    for (t in (n1 - 1):1) { r <- S[t + 1, ] / before[t + 1, ]; joint <- joint + outer(after[t, ], r) * P; S[t, ] <- after[t, ] * drop(P %*% r) }
    gt <- t(joint) ; G <- NULL; for (i in 1:K) { tot <- sum(joint[i, ]); G <- c(G, (joint[i, ] - tot * P[i, ])[-i]) }
    if (!all) G <- G + drop(S[1, ] %*% numDeriv::jacobian(function(a) log(start(moves(a))), p[1:nt]))
    W <- S * Z / rep(s, each = n1); gb <- if (m) { q <- crossprod(X, W); if (own) as.vector(q) else rowSums(q) }; gs <- colSums(S * (Z^2 - 1)); if (!spread) gs <- sum(gs)
    list(l = l, g = c(G, colSums(W), gb, gs), P = P, S = S, before = before, after = after, mu = mu, s = s, c = cj, B = B)
  }
  # Starts from groups of low and high errors, smoothed over some neighbors.
  e <- lm.fit(cbind(1, X), y); starts <- list()
  for (w in c(1, 5, 17)) for (v in list(e$residuals, abs(e$residuals))) { u <- stats::filter(v, rep(1 / w, w)); u[is.na(u)] <- mean(v); g <- pmin(K, 1 + ((rank(u, ties.method = "first") - 1) * K) %/% n1); b <- e$coefficients[-1]
    starts[[length(starts) + 1]] <- c(rep(-2.5, nt), e$coefficients[1] + tapply(e$residuals, g, mean), if (m) rep(b, if (own) K else 1), if (spread) log(tapply(e$residuals, g, sd)) else log(mean(tapply(e$residuals, g, sd)))) }
  p <- climb(f, starts); if (K > 2) never <- which(p[1:nt] < -9)
  free <- setdiff(seq_along(p), never); full <- function(q) replace(p, free, q); part <- function(q) { r <- f(full(q)); r$g <- r$g[free]; r }
  p <- replace(p, never, 0); fit <- polish(part, optim(p[free], function(q) -part(q)$l, function(q) -part(q)$g, method = "BFGS", control = list(reltol = 1e-14))$par); r <- part(fit$p)
  o <- order(colSums(r$S * y) / colSums(r$S)); titles <- c(if (lags) paste("Lag", 1:lags), x); R <- paste("Regime", 1:K)
  est <- errors(fit, function(q) { q <- full(q); P <- moves(q); c(q[nt + o], if (m) q[nt + K + seq_len(nb)], exp(q[nt + K + nb + 1:ns]), as.vector(t(P[o, o]))) })
  at <- function(i) c(est$b[i], est$se[i]); for (j in 1:K) { v <- at(j); row("regression", paste0(R[j], ": Intercept"), v[1], v[2]); if (own) for (k in seq_len(m)) { v <- at(K + (o[j] - 1) * m + k); row("regression", paste0(R[j], ": ", titles[k]), v[1], v[2]) } }
  if (!own) for (k in seq_len(m)) { v <- at(K + k); row("regression", titles[k], v[1], v[2]) }
  for (j in 1:ns) { v <- at(K + nb + if (spread) o[j] else 1); row("spread", if (spread) R[j] else "All regimes", v[1], v[2], FALSE, v[1] * exp(z95 * v[2] / v[1])) }
  for (i in 1:K) for (j in 1:K) if (K > 2 || i == j) { v <- at(K + nb + ns + (i - 1) * K + j); if (v[1] == 0) v[2] <- NA; row("transition", if (i == j) paste("Stay in regime", i) else paste("From regime", i, "to", j), v[1], v[2], FALSE, plogis(qlogis(v[1]) + z95 * v[2] / v[1] / (1 - v[1]))) }
  sums(r$l, length(p), n1); say("plainAICc", plain(y, cbind(1, X)))
  mid <- rowSums(r$before * r$mu); res <- (y - mid) / sqrt(rowSums(r$before * (rep(r$s^2, each = n1) + r$mu^2)) - mid^2); ljung(res, lags)
  P <- r$P[o, o]; cj <- r$c[o]; B <- r$B[, o, drop = FALSE]; s <- r$s[o]; now <- r$after[n1, o]; A <- matrix(0, H, K); for (h in 1:H) { now <- drop(now %*% P); A[h, ] <- now }
  for (j in 1:K) { lab <- paste0("probability[", R[j], "]"); for (t in c(20, 60, n)) say(paste0(lab, ".", t), r$S[t - lags, o[j]]); for (h in c(1, 12)) say(paste0(lab, ".ahead", h), A[h, j]) }
  later <- as.matrix(d[pmin(n + 1:H, n0), x, drop = FALSE]); if (!kept && length(x)) later <- as.matrix(d[rep(n, H), x, drop = FALSE])
  base <- sapply(1:K, function(j) cj[j] + if (length(x)) drop(later %*% B[lags + seq_along(x), j]) else rep(0, H))
  # Exact means over all paths of regimes would need K^H terms; for one lag they follow from the mean in each regime.
  mean1 <- numeric(H); w <- r$after[n1, o]; M <- w * (if (lags) whole[n] else 0)
  for (h in 1:H) { w2 <- drop(w %*% P); M <- w2 * base[h, ] + (if (lags) B[1, ] * drop(M %*% P) else 0); mean1[h] <- sum(M); w <- w2 }
  u <- array(uniforms(2 * N * H), c(2, N, H)); Y <- matrix(0, H, N); last <- rep(whole[n], N)
  for (h in 1:H) { C <- if (h == 1) matrix(A[1, ], N, K, byrow = TRUE) else P[state, ]; state <- rep(K, N); acc <- 0; for (j in 1:(K - 1)) { acc <- acc + C[, j]; state[state == K & u[1, , h] <= acc] <- -j }; state <- abs(state); last <- base[h, state] + (if (lags) B[1, state] * last else 0) + s[state] * qnorm(u[2, , h]); Y[h, ] <- last }
  ahead(mean1, Y); if (kept) say("kept.rmse", sqrt(mean((whole[n + 1:kept] - mean1)^2))); say("fitted[40]", mid[40 - lags])
}

threshold <- function(what, value, p, delay = NULL, kept = 0) {
  name <<- what; whole <- d[[value]]; n <- n0 - kept; H <- if (kept) kept else 12; delays <- if (is.null(delay)) 1:p else delay; skip <- max(p, delays); use <- (skip + 1):n; y <- whole[use]; n1 <- length(y); X <- cbind(1, sapply(1:p, function(l) whole[use - l])); k <- p + 1
  least <- max(ceiling(.15 * n1), k + 1); E <- cbind(y, lm.fit(X, y)$residuals * matrix(qnorm(uniforms(1000 * n1)), n1)); own <- colSums(E^2); base <- own - colSums(crossprod(X, E) * solve(crossprod(X), crossprod(X, E))); best <- rep(Inf, 1001); pick <- NULL
  for (d1 in delays) {
    q <- whole[use - d1]; o <- order(q); S <- 0; b <- matrix(0, k, 1001); XE <- crossprod(X, E); XX <- crossprod(X)
    for (i in 1:(n1 - least)) { x <- X[o[i], ]; S <- S + tcrossprod(x); b <- b + outer(x, E[o[i], ]); if (i >= least && q[o[i + 1]] > q[o[i]]) { v <- own - colSums(b * solve(S, b)) - colSums((XE - b) * solve(XX - S, XE - b)); pick <- rbind(pick, c(d1, q[o[i]], v[1], i / n1)); best <- pmin(best, v) } }
  }
  w <- pick[which.min(pick[, 3]), ]; d1 <- w[1]; r <- w[2]; rest <- w[3]; low <- whole[use - d1] <= r; near <- pick[pick[, 1] == d1 & n1 * (pick[, 3] - rest) / rest <= -2 * log(1 - sqrt(.95)), 2]
  s2 <- rest / (n1 - 2 * k); B <- NULL; for (g in 1:2) { u <- if (g == 1) low else !low; f <- lm.fit(X[u, ], y[u]); B <- cbind(B, f$coefficients); se <- sqrt(s2 * diag(solve(crossprod(X[u, ])))); for (i in 1:k) row("regression", paste0("Regime ", g, ": ", if (i == 1) "Intercept" else paste("Lag", i - 1)), B[i, g], se[i]) }
  sums(-n1 / 2 * (log(2 * pi * rest / n1) + 1), 2 * k + 2, n1); say("threshold", r); say("thresholdLow", min(near)); say("thresholdHigh", max(near)); say("delay", d1); say("lowerShare", w[4]); say("plainAICc", plain(y, X))
  fitted <- ifelse(low, drop(X %*% B[, 1]), drop(X %*% B[, 2])); ljung(y - fitted, p); stat <- n1 * (base - best) / best; say("linearity", stat[1]); say("linearity.p", mean(stat[-1] >= stat[1]))
  keep <- max(p, d1); past <- matrix(whole[n + 1 - 1:keep], N, keep, byrow = TRUE); Y <- matrix(0, H, N); noise <- matrix(qnorm(uniforms(N * H)), N)
  for (h in 1:H) { g <- 1 + (past[, d1] > r); m <- B[1, g] + rowSums(past[, 1:p, drop = FALSE] * t(B[-1, g, drop = FALSE])); if (h == 1) first <- m[1]; Y[h, ] <- m + sqrt(s2) * noise[, h]; past <- cbind(Y[h, ], past)[, 1:keep, drop = FALSE] }
  means <- c(first, rowMeans(Y)[-1]); ahead(means, Y); if (kept) say("kept.rmse", sqrt(mean((whole[n + 1:kept] - means)^2))); say("fitted[40]", fitted[40 - skip])
}

counts <- function(what, value, p = 1, q = 1, log = TRUE, nb = TRUE, x = NULL, kept = 0) {
  name <<- what; whole <- d[[value]]; n <- n0 - kept; H <- if (kept) kept else 12; y <- whole[1:n]; X <- as.matrix(d[1:n, x, drop = FALSE]); m <- mean(y); g <- if (log) function(v) base::log(v + 1) else identity; k <- 1 + p + q + length(x); before <- if (log) base::log(m) else m
  run <- function(b) { s <- numeric(n); D <- matrix(0, n, k); for (t in 1:n) { r <- c(1, sapply(seq_len(p), function(l) if (t > l) g(y[t - l]) else g(m)), sapply(seq_len(q), function(l) if (t > l) s[t - l] else before), X[t, ]); r <- unlist(r); s[t] <- sum(r * b[1:k]); for (l in seq_len(q)) if (t > l) r <- r + b[1 + p + l] * D[t - l, ]; D[t, ] <- r }; list(s = s, D = D, mu = if (log) exp(s) else s) }
  f <- function(b) { r <- run(b); mu <- r$mu; if (any(!is.finite(mu)) || any(mu <= 0)) return(list(l = -Inf, g = rep(NA, length(b)))); link <- if (log) mu else 1
    if (nb) { z <- exp(b[k + 1]); list(l = sum(dnbinom(y, size = z, mu = mu, log = TRUE)), g = c(colSums(r$D * (y / mu - (y + z) / (mu + z)) * link), z * sum(digamma(y + z) - digamma(z) + log1p(-mu / (mu + z)) + (mu - y) / (mu + z)))) }
    else list(l = sum(dpois(y, mu, log = TRUE)), g = colSums(r$D * (y / mu - 1) * link)) }
  starts <- lapply(list(c(.2, .3), c(.3, .5)), function(a) { if (!q) a[2] <- 0; c(if (log) base::log(m) * (1 - a[2]) - a[1] * base::log(m + 1) else m * (1 - sum(a)), rep(a[1] / p, p), rep(a[2] / max(q, 1), q), rep(0, length(x)), if (nb) 2) })
  fit <- polish(f, climb(f, starts)); est <- errors(fit, function(b) c(b[1:k], if (nb) exp(b[k + 1]))); b <- est$b; r <- run(b); mu <- r$mu; z <- if (nb) b[k + 1] else Inf
  titles <- c("Intercept", paste("Count lag", 1:p), if (q) paste(if (log) "Log mean lag" else "Mean lag", 1:q), x); for (i in 1:k) row("regression", titles[i], b[i], est$se[i]); if (nb) row("dispersion", "\u03c6", z, est$se[k + 1], FALSE, z * exp(z95 * est$se[k + 1] / z))
  sums(f(fit$p)$l, length(b), n); say("memory", sum(b[1 + seq_len(p + q)])); e <- (y - mu) / sqrt(mu + mu^2 / z); say("dispersion", sum(e^2) / (n - length(b))); ljung(e, p + q)
  later <- as.matrix(d[if (kept) n + 1:H else rep(n, H), x, drop = FALSE]); outside <- b[1] + if (length(x)) drop(later %*% b[1 + p + q + seq_along(x)]) else rep(0, H)
  go <- function(next1) { C <- matrix(y[n + 1 - 1:p], N, p, byrow = TRUE); V <- if (q) matrix(r$s[n + 1 - 1:q], N, q, byrow = TRUE); Y <- M <- matrix(0, H, N)
    for (h in 1:H) { v <- outside[h] + drop(g(C) %*% b[1 + 1:p]) + if (q) drop(V %*% b[1 + p + 1:q]) else 0; mean <- if (log) exp(v) else v; M[h, ] <- mean; Y[h, ] <- next1(h, mean); C <- cbind(Y[h, ], C)[, 1:p, drop = FALSE]; if (q) V <- cbind(v, V)[, 1:q, drop = FALSE] }; list(Y = Y, M = M) }
  u <- matrix(uniforms(N * H), N); sim <- go(function(h, m) if (nb) qnbinom(u[, h], size = z, mu = m) else qpois(u[, h], m)); means <- rowMeans(sim$Y); means[1] <- sim$M[1, 1]; if (!log) means <- go(function(h, m) m)$M[, 1]
  ahead(means, sim$Y, TRUE); if (kept) say("kept.rmse", sqrt(mean((whole[n + 1:kept] - means)^2))); say("fitted[40]", mu[40])
}
work <- list(function() switching("switching", "pulse"), function() switching("switching.all", "pulse", x = "heat", own = TRUE, kept = 12), function() switching("switching.three", "pulse", K = 3, lags = 0, spread = FALSE),
             function() threshold("threshold", "turn", 2), function() threshold("threshold.set", "turn", 1, 2, kept = 12), function() threshold("threshold.ties", "arrivals", 1), function() threshold("threshold.none", "returns", 3),
             function() counts("counts", "arrivals", x = "heat"), function() counts("counts.linear", "arrivals", log = FALSE, x = "heat", kept = 12), function() counts("counts.poisson", "arrivals", 2, 0, nb = FALSE), function() counts("counts.linear.poisson", "arrivals", log = FALSE, nb = FALSE))
for (x in parallel::mclapply(work, function(f) capture.output(f()), mc.cores = 4, mc.preschedule = FALSE)) writeLines(x)
