# Reference results from R for models of several series: VAR, the Johansen tests and VECM, from the equations in Docs/Maths.md. Usage: Rscript validate_systems.R <data folder>
folder <- commandArgs(trailingOnly = TRUE)[1]
d <- read.csv(file.path(folder, "system.csv")); d <- d[order(d$month), ]
say <- function(key, value) cat(paste0(name, ".", key, ",", sprintf("%.15g", as.numeric(value)), "\n"), sep = "")
loglik <- function(S, n) -n / 2 * (ncol(S) * (log(2 * pi) + 1) + log(det(S)))
score <- function(l, m, K, n) -2 * l + 2 * n * m / (n - (m - K * (K + 1) / 2) / K - K - 1)
lagged <- function(Y, first, i) Y[(first + 1):nrow(Y) - i, , drop = FALSE]
# Limits at 10%, 5% and 1% for the series left: those of urca do not serve, because it takes older ones.
trace <- c(3.8415, 15.4943, 29.7961); largest <- c(6.6349, 18.5200, 25.8650)

rows <- function(part, group, titles, b, se, q, p) for (i in seq_along(titles)) {
  key <- paste0("[", group, ": ", titles[i], "]"); z <- b[i] / se[i]
  say(paste0(part, key), b[i]); say(paste0(part, ".se", key), se[i]); if (p(z) > 1e-30) say(paste0(part, ".p", key), p(z)); say(paste0(part, ".upper", key), b[i] + q * se[i])
}

# Everything that follows from the coefficients of the levels A, with their variance Q in units of the errors E.
report <- function(Y, full, c0, A, Q, E, df, m, rank, lags, l) {
  K <- ncol(Y); n <- nrow(E); p <- length(A); nm <- colnames(Y); S <- crossprod(E) / df; Sn <- crossprod(E) / n; P <- t(chol(S))
  say("loglik", l); say("aicc", score(l, m, K, n)); say("bic", -2 * l + log(n) * m)
  F <- rbind(do.call(cbind, A), if (p > 1) cbind(diag(K * (p - 1)), matrix(0, K * (p - 1), K)))
  if (is.null(rank)) say("largestRoot", max(Mod(eigen(F)$values)))
  H <- max(lags + 3, 10); C <- function(h) crossprod(E[(1 + h):n, , drop = FALSE], E[1:(n - h), , drop = FALSE]) / n; Si <- solve(Sn)
  q <- n^2 * sum(sapply(1:H, function(h) sum(diag(t(C(h)) %*% Si %*% C(h) %*% Si)) / (n - h))); dq <- if (is.null(rank)) K^2 * (H - p) else K^2 * (H - p + 1) - K * rank
  say("portmanteau.lags", H); say("portmanteau.df", dq); say("portmanteau", q); say("portmanteau.p", pchisq(q, dq, lower.tail = FALSE))
  if (!is.null(rank)) say("relations", rank)
  # Powers of the companion matrix give the effects.
  J <- cbind(diag(K), matrix(0, K, K * (p - 1))); powers <- list(diag(K * p)); for (h in 1:12) powers[[h + 1]] <- powers[[h]] %*% F
  Phi <- lapply(powers, function(x) J %*% x %*% t(J)); Theta <- lapply(Phi, `%*%`, P)
  # The variance of vec(Theta), with the duplication of the lower triangle written out (Luetkepohl 2005, 3.7.8).
  L <- matrix(0, K * (K + 1) / 2, K^2); i <- 0; for (b in 1:K) for (a in b:K) { i <- i + 1; L[i, (b - 1) * K + a] <- 1 }
  Kmm <- matrix(0, K^2, K^2); for (a in 1:K) for (b in 1:K) Kmm[(b - 1) * K + a, (a - 1) * K + b] <- 1
  Hm <- t(L) %*% solve(L %*% (diag(K^2) + Kmm) %*% kronecker(P, diag(K)) %*% t(L)); D <- pmin(t(L) + Kmm %*% t(L), 1); Dp <- solve(crossprod(D), t(D))
  Ss <- 2 * Dp %*% kronecker(S, S) %*% t(Dp); Sa <- kronecker(Q, S)
  V <- lapply(0:12, function(h) {
    G <- if (h > 0) Reduce(`+`, lapply(0:(h - 1), function(i) kronecker(J %*% t(powers[[h - i]]), Phi[[i + 1]]))) else matrix(0, K^2, K^2 * p)
    X <- kronecker(t(P), diag(K)) %*% G; Z <- kronecker(diag(K), Phi[[h + 1]]) %*% Hm; X %*% Sa %*% t(X) + Z %*% Ss %*% t(Z) / n })
  for (j in 1:K) for (i in 1:K) for (h in c(0, 1, 4, 12)) { key <- paste0("[", nm[j], " to ", nm[i], ";", h, "]"); v <- Theta[[h + 1]][i, j]; say(paste0("response", key), v); say(paste0("response.upper", key), v + qnorm(.975) * sqrt(V[[h + 1]][(j - 1) * K + i, (j - 1) * K + i])) }
  parts <- lapply(1:12, function(h) Reduce(`+`, lapply(Theta[1:h], function(x) x^2)))
  for (i in 1:K) for (h in c(1, 5, 12)) for (j in 1:K) say(paste0("share[", nm[i], " from ", nm[j], ";", h, "]"), parts[[h]][i, j] / sum(parts[[h]][i, ]))
  say("correlation", cov2cor(S)[2, 1])
  W <- Y; for (h in 1:12) W <- rbind(W, c0 + Reduce(`+`, lapply(1:p, function(i) A[[i]] %*% W[nrow(W) + 1 - i, ]))[, 1])
  N <- nrow(Y); se <- function(h, i) sqrt(sum(parts[[h]][i, ]))
  for (h in c(1, 2, 6, 12)) { say(paste0("ahead[", h, "].mean"), W[N + h, 1]); say(paste0("ahead[", h, "].lower80"), W[N + h, 1] - qnorm(.9) * se(h, 1)); say(paste0("ahead[", h, "].upper95"), W[N + h, 1] + qnorm(.975) * se(h, 1)) }
  for (i in 2:K) for (h in c(1, 12)) { say(paste0("ahead[", nm[i], ";", h, "].mean"), W[N + h, i]); say(paste0("ahead[", nm[i], ";", h, "].upper95"), W[N + h, i] + qnorm(.975) * se(h, i)) }
  if (length(full) > N) say("kept.rmse", sqrt(mean((full[(N + 1):length(full)] - W[(N + 1):length(full), 1])^2)))
  say("fitted[40]", Y[40, 1] - E[40 - (N - n), 1])
}

var <- function(what, variables, p, kept = 0) {
  name <<- what; full <- as.matrix(d[variables]); Y <- full[1:(nrow(full) - kept), ]; K <- ncol(Y)
  at <- function(p, first = p) { X <- cbind(1, do.call(cbind, lapply(1:p, function(i) lagged(Y, first, i)))); Z <- lagged(Y, first, 0); B <- qr.solve(X, Z); list(X = X, B = B, E = Z - X %*% B, n = nrow(Z)) }
  size <- function(p) K * (K * p + 1) + K * (K + 1) / 2
  if (is.null(p)) { s <- sapply(1:8, function(p) { f <- at(p, 8); score(loglik(crossprod(f$E) / f$n, f$n), size(p), K, f$n) }); p <- order(s)[1]; say("tried", 8); for (i in 1:3) say(paste0("rank[", i, "]"), sort(s)[i]) }
  f <- at(p); df <- f$n - K * p - 1; S <- crossprod(f$E) / df; I <- solve(crossprod(f$X)); titles <- c("Constant", sapply(1:p, function(i) paste0(variables, " lag ", i)))
  for (j in 1:K) rows("regression", variables[j], titles, f$B[, j], sqrt(diag(I) * S[j, j]), qt(.975, df), function(z) 2 * pt(-abs(z), df))
  for (e in 1:K) for (g in 1:K) if (e != g) { at <- 1 + g + K * (0:(p - 1)); w <- drop(f$B[at, e] %*% solve(I[at, at, drop = FALSE] * S[e, e], f$B[at, e])) / p; key <- paste0("[", variables[g], " to ", variables[e], "]"); say(paste0("granger", key), w); q <- pf(w, p, df, lower.tail = FALSE); if (q > 1e-30) say(paste0("granger.p", key), q) }
  report(Y, full[, 1], f$B[1, ], lapply(1:p, function(i) t(f$B[1 + K * (i - 1) + 1:K, ])), I[-1, -1], f$E, df, size(p), NULL, p, loglik(crossprod(f$E) / f$n, f$n))
}

vecm <- function(what, variables, k, r) {
  name <<- what; Y <- as.matrix(d[variables]); K <- ncol(Y); D <- rbind(NA, diff(Y))
  if (is.null(k)) { s <- sapply(1:8, function(p) { X <- cbind(1, do.call(cbind, lapply(1:p, function(i) lagged(Y, 8, i)))); E <- qr.resid(qr(X), lagged(Y, 8, 0)); score(loglik(crossprod(E) / nrow(E), nrow(E)), K * (K * p + 1) + K * (K + 1) / 2, K, nrow(E)) }); k <- order(s)[1] - 1; say("tried", 8); for (i in 1:3) say(paste0("rank[", i, "]"), sort(s)[i]) }
  first <- k + 1; Z <- lagged(D, first, 0); B1 <- lagged(Y, first, 1); n <- nrow(Z); X <- cbind(rep(1, n), if (k > 0) do.call(cbind, lapply(1:k, function(i) lagged(D, first, i))))
  R0 <- qr.resid(qr(X), Z); R1 <- qr.resid(qr(X), B1); S <- function(a, b) crossprod(a, b) / n
  e <- eigen(solve(S(R1, R1), S(R1, R0) %*% solve(S(R0, R0), S(R0, R1)))); v <- Re(e$values); tr <- -n * rev(cumsum(rev(log(1 - v))))
  for (i in 1:K) { say(paste0("rank.trace[", i - 1, "]"), tr[i]); say(paste0("rank.largest[", i - 1, "]"), -n * log(1 - v[i])); say(paste0("rank.limit[", i - 1, "]"), trace[K - i + 1]); say(paste0("rank.largest.limit[", i - 1, "]"), largest[K - i + 1]) }
  if (is.null(r)) r <- c(which(tr < rev(trace[1:K])) - 1, K - 1)[1]
  nm <- variables; rest <- if (r > 0) (r + 1):K
  beta <- if (r > 0) { b <- Re(e$vectors[, 1:r, drop = FALSE]); b %*% solve(b[1:r, , drop = FALSE]) }
  G <- cbind(X[, 1], if (r > 0) B1 %*% beta, X[, -1]); B <- qr.solve(G, Z); E <- Z - G %*% B; df <- n - ncol(G); Sd <- crossprod(E) / df; Sn <- crossprod(E) / n; I <- solve(crossprod(G)); se <- function(i, j) sqrt(I[i, i] * Sd[j, j])
  t2 <- function(z) 2 * pt(-abs(z), df)
  if (r > 0) {
    alpha <- t(B[1 + 1:r, , drop = FALSE]); a <- solve(t(alpha) %*% solve(Sn, alpha)); b <- solve(crossprod(R1[, rest, drop = FALSE]))
    for (j in 1:r) rows("longRun", nm[j], nm[rest], -beta[rest, j], sqrt(a[j, j] * diag(b)), qnorm(.975), function(z) 2 * pnorm(-abs(z)))
    for (j in 1:K) rows("adjustment", nm[j], paste("Gap of", nm[1:r]), alpha[j, ], sapply(1 + 1:r, se, j), qt(.975, df), t2)
  }
  s <- c(1, if (k > 0) 1 + r + 1:(K * k)); titles <- c("Constant", if (k > 0) sapply(1:k, function(i) paste0("Change of ", nm, " lag ", i)))
  for (j in 1:K) rows("shortRun", nm[j], titles, B[s, j], sapply(s, se, j), qt(.975, df), t2)
  # In levels.
  M <- matrix(0, r + K * k, K * first); if (r > 0) M[1:r, 1:K] <- t(beta); for (i in seq_len(k)) { w <- r + K * (i - 1) + 1:K; M[w, K * (i - 1) + 1:K] <- diag(K); M[w, K * i + 1:K] <- -diag(K) }
  W <- t(B[-1, , drop = FALSE]) %*% M; W[, 1:K] <- W[, 1:K] + diag(K)
  report(Y, Y[, 1], B[1, ], lapply(1:first, function(i) W[, K * (i - 1) + 1:K]), t(M) %*% I[-1, -1, drop = FALSE] %*% M, E, df, K * (1 + K * k) + K * r + (K - r) * r + K * (K + 1) / 2, r, k, loglik(Sn, n))
}
var("var", c("output", "prices", "interest"), 2)
var("var.automatic", c("prices", "output"), NULL, 12)
vecm("vecm", c("wages", "rents", "fares"), 1, NULL)
vecm("vecm.one", c("fares", "wages", "rents"), 2, 1)
vecm("vecm.none", c("fares", "rents"), 0, 0)
vecm("vecm.automatic", c("rents", "wages"), NULL, NULL)
