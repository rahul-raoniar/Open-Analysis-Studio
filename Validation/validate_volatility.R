# Reference results from R for models of volatility. Prints key,value pairs.
# The likelihoods and their derivatives are written here from the equations in Docs/Maths.md. Usage: Rscript validate_volatility.R <data folder>
folder <- commandArgs(trailingOnly = TRUE)[1]
d <- read.csv(file.path(folder, "markets.csv")); d <- d[order(d$day), ]
say <- function(key, value) cat(paste0(name, ".", key, ",", sprintf("%.15g", as.numeric(value)), "\n"), sep = "")
aicc <- function(l, k, n) -2 * l + 2 * k + 2 * k * (k + 1) / (n - k - 1)

# Errors, variances (or their logarithms) and the log-likelihood, each with its derivatives in the parameters: the mean, ω, the effects of errors,
# the asymmetric ones, those of variances, and log(ν - 2).
model <- function(y, kind, a, b, m, t) {
  N <- length(y) - m; asym <- kind != "garch"; isLog <- kind == "egarch"; rows <- m + 1:N
  X <- cbind(rep(1, N), if (m > 0) sapply(1:m, function(i) y[rows - i])); w <- m + 2; A <- w + 1:a; G <- if (asym) w + a + 1:a; B <- if (b > 0) w + a * (1 + asym) + 1:b
  k <- w + a * (1 + asym) + b + t
  run <- function(p, side = NULL) {
    if (!isLog && (p[w] <= 0 || any(p[c(A, B)] < 0) || (asym && any(p[A] + p[G] < 0)))) return(NULL)
    e <- y[rows] - drop(X %*% p[1:(m + 1)]); De <- cbind(-X, matrix(0, N, k - m - 1)); nu <- if (t) 2 + exp(p[k]) else Inf
    size <- if (!t) sqrt(2 / pi) else sqrt((nu - 2) / pi) * exp(lgamma((nu - 1) / 2) - lgamma(nu / 2))
    Dsize <- if (t) size * (1 / (2 * (nu - 2)) + digamma((nu - 1) / 2) / 2 - digamma(nu / 2) / 2) * (nu - 2) else 0
    s <- mean(e^2); Ds <- 2 * colMeans(e * De); v <- numeric(N); Dv <- matrix(0, N, k); first <- seq_len(max(a, b))
    if (isLog) { Ds <- Ds / s; s <- log(s) }
    v[first] <- s; Dv[first, ] <- rep(Ds, each = length(first))
    for (i in (max(a, b) + 1):N) {
      x <- p[w]; Dx <- replace(numeric(k), w, 1)
      for (j in 1:a) {
        u <- e[i - j]; Du <- De[i - j, ]
        if (isLog) {
          z <- u * exp(-v[i - j] / 2); Dz <- Du * exp(-v[i - j] / 2) - z * Dv[i - j, ] / 2; sgn <- if (is.null(side)) sign(z) else side[i - j]
          x <- x + p[A[j]] * (sgn * z - size) + p[G[j]] * z; Dx <- Dx + (p[A[j]] * sgn + p[G[j]]) * Dz
          Dx[A[j]] <- Dx[A[j]] + sgn * z - size; Dx[G[j]] <- Dx[G[j]] + z
          if (t) Dx[k] <- Dx[k] - p[A[j]] * Dsize
        } else {
          below <- asym && (if (is.null(side)) u else side[i - j]) < 0; c <- p[A[j]] + if (below) p[G[j]] else 0
          x <- x + c * u^2; Dx <- Dx + 2 * c * u * Du; Dx[A[j]] <- Dx[A[j]] + u^2; if (below) Dx[G[j]] <- Dx[G[j]] + u^2
        }
      }
      for (j in seq_len(b)) { x <- x + p[B[j]] * v[i - j]; Dx <- Dx + p[B[j]] * Dv[i - j, ]; Dx[B[j]] <- Dx[B[j]] + v[i - j] }
      if (!is.finite(x) || (isLog && abs(x) > 500) || (!isLog && x <= 0)) return(NULL)
      v[i] <- x; Dv[i, ] <- Dx
    }
    h <- if (isLog) exp(v) else v; Dh <- if (isLog) h * Dv else Dv; q <- e^2 / h; Dq <- 2 * e * De / h - q * Dh / h
    if (t) {
      r <- 1 + q / (nu - 2); Dr <- Dq / (nu - 2); Dr[, k] <- Dr[, k] - q / (nu - 2)
      l <- sum(lgamma((nu + 1) / 2) - lgamma(nu / 2) - log(pi * (nu - 2)) / 2 - log(h) / 2 - (nu + 1) / 2 * log(r))
      g <- colSums(-Dh / h / 2 - (nu + 1) / 2 * Dr / r); g[k] <- g[k] + (nu - 2) * (N * (digamma((nu + 1) / 2) - digamma(nu / 2)) / 2 - sum(log(r)) / 2) - N / 2
    } else { l <- sum(-log(2 * pi) / 2 - log(h) / 2 - q / 2); g <- colSums(-Dh / h / 2 - Dq / 2) }
    list(l = l, g = g, e = e, h = h)
  }
  list(run = run, k = k, N = N, w = w, A = A, G = G, B = B, m = m, t = t, isLog = isLog, asym = asym, y = y)
}

fit <- function(M) {
  s <- var(M$y); best <- NULL
  for (a in c(.05, .15)) for (b in if (length(M$B)) c(.5, .8) else 0) {
    p <- numeric(M$k); p[1] <- mean(M$y); p[M$A] <- a / length(M$A); p[M$B] <- if (length(M$B) > 1) c(.7, .3) * b else b
    p[M$w] <- if (M$isLog) log(s) * (1 - b) else s * (1 - a - b); if (M$asym) p[M$G] <- if (M$isLog) -.03 else .02
    if (M$t) p[M$k] <- log(6)
    size <- pmax(abs(p), .05)
    o <- try(optim(p, function(p) { r <- M$run(p); if (is.null(r)) 1e10 else -r$l }, function(p) { r <- M$run(p); if (is.null(r)) rep(0, M$k) else -r$g }, method = "BFGS", control = list(maxit = 1000, reltol = 1e-15, parscale = size)), silent = TRUE)
    if (!inherits(o, "try-error") && (is.null(best) || o$value < best$value)) best <- o
  }
  p <- best$par; u <- rep(1, M$k)
  # Newton's steps, with differences of the exact slopes over about a thousandth of a standard error and every error on its side of zero.
  slope <- function(p, side) { f <- function(h, j) (M$run(replace(p, j, p[j] + h), side)$g - M$run(replace(p, j, p[j] - h), side)$g) / (2 * h); H <- sapply(seq_len(M$k), function(j) (4 * f(u[j] / 2, j) - f(u[j], j)) / 3); (H + t(H)) / 2 }
  side <- sign(M$run(p)$e); u <- pmax(abs(p), .01) * 1e-5; u <- 1e-3 * sqrt(abs(diag(solve(-slope(p, side)))))
  # EGARCH has corners where an error is 0. If the top is on one, that error is held at 0 and the constant follows from it.
  climb <- function(p, at) {
    J <- diag(M$k); if (!is.null(at)) J[1, seq_len(M$m) + 1] <- -M$y[at + M$m - seq_len(M$m)]
    free <- if (is.null(at)) seq_len(M$k) else 2:M$k; J <- J[, free, drop = FALSE]
    hold <- function(p) { if (!is.null(at)) p[1] <- M$y[at + M$m] - sum(p[1 + seq_len(M$m)] * M$y[at + M$m - seq_len(M$m)]); p }
    p <- hold(p)
    for (i in 1:25) { r <- M$run(p); side <- sign(r$e); g <- drop(t(J) %*% r$g); step <- solve(t(J) %*% slope(p, side) %*% J, g); new <- p; new[free] <- p[free] - step; new <- hold(new); q <- M$run(new); if (is.null(q)) break; p <- new; if (sum(g * step) > -1e-20) break }
    r <- M$run(p); list(p = p, l = if (abs(sum(drop(t(J) %*% r$g) * step)) < 1e-12) r$l else -Inf)
  }
  top <- climb(p, NULL)
  if (!is.finite(top$l)) { tries <- lapply(order(abs(M$run(p)$e))[1:6], function(at) climb(p, at)); top <- tries[[which.max(sapply(tries, `[[`, "l"))]] }
  p <- top$p; r <- M$run(p); side <- sign(r$e); side[abs(r$e) < 1e-13] <- 0
  list(p = p, V = solve(-slope(p, side)), r = r, ok = is.finite(top$l))
}

report <- function(what, value, kind, a = 1, b = 1, m = 0, t = FALSE, kept = 0) {
  name <<- what; y <- head(d[[value]], nrow(d) - kept); M <- model(y, kind, a, b, m, t); f <- fit(M); p <- f$p; se <- sqrt(diag(f$V)); k <- M$k; e <- f$r$e; h <- f$r$h; N <- M$N; l <- f$r$l
  nu <- if (t) 2 + exp(p[k]) else Inf
  row <- function(part, title, b, s, test = TRUE, upper = b + qnorm(.975) * s) { say(paste0(part, "[", title, "]"), b); say(paste0(part, ".se[", title, "]"), s); if (test && 2 * pnorm(-abs(b / s)) > 1e-30) say(paste0(part, ".p[", title, "]"), 2 * pnorm(-abs(b / s))); say(paste0(part, ".upper[", title, "]"), upper) }
  titles <- c("Constant", if (m > 0) paste("AR", 1:m), "ω", paste(if (M$isLog) "Size of the error lag" else "Squared error (α) lag", 1:a), if (M$asym) paste(if (M$isLog) "Sign of the error lag" else "Extra if below zero (γ) lag", 1:a),
              if (b > 0) paste(if (M$isLog) "Log variance (β) lag" else "Variance (β) lag", 1:b))
  # The engine reports the constant of the mean as it stands in the equation.
  for (i in seq_along(titles)) row(if (i <= m + 1) "regression" else "variance", titles[i], p[i], se[i], i != M$w)
  if (t) row("variance", "Degrees of freedom (ν)", nu, (nu - 2) * se[k], FALSE, 2 + exp(p[k] + qnorm(.975) * se[k]))
  say("loglik", l); say("aicc", aicc(l, k, N)); say("bic", -2 * l + log(N) * k)
  rest <- sum(p[M$B]) + if (M$isLog) 0 else sum(p[M$A]) + if (M$asym) sum(p[M$G]) / 2 else 0
  say("persistence", rest)
  if (rest > 0 && rest < 1) { say("halfLife", log(.5) / log(rest)); long <- p[M$w] / (1 - rest); say("longRunDeviation", sqrt(if (M$isLog) exp(long) else long)) }
  z <- e / sqrt(h); q <- z^2; L <- max(m + 3, 10); test <- Box.test(z, L, "Ljung-Box", fitdf = m); say("ljung", test$statistic); say("ljung.p", test$p.value)
  E <- embed(q, 11); lm0 <- summary(lm(E[, 1] ~ E[, -1]))$r.squared * nrow(E); say("arch.lags", 10); say("arch", lm0); say("arch.p", pchisq(lm0, 10, lower.tail = FALSE))
  n <- length(y); at <- function(x, t) x[t - m]
  for (t0 in c(20, 60, n)) say(paste0("volatility.", t0), sqrt(at(h, t0)))
  size <- if (!t) sqrt(2 / pi) else sqrt((nu - 2) / pi) * exp(lgamma((nu - 1) / 2) - lgamma(nu / 2))
  v <- if (M$isLog) log(h) else h; u2 <- c(e^2); level <- y; psi <- if (m > 0) c(1, ARMAtoMA(p[1 + 1:m], 0, 11)) else c(1, rep(0, 11)); E1 <- e
  for (i in 1:12) {
    x <- p[M$w]
    for (j in 1:a) { s <- N + i - j
      if (M$isLog) { if (s <= N) x <- x + p[M$A[j]] * (abs(z[s]) - size) + p[M$G[j]] * z[s] }
      else x <- x + if (s <= N) (p[M$A[j]] + if (M$asym && e[s] < 0) p[M$G[j]] else 0) * e[s]^2 else (p[M$A[j]] + if (M$asym) p[M$G[j]] / 2 else 0) * v[s] }
    for (j in seq_len(b)) x <- x + p[M$B[j]] * v[N + i - j]
    v[N + i] <- x; level[n + i] <- p[1] + if (m > 0) sum(p[1 + 1:m] * level[n + i - 1:m]) else 0
  }
  ahead <- if (M$isLog) exp(v[N + 1:12]) else v[N + 1:12]; say("volatility.ahead1", sqrt(ahead[1])); say("volatility.ahead12", sqrt(ahead[12]))
  reach <- function(q) if (t) qt(q, nu) * sqrt((nu - 2) / nu) else qnorm(q)
  for (i in c(1, 2, 6, 12)) { s <- sqrt(sum(psi[i:1]^2 * ahead[1:i])); say(paste0("ahead[", i, "].mean"), level[n + i]); say(paste0("ahead[", i, "].lower80"), level[n + i] - reach(.9) * s); say(paste0("ahead[", i, "].upper95"), level[n + i] + reach(.975) * s) }
  if (kept > 0) say("kept.rmse", sqrt(mean((tail(d[[value]], kept) - level[n + 1:kept])^2)))
  say("fitted[40]", y[40] - at(e, 40))
  invisible(aicc(l, k, N))
}
# The models run side by side, and print in order.
side <- function(work) for (x in parallel::mclapply(work, function(f) capture.output(f()), mc.cores = 4, mc.preschedule = FALSE)) writeLines(x)
side(list(
  function() report("arch", "calm", "garch", 2, 0),
  function() report("garch", "calm", "garch"),
  function() report("garch.t", "returns", "garch", t = TRUE),
  function() report("garch.ar", "returns", "garch", m = 2),
  function() report("gjr", "returns", "gjr"),
  function() report("gjr.t", "returns", "gjr", m = 1, t = TRUE, kept = 12),
  function() report("egarch", "returns", "egarch"),
  function() report("egarch.t", "returns", "egarch", t = TRUE)))
# The winner of the automatic choice, and the scores of the two behind it.
forms <- list(); for (t in c(FALSE, TRUE)) for (s in list(list("garch", 1, 0), list("garch", 2, 0), list("garch", 1, 1), list("garch", 2, 1), list("garch", 1, 2), list("gjr", 1, 1), list("egarch", 1, 1))) forms[[length(forms) + 1]] <- list(s = s, t = t)
all <- parallel::mclapply(forms, mc.cores = 4, mc.preschedule = FALSE, FUN = function(x) { s <- x$s; t <- x$t; tryCatch({ M <- model(d$returns, s[[1]], s[[2]], s[[3]], 0, t); f <- fit(M); list(s = s, t = t, v = if (any(diag(f$V) < 0) || !f$ok) Inf else aicc(f$r$l, M$k, M$N)) }, error = function(e) list(s = s, t = t, v = Inf)) })
o <- order(sapply(all, `[[`, "v")); top <- all[[o[1]]]
report("volatility.automatic", "returns", top$s[[1]], top$s[[2]], top$s[[3]], t = top$t)
say("tried", 14); for (i in 1:3) say(paste0("rank[", i, "]"), all[[o[i]]]$v)
