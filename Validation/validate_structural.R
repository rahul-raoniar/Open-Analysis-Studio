# Reference results from R for structural time series models, without a Kalman filter: the whole series is one normal vector whose first states are unknown.
# Everything follows from matrices of the size of the series. Usage: Rscript validate_structural.R <data folder>
folder <- commandArgs(trailingOnly = TRUE)[1]
read <- function(file) { d <- read.csv(file.path(folder, file)); d[order(d$month), ] }
say <- function(key, value) cat(paste0(name, ".", key, ",", sprintf("%.15g", as.numeric(value)), "\n"), sep = "")

model <- function(what, d, value, trend, m = 1, x = NULL, changing = FALSE, kept = 0) {
  name <<- what; known <- sum(!is.na(d[[value]])); n <- known - kept; y <- d[[value]][1:n]; X <- as.matrix(d[x]); H <- if (kept) kept else 12
  slope <- trend != "level"; s0 <- 1 + slope + 1; q <- 1 + slope + (m - 1) + length(x); e0 <- q - length(x)
  Tm <- diag(q); if (slope) Tm[1, 2] <- 1
  if (m > 1) { w <- s0:(s0 + m - 2); Tm[w, w] <- 0; Tm[w[1], w] <- -1; if (m > 2) Tm[cbind(w[-1], w[-(m - 1)])] <- 1 }
  N <- n + H; row <- function(t) if (nrow(X) && ncol(X)) X[min(t, nrow(X)), ] else NULL
  Z <- t(sapply(1:N, function(t) { z <- numeric(q); z[1] <- 1; if (m > 1) z[s0] <- 1; if (length(x)) z[(e0 + 1):q] <- row(t); z })); if (q == 1) Z <- matrix(Z, N, 1)
  moved <- c(if (trend != "smooth") 1, if (slope) 2, if (m > 1) s0, if (changing) (e0 + 1):q)
  powers <- vector("list", N); powers[[1]] <- diag(q); for (t in 2:N) powers[[t]] <- Tm %*% powers[[t - 1]]
  # How far a jump of state i at each time reaches into every later state, and into the values.
  jump <- lapply(moved, function(i) lapply(1:N, function(t) { J <- matrix(0, q, N); if (t > 1) for (s in 1:(t - 1)) J[, s] <- powers[[t - s]][, i]; J }))
  A <- t(sapply(1:N, function(t) Z[t, ] %*% powers[[t]])); if (q == 1) A <- matrix(A, N, 1)
  reach <- lapply(jump, function(J) t(sapply(1:N, function(t) Z[t, ] %*% J[[t]])))
  V <- c(list(diag(N)), lapply(reach, tcrossprod)); k <- length(V); use <- 1:n; A1 <- A[use, , drop = FALSE]; V1 <- lapply(V, function(v) v[use, use])
  parts <- function(s) {
    O <- Reduce(`+`, Map(`*`, V1, s^2)); R <- tryCatch(chol(O), error = function(e) NULL); if (is.null(R)) return(NULL)
    Oi <- chol2inv(R); S <- crossprod(A1, Oi %*% A1); P <- Oi - Oi %*% A1 %*% solve(S, t(A1) %*% Oi); u <- drop(P %*% y)
    list(l = -(n * log(2 * pi) + 2 * sum(log(diag(R))) + as.numeric(determinant(S)$modulus) + sum(y * u)) / 2, g = sapply(V1, function(v) sum(u * (v %*% u)) - sum(P * v)) * s, Oi = Oi, S = S, u = u)
  }
  unit <- c(1, ifelse(moved > e0, 1 / sqrt(colMeans(X[use, , drop = FALSE]^2))[pmax(1, moved - e0)], 1)) * sd(diff(y)); best <- NULL
  for (a in c(.15, .6)) for (b in c(.08, .5)) for (c in c(.01, .1)) {
    st <- c(a, ifelse(moved == 1, b, ifelse(moved > e0, 2 * c, c)))
    o <- optim(st, function(s) { r <- parts(s * unit); if (is.null(r)) 1e10 else -r$l }, function(s) { r <- parts(s * unit); if (is.null(r)) 0 * s else -r$g * unit }, method = "BFGS", control = list(reltol = 1e-14, maxit = 500))
    if (is.null(best) || o$value < best$value) best <- o
  }
  s <- abs(best$par); zero <- s < 1e-3; s[zero] <- 0; free <- which(!zero)
  hess <- function(s) { h <- 1e-3 * s[free]; G <- sapply(seq_along(free), function(j) { f <- function(h) (parts(replace(s, free[j], s[free[j]] + h) * unit)$g - parts(replace(s, free[j], s[free[j]] - h) * unit)$g)[free] * unit[free] / (2 * h); (4 * f(h[j] / 2) - f(h[j])) / 3 }); G <- matrix(G, length(free)); (G + t(G)) / 2 }
  for (i in 1:8) s[free] <- s[free] - solve(hess(s), parts(s * unit)$g[free] * unit[free])
  se <- rep(NA, k); se[free] <- sqrt(diag(solve(-hess(s)))) * unit[free]; s <- s * unit; f <- parts(s)
  # The first states, and all later ones given the series.
  C <- t(A1) %*% f$Oi; d0 <- solve(f$S, C %*% y); e <- y - A1 %*% d0
  state <- function(t, use = 1:n) {
    K <- matrix(0, q, N); W <- matrix(0, q, q); for (i in seq_along(moved)) { J <- jump[[i]][[t]]; K <- K + s[i + 1]^2 * J %*% t(reach[[i]]); W <- W + s[i + 1]^2 * tcrossprod(J) }
    K <- K[, 1:n, drop = FALSE]; G <- K %*% f$Oi; B <- powers[[t]] - G %*% A1; list(a = drop(powers[[t]] %*% d0 + G %*% e), v = W - G %*% t(K) + B %*% solve(f$S, t(B)))
  }
  end <- state(n); z95 <- qnorm(.975)
  row2 <- function(part, title, b, se, p = FALSE, upper = b + z95 * se) { say(paste0(part, "[", title, "]"), b); if (!is.na(se)) { say(paste0(part, ".se[", title, "]"), se); if (p && 2 * pnorm(-abs(b / se)) > 1e-30) say(paste0(part, ".p[", title, "]"), 2 * pnorm(-abs(b / se))); say(paste0(part, ".upper[", title, "]"), upper) } }
  for (j in seq_along(x)) row2("regression", x[j], end$a[e0 + j], sqrt(end$v[e0 + j, e0 + j]), TRUE)
  row2("finish", "Level", end$a[1], sqrt(end$v[1, 1])); if (slope) row2("finish", "Slope", end$a[2], sqrt(end$v[2, 2])); if (m > 1) row2("finish", "Season", end$a[s0], sqrt(end$v[s0, s0]))
  titles <- c("Irregular part", sapply(moved, function(i) if (i == 1) "Level" else if (slope && i == 2) "Slope" else if (i > e0) paste("Coefficient of", x[i - e0]) else "Season"))
  for (i in 1:k) row2("deviation", titles[i], s[i], se[i], upper = s[i] * exp(z95 * se[i] / s[i]))
  np <- k + q; say("loglik", f$l); say("aicc", -2 * f$l + 2 * np + 2 * np * (np + 1) / (n - np - 1)); say("bic", -2 * f$l + log(n) * np)
  # One-step forecasts, each from the values before it alone. They begin when these tell all first states apart.
  O <- Reduce(`+`, Map(`*`, V, s^2)); ahead <- function(past, t) { Oi <- solve(O[past, past]); S <- solve(t(A[past, , drop = FALSE]) %*% Oi %*% A[past, , drop = FALSE]); d <- S %*% t(A[past, , drop = FALSE]) %*% Oi %*% y[past]; g <- O[t, past] %*% Oi; b <- A[t, ] - g %*% A[past, , drop = FALSE]; c(sum(A[t, ] * d) + g %*% (y[past] - A[past, ] %*% d), O[t, t] - g %*% O[past, t] + b %*% S %*% t(b)) }
  one <- sapply((q + 1):n, function(t) ahead(1:(t - 1), t)); r <- (y[(q + 1):n] - one[1, ]) / sqrt(one[2, ]); L <- max(k - 1 + 3, if (m > 1) min(2 * m, length(r) %/% 5) else min(10, length(r) %/% 5)); test <- Box.test(r, L, "Ljung-Box", fitdf = k - 1); say("ljung", test$statistic); say("ljung.p", test$p.value)
  for (t in c(20, 60, n)) { a <- state(t); put <- function(label, i) { say(paste0(label, ".", t), a$a[i]); say(paste0(label, ".upper.", t), a$a[i] + z95 * sqrt(a$v[i, i])) }; put("level", 1); if (slope) put("slope", 2); if (m > 1) put("season", s0); if (changing) for (j in seq_along(x)) put(paste0("coefficient[", x[j], "]"), e0 + j) }
  future <- sapply(1:H, function(h) ahead(1:n, n + h))
  for (h in c(1, 2, 6, 12)) { say(paste0("ahead[", h, "].mean"), future[1, h]); say(paste0("ahead[", h, "].lower80"), future[1, h] - qnorm(.9) * sqrt(future[2, h])); say(paste0("ahead[", h, "].upper95"), future[1, h] + z95 * sqrt(future[2, h])) }
  if (kept) say("kept.rmse", sqrt(mean((d[[value]][n + 1:kept] - future[1, ])^2)))
  say("fitted[40]", one[1, 40 - q])
}
series <- read("series.csv"); demand <- read("demand.csv")
work <- list(function() model("level", series, "stable", "level"), function() model("level.effect", series, "effect", "level", x = "stable"), function() model("trend", series, "walk", "slope"),
             function() model("trend.changing", series, "effect", "level", x = c("stable", "walk"), changing = TRUE), function() model("seasonal", demand, "sales", "slope", 12, kept = 12), function() model("seasonal.smooth", demand, "trips", "smooth", 12, x = "price"))
for (x in parallel::mclapply(work, function(f) capture.output(f()), mc.cores = 4, mc.preschedule = FALSE)) writeLines(x)
