# Reference results from R for Conway-Maxwell-Poisson counts with a random intercept (Docs/Maths.md, section 14). Prints key,value pairs.
#
# The integrals use Gauss-Legendre points on short intervals side by side, where the app searches for the regions that count and Python
# uses one even grid. log lambda comes from bisection and then Newton steps in the mean itself.
# Usage: validate_cmp_groups.R <data folder> [name of one model]
arguments <- commandArgs(trailingOnly = TRUE)
D <- read.csv(file.path(arguments[1], "workshops.csv"))
D$shift <- relevel(factor(D$shift), "Day"); D$trained <- relevel(factor(D$trained), "No")
offset <- log(D$hours); shops <- sort(unique(D$workshop)); group <- match(D$workshop, shops); J <- length(shops); n <- nrow(D)
critical <- qnorm(0.975)
at <- data.frame(experience = 5, shift = factor("Night", levels(D$shift)), trained = factor("Yes", levels(D$trained)))
K <- as.numeric(0:20000); LF <- lfactorial(K)

legendre <- function(size) { i <- seq_len(size - 1); m <- matrix(0, size, size); m[cbind(i, i + 1)] <- m[cbind(i + 1, i)] <- i / sqrt(4 * i^2 - 1); eigen(m, symmetric = TRUE) }
line <- function(parts, size) {
  e <- legendre(size); half <- 7.5 / parts; middle <- seq(-7.5 + half, 7.5 - half, length.out = parts)
  v <- as.vector(outer(e$values * half, middle, `+`))
  list(v = v, w = rep(log(2 * e$vectors[1, ]^2 * half), parts) + dnorm(v, log = TRUE)) }
coarse <- line(16, 8); rule <- line(24, 10)                    # the coarse rule only for the climbs

# log lambda, log Z, the moments and the chances of 0 to 3 for each row.
cmp <- function(mu, nu, start = NULL, halvings = 12) {
  warm <- !is.null(start)
  top <- ceiling(max(mu) + 14 * sqrt(max(mu) / min(1, nu)) + 60); k <- K[1:top]; f <- LF[1:top]
  base <- outer(f, -nu)                                       # one column for each row of the data
  sums <- function(t) { a <- base + outer(k, t); m <- a[cbind(max.col(t(a), "first"), seq_along(t))]; p <- exp(a - rep(m, each = top)); s <- colSums(p)
    list(Z = m + log(s), p = p / rep(s, each = top)) }
  if (is.null(start)) {
    low <- rep(-30, length(mu)); high <- nu * log(mu + 2) + 3
    if (min(nu) < 1) high <- pmin(high, nu * log(top / 3))    # beyond this the sums would not end
    for (i in 1:halvings) { t <- (low + high) / 2; big <- colSums(sums(t)$p * k) > mu; high[big] <- t[big]; low[!big] <- t[!big] }
    start <- (low + high) / 2
  }
  t <- start
  for (i in 1:60) {
    r <- sums(t); m <- colSums(r$p * k); v <- colSums(r$p * k^2) - m^2
    if (max(abs(m / mu - 1)) < 3e-14) break
    step <- (mu - m) / v; new <- t + pmax(-0.5, pmin(0.5, step)); if (all(new == t)) break; t <- new
  }
  if (max(abs(m / mu - 1)) > 1e-11 && halvings < 60) return(cmp(mu, nu, NULL, if (warm) 12 else 60))  # Newton lost its way
  stopifnot(max(r$p[top, ]) < 1e-14, max(abs(m / mu - 1)) < 1e-11)
  L <- colSums(r$p * f); list(t = t, Z = r$Z, L = L, V = v, C = colSums(r$p * f * k) - m * L, few = r$p[1:4, ])
}
slopes <- function(f, p) sapply(seq_along(p), function(k) {  # four-point differences; one column for each parameter
  h <- 1e-3 * max(1, abs(p[k])); e <- replace(numeric(length(p)), k, h)
  (8 * (f(p + e) - f(p - e)) - (f(p + 2 * e) - f(p - 2 * e))) / (12 * h) })

seen <- new.env()
likelihood <- function(p, y, X, Z, on, what = "gradient", A = rule) {
  k <- ncol(X); m <- ncol(Z); eta <- drop(X %*% p[1:k]) + offset; nu <- exp(drop(Z %*% p[k + 1:m])); s <- if (on) exp(p[k + m + 1]) else 0
  if (!on) A <- list(v = 0, w = 0)
  l <- lfactorial(y); q <- length(A$v); G <- matrix(0, J, q); d1 <- d2 <- matrix(0, n, q)
  for (i in seq_len(q)) {
    mu <- exp(eta + s * A$v[i]); name <- paste(q, i); r <- cmp(mu, nu, seen[[name]]); assign(name, r$t, envir = seen)
    G[, i] <- rowsum(y * r$t - r$Z - nu * l, group) + A$w[i]
    d1[, i] <- (y - mu) * mu / r$V; d2[, i] <- nu * ((y - mu) * r$C / r$V - (l - r$L))
  }
  top <- apply(G, 1, max); P <- exp(G - top); total <- rowSums(P); value <- sum(top + log(total))
  if (what == "value") return(value)
  P <- P / total; if (what == "effects") return(drop(P %*% A$v) * s)
  P <- P[group, , drop = FALSE]
  list(value = value, gradient = c(crossprod(X, rowSums(P * d1)), crossprod(Z, rowSums(P * d2)), if (on) sum((P * d1) %*% (s * A$v))))
}
fit <- function(y, X, Z, on, start) {
  kept <- new.env(); both <- function(p) { if (!identical(kept$p, p)) { kept$r <- likelihood(p, y, X, Z, on, A = coarse); kept$p <- p }; kept$r }
  U <- diag(length(start)); first <- 0                        # variables with mean 0 and standard deviation 1; p = U q
  for (M in list(X, Z)) { for (j in seq_len(ncol(M))[-1]) { size <- sd(M[, j]); U[first + j, first + j] <- 1 / size; U[first + 1, first + j] <- -mean(M[, j]) / size }
    first <- first + ncol(M) }
  p <- drop(U %*% nlminb(solve(U, start), function(q) -both(drop(U %*% q))$value, function(q) -drop(crossprod(U, both(drop(U %*% q))$gradient)),
                         control = list(step.max = 0.5, rel.tol = 1e-11))$par)
  H <- slopes(function(x) likelihood(x, y, X, Z, on, A = coarse)$gradient, p); H <- (H + t(H)) / 2
  for (turn in 1:20) { step <- solve(H, likelihood(p, y, X, Z, on)$gradient); p <- p - step; if (max(abs(step)) < 1e-11) break }
  stopifnot(max(eigen(H, symmetric = TRUE)$values) < 0)
  list(p = p, value = likelihood(p, y, X, Z, on, "value"))
}

report <- function(name, outcome, second) {
  put <- function(key, value) cat(sprintf("%s.%s,%.17g\n", name, key, value), sep = "")
  y <- D[[outcome]]; formula <- ~ experience + shift + trained; vars <- c("experience", "shift", "trained")
  X <- model.matrix(formula, D); Z <- if (length(second)) model.matrix(reformulate(second), D) else matrix(1, n, 1, dimnames = list(NULL, "(Intercept)"))
  own <- c("Constant", vars)[attr(X, "assign") + 1]; zown <- c("Constant", second)[(if (length(second)) attr(Z, "assign") else 0) + 1]
  label <- function(names) sub("^trained", "trained=", sub("^shift", "shift=", sub("(Intercept)", "Constant", names, fixed = TRUE)))
  terms <- label(colnames(X)); zterms <- label(colnames(Z)); k <- ncol(X); m <- ncol(Z)
  ordinary <- fit(y, X, Z, FALSE, c(log(sum(y) / sum(exp(offset))), rep(0, k - 1 + m)))
  ends <- lapply(c(0.3, 0.8), function(s) fit(y, X, Z, TRUE, c(ordinary$p, log(s))))
  best <- ends[[which.max(sapply(ends, `[[`, "value"))]]; p <- best$p; value <- best$value
  stopifnot(abs(likelihood(p, y, X, Z, TRUE, "value", line(30, 10)) - value) < 1e-9)
  V <- solve(-slopes(function(x) likelihood(x, y, X, Z, TRUE)$gradient, p)); V <- (V + t(V)) / 2; se <- sqrt(diag(V))
  without <- function(columns, zcolumns = integer()) { keep <- setdiff(1:k, columns); zkeep <- setdiff(1:m, zcolumns)
    fit(y, X[, keep, drop = FALSE], Z[, zkeep, drop = FALSE], TRUE, p[c(keep, k + zkeep, k + m + 1)])$value }
  chi <- function(G, df) pchisq(G, df, lower.tail = FALSE)
  put("n", n); put("loglik", value); null <- without(2:k); put("loglik.null", null)
  put("aic", -2 * value + 2 * length(p)); put("bic", -2 * value + log(n) * length(p))
  put("overall.stat", 2 * (value - null)); put("overall.p", chi(2 * (value - null), k - 1))
  i <- 1:k
  put(paste0("coef[", terms, "]"), p[i]); put(paste0("se[", terms, "]"), se[i]); put(paste0("stat[", terms, "]"), p[i] / se[i])
  put(paste0("p[", terms, "]"), 2 * pnorm(-abs(p[i] / se[i])))
  put(paste0("lower[", terms, "]"), p[i] - critical * se[i]); put(paste0("upper[", terms, "]"), p[i] + critical * se[i])
  if (length(second)) { put(paste0("second.coef[", zterms, "]"), p[k + 1:m]); put(paste0("second.se[", zterms, "]"), se[k + 1:m]) }
  j <- c(if (!length(second)) k + 1, k + m + 1); kinds <- c(if (!length(second)) "cmpDispersion", "groupDeviation")
  put(paste0("extra[", kinds, "]"), exp(p[j])); put(paste0("extra.se[", kinds, "]"), exp(p[j]) * se[j])
  put(paste0("extra.lower[", kinds, "]"), exp(p[j] - critical * se[j])); put(paste0("extra.upper[", kinds, "]"), exp(p[j] + critical * se[j]))
  R <- cor(X[, -1])
  for (v in vars) { columns <- which(own == v); G <- 2 * (value - without(columns)); i <- columns - 1
    put(paste0("test.stat[", v, "]"), G); put(paste0("test.p[", v, "]"), chi(G, length(columns)))
    put(paste0("vif[", v, "]"), (det(R[i, i, drop = FALSE]) * det(R[-i, -i, drop = FALSE]) / det(R))^(1 / length(i))) }
  for (v in second) { columns <- which(zown == v); G <- 2 * (value - without(integer(), columns))
    put(paste0("second.test.stat[", v, "]"), G); put(paste0("second.test.p[", v, "]"), chi(G, length(columns))) }
  G <- 2 * (value - ordinary$value); put("extra.stat", G); put("extra.p", chi(G, 1) / 2)
  if (length(second)) { G <- 2 * (value - without(integer(), 2:m)); df <- m - 1 } else {  # one dispersion, or Poisson
    f <- function(q) { mu <- exp(outer(drop(X %*% q[1:k]) + offset, exp(q[k + 1]) * rule$v, `+`)); G <- sweep(rowsum(matrix(dpois(y, mu, log = TRUE), n), group), 2, rule$w, `+`)
      top <- apply(G, 1, max); sum(top + log(rowSums(exp(G - top)))) }
    q <- optim(p[-(k + 1)], function(q) -f(q), method = "BFGS", control = list(reltol = 1e-14, maxit = 500, parscale = c(se[1:k], se[k + 2])))$par
    q <- q - solve(slopes(function(x) slopes(f, x), q), slopes(f, q)); G <- 2 * (value - f(q)); df <- 1 }
  put("intercept.stat[cmpDispersion]", G); put("intercept.p[cmpDispersion]", chi(G, df))
  put(paste0("group[", shops[1:5], "]"), likelihood(p, y, X, Z, TRUE, "effects")[1:5])
  eta <- drop(X %*% p[1:k]) + offset; nu <- exp(drop(Z %*% p[k + 1:m]))
  few <- rowSums(sapply(seq_along(rule$v), function(i) rowMeans(cmp(exp(eta + exp(p[k + m + 1]) * rule$v[i]), nu)$few) * exp(rule$w[i])))
  put(paste0("count.share[", 0:3, "]"), few)
  average <- function(p, X, offset) exp(drop(X %*% p[1:k]) + offset + exp(2 * p[k + m + 1]) / 2)
  delta <- function(f) { g <- as.numeric(slopes(f, p)); sqrt(sum(g * (V %*% g))) }
  for (j in 2:k) {
    f <- if (is.numeric(D[[own[j]]])) function(p) p[j] * mean(average(p, X, offset)) else function(p) {
      A <- X; A[, own == own[j]] <- 0; B <- A; B[, j] <- 1; mean(average(p, B, offset) - average(p, A, offset)) }
    put(paste0("ame[", terms[j], "]"), f(p)); put(paste0("ame.se[", terms[j], "]"), delta(f))
  }
  f <- function(p) log(average(p, model.matrix(formula, at), log(2))); half <- critical * delta(f)
  put("predict", exp(f(p))); put("predict.lower", exp(f(p) - half)); put("predict.upper", exp(f(p) + half))
}
cases <- list(cmp.workshops.boxes = list("boxes", character()), cmp.workshops.faults = list("faults", character()),
              hcmp.workshops.boxes = list("boxes", c("experience", "trained")), hcmp.workshops.faults = list("faults", "trained"))
for (name in if (length(arguments) > 1) arguments[2] else names(cases)) do.call(report, c(list(name), cases[[name]]))
