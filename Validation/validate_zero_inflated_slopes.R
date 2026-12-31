# Reference results from R for zero-inflated counts with random slopes (Docs/Maths.md, section 15). Prints key,value pairs.
#
# The integral over the random effects of a group uses products of Gauss-Hermite points, placed by their mean and covariance given
# the data of the group (Naylor & Smith, 1982). The app divides space into boxes and Python uses even grids. The probabilities are
# R's own dpois and dnbinom.
# Usage: validate_zero_inflated_slopes.R <data folder> [name of one model]
arguments <- commandArgs(trailingOnly = TRUE)
D <- read.csv(file.path(arguments[1], "clinic_visits.csv")); D <- D[order(D$clinic), ]
D$plan <- relevel(factor(D$plan), "Basic")
y <- D$visits; offset <- log(D$months); clinics <- unique(D$clinic); group <- match(D$clinic, clinics)
J <- length(clinics); n <- length(y); zero <- y == 0; critical <- qnorm(0.975)
at <- data.frame(age_score = 0.5, distance_score = 1, plan = factor("Plus", levels(D$plan)))
# Negative binomial, columns with random effects in the counts and in the extra zeros (1 is the constant), correlated within a part.
cases <- list(zip.clinics.count = list(FALSE, 1:2, integer(), TRUE), zinb.clinics.count = list(TRUE, 1:2, integer(), TRUE),
              zip.clinics.zeros = list(FALSE, integer(), 1:2, TRUE), zinb.clinics.zeros = list(TRUE, integer(), 1:2, TRUE),
              zip.clinics.each = list(FALSE, 2L, 2L, TRUE), zip.clinics.independent = list(FALSE, 1:2, integer(), FALSE),
              zip.clinics.three = list(FALSE, 1L, 1:2, TRUE), zinb.clinics.three = list(TRUE, 1:2, 1L, TRUE))

softplus <- function(x) ifelse(x > 0, x + log1p(exp(-x)), log1p(exp(x)))
slopes <- function(f, p, size = 1e-3) sapply(seq_along(p), function(k) {  # four-point differences; one column for each parameter
  h <- size * max(1, abs(p[k])); e <- replace(numeric(length(p)), k, h)
  (8 * (f(p + e) - f(p - e)) - (f(p + 2 * e) - f(p - 2 * e))) / (12 * h) })
hermite <- function(size) {  # points and weights for the standard normal density
  m <- matrix(0, size, size); i <- seq_len(size - 1); m[cbind(i, i + 1)] <- m[cbind(i + 1, i)] <- sqrt(i)
  e <- eigen(m, symmetric = TRUE); list(v = e$values, w = 2 * log(abs(e$vectors[1, ]))) }
entries <- function(d, correlated) {  # rows and columns of the triangular matrix, row by row
  if (d == 0) return(matrix(0L, 0, 2))
  e <- do.call(rbind, lapply(seq_len(d), function(i) cbind(i, seq_len(i)))); if (correlated) e else e[e[, 1] == e[, 2], , drop = FALSE] }
fill <- function(d, e, values) { L <- matrix(0, d, d); same <- e[, 1] == e[, 2]; L[e] <- ifelse(same, exp(values), values); L }

# A model: its matrices, and where its points lie at present.
build <- function(X, Z, nb, inX, inZ, correlated) {
  m <- new.env(); m$X <- X; m$Z <- Z; m$nb <- nb; m$inX <- inX; m$inZ <- inZ; m$correlated <- correlated
  m$a <- length(inX); m$b <- length(inZ); m$d <- m$a + m$b; m$one <- entries(m$a, correlated); m$two <- entries(m$b, correlated)
  m$head <- ncol(X) + ncol(Z) + nb; m$V <- NULL; m }
factors <- function(m, p) { r <- p[-seq_len(m$head)]; k <- nrow(m$one); list(fill(m$a, m$one, r[seq_len(k)]), fill(m$b, m$two, r[k + seq_len(nrow(m$two))])) }
place <- function(m, middle, roots, size) {  # V[[k]]: coordinate k for each group and point; w: logarithms of the weights
  if (m$d == 0) { m$V <- list(); m$w <- matrix(0, J, 1); return(invisible()) }
  h <- hermite(size); points <- as.matrix(expand.grid(rep(list(h$v), m$d))); logs <- rowSums(as.matrix(expand.grid(rep(list(h$w), m$d))))
  keep <- logs > -90; points <- points[keep, , drop = FALSE]; logs <- logs[keep]
  m$V <- lapply(seq_len(m$d), function(k) middle[, k] + roots[, k, ] %*% t(points))
  if (m$d == 1) m$V <- list(middle[, 1] + outer(roots[, 1, 1], points[, 1]))
  size <- apply(roots, 1, function(r) sum(log(diag(matrix(r, m$d)))))
  m$w <- outer(size, logs + rowSums(points^2) / 2, `+`) - Reduce(`+`, lapply(m$V, `^`, 2)) / 2 }
settle <- function(m, p, rounds, size) {
  if (m$d == 0) return(place(m))
  if (is.null(m$V)) place(m, matrix(0, J, m$d), aperm(array(diag(m$d), c(m$d, m$d, J)), c(3, 1, 2)), size)
  for (round in seq_len(rounds)) {
    P <- likelihood(m, p, "weights"); middle <- sapply(m$V, function(v) rowSums(P * v)); roots <- array(0, c(J, m$d, m$d))
    middle <- matrix(middle, J)
    second <- array(0, c(J, m$d, m$d))
    for (a in seq_len(m$d)) for (b in seq_len(m$d)) second[, a, b] <- rowSums(P * (m$V[[a]] - middle[, a]) * (m$V[[b]] - middle[, b]))
    for (j in 1:J) roots[j, , ] <- t(chol(matrix(second[j, , ], m$d) * 1.1 + diag(1e-6, m$d)))
    place(m, middle, roots, size)
  } }
likelihood <- function(m, p, what = "gradient") {
  k <- ncol(m$X); r <- ncol(m$Z); L <- factors(m, p); eta <- drop(m$X %*% p[1:k]) + offset; zeta <- drop(m$Z %*% p[k + 1:r])
  points <- ncol(m$w); eta <- matrix(eta, n, points); zeta <- matrix(zeta, n, points)
  if (m$a) { U <- m$X[, m$inX, drop = FALSE] %*% L[[1]]; for (c in seq_len(m$a)) eta <- eta + U[, c] * m$V[[c]][group, , drop = FALSE] }
  if (m$b) { W <- m$Z[, m$inZ, drop = FALSE] %*% L[[2]]; for (c in seq_len(m$b)) zeta <- zeta + W[, c] * m$V[[m$a + c]][group, , drop = FALSE] }
  mu <- exp(pmin(eta, 600))
  if (m$nb) { alpha <- exp(p[k + r + 1]); size <- 1 / alpha; count <- dnbinom(y, size = size, mu = mu, log = TRUE) } else count <- dpois(y, mu, log = TRUE)
  count <- matrix(count, n); l <- count - softplus(zeta)
  mixed <- pmax(zeta[zero, , drop = FALSE], count[zero, , drop = FALSE]) + log1p(exp(-abs(zeta[zero, , drop = FALSE] - count[zero, , drop = FALSE])))
  l[zero, ] <- mixed - softplus(zeta[zero, , drop = FALSE])
  G <- rowsum(l, group) + m$w; top <- apply(G, 1, max); P <- exp(G - top); total <- rowSums(P)
  if (what == "value") return(sum(top + log(total)))
  P <- P / total
  if (what == "weights") return(P)
  if (what == "effects") { E <- matrix(sapply(m$V, function(v) rowSums(P * v)), J)
    return(list(E[, seq_len(m$a), drop = FALSE] %*% t(L[[1]]), E[, m$a + seq_len(m$b), drop = FALSE] %*% t(L[[2]]))) }
  P <- P[group, , drop = FALSE]; first <- P; second <- -plogis(zeta) * P
  share <- exp(count[zero, , drop = FALSE] - mixed); first[zero, ] <- first[zero, ] * share; second[zero, ] <- second[zero, ] + (1 - share) * P[zero, ]
  extra <- NULL
  if (m$nb) { extra <- sum(first * -size * (digamma(y + size) - digamma(size) - log1p(alpha * mu) - (y - mu) * alpha / (1 + alpha * mu)))
    first <- first * (y - mu) / (1 + alpha * mu) } else first <- first * (y - mu)
  part <- function(f, U, e, L, from) if (nrow(e)) apply(e, 1, function(x) sum(U[, x[1]] * rowSums(f * m$V[[from + x[2]]][group, , drop = FALSE])) * (if (x[1] == x[2]) L[x[1], x[1]] else 1))
  list(value = sum(top + log(total)), gradient = unname(c(crossprod(m$X, rowSums(first)), crossprod(m$Z, rowSums(second)), extra,
    part(first, m$X[, m$inX, drop = FALSE], m$one, L[[1]], 0), part(second, m$Z[, m$inZ, drop = FALSE], m$two, L[[2]], m$a))))
}

rough <- c(11, 11, 9); fine <- c(60, 50, 26)
fit <- function(m, starts, isFull = TRUE) {
  climb <- function(p) {
    for (turn in 1:12) {
      settle(m, p, 2, rough[max(m$d, 1)]); seen <- new.env()
      both <- function(p) { if (!identical(seen$p, p)) { seen$p <- p; seen$r <- likelihood(m, p) }; seen$r }
      q <- optim(p, function(p) { v <- both(p)$value; if (is.finite(v)) -v else 1e10 }, function(p) -both(p)$gradient, method = "BFGS",
                 control = list(maxit = 300, reltol = 1e-13, fnscale = n))$par
      done <- max(abs(q - p)) < 1e-3; p <- q; if (done || max(abs(p)) > 15) break
    }
    settle(m, p, 2, fine[max(m$d, 1)]); list(p = p, value = likelihood(m, p, "value")) }
  ends <- Filter(function(e) max(abs(e$p)) < 15, lapply(starts, climb))
  best <- ends[[which.max(sapply(ends, `[[`, "value"))]]
  # Models that are only compared need their value alone, in which an error of the parameters counts by its square.
  if (!isFull) {
    settle(m, best$p, 2, fine[max(m$d, 1)]); seen <- new.env()
    both <- function(p) { if (!identical(seen$p, p)) { seen$p <- p; seen$r <- likelihood(m, p) }; seen$r }
    p <- optim(best$p, function(p) -both(p)$value, function(p) -both(p)$gradient, method = "BFGS", control = list(maxit = 100, reltol = 1e-13, fnscale = n))$par
    return(list(p = p, value = likelihood(m, p, "value")))
  }
  p <- best$p; settle(m, p, 2, fine[max(m$d, 1)])
  # Newton steps to the top, with one matrix of second derivatives as long as the steps shrink.
  second <- function(p) { H <- slopes(function(x) likelihood(m, x)$gradient, p); (H + t(H)) / 2 }
  H <- second(p); last <- Inf
  for (turn in 1:30) {
    step <- solve(H, likelihood(m, p)$gradient); p <- p - step
    if (max(abs(step)) < 1e-10) break
    if (max(abs(step)) > last / 3) H <- second(p)
    last <- max(abs(step))
  }
  stopifnot(max(eigen(H, symmetric = TRUE)$values) < 0)
  list(p = p, value = likelihood(m, p, "value"), H = second)
}
line <- seq(-9, 9, by = 0.02); density <- dnorm(line) * 0.02
averaged <- function(zeta, sigma) drop(matrix(plogis(zeta + outer(sigma, line)), length(zeta)) %*% density)
# The p-value when `effects` standard deviations and `others` other parameters are removed.
mixture <- function(g, others, effects) { tail <- function(df) if (df == 0) 0 else pchisq(g, df, lower.tail = FALSE)
  if (effects == 1) (tail(others) + tail(others + 1)) / 2 else tail(others + effects) }

report <- function(name, nb, inX, inZ, correlated) {
  put <- function(key, value) cat(sprintf("%s.%s,%.17g\n", name, key, value), sep = "")
  vars <- c("age_score", "plan"); zeros <- "distance_score"
  X <- model.matrix(~ age_score + plan, D); Z <- model.matrix(~ distance_score, D)
  own <- c("Constant", vars)[attr(X, "assign") + 1]; zown <- c("Constant", zeros)[attr(Z, "assign") + 1]
  terms <- c("Constant", "age_score", "plan=Plus"); zterms <- c("Constant", "distance_score"); k <- 3; r <- 2; q <- as.integer(nb)
  ordinary <- fit(build(X, Z, nb, integer(), integer(), TRUE), list(c(log(sum(y) / sum(exp(offset))) + 0.5, 0, 0, -1, 0, rep(-1, q))))
  m <- build(X, Z, nb, inX, inZ, correlated); sizes <- function(s) c(ifelse(m$one[, 1] == m$one[, 2], log(s), 0), ifelse(m$two[, 1] == m$two[, 2], log(s), 0))
  best <- fit(m, lapply(c(0.5, 1), function(s) c(ordinary$p, sizes(s)))); p <- best$p; value <- best$value; d <- m$d
  V <- solve(-best$H(p)); V <- (V + t(V)) / 2; se <- sqrt(diag(V))
  settle(m, p, 1, fine[d] + c(14, 10, 5)[d]); stopifnot(abs(likelihood(m, p, "value") - value) < 1e-7); settle(m, p, 1, fine[d])
  spreads <- factors(m, p)
  without <- function(columns = integer(), zcolumns = integer(), gone = integer(), zgone = integer(), correlations = correlated) {
    keep <- setdiff(1:k, columns); zkeep <- setdiff(1:r, zcolumns); x <- setdiff(inX, c(columns, gone)); z <- setdiff(inZ, c(zcolumns, zgone))
    start <- function(all, kept, L) if (length(kept)) { i <- match(kept, all); L <- t(chol((L %*% t(L))[i, i, drop = FALSE])); e <- entries(length(i), correlations); ifelse(e[, 1] == e[, 2], log(abs(L[e])), L[e]) }
    fit(build(X[, keep, drop = FALSE], Z[, zkeep, drop = FALSE], nb, match(x, keep), match(z, zkeep), correlations),
        list(c(p[keep], p[k + zkeep], if (nb) p[k + r + 1], start(inX, x, spreads[[1]]), start(inZ, z, spreads[[2]]))), FALSE)$value }
  removed <- function(inside, columns) c(sum(inside %in% columns), nrow(entries(length(inside), correlated)) - nrow(entries(sum(!inside %in% columns), correlated)))
  compare <- function(key, name, G, inside, columns, fixed) { x <- removed(inside, columns)
    put(paste0(key, "stat", name), G); put(paste0(key, "p", name), if (x[1]) mixture(G, fixed + x[2] - x[1], x[1]) else pchisq(G, fixed, lower.tail = FALSE)) }
  put("n", n); put("loglik", value); null <- without(2:k); put("loglik.null", null)
  put("aic", -2 * value + 2 * length(p)); put("bic", -2 * value + log(n) * length(p))
  compare("overall.", "", 2 * (value - null), inX, 2:k, k - 1)
  i <- 1:k
  put(paste0("coef[", terms, "]"), p[i]); put(paste0("se[", terms, "]"), se[i]); put(paste0("stat[", terms, "]"), p[i] / se[i])
  put(paste0("p[", terms, "]"), 2 * pnorm(-abs(p[i] / se[i])))
  put(paste0("lower[", terms, "]"), p[i] - critical * se[i]); put(paste0("upper[", terms, "]"), p[i] + critical * se[i])
  put(paste0("second.coef[", zterms, "]"), p[k + 1:r]); put(paste0("second.se[", zterms, "]"), se[k + 1:r])
  delta <- function(f, size = 1e-3) { g <- as.numeric(slopes(f, p, size)); sqrt(sum(g * (V %*% g))) }
  spread <- function(key, f, change, by) { middle <- f(p); s <- delta(f, 1e-4)
    put(paste0("extra[", key, "]"), change(middle)); put(paste0("extra.se[", key, "]"), s * by(middle))
    put(paste0("extra.lower[", key, "]"), change(middle - critical * s)); put(paste0("extra.upper[", key, "]"), change(middle + critical * s)) }
  if (nb) spread("overdispersion", function(p) p[k + r + 1], exp, exp)
  for (part in 1:2) { inside <- list(inX, inZ)[[part]]; names <- list(terms, zterms)[[part]]; prefix <- c("", "zeros ")[part]
    sigma <- function(p) { L <- factors(m, p)[[part]]; L %*% t(L) }
    for (a in seq_along(inside)) {
      spread(if (inside[a] == 1) c("groupDeviation", "extraZeroDeviation")[part] else paste0(prefix, "sd ", names[inside[a]]), function(p) log(sigma(p)[a, a]) / 2, exp, exp)
      if (correlated) for (b in seq_len(a - 1)) spread(paste0(prefix, "cor ", if (inside[b] == 1) "intercept" else names[inside[b]], ";", names[inside[a]]),
        function(p) { S <- sigma(p); atanh(S[a, b] / sqrt(S[a, a] * S[b, b])) }, tanh, function(x) 1 - tanh(x)^2) } }
  R <- cor(X[, -1])
  for (v in vars) { columns <- which(own == v); compare("test.", paste0("[", v, "]"), 2 * (value - without(columns)), inX, columns, length(columns))
    if (any(columns %in% inX)) compare("slope.", paste0("[", v, "]"), 2 * (value - without(gone = columns)), inX, columns, 0)
    i <- columns - 1; put(paste0("vif[", v, "]"), (det(R[i, i, drop = FALSE]) * det(R[-i, -i, drop = FALSE]) / det(R))^(1 / length(i))) }
  compare("second.test.", "[distance_score]", 2 * (value - without(zcolumns = 2)), inZ, 2, 1)
  if (2 %in% inZ) compare("zeros.slope.", "[distance_score]", 2 * (value - without(zgone = 2)), inZ, 2, 0)
  G <- 2 * (value - ordinary$value); others <- length(p) - m$head - d; put("extra.stat", G); put("extra.p", mixture(G, others, d))
  if (length(inX) && length(inZ)) {
    if (identical(as.integer(inX), 1L)) compare("intercept.", "[groupDeviation]", 2 * (value - without(gone = 1)), inX, 1, 0)
    if (identical(as.integer(inZ), 1L)) compare("intercept.", "[extraZeroDeviation]", 2 * (value - without(zgone = 1)), inZ, 1, 0) }
  E <- likelihood(m, p, "effects")
  for (part in 1:2) { inside <- list(inX, inZ)[[part]]; names <- list(terms, zterms)[[part]]; prefix <- c("", "zeros.")[part]; first <- c(0, k)[part]
    for (a in seq_along(inside)) if (inside[a] == 1) put(paste0(c("group[", "group.zeros[")[part], clinics[1:5], "]"), E[[part]][1:5, a]) else {
      b <- p[first + inside[a]]; put(paste0(prefix, "slope.positive[", names[inside[a]], "]"), pnorm(b / sqrt(sum(spreads[[part]][a, ]^2))))
      put(paste0(prefix, "slope.group[", names[inside[a]], ";", clinics[1:5], "]"), b + E[[part]][1:5, a]) } }
  size <- function(M, inside, L) if (length(inside)) sqrt(rowSums((M[, inside, drop = FALSE] %*% L)^2)) else numeric(nrow(M))
  average <- function(p, X, Z, offset) { L <- factors(m, p)
    exp(drop(X %*% p[1:k]) + offset + size(X, inX, L[[1]])^2 / 2) * (1 - averaged(drop(Z %*% p[k + 1:r]), size(Z, inZ, L[[2]]))) }
  share <- averaged(drop(Z %*% p[k + 1:r]), size(Z, inZ, spreads[[2]])); put("extra.zeros", mean(share))
  mu <- exp(drop(X %*% p[1:k]) + offset + outer(size(X, inX, spreads[[1]]), line))
  for (count in 0:3) { f <- matrix(if (nb) dnbinom(count, size = exp(-p[k + r + 1]), mu = mu) else dpois(count, mu), n) %*% density
    put(paste0("count.share[", count, "]"), mean(share * (count == 0) + (1 - share) * f)) }
  effect <- list(age_score = function(p, h) mean(average(p, replace(X, cbind(1:n, 2), X[, 2] + h), Z, offset)),
                 distance_score = function(p, h) mean(average(p, X, replace(Z, cbind(1:n, 2), Z[, 2] + h), offset)))
  for (v in names(effect)) { g <- effect[[v]]; f <- function(p) (8 * (g(p, 1e-3) - g(p, -1e-3)) - (g(p, 2e-3) - g(p, -2e-3))) / 12e-3
    put(paste0("ame[", v, "]"), f(p)); put(paste0("ame.se[", v, "]"), delta(f)) }
  f <- function(p) mean(average(p, cbind(X[, 1:2], 1), Z, offset) - average(p, cbind(X[, 1:2], 0), Z, offset))
  put("ame[plan=Plus]", f(p)); put("ame.se[plan=Plus]", delta(f))
  x <- model.matrix(~ age_score + plan, at); z <- model.matrix(~ distance_score, at)
  f <- function(p) log(average(p, x, z, log(2))); half <- critical * delta(f)
  put("predict", exp(f(p))); put("predict.lower", exp(f(p) - half)); put("predict.upper", exp(f(p) + half))
}
for (name in if (length(arguments) > 1) arguments[2] else names(cases)) do.call(report, c(list(name), cases[[name]]))
