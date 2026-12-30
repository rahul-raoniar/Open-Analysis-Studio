# Functions shared by validate.R and validate_slopes.R.
richardson <- function(f) {
  a <- lapply(c(1, 1 / 2, 1 / 4), f)
  b <- list((4 * a[[2]] - a[[1]]) / 3, (4 * a[[3]] - a[[2]]) / 3)
  (16 * b[[2]] - b[[1]]) / 15
}
unit <- function(p, j, h) replace(numeric(length(p)), j, h)
gradient <- function(f, p, s) sapply(seq_along(p), function(j)
  richardson(function(k) (f(p + unit(p, j, 0.1 * k * s[j])) - f(p - unit(p, j, 0.1 * k * s[j]))) / (0.2 * k * s[j])))
hessian <- function(f, p, s) {
  H <- matrix(0, length(p), length(p))
  f0 <- f(p)
  for (i in seq_along(p)) for (j in seq_len(i)) {
    H[i, j] <- H[j, i] <- richardson(function(k) {
      a <- unit(p, i, 0.2 * k * s[i]); b <- unit(p, j, 0.2 * k * s[j])
      if (i == j) (f(p + a) - 2 * f0 + f(p - a)) / (0.2 * k * s[i])^2
      else (f(p + a + b) - f(p + a - b) - f(p - a + b) + f(p - a - b)) / (0.16 * k^2 * s[i] * s[j])
    })
  }
  H
}
scales <- function(f, p) sapply(seq_along(p), function(j) {
  s <- 0.1
  for (r in 1:20) {
    curvature <- -(f(p + unit(p, j, s)) - 2 * f(p) + f(p - unit(p, j, s))) / s^2
    s <- if (is.finite(curvature) && curvature > 0) 0.2 / sqrt(curvature) else s / 10
  }
  s * 5
})
polish <- function(f, p) {
  s <- scales(f, p)
  for (r in 1:3) p <- p - drop(solve(hessian(f, p, s), gradient(f, p, s)))
  list(par = p, V = solve(-hessian(f, p, s)))
}
prepare <- function(data, needed, vars, refs) {
  data <- data[complete.cases(data[, c(needed, vars)]), c(needed, vars)]
  for (v in names(refs)) data[[v]] <- relevel(factor(data[[v]]), ref = refs[[v]])
  X <- model.matrix(reformulate(vars), data)
  labels <- c("Constant", unlist(lapply(vars, function(v)
    if (v %in% names(refs)) paste0(v, "=", levels(data[[v]])[-1]) else v)))
  list(data = data, X = X, labels = labels, assign = attr(X, "assign"), vars = vars, refs = refs)
}
crit <- qnorm(0.975)

# fit(vars) gives the package's estimates and log-likelihood; ll(p, X) is written here.
# labels names the coefficients, which come first in p.
mlreport <- function(name, m, fit, ll, labels = m$labels, null = NULL, pseudo = TRUE, V = NULL) {
  put <- function(key, value) out(paste0(name, ".", key), value)
  full <- fit(m$vars)
  est <- polish(function(p) ll(p, m$X), full$par)
  stopifnot(max(abs(est$par - full$par) / sqrt(diag(est$V))) < 1e-2,
            abs(ll(full$par, m$X) - full$value) < 1e-6)
  # Where the package has the exact observed information, use it; the numerical one must agree.
  if (!is.null(full$V)) {
    stopifnot(max(abs(sqrt(diag(full$V)) / sqrt(diag(est$V)) - 1)) < 1e-6)
    est$V <- full$V
  }
  if (!is.null(V)) est$V <- V(est)
  p <- est$par; V <- est$V; n <- nrow(m$X)
  null <- if (is.null(null)) fit(character())$value else null
  value <- ll(p, m$X)
  q <- length(labels) / length(m$labels)
  slopes <- sum(!grepl("Constant$", labels))
  put("n", n); put("loglik", value); put("loglik.null", null)
  put("aic", 2 * length(p) - 2 * value); put("bic", log(n) * length(p) - 2 * value)
  put("overall.stat", 2 * (value - null))
  put("overall.p", pchisq(2 * (value - null), slopes, lower.tail = FALSE))
  if (pseudo) put("pseudo.r2", 1 - value / null)
  coefficients(name, labels, p, sqrt(diag(V)))
  R <- cor(m$X[, -1])
  for (k in seq_along(m$vars)) {
    own <- which(m$assign[-1] == k)
    g <- 2 * (value - fit(m$vars[-k])$value)
    put(paste0("test.stat[", m$vars[k], "]"), g)
    put(paste0("test.p[", m$vars[k], "]"),
        pchisq(g, slopes * length(own) / (length(m$labels) - 1), lower.tail = FALSE))
    put(paste0("vif[", m$vars[k], "]"), (det(R[own, own, drop = FALSE]) *
      det(R[-own, -own, drop = FALSE]) / det(R))^(1 / length(own)))
  }
  est
}
coefficients <- function(name, labels, b, se) for (j in seq_along(labels)) {
  key <- paste0("[", labels[j], "]")
  put <- function(k, value) out(paste0(name, ".", k, key), value)
  put("coef", b[j]); put("se", se[j]); put("stat", b[j] / se[j]); put("p", 2 * pnorm(-abs(b[j] / se[j])))
  put("lower", b[j] - crit * se[j]); put("upper", b[j] + crit * se[j])
}
# Values of a function of the parameters, with delta-method standard errors.
delta <- function(f, est) {
  J <- gradientRows(f, est$par, sqrt(diag(est$V)))
  sqrt(diag(J %*% est$V %*% t(J)))
}
gradientRows <- function(f, p, s) matrix(sapply(seq_along(p), function(j)
  richardson(function(k) (f(p + unit(p, j, 0.1 * k * s[j])) - f(p - unit(p, j, 0.1 * k * s[j]))) / (0.2 * k * s[j]))),
  ncol = length(p))
# Average marginal effects of mean(p, X), which returns one column per outcome category.
ames <- function(name, m, est, mean, categories = "") {
  effects <- function(p) unlist(lapply(seq_along(m$vars), function(k) {
    own <- which(m$assign == k)
    lapply(own, function(j) {
      if (!(m$vars[k] %in% names(m$refs))) {
        h <- 1e-2 * sd(m$X[, j])
        return(colMeans(richardson(function(r) {
          up <- m$X; down <- m$X
          up[, j] <- up[, j] + r * h; down[, j] <- down[, j] - r * h
          (mean(p, up) - mean(p, down)) / (2 * r * h)
        })))
      }
      off <- m$X; off[, own] <- 0
      on <- off; on[, j] <- 1
      colMeans(mean(p, on) - mean(p, off))
    })
  }))
  value <- effects(est$par); se <- delta(effects, est)
  keys <- outer(ifelse(categories == "", "", paste0(categories, ":")), m$labels[-1], paste0)
  for (j in seq_along(value)) {
    out(paste0(name, ".ame[", keys[j], "]"), value[j])
    out(paste0(name, ".ame.se[", keys[j], "]"), se[j])
  }
}
extra <- function(name, kind, log.value, se) {
  put <- function(k, value) out(paste0(name, ".", k, "[", kind, "]"), value)
  put("extra", exp(log.value)); put("extra.se", exp(log.value) * se)
  put("extra.lower", exp(log.value - crit * se)); put("extra.upper", exp(log.value + crit * se))
}
row <- function(m, at) {
  new <- as.data.frame(at)
  for (v in names(m$refs)) new[[v]] <- factor(new[[v]], levels(m$data[[v]]))
  model.matrix(reformulate(m$vars), new)
}
# Gauss-Legendre points on equal pieces of [-reach, reach].
legendre <- function(pieces, reach = 9, n = 10) {
  i <- seq_len(n - 1); b <- i / sqrt(4 * i^2 - 1); J <- matrix(0, n, n)
  J[cbind(i, i + 1)] <- J[cbind(i + 1, i)] <- b
  e <- eigen(J, symmetric = TRUE); half <- reach / pieces
  centres <- -reach + half * (2 * seq_len(pieces) - 1)
  list(v = as.vector(outer(e$values * half, centres, `+`)), w = rep(2 * e$vectors[1, ]^2 * half, pieces))
}

# The multinomial probit (Docs/Maths.md, section 12), in probit_rows.c. `eta` holds a matrix of indices for each category but the base, y the
# category of each row from 0. Gives log P, its first derivatives and, if asked, its second ones in the indices.
probitRows <- function(eta, y, second = FALSE) {
  if (!is.loaded("probit_rows")) {
    file <- file.path(tempdir(), "probit_rows.c"); file.copy(file.path(here, "probit_rows.c"), file)
    system2(file.path(R.home("bin"), "R"), c("CMD", "SHLIB", shQuote(file)), stdout = FALSE); dyn.load(sub("c$", "so", file))
  }
  E <- length(eta); size <- dim(eta[[1]]); n <- prod(size); shape <- function(x) array(x, size)
  # A trial value so extreme that an index overflows has no likelihood, and the search turns back from it.
  if (!all(is.finite(unlist(eta)))) { none <- shape(rep(NaN, n)); return(list(log = none, g = rep(list(none), E), H = if (second) matrix(rep(list(none), E * E), E))) }
  a <- .C("probit_rows", as.double(unlist(eta)), as.integer(rep(y, length.out = n)), as.integer(n), E, as.integer(second), log = double(n), g = double(n * E),
          H = double(if (second) n * E * E else 0))[c("log", "g", "H")]
  at <- function(x, k) shape(x[(k - 1) * n + seq_len(n)])
  list(log = shape(a$log), g = lapply(seq_len(E), function(c) at(a$g, c)),
       H = if (second) matrix(lapply(seq_len(E * E), function(k) at(a$H, k)), E))
}
