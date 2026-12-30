# Reference results from R for the multinomial logit with random intercepts and slopes (Docs/Maths.md, section 11) and,
# for the names that start with probit, the multinomial probit (section 12). Prints key,value pairs.
#
# The integral over the random effects is a plain sum over one fixed, fine grid, the same for every group. The gradient and Hessian are
# (129) with (47) and (49), and the averages over new groups have the derivatives (118) to (120).
# Usage: validate_multinomial_groups.R <data folder> [names of models]; without names, all of the logit
arguments <- commandArgs(trailingOnly = TRUE)
here <- dirname(sub("--file=", "", grep("^--file=", commandArgs(), value = TRUE)))
out <- function(key, value) cat(sprintf("%s,%.17g\n", key, value), sep = "")
source(file.path(here, "helpers.R"))
commutes <- list(file = "commutes.csv", group = "person", outcome = "mode", names = c("Car", "Bus", "Train"),
  vars = c("distance_km", "income_thousands", "weather", "travel_card"), refs = list(weather = "Clear", travel_card = "No"),
  at = list(distance_km = 12, income_thousands = 40, weather = "Snow", travel_card = "Yes"))
clinics <- list(file = "clinics.csv", group = "clinic", outcome = "treatment", names = c("Advice", "Exercise", "Medicine", "Surgery"),
  vars = c("severity", "age", "insured"), refs = list(insured = "No"), at = list(severity = 0.5, age = 45, insured = "Yes"))
# Name, data, categories and variables of the random effects, correlated, step of the grid.
cases <- list(
  list("groups", commutes, 1:2, c("Constant", "Constant"), TRUE, 0.2),
  list("groups.independent", commutes, 1:2, c("Constant", "Constant"), FALSE, 0.2),
  list("groups.one", commutes, 2, "Constant", TRUE, 0.05),
  list("groups.slopes", commutes, 1:2, c("distance_km", "distance_km"), FALSE, 0.1),
  list("groups.category", commutes, c(2, 1), c("Constant", "travel_card"), FALSE, 0.2),
  list("groups.four", clinics, 1:3, rep("Constant", 3), TRUE, 0.33),
  list("groups.slope", clinics, c(1, 3, 3), c("Constant", "Constant", "severity"), FALSE, 0.33))
choices <- list(
  list("probit.groups", commutes, 1:2, c("Constant", "Constant"), TRUE, 0.35),
  list("probit.groups.one", commutes, 2, "Constant", TRUE, 0.1),
  list("probit.groups.slopes", commutes, 1:2, c("distance_km", "distance_km"), FALSE, 0.15),
  list("probit.groups.category", commutes, c(2, 1), c("Constant", "travel_card"), FALSE, 0.35),
  list("probit.groups.four", clinics, c(1, 3), c("Constant", "Constant"), TRUE, 0.35))
ball <- function(d, h, reach = 7.5) {
  if (d == 0) return(list(V = matrix(0, 1, 0), log = 0))
  line <- seq(-ceiling(reach / h), ceiling(reach / h)) * h
  V <- as.matrix(expand.grid(rep(list(line), d))); V <- V[rowSums(V^2) <= reach^2, , drop = FALSE]
  list(V = V, log = -rowSums(V^2) / 2 + d * log(h / sqrt(2 * pi)))
}
mixture <- function(g, others, effects) {
  if (effects == 1) (pchisq(g, others + 1, lower.tail = FALSE) + if (others > 0) pchisq(g, others, lower.tail = FALSE) else 0) / 2
  else pchisq(g, others + effects, lower.tail = FALSE)
}

report <- function(name, source, categories, variables, isCorrelated, h) {
  isProbit <- startsWith(name, "probit"); put <- function(key, value) out(paste0("multinomial.", name, ".", key), value)
  m <- prepare(read.csv(file.path(arguments[1], source$file), na.strings = "NA"), c(source$group, source$outcome), source$vars, source$refs)
  X <- m$X; k <- ncol(X); n <- nrow(X); E <- length(source$names) - 1; y <- match(m$data[[source$outcome]], source$names) - 1
  groups <- factor(m$data[[source$group]]); rows <- split(seq_len(n), groups); all <- seq_len(k * E)
  equation <- rep(seq_len(E), each = k); variable <- rep(seq_len(k), E)
  random <- sort(unlist(Map(function(c, v) (c - 1) * k + which(m$assign == match(v, c("Constant", source$vars)) - 1), categories, variables)))
  d <- length(random); isCorrelated <- isCorrelated && d > 1
  entriesOf <- function(d, tied) do.call(rbind, c(list(matrix(0, 0, 2)), lapply(seq_len(d), function(a) cbind(a, if (tied) seq_len(a) else a))))
  factorOf <- function(v, d, tied) { G <- matrix(0, d, d); e <- entriesOf(d, tied); G[e] <- ifelse(e[, 1] == e[, 2], exp(v), v); G }

  # Value, gradient and Hessian of a model with these coefficients and random effects.
  climb <- function(p, columns, kept, tied, want = "all") {
    d <- length(kept); q <- length(columns); grid <- ball(d, h); V <- grid$V; e <- entriesOf(d, tied); b <- numeric(k * E); b[columns] <- p[seq_len(q)]
    G <- factorOf(p[-seq_len(q)], d, tied); U <- V %*% t(G); P <- length(p); inner <- if (d) ifelse(e[, 1] == e[, 2], G[e], 1) else numeric()
    value <- 0; g <- numeric(P); H <- matrix(0, P, P); effects <- matrix(0, length(rows), d)
    own <- c(columns, kept[e[, 1]]); eq <- equation[own]; var <- variable[own]; power <- c(rep(0, q), e[, 2])
    for (r in seq_along(rows)) {
      i <- rows[[r]]; Xi <- X[i, , drop = FALSE]
      eta <- lapply(seq_len(E), function(c) {
        eta <- matrix(Xi %*% b[equation == c], length(i), nrow(V))
        for (a in which(equation[kept] == c)) eta <- eta + outer(Xi[, variable[kept[a]]], U[, a])
        eta
      })
      if (isProbit) { own2 <- probitRows(eta, y[i], want == "all"); logs <- own2$log } else {
        top <- do.call(pmax, c(list(matrix(0, length(i), nrow(V))), eta)); total <- exp(-top); for (z in eta) total <- total + exp(z - top)
        prob <- lapply(eta, function(z) exp(z - top) / total); logs <- -top - log(total)
        for (c in seq_len(E)) logs <- logs + eta[[c]] * (y[i] == c)
      }
      logs <- colSums(logs) + grid$log; most <- max(logs); w <- exp(logs - most); value <- value + most + log(sum(w)); w <- w / sum(w)
      if (d) effects[r, ] <- colSums(w * U)
      if (want == "effects") next
      byCategory <- lapply(seq_len(E), function(c) crossprod(Xi, if (isProbit) own2$g[[c]] else (y[i] == c) - prob[[c]]))
      S <- t(vapply(seq_len(P), function(j) { s <- byCategory[[eq[j]]][var[j], ]; if (power[j]) s * V[, power[j]] * inner[j - q] else s }, numeric(nrow(V))))
      if (nrow(V) == 1) S <- matrix(S, P, 1)
      mean <- drop(S %*% w); g <- g + mean; centred <- S - mean; H <- H + tcrossprod(centred * rep(w, each = P), centred)
      diag(H) <- diag(H) + ifelse(seq_len(P) > q & c(rep(FALSE, q), e[, 1] == e[, 2]), mean, 0)
      # The average second derivatives in two indices, times powers of v.
      known <- list()
      curve <- function(c, f, a, b) {
        key <- paste(min(c, f), max(c, f), min(a, b), max(a, b))
        if (is.null(known[[key]])) known[[key]] <<- drop((if (isProbit) own2$H[[c, f]] else prob[[c]] * (prob[[f]] - (c == f))) %*% (w * (if (a) V[, a] else 1) * (if (b) V[, b] else 1)))
        known[[key]]
      }
      scale <- c(rep(1, q), inner)
      for (j in seq_len(P)) for (l in seq_len(j)) {
        part <- sum(Xi[, var[j]] * Xi[, var[l]] * curve(eq[j], eq[l], power[j], power[l])) * scale[j] * scale[l]
        H[j, l] <- H[j, l] + part; if (l < j) H[l, j] <- H[l, j] + part
      }
    }
    list(value = value, g = g, H = H, effects = effects)
  }
  fit <- function(columns, kept, tied, start) {
    p <- start; now <- climb(p, columns, kept, tied)
    size <- c(sqrt(colMeans(X[, variable[columns], drop = FALSE]^2)), rep(1, length(p) - length(columns)))
    for (turn in 1:100) {
      # Newton's step, turned uphill where the likelihood is not concave, and of limited length.
      e <- eigen(-now$H / outer(size, size), symmetric = TRUE); along <- drop(crossprod(e$vectors, now$g / size))
      step <- drop(e$vectors %*% (along / pmax(abs(e$values), 1e-6))); step <- step * min(1, 2 / max(abs(step))) / size
      gain <- sum(step * now$g); if (gain < 1e-13) break
      t <- 1; repeat { new <- climb(p + t * step, columns, kept, tied); if (is.finite(new$value) && new$value >= now$value - 1e-9 || t < 1e-8) break; t <- t / 2 }
      p <- p + t * step; now <- new
    }
    c(list(par = p), now)
  }
  sizes <- sqrt(colMeans(X[, variable[random], drop = FALSE]^2)); known <- list()
  best <- function(columns, kept, tied) {
    ordinary <- fit(columns, integer(), FALSE, numeric(length(columns)))
    if (!length(kept)) return(ordinary)
    e <- entriesOf(length(kept), tied)
    fit(columns, kept, tied, c(ordinary$par, ifelse(e[, 1] == e[, 2], log(0.6 / sizes[match(kept[e[, 1]], random)]), 0.02)))
  }
  est <- best(all, random, isCorrelated); p <- est$par; V <- solve(-est$H); se <- sqrt(diag(V)); value <- est$value; entries <- entriesOf(d, isCorrelated)
  compare <- function(columns, kept, tied = isCorrelated && length(kept) > 1) {
    g <- 2 * (value - best(columns, kept, tied)$value)
    others <- length(all) - length(columns) + nrow(entries) - d - nrow(entriesOf(length(kept), tied)) + length(kept)
    c(g, mixture(g, others, d - length(kept)))
  }
  test <- function(kind, label, result) { put(paste0(kind, ".stat", label), result[1]); put(paste0(kind, ".p", label), result[2]) }
  constants <- which(variable == 1); null <- compare(constants, intersect(random, constants))
  put("n", n); put("loglik", value); put("loglik.null", value - null[1] / 2)
  put("aic", 2 * length(p) - 2 * value); put("bic", log(n) * length(p) - 2 * value); test("overall", "", null)
  coefficients(paste0("multinomial.", name), paste0(source$names[equation + 1], ":", m$labels[variable]), p[all], se[all])
  C <- cor(X[, -1])
  for (v in seq_along(source$vars)) {
    own <- which(m$assign[variable] == v); label <- paste0("[", source$vars[v], "]"); o <- which(m$assign[-1] == v)
    test("test", label, compare(setdiff(all, own), setdiff(random, own)))
    put(paste0("vif", label), (det(C[o, o, drop = FALSE]) * det(C[-o, -o, drop = FALSE]) / det(C))^(1 / length(o)))
  }
  test("extra", "", compare(all, integer()))
  if (isCorrelated) { g <- compare(all, random, FALSE)[1]; put("correlation.stat", g); put("correlation.p", pchisq(g, nrow(entries) - d, lower.tail = FALSE)) }

  free <- -all; G <- factorOf(p[free], d, isCorrelated); Sigma <- tcrossprod(G); W <- V[free, free, drop = FALSE]
  # The derivatives of the matrix of covariances in each entry of its factor.
  turns <- lapply(seq_len(nrow(entries)), function(j) { D <- matrix(0, d, d); i <- entries[j, , drop = FALSE]; D[i] <- if (i[1] == i[2]) G[i] else 1; tcrossprod(D, G) + tcrossprod(G, D) })
  label <- paste0(source$names[equation[random] + 1], ": ", ifelse(variable[random] == 1, "intercept", m$labels[variable[random]]))
  for (a in seq_len(d)) {
    key <- paste0("[", label[a], "]"); middle <- log(Sigma[a, a]) / 2; J <- sapply(turns, function(T) T[a, a] / (2 * Sigma[a, a])); s <- sqrt(drop(J %*% W %*% J))
    extra(paste0("multinomial.", name), paste("sd", label[a]), middle, s); test("effect", key, compare(all, random[-a]))
    j <- variable[random[a]]
    if (j > 1) put(paste0("effect.positive", key), pnorm(p[random[a]] / exp(middle)))
    else if (sum(equation[random] == equation[random[a]]) == 1) {
      z <- 2 * middle - if (isProbit) 0 else log(pi^2 / 3); put(paste0("icc", key), plogis(z)); put(paste0("icc.lower", key), plogis(z - 2 * crit * s)); put(paste0("icc.upper", key), plogis(z + 2 * crit * s))
    }
    for (r in 1:5) put(paste0("effect.group[", label[a], ";", levels(groups)[r], "]"), est$effects[r, a] + if (j > 1) p[random[a]] else 0)
    if (isCorrelated) for (b in seq_len(a - 1)) {
      root <- sqrt(Sigma[a, a] * Sigma[b, b]); r <- Sigma[a, b] / root
      J <- sapply(turns, function(T) T[a, b] / root - r / 2 * (T[a, a] / Sigma[a, a] + T[b, b] / Sigma[b, b])); s <- sqrt(drop(J %*% W %*% J)); kind <- paste0("[cor ", label[b], ";", label[a], "]")
      put(paste0("extra", kind), r); put(paste0("extra.se", kind), s)
      put(paste0("extra.lower", kind), tanh(atanh(r) - crit * s / (1 - r^2))); put(paste0("extra.upper", kind), tanh(atanh(r) + crit * s / (1 - r^2)))
    }
  }

  # Averages over new groups: for each row the probabilities or the slopes in one variable, and the sums of their derivatives over the rows.
  farthest <- max(sapply(random, function(g) max(abs(X[, variable[g]])))); reachOf <- sqrt(max(diag(Sigma) * apply(X[, variable[random], drop = FALSE]^2, 2, max)))
  grid <- ball(d, min(0.45, 0.6 / reachOf), 7.1); U <- grid$V %*% t(G); w <- exp(grid$log); eq <- c(equation, equation[random[entries[, 1]]]); var <- c(variable, variable[random[entries[, 1]]])
  power <- c(rep(0, length(all)), entries[, 2]); inner <- c(rep(1, length(all)), ifelse(entries[, 1] == entries[, 2], G[entries], 1)); b <- p[all]
  average <- function(Z, times, slopeIn = 0) {
    values <- matrix(0, nrow(Z), E + 1); J <- matrix(0, E + 1, length(p))
    if (slopeIn) { beta <- matrix(0, nrow(U), E + 1); for (c in seq_len(E)) { beta[, c + 1] <- b[equation == c & variable == slopeIn]
      for (a in which(equation[random] == c & variable[random] == slopeIn)) beta[, c + 1] <- beta[, c + 1] + U[, a] } }
    for (i in seq_len(nrow(Z))) {
      eta <- matrix(0, nrow(U), E + 1)
      for (c in seq_len(E)) { eta[, c + 1] <- sum(Z[i, ] * b[equation == c]); for (a in which(equation[random] == c)) eta[, c + 1] <- eta[, c + 1] + Z[i, variable[random[a]]] * U[, a] }
      if (isProbit) { all3 <- lapply(0:E, function(c) probitRows(lapply(seq_len(E), function(f) eta[, f + 1, drop = FALSE]), c, slopeIn > 0)); q <- sapply(all3, function(a) exp(a$log)) }
      else { top <- eta[cbind(seq_len(nrow(eta)), max.col(eta))]; q <- exp(eta - top); q <- q / rowSums(q) }
      if (slopeIn && isProbit) for (c in 0:E) values[i, c + 1] <- sum(w * q[, c + 1] * Reduce(`+`, lapply(seq_len(E), function(f) drop(all3[[c + 1]]$g[[f]]) * beta[, f + 1])))
      else if (slopeIn) far <- beta - rowSums(q * beta)
      if (!(slopeIn && isProbit)) values[i, ] <- colSums(w * (if (slopeIn) q * far else q))
      for (c in 0:E) for (f in seq_len(E)) {
        if (isProbit) { a <- all3[[c + 1]]; move <- q[, c + 1] * drop(a$g[[f]]); turn <- move
          if (slopeIn) turn <- q[, c + 1] * Reduce(`+`, lapply(seq_len(E), function(l) drop(a$H[[f, l]] + a$g[[f]] * a$g[[l]]) * beta[, l + 1]))
        } else { move <- q[, c + 1] * ((c == f) - q[, f + 1]); turn <- if (slopeIn) q[, c + 1] * (((c == f) - q[, f + 1]) * far[, c + 1] - q[, f + 1] * far[, f + 1]) else move }
        for (a in 0:d) {
          v <- w * if (a) grid$V[, a] else 1; own <- which(eq == f & power == a); if (!length(own)) next
          part <- sum(v * turn) * Z[i, var[own]]; if (slopeIn) part <- part + sum(v * move) * (var[own] == slopeIn)
          J[c + 1, own] <- J[c + 1, own] + times[i] * inner[own] * part
        }
      }
    }
    list(values = values, J = J)
  }
  once <- function(Z) { key <- apply(Z, 1, paste, collapse = " "); first <- !duplicated(key); list(Z = Z[first, , drop = FALSE], times = as.vector(table(factor(key, key[first]))), at = match(key, key[first])) }
  shares <- { u <- once(X); average(u$Z, u$times)$values[u$at, ] }
  put("share.correct", mean(shares[cbind(seq_len(n), y + 1)] >= apply(shares, 1, max)))
  effect <- function(j, value, J) for (c in 0:E) { key <- paste0("[", source$names[c + 1], ":", m$labels[j], "]"); put(paste0("ame", key), value[c + 1] / n)
    put(paste0("ame.se", key), sqrt(drop(J[c + 1, ] %*% V %*% J[c + 1, ])) / n) }
  for (v in seq_along(source$vars)) {
    own <- which(m$assign == v)
    if (!(source$vars[v] %in% names(source$refs))) { u <- once(X); a <- average(u$Z, u$times, own); effect(own, colSums(u$times * a$values), a$J); next }
    move <- function(j) { Z <- X; Z[, own] <- 0; if (j) Z[, j] <- 1; u <- once(Z); a <- average(u$Z, u$times); list(colSums(u$times * a$values), a$J) }
    before <- move(0); for (j in own) { after <- move(j); effect(j, after[[1]] - before[[1]], after[[2]] - before[[2]]) }
  }
  a <- average(row(m, source$at), 1)
  for (c in 0:E) { s <- sqrt(drop(a$J[c + 1, ] %*% V %*% a$J[c + 1, ])); key <- paste0("[", source$names[c + 1], "]")
    put(paste0("predict", key), a$values[c + 1]); put(paste0("predict.lower", key), a$values[c + 1] - crit * s); put(paste0("predict.upper", key), a$values[c + 1] + crit * s) }
}
for (case in if (length(arguments) < 2) cases else Filter(function(c) c[[1]] %in% arguments[-1], c(cases, choices))) do.call(report, setNames(case, NULL))
