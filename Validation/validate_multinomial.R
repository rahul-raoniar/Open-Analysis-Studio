# Reference results from R for the multinomial logit with random parameters (Docs/Maths.md, section 7) and, for the names that start with
# probit, the multinomial probit (section 12). Prints key,value pairs.
#
# The draws are built digit by digit from (85) and (86), and the likelihood is a plain sum over all draws of all rows, held in memory.
# The parameters are the coefficients of the first category after the base, those of the second, and the entries of a Cholesky factor
# with the logarithm of its diagonal.
# Section 10, with draws placed around each unit, is in placed.R.
# Usage: validate_multinomial.R <data folder> [names of models]; without names, all of the logit
arguments <- commandArgs(trailingOnly = TRUE)
here <- dirname(sub("--file=", "", grep("^--file=", commandArgs(), value = TRUE)))
out <- function(key, value) if (!is.na(value)) cat(sprintf("%s,%.17g\n", key, value), sep = "")
source(file.path(here, "helpers.R"))
# Steps well below a standard error: with a lognormal coefficient the likelihood of a single draw turns very sharply.
delta <- function(f, est) { s <- sqrt(diag(est$V)); J <- gradientRows(f, est$par, 0.1 * s); sqrt(diag(J %*% est$V %*% t(J))) }
primes <- c(2, 3, 5, 7, 11); R <- 500
outcomes <- list(mode = c("Car", "Bus", "Train"), road = c("Highway", "Arterial", "Local"))
vars <- c("distance_km", "income_thousands", "weather", "travel_card"); refs <- list(weather = "Clear", travel_card = "No")
chosen <- list(distance_km = 12, income_thousands = 40, weather = "Snow", travel_card = "Yes")
# Name, outcome, panel, category and variable of each random coefficient with its distribution, correlated.
pair <- function(category, variable, kind) list(category = category, variable = variable, kind = kind)
cases <- list(
  list("mode", "mode", TRUE, list(pair(1, "Constant", "normal"), pair(2, "Constant", "normal"), pair(2, "distance_km", "normal")), FALSE),
  list("mode.correlated", "mode", TRUE, list(pair(1, "Constant", "normal"), pair(2, "Constant", "normal")), TRUE),
  list("mode.correlated.three", "mode", TRUE, list(pair(1, "Constant", "normal"), pair(1, "distance_km", "normal"), pair(2, "distance_km", "normal")), TRUE),
  list("mode.correlated.lognormal", "mode", TRUE, list(pair(1, "Constant", "normal"), pair(2, "distance_km", "positive")), TRUE),
  list("mode.bounded", "mode", TRUE, list(pair(1, "Constant", "uniform"), pair(2, "Constant", "normal"), pair(2, "distance_km", "triangular")), FALSE),
  list("mode.category", "mode", TRUE, list(pair(2, "Constant", "normal"), pair(1, "travel_card", "normal")), FALSE),
  list("road", "road", FALSE, list(pair(1, "distance_km", "normal"), pair(2, "distance_km", "normal")), FALSE),
  list("road.correlated", "road", FALSE, list(pair(1, "distance_km", "normal"), pair(2, "distance_km", "normal")), TRUE),
  list("road.lognormal", "road", FALSE, list(pair(2, "distance_km", "negative")), FALSE))
six <- c("price_change", "distance_km", "wait_10min", "discount", "crowding")
placed <- list("paid.six", "paid", TRUE, do.call(c, lapply(1:2, function(c) lapply(c("Constant", "price_change", "discount"), function(v) pair(c, v, "normal")))), FALSE, 512)
choices <- list(
  list("probit.mode", "mode", TRUE, list(pair(1, "Constant", "normal"), pair(2, "Constant", "normal"), pair(2, "distance_km", "normal")), FALSE),
  list("probit.mode.correlated", "mode", TRUE, list(pair(1, "Constant", "normal"), pair(2, "Constant", "normal")), TRUE),
  list("probit.mode.correlated.lognormal", "mode", TRUE, list(pair(1, "Constant", "normal"), pair(2, "distance_km", "positive")), TRUE),
  list("probit.mode.bounded", "mode", TRUE, list(pair(1, "Constant", "uniform"), pair(2, "Constant", "normal"), pair(2, "distance_km", "triangular")), FALSE),
  list("probit.road", "road", FALSE, list(pair(1, "distance_km", "normal"), pair(2, "distance_km", "normal")), FALSE),
  list("probit.paid", "paid", TRUE, list(pair(1, "Constant", "normal"), pair(2, "Constant", "normal"), pair(2, "price_change", "normal")), FALSE, 512))
halton <- function(t, prime) { value <- numeric(length(t)); place <- 1; while (any(t > 0)) {
  place <- place / prime; value <- value + place * (t %% prime); t <- t %/% prime }; value }
shape <- function(kind, u) switch(kind, uniform = sqrt(3) * (2 * u - 1),
  triangular = sqrt(6) * ifelse(u < 1 / 2, sqrt(2 * u) - 1, 1 - sqrt(2 * (1 - u))), qnorm(u))

report <- function(name, outcome, hasPanel, pairs, isCorrelated, placedDraws = NULL) {
  isProbit <- startsWith(name, "probit"); if (isProbit) R <- 200; logWeight <- 0; file <- "commutes.csv"; panel <- "person"
  if (!is.null(placedDraws)) { R <- placedDraws; file <- "visits.csv"; panel <- "customer"; outcomes$paid <- c("Till", "Kiosk", "Phone")
    vars <- c(if (isProbit) c("price_change", "discount") else six, "weekend"); refs <- list(weekend = "No"); chosen <- list(price_change = 0.5, distance_km = 1, wait_10min = 0.5, discount = 1, crowding = -0.5, weekend = "Yes")[vars] }
  name <- paste0("multinomial.", name); put <- function(key, value) out(paste0(name, ".", key), value)
  m <- prepare(read.csv(file.path(arguments[1], file), na.strings = "NA"), c(panel, outcome), vars, refs)
  names3 <- outcomes[[outcome]]; y <- match(m$data[[outcome]], names3); n <- nrow(m$X); width <- ncol(m$X)
  unitOf <- if (hasPanel) as.integer(factor(m$data[[panel]])) else 1:n; U <- max(unitOf); all <- seq_len(2 * width)
  category <- rep(1:2, each = width); variable <- rep(seq_len(width), 2); kind <- rep(NA, 2 * width)
  for (a in pairs) kind[category == a$category & m$assign[variable] == match(a$variable, c("Constant", vars)) - 1] <- a$kind
  random <- which(!is.na(kind)); isLog <- kind %in% c("positive", "negative"); sign <- ifelse(kind %in% "negative", -1, 1)
  t <- 100 + outer((seq_len(U) - 1) * R, 1:R, `+`)
  w <- if (is.null(placedDraws)) lapply(all, function(j) if (j %in% random) shape(kind[j], matrix(halton(as.vector(t), primes[match(j, random)]), U)))
  tied <- random[isCorrelated & !(kind[random] %in% c("uniform", "triangular"))]
  label <- function(j, gap = "") paste0(names3[category[j] + 1], ":", gap, m$labels[variable[j]])
  # The entries of the Cholesky factor, row by row. `free` leaves the coefficients independent.
  entriesOf <- function(random, free = FALSE) do.call(rbind, lapply(seq_along(random), function(a) {
    l <- random[seq_len(a)]; cbind(random[a], l[l == random[a] | (!free & random[a] %in% tied & l %in% tied)]) }))
  split <- function(p, columns, random) {
    k <- length(columns); G <- matrix(0, 2 * width, 2 * width); b <- numeric(2 * width); b[columns] <- p[seq_len(k)]
    if (length(random)) { e <- entriesOf(random, length(p) == k + length(random)); v <- p[-seq_len(k)]; G[e] <- ifelse(e[, 1] == e[, 2], exp(v), v) }
    list(b = b, G = G)
  }
  betaOf <- function(P, j) { total <- matrix(P$b[j], U, R); for (l in which(P$G[j, ] != 0)) total <- total + P$G[j, l] * w[[l]]; if (isLog[j]) sign[j] * exp(total) else total }
  # The probabilities of both categories after the base and the logarithm of the sum, as rows by draws.
  indicesOf <- function(P, columns, random, X, units = unitOf) lapply(1:2, function(e) {
      fixed <- setdiff(columns[category[columns] == e], random); total <- matrix(X[, variable[fixed], drop = FALSE] %*% P$b[fixed], nrow(X), R)
      for (j in random[category[random] == e]) total <- total + X[, variable[j]] * betaOf(P, j)[units, , drop = FALSE]
      total })
  chances <- function(P, columns, random, X, units = unitOf) {
    eta <- indicesOf(P, columns, random, X, units)
    if (isProbit) return(list(eta = eta, p = lapply(1:2, function(c) exp(probitRows(eta, c)$log))))
    top <- pmax(eta[[1]], eta[[2]], 0); a <- exp(eta[[1]] - top); b <- exp(eta[[2]] - top); sum <- exp(-top) + a + b
    list(eta = eta, log = top + log(sum), p = list(a / sum, b / sum))
  }
  likelihood <- function(p, columns, random) {
    P <- split(p, columns, random)
    if (isProbit) { mine <- probitRows(indicesOf(P, columns, random, m$X), y - 1); l <- mine$log } else {
      at <- chances(P, columns, random, m$X); l <- -at$log
      for (e in 1:2) l <- l + (y == e + 1) * at$eta[[e]]
    }
    g <- rowsum(l, unitOf) + (if (length(random)) logWeight else 0); top <- apply(g, 1, max); share <- exp(g - top); total <- rowSums(share); own <- (share / total)[unitOf, , drop = FALSE]
    d <- lapply(1:2, function(e) own * (if (isProbit) mine$g[[e]] else (y == e + 1) - at$p[[e]])); plain <- lapply(d, rowSums)
    byB <- sapply(columns, function(j) sum(m$X[, variable[j]] * (if (j %in% random && isLog[j]) rowSums(d[[category[j]]] * betaOf(P, j)[unitOf, ]) else plain[[category[j]]])))
    entries <- if (length(random)) entriesOf(random, length(p) == length(columns) + length(random)) else matrix(0, 0, 2)
    byG <- sapply(seq_len(nrow(entries)), function(i) { j <- entries[i, 1]; l <- entries[i, 2]; step <- (if (l == j) P$G[j, j] else 1) * w[[l]]
      if (isLog[j]) step <- step * betaOf(P, j); sum(m$X[, variable[j]] * rowSums(d[[category[j]]] * step[unitOf, ])) })
    list(value = sum(top + log(total)) - U * log(R), gradient = c(byB, unlist(byG)))
  }
  informationAt <- function(p, columns, random, s) {
    H <- sapply(seq_along(p), function(j) richardson(function(k) { h <- 0.1 * k * s[j]
      (likelihood(p + unit(p, j, h), columns, random)$gradient - likelihood(p - unit(p, j, h), columns, random)$gradient) / (2 * h) }))
    -(H + t(H)) / 2
  }
  size <- (1 / sqrt(colMeans(m$X^2)))[variable]; known <- list()
  # The best fit with these coefficients. par is missing if it is one with fewer random ones.
  fit <- function(columns, random, free = sum(random %in% tied) < 2) {
    key <- paste(c(columns, "|", random, if (!free) "tied"), collapse = " "); if (!is.null(known[[key]])) return(known[[key]])
    simpler <- -Inf; k <- length(columns); starts <- list(numeric(k))
    if (length(random)) {
      for (j in random) simpler <- max(simpler, fit(columns, setdiff(random, j))$value)
      plain <- fit(columns, integer(0))$par
      starts <- lapply(c(0.5, 0.15), function(spread) { p <- plain
        for (j in random[isLog[random]]) { i <- match(j, columns); b <- p[i] * sign[j]; p[i] <- log(if (b > 0) b else 0.1 * size[j]) }
        c(p, log(spread * ifelse(isLog[random], 1, size[random]))) })
      if (!free) {
        apart <- fit(columns, random, TRUE); simpler <- max(simpler, apart$value); entries <- entriesOf(random); diagonal <- entries[, 1] == entries[, 2]
        starts <- lapply(c(if (!is.null(apart$par)) list(apart$par), starts), function(p) { v <- numeric(nrow(entries)); v[diagonal] <- p[-seq_len(k)]; c(p[seq_len(k)], v) })
      }
    }
    s <- c(ifelse(columns %in% random & isLog[columns], 0.2, 0.1 * size[columns]),
           if (free) rep(0.2, length(random)) else ifelse(diagonal, 0.2, 0.2 * ifelse(isLog[entries[, 1]], 1, size[entries[, 1]])))
    best <- NULL
    climb <- function(start, hold = NULL) {
      kept <- NULL; at <- function(u) { if (is.null(kept) || any(kept$u != u)) kept <<- c(list(u = u), suppressWarnings(likelihood(start + u * s, columns, random))); kept }
      end <- optim(rep(0, length(start)), function(u) { v <- -at(u)$value; if (is.finite(v)) v else 1e10 }, function(u) replace(-at(u)$gradient * s, hold, 0),
                   method = "BFGS", control = list(reltol = 1e-11, maxit = 300))
      if (is.null(best) || -end$value > best$value) best <<- list(par = start + end$par * s, value = -end$value)
    }
    for (start in starts) climb(start)
    if (!free) {
      # Other correlations, in every pattern of signs, and a diagonal entry of exactly zero.
      top <- best$par; G <- split(top, columns, random)$G; rate <- ifelse(isLog[random], 1, size[random]); own <- random %in% tied
      spread <- sqrt(rowSums(G[random, , drop = FALSE]^2)); spread <- ifelse(spread > 0.01 * rate, spread, 0.3 * rate)
      signs <- as.matrix(expand.grid(c(list(1), rep(list(c(1, -1)), sum(own) - 1))))
      for (r in if (sum(own) < 4) c(0.4, 0.8, 0.95) else 0.6) for (i in seq_len(nrow(signs))) {
        S <- diag(length(random)); S[own, own] <- r * outer(signs[i, ], signs[i, ]); diag(S) <- 1
        L <- t(chol(S)) * spread; v <- L[cbind(match(entries[, 1], random), match(entries[, 2], random))]; v[diagonal] <- log(v[diagonal])
        climb(c(top[seq_len(k)], v))
      }
      for (i in k + which(diagonal)) climb(replace(best$par, i, -50), i)
    }
    p <- best$par
    if (length(random)) {
      spreads <- exp(if (free) p[-seq_len(k)] else p[k + which(diagonal)])
      if (best$value < simpler || any(spreads < 1e-3 * ifelse(isLog[random], 1, size[random]))) return(known[[key]] <<- list(value = max(simpler, best$value)))
    }
    V <- NULL; step <- s / 5
    for (turn in 1:12) {
      if (is.null(V)) { V <- solve(informationAt(p, columns, random, step)); step <- pmin(sqrt(abs(diag(V))), 0.3) }
      now <- likelihood(p, columns, random); if (max(abs(now$gradient * step)) < 1e-9) break
      move <- drop(V %*% now$gradient); p <- p + move; if (max(abs(move / step)) > 1e-3) V <- NULL
    }
    stopifnot(max(abs(now$gradient * step)) < 1e-8, now$value > simpler - 1e-7)
    known[[key]] <<- list(par = p, value = now$value)
  }

  # For placed.R: the log-likelihood of every person as a function of the random parts, and its derivatives.
  used <- identity; q <- 0; isDuration <- FALSE; coefficientOf <- function(P, j) P$b[j]
  rowsOf <- function(P, columns, random) {
    base <- lapply(1:2, function(e) { fixed <- setdiff(columns[category[columns] == e], random); drop(m$X[, variable[fixed], drop = FALSE] %*% P$b[fixed]) })
    logs <- function(parts) { S <- ncol(parts[[1]]); eta <- lapply(base, matrix, n, S)
      for (a in seq_along(random)) { e <- category[random[a]]; eta[[e]] <- eta[[e]] + m$X[, variable[random[a]]] * parts[[a]][unitOf, , drop = FALSE] }
      if (isProbit) return(eta)
      top <- pmax(eta[[1]], eta[[2]], 0); list(eta = eta, sum = top + log(exp(-top) + exp(eta[[1]] - top) + exp(eta[[2]] - top))) }
    Z <- m$X[, variable[random], drop = FALSE]; own <- category[random]
    list(value = function(parts) { a <- logs(parts); if (isProbit) return(rowsum(probitRows(a, y - 1)$log, unitOf)); rowsum((y == 2) * a$eta[[1]] + (y == 3) * a$eta[[2]] - a$sum, unitOf) },
    derivatives = function(part) { a <- logs(lapply(seq_along(random), function(k) part[, k, drop = FALSE])); H <- array(0, c(U, length(random), length(random)))
      if (isProbit) { b <- probitRows(a, y - 1, TRUE)
        for (i in seq_along(random)) for (j in seq_along(random)) H[, i, j] <- -rowsum(Z[, i] * Z[, j] * b$H[[own[i], own[j]]], unitOf)
        return(list(G = rowsum(Z * sapply(b$g, drop)[, own, drop = FALSE], unitOf), H = H)) }
      share <- sapply(a$eta, function(e) exp(e - a$sum))[, own, drop = FALSE]
      for (i in seq_along(random)) for (j in seq_along(random)) H[, i, j] <- rowsum(Z[, i] * Z[, j] * share[, i] * ((own[i] == own[j]) - share[, j]), unitOf)
      list(G = rowsum(Z * (outer(y - 1, own, `==`) - share), unitOf), H = H) })
  }
  if (!is.null(placedDraws)) source(file.path(here, "placed.R"), local = TRUE)

  est <- fit(all, random); p <- est$par; value <- est$value; entries <- entriesOf(random); k <- length(all)
  V <- solve(informationAt(p, all, random, c(rep(0.02, k), ifelse(entries[, 1] == entries[, 2], 0.02, 0.1 * ifelse(isLog[entries[, 1]], 1, size[entries[, 1]])))))
  est$V <- V <- solve(informationAt(p, all, random, 0.03 * sqrt(diag(V)))); se <- sqrt(diag(V))
  compare <- function(columns, kept) {
    g <- 2 * (value - fit(columns, kept)$value); gone <- setdiff(random, kept)
    others <- k - length(columns) + nrow(entries) - length(random) - (NROW(entriesOf(kept)) - length(kept))
    tail <- function(df) if (df) pchisq(g, df, lower.tail = FALSE) else 0
    # A lognormal coefficient that leaves the model has no known distribution of the statistic.
    c(g, if (any(isLog[setdiff(gone, columns)])) NA else if (length(gone) == 1) (tail(others) + tail(others + 1)) / 2 else tail(others + length(gone)))
  }
  test <- function(kind, label, g) { put(paste0(kind, ".stat", label), g[1]); put(paste0(kind, ".p", label), g[2]) }
  null <- compare(all[variable == 1], random[variable[random] == 1])
  put("n", n); put("loglik", value); put("loglik.null", value - null[1] / 2); put("aic", 2 * length(p) - 2 * value)
  put("bic", log(n) * length(p) - 2 * value); test("overall", "", null)
  sigmaOf <- function(p, j) sqrt(sum(split(p, all, random)$G[j, ]^2)); logMean <- function(p, j) p[j] + sigmaOf(p, j)^2 / 2
  logSd <- function(p, j) if (isLog[j]) logMean(p, j) + log(exp(sigmaOf(p, j)^2) - 1) / 2 else log(sigmaOf(p, j))
  for (j in all) if (isLog[j]) {
    middle <- logMean(p, j); s <- drop(delta(function(p) logMean(p, j), est)); ends <- sort(sign[j] * exp(middle + c(-1, 1) * crit * s))
    v <- c(coef = sign[j] * exp(middle), se = exp(middle) * s, lower = ends[1], upper = ends[2]); for (a in names(v)) put(paste0(a, "[", label(j), "]"), v[[a]])
  } else coefficients(name, label(j), p[j], se[j])
  C <- cor(m$X[, -1])
  for (i in seq_along(vars)) {
    mine <- all[m$assign[variable] == i]; key <- paste0("[", vars[i], "]"); test("test", key, compare(setdiff(all, mine), setdiff(random, mine)))
    o <- which(m$assign == i) - 1; put(paste0("vif", key), (det(C[o, o, drop = FALSE]) * det(C[-o, -o, drop = FALSE]) / det(C))^(1 / length(o)))
  }
  for (i in unique(m$assign[variable[random]])) test("slope", paste0("[", c("Constant", vars)[i + 1], "]"), compare(all, random[m$assign[variable[random]] != i]))
  test("extra", "", compare(all, integer(0)))
  for (j in random) {
    key <- label(j, " "); extra(name, paste("sd", key), logSd(p, j), drop(delta(function(p) logSd(p, j), est)))
    if (isLog[j]) {
      v <- c(extra = p[j], extra.se = se[j], extra.lower = p[j] - crit * se[j], extra.upper = p[j] + crit * se[j]); for (a in names(v)) put(paste0(a, "[log mean ", key, "]"), v[[a]])
      extra(name, paste("log sd", key), log(sigmaOf(p, j)), drop(delta(function(p) log(sigmaOf(p, j)), est)))
    }
    mean <- if (isLog[j]) sign[j] * exp(logMean(p, j)) else p[j]; s <- sigmaOf(p, j); h <- sqrt(6) * s
    tent <- function(x) pmax(0, h - abs(x - mean)) / h^2
    put(paste0("random.mean[", key, "]"), mean); put(paste0("random.sd[", key, "]"), exp(logSd(p, j)))
    put(paste0("random.positive[", key, "]"), switch(kind[j], positive = 1, negative = 0, normal = pnorm(0, mean, s, lower.tail = FALSE),
      uniform = punif(0, mean - sqrt(3) * s, mean + sqrt(3) * s, lower.tail = FALSE),
      triangular = if (mean >= h) 1 else if (mean > 0) 1 - integrate(tent, mean - h, 0, rel.tol = 1e-12)$value else if (mean > -h) integrate(tent, 0, mean + h, rel.tol = 1e-12)$value else 0))
  }
  if (length(tied) > 1) {
    g <- 2 * (value - fit(all, random, TRUE)$value); put("correlation.stat", g); put("correlation.p", pchisq(g, nrow(entries) - length(random), lower.tail = FALSE))
    for (second in 2:length(tied)) for (other in seq_len(second - 1)) {
      l <- tied[second]; j <- tied[other]; stopifnot(!isLog[j]); both <- paste0(label(j, " "), ";", label(l, " "))
      rho <- function(p) { G <- split(p, all, random)$G; sum(G[j, ] * G[l, ]) / (sigmaOf(p, j) * sigmaOf(p, l)) }
      kappa <- function(p) if (isLog[l]) sign[l] * rho(p) * sigmaOf(p, l) / sqrt(exp(sigmaOf(p, l)^2) - 1) else rho(p)
      show <- function(key, f) { r <- f(p); s <- drop(delta(f, est)); ends <- tanh(atanh(r) + c(-1, 1) * crit * s / (1 - r^2))
        v <- c(extra = r, extra.se = s, extra.lower = ends[1], extra.upper = ends[2]); for (a in names(v)) put(paste0(a, "[", key, "]"), v[[a]]) }
      show(paste0("cor ", both), kappa); if (isLog[l]) show(paste0("cor log ", both), rho)
    }
  }
  # Averages over the draws of each row, or over all of them for the chosen row.
  shares <- function(p, X) { at <- chances(split(p, all, random), all, random, X)$p; a <- rowMeans(at[[1]]); b <- rowMeans(at[[2]]); cbind(1 - a - b, a, b) }
  ames(name, m, est, shares, names3)
  put("share.correct", mean(max.col(shares(p, m$X), "first") == y))
  x <- row(m, chosen)[rep(1, U), ]
  pooled <- function(p) { at <- chances(split(p, all, random), all, random, x, seq_len(U))$p; a <- c(mean(at[[1]]), mean(at[[2]])); c(1 - sum(a), a) }
  v <- pooled(p); s <- delta(pooled, est)
  for (c in 1:3) { put(paste0("predict[", names3[c], "]"), v[c]); put(paste0("predict.lower[", names3[c], "]"), v[c] - crit * s[c])
    put(paste0("predict.upper[", names3[c], "]"), v[c] + crit * s[c]) }
}
wanted <- if (length(arguments) == 1) cases else Filter(function(c) c[[1]] %in% arguments[-1], c(cases, choices, list(placed)))
printed <- parallel::mclapply(wanted, function(c) capture.output(do.call(report, c)), mc.cores = max(2, parallel::detectCores() - 4), mc.preschedule = FALSE)
for (part in printed) if (!is.character(part) || inherits(part, "try-error")) stop(part)
cat(unlist(printed), sep = "\n")
