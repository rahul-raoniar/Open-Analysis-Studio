# Reference results from R for models with random parameters (Docs/Maths.md, section 5). Prints key,value pairs.
#
# The draws are built here digit by digit from (85) and (86). Rows are R's own distributions, and the likelihood is a
# plain sum over all draws of all rows, held in memory. Python uses SciPy's Halton sequence instead.
# Correlated coefficients (section 6) have the entries of a Cholesky factor in place of each log standard deviation.
# Section 10, with draws placed around each unit, is in placed.R.
# Negative binomial-Lindley counts (section 19) are those of lindley_table.R.
# CMP counts (section 18) have the coefficients of log nu there, and their distribution is in cmp_table.R.
# Zero-inflated counts (section 16) have the coefficients of the extra zeros before log alpha, and their variables beside the counts in y.
# Linear regression (section 21) has -log of the standard deviation of the error as its extra parameter.
# Usage: validate_random.R <data folder> [correlated | placed | inflated | cmp | lindley | linear | names of models]
arguments <- commandArgs(trailingOnly = TRUE)
here <- dirname(sub("--file=", "", grep("^--file=", commandArgs(), value = TRUE)))
load <- function(name) read.csv(file.path(arguments[1], name), na.strings = c("NA", ""), check.names = FALSE)
out <- function(key, value) cat(sprintf("%s,%.17g\n", key, value), sep = "")
source(file.path(here, "helpers.R")); models <- new.env(); source(file.path(here, "maths", "rows.R"), local = models)
suppressPackageStartupMessages(library(survival))
# Steps well below a standard error: with a lognormal coefficient the likelihood of a single draw turns very sharply.
delta <- function(f, est) { s <- sqrt(diag(est$V)); J <- gradientRows(f, est$par, 0.1 * s); sqrt(diag(J %*% est$V %*% t(J))) }
comfort <- c("Low", "Medium", "High", "Very high"); primes <- c(2, 3, 5, 7, 11); R <- 500
sources <- list(
  routes = list(binary = "speeding", count = "crashes", exposure = "length_km", time = "clearance_min", ended = "cleared", panel = "route",
                vars = c("traffic_thousands", "curvature", "surface", "median"), refs = list(surface = "Good", median = "No"),
                at = list(traffic_thousands = 12, curvature = 3, surface = "Poor", median = "Yes")),
  trips = list(binary = "braked", count = "warnings", exposure = "hours", time = "minutes", ended = "arrived", panel = NULL,
               vars = c("curvature", "grade", "visibility", "weather"), refs = list(weather = "Clear"),
               at = list(curvature = 3, grade = -1.5, visibility = 2, weather = "Fog")))
sources$drivers <- sources$trips; sources$drivers$panel <- "driver"; sources$drivers$count <- "alerts"
families <- c("logit", "probit", "poisson", "negativeBinomial", "poissonLindley", "orderedLogit", "orderedProbit", "exponential",
              "weibull", "logNormal", "logLogistic")
cases <- c(lapply(setdiff(families, "poisson"), function(f) list(paste0(f, ".routes"), "routes", f, c(Constant = "normal", curvature = "normal"))),
           lapply(families, function(f) list(paste0(f, ".trips"), "trips", f, c(curvature = "normal", grade = "normal"))), list(
  list("poisson.drivers", "drivers", "poisson", c(Constant = "normal", curvature = "normal")),
  list("orderedLogit.routes.category", "routes", "orderedLogit", c(surface = "normal")),
  list("weibull.routes.bounded", "routes", "weibull", c(Constant = "uniform", curvature = "triangular")),
  list("logit.trips.bounded", "trips", "logit", c(curvature = "uniform", grade = "triangular")),
  list("logit.trips.lognormal", "trips", "logit", c(curvature = "positive", visibility = "negative")),
  list("poisson.trips.lognormal", "trips", "poisson", c(curvature = "positive", grade = "normal")),
  list("poisson.trips.negative", "trips", "poisson", c(visibility = "negative", grade = "normal")),
  list("logNormal.trips.three", "trips", "logNormal", c(curvature = "triangular", grade = "uniform", visibility = "negative"))))
both <- c(Constant = "normal", curvature = "normal")
correlated <- c(lapply(setdiff(families, "poisson"), function(f) list(paste0(f, ".routes.correlated"), "routes", f, both, TRUE)), list(
  list("poisson.drivers.correlated", "drivers", "poisson", both, TRUE),
  list("negativeBinomial.trips.correlated", "trips", "negativeBinomial", c(curvature = "normal", grade = "normal"), TRUE),
  list("logit.trips.correlated", "trips", "logit", c(curvature = "positive", visibility = "negative"), TRUE),
  list("poisson.trips.correlated", "trips", "poisson", c(grade = "normal", visibility = "negative"), TRUE),
  list("weibull.routes.correlated.three", "routes", "weibull", c(Constant = "normal", traffic_thousands = "normal", curvature = "normal"), TRUE),
  list("logNormal.routes.correlated.uniform", "routes", "logNormal", c(Constant = "normal", traffic_thousands = "uniform", curvature = "normal"), TRUE),
  list("logLogistic.routes.correlated.category", "routes", "logLogistic", c(curvature = "normal", surface = "normal"), TRUE)))
six <- c("price_change", "distance_km", "wait_10min", "discount", "crowding"); ten <- c(six, "temperature", "music", "light", "noise")
visits <- list(file = "visits.csv", binary = "bought", count = "items", exposure = "hours", time = "minutes", ended = "finished", panel = "customer",
  vars = c(six, "weekend"), refs = list(weekend = "No"), at = list(price_change = 0.5, distance_km = 1, wait_10min = 0.5, discount = 1, crowding = -0.5, weekend = "Yes"))
sources$visits <- visits; sources$messages <- replace(visits, "count", "messages")
sources$many <- replace(visits, c("vars", "refs", "at"), list(ten, list(), c(visits$at[six], temperature = 0.5, music = 1, light = -1, noise = 0.5)))
normal <- function(names) setNames(rep("normal", length(names) + 1), c("Constant", names))
placed <- list(
  list("logit.visits.six", "visits", "logit", normal(six), FALSE, 512), list("logit.visits.ten", "many", "logit", normal(ten), FALSE, 512),
  list("poisson.visits.correlated", "visits", "poisson", normal(six), TRUE, 512),
  list("negativeBinomial.visits.six", "messages", "negativeBinomial", normal(six), FALSE, 512),
  list("orderedLogit.visits.six", "visits", "orderedLogit", normal(six), FALSE, 512),
  list("weibull.visits.mixed", "visits", "weibull", replace(normal(six), 2:4, c("triangular", "negative", "uniform")), TRUE, 512),
  list("probit.trips.placed", "trips", "probit", c(curvature = "normal", grade = "normal"), FALSE, 1024))
sources$clinics <- list(file = "clinic_visits.csv", count = "visits", exposure = "months", panel = "clinic", vars = c("age_score", "plan"), refs = list(plan = "Basic"),
  at = list(age_score = 0.5, distance_score = 1, plan = "Plus"), zeros = "distance_score")
sources$people <- replace(sources$clinics, "panel", list(NULL))
sources$near <- replace(sources$people, "vars", list(c("age_score", "distance_score", "plan")))
sources$plans <- replace(sources$clinics, "zeros", list(c("distance_score", "plan"))); sources$counts <- replace(sources$clinics, "zeros", list(character()))
age <- c(age_score = "normal"); clinic <- c(Constant = "normal", age)
inflated <- list(
  list("zip.clinics", "clinics", "zip", clinic, FALSE, 512), list("zinb.clinics", "clinics", "zinb", clinic, FALSE, 512),
  list("zip.clinics.correlated", "clinics", "zip", clinic, TRUE, 512), list("zinb.clinics.correlated", "clinics", "zinb", clinic, TRUE, 512),
  list("zip.clinics.bounded", "clinics", "zip", c(Constant = "uniform", age_score = "triangular", plan = "positive"), FALSE, 512),
  list("zip.clinics.single", "people", "zip", age, FALSE, 512), list("zinb.clinics.halton", "plans", "zinb", c(Constant = "normal")),
  list("zinb.clinics.single", "near", "zinb", age), list("zip.clinics.plain", "counts", "zip", clinic))
for (outcome in c("meals", "spills")) sources[[outcome]] <- list(file = "kitchens.csv", count = outcome, exposure = "days", panel = "kitchen", vars = c("demand_score", "helper"),
  refs = list(helper = "No"), at = list(demand_score = 1.2, helper = "Yes"), zeros = character(), isAlone = TRUE)
sources$rows <- replace(sources$meals, "panel", list(NULL)); sources$helped <- replace(sources$meals, "zeros", "helper"); demand <- c(Constant = "normal", demand_score = "normal")
cmp <- list(
  list("cmp.meals.parameters", "meals", "cmp", demand, FALSE, 512), list("cmp.meals.correlated", "meals", "cmp", demand, TRUE, 512),
  list("cmp.spills.parameters", "spills", "cmp", demand, FALSE, 512), list("hcmp.meals.parameters", "helped", "hcmp", demand, FALSE, 512),
  list("cmp.meals.bounded", "meals", "cmp", c(Constant = "uniform", demand_score = "triangular"), FALSE, 512),
  list("cmp.meals.lognormal", "meals", "cmp", c(Constant = "normal", demand_score = "positive"), FALSE, 512),
  list("cmp.meals.single", "rows", "cmp", c(demand_score = "normal"), FALSE, 512), list("cmp.spills.halton", "spills", "cmp", c(Constant = "normal")))
sources$steady <- replace(sources$clinics, c("zeros", "isAlone"), list(NULL, TRUE)); sources$alone <- replace(sources$steady, "panel", list(NULL))
lindley <- lapply(list(
  list("nblindley.clinics.parameters", "steady", clinic, FALSE, 512), list("nblindley.clinics.correlated", "steady", clinic, TRUE, 512),
  list("nblindley.clinics.bounded", "steady", c(Constant = "uniform", age_score = "triangular"), FALSE, 512),
  list("nblindley.clinics.single", "alone", age, FALSE, 512), list("nblindley.clinics.halton", "steady", c(Constant = "normal"))),
  function(c) c(c[1:2], "negativeBinomialLindley", c[-(1:2)]))
numbers5 <- c("practice", "sleep", "noise", "breaks", "difficulty")
sources$scores <- list(file = "scores.csv", time = "score", ended = "tutor", panel = "student", vars = c(numbers5, "tutor"), refs = list(tutor = "No"), isAlone = TRUE,
  at = list(practice = 1, sleep = 0.5, noise = -1, breaks = 0.5, difficulty = 1, tutor = "Yes"))
linear <- lapply(list(
  list("linear.routes", "routes", both, FALSE), list("linear.routes.correlated", "routes", both, TRUE),
  list("linear.routes.bounded", "routes", c(Constant = "uniform", curvature = "triangular"), FALSE),
  list("linear.routes.category", "routes", c(Constant = "normal", surface = "normal"), FALSE),
  list("linear.trips", "trips", c(curvature = "normal", grade = "normal"), FALSE), list("linear.scores.six", "scores", normal(numbers5), FALSE),
  list("linear.scores.mixed", "scores", replace(normal(numbers5), 2:4, c("triangular", "positive", "uniform")), TRUE)),
  function(c) c(c[1:2], "linear", c[3:4], 512))
models$linear <- list(extra = 1, l = function(y, eta, r) dnorm(y[, 1], eta, exp(-r), log = TRUE),
  d = function(y, eta, r) { e <- y[, 1] - eta; h <- exp(2 * r); list(e = h * e, r = cbind(1 - h * e^2), ee = rep(-h, length(e))) })
halton <- function(t, prime) { value <- numeric(length(t)); place <- 1; while (any(t > 0)) {
  place <- place / prime; value <- value + place * (t %% prime); t <- t %/% prime }; value }
# w with mean 0 and variance 1; (table under (81)).
shape <- function(kind, u) switch(kind, uniform = sqrt(3) * (2 * u - 1),
  triangular = sqrt(6) * ifelse(u < 1 / 2, sqrt(2 * u) - 1, 1 - sqrt(2 * (1 - u))), qnorm(u))

report <- function(name, source, model, kinds, isCorrelated = FALSE, placedDraws = NULL, zeros = sources[[source]]$zeros, onlyValue = FALSE) {
  logWeight <- 0; if (!is.null(placedDraws)) R <- placedDraws
  put <- function(key, value) if (!is.na(value)) out(paste0(name, ".", key), value)
  a <- sources[[source]]; if (source == "trips" && model == "poisson") a$count <- "stops"
  isCMP <- model %in% c("cmp", "hcmp"); isInflated <- isCMP || model %in% c("zip", "zinb"); columns <- c(a$binary, a$count, a$exposure, a$time, a$ended, if (!isInflated && is.null(a$isAlone)) "comfort", a$panel)
  read <- function(vars) prepare(load(if (!is.null(a$file)) a$file else if (source == "routes") "routes.csv" else "trips.csv"), c(columns, setdiff(c(a$vars, a$zeros), vars)), vars, a$refs[intersect(names(a$refs), vars)])
  m <- read(a$vars)
  isBinary <- model %in% c("logit", "probit"); isCount <- model %in% c("poisson", "negativeBinomial", "poissonLindley", "negativeBinomialLindley", "zip", "zinb", "cmp", "hcmp")
  isOrdered <- model %in% c("orderedLogit", "orderedProbit"); isDuration <- !(isBinary || isCount || isOrdered)
  rowModel <- if (isBinary) models$binary(model) else if (isInflated) list(extra = 0) else models[[model]]
  nbSlopes <- function(y, eta, r) {  # without the sums over counts
    a <- exp(-r); mu <- exp(eta)
    list(e = (y - mu) * a / (a + mu), r = cbind(-a * (digamma(y + a) - digamma(a) + log(a / (a + mu)) + (mu - y) / (a + mu))))
  }
  if (model == "negativeBinomial") rowModel$d <- nbSlopes
  ended <- if (isDuration) m$data[[a$ended]] == "Yes"; time <- if (isDuration) m$data[[a$time]]
  y <- if (isBinary) as.numeric(m$data[[a$binary]] == "Yes") else if (isCount) m$data[[a$count]] else
    if (isOrdered) match(m$data$comfort, comfort) - 1 else if (model == "linear") cbind(time, 1) else cbind(log(time), ended)
  if (isInflated) {
    zeroPart <- if (length(zeros)) read(zeros) else list(X = matrix(1, nrow(m$X), 1), labels = "Constant", assign = 0, vars = character())
    z <- ncol(zeroPart$X); isNB <- model == "zinb"; y <- cbind(y, zeroPart$X)
    chance <- function(y, eta, r) if (isNB) dnbinom(y, exp(-r[z + 1]), mu = exp(eta), log = TRUE) else dpois(y, exp(eta), log = TRUE)
    rowModel <- list(extra = z + isNB, l = function(y, eta, r) {
      zeta <- drop(y[, -1, drop = FALSE] %*% r[1:z]); own <- plogis(-zeta, log.p = TRUE) + chance(y[, 1], eta, r); none <- plogis(zeta, log.p = TRUE)
      top <- pmax(own, none); ifelse(y[, 1] == 0, top + log1p(exp(pmin(own, none) - top)), own)
    }, d = function(y, eta, r) {
      zeta <- drop(y[, -1, drop = FALSE] %*% r[1:z]); extra <- ifelse(y[, 1] == 0, plogis(zeta - chance(y[, 1], eta, r)), 0)
      count <- if (isNB) nbSlopes(y[, 1], eta, r[z + 1]) else list(e = y[, 1] - exp(eta))
      list(e = ifelse(extra < 1, (1 - extra) * count$e, 0), r = cbind(y[, -1, drop = FALSE] * (extra - plogis(zeta)), if (isNB) ifelse(extra < 1, (1 - extra) * count$r, 0)))
    })
    if (isCMP) {
      ofRow <- function(y, r, size) rep(drop(y %*% r[1:z]), length.out = size)
      chance <- function(y, eta, r) cmpRows$l(y, eta, ofRow(zeroPart$X, r, length(eta)))
      rowModel <- list(extra = z, l = function(y, eta, r) cmpRows$l(y[, 1], eta, ofRow(y[, -1, drop = FALSE], r, length(eta))),
        d = function(y, eta, r) { a <- cmpRows$d(y[, 1], eta, ofRow(y[, -1, drop = FALSE], r, length(eta))); list(e = a$e, r = y[, -1, drop = FALSE] * a$z, ee = -a$bend) })
    }
  }
  off <- if (isCount) log(m$data[[a$exposure]]) else rep(0, nrow(m$X))
  q <- if (isOrdered) 3 else rowModel$extra; n <- nrow(m$X)
  if (isOrdered) {  # two cut-points in rows.R stand for any number here
    F <- if (model == "orderedLogit") plogis else pnorm; density <- if (model == "orderedLogit") dlogis else dnorm
    rowModel$d <- function(y, eta, r) {
      cuts <- c(-Inf, r, Inf); high <- cuts[y + 2] - eta; low <- cuts[y + 1] - eta; l <- rowModel$l(y, eta, r)
      above <- exp(density(high, log = TRUE) - l); below <- exp(density(low, log = TRUE) - l)
      list(e = below - above, r = sapply(0:2, function(c) above * (y == c) - below * (y == c + 1)))
    }
  }
  yy <- if (is.matrix(y)) y[rep(1:n, R), ] else rep(y, R)
  unitOf <- if (is.null(a$panel)) 1:n else as.integer(factor(m$data[[a$panel]])); U <- max(unitOf)
  all <- seq_len(ncol(m$X)); own <- c(Constant = 0, setNames(seq_along(m$vars), m$vars))[names(kinds)]
  kind <- rep(NA, length(all)); for (v in names(kinds)) kind[m$assign == own[v]] <- kinds[[v]]
  random <- which(!is.na(kind)); d <- length(random); sign <- ifelse(kind %in% "negative", -1, 1); isLog <- kind %in% c("positive", "negative")
  w <- if (is.null(placedDraws)) lapply(seq_along(all), function(j) if (j %in% random) {
    t <- 100 + outer((seq_len(U) - 1) * R, 1:R, `+`); shape(kind[j], matrix(halton(as.vector(t), primes[match(j, random)]), U)) })
  used <- function(columns) if (isOrdered) setdiff(columns, 1) else columns
  tied <- random[isCorrelated & !(kind[random] %in% c("uniform", "triangular"))]
  # The entries of the Cholesky factor, row by row. `free` leaves the coefficients independent.
  entriesOf <- function(random, free = FALSE) do.call(rbind, lapply(seq_along(random), function(a) {
    l <- random[seq_len(a)]; cbind(random[a], l[l == random[a] | (!free & random[a] %in% tied & l %in% tied)]) }))
  split <- function(p, columns, random) { k <- length(used(columns)); G <- NULL
    if (length(random)) { e <- entriesOf(random, length(p) == k + q + length(random)); G <- matrix(0, length(all), length(all)); v <- p[k + q + seq_len(nrow(e))]
      G[e] <- ifelse(e[, 1] == e[, 2], exp(v), v) }
    list(b = setNames(p[seq_len(k)], used(columns)), r = p[k + seq_len(q)], G = G) }
  stepOf <- function(P, j) { total <- P$G[j, j] * w[[j]]; for (l in which(P$G[j, ] != 0)) if (l != j) total <- total + P$G[j, l] * w[[l]]; total }
  betaOf <- function(P, j) { mean <- if (j == 1 && isOrdered) 0 else P$b[[as.character(j)]]
    if (isLog[j]) sign[j] * exp(mean + stepOf(P, j)) else mean + stepOf(P, j) }
  # The index of every row (or of one row for all units) and draw.
  index <- function(P, random, X, shift, units = unitOf) {
    fixed <- setdiff(as.integer(names(P$b)), random)
    eta <- matrix(shift + drop(X[, fixed, drop = FALSE] %*% P$b[as.character(fixed)]), length(units), R)
    for (j in random) eta <- eta + X[, j] * betaOf(P, j)[units, , drop = FALSE]
    eta
  }
  likelihood <- function(p, columns, random, slopes = TRUE) {
    P <- split(p, columns, random); eta <- as.vector(index(P, random, m$X, off))
    g <- rowsum(matrix(rowModel$l(yy, eta, P$r), n), unitOf) + (if (length(random)) logWeight else 0); top <- apply(g, 1, max); share <- exp(g - top); total <- rowSums(share)
    value <- sum(top + log(total)) - U * log(R); if (!slopes) return(value)
    own <- (share / total)[unitOf, , drop = FALSE]; D <- rowModel$d(yy, eta, P$r); e <- own * D$e; rowSum <- rowSums(e)
    byB <- sapply(used(columns), function(j) if (j %in% random && isLog[j]) sum(m$X[, j] * rowSums(e * betaOf(P, j)[unitOf, ])) else sum(m$X[, j] * rowSum))
    entries <- if (length(random)) entriesOf(random, length(p) == length(P$b) + q + length(random)) else matrix(0, 0, 2)
    byS <- lapply(seq_len(nrow(entries)), function(i) { at <- entries[i, ]; j <- at[1]; step <- (if (at[2] == j) P$G[j, j] else 1) * w[[at[2]]]; if (isLog[j]) step <- step * betaOf(P, j)
      sum(m$X[, j] * rowSums(e * step[unitOf, ])) })
    list(value = value, gradient = unlist(c(byB, if (q) colSums(as.vector(own) * D$r), byS)))
  }
  informationAt <- function(p, columns, random, s) {
    H <- sapply(seq_along(p), function(j) richardson(function(k) { h <- 0.1 * k * s[j]
      (likelihood(p + unit(p, j, h), columns, random)$gradient - likelihood(p - unit(p, j, h), columns, random)$gradient) / (2 * h) }))
    -(H + t(H)) / 2
  }
  scaleOf <- if (model == "linear") sd(time) else 1; size <- scaleOf / sqrt(colMeans(m$X^2)); known <- list()
  # The best fit with these columns and random coefficients. par is missing if it is one with fewer random ones.
  fit <- function(columns, random, free = !isCorrelated || sum(random %in% tied) < 2) {
    key <- paste(c(columns, "|", random, if (!free) "tied"), collapse = " "); if (!is.null(known[[key]])) return(known[[key]])
    simpler <- -Inf; k <- length(used(columns))
    if (length(random)) {
      for (j in random) simpler <- max(simpler, fit(columns, setdiff(random, j))$value)
      plain <- fit(columns, integer(0))$par; per <- if (isDuration && q) exp(-plain[k + 1]) / scaleOf else 1
      starts <- lapply(c(0.5, 0.15), function(spread) { p <- plain
        for (j in random[isLog[random]]) { i <- match(j, used(columns)); b <- p[i] * sign[j]; p[i] <- log(if (b > 0) b else 0.1 * size[j]) }
        c(p, log(spread * ifelse(isLog[random], 1, size[random] * per))) })
      if (isInflated && !isCMP && is.null(placedDraws) && free) starts <- c(starts, unlist(lapply(c(plain[k + 1], -3), function(share) lapply(c(0.3, 0.6, 1), function(spread) {
        p <- starts[[1]]; p[k + 1] <- share; p[k + q + seq_along(random)] <- log(spread * ifelse(isLog[random], 1, size[random])); p })), recursive = FALSE))
      if (!free) {
        apart <- fit(columns, random, TRUE); simpler <- max(simpler, apart$value); entries <- entriesOf(random); diagonal <- entries[, 1] == entries[, 2]
        widen <- function(p) { v <- numeric(nrow(entries)); v[diagonal] <- p[k + q + seq_along(random)]; c(p[seq_len(k + q)], v) }
        starts <- lapply(c(if (!is.null(apart$par)) list(apart$par), starts), widen)
      }
    } else {
      first <- if (isCount) log(sum(m$data[[a$count]]) / sum(exp(off))) else if (isDuration) mean(y[, 1]) + 0.5 else 0
      share <- if (isOrdered) cumsum(table(factor(y, 0:3)))[1:3] / n
      starts <- list(c(ifelse(used(columns) == 1, first, 0), if (isOrdered) (if (model == "orderedLogit") qlogis else qnorm)(share) else rep(-log(scaleOf), q)))
    }
    s <- c(ifelse(used(columns) %in% random & isLog[used(columns)], 0.2, 0.1 * size[used(columns)]), rep(0.1, q), if (free) rep(0.2, length(random)) else ifelse(diagonal, 0.2, 0.2 * ifelse(isLog[entries[, 1]], 1, size[entries[, 1]] * per)))
    best <- NULL
    climb <- function(start, hold = NULL) {
      kept <- NULL; at <- function(u) { if (is.null(kept) || any(kept$u != u)) kept <<- c(list(u = u), suppressWarnings(likelihood(start + u * s, columns, random))); kept }
      end <- optim(rep(0, length(start)), function(u) { v <- -at(u)$value; if (is.finite(v)) v else 1e10 }, function(u) replace(-at(u)$gradient * s, hold, 0),
                   method = "BFGS", control = list(reltol = 1e-11, maxit = 300))
      if (is.null(best) || -end$value > best$value) best <<- list(par = start + end$par * s, value = -end$value)
    }
    for (start in starts) climb(start)
    if (length(random) && !free) {
      # Data often say little about a correlation, so several are tried from the best place: 0.4, 0.8 and 0.95, or 0.6 if there are many, in every pattern of signs.
      top <- best$par; G <- split(top, columns, random)$G; rate <- ifelse(isLog[random], 1, size[random] * per)
      spread <- sqrt(rowSums(G[random, , drop = FALSE]^2)); spread <- ifelse(spread > 0.01 * rate, spread, 0.3 * rate); own <- random %in% tied
      signs <- as.matrix(expand.grid(c(list(1), rep(list(c(1, -1)), sum(own) - 1))))
      for (size0 in if (sum(own) < 4) c(0.4, 0.8, 0.95) else 0.6) for (row in seq_len(nrow(signs))) {
        S <- diag(length(random)); S[own, own] <- size0 * outer(signs[row, ], signs[row, ]); diag(S) <- 1
        L <- t(chol(S)) * spread; v <- L[cbind(match(entries[, 1], random), match(entries[, 2], random))]; v[diagonal] <- log(v[diagonal])
        climb(c(top[seq_len(k + q)], v))
      }
      # The best fit can have a diagonal entry of exactly zero.
      for (i in k + q + which(diagonal)) climb(replace(best$par, i, -50), i)
    }
    p <- best$par; spreads <- if (free) exp(p[k + q + seq_along(random)]) else exp(p[k + q + which(diagonal)])
    if (best$value < simpler || any(spreads < 1e-3 * ifelse(isLog[random], 1, size[random]))) return(known[[key]] <<- list(value = max(simpler, best$value)))
    V <- NULL; step <- s / 5
    for (turn in 1:12) {
      if (is.null(V)) { V <- solve(informationAt(p, columns, random, step)); step <- pmin(sqrt(abs(diag(V))), 0.3) }
      now <- likelihood(p, columns, random); if (max(abs(now$gradient * step)) < 1e-9) break
      move <- drop(V %*% now$gradient); p <- p + move; if (max(abs(move / step)) > 1e-3) V <- NULL
    }
    stopifnot(max(abs(now$gradient * step)) < 1e-8, now$value > simpler - 1e-7)
    known[[key]] <<- list(par = p, value = now$value)
  }

  # For placed.R: the log-likelihood of every unit as a function of its random parts, and its derivatives.
  coefficientOf <- function(P, j) P$b[[as.character(j)]]
  rowsOf <- function(P, columns, random) {
    fixed <- setdiff(as.integer(names(P$b)), random); base <- off + drop(m$X[, fixed, drop = FALSE] %*% P$b[as.character(fixed)])
    list(value = function(parts) { S <- ncol(parts[[1]]); eta <- matrix(base, n, S)
      for (a in seq_along(random)) eta <- eta + m$X[, random[a]] * parts[[a]][unitOf, , drop = FALSE]
      rowsum(matrix(suppressWarnings(rowModel$l(if (is.matrix(y)) y[rep(1:n, S), ] else rep(y, S), as.vector(eta), P$r)), n), unitOf) },
    derivatives = function(part) {
      eta <- base + rowSums(m$X[, random, drop = FALSE] * part[unitOf, , drop = FALSE]); first <- function(eta) rowModel$d(y, eta, P$r)
      bend <- first(eta)$ee; if (is.null(bend)) bend <- richardson(function(h) (first(eta + 0.05 * h)$e - first(eta - 0.05 * h)$e) / (0.1 * h))
      H <- array(0, c(U, length(random), length(random)))
      for (a in seq_along(random)) for (b in seq_along(random)) H[, a, b] <- rowsum(m$X[, random[a]] * m$X[, random[b]] * pmax(0, -bend), unitOf)
      list(G = rowsum(m$X[, random, drop = FALSE] * first(eta)$e, unitOf), H = H) })
  }
  if (!is.null(placedDraws)) source(file.path(here, "placed.R"), local = TRUE)

  est <- fit(all, random); if (onlyValue) return(est$value); p <- est$par; value <- est$value; entries <- entriesOf(random)
  V <- solve(informationAt(p, all, random, c(rep(0.02, length(all) - isOrdered + q), ifelse(entries[, 1] == entries[, 2], 0.02, 0.1 * ifelse(isLog[entries[, 1]], 1, size[entries[, 1]]))))); est$V <- V <- solve(informationAt(p, all, random, 0.03 * sqrt(diag(V)))); se <- sqrt(diag(V))
  first <- if (isOrdered) 1 else 0; k <- length(all) - first
  # A lognormal coefficient that leaves the model has no known distribution of the statistic.
  compare <- function(columns, kept) {
    g <- 2 * (value - fit(columns, kept)$value); gone <- setdiff(random, kept); fixed <- length(all) - length(columns) + nrow(entries) - length(random) - (NROW(entriesOf(kept)) - length(kept))
    tail <- function(df) if (df) pchisq(g, df, lower.tail = FALSE) else 0
    c(g, if (any(isLog[setdiff(gone, columns)])) NA else if (length(gone) == 1) (tail(fixed) + tail(fixed + 1)) / 2 else tail(fixed + length(gone)))
  }
  test <- function(kind, label, g) { put(paste0(kind, ".stat", label), g[1]); put(paste0(kind, ".p", label), g[2]) }
  null <- compare(1, random[random == 1])
  put("n", n); put("loglik", value); put("loglik.null", value - null[1] / 2); put("aic", 2 * length(p) - 2 * value)
  put("bic", log(n) * length(p) - 2 * value); test("overall", "", null)
  sigmaOf <- function(p, j) sqrt(sum(split(p, all, random)$G[j, ]^2)); meanOf <- function(p, j) if (j > first) p[j - first] else 0
  logMean <- function(p, j) meanOf(p, j) + sigmaOf(p, j)^2 / 2
  logSd <- function(p, j) if (isLog[j]) logMean(p, j) + log(exp(sigmaOf(p, j)^2) - 1) / 2 else log(sigmaOf(p, j))
  for (j in all[all > first]) if (isLog[j]) {
    middle <- logMean(p, j); s <- drop(delta(function(p) logMean(p, j), est)); ends <- sort(sign[j] * exp(middle + c(-1, 1) * crit * s))
    for (part in list(list("coef", sign[j] * exp(middle)), list("se", exp(middle) * s), list("lower", ends[1]), list("upper", ends[2])))
      put(paste0(part[[1]], "[", m$labels[j], "]"), part[[2]])
  } else coefficients(name, m$labels[j], p[j - first], se[j - first])
  C <- cor(m$X[, -1])
  for (i in seq_along(m$vars)) {
    mine <- which(m$assign == i); label <- paste0("[", m$vars[i], "]"); test("test", label, compare(setdiff(all, mine), setdiff(random, mine)))
    o <- mine - 1; put(paste0("vif", label), (det(C[o, o, drop = FALSE]) * det(C[-o, -o, drop = FALSE]) / det(C))^(1 / length(o)))
    if (m$vars[i] %in% names(kinds)) test("slope", label, compare(all, setdiff(random, mine)))
  }
  if (1 %in% random) test("slope", "[Constant]", compare(all, setdiff(random, 1)))
  test("extra", "", compare(all, integer(0)))
  if (isCMP) {
    if (!length(zeros)) extra(name, "cmpDispersion", p[k + 1], se[k + 1])
    simpler <- if (length(zeros)) report(name, source, "cmp", kinds, isCorrelated, placedDraws, character(), TRUE) else report(name, source, "poisson", kinds, isCorrelated, placedDraws, NULL, TRUE)
    test("intercept", "[cmpDispersion]", c(2 * (value - simpler), pchisq(2 * (value - simpler), max(1, z - 1), lower.tail = FALSE)))
  }
  if (isInflated && !(isCMP && !length(zeros))) {
    for (j in 1:z) { put(paste0("second.coef[", zeroPart$labels[j], "]"), p[k + j]); put(paste0("second.se[", zeroPart$labels[j], "]"), se[k + j]) }
    for (v in zeros) { g <- 2 * (value - report(name, source, model, kinds, isCorrelated, placedDraws, setdiff(zeros, v), TRUE))
      test("second.test", paste0("[", v, "]"), c(g, pchisq(g, sum(zeroPart$assign == match(v, zeros)), lower.tail = FALSE))) }
    if (!isCMP && isNB) extra(name, "overdispersion", p[k + z + 1], se[k + z + 1])
  }
  plainExtra <- function(kind, a, s) { put(paste0("extra", kind), a); put(paste0("extra.se", kind), s)
    put(paste0("extra.lower", kind), a - crit * s); put(paste0("extra.upper", kind), a + crit * s) }
  if (isOrdered) for (c in 1:3) plainExtra(paste0("[", comfort[c], "|", comfort[c + 1], "]"), p[k + c], se[k + c]) else if (q && !isInflated) {
    kindOf <- switch(model, negativeBinomial = , negativeBinomialLindley = "overdispersion", weibull = "weibullShape", linear = "errorDeviation", "durationScale")
    extra(name, kindOf, if (kindOf %in% c("durationScale", "errorDeviation")) -p[k + 1] else p[k + 1], se[k + 1])
  }
  for (j in random) {
    label <- m$labels[j]; extra(name, paste("sd", label), logSd(p, j), drop(delta(function(p) logSd(p, j), est)))
    if (isLog[j]) { plainExtra(paste0("[log mean ", label, "]"), p[j - first], se[j - first]); extra(name, paste("log sd", label), log(sigmaOf(p, j)), drop(delta(function(p) log(sigmaOf(p, j)), est))) }
    mean <- if (isLog[j]) sign[j] * exp(logMean(p, j)) else meanOf(p, j); s <- sigmaOf(p, j)
    put(paste0("random.mean[", label, "]"), mean); put(paste0("random.sd[", label, "]"), exp(logSd(p, j)))
    # Shares above zero from the densities.
    above <- function(f, reach) { from <- max(0, mean - reach); if (from >= mean + reach) 0 else integrate(f, from, mean + reach, rel.tol = 1e-12, abs.tol = 0, subdivisions = 1000)$value }
    h <- sqrt(6) * s; tent <- function(x) pmax(0, h - abs(x - mean)) / h^2
    put(paste0("random.positive[", label, "]"), switch(kind[j], positive = 1, negative = 0, normal = pnorm(0, mean, s, lower.tail = FALSE),
      uniform = punif(0, mean - sqrt(3) * s, mean + sqrt(3) * s, lower.tail = FALSE),
      triangular = if (mean > 0) 1 - (if (mean < h) integrate(tent, mean - h, 0, rel.tol = 1e-12)$value else 0) else above(tent, h)))
  }

  if (length(tied) > 1) {
    g <- 2 * (value - fit(all, random, TRUE)$value); put("correlation.stat", g); put("correlation.p", pchisq(g, nrow(entries) - d, lower.tail = FALSE))
    for (second in 2:length(tied)) for (other in seq_len(second - 1)) {
      l <- tied[second]; j <- tied[other]; label <- paste0(m$labels[j], ";", m$labels[l])
      rho <- function(p) { G <- split(p, all, random)$G; sum(G[j, ] * G[l, ]) / (sigmaOf(p, j) * sigmaOf(p, l)) }
      # The correlation of the coefficients, from their moments; for the logarithms, that of the normal terms.
      kappa <- function(p) { u <- sigmaOf(p, j); v <- sigmaOf(p, l); r <- rho(p)
        if (isLog[j] && isLog[l]) sign[j] * sign[l] * (exp(r * u * v) - 1) / sqrt((exp(u^2) - 1) * (exp(v^2) - 1)) else
          if (isLog[j]) sign[j] * r * u / sqrt(exp(u^2) - 1) else if (isLog[l]) sign[l] * r * v / sqrt(exp(v^2) - 1) else r }
      show <- function(key, f) { r <- f(p); s <- drop(delta(f, est)); ends <- tanh(atanh(r) + c(-1, 1) * crit * s / (1 - r^2))
        for (part in list(list("extra", r), list("extra.se", s), list("extra.lower", ends[1]), list("extra.upper", ends[2]))) put(paste0(part[[1]], "[", key, "]"), part[[2]]) }
      show(paste0("cor ", label), kappa); if (isLog[j] || isLog[l]) show(paste0("cor log ", label), rho)
    }
  }

  if (model == "linear") {  # the mean of the outcome, from the means of the coefficients; no draws
    at <- drop(row(m, a$at)); expected <- function(p) sum(at * sapply(all, function(j) if (isLog[j]) sign[j] * exp(logMean(p, j)) else p[j]))
    v <- expected(p); s <- drop(delta(expected, est)); put("predict", v); put("predict.lower", v - crit * s); put("predict.upper", v + crit * s); return(invisible())
  }
  # Averages over the draws of each row, or over all of them for the chosen row.
  few <- min(R, ceiling(500000 / n))
  average <- function(f, p, X, shift = 0, columns = 1:R) rowMeans(matrix(f(as.vector(index(split(p, all, random), random, X, shift)[, columns])), n))
  x <- row(m, a$at); everyone <- x[rep(1, U), ]
  pooled <- function(f, p) mean(f(as.vector(index(split(p, all, random), random, everyone, 0, seq_len(U)))))
  endless <- isCount && any(sapply(random[isLog[random]], function(j) any(m$X[, j] * sign[j] > 0)))
  link <- if (isBinary) (if (model == "logit") plogis else pnorm) else exp
  chances <- function(mean, p) { cum <- cbind(0, matrix(sapply(p[k + 1:3], function(z) mean(function(e) F(z - e))), ncol = 3), 1); cum[, -1, drop = FALSE] - cum[, -5, drop = FALSE] }
  if (isInflated) {  # the expected count is that of the counts times the chance of no extra zero
    shareOf <- function(p, T) if (isCMP) 0 * T[, 1] else plogis(drop(T %*% p[k + 1:z])); T <- zeroPart$X; if (!isCMP) put("extra.zeros", mean(shareOf(p, T)))
    for (count in 0:3) put(paste0("count.share[", count, "]"), mean((count == 0) * shareOf(p, T) + (1 - shareOf(p, T)) *
      average(function(e) exp(chance(count, e, p[k + seq_len(q)])), p, m$X, off, 1:few)))
    if (endless) return(invisible())
    change <- function(M, variable, column, how) { own <- which(M$assign == match(variable, M$vars, -1)); A <- M$X
      if (is.character(how)) A[, own] <- rep(as.numeric(M$labels[own] == how), each = n) else A[, own] <- A[, own] + how
      A }
    for (v in union(a$vars, zeros)) for (label in unique(c(m$labels[m$assign == match(v, m$vars, -1)], zeroPart$labels[zeroPart$assign == match(v, zeroPart$vars, -1)]))) {
      total <- function(p, how) mean((1 - shareOf(p, change(zeroPart, v, label, how))) * average(exp, p, change(m, v, label, how), off))
      effect <- function(p) if (v %in% names(a$refs)) total(p, label) - total(p, "none") else richardson(function(h) (total(p, 0.05 * h) - total(p, -0.05 * h)) / (0.1 * h))
      put(paste0("ame[", label, "]"), effect(p)); put(paste0("ame.se[", label, "]"), drop(delta(effect, est)))
    }
    t0 <- if (length(zeros)) row(zeroPart, a$at) else matrix(1); middle <- function(p) log(2 * (1 - shareOf(p, t0)) * pooled(exp, p)); v <- middle(p); s <- drop(delta(middle, est))
    put("predict", exp(v)); put("predict.lower", exp(v - crit * s)); put("predict.upper", exp(v + crit * s)); return(invisible())
  }
  if (!isDuration && !endless) ames(name, m, est, function(p, X) if (isOrdered) chances(function(f) average(f, p, X), p) else cbind(average(link, p, X, off)),
                                    if (isOrdered) comfort else "")
  if (isOrdered) {
    put("share.correct", mean(max.col(chances(function(f) average(f, p, m$X), p), "first") == y + 1))
    at <- function(p) drop(chances(function(f) pooled(f, p), p)); v <- at(p); s <- delta(at, est)
    for (c in 1:4) { put(paste0("predict[", comfort[c], "]"), v[c]); put(paste0("predict.lower[", comfort[c], "]"), v[c] - crit * s[c])
      put(paste0("predict.upper[", comfort[c], "]"), v[c] + crit * s[c]) }
    return(invisible())
  }
  if (isBinary) {
    r <- rank(round(average(link, p, m$X), 11)); events <- sum(y); put("auc", (sum(r[y == 1]) - events * (events + 1) / 2) / (events * sum(1 - y)))
    forward <- link; back <- if (model == "logit") qlogis else qnorm; middle <- function(p) back(pooled(link, p))
  } else if (isCount) {
    for (count in 0:3) put(paste0("count.share[", count, "]"), mean(average(function(e) exp(rowModel$l(count, e, p[k + seq_len(q)])), p, m$X, off, 1:few)))
    if (endless) return(invisible())
    forward <- exp; middle <- function(p) log(2 * pooled(exp, p))
  } else {
    survivors <- function(u, p) { shape <- if (q) exp(p[k + 1]) else 1
      function(e) switch(model, exponential = , weibull = exp(-exp(shape * (u - e))), logNormal = pnorm(shape * (e - u)), logLogistic = plogis(shape * (e - u))) }
    forward <- exp; middle <- function(p) uniroot(function(u) pooled(survivors(u, p), p) - 0.5, median(y[, 1]) + c(-5, 5), tol = 1e-14)$root
    km <- survfit(Surv(time, ended) ~ 1); drawn <- sort(unique(time[ended]))
    if (length(drawn) > 200) drawn <- drawn[(0:199 * (length(drawn) - 1)) %/% 199 + 1]  # the app draws no more than 200
    for (t in c(10, 30, 60)) { put(paste0("km[", t, "]"), summary(km, times = t)$surv)
      put(paste0("survival[", t, "]"), mean(average(survivors(log(max(drawn[drawn <= t])), p), p, m$X, 0, 1:few))) }
  }
  v <- middle(p); s <- drop(delta(middle, est))
  put("predict", forward(v)); put("predict.lower", forward(v - crit * s)); put("predict.upper", forward(v + crit * s))
}
chosen <- if (length(arguments) == 1) cases else if (arguments[2] == "correlated") correlated else if (arguments[2] == "placed") placed else if (arguments[2] == "inflated") inflated else if (arguments[2] == "cmp") cmp else if (arguments[2] == "lindley") lindley else if (arguments[2] == "linear") linear else
  Filter(function(c) c[[1]] %in% arguments[-1], c(cases, correlated, placed, inflated, cmp, lindley, linear))
if (any(sapply(chosen, function(c) c[[3]] %in% c("cmp", "hcmp")))) { cmpRows <- new.env(); source(file.path(here, "cmp_table.R"), local = cmpRows) }
if (any(sapply(chosen, function(c) c[[3]] == "negativeBinomialLindley"))) source(file.path(here, "lindley_table.R"), local = models)
printed <- parallel::mclapply(chosen, function(c) capture.output(do.call(report, c)), mc.cores = max(2, parallel::detectCores() - 4), mc.preschedule = FALSE)
for (part in printed) if (!is.character(part) || inherits(part, "try-error")) stop(part)
cat(unlist(printed), sep = "\n")
