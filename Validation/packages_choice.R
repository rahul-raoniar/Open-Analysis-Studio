# Compares the Lindley models with flexCountReg and the multinomial models with mlogit. This is separate from the table of compare.py, because
# the packages stop their searches earlier. Run it from this folder:
#   Rscript --vanilla packages_choice.R <path to oas-study> [lindley] [counts] [logit] [random] [probit]
# lindley: flexCountReg has these distributions with a free parameter theta that is the same for all rows. The app's models are special cases,
#   so its probabilities are used and the likelihood is maximized here.
# counts:  random parameters. flexCountReg uses other parts of the Halton sequences, so both get 5,000 draws, and small differences remain.
# logit, random: mlogit's Halton sequences have the same primes as the app's but start with 0, so it leaves out 101 elements where the app leaves out
#   100. Both programs then use the same draws, and the results can be compared to all digits.
# probit:  mlogit estimates the covariance matrix of the errors, which is held here at that of independent errors, as in the app. It simulates the
#   probabilities with random numbers, so small differences remain.
suppressWarnings(suppressPackageStartupMessages({ library(flexCountReg); library(mlogit) }))
arguments <- commandArgs(TRUE); study <- arguments[1]; parts <- arguments[-1]; if (!length(parts)) parts <- c("lindley", "counts", "logit", "random", "probit")
app <- function(...) { lines <- system2(study, c("fit", ...), stdout = TRUE, stderr = FALSE); a <- read.csv(text = lines[!grepl("^(test|ame|warning)", lines)], header = FALSE)
  setNames(data.frame(as.numeric(a[, 2]), as.numeric(a[, 3])), c("value", "se")) |> `rownames<-`(make.unique(a[, 1])) }
show <- function(title, mine, value, se) {
  k <- nrow(mine) - 1; t <- data.frame(row.names = rownames(mine), app = mine$value, package = value, app.se = c(mine$se[1:k], NA), package.se = c(se, NA))
  cat("\n", title, "\n", sep = ""); print(t, digits = 7)
  cat(sprintf("largest difference: estimates %.1e of a standard error, standard errors %.2f%%, log-likelihood %.1e\n", max(abs(t$app - t$package)[1:k] / t$app.se[1:k]),
              100 * max(abs(t$package.se / t$app.se - 1), na.rm = TRUE), abs(t$app - t$package)[k + 1]))
}
wide <- function(file, vars, refs) { d <- read.csv(file.path("data", file), na.strings = "NA"); for (v in names(refs)) d[[v]] <- relevel(factor(d[[v]]), refs[[v]]); d }

if ("lindley" %in% parts) {
  d <- wide("intersections.csv", refs = list(lighting = "Good")); f <- angle_crashes ~ vehicles_thousands + approach_speed + lighting
  d <- d[complete.cases(d[, c(all.vars(f), "years")]), ]; X <- model.matrix(f, d); y <- d$angle_crashes; off <- log(d$years); size <- 1 / sqrt(colMeans(X^2))
  for (kind in c("poissonLindley", "negativeBinomialLindley")) {
    mine <- app("data/intersections.csv", kind, "angle_crashes", "none", "vehicles_thousands", "approach_speed", "lighting=Good", "--exposure", "years")
    k <- ncol(X); s <- c(size, if (kind != "poissonLindley") 1)
    # The Poisson-Lindley of Sankaran (1970) has theta from the mean of the row: mean = (theta + 2) / (theta (theta + 1)).
    ll <- function(p) { mu <- exp(drop(X %*% p[1:k]) + off)
      sum(if (kind == "poissonLindley") dplind(y, mean = mu, theta = (1 - mu + sqrt((mu - 1)^2 + 8 * mu)) / (2 * mu), log = TRUE)
          else dplindGamma(y, mean = mu, theta = sqrt(2), alpha = exp(p[k + 1]), log = TRUE, rel.tol = 1e-11)) }
    start <- c(coef(glm.fit(X, y, offset = off, family = poisson())), if (length(s) > k) -0.5)
    end <- optim(start / s, function(u) -ll(u * s), method = "BFGS", control = list(reltol = 1e-13, maxit = 500))
    H <- optimHess(end$par, function(u) -ll(u * s)); p <- end$par * s; se <- sqrt(diag(solve(H))) * s
    # The app reports alpha, the search uses its logarithm.
    if (length(s) > k) { p[k + 1] <- exp(p[k + 1]); se[k + 1] <- se[k + 1] * p[k + 1] }
    show(paste0(kind, ", flexCountReg's probabilities"), mine, c(p, -end$value), se)
    at <- mine$value[-nrow(mine)]; if (length(s) > k) at[k + 1] <- log(at[k + 1])
    cat(sprintf("log-likelihood of flexCountReg at the app's estimates: %.8f, the app's: %.8f\n", ll(at), mine$value[nrow(mine)]))
  }
}

if ("counts" %in% parts) {
  d <- wide("routes.csv", refs = list(surface = "Good", median = "No")); d <- d[complete.cases(d[, c("crashes", "length_km", "curvature", "traffic_thousands", "median", "route")]), ]
  d$offs <- log(d$length_km)
  for (family in c("poisson", "negativeBinomial")) for (panel in c(TRUE, FALSE)) {
    mine <- app("data/routes.csv", family, "crashes", if (panel) "route" else "none", "traffic_thousands", "curvature", "median=No", "--exposure", "length_km", "--random", "curvature:normal", "--draws", "5000")
    fit <- countreg_rp(crashes ~ traffic_thousands + median, ~ curvature - 1, d, family = if (family == "poisson") "Poisson" else "NB2", rpardists = c(curvature = "n"), ndraws = 5000,
                       group_var = if (panel) "route", offset = "offs")
    cat("\n", family, if (panel) ", one coefficient for each route" else ", one coefficient for each row", ": the app\n", sep = ""); print(mine, digits = 7)
    if (panel) { cat("The app with exact integration instead of draws\n")
      print(app("data/routes.csv", family, "crashes", "route", "traffic_thousands", "curvature", "median=No", "--exposure", "length_km", "--slope", "curvature", "--no-intercept", "--no-tests"), digits = 7) }
    cat("flexCountReg\n"); print(data.frame(value = coef(fit), se = sqrt(diag(vcov(fit)))), digits = 7); print(logLik(fit), digits = 10)
  }
}

# One column for every category after the base and every variable, which is 0 for the other categories.
long <- function(d, outcome, categories, f) {
  X <- model.matrix(f, d); names <- c(outer(gsub("[^A-Za-z]", "", colnames(X)), categories[-1], function(v, c) paste0(c, ".", v)))
  out <- do.call(rbind, lapply(seq_along(categories), function(c) { Z <- matrix(0, nrow(X), length(names)); if (c > 1) Z[, (c - 2) * ncol(X) + seq_len(ncol(X))] <- X
    data.frame(row = seq_len(nrow(X)), alt = factor(categories[c], categories), choice = d[[outcome]] == categories[c], person = d$person %||% seq_len(nrow(X)), setNames(as.data.frame(Z), names)) }))
  list(data = out[order(out$row, out$alt), ], names = names)
}
# mlogit tests is.na(halton) as one value, which this answers for a list of settings.
is.na.haltonDraws <- function(x) FALSE
fitted <- function(L, panel = FALSE, ...) {
  index <- if (panel) list(c("row", "person"), "alt") else c("row", "alt"); choiceFrame <<- dfidx::dfidx(L$data, idx = index, choice = "choice")
  f <- reformulate(L$names, "choice"); f[[3]] <- call("|", f[[3]], 0)
  # mlogit evaluates some of its arguments far from here, so it gets their values.
  do.call(mlogit, c(list(f, data = quote(choiceFrame)), if (panel) list(panel = TRUE), list(...)))
}
chosen <- if ("random" %in% parts) 1:3 else which(paste0("random", 1:3) %in% parts)  # random1 to random3 run one case
if ("logit" %in% parts || length(chosen)) {
  d <- wide("commutes.csv", refs = list(weather = "Clear", travel_card = "No")); f <- ~ distance_km + income_thousands + weather + travel_card
  common <- c("distance_km", "income_thousands", "weather=Clear", "travel_card=No")
  keep <- function(outcome) { e <- d[complete.cases(d[, c(outcome, all.vars(f), "person")]), ]; e }
  if ("logit" %in% parts) {
    L <- long(keep("mode"), "mode", c("Car", "Bus", "Train"), f); mine <- app("data/commutes.csv", "multinomial", "mode", "none", common, "--base", "Car")
    fit <- fitted(L, method = "nr", tol = 1e-12); show("Multinomial logit", mine, c(coef(fit), logLik(fit)), sqrt(diag(vcov(fit))))
  }
  if (length(chosen)) {
    # Correlated coefficients have the entries of a Cholesky factor in mlogit, here turned into standard deviations and a correlation.
    cases <- list(
      list("each row its own coefficients", "road", c("Highway", "Arterial", "Local"), FALSE, FALSE, c("Arterial.distancekm", "Local.distancekm"), c("distance_km:normal:Arterial", "distance_km:normal:Local")),
      list("each person their own coefficients", "mode", c("Car", "Bus", "Train"), TRUE, FALSE, c("Bus.Intercept", "Train.Intercept", "Train.distancekm"), c("Constant:normal:Bus", "Constant:normal:Train", "distance_km:normal:Train")),
      list("each person their own, correlated", "mode", c("Car", "Bus", "Train"), TRUE, TRUE, c("Bus.Intercept", "Train.Intercept"), c("Constant:normal:Bus", "Constant:normal:Train")))
    for (case in cases[chosen]) {
      e <- keep(case[[2]]); e <- e[order(e$person), ]; L <- long(e, case[[2]], case[[3]], f)
      mine <- app("data/commutes.csv", "multinomial", case[[2]], if (case[[4]]) "person" else "none", common, "--base", case[[3]][1], as.vector(rbind("--random", case[[7]])), if (case[[5]]) "--correlated", "--draws", "500")
      estimate <- function(...) fitted(L, case[[4]], rpar = setNames(rep("n", length(case[[6]])), case[[6]]), R = 500,
                    halton = structure(list(prime = c(2, 3, 5)[seq_along(case[[6]])], drop = 101), class = "haltonDraws"), correlation = case[[5]], ...)
      fit <- estimate(tol = 1e-10, ftol = 1e-13)
      p <- coef(fit); k <- length(L$names)
      # mlogit 2.0.0 gives no exact Hessian for this model, only the product of the gradients, so it is taken from differences of mlogit's gradient.
      step <- 0.01 * mine$se[seq_along(p)]; slope <- function(j, h) { q <- p; q[j] <- q[j] + h; colSums(estimate(start = q, iterlim = 0)$gradient) }
      H <- sapply(seq_along(p), function(j) { d <- function(h) (slope(j, h) - slope(j, -h)) / (2 * h); (4 * d(step[j] / 2) - d(step[j])) / 3 }); V <- solve(-(H + t(H)) / 2); if (V[1, 1] < 0) V <- -V
      value <- p; J <- diag(length(p))
      if (case[[5]]) { g <- p[k + 1:3]; s <- sqrt(g[2]^2 + g[3]^2); value[k + 1:3] <- c(abs(g[1]), s, sign(g[1]) * g[2] / s)
        J[k + 1:3, k + 1:3] <- rbind(c(1, 0, 0), c(0, g[2] / s, g[3] / s), c(0, g[3]^2 / s^3, -g[2] * g[3] / s^3)) } else value[-(1:k)] <- abs(p[-(1:k)])
      show(paste("Multinomial logit with random parameters,", case[[1]]), mine, c(value, logLik(fit)), sqrt(diag(J %*% V %*% t(J))))
    }
  }
}

if ("probit" %in% parts) {
  d <- wide("commutes.csv", refs = list(weather = "Clear", travel_card = "No")); f <- ~ distance_km + travel_card; d <- d[complete.cases(d[, c("mode", all.vars(f))]), ]
  mine <- app("data/commutes.csv", "multinomialProbit", "mode", "none", "distance_km", "travel_card=No", "--base", "Car"); d$person <- NULL
  L <- long(d, "mode", c("Car", "Bus", "Train"), f); k <- length(L$names)
  # The differences with the base have variance 1 and covariance 1/2: the Cholesky factor is 1; 1/2, sqrt(3)/2.
  held <- c(Bus.Bus = 1, Bus.Train = 1 / 2, Train.Train = sqrt(3) / 2)
  for (draws in c(100, 1000)) {
    fit <- fitted(L, probit = TRUE, R = draws, constPar = held); p <- fit$coefficients
    stopifnot(max(abs(p[names(held)] - held)) < 1e-12)
    # Standard errors from second differences of mlogit's log-likelihood: the Hessian it reports does not agree with that log-likelihood.
    value <- function(q) as.numeric(logLik(fitted(L, probit = TRUE, R = draws, constPar = held, start = replace(p, seq_len(k), q), iterlim = 0)))
    h <- 0.1 * mine$se[seq_len(k)]; b <- p[seq_len(k)]; e <- diag(h)
    H <- matrix(0, k, k); for (i in seq_len(k)) for (j in i:k) H[i, j] <- H[j, i] <- (value(b + e[i, ] + e[j, ]) - value(b + e[i, ] - e[j, ]) - value(b - e[i, ] + e[j, ]) + value(b - e[i, ] - e[j, ])) / (4 * h[i] * h[j])
    show(sprintf("Multinomial probit with independent errors, %d draws in mlogit", draws), mine, c(b, logLik(fit)), sqrt(diag(solve(-H))))
    if (draws == 100) { a <- fitted(L, probit = TRUE, R = draws, constPar = held, hessian = TRUE)$hessian[seq_len(k), seq_len(k)]
      print(data.frame(row.names = L$names, reported = diag(a), from.its.likelihood = diag(H))) }
  }
}
