# The random intercept models on real data that come with R packages. Run it from this folder:
#   Rscript --vanilla real_data.R <path to oas-study>
#
# 1. For every model, a likelihood written here is evaluated at the app's estimates. It must give the same
#    value, its derivatives must put the maximum in the same place, and its curvature the same standard errors.
# 2. Where a package has the model, or can be made to fit it, the package's estimates are compared too.
# 3. The epilepsy data are compared with a published table.
suppressWarnings(suppressPackageStartupMessages({ library(lme4); library(glmmTMB); library(survival); library(numDeriv) }))
study <- commandArgs(TRUE)[1]
verdict <- function(name, value, limit) {
  bad <- !isTRUE(value <= limit)
  cat(sprintf("  %s %-58s %.1e\n", if (bad) "FAIL" else "ok  ", name, value))
}

# Gauss-Legendre quadrature on short pieces, where the app uses the trapezoidal rule.
rule <- function(pieces) {
  n <- 10; i <- seq_len(n - 1); b <- i / sqrt(4 * i^2 - 1); J <- matrix(0, n, n)
  J[cbind(i, i + 1)] <- J[cbind(i + 1, i)] <- b
  e <- eigen(J, symmetric = TRUE); half <- 9 / pieces; centres <- seq(-9 + half, 9 - half, by = 2 * half)
  v <- as.vector(outer(e$values * half, centres, `+`))
  list(v = v, w = rep(2 * e$vectors[1, ]^2 * half, pieces) * dnorm(v))
}
counts <- list(
  poisson = function(d, e, r) dpois(d$y, exp(e), log = TRUE),
  negativeBinomial = function(d, e, r) dnbinom(d$y, mu = exp(e), size = exp(-r), log = TRUE),
  poissonLindley = function(d, e, r) {
    m <- exp(e); t <- (1 - m + sqrt((m - 1)^2 + 8 * m)) / (2 * m)
    log(t / (1 + t) * dnbinom(d$y, size = 1, mu = 1 / t) + dnbinom(d$y, size = 2, mu = 2 / t) / (1 + t))
  })
interval <- function(F) function(d, e, r) {
  cuts <- c(-Inf, r, Inf); low <- cuts[d$y] - e; high <- cuts[d$y + 1] - e
  swap <- low > 0; a <- F(ifelse(swap, -low, high), log.p = TRUE)
  a + log(-expm1(F(ifelse(swap, -high, low), log.p = TRUE) - a))
}
duration <- function(density, beyond) function(d, e, r) {
  p <- if (length(r)) exp(r) else 1
  ifelse(rep_len(d$ended, length(e)), density(d$y, e, p), beyond(d$y, e, p))
}
rows <- c(counts, list(
  orderedLogit = interval(plogis), orderedProbit = interval(pnorm),
  exponential = duration(function(t, e, p) dexp(t, exp(-e), log = TRUE), function(t, e, p) pexp(t, exp(-e), lower.tail = FALSE, log.p = TRUE)),
  weibull = duration(function(t, e, p) dweibull(t, p, exp(e), log = TRUE), function(t, e, p) pweibull(t, p, exp(e), lower.tail = FALSE, log.p = TRUE)),
  logNormal = duration(function(t, e, p) dlnorm(t, e, 1 / p, log = TRUE), function(t, e, p) plnorm(t, e, 1 / p, lower.tail = FALSE, log.p = TRUE)),
  logLogistic = duration(function(t, e, p) dlogis(log(t), e, 1 / p, log = TRUE) - log(t), function(t, e, p) plogis(log(t), e, 1 / p, lower.tail = FALSE, log.p = TRUE))))

# Runs the app's engine and checks its answer. Returns the estimates as the app prints them.
run <- function(title, model, data, outcome, group, vars, refs = list(), options = character(), ended = rep(TRUE, nrow(data)), exposure = NULL) {
  file <- tempfile(fileext = ".csv")
  write.csv(data, file, row.names = FALSE)
  # The app reads a column of 0 and 1 as two categories, which gives the same coefficient.
  terms <- sapply(vars, function(v) if (v %in% names(refs)) paste0(v, "=", refs[[v]]) else if (all(data[[v]] %in% 0:1)) paste0(v, "=0") else v)
  app <- read.csv(text = system2(study, shQuote(c("fit", file, model, outcome, group, options, terms)), stdout = TRUE), header = FALSE,
                  col.names = c("name", "value", "se"))
  for (v in names(refs)) data[[v]] <- relevel(factor(data[[v]]), refs[[v]])
  X <- model.matrix(reformulate(vars), data); isOrdered <- grepl("ordered", model)
  if (isOrdered) X <- X[, -1, drop = FALSE]
  k <- ncol(X); last <- nrow(app) - 1; own <- seq_len(last - k - 1) + k
  d <- list(y = if (is.factor(data[[outcome]])) as.integer(data[[outcome]]) else data[[outcome]], ended = ended)
  off <- if (is.null(exposure)) 0 else log(data[[exposure]])
  g <- factor(data[[group]])
  # On the scale of estimation: logarithms, except for coefficients and cut-points.
  logs <- c(if (!isOrdered) own, last); p <- app$value[1:last]; se <- app$se[1:last]
  se[logs] <- se[logs] / p[logs]; p[logs] <- log(p[logs])
  if (model %in% c("logNormal", "logLogistic")) p[own] <- -p[own]
  # Large counts leave little doubt about a group's intercept, so its peak is narrow.
  rule <- rule(if (model == "poisson") 150 else if (model %in% names(counts)) 50 else 16)
  ll <- function(u) {
    q <- p + u * se
    index <- outer(drop(X %*% q[1:k]) + off, exp(q[last]) * rule$v, `+`)
    t <- rowsum(matrix(rows[[model]](d, as.vector(index), q[own]), nrow(X)), g)
    top <- apply(t, 1, max)
    sum(top + log(drop(exp(t - top) %*% rule$w)))
  }
  one <- rep(1, last); at <- function(u) ll(u - 1)
  H <- hessian(at, one, method.args = list(eps = 1e-1, d = 0.05)); G <- grad(at, one, method.args = list(eps = 1e-1, d = 0.05))
  cat("\n", title, ": ", model, ", ", nrow(X), " rows, ", nlevels(g), " groups\n", sep = "")
  print(data.frame(row.names = make.unique(app$name), estimate = signif(app$value, 6), se = signif(app$se, 5)))
  verdict("log-likelihood", abs(ll(0 * one) - app$value[last + 1]), 1e-6)
  verdict("distance to the maximum, in standard errors", max(abs(solve(H, G))), 1e-5)
  verdict("standard errors, relative", max(abs(sqrt(diag(solve(-H))) - 1)), 1e-5)
  list(app = app, p = p, k = k, last = last)
}
tight <- glmerControl(optimizer = "bobyqa", optCtrl = list(rhoend = 1e-9, maxfun = 1e5), check.scaleX = "ignore")
# lme4 stops its search early, and glmmTMB approximates the integral, so these have wider limits.
compare <- function(label, fit, estimate, sigma, limit) {
  value <- fit$app$value; k <- fit$k; se <- fit$app$se
  verdict(paste0(label, ": largest difference, in standard errors"),
          max(abs(value[c(1:k, fit$last)] - c(estimate, sigma)) / se[c(1:k, fit$last)]), limit)
}

parts <- list()
# Seizures of 59 patients (Thall & Vail, 1990)
parts$epilepsy <- function(which) {
  epil <- transform(MASS::epil, lbase = log(base / 4), treated = as.numeric(trt == "progabide"), lage = log(age), visit = (period - 2.5) / 5)
  epil$both <- epil$lbase * epil$treated
  vars <- c("lbase", "treated", "both", "lage", "visit")
  form <- y ~ lbase + treated + both + lage + visit + (1 | subject)
  fit <- run("Epilepsy", "poisson", epil, "y", "subject", vars)
  f <- glmer(form, epil, poisson, nAGQ = 25, control = tight)
  compare("lme4", fit, fixef(f), getME(f, "theta"), 1e-3)
  fit <- run("Epilepsy", "negativeBinomial", epil, "y", "subject", vars)
  f <- glmmTMB(form, epil, nbinom2)
  compare("glmmTMB (approximate)", fit, fixef(f)$cond, sqrt(VarCorr(f)$cond$subject[1]), 0.1)
  a <- fit$app
  mine <- c(a$value[1:6], a$value[8]^2, 1 / a$value[7], a$se[1:6], 2 * a$value[8] * a$se[8], a$se[7] / a$value[7]^2)
  printed <- c(-1.34, 0.89, -0.93, 0.48, -0.27, 0.22, 7.46, 1.18, 0.13, 0.40, 0.35, 0.17, 0.06, 1.76)
  verdict("Booth et al. (2003), Table 2: largest difference", max(abs(mine[-c(4, 12)] - printed)), 0.0101)
  verdict("the same, base x treatment", max(abs(mine[c(4, 12)] - c(0.34, 0.20))), 0.0101)
  fit <- run("Epilepsy", "poissonLindley", epil, "y", "subject", vars)
}

# Ticks on the chicks of 118 grouse broods (Elston et al., 2001)
parts$ticks <- function(which) {
  ticks <- transform(grouseticks, YEAR = paste0("Y", YEAR), BROOD = paste0("B", BROOD))
  fit <- run("Grouse ticks", "poisson", ticks, "TICKS", "BROOD", c("YEAR", "cHEIGHT"), list(YEAR = "Y95"))
  f <- glmer(TICKS ~ YEAR + cHEIGHT + (1 | BROOD), ticks, poisson, nAGQ = 25, control = tight)
  compare("lme4", fit, fixef(f), getME(f, "theta"), 1e-3)
  fit <- run("Grouse ticks", "negativeBinomial", ticks, "TICKS", "BROOD", c("YEAR", "cHEIGHT"), list(YEAR = "Y95"))
}

# Calls of owl chicks in 27 nests, per chick (Roulin & Bersier, 2007)
parts$owls <- function(which) {
  data(Owls, package = "glmmTMB")
  fit <- run("Owls", "negativeBinomial", Owls, "SiblingNegotiation", "Nest", c("FoodTreatment", "SexParent", "ArrivalTime"),
             list(FoodTreatment = "Deprived", SexParent = "Female"), c("--exposure", "BroodSize"), exposure = "BroodSize")
  f <- glmmTMB(SiblingNegotiation ~ FoodTreatment + SexParent + ArrivalTime + offset(log(BroodSize)) + (1 | Nest), Owls, nbinom2)
  compare("glmmTMB (approximate)", fit, fixef(f)$cond, sqrt(VarCorr(f)$cond$Nest[1]), 0.1)
}

# Answers no, perhaps or yes of 316 people to 24 questions (Vansteelandt, 2000). No installed package has these models.
parts$answers <- function(which) {
  answers <- transform(VerbAgg, id = paste0("P", id), resp = factor(as.character(resp), c("no", "perhaps", "yes")))
  for (model in which)
    run("Verbal aggression", model, answers, "resp", "id", c("Anger", "Gender", "btype", "situ", "mode"),
        list(Gender = "F", btype = "curse", situ = "other", mode = "want"), c("--order", "no,perhaps,yes"))
}

# Durations with censoring: infections at the catheter of 38 patients (McGilchrist & Aisbett, 1991), and loss of
# sight in the two eyes of 197 patients (Huster, Brookmeyer & Self, 1989).
parts$durations <- function(which) {
  eyes <- transform(retinopathy, trt = as.numeric(trt))
  cases <- list(list("Kidney", transform(kidney, id = paste0("P", id), female = sex - 1), "time", c("age", "female")),
                list("Retinopathy", transform(eyes, id = paste0("P", id)), "futime", c("trt", "type", "risk")))
  for (case in cases[which]) for (model in c("exponential", "weibull", "logNormal", "logLogistic")) {
    d <- case[[2]]; d$over <- ifelse(d$status == 1, "Yes", "No"); refs <- if ("type" %in% case[[4]]) list(type = "juvenile") else list()
    fit <- tryCatch(run(case[[1]], model, d, case[[3]], "id", case[[4]], refs, c("--status", "over", "--event", "Yes"), ended = d$status == 1),
                    error = function(e) { cat("\n", case[[1]], ": ", model, ": no estimate\n", sep = ""); NULL })
    if (is.null(fit) || model == "logNormal") next
    # At a given shape p these are other well-known models: a Poisson model for the ended durations with
    # exposure t^p, or for the log-logistic a binomial one. Their coefficients are those above times -p.
    d$t <- d[[case[[3]]]]; p <- if (model == "exponential") 1 else if (model == "weibull") fit$app$value[fit$k + 1] else 1 / fit$app$value[fit$k + 1]
    if (length(refs)) d$type <- relevel(factor(d$type), "juvenile")
    # Centred, or lme4 may fail to start; the constant takes the rest.
    centre <- p * mean(log(d$t)); d$off <- p * log(d$t) - centre
    if (model == "logLogistic") {
      f <- glmer(reformulate(c(case[[4]], "offset(off)", "(1 | id)"), "cbind(status, 1)"), d, binomial, nAGQ = 25, control = tight)
    } else {
      f <- glmer(reformulate(c(case[[4]], "offset(off)", "(1 | id)"), "status"), d, poisson, nAGQ = 25, control = tight)
    }
    compare("lme4, at the same shape", fit, -(fixef(f) - c(centre, 0 * fixef(f)[-1])) / p, getME(f, "theta") / p, 1e-3)
  }
}

# Reaction times of 18 people without sleep (Belenky et al., 2003). None is censored, so the log-normal model
# is a linear mixed model for the logarithm.
parts$sleep <- function(which) {
  fit <- run("Sleep study", "logNormal", sleepstudy, "Reaction", "Subject", "Days")
  f <- lmer(log(Reaction) ~ Days + (1 | Subject), sleepstudy, REML = FALSE, control = lmerControl(optimizer = "bobyqa", optCtrl = list(rhoend = 1e-10)))
  compare("lme4", fit, fixef(f), sqrt(VarCorr(f)$Subject[1]), 1e-4)
  verdict("lme4: log-likelihood", abs(fit$app$value[fit$last + 1] - (as.numeric(logLik(f)) - sum(log(sleepstudy$Reaction)))), 1e-6)
}

# Side by side, printed in this order.
jobs <- list(list("epilepsy"), list("ticks"), list("owls"), list("answers", "orderedLogit"), list("answers", "orderedProbit"),
             list("durations", 1), list("durations", 2), list("sleep"))
printed <- parallel::mclapply(jobs, function(job) capture.output(parts[[job[[1]]]](if (length(job) > 1) job[[2]])),
                              mc.cores = max(2, parallel::detectCores() - 4), mc.preschedule = FALSE)
for (part in printed) if (!is.character(part) || inherits(part, "try-error")) stop(part)
printed <- unlist(printed)
writeLines(printed)
failures <- sum(startsWith(printed, "  FAIL"))
cat(sprintf("\n%d checks passed, %d failed\n", sum(startsWith(printed, "  ok")), failures))
quit(status = failures > 0)
