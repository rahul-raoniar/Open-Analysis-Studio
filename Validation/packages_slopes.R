# Compares random slopes with R packages. This is separate from the table of compare.py: packages approximate the
# integral and stop their searches earlier, so small differences are expected. Run it from this folder:
#   Rscript --vanilla packages_slopes.R <path to oas-study>
#
# GLMMadaptive: adaptive Gauss-Hermite quadrature. lme4 and glmmTMB: Laplace approximation, the only choice they
# have with random slopes. nlme: exact, for log-normal durations that all ended.
suppressWarnings(suppressPackageStartupMessages({ library(GLMMadaptive); library(lme4); library(glmmTMB); library(nlme) }))
study <- commandArgs(TRUE)[1]
routes <- read.csv("data/routes.csv"); routes <- routes[complete.cases(routes), ]
routes$surface <- relevel(factor(routes$surface), "Good"); routes$median <- factor(routes$median)
routes$yes <- as.integer(routes$speeding == "Yes"); routes$off <- log(routes$length_km)
file <- tempfile(fileext = ".csv"); write.csv(routes, file, row.names = FALSE)
terms <- c("traffic_thousands", "curvature", "surface=Good", "median=No")
app <- function(family, outcome, group = "route", ..., data = file, vars = terms)
  read.csv(text = system2(study, c("fit", data, family, outcome, group, ..., vars), stdout = TRUE, stderr = FALSE), header = FALSE)
# Coefficients, the two standard deviations, the correlation and the log-likelihood, in the order of oas-study.
values <- function(b, D, loglik) c(b, sqrt(diag(D)), cov2cor(D)[1, 2], loglik)
own <- function(a) { last <- which(a[, 1] == "loglik"); a[c(1:(last - 4), (last - 3):last), ] }
show <- function(title, a, others, k) {
  a <- own(a); table <- data.frame(app = c(a[1:k, 2], tail(a[, 2], 4)), others, check.names = FALSE)
  row.names(table) <- c(a[1:k, 1], tail(a[, 1], 4)); cat("\n", title, "\n", sep = ""); print(table, digits = 7)
  for (n in names(others)) cat(sprintf("  %-14s largest difference: parameters %.1e, log-likelihood %.1e\n", n,
    max(abs(table[[n]] - table$app)[-nrow(table)]), abs(table[[n]] - table$app)[nrow(table)]))
}
fixed <- ~ traffic_thousands + curvature + surface + median; bars <- ~ . + (curvature | route)
tight <- list(tol1 = 1e-9, tol2 = 1e-10, tol3 = 1e-14, iter_EM = 0, iter_qN_outer = 60, optimizer = "nlminb")
quadrature <- function(formula, random, family, points, data = routes, ...) {
  m <- mixed_model(formula, random = random, data = data, family = family, nAGQ = points, control = tight, ...)
  values(fixef(m), m$D, as.numeric(logLik(m)))
}
strict <- glmerControl(optimizer = "bobyqa", optCtrl = list(rhoend = 1e-9, maxfun = 1e5), check.scaleX = "ignore", check.conv.grad = "ignore", check.conv.hess = "ignore")
laplace <- function(m) { V <- VarCorr(m)[[1]]; values(fixef(m), matrix(V, 2), as.numeric(logLik(m))) }
template <- function(m) values(fixef(m)$cond, matrix(VarCorr(m)$cond[[1]], 2), as.numeric(logLik(m)))
quiet <- function(e) suppressWarnings(suppressMessages(e))

for (link in c("logit", "probit")) show(paste("routes,", link), app(link, "speeding", "route", "--event", "Yes", "--slope", "curvature"), data.frame(
  `GLMMadaptive 11` = quadrature(update(fixed, yes ~ .), ~ curvature | route, binomial(link), 11),
  `GLMMadaptive 25` = quadrature(update(fixed, yes ~ .), ~ curvature | route, binomial(link), 25),
  `lme4 Laplace` = quiet(laplace(glmer(update(fixed, yes ~ . + (curvature | route)), routes, binomial(link), control = strict))),
  check.names = FALSE), 6)
exposure <- c("--exposure", "length_km", "--slope", "curvature"); counts <- update(fixed, crashes ~ . + offset(off))
show("routes, poisson", app("poisson", "crashes", "route", exposure), data.frame(
  `GLMMadaptive 11` = quadrature(counts, ~ curvature | route, poisson(), 11),
  `GLMMadaptive 25` = quadrature(counts, ~ curvature | route, poisson(), 25),
  `lme4 Laplace` = quiet(laplace(glmer(update(counts, . ~ . + (curvature | route)), routes, poisson(), control = strict))),
  check.names = FALSE), 6)
show("routes, negativeBinomial", app("negativeBinomial", "crashes", "route", exposure), data.frame(
  `GLMMadaptive 25` = quadrature(counts, ~ curvature | route, GLMMadaptive::negative.binomial(), 25),
  `glmmTMB Laplace` = quiet(template(glmmTMB(update(counts, . ~ . + (curvature | route)), routes, nbinom2))), check.names = FALSE), 6)

# Log-normal durations that all ended are an ordinary linear mixed model of the log duration.
show("routes, logNormal, all durations taken as ended", app("logNormal", "clearance_min", "route", "--slope", "curvature"), data.frame(nlme = {
  m <- lme(update(fixed, log(clearance_min) ~ .), routes, ~ curvature | route, method = "ML", control = lmeControl(tolerance = 1e-10, msTol = 1e-12, opt = "optim", reltol = 1e-14))
  values(fixef(m), unclass(getVarCov(m))[1:2, 1:2], as.numeric(logLik(m)) - sum(log(routes$clearance_min)))
}), 6)

# Seizure counts of 59 patients at four visits (Thall & Vail, 1990; in R's MASS), with the random intercept and slope
# of visit of model III of Breslow & Clayton (1993).
d <- MASS::epil
d <- data.frame(subject = d$subject, y = d$y, lbas = log(d$base / 4), treat = as.integer(d$trt == "progabide"), lage = log(d$age),
                visit = c(-0.3, -0.1, 0.1, 0.3)[d$period])
d$lbt <- d$lbas * d$treat; patients <- tempfile(fileext = ".csv"); write.csv(d, patients, row.names = FALSE)
seizures <- y ~ lbas + treat + lbt + lage + visit
show("epilepsy, poisson", app("poisson", "y", "subject", "--slope", "visit", data = patients, vars = c("lbas", "treat=0", "lbt", "lage", "visit")), data.frame(
  `GLMMadaptive 25` = quadrature(seizures, ~ visit | subject, poisson(), 25, d),
  `lme4 Laplace` = quiet(laplace(glmer(update(seizures, . ~ . + (visit | subject)), d, poisson(), control = strict))), check.names = FALSE), 6)
