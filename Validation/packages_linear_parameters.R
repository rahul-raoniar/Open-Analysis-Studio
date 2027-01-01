# Compares linear regression with random parameters with the R package nlme, which needs no draws when every random
# coefficient is normal. The app averages over placed draws, so small differences are expected. It takes seconds.
# Usage: packages_linear_parameters.R <data folder> <file of the app's results>
suppressWarnings(suppressMessages(library(nlme)))
arguments <- commandArgs(trailingOnly = TRUE); a <- read.csv(arguments[2], header = FALSE); app <- setNames(a$V2, a$V1)
routes <- read.csv(file.path(arguments[1], "routes.csv"), na.strings = c("", "NA")); scores <- read.csv(file.path(arguments[1], "scores.csv"), na.strings = c("", "NA"))
strict <- lmeControl(tolerance = 1e-10, msTol = 1e-12, opt = "optim", reltol = 1e-14, maxIter = 500, msMaxIter = 1000)
show <- function(title, key, m, names, groups) {
  own <- function(part) { v <- app[paste0(key, ".", part)]; stopifnot(!anyNA(v)); unname(v) }
  V <- unclass(getVarCov(m)); deviations <- sqrt(diag(as.matrix(V)))
  value <- c(fixef(m), m$sigma, deviations)
  ours <- c(own(paste0("coef[", names, "]")), own("extra[errorDeviation]"), own(paste0("extra[sd ", groups, "]")))
  error <- c(sqrt(diag(m$varFix)), own("extra.se[errorDeviation]"), own(paste0("extra.se[sd ", groups, "]")))
  cat(sprintf("\n%s\nlog-likelihood: app %.4f, nlme %.4f\n", title, own("loglik"), as.numeric(logLik(m))))
  print(data.frame(app = ours, nlme = unname(value), `difference in standard errors` = (ours - unname(value)) / error, check.names = FALSE,
                   row.names = c(names, "error", paste("deviation of", groups))), digits = 6)
}
routes <- routes[complete.cases(routes[c("clearance_min", "traffic_thousands", "curvature", "surface", "median")]), ]
routes$surface <- relevel(factor(routes$surface), "Good"); routes$median <- relevel(factor(routes$median), "No")
names <- c("Constant", "traffic_thousands", "curvature", "surface=Fair", "surface=Poor", "median=Yes")
fixed <- clearance_min ~ traffic_thousands + curvature + surface + median
show("routes, independent", "linear.routes", lme(fixed, routes, list(route = pdDiag(~ curvature)), method = "ML", control = strict), names, c("Constant", "curvature"))
show("routes, correlated", "linear.routes.correlated", lme(fixed, routes, ~ curvature | route, method = "ML", control = strict), names, c("Constant", "curvature"))
scores <- scores[complete.cases(scores), ]; scores$tutor <- relevel(factor(scores$tutor), "No")
six <- c("practice", "sleep", "noise", "breaks", "difficulty")
show("scores, six random parameters", "linear.scores.six",
     lme(score ~ practice + sleep + noise + breaks + difficulty + tutor, scores, list(student = pdDiag(~ practice + sleep + noise + breaks + difficulty)), method = "ML", control = strict),
     c("Constant", six, "tutor=Yes"), c("Constant", six))
