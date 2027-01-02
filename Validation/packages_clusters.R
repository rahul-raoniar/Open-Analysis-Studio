# Compares the app's standard errors for related rows with sandwich and fixest, on data that come with R. Run it from this folder:
#   Rscript --vanilla packages_clusters.R <path to oas-study>
suppressWarnings(suppressPackageStartupMessages({ library(MASS); library(sandwich); library(fixest) }))
study <- commandArgs(TRUE)[1]
failures <- 0
check <- function(name, a, b, tolerance = 2e-5) {
  worst <- max(abs(a - b) / pmax(abs(b), 1e-3))
  if (!(worst <= tolerance)) failures <<- failures + 1
  cat(sprintf("  %s %-52s %.1e\n", if (worst <= tolerance) "ok  " else "FAIL", name, worst))
}
run <- function(title, model, data, outcome, terms, cluster, event = character()) {
  file <- tempfile(fileext = ".csv"); write.csv(data, file, row.names = FALSE); cat(title, "\n")
  options <- c("--cluster", cluster, if (length(event)) c("--event", event))
  read.csv(text = system2(study, shQuote(c("fit", file, model, outcome, "-", options, terms)), stdout = TRUE, stderr = FALSE), header = FALSE, col.names = c("name", "value", "se"))
}
tight <- glm.control(1e-14, 100)

# Seizures of 59 patients, each seen in four periods.
e <- transform(MASS::epil, trt = as.character(trt)); e <- e[, c("y", "trt", "base", "age", "subject")]; e$any <- ifelse(e$y > 4, "Yes", "No"); e$logy <- log1p(e$y)
n <- nrow(e); k <- 4; factor <- (n - 1) / (n - k); terms <- c("trt=placebo", "base", "age")
# The app puts numbers and categories in the order of the columns.
i <- c("(Intercept)", "trtprogabide", "base", "age"); e$trt <- factor(e$trt, c("placebo", "progabide"))
compare <- function(app, m, type, other) {
  check("coefficients", app$value[1:k], coef(m)[i], 1e-6)
  check(paste0("standard errors, sandwich type ", type), app$se[1:k], sqrt(diag(vcovCL(m, ~ subject, type = type)))[i])
  check("standard errors, fixest", app$se[1:k], unname(se(other)[i]) / if (type == "HC0") sqrt(factor) else 1)
}
compare(run("Seizures, log by least squares", "linear", e, "logy", terms, "subject"), lm(logy ~ trt + base + age, e), "HC1", feols(logy ~ trt + base + age, e, cluster = ~ subject))
e$yes <- as.numeric(e$any == "Yes")
compare(run("More than four seizures, logit", "logit", e, "any", terms, "subject", "Yes"), glm(yes ~ trt + base + age, binomial, e, control = tight), "HC0",
        feglm(yes ~ trt + base + age, e, binomial(), cluster = ~ subject, glm.tol = 1e-12))
compare(run("Seizures, Poisson", "poisson", e, "y", terms, "subject"), glm(y ~ trt + base + age, poisson, e, control = tight), "HC0",
        fepois(y ~ trt + base + age, e, cluster = ~ subject, glm.tol = 1e-12))
cat(failures, "failed\n")
quit(status = failures > 0)
