# Compares the app's difference-in-differences with fixest, sandwich and marginaleffects. Run it from this folder:
#   Rscript --vanilla packages_before_after.R <path to oas-study>
suppressWarnings(suppressPackageStartupMessages({ library(sandwich); library(fixest); library(marginaleffects) }))
study <- commandArgs(TRUE)[1]
failures <- 0
check <- function(name, a, b, tolerance = 2e-5) {
  worst <- max(abs(a - b) / pmax(abs(b), 1e-3))
  if (!(worst <= tolerance)) failures <<- failures + 1
  cat(sprintf("  %s %-58s %.1e\n", if (worst <= tolerance) "ok  " else "FAIL", name, worst))
}
run <- function(model, data, outcome, group, treated, time, start, unit, options = character(), terms = character()) {
  file <- tempfile(fileext = ".csv"); write.csv(data, file, row.names = FALSE)
  r <- read.csv(text = system2(study, shQuote(c("compare", file, model, outcome, group, treated, time, start, unit, options, terms)), stdout = TRUE, stderr = FALSE), header = FALSE, col.names = c("name", "value", "se", "p"))
  rownames(r) <- r$name; r
}

# The panel that comes with fixest: 108 units over ten periods, of which 55 get the treatment from period 6 on.
data(base_did); d <- base_did; d$g <- ifelse(d$treat == 1, "yes", "no"); d$on <- d$treat * d$post
cat("Least squares\n")
a <- run("linear", d, "y", "g", "yes", "period", 6, "id", terms = "x1"); m <- feols(y ~ on + treat + post + x1, d, cluster = ~ id)
check("effect and error, fixest", unlist(a["effect", 2:4]), unname(c(coef(m)["on"], se(m)["on"], pvalue(m)["on"])))
cat("Least squares with levels for units and periods\n")
a <- run("linear", d, "y", "g", "yes", "period", 6, "id", "--both", "x1"); m <- feols(y ~ on + x1 | id + period, d, cluster = ~ id)
check("effect and error, fixest", unlist(a["effect", 2:4]), unname(c(coef(m)["on"], se(m)["on"], pvalue(m)["on"])))
e <- feols(y ~ on + x1 + l1 + l2 + l3 + l4 | id + period, transform(d, l1 = treat * (period == 1), l2 = treat * (period == 2), l3 = treat * (period == 3), l4 = treat * (period == 4)), cluster = ~ id)
w <- wald(e, "^l[1-4]$", print = FALSE); check("joint test of the gaps before, fixest", unlist(a["gap", c(2, 4)]), c(w$stat, w$p))
cat("Counts\n")
set.seed(4); d$count <- rpois(nrow(d), exp(0.5 + 0.05 * d$x1 - 0.3 * d$on + rep(rnorm(108, 0, 0.5), each = 10)))
n <- nrow(d); a <- run("poisson", d, "count", "g", "yes", "period", 6, "id", "--both", "x1"); m <- fepois(count ~ on + x1 | id + period, d, cluster = ~ id, glm.tol = 1e-12)
# fixest counts the coefficients in Poisson regression too: on, x1, a constant and nine periods.
check("coefficient, fixest", a["coefficient", 2], coef(m)["on"]); check("its error, fixest", a["coefficient", 3], se(m)["on"] / sqrt((n - 1) / (n - 12)))
cat("Yes or no\n")
d$any <- ifelse(d$count > 1, "Yes", "No"); d$z <- as.numeric(d$count > 1); a <- run("logit", d, "any", "g", "yes", "period", 6, "id", c("--event", "Yes"), "x1")
m <- glm(z ~ on + treat + post + x1, binomial, d, control = glm.control(1e-14, 100))
# The same mean difference as (276): rows with the treatment, with it and without it.
s <- avg_comparisons(m, variables = list(on = 0:1), newdata = subset(d, on == 1), vcov = vcovCL(m, ~ id, type = "HC0"), df = 107)
check("average effect on the treated, marginaleffects and sandwich", unlist(a["effect", 2:4]), c(s$estimate, s$std.error, s$p.value), 1e-4)
cat(failures, "failed\n")
quit(status = failures > 0)
