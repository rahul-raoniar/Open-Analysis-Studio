# Compares the app's models with interactions with glm, MASS::glm.nb and marginaleffects, on data that come with R. Run it from this folder:
#   Rscript --vanilla packages_interactions.R <path to oas-study>
suppressWarnings(suppressPackageStartupMessages({ library(MASS); library(marginaleffects) }))
study <- commandArgs(TRUE)[1]
failures <- 0
check <- function(name, a, b, tolerance) {
  worst <- max(abs(a - b) / pmax(abs(b), 1e-3))
  if (!(worst <= tolerance)) failures <<- failures + 1
  cat(sprintf("  %s %-52s %.1e\n", if (worst <= tolerance) "ok  " else "FAIL", name, worst))
}
run <- function(title, model, data, outcome, terms, pairs, event = character()) {
  file <- tempfile(fileext = ".csv"); write.csv(data, file, row.names = FALSE); cat(title, "\n")
  options <- c(if (length(event)) c("--event", event), rbind("--interact", pairs))
  read.csv(text = system2(study, shQuote(c("fit", file, model, outcome, "-", options, terms)), stdout = TRUE, stderr = FALSE), header = FALSE, col.names = c("name", "value", "se"))
}
tight <- glm.control(1e-14, 100)
# The reference first and then in the order of the alphabet, as in the app.
w <- transform(warpbreaks, tension = factor(as.character(tension), c("L", "H", "M")))
compare <- function(app, m, V = vcov(m)) {
  k <- length(coef(m)); own <- summary(m)$coefficients
  check("coefficients, glm or lm", app$value[1:k], own[, 1], 1e-6); check("standard errors, glm or lm", app$se[1:k], sqrt(diag(V)), 2e-5)
  check("log-likelihood", app$value[app$name == "loglik"], as.numeric(logLik(m)), 1e-8)
}
effect <- function(app, name, r) {
  a <- app[app$name == paste("effect", name), ]
  check(paste0("average effect of ", name, ", marginaleffects"), c(a$value, a$se), c(r$estimate[1], r$std.error[1]), 2e-5)
}

# Infants with low birth weight: a number with a category, and two categories.
d <- transform(MASS::birthwt, race = factor(race, labels = c("white", "black", "other")), smoke = factor(smoke, labels = c("no", "yes")), lowered = ifelse(low == 1, "Yes", "No"))
d <- d[, c("low", "lowered", "age", "lwt", "race", "smoke")]
m <- glm(low ~ age + lwt + race + smoke + lwt:smoke + age:lwt, binomial, d, control = tight)
app <- run("Birth weight, logit", "logit", d, "lowered", c("age", "lwt", "race=white", "smoke=no"), c("lwt:smoke", "age:lwt"), "Yes")
# glm puts the products in its own order.
i <- c("(Intercept)", "age", "lwt", "raceblack", "raceother", "smokeyes", "lwt:smokeyes", "age:lwt")
check("coefficients, glm", app$value[1:8], coef(m)[i], 1e-6); check("standard errors, glm", app$se[1:8], sqrt(diag(vcov(m)))[i], 2e-5)
effect(app, "age", avg_slopes(m, variables = "age", numderiv = "richardson")); effect(app, "lwt", avg_slopes(m, variables = "lwt", numderiv = "richardson"))
effect(app, "smokeyes", avg_comparisons(m, variables = "smoke", numderiv = "richardson"))

# Warp breaks by wool and tension.
for (model in c("linear", "poisson", "negativeBinomial")) {
  m <- switch(model, linear = lm(breaks ~ wool * tension, w), poisson = glm(breaks ~ wool * tension, poisson, w, control = tight), negativeBinomial = glm.nb(breaks ~ wool * tension, w, control = tight))
  app <- run(paste("Warp breaks,", model), model, w, "breaks", c("wool=A", "tension=L"), "wool:tension")
  compare(app, m)
  V <- vcov(m); both <- datagrid(model = m, newdata = w, tension = c("L", "M"), grid_type = "counterfactual")
  r <- avg_comparisons(m, variables = "wool", by = "tension", hypothesis = ~ revpairwise, newdata = both, numderiv = "richardson")
  a <- app[app$name == "effect wool × tensionB × M", ]
  check("interaction effect, marginaleffects", c(abs(a$value), a$se), c(abs(r$estimate), r$std.error), 2e-5)
  effect(app, "woolB", avg_comparisons(m, variables = "wool", numderiv = "richardson"))
}
# Two numbers, in linear regression.
m <- lm(mpg ~ wt * hp + qsec, mtcars); app <- run("Cars, linear", "linear", mtcars, "mpg", c("wt", "hp", "qsec"), "wt:hp")
check("coefficients, lm", app$value[1:5], coef(m)[c(1:4, 5)], 1e-6)
effect(app, "wt", avg_slopes(m, variables = "wt", numderiv = "richardson"))
cat(failures, "failed\n")
quit(status = failures > 0)
