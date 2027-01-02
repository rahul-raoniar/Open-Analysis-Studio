# Numerical checks of the section on interaction terms in Docs/Maths.md. Needs numDeriv, MASS and marginaleffects.
#
# The averages and their standard errors are calculated from the formulas in the notes and compared with the package
# and with numerical derivatives. The script fails if they differ by more than the tolerance.
suppressWarnings({library(numDeriv); library(MASS); library(marginaleffects)})
set.seed(31)
failures <- 0
check <- function(name, a, b, tolerance = 1e-6) {
  worst <- max(abs(a - b) / pmax(1, abs(b)))
  if (!(worst <= tolerance)) failures <<- failures + 1
  cat(sprintf("%s %-74s largest difference %.1e\n", if (worst <= tolerance) "ok  " else "FAIL", name, worst))
}
n <- 600
d <- data.frame(v = rnorm(n), w = runif(n, 0, 2), g = factor(sample(c("a", "b", "c"), n, TRUE)), h = factor(sample(c("no", "yes"), n, TRUE)), c = rnorm(n))
index <- with(d, -0.3 + 0.5 * v - 0.4 * w + 0.35 * v * w + 0.3 * (g == "b") - 0.2 * (g == "c") + 0.4 * (h == "yes") + 0.5 * (g == "c") * (h == "yes") + 0.2 * c)
d$binary <- rbinom(n, 1, plogis(index)); d$probit <- as.integer(index + rnorm(n) > 0)
d$count <- rpois(n, exp(index)); d$wide <- rnbinom(n, mu = exp(index), size = 2); d$y <- index + rnorm(n)

links <- list(
  logit = list(F = plogis, f1 = dlogis, f2 = function(z) dlogis(z) * (1 - 2 * plogis(z)), f3 = function(z) dlogis(z) * (1 - 6 * dlogis(z))),
  probit = list(F = pnorm, f1 = dnorm, f2 = function(z) -z * dnorm(z), f3 = function(z) (z^2 - 1) * dnorm(z)),
  exp = list(F = exp, f1 = exp, f2 = exp, f3 = exp),
  line = list(F = identity, f1 = function(z) 0 * z + 1, f2 = function(z) 0 * z, f3 = function(z) 0 * z))
X <- function(m, data) model.matrix(delete.response(terms(m)), data, xlev = m$xlevels)
error <- function(J, V) sqrt(drop(J %*% V %*% J))
# The change of each column with a number is exact from two rows one apart, because every column is a straight line in it.
step <- function(m, data, name) { up <- data; up[[name]] <- up[[name]] + 1; X(m, up) - X(m, data) }
set <- function(data, name, value) { data[[name]] <- if (is.factor(d[[name]])) factor(value, levels(d[[name]])) else value; data }

number <- function(m, L, V, name, data = d) {
  x <- X(m, data); D <- step(m, data, name); b <- coef(m); e <- drop(x %*% b); s <- drop(D %*% b)
  J <- colMeans(L$f2(e) * s * x + L$f1(e) * D)
  c(mean(L$f1(e) * s), error(J, V))
}
category <- function(m, L, V, name, to, from) {
  b <- coef(m); x1 <- X(m, set(d, name, to)); x0 <- X(m, set(d, name, from)); e1 <- drop(x1 %*% b); e0 <- drop(x0 %*% b)
  c(mean(L$F(e1) - L$F(e0)), error(colMeans(L$f1(e1) * x1 - L$f1(e0) * x0), V))
}
twoNumbers <- function(m, L, V) {
  b <- coef(m); x <- X(m, d); D <- step(m, d, "v"); E <- step(m, d, "w"); up <- d; up$w <- up$w + 1; B <- step(m, up, "v") - D
  e <- drop(x %*% b); p <- drop(D %*% b); q <- drop(E %*% b); r <- drop(B %*% b)
  c(mean(L$f1(e) * r + L$f2(e) * p * q), error(colMeans(L$f2(e) * r * x + L$f1(e) * B + L$f3(e) * p * q * x + L$f2(e) * (q * D + p * E)), V))
}
twoCategories <- function(m, L, V, g) {
  b <- coef(m); total <- 0; J <- 0
  for (s in list(list(1, g, "yes"), list(-1, "a", "yes"), list(-1, g, "no"), list(1, "a", "no"))) {
    x <- X(m, set(set(d, "g", s[[2]]), "h", s[[3]])); e <- drop(x %*% b)
    total <- total + s[[1]] * mean(L$F(e)); J <- J + s[[1]] * colMeans(L$f1(e) * x)
  }
  c(total, error(J, V))
}
numberByCategory <- function(m, L, V) {
  b <- coef(m); total <- 0; J <- 0
  for (s in list(list(1, "yes"), list(-1, "no"))) {
    data <- set(d, "h", s[[2]]); x <- X(m, data); D <- step(m, data, "v"); e <- drop(x %*% b); p <- drop(D %*% b)
    total <- total + s[[1]] * mean(L$f1(e) * p); J <- J + s[[1]] * colMeans(L$f2(e) * p * x + L$f1(e) * D)
  }
  c(total, error(J, V))
}
pair <- function(r) c(r$estimate[1], r$std.error[1])

right <- ~ v * w + g * h + v:h + c
models <- list(
  logit = list(glm(update(right, binary ~ .), binomial, d, control = glm.control(1e-14, 100)), "logit"),
  probit = list(glm(update(right, probit ~ .), binomial("probit"), d, control = glm.control(1e-14, 100)), "probit"),
  Poisson = list(glm(update(right, count ~ .), poisson, d, control = glm.control(1e-14, 100)), "exp"),
  NB2 = list(glm.nb(update(right, wide ~ .), d, control = glm.control(1e-14, 100)), "exp"),
  linear = list(lm(update(right, y ~ .), d), "line"))
for (name in names(models)) {
  m <- models[[name]][[1]]; L <- links[[models[[name]][[2]]]]; V <- vcov(m); b <- coef(m)
  # The package differentiates numerically, so its standard errors are good to fewer digits. Its step is set small.
  check(paste0(name, ": effect of a number, package"), number(m, L, V, "v"), pair(avg_slopes(m, variables = "v", type = "response", vcov = V, numderiv = "richardson")), 1e-5)
  check(paste0(name, ": effect of a category, package"), category(m, L, V, "g", "c", "a"),
        pair(avg_comparisons(m, variables = list(g = c("a", "c")), type = "response", vcov = V, numderiv = "richardson")), 1e-5)
  # The package reports the difference with either sign.
  both <- datagrid(model = m, newdata = d, h = c("no", "yes"), grid_type = "counterfactual")
  r <- avg_comparisons(m, variables = list(g = c("a", "c")), by = "h", hypothesis = ~ revpairwise, newdata = both, type = "response", vcov = V, numderiv = "richardson")
  own <- twoCategories(m, L, V, "c")
  check(paste0(name, ": two categories, package"), c(abs(own[1]), own[2]), c(abs(r$estimate), r$std.error), 1e-5)
  if (name == "logit") cat(sprintf("     such as %.8f (%.8f) here and %.8f (%.8f) there\n", own[1], own[2], r$estimate, r$std.error))
  numerical <- function(f) { at <- coef(m); J <- grad(function(p) { k <- m; k$coefficients[] <- p; f(k)[1] }, at); error(J, V) }
  for (f in list(list("two numbers", function(k) twoNumbers(k, L, V)), list("number and category", function(k) numberByCategory(k, L, V)),
                 list("two categories", function(k) twoCategories(k, L, V, "b"))))
    check(paste0(name, ": ", f[[1]], ", standard error against numDeriv"), f[[2]](m)[2], numerical(f[[2]]))
  e <- function(v, w) { k <- d; k$v <- k$v + v; k$w <- k$w + w; mean(L$F(drop(X(m, k) %*% b))) }
  check(paste0(name, ": two numbers, against numDeriv"), twoNumbers(m, L, V)[1], hessian(function(p) e(p[1], p[2]), c(0, 0))[1, 2])
}
m <- models$linear[[1]]
check("linear: every interaction effect is its coefficient", c(twoNumbers(m, links$line, vcov(m)), numberByCategory(m, links$line, vcov(m)), twoCategories(m, links$line, vcov(m), "c")),
      c(rbind(coef(m), sqrt(diag(vcov(m))))[, c("v:w", "v:hyes", "gc:hyes")]))

# Tests: moving the zero of w changes the test of v alone, but not those the app reports.
m <- models$logit[[1]]; moved <- transform(d, w = w + 5)
ratio <- function(data, without) { a <- glm(binary ~ v * w + c, binomial, data, control = glm.control(1e-14, 100)); deviance(update(a, without)) - deviance(a) }
check("test of the product does not depend on the zero of w", ratio(moved, . ~ . - v:w), ratio(d, . ~ . - v:w))
check("test of v with its product does not depend on the zero of w", ratio(moved, . ~ w + c), ratio(d, . ~ w + c))
alone <- function(data) { x <- with(data, cbind(w, v * w, c)); deviance(glm(data$binary ~ x, binomial)) - deviance(glm(binary ~ v * w + c, binomial, data)) }
cat(sprintf("     test of v alone, product kept: %.3f, and with w moved by 5: %.3f\n", alone(d), alone(moved)))
# A product column made by hand is the same model.
check("the same coefficients as a column made by hand", unname(coef(glm(binary ~ v + w + I(v * w) + c, binomial, d, control = glm.control(1e-14, 100)))[c(1:5)]),
      unname(coef(glm(binary ~ v * w + c, binomial, d, control = glm.control(1e-14, 100)))[c(1, 2, 3, 5, 4)]))
cat(failures, "failed\n")
quit(status = failures > 0)
