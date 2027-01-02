# Numerical checks of the section on cluster-robust standard errors in Docs/Maths.md. Needs numDeriv, MASS, sandwich and fixest.
#
# The scores and the information are numerical derivatives of each log-likelihood here, and the covariance matrices are compared with the
# packages where these define them in the same way. The script fails if they differ by more than the tolerance.
suppressWarnings(suppressMessages({library(numDeriv); library(MASS); library(sandwich); library(fixest)}))
set.seed(33)
failures <- 0
check <- function(name, a, b, tolerance = 1e-6) {
  worst <- max(abs(a - b) / pmax(1, abs(b)))
  if (!(worst <= tolerance)) failures <<- failures + 1
  cat(sprintf("%s %-76s largest difference %.1e\n", if (worst <= tolerance) "ok  " else "FAIL", name, worst))
}
G <- 20; g <- rep(1:G, sample(4:16, G, TRUE)); n <- length(g); shared <- rnorm(G, 0, 0.4)[g]
d <- data.frame(g, x = rnorm(n) + shared, z = rbinom(G, 1, 0.5)[g]); index <- 0.2 + 0.4 * d$x - 0.3 * d$z + shared
d$y <- index + rnorm(n); d$binary <- rbinom(n, 1, plogis(index)); d$probit <- as.integer(index + rnorm(n) > 0)
d$count <- rpois(n, exp(index)); d$wide <- rnbinom(n, mu = exp(index), size = 2)
X <- cbind(1, d$x, d$z); k <- 3; small <- G / (G - 1)
sandwiched <- function(rows, p, c) {
  H <- -hessian(function(q) sum(rows(q)), p); S <- rowsum(jacobian(rows, p), g); B <- solve(H)
  c * B %*% crossprod(S) %*% B
}
tight <- glm.control(1e-14, 200)

m <- lm(y ~ x + z, d); B <- solve(crossprod(X)); V <- small * (n - 1) / (n - k) * B %*% crossprod(rowsum(X * resid(m), g)) %*% B
check("linear: sandwich, type HC1", V, vcovCL(m, ~ g, type = "HC1"), 1e-10)
check("linear: fixest", V, vcov(feols(y ~ x + z, d, cluster = ~ g)), 1e-10)

logit <- function(p) { e <- drop(X %*% p); d$binary * e - log1p(exp(e)) }
m <- glm(binary ~ x + z, binomial, d, control = tight); V <- sandwiched(logit, coef(m), small)
check("logit: sandwich, type HC0", V, vcovCL(m, ~ g, type = "HC0"))
f <- feglm(binary ~ x + z, d, binomial(), cluster = ~ g, glm.tol = 1e-12)
check("logit: fixest, whose factor is that of least squares", V * (n - 1) / (n - k), vcov(f))
counts <- function(p) { e <- drop(X %*% p); d$count * e - exp(e) }
m <- glm(count ~ x + z, poisson, d, control = tight)
check("Poisson: sandwich, type HC0", sandwiched(counts, coef(m), small), vcovCL(m, ~ g, type = "HC0"))

probit <- function(p) { e <- drop(X %*% p); pnorm((2 * d$probit - 1) * e, log.p = TRUE) }
m <- glm(probit ~ x + z, binomial("probit"), d, control = tight); V <- sandwiched(probit, coef(m), small)
e <- drop(X %*% coef(m)); q <- 2 * d$probit - 1; s <- q * dnorm(e) / pnorm(q * e)
B <- solve(crossprod(X * sqrt(s * (s + e)))); check("probit: formulas in the notes", small * B %*% crossprod(rowsum(X * s, g)) %*% B, V)
B <- solve(crossprod(X * sqrt(dnorm(e)^2 / pnorm(e) / pnorm(-e))))
check("probit: sandwich, with the expected information", small * B %*% crossprod(rowsum(X * s, g)) %*% B, vcovCL(m, ~ g, type = "HC0"))
cat("     probit: standard errors here against sandwich:", sprintf("%.4f", sqrt(diag(V) / diag(vcovCL(m, ~ g, type = "HC0")))), "\n")

wide <- function(p) dnbinom(d$wide, mu = exp(drop(X %*% p[1:k])), size = exp(-p[k + 1]), log = TRUE)
m <- glm.nb(wide ~ x + z, d, control = tight); p <- optim(c(coef(m), -log(m$theta)), function(q) -sum(wide(q)), method = "BFGS", control = list(reltol = 1e-16))$par
for (i in 1:5) p <- p - solve(hessian(function(q) sum(wide(q)), p), grad(function(q) sum(wide(q)), p))
V <- sandwiched(wide, p, small); a <- exp(p[k + 1]); mu <- exp(drop(X %*% p[1:k])); y <- d$wide
r <- sapply(y, function(c) sum(a * seq_len(c) / (1 + a * seq_len(c))) - if (c) a * c / (1 + a * c) else 0) + log1p(a * mu) / a - (1 + a * y) * mu / (1 + a * mu)
check("NB2: scores in the notes", cbind(X * (y - mu) / (1 + a * mu), r), jacobian(wide, p))
cat("     NB2: standard errors here against sandwich:   ", sprintf("%.4f", sqrt(diag(V)[1:k] / diag(vcovCL(m, ~ g, type = "HC0")))), "\n")
check("the order of the rows does not matter", { o <- sample(n); i <- g; w <- X[o, ] * resid(lm(y ~ x + z, d))[o]; crossprod(rowsum(w, i[o])) },
      crossprod(rowsum(X * resid(lm(y ~ x + z, d)), g)), 1e-10)
cat(failures, "failed\n")
quit(status = failures > 0)
