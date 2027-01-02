# The equations for counts before and after, written separately from the Python checks. Run: Rscript before_after_counts.R
suppressWarnings(suppressPackageStartupMessages({ library(MASS); library(numDeriv) }))
check <- function(name, a, b, tol) { ok <- max(abs(a / b - 1)) <= tol; cat(if (ok) "ok  " else "FAIL", name, "\n"); stopifnot(ok) }
set.seed(7)

# Comparison group: without the corrections the ratio is that of a Poisson model with group, period and their product.
K <- 84; L <- 61; M <- 240; N <- 262
d <- data.frame(y = c(K, L, M, N), treated = c(1, 1, 0, 0), after = c(0, 1, 0, 1))
g <- glm(y ~ treated * after, poisson, d, control = glm.control(epsilon = 1e-14))
check("the ratio without corrections is that of the Poisson model", L * M / (K * N), exp(coef(g)[[4]]), 1e-9)
check("and its log has the same error", sqrt(1 / K + 1 / L + 1 / M + 1 / N), sqrt(vcov(g)[4, 4]), 1e-6)
h <- function(z) log(z[1] * z[2] / (z[3] * z[4])); J <- grad(h, c(L, M, K, N))
check("the relative variance by the delta method", 1 / K + 1 / L + 1 / M + 1 / N, sum(J^2 * c(L, M, K, N)), 1e-8)

# Empirical Bayes with a reference model from glm.nb.
n <- 300; x <- rnorm(n); u <- rgamma(n, 2, 2); site <- rep(1:n, each = 2); after <- rep(0:1, n)
y <- rpois(2 * n, u[site] * exp(1 + .5 * x[site] + .1 * after))
fit <- glm.nb(y ~ x[site] + after, control = glm.control(epsilon = 1e-12, maxit = 100)); b <- coef(fit); a <- 1 / fit$theta
tx <- rnorm(25, .5); tk <- rpois(25, 6)
total <- function(q) { P <- exp(q[1] + q[2] * tx); A <- P * exp(q[3]); r <- 1 / q[4]; sum(A * (r + tk) / (r + P)) }
P <- exp(b[1] + b[2] * tx); A <- P * exp(b[3]); w <- 1 / (1 + a * P); E <- w * P + (1 - w) * tk; pi <- E * A / P
check("the expected number as gamma-Poisson mean", sum(pi), total(c(b, a)), 1e-12)
by <- c(sum(pi * w), sum(pi * tx * w), sum(pi), sum(A * (tk - P) * w^2))
check("its derivatives by the coefficients and alpha", by, grad(total, c(b, a)), 1e-7)
v <- sapply(1:25, function(i) { r <- 1 / a; integrate(function(s) (s * A[i] - pi[i])^2 * dgamma(s, r + tk[i], r + P[i]), 0, Inf, rel.tol = 1e-10)$value })
check("the variance of each site", v, (A / P)^2 * (1 - w) * E, 1e-6)
