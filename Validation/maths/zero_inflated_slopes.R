# Numerical checks of section 15 of Docs/Maths.md: zero-inflated counts with random slopes. Needs numDeriv.
library(numDeriv)
passed <- failed <- 0
check <- function(name, a, b, tolerance = 1e-6) {
  error <- max(abs(a - b) / pmax(1, abs(b))); good <- is.finite(error) && error < tolerance
  if (good) passed <<- passed + 1 else failed <<- failed + 1
  cat(if (good) "ok  " else "FAIL", name, format(error, digits = 2), "\n")
}
set.seed(15)
J <- 6; group <- rep(1:J, c(1, 3, 5, 6, 4, 5)); n <- length(group)
X <- cbind(1, rnorm(n), rep(0:1, length.out = n)); Z <- cbind(1, X[, 2], rnorm(n)); off <- 0.2 * runif(n)
y <- rpois(n, 3) * (runif(n) > 0.4); softplus <- function(x) ifelse(x > 0, x + log1p(exp(-x)), log1p(exp(x)))

# Entries of the lower triangular matrices in the order of (44), with the logarithm on the diagonal.
places <- function(k, correlated) { p <- do.call(rbind, lapply(seq_len(k), function(i) cbind(i, seq_len(i)))); if (correlated) p else p[p[, 1] == p[, 2], , drop = FALSE] }
build <- function(p, at, k) { G <- matrix(0, k, k); for (i in seq_len(NROW(at))) G[at[i, 1], at[i, 2]] <- if (at[i, 1] == at[i, 2]) exp(p[i]) else p[i]; G }
rule <- local({ h <- 0.25; seq(-7.5, 7.5, h) })

model <- function(cs, zs, nb, correlated = TRUE) {
  U <- X[, cs, drop = FALSE]; W <- Z[, zs, drop = FALSE]; dc <- length(cs); dz <- length(zs); d <- dc + dz
  pc <- if (dc) places(dc, correlated); pz <- if (dz) places(dz, correlated); nc <- NROW(pc); nz <- NROW(pz); q <- as.integer(nb)
  V <- as.matrix(expand.grid(rep(list(rule), d))); lw <- -rowSums(V^2) / 2; keep <- lw > -28; V <- V[keep, , drop = FALSE]; lw <- lw[keep] - d / 2 * log(2 * pi) + d * log(0.25)
  open <- function(p) list(b = p[1:3], g = p[4:6], r = if (nb) p[7], C = build(p[6 + q + seq_len(nc)], pc, dc), Z = build(p[6 + q + nc + seq_len(nz)], pz, dz))
  rows <- function(p) {
    o <- open(p); eta <- drop(X %*% o$b) + off; zeta <- drop(Z %*% o$g)
    eta <- outer(eta, rep(1, nrow(V))) + (if (dc) U %*% o$C %*% t(V[, 1:dc, drop = FALSE]) else 0)
    zeta <- outer(zeta, rep(1, nrow(V))) + (if (dz) W %*% o$Z %*% t(V[, dc + 1:dz, drop = FALSE]) else 0)
    mu <- exp(eta); a <- if (nb) exp(o$r) else 0
    cc <- if (nb) matrix(dnbinom(y, size = 1 / a, mu = mu, log = TRUE), n) else matrix(dpois(y, mu, log = TRUE), n)
    zero <- y == 0; l <- cc - softplus(zeta); l[zero, ] <- (pmax(zeta, cc) + log1p(exp(-abs(zeta - cc))) - softplus(zeta))[zero, ]
    list(o = o, eta = eta, zeta = zeta, mu = mu, a = a, c = cc, l = l)
  }
  value <- function(p) { G <- sweep(rowsum(rows(p)$l, group), 2, lw, `+`); top <- apply(G, 1, max); sum(top + log(rowSums(exp(G - top)))) }
  both <- function(p) {  # (151) and (152) with the vectors of section 15
    R <- rows(p); G <- sweep(rowsum(R$l, group), 2, lw, `+`); P <- exp(G - apply(G, 1, max)); P <- P / rowSums(P)
    mu <- R$mu; a <- R$a; share <- plogis(R$zeta); r <- plogis(R$zeta - R$c) * (y == 0); Q <- 1 - r; k <- length(p); s <- 1 / a
    c1 <- (y - mu) / (1 + a * mu); c2 <- -mu * (1 + a * y) / (1 + a * mu)^2
    if (nb) {
      f <- function(v) digamma(y + v) - digamma(v); cr <- -s * (f(s) - log1p(a * mu)) + (y - mu) / (1 + a * mu)
      c1r <- -a * mu * (y - mu) / (1 + a * mu)^2
      crr <- s * (f(s) - log1p(a * mu)) + s^2 * (trigamma(y + s) - trigamma(s)) + mu / (1 + a * mu) - a * mu * (y - mu) / (1 + a * mu)^2
    } else cr <- c1r <- crr <- 0 * mu
    l1 <- Q * c1; l2 <- r - share; l3 <- Q * cr
    l11 <- Q * c2 + r * Q * c1^2; l12 <- -r * Q * c1; l13 <- Q * c1r + r * Q * c1 * cr; l22 <- r * Q - share * (1 - share); l23 <- -r * Q * cr; l33 <- Q * crr + r * Q * cr^2
    gradient <- numeric(k); H <- matrix(0, k, k)
    for (j in 1:J) {
      own <- which(group == j); S <- matrix(0, nrow(V), k); h <- matrix(0, k, k)
      for (i in own) {
        w1 <- w2 <- w3 <- matrix(0, nrow(V), k); w1[, 1:3] <- rep(X[i, ], each = nrow(V)); w2[, 4:6] <- rep(Z[i, ], each = nrow(V)); if (nb) w3[, 7] <- 1
        for (e in seq_len(nc)) w1[, 6 + q + e] <- U[i, pc[e, 1]] * V[, pc[e, 2]] * (if (pc[e, 1] == pc[e, 2]) R$o$C[pc[e, 1], pc[e, 1]] else 1)
        for (e in seq_len(nz)) w2[, 6 + q + nc + e] <- W[i, pz[e, 1]] * V[, dc + pz[e, 2]] * (if (pz[e, 1] == pz[e, 2]) R$o$Z[pz[e, 1], pz[e, 1]] else 1)
        S <- S + l1[i, ] * w1 + l2[i, ] * w2 + l3[i, ] * w3; w <- P[j, ]
        cross <- function(A, B, l) crossprod(A, (w * l) * B)
        h <- h + cross(w1, w1, l11[i, ]) + cross(w2, w2, l22[i, ]) + cross(w3, w3, l33[i, ])
        for (m in list(cross(w1, w2, l12[i, ]), cross(w1, w3, l13[i, ]), cross(w2, w3, l23[i, ]))) h <- h + m + t(m)
      }
      diagonal <- 6 + q + c(if (nc) which(pc[, 1] == pc[, 2]), if (nz) nc + which(pz[, 1] == pz[, 2]))
      m <- colSums(P[j, ] * S); for (e in diagonal) h[e, e] <- h[e, e] + m[e]
      gradient <- gradient + m; H <- H + h + crossprod(S, P[j, ] * S) - tcrossprod(m)
    }
    list(gradient = gradient, H = H)
  }
  list(value = value, both = both, open = open, pc = pc, pz = pz, U = U, W = W, k = 6 + q + nc + nz, q = q, nc = nc, nz = nz, dc = dc, dz = dz, cs = cs, zs = zs)
}
point <- function(m) c(0.7, 0.3, -0.2, -0.6, 0.4, 0.3, if (m$q) -0.5, 0.35 * sin(1:(m$nc + m$nz) * 1.7) - 0.4)
cases <- list("slope of the count" = list(1:2, integer(), FALSE), "the same, negative binomial" = list(1:2, integer(), TRUE), "slope of the zeros" = list(integer(), 1:2, FALSE),
              "slope of the zeros, negative binomial" = list(integer(), 1:2, TRUE), "one slope alone in each part" = list(2, 3, TRUE), "independent, count" = list(1:2, integer(), FALSE, FALSE))
for (name in names(cases)) {
  m <- do.call(model, cases[[name]]); p <- point(m); a <- m$both(p)
  check(paste("(151), (152) gradient,", name), a$gradient, grad(m$value, p))
  check(paste("(152) Hessian,", name), a$H, jacobian(function(p) m$both(p)$gradient, p), 1e-5)
}
rule <- seq(-7, 7, 0.5)
model3 <- function(...) { m <- model(...); m }
# Three effects on a coarser grid: the grid is part of the function, so the derivatives must still agree.
for (name in c("slope of the count, intercept of the zeros", "intercept of the count, slope of the zeros")) {
  m <- if (startsWith(name, "slope")) model3(1:2, 1, FALSE) else model3(1, c(1, 3), TRUE)
  p <- point(m); a <- m$both(p)
  check(paste("(151), (152) gradient,", name), a$gradient, grad(m$value, p)); check(paste("(152) Hessian,", name), a$H, jacobian(function(p) m$both(p)$gradient, p), 1e-5)
}

# (173): the slope of log L at Gamma = 0. A small sigma^2 = t changes log L by t T / 2.
rule <- seq(-7.5, 7.5, 0.25)
b <- c(0.7, 0.3, -0.2, -0.6, 0.4, 0.3); eta <- drop(X %*% b[1:3]) + off; zeta <- drop(Z %*% b[4:6]); mu <- exp(eta); share <- plogis(zeta); r <- plogis(zeta + mu) * (y == 0); Q <- 1 - r
l1 <- Q * (y - mu); l11 <- -Q * mu + r * Q * (y - mu)^2; l2 <- r - share; l22 <- r * Q - share * (1 - share)
spread <- function(l, k, U) crossprod(rowsum(l * U, group)) + crossprod(U, k * U)
Tc <- spread(l1, l11, X[, 1:2]); Tz <- spread(l2, l22, Z[, 1:2])
base <- sum((ifelse(y == 0, log(share + (1 - share) * exp(-mu)), log1p(-share) + dpois(y, mu, log = TRUE))))
S <- matrix(c(1, 0.5, 0.5, 2), 2)
for (part in 1:2) {
  m <- if (part == 1) model(1:2, integer(), FALSE) else model(integer(), 1:2, FALSE); T <- if (part == 1) Tc else Tz
  f <- function(t) { G <- t(chol(S * t)); (m$value(c(b, log(G[1, 1]), G[2, 1], log(G[2, 2]))) - base) / t }
  check(paste("(173) the slope at zero,", c("count part", "extra-zero part")[part]), 2 * f(1e-5) - f(2e-5), sum(S * T) / 2, 1e-5)
}

# (174) to (177). M and its derivatives by numerical integration.
M <- function(z, s, order = 0) {
  F <- list(function(x) plogis(x), function(x) { p <- plogis(x); p * (1 - p) }, function(x) { p <- plogis(x); p * (1 - p) * (1 - 2 * p) },
            function(x) { p <- plogis(x); f <- p * (1 - p); f * (1 - 6 * f) }, function(x) { p <- plogis(x); f <- p * (1 - p); f * (1 - 2 * p) * (1 - 12 * f) })[[order + 1]]
  h <- 0.05; v <- seq(-9, 9, h); sapply(seq_along(z), function(i) sum(F(z[i] + s[i] * v) * dnorm(v)) * h) }
m <- model(1:2, 1:2, TRUE); p <- c(0.7, 0.3, -0.2, -0.6, 0.4, 0.3, -0.5, -0.3, 0.25, -0.6, 0.1, -0.35, -0.2)  # variable 2 is in both parts, with a random slope in both
parts <- function(p, X, Z) { o <- m$open(p); U <- X[, 1:2, drop = FALSE]; W <- Z[, 1:2, drop = FALSE]
  list(o = o, U = U, W = W, pp = U %*% o$C, qq = W %*% o$Z, eta = drop(X %*% o$b), zeta = drop(Z %*% o$g), sc = sqrt(rowSums((U %*% o$C)^2)), sz = sqrt(rowSums((W %*% o$Z)^2))) }
mean.count <- function(p, X, Z) { a <- parts(p, X, Z); (1 - M(a$zeta, a$sz)) * exp(a$eta + a$sc^2 / 2) }
x <- X[4, , drop = FALSE]; z <- Z[4, , drop = FALSE]; z[2] <- x[2]
simulated <- local({ o <- m$open(p); h <- 0.1; v <- as.matrix(expand.grid(seq(-8, 8, h), seq(-8, 8, h))); w <- exp(-rowSums(v^2) / 2) / (2 * pi) * h^2
  sum(w * exp(sum(x * o$b) + v %*% t(x[, 1:2, drop = FALSE] %*% o$C))) * sum(w * plogis(-(sum(z * o$g) + v %*% t(z[, 1:2, drop = FALSE] %*% o$Z)))) })
check("(174) the average of the product", mean.count(p, x, z), simulated, 1e-8)
a <- parts(p, x, z); E <- exp(a$eta + a$sc^2 / 2); D <- lapply(0:4, function(k) M(a$zeta, a$sz, k)); at <- m$pc
factor <- function(G) apply(at, 1, function(e) if (e[1] == e[2]) G[e[1], e[1]] else 1)
fc <- factor(a$o$C); fz <- factor(a$o$Z)
check("(175) the derivatives of log m", c(x, -D[[2]] / (1 - D[[1]]) * z, 0, fc * a$U[at[, 1]] * a$pp[at[, 2]], -D[[3]] / (1 - D[[1]]) * fz * a$W[at[, 1]] * a$qq[at[, 2]]),
      grad(function(p) log(mean.count(p, x, z)), p), 1e-7)
k <- 2; one <- function(t) { x[k] <- x[k] + t; z[k] <- z[k] + t; mean.count(p, x, z) }
effect <- function(p) { a <- parts(p, x, z); E <- exp(a$eta + a$sc^2 / 2); B <- a$o$b[k] + sum(a$o$C[k, ] * a$pp); kz <- sum(a$o$Z[k, ] * a$qq)
  E * ((1 - M(a$zeta, a$sz)) * B - M(a$zeta, a$sz, 1) * a$o$g[k] - M(a$zeta, a$sz, 2) * kz) }
check("(176) the marginal effect of a variable in four places", effect(p), grad(one, 0), 1e-7)
B <- a$o$b[k] + sum(a$o$C[k, ] * a$pp); kz <- sum(a$o$Z[k, ] * a$qq); g <- a$o$g[k]; A <- effect(p); own <- (1:3) == k; row <- at[, 1] == k
check("(177) its derivatives", c(A * x + own * E * (1 - D[[1]]), -E * (D[[2]] * B + D[[3]] * g + D[[4]] * kz) * z - own * E * D[[2]], 0,
  fc * (A * a$U[at[, 1]] * a$pp[at[, 2]] + E * (1 - D[[1]]) * (row * a$pp[at[, 2]] + a$o$C[k, at[, 2]] * a$U[at[, 1]])),
  -fz * E * ((D[[3]] * B + D[[4]] * g + D[[5]] * kz) * a$W[at[, 1]] * a$qq[at[, 2]] + D[[3]] * (row * a$qq[at[, 2]] + a$o$Z[k, at[, 2]] * a$W[at[, 1]]))), grad(effect, p), 1e-7)
cat(passed, "ok,", failed, "failed\n"); if (failed) quit(status = 1)
