# Draws placed around each unit (Docs/Maths.md, section 10). Read by validate_random.R and validate_multinomial.R inside their report(), whose
# likelihood and search it replaces. The numbers are built here, bit by bit and digit by digit, from whole-number arithmetic below 2^53.
widerBy <- 1.2; stayShare <- 1 / 4; firstDraws <- 512; bits <- 30
primes <- c(2, 3, 5, 7, 11, 13, 17, 19, 23, 29)
# Joe and Kuo (2008), new-joe-kuo-6.21201, dimensions 2 to 10: degree, polynomial, first direction numbers.
joeKuo <- list(list(1, 0, 1), list(2, 1, c(1, 3)), list(3, 1, c(1, 3, 1)), list(3, 2, c(1, 1, 1)), list(4, 1, c(1, 1, 3, 3)), list(4, 4, c(1, 3, 5, 13)),
               list(5, 2, c(1, 1, 5, 5, 17)), list(5, 4, c(1, 1, 5, 5, 5)), list(5, 7, c(1, 1, 7, 11, 19)))
# Park and Miller (1988); only used to choose the scrambling. Gives a function for whole numbers below n.
chooser <- function(seed, dimension) {
  x <- 1000003 * seed + 7919 * dimension
  below <- function(n) { x <<- (16807 * x) %% 2147483647; floor(x * n / 2147483647) }
  for (i in 1:10) below(1)
  below
}
binary <- function(v) (v %/% 2^((bits - 1):0)) %% 2  # the most significant digit first
sobol <- function(t, dimension, seed) {
  V <- diag(bits)
  if (dimension > 1) {
    a <- joeKuo[[dimension - 1]]; s <- a[[1]]; m <- a[[3]]
    # The recurrence of Bratley and Fox (1988) for the odd numbers m_i.
    for (i in seq_len(bits)[-seq_len(s)]) {
      terms <- c(m[i - s] * 2^s, m[i - s])
      for (k in seq_len(s - 1)) if ((a[[2]] %/% 2^(s - 1 - k)) %% 2 == 1) terms <- c(terms, m[i - k] * 2^k)
      digits <- Reduce(function(x, y) (x + y) %% 2, lapply(terms, binary)); m[i] <- sum(digits * 2^((bits - 1):0))
    }
    V <- sapply(seq_len(bits), function(i) binary(m[i] * 2^(bits - i)))
  }
  below <- chooser(seed, dimension); S <- diag(bits)
  for (r in 2:bits) for (c in seq_len(r - 1)) S[r, c] <- below(2)
  shift <- rev(sapply(seq_len(bits), function(b) below(2)))
  V <- (S %*% V) %% 2; digits <- sapply(seq_len(bits), function(b) (t %/% 2^(b - 1)) %% 2)
  X <- (digits %*% t(V) + rep(shift, each = length(t))) %% 2
  drop(X %*% 2^-(1:bits)) + 2^-(bits + 1)
}
scrambled <- function(t, dimension, seed) {
  p <- primes[dimension]; below <- chooser(seed, dimension); places <- 0; while (p^places < 2^40) places <- places + 1
  value <- 0.5 * p^-places
  for (place in seq_len(places)) {
    digits <- 0:(p - 1); for (i in p:2) { j <- below(i) + 1; digits[c(i, j)] <- digits[c(j, i)] }
    value <- value + digits[t %% p + 1] * p^-place; t <- t %/% p
  }
  value
}
# w = T(v) and its slope.
term <- function(kind, v) switch(kind, uniform = sqrt(3) * (2 * pnorm(v) - 1),
  triangular = sqrt(6) * ifelse(v < 0, sqrt(2 * pnorm(v)) - 1, 1 - sqrt(2 * pnorm(-v))), v)
termSlope <- function(kind, v) switch(kind, uniform = 2 * sqrt(3) * dnorm(v),
  triangular = sqrt(6) * dnorm(v) / sqrt(2 * pnorm(-abs(v))), 0 * v + 1)
numbers <- function(draw, seed, S) lapply(seq_along(random), function(k)
  matrix(qnorm(draw(seq_len(U * S) - 1, k, seed)), U, S, byrow = TRUE))
zAll <- numbers(sobol, 1, R); zFirst <- numbers(scrambled, 77, firstDraws)
# The model's own draws stay for averages over the population.
w <- lapply(all, function(j) if (j %in% random) term(kind[j], zAll[[match(j, random)]]))

# Draws of the mixture and the logarithm of their weights. m is units by coefficients, C a list of lower factors.
moved <- function(z, m, C) {
  K <- length(z); S <- ncol(z[[1]]); stay <- seq_len(round(stayShare * S)); v <- array(0, c(U, S, K)); weight <- matrix(0, U, S)
  for (u in seq_len(U)) {
    own <- matrix(sapply(z, function(a) a[u, ]), S); x <- t(m[u, ] + C[[u]] %*% t(own)); x[stay, ] <- own[stay, ]; v[u, , ] <- x
    near <- -colSums(forwardsolve(C[[u]], t(x) - m[u, ])^2) / 2 - sum(log(diag(C[[u]]))); far <- -rowSums(x^2) / 2
    a <- log(stayShare) + far; b <- log(1 - stayShare) + near; weight[u, ] <- far - pmax(a, b) - log1p(exp(-abs(a - b)))
  }
  list(v = v, weight = weight)
}
at <- list()
place <- function(p, columns, random) {
  K <- length(random); P <- split(p, columns, random); L <- P$G[random, random, drop = FALSE]
  mean <- sapply(random, function(j) if (j %in% used(columns)) coefficientOf(P, j) else 0); model <- rowsOf(P, columns, random)
  parts <- function(v) {  # v is units by draws by coefficients
    T <- lapply(seq_len(K), function(a) term(kind[random[a]], matrix(v[, , a], U)))
    lapply(seq_len(K), function(a) { total <- mean[a]; for (b in seq_len(a)) if (L[a, b] != 0) total <- total + L[a, b] * T[[b]]
      if (isLog[random[a]]) sign[random[a]] * exp(total) else total })
  }
  one <- function(v) array(v, c(U, 1, K))
  height <- function(v) drop(model$value(parts(one(v)))) - rowSums(v^2) / 2
  curve <- function(v) {
    part <- matrix(sapply(parts(one(v)), drop), U); d <- model$derivatives(part)
    slopes <- matrix(sapply(seq_len(K), function(a) termSlope(kind[random[a]], v[, a])), U)
    lapply(seq_len(U), function(u) { D <- L %*% diag(slopes[u, ], K) * ifelse(isLog[random], part[u, ], 1)
      list(g = drop(crossprod(D, d$G[u, ])) - v[u, ], H = diag(K) + crossprod(D, matrix(d$H[u, , ], K) %*% D)) })
  }
  v <- matrix(0, U, K); now <- height(v); moving <- rep(TRUE, U)
  for (turn in 1:100) {
    step <- t(matrix(sapply(curve(v), function(a) solve(a$H, a$g)), K)); share <- as.numeric(moving)
    for (halving in 1:30) { new <- height(v + share * step); worse <- moving & !(!is.na(new) & new >= now - 1e-12); if (!any(worse)) break; share[worse] <- share[worse] / 2 }
    share[worse] <- 0; v <- v + share * step; now <- ifelse(share > 0, new, now)
    moving <- moving & share * apply(abs(step), 1, max) >= 1e-10; if (!any(moving)) break
  }
  m <- v; C <- lapply(curve(v), function(a) t(chol(widerBy^2 * chol2inv(chol(a$H)))))
  for (turn in 1:2) {
    a <- moved(zFirst[match(random, get("random", envir = here2))], m, C); g <- model$value(parts(a$v)) + a$weight
    share <- exp(g - apply(g, 1, max)); share <- share / rowSums(share)
    for (u in seq_len(U)) {
      x <- matrix(a$v[u, , ], ncol = K); s <- share[u, ]; middle <- colSums(s * x); off <- sweep(x, 2, middle); count <- 1 / sum(s^2); trust <- count / (count + 2 * K)
      C[[u]] <- t(chol(trust * widerBy^2 * crossprod(off, s * off) + (1 - trust) * tcrossprod(C[[u]]))); m[u, ] <- trust * middle + (1 - trust) * m[u, ]
    }
  }
  a <- moved(zAll[match(random, get("random", envir = here2))], m, C); mine <- vector("list", length(all))
  for (k in seq_len(K)) mine[[random[k]]] <- term(kind[random[k]], matrix(a$v[, , k], U))
  at[[keyOf(p, columns, random)]] <<- list(w = mine, weight = a$weight)
}
here2 <- environment()  # of report(), whose `random` holds all random coefficients
keyOf <- function(p, columns, random) paste(c(columns, "|", random, "|", length(p)), collapse = " ")
plainLikelihood <- likelihood; plainFit <- fit
likelihood <- function(p, columns, random, ...) {
  if (!length(random)) return(plainLikelihood(p, columns, random, ...))
  own <- w; mine <- at[[keyOf(p, columns, random)]]; w <<- mine$w; logWeight <<- mine$weight
  on.exit({ w <<- own; logWeight <<- 0 })
  plainLikelihood(p, columns, random, ...)
}
# Where to start: the full model without what is missing here.
beginning <- function(columns, random, free) {
  everything <- get("random", envir = here2); top <- known[[paste(c("placed", all, "|", everything, if (!allFree) "tied"), collapse = " ")]]; plain <- plainFit(columns, integer(0))$par
  k <- length(used(columns)); entries <- entriesOf(random, free); diagonal <- entries[, 1] == entries[, 2]; per <- if (isDuration && q) exp(-plain[k + 1]) / scaleOf else 1
  if (is.null(top)) {
    spread <- numeric(nrow(entries)); spread[diagonal] <- log(0.5 * ifelse(isLog[random], 1, size[random] * per))
    if (!free) { apart <- fit(columns, random, TRUE)$par; spread[diagonal] <- apart[-seq_len(k + q)]; return(c(apart[seq_len(k + q)], spread)) }
    for (j in random[isLog[random]]) { i <- match(j, used(columns)); b <- plain[i] * sign[j]; plain[i] <- log(if (b > 0) b else 0.1 * size[j]) }
    return(c(plain, spread))
  }
  P <- split(top$par, all, everything); S <- tcrossprod(P$G)[random, random, drop = FALSE]
  head <- vapply(used(columns), function(j) as.numeric(if (isLog[j] && !(j %in% random)) plain[match(j, used(columns))] else coefficientOf(P, j)), 0)
  L <- if (free) diag(sqrt(diag(S)), length(random)) else t(chol(S)); v <- L[cbind(match(entries[, 1], random), match(entries[, 2], random))]
  v[diagonal] <- log(v[diagonal]); c(head, if (q) top$par[length(used(all)) + seq_len(q)], v)
}
allFree <- !isCorrelated || sum(random %in% tied) < 2
fit <- function(columns, random, free = !isCorrelated || sum(random %in% tied) < 2) {
  if (!length(random)) return(plainFit(columns, random))
  key <- paste(c("placed", columns, "|", random, if (!free) "tied"), collapse = " "); if (!is.null(known[[key]])) return(known[[key]])
  p <- beginning(columns, random, free); k <- length(used(columns)); entries <- entriesOf(random, free)
  s <- c(ifelse(used(columns) %in% random & isLog[used(columns)], 0.2, 0.1 * size[used(columns)]), rep(0.1, q),
         ifelse(entries[, 1] == entries[, 2], 0.2, 0.2 * ifelse(isLog[entries[, 1]], 1, size[entries[, 1]])))
  last <- -Inf
  for (turn in 1:60) {
    place(p, columns, random); kept <- NULL; start <- p
    look <- function(u) { if (is.null(kept) || any(kept$u != u)) kept <<- c(list(u = u), suppressWarnings(likelihood(start + u * s, columns, random))); kept }
    end <- optim(0 * p, function(u) { v <- -look(u)$value; if (is.finite(v)) v else 1e10 }, function(u) -look(u)$gradient * s, method = "BFGS", control = list(reltol = 1e-9, maxit = 25))
    p <- start + end$par * s; if (end$convergence == 0 && abs(-end$value - last) < 0.05) break; last <- -end$value
  }
  # A spread is lost if the likelihood is no lower without it. The model is then the one in which that coefficient is fixed.
  if (free) for (a in seq_along(random)) if (likelihood(replace(p, k + q + a, -40), columns, random)$value >= -end$value - 1e-6)
    return(known[[key]] <<- list(value = fit(columns, random[-a])$value))
  rough <- function(step) { H <- sapply(seq_along(p), function(j) (likelihood(p + unit(p, j, step[j]), columns, random)$gradient -
    likelihood(p - unit(p, j, step[j]), columns, random)$gradient) / (2 * step[j])); solve(-(H + t(H)) / 2) }
  # As new places can push the estimates back and forth, the steps are those of Broyden (1965), in standard errors.
  place(p, columns, random); V <- rough(0.01 * s); V <- rough(0.01 * sqrt(diag(V))); se <- sqrt(diag(V))
  moveAt <- function(p) { place(p, columns, random); drop(V %*% likelihood(p, columns, random)$gradient) / se }
  move <- moveAt(p); J <- diag(-1, length(p))  # J approximates the derivatives of `move`
  for (turn in 1:100) {
    if (max(abs(move)) < 1e-9) break
    d <- -solve(J, move); d <- d / max(1, abs(d)); p <- p + d * se; new <- moveAt(p)
    J <- J + tcrossprod(new - move - drop(J %*% d), d) / sum(d^2); move <- new
  }
  now <- likelihood(p, columns, random); stopifnot(max(abs(move)) < 1e-8, max(abs(now$gradient * se)) < 1e-7)
  known[[key]] <<- list(par = p, value = now$value)
}
