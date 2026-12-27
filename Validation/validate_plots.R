# Reference numbers from R for the plots of the data. Prints key,value pairs.
# Usage: Rscript validate_plots.R <data folder>
data <- read.csv(file.path(commandArgs(TRUE)[1], "trips.csv"), na.strings = c("", "NA"))
out <- function(key, value) cat(sprintf("%s,%.17g\n", key, value), sep = "")
for (name in c("hours", "minutes", "curvature", "warnings")) {
  x <- data[[name]]; x <- x[!is.na(x)]; key <- function(part) paste0("plots.", name, ".", part)
  q <- quantile(x, c(0.25, 0.5, 0.75), names = FALSE); iqr <- q[3] - q[1]
  out(key("bins"), ceiling(diff(range(x)) / (2 * iqr / length(x)^(1 / 3))))
  edges <- min(x) + (0:12) * (diff(range(x)) / 12); edges[13] <- max(x)
  out(key(paste0("histogram[", 0:11, "]")), tabulate(findInterval(x, edges, rightmost.closed = TRUE), 12))
  h <- bw.nrd0(x); at <- min(x) + diff(range(x)) * (0:6) / 6
  out(key("bandwidth"), h); out(key(paste0("density[", 0:6, "]")), sapply(at, function(a) mean(dnorm(a, x, h))))
  far <- x < q[1] - 1.5 * iqr | x > q[3] + 1.5 * iqr; t <- t.test(x)
  out(key(c("q1", "median", "q3", "low", "high", "outliers", "outlier.sum", "mean", "mean.lower", "mean.upper")),
      c(q, range(x[!far]), sum(far), sum(x[far]), t$estimate, t$conf.int))
  slope <- iqr / diff(qnorm(c(0.25, 0.75))); points <- qqnorm(x, plot.it = FALSE); o <- order(points$x)
  out(key("qq.intercept"), q[1] - slope * qnorm(0.25)); out(key("qq.slope"), slope)
  for (k in c(0, 99, 1000)) { out(key(paste0("qq.x[", k, "]")), points$x[o][k + 1]); out(key(paste0("qq.y[", k, "]")), sort(x)[k + 1]) }
}
for (pair in list(c("curvature", "minutes"), c("hours", "warnings"), c("visibility", "curvature"))) {
  d <- na.omit(data.frame(x = data[[pair[1]]], y = data[[pair[2]]])); key <- function(part) paste0("plots.", pair[1], ".", pair[2], ".", part)
  fit <- lm(y ~ x, d); s <- summary(fit)
  out(key(c("intercept", "slope", "r2", "p", "pearson", "spearman")),
      c(coef(fit), s$r.squared, s$coefficients[2, 4], cor(d$x, d$y), cor(d$x, d$y, method = "spearman")))
  for (at in c(0.5, 2)) {
    line <- predict(fit, data.frame(x = at), interval = "confidence"); label <- sprintf("[%.1f]", at)
    out(key(paste0(c("line", "line.lower", "line.upper"), label)), line)
  }
  l <- lowess(d$x, d$y, f = 2 / 3, iter = 3, delta = 0); first <- !duplicated(l$x); y <- l$y[first]
  out(key("smooth.points"), length(y)); k <- seq(0, length(y) - 1, 20); out(key(paste0("smooth[", k, "]")), y[k + 1])
}
