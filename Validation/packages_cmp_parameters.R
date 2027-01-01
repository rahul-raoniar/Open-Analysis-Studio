# Compares the app's CMP model with a random parameter for every row with the R package flexCountReg.
#
# flexCountReg has the same distribution with the same mean, but it averages over its own Halton draws and the app over placed draws,
# so small differences are expected. It takes about ten minutes.
# Usage: packages_cmp_parameters.R <data folder> <file of the app's results> [draws]
suppressWarnings(suppressMessages(library(flexCountReg)))
arguments <- commandArgs(trailingOnly = TRUE); a <- read.csv(arguments[2], header = FALSE); app <- setNames(a$V2, a$V1)
draws <- if (length(arguments) > 2) as.numeric(arguments[3]) else 500
D <- read.csv(file.path(arguments[1], "kitchens.csv")); D$helper <- as.numeric(D$helper == "Yes"); D$logdays <- log(D$days)
own <- function(key) { v <- app[paste0("cmp.meals.single.", key)]; stopifnot(!anyNA(v)); unname(v) }
f <- suppressWarnings(countreg_rp(meals ~ helper, rpar_formula = ~ -1 + demand_score, data = D, family = "COM", offset = "logdays", ndraws = draws))
b <- summary(f)$coefficients; if (is.null(b)) b <- cbind(coef(f), sqrt(diag(vcov(f))))
b <- unname(as.matrix(b)[, 1:2]); stopifnot(nrow(b) == 5)
# Its order: constant, helper, mean and standard deviation of demand_score, log nu. The sign of its standard deviation has no meaning.
estimate <- c(b[1:3, 1], abs(b[4, 1]), exp(b[5, 1])); se <- c(b[1:4, 2], exp(b[5, 1]) * b[5, 2])
ours <- c(own("coef[Constant]"), own("coef[helper=Yes]"), own("coef[demand_score]"), own("extra[sd demand_score]"), own("extra[cmpDispersion]"))
error <- c(own("se[Constant]"), own("se[helper=Yes]"), own("se[demand_score]"), own("extra.se[sd demand_score]"), own("extra.se[cmpDispersion]"))
cat(sprintf("log-likelihood: app %.4f, flexCountReg with %g draws %.4f\n", own("loglik"), draws, as.numeric(logLik(f))))
print(data.frame(app = ours, package = estimate, `difference in standard errors` = (ours - estimate) / error, `their standard errors` = se / error, check.names = FALSE,
                 row.names = c("constant", "helper", "demand mean", "demand deviation", "nu")), digits = 4)
