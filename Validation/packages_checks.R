# Compares the test of parallel lines with the package brant. Usage: Rscript packages_checks.R <folder of R packages>
args <- commandArgs(trailingOnly = TRUE); if (length(args)) .libPaths(c(args[1], .libPaths()))
suppressPackageStartupMessages({ library(brant); library(MASS) })
d <- read.csv("data/crashes.csv", check.names = FALSE)
d <- d[complete.cases(d[c("severity", "speed_limit", "aadt", "lighting", "helmet")]), ]
d$severity <- factor(d$severity, c("No injury", "Minor", "Serious", "Fatal"), ordered = TRUE)
d$lighting <- relevel(factor(d$lighting), "Daylight"); d$helmet <- relevel(factor(d$helmet), "No")
d$speed_limit <- d$speed_limit / 100; d$aadt <- d$aadt / 1e4
f <- polr(severity ~ speed_limit + aadt + lighting + helmet, d, Hess = TRUE, control = list(reltol = 1e-14, maxit = 1000))
print(brant(f, by.var = TRUE), digits = 8)
