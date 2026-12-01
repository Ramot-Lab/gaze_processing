# Phase B, Section 5: linear vs GAM (Noam, 2026-11-29). Called by phase_b_gam.py.
# Args: input csv (participant, group, Motor, Memory, Processing, T_item_ms, score), output dir, seed.
# Models (Wood 2017; thin-plate regression splines, REML smoothing):
#   a  T_item ~ Motor + Memory + Processing + GROUP                      (linear)
#   b  T_item ~ s(Motor) + s(Memory) + s(Processing) + GROUP             (GAM)
#   c  S      ~ Motor + Memory + Processing + GROUP                      (linear)
#   d  S      ~ s(Motor) + s(Memory) + s(Processing) + GROUP             (GAM, added check)
# 10-fold CV repeated 20 times, the same folds for every model; CV-RMSE and CV-R2
# (1 - SSE/SST over the pooled out-of-fold predictions of one repeat).
suppressMessages(library(mgcv))
args <- commandArgs(trailingOnly = TRUE)
d <- read.csv(args[1]); out <- args[2]; seed <- as.integer(args[3])
d$MS <- as.numeric(d$group == "MS")
f <- list(
  a = T_item_ms ~ Motor + Memory + Processing + MS,
  b = T_item_ms ~ s(Motor, bs = "tp") + s(Memory, bs = "tp") + s(Processing, bs = "tp") + MS,
  c = score ~ Motor + Memory + Processing + MS,
  d = score ~ s(Motor, bs = "tp") + s(Memory, bs = "tp") + s(Processing, bs = "tp") + MS)
fit <- function(m, data) if (m %in% c("a", "c")) lm(f[[m]], data = data) else gam(f[[m]], data = data, method = "REML")
yv <- c(a = "T_item_ms", b = "T_item_ms", c = "score", d = "score")
set.seed(seed)
rows <- list()
for (r in 1:20) {
  folds <- sample(rep(1:10, length.out = nrow(d)))
  for (m in names(f)) {
    pred <- rep(NA, nrow(d))
    for (k in 1:10) {
      tr <- d[folds != k, ]; te <- d[folds == k, ]
      pred[folds == k] <- predict(fit(m, tr), newdata = te)
    }
    y <- d[[yv[m]]]
    rows[[length(rows) + 1]] <- data.frame(repeat_ = r, model = m, outcome = yv[m],
      rmse = sqrt(mean((y - pred)^2)), r2 = 1 - sum((y - pred)^2) / sum((y - mean(y))^2))
  }
}
write.csv(do.call(rbind, rows), file.path(out, "s5_cv_results.csv"), row.names = FALSE)
# full-sample fits: edf, smooth tests, partial effects
st <- list(); pe <- list(); lin <- list()
for (m in c("b", "d")) {
  g <- fit(m, d); s <- summary(g)$s.table
  st[[m]] <- data.frame(model = m, outcome = yv[m], term = rownames(s), edf = s[, "edf"], ref_df = s[, "Ref.df"],
                        F = s[, "F"], p = s[, "p-value"], dev_expl = summary(g)$dev.expl, r2_adj = summary(g)$r.sq)
  for (ax in c("Motor", "Memory", "Processing")) {
    grid <- data.frame(Motor = 0, Memory = 0, Processing = 0, MS = 0)[rep(1, 100), ]
    grid[[ax]] <- seq(quantile(d[[ax]], .02), quantile(d[[ax]], .98), length.out = 100)
    tp <- predict(g, newdata = grid, type = "terms", se.fit = TRUE)
    col <- paste0("s(", ax, ")")
    pe[[length(pe) + 1]] <- data.frame(model = m, outcome = yv[m], axis = ax, x = grid[[ax]],
                                       fit = tp$fit[, col], se = tp$se.fit[, col])
  }
}
for (m in c("a", "c")) {
  l <- fit(m, d); cf <- summary(l)$coefficients; ci <- confint(l)
  lin[[m]] <- data.frame(model = m, outcome = yv[m], term = rownames(cf), b = cf[, 1], se = cf[, 2],
                         ci_low = ci[, 1], ci_high = ci[, 2], p = cf[, 4], r2 = summary(l)$r.squared)
}
write.csv(do.call(rbind, st), file.path(out, "s5_gam_smooth_terms.csv"), row.names = FALSE)
write.csv(do.call(rbind, pe), file.path(out, "s5_partial_effects.csv"), row.names = FALSE)
write.csv(do.call(rbind, lin), file.path(out, "s5_linear_coefficients.csv"), row.names = FALSE)
cat("done\n")
