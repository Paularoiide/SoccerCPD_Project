# Optional independent check. Run from the repository root after Validation.ipynb.
# Pass the extracted gSeg 1.0 R/ directory as the first argument.
folder <- commandArgs(trailingOnly = TRUE)[1]
source(file.path(folder, "NNL.R"))
source(file.path(folder, "gSeg_discrete.R"))
paths <- list.files("outputs/scans", pattern = "[.]txt$", full.names = TRUE)
stopifnot(length(paths) == 16)
for (path in paths) {
    x <- as.matrix(read.table(path))
    states <- unique(x)
    if (ncol(x) == 10) {
        d <- Reduce("+", lapply(1:10, function(j) outer(states[, j], states[, j], "!=")))
    } else {
        d <- as.matrix(dist(states, method = "manhattan"))
    }
    key <- function(rows) apply(rows, 1, paste, collapse = ",")
    ids <- match(key(x), key(states))
    n <- nrow(x)
    invisible(capture.output(fit <- gseg1_discrete(
        n, nnl(d, 1), ids, statistics = "generalized", n0 = .1*n, n1 = .9*n
    )))
    score <- fit$scanZ$generalized$S_a[ceiling(.1*n):floor(.9*n)]
    python <- scan(sub("[.]txt$", ".scores", path), quiet = TRUE)
    error <- max(abs(score - python))
    cat(basename(path), "max error", error, "\n")
    stopifnot(length(score) == length(python), which.max(score) == which.max(python), error < 1e-6)
}
