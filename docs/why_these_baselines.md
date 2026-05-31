# Why these baselines?

I used simple baselines because they make the comparison easy to inspect.

Ridge regression gives a regularized linear baseline for many correlated predictors. Random forest regression gives a nonlinear comparison without moving directly to a more opaque architecture. The SNP-trait and transcript-trait scans are not full association studies; they are small checks that make it easier to compare model-ranked features with univariate signals.

The population-holdout split is included because random splits can be optimistic when samples are related.
