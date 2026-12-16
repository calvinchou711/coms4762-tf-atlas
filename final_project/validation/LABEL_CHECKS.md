# Scope of the final sensitivity checks, 16 December 2026

These are exploratory diagnostics prompted by the review. The original choice, the results in the earlier plans and the per-family exchange results are already known. The three checks below use only the existing development cohorts and controls. No new predictor or cutoff will be chosen for release.

## Does a shared multiple-testing correction affect training?

The archived binary rescue label uses a joint correction across 258 genes. Compute the three raw one-sided Fisher probabilities independently for each development gene from counts. Compare with the historical implementation on the same development rows. Recompute the Benjamini–Hochberg adjustment on each development panel and within each of the earlier outer and inner training sets. Keep the twofold corrected odds rule and 0.05 adjusted cutoff. Count changed cluster 6 indicators against the original development indicators. If the labels differ, repeat the nested comparison in TRANSFER_PLAN.md with the correction confined to the corresponding training set each time. Score only the two development panels using the historical endpoint and also the corresponding panel-only definition. For a pilot, check the first outer fold of each design. No calls for other genes may be made.

## At similar depths, does a model still order hits before nonhits?

Use the same 163 rescue development genes and their historical cluster 6 indicator. Within each query fold compare each hit with nonhits scored by the same model fit. Compare all eligible nonhits, then nonhits within a factor of two and within a factor of 1.25 in rescue cell depth (larger depth divided by smaller depth). Give ties half credit, average within hit and then across hits. Include the four primary predictors, the four rescue-only procedures in the transfer plan and a check using cell depth itself. Depth is measured after a screen and is ineligible as a predictive feature. Report pair, hit and family counts and repeat on the common set of hits that have at least one match under the tightest restriction. Pair concordance addresses a different question from average precision.

## How many families determine the exchange result?

For every model, assignment and cluster, use the differences between retaining and omitting training relatives from the existing family summaries. Enumerate both signs for every contributing family, including those with zero differences. Count means at least as extreme in absolute value as the observed mean. Report the positive, zero and negative counts and the range of effects leaving out one family. A sign enumeration is a symmetry check. Swapping the two fits was never randomized, families share training observations and the scores are fixed. The counts provide no independent replication or unconditional test.
