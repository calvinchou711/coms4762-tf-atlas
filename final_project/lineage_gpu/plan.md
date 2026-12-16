# Can the strongest representations predict the mix of fine cell states?

This is an exploratory extension of the COMS 4762 report. The earlier outcome summaries and baseline results were already known when we designed it. The comparison uses development data only. It does not reopen the test sets.

## Question and evaluation

Predict the proportions of the 25 published subgroups among a TF's cluster 6 cells. This conditions on the broad response. A gain would indicate finer resolution within this atlas. It would still leave open whether the groups represent mature lineages.

- Reuse the five archived gene-disjoint rescue folds and their three inner primary folds. A query is excluded from its entire primary training set. Fit the 25 square-root fractions using one vote per eligible TF. A missing profile contributes no target.
- Report all five new methods on all 157 defined rescue profiles. Also show the 39 with at least 20 cluster 6 cells and the 12 meeting the primary hit threshold. These subsets do not influence training or tuning.
- Use mean Bhattacharyya similarity as in Appendix H. Compare on the same genes with the common training profile, tuned family ridge, original three-input KRR and its stronger penalty check. Report paired bootstrap intervals across TFs conditional on the fitted models. There is no test-based selection. The intervals are descriptive, with no adjustment for comparisons across models.
- The same model inputs and predictions are used at every evaluation depth. The worker receives no follow-up outcomes.

## Models

Use the existing ESM-C 6B sequence features, ESM3 structural and functional features and GenePT text features. Standardize each coordinate using the current training cohort and normalize each TF vector to unit length. Use separate quadratic kernels for the three inputs. For multiple-kernel learning (MKL), choose nonnegative view weights in increments of 0.25 summing to one. Apply the quadratic transform to the weighted cosine similarity. Select the ridge penalty from 0.2, 2, 20, 100 and 500. Maximize mean similarity over all inner validation TFs. In a tie prefer the stronger penalty and then the more balanced weights. This is a new fit for the 25-dimensional response. We do not reuse weights learned for enrichment ranking.

The multitask neural network uses the leading 32 training principal components per source, normalized by their training standard deviations. Concatenate the 96 inputs and fit a shared hidden layer of 64 units with GELU and 50% dropout. Learn residuals around the training mean of the square-root profiles. Use full-batch AdamW with learning rate 0.002 and weight decay 0.1. Choose 0, 5, 15, 40 or 100 epochs by the same primary-only validation score, with zero representing the common reference. Average predictions across seeds 483, 484 and 485. The output layer starts at zero. Clip negative outputs, normalize to unit length and square to obtain proportions.

Only the compact downstream fits require this experiment. The large protein encoders remain fixed.

During local preflight, inner validation on primary TFs selected zero epochs in all five outer folds. Before scoring any rescue outcomes for the new models, we added one diagnostic that forces selection among checkpoints trained for at least five epochs. Both versions are reported.
