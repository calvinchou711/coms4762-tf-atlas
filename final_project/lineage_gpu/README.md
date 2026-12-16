# Predicting the composition of cluster 6

Among 157 transcription factors (TFs) with a measured rescue profile, family ridge scored 0.61145 mean similarity. The best of the additional fixed representations, GenePT, scored 0.61079. The paired gene interval for the difference was −0.00198 to 0.00064. With stronger regularization the earlier three-input kernel model scored 0.61146. These differences give little reason to favor the richer features.

[Study plan](plan.md) · [Device comparison](device_comparison.csv) · [CPU checks](cpu_receipts.json) · [Course report, Appendix H](../report/main.pdf)

## What the profiles measure

A profile gives the fractions of a gene’s cluster 6 cells assigned to the 25 finer groups in the published atlas. Similarity is the dot product of the square roots of two probability vectors. It ranges from zero for disjoint profiles to one for identical profiles. Getting the total fraction entering cluster 6 right can still leave this composition wrong.

We fit the square roots of the 25 fractions on primary development TFs. The query gene was excluded from training and tuning. Relatives could be present. Six of 163 rescue genes had no cells in cluster 6, so they were predicted but unscorable. Neither of the two smaller subsets determined hyperparameters. The two screens share the atlas clustering.

The inputs are fixed ESM-C 6B sequence features, ESM3 structural and functional features, and GenePT text features. An inner primary split chooses the kernel and regularization or the number of training epochs. We clip predicted coordinates at zero, divide by their Euclidean length and square the result. A wholly nonpositive prediction falls back to equal probabilities. That guard left all stored CPU predictions unchanged.

## Which device produced each number?

| Fit on the 157 measurable queries | Original A100 | Laptop GPU preflight | CPU replay |
| --- | ---: | ---: | ---: |
| Common profile | 0.60929 | 0.60929 | 0.60929 |
| Neural model with zero epochs allowed | 0.60929 | 0.60929 | 0.60929 |
| Neural model requiring training | 0.60685 | 0.60685 | 0.60735 |

All five folds selected zero epochs when allowed and five when training was mandatory. The original Vertex AI Spot A100 run and the laptop GPU preflight differed by at most 1.09 × 10⁻⁸ in mean similarity across the reported subsets and methods. The CPU difference for the forced network reached 0.00337 on the 12 strong responders. The substantive conclusion is unchanged. Every selected kernel mean matched across CPU and A100 to within 10⁻¹². The runs share data and provide numerical checks.

[train_dec13.py](train_dec13.py) preserves the exact original worker for the two GPU fits. [train.py](train.py) includes the fallback. The same CPU prediction digest was obtained from both scripts under PyTorch 2.9.1 and 2.15.0. The historical `local` folder is the laptop GPU run. The CPU comparison is separate.

## Offline replay

Use the [analysis environment](../validation/README.md) from the project root and a new directory.

```bash
python -m final_project.lineage_gpu.replay fine-state-replay
```

[prepare.py](prepare.py) checks the original rosters and packs only primary measurements. [features.py](features.py) verifies the processed feature digests, using the included copy of the native features when the original cache is absent. [verify.py](verify.py) re-solves 20 selected kernels with NumPy and SciPy, checks the training decisions and aligns outputs by name. [summarize.py](summarize.py) scores the fitted profiles and resamples TFs in pairs. The command writes the input, a CPU fit and a device comparison under the new directory.

The full workspace also supports `--provider` for checking the original local runtime and completion receipts. It makes no network calls. The portable replay requires no cloud credentials or graphics processor. No launcher is needed.
