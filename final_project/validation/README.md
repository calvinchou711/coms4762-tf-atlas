# Reproducing the TF Atlas study

Start with [outcomes.ipynb](outcomes.ipynb). It trains the original two-input network on one of the new development folds, checks the probabilities and recreates comparisons from predictions for all folds. To inspect a result without running models, see the [evidence guide](EVIDENCE.md). For input records, file formats, accessions and units see [DATA.md](DATA.md).

## Environment

Use the project root, the directory that contains `final_project`, `data` and `results`. The tested platform was Linux x86-64, CPU, CPython 3.12.15. Package pins are in [requirements.txt](requirements.txt). This [Linux environment inventory](environment-linux.txt) also records the transitive and optional talk dependencies used during the independent installation. Install the CPU wheel separately.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r final_project/validation/requirements.txt
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0+cpu
python -m pip check
python -m final_project.validation.reproduce
```

Use ordinary Python. Some historical downstream files deliberately reject optimized mode so that roster checks cannot be disabled. No GPU, external account or network access is needed after installation.

## Levels of verification

1. **Saved results.** The default command checks [data.sha256](data.sha256) and the recorded plans. It validates development and quarantine identifiers, split roles and tuning choices. It recalculates all nine-state mean errors, paired differences and central average precisions, checks historical aggregates and reproduces the selection table. It performs no cloud operations.
2. **Notebook.** Run `python -m jupyter lab final_project/validation/outcomes.ipynb` from this environment and choose Run All. No model files are written. The saved notebook includes figures and outputs for reading without execution.
3. **Full CPU replay.** The command below refits the small development models, rechecks archived predictions and compares every regenerated table. It also reconstructs 320 inner scores and 60 matched fits from the kernel comparison and checks the [fine profiles](../lineage_gpu/README.md). Use a new output directory for `--keep`, or omit that option to use temporary storage. The replay includes 1,680 main distribution fits and 3,528 additional fits across 12 pairs of partitions. Some queries recur, so there are 98 distinct sets of training, validation and query roles in the sensitivity analysis.

```bash
python -m final_project.validation.reproduce --full --keep reproduced
python final_project/report/build.py --check
```

The verifier first compares file bytes. For tables with different byte encodings it compares labels and values at relative tolerance 10⁻⁹ and absolute tolerance 10⁻¹⁰. Other checks use the tolerances in the corresponding scripts. Hardware and math libraries can affect neural training. If a comparison fails, keep the logs, check the environment and examine the first discrepancy before interpreting subsequent figures. The A100, laptop and CPU forced-network values differ and are checked separately.

4. **Tests.** The portable archive includes tests for disjoint roles, sensitivity to changes in query data, degenerate estimates, matching, probability conservation, kernel choices and distance calculations.

```bash
python -m pytest -q -p no:cacheprovider \
    final_project/validation/tests/test_development.py \
    final_project/validation/tests/test_protocols.py \
    final_project/validation/tests/test_sensitivity.py
```

## Running a single comparison

The modules default to a directory named `reproduced` in your working directory. They will not overwrite an existing result. Use the same fresh directory as input for the next three steps. The modality comparison also reads the ranking table.

```bash
python -m final_project.validation.distribution --output fresh
python -m final_project.validation.effects --input fresh --output fresh
python -m final_project.validation.bridge --input fresh --output fresh
python -m final_project.validation.modalities --input fresh --output fresh
python -m final_project.validation.allocation --output fresh
```

[reproduce.py](reproduce.py) gives the complete order. The [main plan](PLAN.md), [additional controls](CONTROLS.md), [matched ranking plan](RANKING_PLAN.md), [rescue and exchange plan](TRANSFER_PLAN.md), [partition sensitivity](ALLOCATION_PLAN.md) and [label checks](LABEL_CHECKS.md) record when and why these comparisons were chosen. Earlier results were known. Reporting every setting and keeping the historical outcomes closed reduce opportunities for selective reporting. None of these choices is a prospective registration.

## What is supplied as evidence

The projected counts, fixed embeddings, historical development predictions, selected-model coefficients and validation cell representations are inputs. The compact package does not retrain foundation models, reconstruct every historic search, retrain the large expression models or evaluate a holdout. The earlier test results enter as summaries. The course copy contains no test-scoring controller.

The larger working tree adds source archives, other tests, development-only projection tools and local provider receipts. Only there does `--workspace` add the 377 original artifact checks, signed fold replay, original selected fit and projection comparison. The compact copy checks the hashes of six source audit files. The workspace source audit rebuilds five from the original downloads. The [catalog comparison](DATA.md#checking-the-product-catalog) rebuilds the sixth from the two original workbooks. These optional controls are separate from the portable workflow.
