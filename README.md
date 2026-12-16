# Predicting stem cell responses to transcription factor overexpression from protein and text embeddings

**Calvin Chou and Noah Jaffe · COMS 4762 · Columbia University**

[Read the course report](final_project/report/main.pdf) · [Run the notebook](final_project/validation/outcomes.ipynb)

We predicted the fractions of cells in nine states seven days after transcription factor overexpression. The original joint network missed by 1.83 percentage points per state on 161 held-out genes. The training mean missed by 1.82. In matched development comparisons, a small gain on three less common states mostly disappeared when we withheld families. Kernel regression ranked strong responses much better when relatives could appear in training. A three-character gene-name rule was competitive in that setting.

## Start here

Clone the [repository](https://github.com/calvinchou711/coms4762-tf-atlas) and save `TF_Atlas_Processed_Data.zip` from the [course release](https://github.com/calvinchou711/coms4762-tf-atlas/releases/tag/course-final) in the repository root. Extract it there. The setup downloads five unchanged upstream files from the pinned HopTF revision and verifies their hashes. If you are using the complete local course archive, the data and references are already in place.

Run these commands from the directory containing this README. The examples use Linux and CPython 3.12.

```bash
unzip TF_Atlas_Processed_Data.zip
sha256sum -c SHA256-data.txt
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r final_project/validation/requirements.txt
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0+cpu
python -m pip check
python -m analysis.download_tf_atlas_references
python -m final_project.validation.reproduce
python final_project/report/build.py --check --strict
```

The first check verifies the processed files and recomputes central comparisons. The notebook trains one fold and illustrates the inference. Run the full analysis to refit the development models and compare regenerated files with the supplied results.

```bash
python -m pytest -q -p no:cacheprovider final_project/validation/tests
python -m final_project.validation.reproduce --full
python -m jupyter lab final_project/validation/outcomes.ipynb
```

Once dependencies are available, the numerical replay runs on CPU, offline. The report and notebook are readable without a fresh model run. The historical results are retained as summaries. No new test-set evaluation is part of this package.

## Guides

* [Reproduction and checks](final_project/validation/README.md) describes the analysis and file layout.
* [Data guide](final_project/validation/DATA.md) lists the sources, transformations and units.
* [Evidence guide](final_project/validation/EVIDENCE.md) connects the figures and conclusions to the results.
* [Manuscript](final_project/report/README.md) explains the portable LaTeX source.
