# Course manuscript

Read [main.pdf](main.pdf). The seven-page body contains seven vector figures. The two pages of references and ten short appendices follow it. [main.tex](main.tex) is self-contained, including the graphics and bibliography. Compiling this file alone requires no Python code, plots, style files supplied by the authors or BibTeX pass. Use a current XeLaTeX distribution or Tectonic. With XeLaTeX, repeat the build until references resolve.

## Editable sources

[sections](sections/) contains one numbered body file per page and lettered appendices. [graphics.py](graphics.py) reads checked analysis tables and generates the figures and selected tables. The titles and author lists in [sources.json](sources.json) supply the inline bibliography and [references.bib](references.bib). [build.py](build.py) assembles these parts. Editing only the assembled file loses the edit on the next build.

From the extracted project root, after installing the [analysis environment](../validation/README.md), check the local data and manuscript without writing.

```bash
python -m final_project.validation.reproduce
python final_project/report/build.py --check
```

To rebuild into a separate directory, use the command below. The original comparison used Tectonic 0.17.0. The first Tectonic run on a new machine can need network access for its standard TeX resources. Set `TECTONIC_BIN` to the executable or put it on the path.

```bash
python final_project/report/build.py --dest rebuilt-report --compile --log rebuilt-report.log
```

The compiled PDF can differ in creation metadata across builds. Compare text, figures, layout, citations and hyperlinks. For a single-file Overleaf import, the ZIP contains only `main.tex`. Choose XeLaTeX.

## Availability

[links.json](links.json) specifies the public code repository and the course Google Drive folder. Rebuild with `--strict` to require both links. Download the data with a Columbia LionMail account or from the public release without signing in. Follow the repository instructions to set up and replay the analysis. [Google Drive](https://drive.google.com/drive/folders/1UnawwANZa6mWLC0h3Hg3xG5p1V_rO9dE) · [Public release](https://github.com/calvinchou711/coms4762-tf-atlas/releases/tag/course-final) · [Repository](https://github.com/calvinchou711/coms4762-tf-atlas)
