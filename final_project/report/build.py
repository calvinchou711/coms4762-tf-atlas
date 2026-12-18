"""Build the standalone course manuscript from editable sections, tables and figure data.

This is a local build. It neither uploads files nor changes any remote project.
Keep links null until the correct code and data are accessible to readers.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from urllib.parse import urlsplit

if __package__:
    from . import graphics
else:
    import graphics

HERE = Path(__file__).resolve().parent
SECONDARY = HERE.parent / "rebuilt_paper/manuscript"
SOURCES = json.loads((HERE / "sources.json").read_text(encoding="utf-8"))
LABEL = r"\{([A-Za-z0-9_,]+)\}"
LINKS = {
    "code": r"https://(?:github\.com/[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+/?|colab\.research\.google\.com/(?:drive/[A-Za-z0-9_-]+|github/[\w./-]+\.ipynb))",
    "processed_data": (
        r"https://(?:drive\.google\.com/drive/folders/[a-zA-Z0-9_-]{10,}"
        r"|github\.com/[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+/releases/tag/[a-zA-Z0-9_.-]+)/?"
    ),
}


def availability(path=HERE / "links.json", strict=False):
    cfg = json.loads(path.read_text())
    if not isinstance(cfg, dict) or set(cfg) != set(LINKS):
        raise ValueError("Expected both code and processed_data fields")
    for key, pattern in LINKS.items():
        val = cfg[key]
        if val is not None and (not isinstance(val, str) or not re.fullmatch(pattern, val) or ".." in urlsplit(val).path
                                or re.search(r"placeholder|example|your[_-]", val, re.I)):
            raise ValueError(f"Use the canonical public {key} URL without a query string")
    if not all(cfg.values()):
        if strict:
            raise ValueError("Course links pending. No accessible project code and data URLs supplied.")
        return (r"\textbf{Code and data.} The local copy includes the analysis notebooks, processed "
                r"tables and checks for each figure. Public code and data links are pending.")
    return (r"\textbf{Code and data.} The \href{" + cfg["code"] + r"}{code and notebooks} reproduce the "
            r"analysis from the \href{" + cfg["processed_data"] + r"}{processed data and source manifest}.")


def tex(s):
    # Use TeX ligatures for punctuation missing in the portable Times font.
    s = s.replace("–", "--").replace("—", "---")
    return re.sub(r"([&%$#_])", r"\\\1", s.strip())


def citation_keys(source):
    keys = []
    for match in re.findall(r"\\cite(?:p|t)?" + LABEL, source):
        keys.extend(match.split(","))
    return list(dict.fromkeys(keys))


def bibliography(source, pagebreak=0):
    keys = citation_keys(source)
    if pagebreak:
        # The course report keeps the reference numbers in sources.json order.
        keys.sort(key=list(SOURCES).index)
    if len(keys) < 3:
        raise ValueError("Require at least three sources in this report")
    items = [r"\begingroup\small\raggedright", r"\begin{thebibliography}{99}"]
    for i, key in enumerate(keys):
        if i == pagebreak and i:
            items += [r"\clearpage", r"{\large\bfseries References, continued\par}\smallskip"]
        r = SOURCES[key]
        venue = r"\emph{" + tex(r["venue"]) + "}"
        if r["volume"]:
            venue += r" \textbf{" + str(r["volume"]) + "}"
        if r["pages"]:
            venue += ", " + r["pages"].replace("-", "--")
        if r["venue"].startswith("bioRxiv"):
            venue += " " + r["doi"]
        name = tex(r["short_authors"])
        if not name.endswith("."):
            name += "."
        items.append(r"\bibitem{" + key + "} " + name + r" \href{" + r["url"] + "}{" +
                     tex(r["title"]) + "}. " + venue + " (" + str(r["year"]) + ").")
    return "\n".join(items + [r"\end{thebibliography}", r"\endgroup"])


def bibtex(source):
    out = []
    for key in citation_keys(source):
        r = SOURCES[key]
        kind = ("inproceedings" if key in {"perturbode", "haviv"} else
                "article" if r["volume"] or key == "miller" else "misc")
        authors = " and ".join(tex(a) if key not in ("uniprot", "go", "esmc", "encode")
                              else "{" + tex(a) + "}" for a in r["authors"])
        fields = dict(author=authors, title="{" + tex(r["title"]) + "}", year=str(r["year"]))
        fields[dict(article="journal", inproceedings="booktitle", misc="howpublished")[kind]] = tex(r["venue"])
        fields.update(volume=r["volume"], pages=r["pages"].replace("-", "--"), doi=r["doi"], url=r["url"])
        text = ",\n".join("  " + k + " = {" + str(v) + "}" for k, v in fields.items() if v)
        out.append("@" + kind + "{" + key + ",\n" + text + "\n}")
    return "\n\n".join(out)


def render():
    """Create the sections in order. Inline figures and references for one-file builds."""
    sections = HERE / "sections"
    header = (sections / "preamble.tex").read_text().rstrip()
    body = "\n\n\\clearpage\n".join(p.read_text().strip() for p in sorted(sections.glob("[1-7]-*.tex")))
    appendix = "\n\\clearpage\n".join(p.read_text().strip() for p in sorted(sections.glob("[A-Z]-*.tex")))
    art = dict(graphics.all_figures())
    values = dict(graphics.tables())
    for key, value in values.items():
        appendix = appendix.replace(f"@@{key}@@", value)
        body = body.replace(f"@@{key}@@", value)
    return header, "\n\n".join(art.values()), body, appendix


def write(path, contents, check=False):
    contents = contents.rstrip() + "\n"
    if check:
        if not path.is_file() or path.read_text() != contents:
            raise ValueError(f"Stale or missing {path.name}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents, encoding="utf-8")


def generate(dest=HERE, config=HERE / "links.json", strict=False, check=False):
    header, art, body, appendix = render()
    availability_line = availability(config, strict)
    body = body.replace("@@availability@@", availability_line)
    assembled = "\n\n".join([header, art, "% Manuscript text", r"\begin{document}", body, r"\clearpage",
                             bibliography(body + "\n" + appendix, pagebreak=18), r"\clearpage",
                             r"\appendix", appendix, r"\end{document}"])
    if "@@" in assembled:
        raise ValueError("Unresolved table or text field")
    write(dest / "availability.tex", availability_line, check)
    write(dest / "portable_figures.tex", art, check)
    write(dest / "references.bib", bibtex(assembled), check)
    write(dest / "main.tex", assembled, check)
    print(f"Course report has {len(citation_keys(assembled))} cited works and "
          f"{assembled.count(chr(92) + 'reportfig{')} figures")


def supplement(dest=SECONDARY, config=HERE / "links.json", strict=False, check=False):
    # Read in LaTeX order, including nested sections, so numbering follows
    # the first citation. Never traverse arbitrary relative file paths.
    def section(name, ancestors=()):
        if name in {"references", "availability"}:
            return ""
        if not re.fullmatch("[a-z]+", name) or name in ancestors:
            raise ValueError("Unexpected or recursive manuscript section")
        content = (dest / (name + ".tex")).read_text()
        return re.sub(r"\\input\{([^}]+)\}", lambda m: section(m[1], (*ancestors,name)), content)
    text = section("main")
    write(dest / "availability.tex", availability(config, strict), check)
    write(dest / "references.tex", bibliography(text), check)
    write(dest / "references.bib", bibtex(text), check)


def compile_tex(dest, log_path=None):
    binary = os.environ.get("TECTONIC_BIN") or os.environ.get("TECTONIC") or shutil.which("tectonic")
    if not binary:
        raise RuntimeError("Install Tectonic or set TECTONIC_BIN")
    with tempfile.TemporaryDirectory(prefix="tf-atlas-tex-") as tmp:
        work = Path(tmp)
        cmd = [str(Path(binary).resolve() if Path(binary).is_file() else binary),
               "--keep-logs", "--outdir", str(work), "main.tex"]
        proc = subprocess.run(cmd, cwd=dest, capture_output=True, text=True)
        output = proc.stdout + proc.stderr
        if (work / "main.log").is_file():
            log = (work / "main.log").read_text(errors="replace")
            if log_path:
                Path(log_path).write_text(log)
            if re.search(r"Overfull \\[hv]box|Citation .+ undefined|Missing character|undefined references", log):
                print(output)
                raise ValueError("Typesetting warning. See the build log.")
        if proc.returncode:
            raise RuntimeError(output)
        print(output.strip())
        shutil.copyfile(work / "main.pdf", dest / "main.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path)
    parser.add_argument("--links", type=Path, default=HERE / "links.json")
    parser.add_argument("--strict", action="store_true", help="Reject missing course links")
    parser.add_argument("--supplement", action="store_true")
    parser.add_argument("--check", action="store_true", help="Check generated text without writing")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--log", type=Path)
    args = parser.parse_args()
    if args.check and args.compile:
        parser.error("Choose a read-only check or a build")
    target = (args.dest or (SECONDARY if args.supplement else HERE)).resolve()
    (supplement if args.supplement else generate)(target, args.links, args.strict, args.check)
    if args.compile:
        compile_tex(target, args.log)
