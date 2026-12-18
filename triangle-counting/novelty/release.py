"""Package the paper's LaTeX sources into a ZIP that compiles on its own (main.tex)."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

root = Path(__file__).resolve().parents[1]
paper = root / "novelty/paper"
latex = root / "certified-triangle-counting-latex.zip"
with ZipFile(latex, "w", compression=ZIP_DEFLATED) as archive:
    for source in sorted(paper.iterdir()):
        if source.suffix in {".tex", ".bib", ".cls", ".bst", ".pdf"} or source.name == "LICENSE-acmart.txt":
            archive.write(source, source.name)
with ZipFile(latex) as archive:
    assert archive.testzip() is None
    print(latex.name, len(archive.namelist()), "files")
