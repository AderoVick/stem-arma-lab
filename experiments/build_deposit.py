"""Prepare the Zenodo deposit: metadata in deposit/zenodo.json and the paper bundle zip.

Nothing is uploaded. The author uploads deposit/stem-arma-lab-paper.zip (or its
contents) from the Zenodo account and pastes the metadata. When Zenodo assigns a
DOI, set "paperDoi" in project.json and rebuild the paper and site.

Run after build_paper.py and build_site.py:

    python experiments/build_deposit.py
"""
from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEPOSIT = ROOT / "deposit"
ZIP_NAME = "stem-arma-lab-paper.zip"

# Files and folders that make up the paper bundle: the rendered paper, its source,
# the code that produced every number, the saved results and the synthetic data.
BUNDLE = [
    "paper.pdf", "paper.html", "brief.html", "figures",
    "paper/paper.template.md", "paper/paper.md",
    "experiments", "src", "scripts/generate_sample_data.py", "tests",
    "results", "data/sample_text.csv",
    "README.md", "LICENSE", "CITATION.cff", "CITATION.bib",
    "requirements.txt", "requirements-research.txt", "pyproject.toml",
]
SKIP_PARTS = {"__pycache__", "work", ".pytest_cache"}


def abstract_text(md: str) -> str:
    m = re.search(r"^## Abstract\s*\n+(.+?)\n\n", md, re.S | re.M)
    if not m:
        raise SystemExit("could not find the abstract in paper/paper.md")
    text = m.group(1).strip()
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)  # links -> link text
    return re.sub(r"[*_]", "", text)


def keywords(md: str) -> list[str]:
    m = re.search(r"^\*\*Keywords\*\*\s*·\s*(.+)$", md, re.M)
    if not m:
        raise SystemExit("could not find the keywords in paper/paper.md")
    return [k.strip() for k in m.group(1).split(",") if k.strip()]


def metadata() -> dict:
    md = (ROOT / "paper" / "paper.md").read_text(encoding="utf-8")
    title = re.search(r'^title:\s*"(.+)"\s*$', md, re.M).group(1)
    date = re.search(r"^date-released:\s*(\d{4}-\d{2}-\d{2})\s*$",
                     (ROOT / "CITATION.cff").read_text(encoding="utf-8"), re.M).group(1)
    version = re.search(r'^version\s*=\s*"([^"]+)"', (ROOT / "pyproject.toml").read_text(encoding="utf-8"),
                        re.M).group(1)
    base = "https://aderovick.github.io/stem-arma-lab/"
    return {
        "metadata": {
            "title": title,
            "publication_date": date,
            "resource_type": {"id": "publication-preprint"},
            "creators": [{
                "person_or_org": {
                    "type": "personal",
                    "given_name": "Victor Odhiambo",
                    "family_name": "Adero",
                    "identifiers": [{"scheme": "orcid", "identifier": "0009-0004-9707-9954"}],
                },
            }],
            "description": abstract_text(md),
            "rights": [{"id": "cc-by-4.0"}],
            "languages": [{"id": "eng"}],
            "subjects": [{"subject": k} for k in keywords(md)],
            "version": version,
            "related_identifiers": [
                {"identifier": "https://github.com/AderoVick/stem-arma-lab", "scheme": "url",
                 "relation_type": {"id": "issupplementedby"}, "resource_type": {"id": "software"}},
                {"identifier": base + "paper.html", "scheme": "url",
                 "relation_type": {"id": "isidenticalto"}, "resource_type": {"id": "publication-preprint"}},
            ],
            "notes": ("Includes the paper (PDF and HTML), a two-page brief, the source of the paper, "
                      "the experiment code, the saved results and the synthetic data. Code: MIT licence. "
                      "Paper, figures, data and results: CC BY 4.0."),
        },
        "access": {"record": "public", "files": "public"},
        "files": {"enabled": True},
    }


def bundle_files() -> list[Path]:
    out: list[Path] = []
    for entry in BUNDLE:
        path = ROOT / entry
        if not path.exists():
            raise SystemExit(f"missing from the bundle: {entry}")
        if path.is_dir():
            out += sorted(p for p in path.rglob("*")
                          if p.is_file() and not SKIP_PARTS & set(p.relative_to(ROOT).parts))
        else:
            out.append(path)
    return out


def main() -> None:
    DEPOSIT.mkdir(exist_ok=True)
    meta = metadata()
    (DEPOSIT / "zenodo.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
                                         encoding="utf-8", newline="\n")
    files = bundle_files()
    target = DEPOSIT / ZIP_NAME
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for path in files:
            z.write(path, "stem-arma-lab-paper/" + path.relative_to(ROOT).as_posix())
    size = target.stat().st_size / 1e6
    print(f"deposit/zenodo.json written; {target.name}: {len(files)} files, {size:.1f} MB")


if __name__ == "__main__":
    main()
