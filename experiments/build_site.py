"""Build the research pages of the GitHub Pages site from paper/paper.md and results/.

    python experiments/build_site.py            # pages and paper.pdf
    python experiments/build_site.py --no-pdf   # pages only

GitHub Pages serves this repository from its root, so the pages go there next to the
existing landing page: paper.html and brief.html are written from the
templates in site/, and the block between the research markers in index.html is filled
from site/research.template.html. Every number comes from results/key_numbers.json
through the same placeholders the paper uses. The PDF is printed by build_pdf.py with
Edge or Chrome.
"""
from __future__ import annotations

import html
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_paper import (BASE_URL, PAPER_TITLE, REPO_URL, ROOT, fill,  # noqa: E402
                         paper_values)

SITE = ROOT / "site"


def render_paper() -> tuple[str, str]:
    import markdown

    src = (ROOT / "paper" / "paper.md").read_text(encoding="utf-8")
    src = re.sub(r"\A---\n.*?\n---\n", "", src, flags=re.S)
    src = re.sub(r"\A<!--.*?-->\n", "", src, flags=re.S)
    src = src.replace("](../figures/", "](figures/")
    out = markdown.markdown(src, extensions=["tables", "fenced_code", "toc", "sane_lists"])
    abstract = re.search(r"<h2[^>]*>Abstract</h2>\s*<p>(.*?)</p>", out, flags=re.S)
    desc = re.sub(r"<[^>]+>", "", abstract.group(1)) if abstract else ""
    alts = {
        "fig1_case.png": "Two line charts of weekly counts for traffic and outage, with the true expected count, "
                         "the one-week-ahead forecast and its 95% interval",
        "fig2_accuracy.png": "Bar charts of MAE and RMSE relative to the last value, by method and aggregation",
        "fig3_coverage.png": "Dot plots of 80% and 95% interval coverage by method and aggregation",
        "fig4_horizon.png": "Line charts of weekly RMSE and 95% coverage by forecast horizon",
        "fig5_partial.png": "Line charts of forecast bias against the number of days of an unfinished period",
    }

    def figure(m):
        src_, caption = m.group(1), m.group(2)
        name = src_.rsplit("/", 1)[-1]
        alt = html.escape(alts.get(name, caption), quote=True)
        return (f'<figure class="paper-figure"><img src="{src_}" alt="{alt}" loading="lazy">'
                f"<figcaption>{caption}</figcaption></figure>")

    out = re.sub(r'<p><img alt="[^"]*" src="([^"]+)" ?/?></p>\s*<p><em>(Figure [^<]*)</em></p>', figure, out)
    # wide tables scroll sideways on phones; the scroll box must be reachable by keyboard
    count = iter(range(1, 100))
    out = re.sub("<table>", lambda m: (f'<div class="table-scroll" tabindex="0" role="region" '
                                       f'aria-label="Table {next(count)}, scrolls sideways"><table>'), out)
    out = out.replace("</table>", "</table></div>")

    def link(m):
        url = m.group(0).rstrip(".,;)")
        return f'<a href="{url}">{url}</a>' + m.group(0)[len(url):]

    # bare URLs (the references' DOIs, the dashboard address) become links
    out = re.sub(r'(?<![="\'>/])https?://[^\s<"]+', link, out)
    return out, desc


def short_description(text: str, limit: int = 300) -> str:
    """The abstract's opening sentences, up to about `limit` characters, never cut mid-word."""
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    cut = text[:limit]
    end = cut.rfind(". ")
    return cut[:end + 1] if end > 80 else cut[:cut.rfind(" ")].rstrip(",;:") + "…"


def jsonld(values: dict) -> str:
    doc = {
        "@context": "https://schema.org", "@type": "ScholarlyArticle", "@id": f"{BASE_URL}paper.html#paper",
        "name": PAPER_TITLE, "headline": values["short_title"], "url": f"{BASE_URL}paper.html",
        "datePublished": values["date_iso"],
        "author": {"@type": "Person", "@id": "https://aderovick.github.io/portfolio/#victor",
                   "name": "Victor Odhiambo Adero", "sameAs": "https://orcid.org/0009-0004-9707-9954"},
        "inLanguage": "en", "creativeWorkStatus": "Working paper",
        "license": "https://creativecommons.org/licenses/by/4.0/",
        "encoding": {"@type": "MediaObject", "encodingFormat": "application/pdf", "contentUrl": f"{BASE_URL}paper.pdf"},
        "isBasedOn": REPO_URL, "image": f"{BASE_URL}figures/fig2_accuracy.png",
    }
    if values["paper_doi"]:
        doc["identifier"] = {"@type": "PropertyValue", "propertyID": "DOI", "value": values["paper_doi"]}
        doc["sameAs"] = f"https://doi.org/{values['paper_doi']}"
    return json.dumps(doc, indent=2, ensure_ascii=False).replace("</", "<\\/")


def main() -> None:
    values = paper_values()
    doi = values["paper_doi"]
    values["doi_meta"] = f'  <meta name="citation_doi" content="{doi}">\n' if doi else ""
    values["doi_link"] = f'<a href="https://doi.org/{doi}">DOI {doi}</a>' if doi else ""
    values["doi_text"] = f' · <a class="inline-link" href="https://doi.org/{doi}">DOI {doi}</a>' if doi else ""
    values["paper_jsonld"] = jsonld(values)

    # paper.html
    body, desc = render_paper()
    left = re.findall(r"\{\{\w+\}\}", body)
    if left:
        raise SystemExit(f"paper/paper.md still has unfilled placeholders: {sorted(set(left))}")
    page = fill((SITE / "paper.template.html").read_text(encoding="utf-8"),
                dict(values, paper_body=body, paper_description=html.escape(short_description(desc), quote=True)))
    (ROOT / "paper.html").write_text(page, encoding="utf-8", newline="\n")

    # brief.html
    brief = fill((SITE / "brief.template.html").read_text(encoding="utf-8"), values)
    (ROOT / "brief.html").write_text(brief, encoding="utf-8", newline="\n")

    # The pages link to CITATION.bib itself. A lower-case copy would collide with it on
    # case-insensitive disks (Windows, macOS) and 404 on GitHub Pages, which is case-sensitive.

    # the research block of the landing page
    index = (ROOT / "index.html").read_text(encoding="utf-8")
    pattern = re.compile(r"(<!-- research:start -->).*?(<!-- research:end -->)", re.S)
    if not pattern.search(index):
        raise SystemExit("index.html is missing the research markers")
    block = fill((SITE / "research.template.html").read_text(encoding="utf-8"), values)
    index = pattern.sub(lambda m: m.group(1) + "\n" + block + m.group(2), index, count=1)
    (ROOT / "index.html").write_text(index, encoding="utf-8", newline="\n")
    print("paper.html, brief.html and index.html written")

    if "--no-pdf" not in sys.argv:
        from build_pdf import print_pdf

        print("PDF written to", print_pdf(ROOT / "paper.html", ROOT / "paper.pdf"))


if __name__ == "__main__":
    main()
