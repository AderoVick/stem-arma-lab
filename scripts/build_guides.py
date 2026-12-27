"""Rebuild the three bookmarked GitHub Pages guides without enabling Jekyll.

Run python scripts/build_guides.py after editing the corresponding Markdown.
The markdown package is included in requirements-research.txt.
"""
from html import escape
from pathlib import Path

from markdown import markdown

ROOT = Path(__file__).resolve().parents[1]
GUIDES = {"DEPLOYMENT": "Deployment", "CHANGELOG": "Changelog", "UPGRADE_SUMMARY": "Version 2"}


def render(name):
    source = (ROOT / f"{name}.md").read_text(encoding="utf-8")
    title = escape(source.splitlines()[0].removeprefix("# "))
    content = markdown(source, extensions=["fenced_code", "tables", "toc"])
    links = " ".join(f'<a href="{key}.html">{label}</a>' for key, label in GUIDES.items() if key != name)
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{title} | TextPulse Forecast Lab</title>
  <link rel="canonical" href="https://aderovick.github.io/stem-arma-lab/{name}.html">
  <link rel="icon" href="assets/favicon.svg" type="image/svg+xml">
  <link rel="stylesheet" href="assets/paper.css">
  <style>
    main {{ max-width:var(--max); margin:2rem auto 5rem; padding:0 1.2rem; overflow-wrap:anywhere }}
    pre {{ padding:1rem; background:var(--chip); border-radius:.4rem; white-space:pre-wrap }}
    .guide-links {{ border-top:1px solid var(--line); margin-top:2rem; padding-top:1rem; display:flex; gap:1rem; flex-wrap:wrap }}
  </style>
</head>
<body>
<nav class="top" aria-label="Site"><div class="wide">
  <a href="./">TextPulse Forecast Lab</a>
  <div class="links"><a href="./#explorer">Explorer</a><a href="paper.html">Paper</a></div>
</div></nav>
<main>
{content}
<nav class="guide-links" aria-label="Related guides">{links}</nav>
</main>
</body>
</html>
"""


if __name__ == "__main__":
    for guide in GUIDES:
        (ROOT / f"{guide}.html").write_text(render(guide), encoding="utf-8", newline="\n")
