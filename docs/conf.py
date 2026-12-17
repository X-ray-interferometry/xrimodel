"""Sphinx configuration for the xrimodel documentation.

Build from the repository root with ``sphinx-build -W docs docs/_build/html``. Before the
build, the figures are drawn from the pages' code blocks (when any source is newer than
them), and the README becomes the home page.
"""

import re
import shutil
import subprocess
import sys
from pathlib import Path

from xrimodel import __version__

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
FIGURES = DOCS / "figures"
SITE = "https://x-ray-interferometry.github.io/xrimodel/"

project = "xrimodel"
author = "Benjamin Ricketts"
release = __version__
version = ".".join(__version__.split(".")[:2])

extensions = ["myst_parser", "sphinx_copybutton", "sphinx.ext.mathjax"]
myst_enable_extensions = ["colon_fence", "dollarmath"]
myst_heading_anchors = 3
exclude_patterns = ["_build", "figures/*.py"]

html_theme = "sphinx_rtd_theme"
html_theme_options = {"navigation_with_keys": True}
html_title = f"xrimodel {version}"
html_show_sourcelink = False


def _figures_stale():
    pngs = list(FIGURES.glob("*.png"))
    if not pngs:
        return True
    sources = [ROOT / "README.md", *DOCS.glob("*.md"), *FIGURES.glob("*.py"),
               *ROOT.glob("src/xrimodel/**/*.py")]
    return max(p.stat().st_mtime for p in sources) > min(p.stat().st_mtime for p in pngs)


def _write_index():
    """The README, with its links to the site made relative, as the home page."""
    text = (ROOT / "README.md").read_text()
    text = text.replace(SITE + "figures/", "figures/")
    text = re.sub(re.escape(SITE) + r"([\w-]+)\.html", r"\1.md", text)
    text += """
```{toctree}
:hidden:

models
scenes
format
examples
roadmap
```
"""
    index = DOCS / "index.md"
    if not index.exists() or index.read_text() != text:
        index.write_text(text)


def _builder_inited(app):
    _write_index()
    if _figures_stale():
        subprocess.run([sys.executable, str(FIGURES / "make_figures.py")], cwd=ROOT,
                       check=True)


_ALERT = re.compile(r"^> \[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]\n((?:>.*\n?)*)", re.MULTILINE)


def _alerts(app, docname, source):
    """Turn GitHub alerts (> [!WARNING]) into MyST admonitions, so the pages read the same
    on GitHub and on the site."""
    def repl(m):
        body = re.sub(r"^> ?", "", m.group(2), flags=re.MULTILINE)
        return f":::{{{m.group(1).lower()}}}\n{body.rstrip()}\n:::\n"
    source[0] = _ALERT.sub(repl, source[0])


def _copy_figures(app, exception):
    """Serve the figures at figures/<name>.png too, the address the README links to."""
    if exception is None and app.builder.format == "html":
        out = Path(app.outdir) / "figures"
        out.mkdir(exist_ok=True)
        for png in FIGURES.glob("*.png"):
            shutil.copy2(png, out / png.name)


def setup(app):
    app.connect("builder-inited", _builder_inited)
    app.connect("build-finished", _copy_figures)
    app.connect("source-read", _alerts)
