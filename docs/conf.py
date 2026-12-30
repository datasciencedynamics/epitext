# Sphinx configuration for epitext
import os
import shutil
import sys

sys.path.insert(0, os.path.abspath("../src"))

import epitext  # noqa: E402

project = "epitext"
author = "Leonid Shpaner"
copyright = "2026, Leon Shpaner"
release = epitext.__version__
version = release

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
    "myst_nb",
]

# The quickstart lives in ../notebooks (committed without outputs). It is copied
# into the docs tree and executed by myst-nb at build time, so the published
# page shows outputs. walkthrough.ipynb is not included: it needs private data.
_NB_SRC = os.path.abspath("../notebooks")
_NB_DST = os.path.abspath("_notebooks")
os.makedirs(_NB_DST, exist_ok=True)
for _nb in ["00_quickstart.ipynb"]:
    shutil.copy2(os.path.join(_NB_SRC, _nb), os.path.join(_NB_DST, _nb))

# The notebook is written to run from notebooks/ and reads ../tests/fixtures.
# Executed from docs/_notebooks/ that resolves to docs/, so link it through.
_link = os.path.abspath("tests")
if not os.path.lexists(_link):
    os.symlink(os.path.abspath("../tests"), _link)

nb_execution_mode = "force"
nb_execution_timeout = 900
nb_execution_raise_on_error = True
nb_merge_streams = True

napoleon_numpy_docstring = True
napoleon_google_docstring = False
autodoc_member_order = "bysource"

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "jupyter_execute", "tests"]

html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_show_sourcelink = False
html_copy_source = False
html_title = f"epitext {release}"
# The logo sits at the top of the sidebar on a white panel (see custom.css),
# so it keeps its own colours; the project name is hidden behind it.
html_logo = "_static/epitext_logo.svg"
html_theme_options = {
    "navigation_depth": 3,
    "collapse_navigation": False,
    "logo_only": True,
}

# copy buttons skip prompts and output markers
copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True

rst_epilog = f"""
.. |version_str| replace:: {release}
"""
