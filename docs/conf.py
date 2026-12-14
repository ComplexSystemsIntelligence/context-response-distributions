"""Sphinx configuration of the ctxdist documentation."""
import os
import sys
from datetime import date

sys.path.insert(0, os.path.abspath("../src"))

import ctxdist  # noqa: E402

project = "ctxdist"
author = "János Abonyi, Barna Nagy, Zoltán Süle"
copyright = f"{date.today().year}, {author}"
release = ctxdist.__version__
version = release

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "numpydoc",
    "sphinx_gallery.gen_gallery",
    "sphinx_copybutton",
    "sphinx_design",
    "myst_parser",
]
templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
source_suffix = {".rst": "restructuredtext", ".md": "markdown"}

autosummary_generate = True
autodoc_default_options = {"members": True, "show-inheritance": False}
autodoc_typehints = "none"
numpydoc_show_class_members = False
numpydoc_validation_checks = set()

sphinx_gallery_conf = {
    "examples_dirs": "../examples",
    "gallery_dirs": "auto_examples",
    "filename_pattern": r"/plot_",
    "within_subsection_order": "FileNameSortKey",
    "download_all_examples": False,
    "remove_config_comments": True,
    "image_scrapers": ("matplotlib",),
    "capture_repr": ("_repr_html_", "__repr__"),
    "reference_url": {"ctxdist": None},
    "backreferences_dir": os.path.join("api", "generated"),
    "doc_module": ("ctxdist",),
    "inspect_global_variables": False,
    "first_notebook_cell": "%pip install -q git+https://github.com/ComplexSystemsIntelligence/context-response-distributions",
    "default_thumb_file": os.path.join(os.path.dirname(__file__), "_static", "logo.png"),
    "matplotlib_animations": False,
}
from sphinx_gallery.sorting import ExplicitOrder  # noqa: E402

sphinx_gallery_conf["subsection_order"] = ExplicitOrder(
    ["../examples/01_method", "../examples/02_results", "../examples/03_robustness"])

html_theme = "pydata_sphinx_theme"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_js_files = ["new-tab.js"]
html_logo = "_static/logo.png"
html_favicon = "_static/favicon.png"
html_title = "ctxdist"
html_theme_options = {
    "github_url": "https://github.com/ComplexSystemsIntelligence/context-response-distributions",
    "logo": {"text": "ctxdist"},
    "external_links": [
        {"name": "Complex Systems Intelligence", "url": "https://complexsystemsintelligence.github.io/"},
    ],
    "navbar_end": ["theme-switcher", "navbar-icon-links"],
    "show_toc_level": 2,
    "navigation_with_keys": False,
    "secondary_sidebar_items": ["page-toc", "sourcelink"],
    "footer_start": ["copyright"],
    "footer_end": ["sphinx-version"],
}
html_context = {"github_user": "ComplexSystemsIntelligence", "github_repo": "context-response-distributions",
                "github_version": "main", "doc_path": "docs"}
