# Sphinx configuration for the twoblock documentation.
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

with open(os.path.join(ROOT, "src", "twoblock", "__init__.py")) as f:
    release = re.search(r'__version__\s*=\s*"([^"]+)"', f.read()).group(1)
version = release

project = "twoblock"
author = "Sven Serneels"
copyright = "2025-2026, Sven Serneels"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
    "myst_nb",
]

# Notebooks live in examples/; copy them into the source tree at build time
# so there is a single copy in the repository. They are rendered with their
# stored outputs and never executed.
NOTEBOOKS = [
    "coskew_example.ipynb",
    "simulation_tbtree.ipynb",
    "energy_efficiency_example_tbtree.ipynb",
    "gas_turbine_example_tbtree.ipynb",
    "cookie_example.ipynb",
    "gas_turbine_example.ipynb",
    "simulation_rtb.ipynb",
    "gas_turbine_example_crtb.ipynb",
    "liver_toxicity_example_crtb.ipynb",
    "simulation_crtb.ipynb",
    "crm_simulation.ipynb",
]
_nb_dir = os.path.join(HERE, "examples")
os.makedirs(_nb_dir, exist_ok=True)
for _nb in NOTEBOOKS:
    shutil.copy2(os.path.join(ROOT, "examples", _nb), _nb_dir)

nb_execution_mode = "off"
nb_merge_streams = True
myst_enable_extensions = ["dollarmath", "amsmath", "colon_fence"]
myst_heading_anchors = 3

autodoc_default_options = {
    "members": True,
    "inherited-members": False,
    "show-inheritance": False,
}
autodoc_member_order = "bysource"
autodoc_mock_imports = ["cupy", "robpy"]
napoleon_numpy_docstring = True
napoleon_google_docstring = False
napoleon_use_rtype = False

templates_path = ["_templates"]
exclude_patterns = ["_build", "**.ipynb_checkpoints"]
suppress_warnings = ["mystnb.unknown_mime_type", "myst.header"]

html_theme = "furo"
html_title = f"twoblock {release}"
html_static_path = ["_static"]
