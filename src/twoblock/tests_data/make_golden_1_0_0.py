"""
Regenerate golden_1_0_0.npz. Run ONCE, from the repository root, in a
virtual environment holding the released twoblock 1.0.0 from PyPI (not
the working tree):

    python -m venv /tmp/tb100 && /tmp/tb100/bin/pip install twoblock==1.0.0
    /tmp/tb100/bin/python -I src/twoblock/tests_data/make_golden_1_0_0.py
"""
import importlib.util
import os

import numpy as np
import twoblock

assert twoblock.__version__ == "1.0.0", twoblock.__version__
assert "site-packages" in twoblock.__file__, twoblock.__file__

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "golden_cases", os.path.join(HERE, "golden_cases.py"))
gc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gc)

data = gc.load_data("./data")
arrays = {}
for case_id, est_name, ds, kwargs in gc.CASES:
    for key, val in gc.run_case(twoblock, est_name, data[ds], kwargs).items():
        arrays[f"{case_id}::{key}"] = val
    print("recorded", case_id)
np.savez_compressed(os.path.join(HERE, "golden_1_0_0.npz"), **arrays)
