# Installation

```bash
pip install twoblock
```

Optional extras:

```bash
pip install "twoblock[plots]"   # plotly diagnostic builders (twoblock.plots)
pip install "twoblock[gpu]"     # CuPy backend for twoblock and rtb
```

From source:

```bash
git clone https://github.com/SvenSerneels/twoblock.git
cd twoblock
pip install -e .
```

## Requirements

Python 3.9 or later, with numpy >= 1.22, scipy >= 1.8, scikit-learn >= 1.3
and pandas >= 1.4. The DDC-based cellwise starting values of `crtb` and
`crm` additionally need `robpy` (`pip install robpy`).

## Running the tests

The tests read the data sets in `data/` and are run from the repository
root:

```bash
python -m pytest -m "not gpu"
```

`test_regression_1_0.py` checks that `twoblock`, `rtb` and `crtb` reproduce
the outputs of release 1.0.0 and that no 1.0.0 constructor argument has
moved or changed its default.
