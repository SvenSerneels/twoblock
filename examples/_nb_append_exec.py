"""Append new cells to an existing notebook and execute only what's needed.

Builds a temporary notebook from (selected existing setup cells) + (new
cells), executes it with nbclient in the examples/ directory, then copies
the new cells — now with outputs — into the real notebook. Existing cells
and their stored outputs are left untouched.

Usage from a driver script:
    from _nb_append_exec import append_and_execute
    append_and_execute("simulation_tbtree.ipynb", setup_idx=[1, 3, 7],
                       new_cells=[("markdown", "## ..."), ("code", "...")])
"""
import copy
import json

import nbformat as nbf
from nbclient import NotebookClient


def append_and_execute(path, setup_idx, new_cells, timeout=3600):
    nb = nbf.read(path, as_version=4)

    tmp = copy.deepcopy(nb)
    tmp.cells = [copy.deepcopy(nb.cells[i]) for i in setup_idx]
    n_setup = len(tmp.cells)
    for kind, src in new_cells:
        if kind == "markdown":
            tmp.cells.append(nbf.v4.new_markdown_cell(src))
        else:
            tmp.cells.append(nbf.v4.new_code_cell(src))

    client = NotebookClient(tmp, timeout=timeout,
                            resources={"metadata": {"path": "."}})
    client.execute()

    executed_new = tmp.cells[n_setup:]
    # Renumber execution counts to continue after the last stored count so
    # the appended section reads as a continuation of the original run.
    last = max((c.get("execution_count") or 0 for c in nb.cells
                if c.cell_type == "code"), default=0)
    for c in executed_new:
        if c.cell_type == "code":
            last += 1
            c["execution_count"] = last
            for o in c.get("outputs", []):
                if o.get("output_type") == "execute_result":
                    o["execution_count"] = last
    nb.cells.extend(executed_new)
    nbf.write(nb, path)
    print(f"{path}: appended {len(executed_new)} cells "
          f"({sum(1 for c in executed_new if c.cell_type == 'code')} code)")


if __name__ == "__main__":
    import sys
    spec = json.load(open(sys.argv[1]))
    cells = [(c["kind"], c["src"]) for c in spec["new_cells"]]
    append_and_execute(spec["path"], spec["setup_idx"], cells,
                       timeout=spec.get("timeout", 3600))
