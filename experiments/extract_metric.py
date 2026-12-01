"""Extract Angeline's hallucination-metric functions from her notebook into a local .py file."""
import ast
import json
import sys

NOTEBOOK = sys.argv[1]
OUT = sys.argv[2]
WANTED = ["_null_pars", "event_update", "update_summary", "flag_hallucinations"]

with open(NOTEBOOK) as f:
    nb = json.load(f)

found = {}
for cell in nb["cells"]:
    if cell["cell_type"] != "code":
        continue
    src = "".join(cell["source"])
    try:
        tree = ast.parse(src)
    except SyntaxError:      # e.g. cells with magics
        continue
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in WANTED:
            found[node.name] = ast.get_source_segment(src, node)

missing = [n for n in WANTED if n not in found]
if missing:
    sys.exit(f"Functions not found in the notebook: {missing}")

header = (
    "# Copied from branch `metrics` (docs/source/notebooks/Metrics.ipynb).\n"
    "# Local copy for testing, do not commit.\n\n"
    "import numpy as np\nimport pandas as pd\n\n\n"
)
with open(OUT, "w") as f:
    f.write(header + "\n\n\n".join(found[n] for n in WANTED) + "\n")
print("Wrote", OUT, "with", list(found))