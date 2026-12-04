"""Runs the four code files in order (same variables as in the notebook) and saves their outputs
(printed text, tables, figures) into the 'outputs' folder. The Streamlit app only displays these files.
Run it once after changing anything in the code/ folder:   python build_outputs.py
"""
import contextlib, io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)
for old in OUT.glob("*"):
    old.unlink()

FILES = ["1_data_exploration", "2_preprocessing", "3_model_training", "4_evaluation"]
namespace = {}

for name in FILES:
    code = (HERE / "code" / f"{name}.py").read_text()
    shown, buffer = [], io.StringIO()
    namespace["display"] = lambda *objs: shown.extend(objs)          # replaces Jupyter's display()
    with contextlib.redirect_stdout(buffer):
        exec(compile(code, name, "exec"), namespace)

    (OUT / f"{name}_text.txt").write_text(buffer.getvalue())
    for i, obj in enumerate(shown):
        if isinstance(obj, pd.Series) and obj.dtype == "object":
            obj = obj.astype(str)
        obj.to_csv(OUT / f"{name}_table_{i}.csv")
    for i, n in enumerate(plt.get_fignums()):
        plt.figure(n).savefig(OUT / f"{name}_fig_{i}.png", dpi=110, bbox_inches="tight")
    plt.close("all")
    print("done:", name)
