"""Summary of the fracture evaluation of the test plates from results/eval2_plate_test_id.json
-> results/tables2.md, results/summary2.json.
Per coarsening factor s and coarse model: mean relative error |q_coarse - q_fine| / q_fine over the plates (mean signed
error in brackets) of the initiation strain (nominal strain at the first bond failure) and of the peak force.
usage: python make_tables2.py
"""
import json
import os
import numpy as np

SS = (2, 3, 4)
SPLIT = "test_id"
V = ["classical", "classical2P", "ml2P"]
NAME = {"classical": "Classical, strength first", "classical2P": "Classical, energy first", "ml2P": "Proposed"}


def agg(R, s, v, key):
    """(mean |e|, mean e) over the plates."""
    x = np.array([r[str(s)][v].get(key, np.nan) for r in R if v in r[str(s)]], float)
    if len(x) == 0:
        return np.nan, np.nan
    return float(np.nanmean(np.abs(x))), float(np.nanmean(x))


def plate_table(R, lines, summ):
    lines += ["", "## Unnotched plates in tension, %s (%d plates)" % (SPLIT, len(R)), "",
              "| s | Coarse model | Initiation strain | Peak force |", "|---|---|---|---|"]
    for s in SS:
        for v in V:
            if not any(v in r[str(s)] for r in R):
                continue
            a = {k: agg(R, s, v, k) for k in ("e_init", "e_peak")}
            lines.append("| %d | %s | %s | %s |" % (
                s, NAME[v], *("%.1f%% (%+.1f)" % (100 * a[k][0], 100 * a[k][1]) for k in ("e_init", "e_peak"))))
            summ["plate_%s_s%d_%s" % (SPLIT, s, v)] = dict(init=a["e_init"], peak=a["e_peak"])
    lines += ["", "Mean relative errors, mean signed errors in brackets (percentage points)."]


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    lines, summ = ["# Fracture of unnotched plates (make_tables2.py)"], {}
    fn = os.path.join("results", "eval2_plate_%s.json" % SPLIT)
    if os.path.exists(fn):
        plate_table(json.load(open(fn)), lines, summ)
    open(os.path.join("results", "tables2.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    json.dump(summ, open(os.path.join("results", "summary2.json"), "w"), indent=1)
    print("\n".join(lines))
