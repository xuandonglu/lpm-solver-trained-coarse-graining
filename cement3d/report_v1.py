"""Summary of the cement-paste evaluation from the result files of train_v1.py (numpy only).
Stress-field errors (sig_all: free cells of the coarse lattice, mean over the 9 load cases) at s = 2 for both pore
treatments (a: empty pores, b: porous hydrate) and both scans: the mean over the 40 test cubes of n = 24 and, after the
slash, the mean over the larger cubes (n = 48 and 72, the two sizes with equal weight).
usage: python report_v1.py  -> results/tables_v1.md
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

R = os.path.join(common.HERE, "results")
COLS = [("a", "w30"), ("a", "w40"), ("b", "w30"), ("b", "w40")]
HEAD = ["Empty pores, w/c 0.30", "Empty pores, w/c 0.40", "Porous hydrate, w/c 0.30", "Porous hydrate, w/c 0.40"]


def load(fn):
    p = os.path.join(R, fn)
    return json.load(open(p)) if os.path.exists(p) else None


def err(opt, sc, model, size):
    ev = load("eval_%s_s2_all_%s.json" % (opt, sc))
    try:
        return ev["%s_test%s" % (sc, size)][model]["sig_all"]
    except (KeyError, TypeError):
        return None


def cell(opt, sc, model):
    e24 = err(opt, sc, model, "24")
    big = [err(opt, sc, model, n) for n in ("48", "72")]
    a = "-" if e24 is None else "%.1f" % (100 * e24)
    b = "-" if None in big else "%.1f" % (100 * sum(big) / 2)
    return "%s / %s" % (a, b)


def main():
    rows = [("Voigt", "voigt"), ("Patch", "patch"), ("Proposed", None)]
    md = ["# Cement-paste test cubes (report_v1.py)", "",
          "Stress-field errors (%; n = 24 / larger cubes, s = 2)", "",
          "| Coarse model | " + " | ".join(HEAD) + " |", "|---" * 5 + "|"]
    for name, model in rows:
        md.append("| %s | %s |" % (name, " | ".join(cell(o, sc, model or "nn_syn_" + o) for o, sc in COLS)))
    md.append("")
    open(os.path.join(R, "tables_v1.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
