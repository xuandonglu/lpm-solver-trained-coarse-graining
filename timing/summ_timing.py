"""Summary of the timing runs on the GPU (bench3d_gpu.py, bench2d_gpu.py): median wall time per specimen over the
repetitions, then median over the specimens; mean stress-field error over the specimens; speed-up against the fine
LPM (row F-cg).  Every row uses the default solver (CG without preconditioning, ||r|| <= 1e-4 ||b||).
  3D two-phase cubes   t3d/results/T3G_SPLIT.json     -> results/gpu3d_summary.json
  2D composite plates  t2d/results/T2G_comp_N.json    -> results/gpu2d_summary.json
Where a double-precision run of the same specimens exists (bench3d_gpu.py --dtype 64: t3d/results/T3G_SPLIT_fp64.json),
the largest difference between its stress-field errors and those of the single-precision run is printed.
usage: python summ_timing.py"""
import json
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)
SPLITS = ["test_id", "test_big", "test_huge"]


def stats(samples, labs):
    out = {}
    for lab in labs:
        tot = [np.median([r["t_build"] + r["t_solve"] + r["t_stress"] for r in s["runs"][lab]]) for s in samples]
        parts = {k: float(np.median([np.median([r[k] for r in s["runs"][lab]]) for s in samples]))
                 for k in ("t_build", "t_solve", "t_stress")}
        out[lab] = dict(t=float(np.median(tot)), err=float(np.mean([s["err"][lab] for s in samples])),
                        its=float(np.mean([s["its"][lab] for s in samples])), nspec=len(samples), **parts)
    return out


def line(lab, v, f):
    return "  %-8s t %.4f s (build %.4f solve %.4f stress %.4f)  x%5.1f  err %.2f%%  its %.0f" % (
        lab, v["t"], v["t_build"], v["t_solve"], v["t_stress"], f / v["t"], 100 * v["err"], v["its"])


def precision(res, fn64):
    """largest |error (single precision) - error (double precision)| over the common specimens and rows."""
    if not os.path.exists(fn64):
        return
    ref = {s["i"]: s for s in json.load(open(fn64))["samples"]}
    d = [abs(e - ref[s["i"]]["err"][lab]) for s in res["samples"] if s["i"] in ref
         for lab, e in s["err"].items() if lab in ref[s["i"]]["err"]]
    if d:
        print("  single vs double precision: largest error difference %.4f percentage points over %d values" % (
            100 * max(d), len(d)))


def three_d():
    allst = {}
    for sp in SPLITS:
        fn = os.path.join(HERE, "t3d", "results", "T3G_%s.json" % sp)
        if not os.path.exists(fn):
            continue
        res = json.load(open(fn))
        st = stats(res["samples"], [c["label"] for c in res["configs"]])
        allst[sp] = st
        print("== 3D %s  n=%d  K=%d reps=%d  engines %s" % (sp, res["n"], res["K"], res["reps"], res["info"]["engines"]))
        for lab, v in st.items():
            print(line(lab, v, st["F-cg"]["t"]))
        precision(res, os.path.join(HERE, "t3d", "results", "T3G_%s_fp64.json" % sp))
    json.dump(allst, open(os.path.join(OUT, "gpu3d_summary.json"), "w"), indent=1)


def two_d():
    allst = {}
    for n in (48, 96, 192, 384):
        fn = os.path.join(HERE, "t2d", "results", "T2G_comp_%d.json" % n)
        if not os.path.exists(fn):
            continue
        res = json.load(open(fn))
        st = stats(res["samples"], res["rows"])
        allst["comp_%d" % n] = st
        print("== 2D comp_%d (%d fine particles)  seeds %s reps %d  engines %s" % (
            n, n * n, res["seeds"], res["reps"], res["info"]["engines"]))
        for lab, v in st.items():
            print(line(lab, v, st["F-cg"]["t"]))
    json.dump(allst, open(os.path.join(OUT, "gpu2d_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    three_d()
    two_d()
