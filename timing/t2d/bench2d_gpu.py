"""2D timing, every model on one GPU (torch environment, gpu2d.py): wall time of one analysis of the two-phase
composite plates on the square lattice (bond parameters, the 6 load cases, particle stresses), all models
interleaved, single precision, the default solver of the LPM-C code for every model.

Rows (all CG from zero without preconditioning, ||r|| <= 1e-4 ||b||):
  F-cg      fine LPM (boundary conditions on 2 x 2 blocks)
  NN2-cg    coarse s = 2 + bond network (pixel features, forward, Voigt bases, scatter)
  NN3-cg    coarse s = 3 + bond network;  NN4-cg: coarse s = 4 + bond network
  V2-cg     coarse s = 2, Voigt rule;  V3-cg, V4-cg: coarse s = 3, 4, Voigt rule
Timed (CUDA-synchronised wall clock): upload of the pixel phase image, bond parameters, solve of the 6 load cases,
computeStress of the 6 solutions (results stay on the GPU).  Set-up that depends only on the size (lattices, load-case
sets, network gather indices, solver graphs, the faster operator layout and the fastest batching of the load cases per
model on a homogeneous specimen) is done once and not timed.  Errors (untimed, round 0): stress field at the model's
own resolution R (fine: R = 2) vs the exact fine LPM of the same boundary-value problem (block fields stored by
el_run.py for n = 96 / 192 / 384; float64 CG to ||r|| <= 1e-12 ||b|| for n = 48, checked against the stored fields
in check_gpu2d.py), mean of the 6 load cases.
usage: python bench2d_gpu.py N --seeds 0 1 ... [--reps 5]   -> results/T2G_comp_N.json
"""
import argparse
import json
import os
import platform
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
import torch  # noqa: E402
import gpu2d as G2  # noqa: E402
import el_prob as EP  # noqa: E402

torch.backends.cudnn.conv.fp32_precision = "ieee"
torch.backends.cuda.matmul.fp32_precision = "ieee"
torch.set_num_threads(2)
TRAD = 1e-4
SS = (2, 3, 4)
ROWS = ["F-cg", "NN2-cg", "NN3-cg", "NN4-cg", "V2-cg", "V3-cg", "V4-cg"]


def sync_t():
    torch.cuda.synchronize()
    return time.perf_counter()


class Bench:
    def __init__(self, n, dt, check):
        self.n, self.dt, self.dev = n, dt, "cuda"
        t0 = time.perf_counter()
        self.Pf = G2.GProblem2D(n, 1, self.dev, dt, sb=2, check=check)
        self.Pc = {s: G2.GProblem2D(n, s, self.dev, dt, check=check) for s in SS}
        self.net = {s: G2.GNet2D(n, s, self.Pc[s].op, self.dev) for s in SS}
        self.t_setup = time.perf_counter() - t0

    def run(self, lab, ph_np, c, tol):
        """one analysis; returns (t_build, t_solve, t_stress, iterations, stresses, problem, resolution R)."""
        t0 = sync_t()
        ph = torch.from_numpy(ph_np).to(self.dev)
        if lab == "F-cg":
            P, R = self.Pf, 2
            Kn, Tv = G2.fine_params(P.op, G2.material(ph, c, self.dt))
        else:
            s = int(lab[-4])
            P, R = self.Pc[s], s
            if lab.startswith("NN"):
                Kn, Tv = self.net[s].params(G2.material(ph, c, torch.float64), self.dt)
            else:
                Kn, Tv = G2.voigt_params(P.op, G2.material(ph, c, self.dt), self.n, s)
        t1 = sync_t()
        u, its = P.solve(Kn, Tv, tol)
        t2 = sync_t()
        sig = P.stress(u, Kn, Tv)
        t3 = sync_t()
        return t1 - t0, t2 - t1, t3 - t2, its, sig, P, R

    def info(self):
        Ps = dict(fine=self.Pf, **{"s%d" % s: self.Pc[s] for s in SS})
        return dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, cuda=torch.version.cuda,
                    cudnn=torch.backends.cudnn.version(), cpu=platform.processor(), dtype=str(self.dt),
                    engines={k: P.engine for k, P in Ps.items()},
                    engine_ms={k: {e: 1e3 * t for e, t in P.engine_times.items()} for k, P in Ps.items()},
                    batches={k: {"%g" % t: B for t, B in P.batches.items()} for k, P in Ps.items()},
                    batch_times={k: {"%g/%d" % kk: v for kk, v in P.batch_times.items()} for k, P in Ps.items()},
                    t_setup=self.t_setup)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("n", type=int)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--check", type=int, default=5)
    a = ap.parse_args()
    n, dt = a.n, torch.float32
    with torch.inference_mode():
        B = Bench(n, dt, a.check)
        pw = EP.make_comp(n, 1000)                                           # warm-up instance (untimed)
        phw = pw["phase"].astype(np.int8)
        for lab in ROWS:                                                     # warm-up + batching choice (untimed)
            B.run(lab, phw, float(pw["contrast"]), 0.5)
            B.run(lab, phw, float(pw["contrast"]), TRAD)
            B.run(lab, phw, float(pw["contrast"]), TRAD)
        info = B.info()
        print("n %d info %s" % (n, json.dumps(info)), flush=True)
        out = os.path.join(HERE, "results", "T2G_comp_%d.json" % n)
        res = dict(n=n, seeds=a.seeds, reps=a.reps, tol=TRAD, rows=ROWS, info=info, samples=[])
        for sd in a.seeds:
            prob = EP.make_comp(n, sd)
            ph_np, c = prob["phase"].astype(np.int8), float(prob["contrast"])
            ref = {}
            for s in SS:
                r = G2.fine_ref_gpu(prob, s, B.dev)[0] if n == 48 else G2.stored_ref(n, sd, s)
                ref[s] = torch.as_tensor(r, device=B.dev, dtype=torch.float64)
            rec = dict(seed=sd, runs={lab: [] for lab in ROWS}, err={}, its={})
            for r in range(a.reps):
                order = ROWS[r % len(ROWS):] + ROWS[:r % len(ROWS)]
                for lab in order:
                    tb, ts, tst, its, sig, P, R = B.run(lab, ph_np, c, TRAD)
                    rec["runs"][lab].append(dict(t_build=tb, t_solve=ts, t_stress=tst))
                    if r == 0:
                        rec["err"][lab] = P.field_error(sig, ref[R], R)[0]
                        rec["its"][lab] = int(its.sum())
                    del sig
            res["samples"].append(rec)
            med = {lab: float(np.median([x["t_build"] + x["t_solve"] + x["t_stress"] for x in rec["runs"][lab]]))
                   for lab in ROWS}
            print("seed %d: %s" % (sd, "  ".join("%s %.4f s %.2f%% its %d" % (k, v, 100 * rec["err"][k], rec["its"][k])
                                                for k, v in med.items())), flush=True)
            json.dump(res, open(out, "w"), indent=1)
        print("done", flush=True)


if __name__ == "__main__":
    main()
