"""3D timing, every model on one GPU (torch environment, gpu3d.py): wall time of one analysis (bond parameters, the 9
load cases, particle stresses), all models interleaved, single precision.

Rows (label: model; every row uses the default solver of the LPM-C code, CG without preconditioning from zero, every
load case stops at ||r|| <= 1e-4 ||b||):
  F-cg     fine LPM
  NN-cg    coarse s = 2 + bond network (voxel features, forward, Voigt bases, scatter)
  V-cg     coarse s = 2, Voigt rule
  P-cg     coarse s = 2, patch homogenisation (batched local solves)
Timed (CUDA-synchronised wall clock): upload of the voxel phase image, bond parameters, solve of the 9 load cases,
computeStress of the 9 solutions (results stay on the GPU).  Set-up that depends only on the size (lattices, load-case
sets, window index maps, network bond windows, solver graphs, the faster operator layout and the faster batching of the
load cases, both chosen on a homogeneous specimen) is done once and not timed.  Errors (untimed, first repetition):
stress-field error vs the converged fine reference (../../coarse3d/data/fine_SPLIT.npz), mean of the 9 load cases.
usage: python bench3d_gpu.py SPLIT K [--reps R] [--dtype 32|64]   -> results/T3G_SPLIT.json (T3G_SPLIT_fp64.json)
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
import gpu3d as GP  # noqa: E402

I8 = os.path.normpath(os.path.join(HERE, "..", "..", "coarse3d"))
torch.backends.cudnn.conv.fp32_precision = "ieee"
torch.backends.cuda.matmul.fp32_precision = "ieee"
torch.set_num_threads(2)
TOL = 1e-4
ROWS = [("F-cg", "fine"), ("NN-cg", "ml"), ("V-cg", "voigt"), ("P-cg", "patch")]


def sync_t():
    torch.cuda.synchronize()
    return time.perf_counter()


class Bench:
    def __init__(self, split, dt, check):
        self.dev, self.dt, self.s = "cuda", dt, 2
        m = np.load(os.path.join(I8, "data", "micro_%s.npz" % split), allow_pickle=True)
        self.phase = np.ascontiguousarray(m["phase"])
        self.contrast, self.nu_i = m["contrast"].astype(float), m["nu_i"].astype(float)
        self.n = int(m["n"])
        self.ref = np.load(os.path.join(I8, "data", "fine_%s.npz" % split))["sig_2"]
        t0 = time.perf_counter()
        self.Pf = GP.GProblem(self.n, False, self.dev, dt, solvers=("cg",), check=check)
        self.Pc = GP.GProblem(self.n, True, self.dev, dt, solvers=("cg",), check=check)
        self.patch = GP.GPatch(self.n, self.s, self.dev, dt)
        self.net = GP.GNet(os.path.join(I8, "models", "bondnet_s2.pt"), self.n, self.s, self.dev)
        self.t_setup = time.perf_counter() - t0

    def run(self, mth, i, tol=TOL, batch=None):
        """one analysis; returns (t_build, t_solve, t_stress, iterations tensor, stresses, problem)."""
        t0 = sync_t()
        ph = torch.from_numpy(self.phase[i]).to(self.dev)
        c, nu = float(self.contrast[i]), float(self.nu_i[i])
        Cv = GP.material(ph, c, nu, self.dt)
        if mth == "fine":
            P = self.Pf
            Kn, Tv = GP.fine_params(P.op, Cv)
        else:
            P = self.Pc
            if mth == "voigt":
                Kn, Tv = GP.voigt_params(P.op, Cv, self.n, self.s)
            elif mth == "patch":
                Kn, Tv = self.patch.params(P.op, Cv)
            else:
                KV, TV = GP.voigt_params(P.op, Cv, self.n, self.s)
                Kn, Tv = self.net.params(ph, c, nu, KV, TV)
        t1 = sync_t()
        u, its = P.solve("cg", Kn, Tv, tol, B=batch)
        t2 = sync_t()
        sig = P.stress(u, Kn, Tv)
        t3 = sync_t()
        return t1 - t0, t2 - t1, t3 - t2, its, sig, P

    def error(self, P, sig, i):
        return P.field_error(sig, torch.as_tensor(self.ref[i], device=self.dev, dtype=torch.float64))[0]

    def info(self):
        return dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, cuda=torch.version.cuda,
                    cudnn=torch.backends.cudnn.version(), cpu=platform.processor(), dtype=str(self.dt),
                    engines=dict(fine=self.Pf.engines, coarse=self.Pc.engines),
                    engine_ms=dict(fine={"%s/%s" % k: 1e3 * v for k, v in self.Pf.engine_times.items()},
                                   coarse={"%s/%s" % k: 1e3 * v for k, v in self.Pc.engine_times.items()}),
                    batches=dict(fine={"%s/%g" % k: v for k, v in self.Pf.batches.items()},
                                 coarse={"%s/%g" % k: v for k, v in self.Pc.batches.items()}),
                    t_setup=self.t_setup)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split")
    ap.add_argument("K", type=int)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--dtype", type=int, default=32)
    ap.add_argument("--check", type=int, default=5)
    a = ap.parse_args()
    dt = torch.float32 if a.dtype == 32 else torch.float64
    sfx = "" if a.dtype == 32 else "_fp64"
    with torch.inference_mode():
        B = Bench(a.split, dt, a.check)
        print("n %d  set-up %.1f s" % (B.n, B.t_setup), flush=True)
        for (lab, mth) in ROWS:                                            # warm-up + batching choice (untimed)
            B.run(mth, 0, tol=0.5, batch=9)
            B.run(mth, 0)
            B.run(mth, 0)
        info = B.info()
        print("info %s" % json.dumps(info), flush=True)
        out = os.path.join(HERE, "results", "T3G_%s%s.json" % (a.split, sfx))
        res = dict(split=a.split, n=B.n, K=a.K, reps=a.reps, info=info,
                   configs=[dict(label=lab, method=mth, solver="cg", tol=TOL) for lab, mth in ROWS], samples=[])
        for i in range(a.K):
            rec = dict(i=i, runs={lab: [] for lab, _ in ROWS}, err={}, its={})
            for r in range(a.reps):
                order = ROWS[r % len(ROWS):] + ROWS[:r % len(ROWS)]
                for (lab, mth) in order:
                    tb, ts, tst, its, sig, P = B.run(mth, i)
                    rec["runs"][lab].append(dict(t_build=tb, t_solve=ts, t_stress=tst))
                    if r == 0:
                        rec["err"][lab] = B.error(P, sig, i)
                        rec["its"][lab] = int(its.sum())
                    del sig
            res["samples"].append(rec)
            med = {lab: float(np.median([x["t_build"] + x["t_solve"] + x["t_stress"] for x in rec["runs"][lab]]))
                   for lab, _ in ROWS}
            print("specimen %d: %s" % (i, "  ".join("%s %.4f s %.2f%%" % (k, v, 100 * rec["err"][k])
                                                     for k, v in med.items())), flush=True)
            json.dump(res, open(out, "w"), indent=1)
        print("done", flush=True)


if __name__ == "__main__":
    main()
