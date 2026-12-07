"""Checks of the all-GPU 3D pieces (gpu3d.py) against the CPU definitions (torch environment):
  operator SCF vs the reference SCT (coarse3d/torch_lpm3d, checked against lin3d there);
  bond parameters (fine, Voigt) vs geom3d (numpy); patch C vs the stored CPU patch3d result (micro_SPLIT.npz patch_2);
  network parameters vs the CPU forward + infer_fast.Post; stress-field errors (vs the converged fine reference) and
  iteration counts of the default solver, CG without preconditioning to ||r|| <= 1e-4 ||b||.
usage: python check_gpu3d.py SPLIT K [--dtype 32|64]"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
import torch  # noqa: E402
import geom3d as G  # noqa: E402
import net3d as NT  # noqa: E402
import infer_fast as IF  # noqa: E402
import gpu3d as GP  # noqa: E402

I8 = os.path.normpath(os.path.join(HERE, "..", "..", "coarse3d"))
torch.backends.cudnn.conv.fp32_precision = "ieee"
torch.backends.cuda.matmul.fp32_precision = "ieee"
torch.set_num_threads(2)


def rel(a, b):
    a = a.detach().double().cpu().numpy() if torch.is_tensor(a) else np.asarray(a, float)
    b = b.detach().double().cpu().numpy() if torch.is_tensor(b) else np.asarray(b, float)
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-300))


def sync_t():
    torch.cuda.synchronize()
    return time.perf_counter()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split")
    ap.add_argument("K", type=int)
    ap.add_argument("--dtype", type=int, default=32)
    ap.add_argument("--engine", default="auto")
    a = ap.parse_args()
    dt = torch.float64 if a.dtype == 64 else torch.float32
    dev = "cuda"
    m = dict(np.load(os.path.join(I8, "data", "micro_%s.npz" % a.split), allow_pickle=True))
    ref = np.load(os.path.join(I8, "data", "fine_%s.npz" % a.split))["sig_2"]
    n, s = int(m["n"]), 2
    nc = n // s
    with torch.inference_mode():
        Pf = GP.GProblem(n, False, dev, dt, solvers=("cg",), engine=a.engine)
        Pc = GP.GProblem(n, True, dev, dt, solvers=("cg",), engine=a.engine)
        patch = GP.GPatch(n, s, dev, dt)
        gnet = GP.GNet(os.path.join(I8, "models", "bondnet_s2.pt"), n, s, dev)
        cnet = NT.BondNet(s)
        cnet.load_state_dict(torch.load(os.path.join(I8, "models", "bondnet_s2.pt"), map_location="cpu"))
        cnet.eval()
        post = IF.Post(n, s, cnet)
        latf, latc = G.LatticeGeom(n, n, n, 1.0), G.LatticeGeom(nc, nc, nc, s)
        ref_op = GP.SCT(latf, dev, dt)
        N, Ncc = latf.N, latc.N
        print("split %s n %d dtype %s engine %s" % (a.split, n, dt, a.engine), flush=True)
        for i in range(a.K):
            ph = torch.as_tensor(m["phase"][i], device=dev)
            c, nu = float(m["contrast"][i]), float(m["nu_i"][i])
            Cn = G.iso_C(np.where(m["phase"][i] == 1, c, 1.0), np.where(m["phase"][i] == 1, nu, 0.2))
            Cv = GP.material(ph, c, nu, dt)
            Kf, Tf = GP.fine_params(Pf.op, Cv)
            Kf0, Tf0 = G.bond_params_two_end_mean(latf, G.sc_params_from_C(Cn, 0.5))
            if i == 0:
                u = torch.randn(9, N, 3, device=dev, dtype=dt)
                u1 = torch.cat([u, torch.zeros(9, 1, 3, device=dev, dtype=dt)], 1)
                print("  SCF vs SCT: apply %.1e stress %.1e  ghost rows %.1e %.1e" % (
                    rel(Pf.op.apply(u1, Kf, Tf)[:, :N], ref_op.apply(u, Kf[:N], Tf[:N])),
                    rel(Pf.op.stress(u1, Kf, Tf)[:, :N], ref_op.stress(u, Kf[:N], Tf[:N])),
                    float(Kf[N].abs().max()), float(Pf.op.apply(u1, Kf, Tf)[:, N].abs().max())), flush=True)
                for k in ("bond", "cbond", "grid"):
                    if k == "grid" and Pf.opc is None:
                        continue
                    e = GP.Engine(k, Pf.op, Pf.opb, Pf.opc, Pf.opd)
                    print("  %s engine vs SCF: apply %.1e" % (k, rel(e.back(e.apply(e.to(u1), e.prep(Kf, Tf)))[:, :N],
                                                                       Pf.op.apply(u1, Kf, Tf)[:, :N])), flush=True)
                for nm, P in (("fine", Pf), ("coarse", Pc)):
                    print("  %s engines %s  per-iteration ms %s" % (nm, P.engines, {"%s/%s" % k: round(1e3 * v, 4) for
                                                                                   k, v in P.engine_times.items()}))
            KV, TV = GP.voigt_params(Pc.op, Cv, n, s)
            KV0, TV0 = G.bond_params_from_cells(latc, G.cell_params_from_C66(G.voigt_cells(Cn, n, s), s / 2.0))
            t0 = sync_t()
            Cp = patch.cells_C(GP.sc_params(Cv, 0.5))
            tp = sync_t() - t0
            KP, TP = GP.bond_from_cells(Pc.op, GP.cell_params(Cp, s / 2.0))
            KP0, TP0 = G.bond_params_from_cells(latc, G.cell_params_from_C66(m["patch_2"][i], s / 2.0))
            t0 = sync_t()
            KN, TN = gnet.params(ph, c, nu, KV, TV)
            tn = sync_t() - t0
            X = torch.as_tensor(NT.voxel_features(m["phase"][i], c, nu, n, s))[None]
            KN0, TN0 = post.scatter(cnet(X, nc), post.bases(Cn))
            print("i %d  fine Kn %.1e Tv %.1e | voigt %.1e %.1e | patch C %.1e (%.4f s) Kn %.1e Tv %.1e | net %.1e %.1e"
                  " (%.4f s)" % (i, rel(Kf[:N], Kf0), rel(Tf[:N], Tf0), rel(KV[:Ncc], KV0), rel(TV[:Ncc], TV0),
                                 rel(Cp, m["patch_2"][i]), tp, rel(KP[:Ncc], KP0), rel(TP[:Ncc], TP0),
                                 rel(KN[:Ncc], KN0), rel(TN[:Ncc], TN0), tn), flush=True)
            rf = torch.as_tensor(ref[i], device=dev, dtype=torch.float64)
            for lab, P, Kn, Tv in (("F-cg", Pf, Kf, Tf), ("NN-cg", Pc, KN, TN), ("V-cg", Pc, KV, TV),
                                   ("P-cg", Pc, KP, TP)):
                t0 = sync_t()
                u, its = P.solve("cg", Kn, Tv, 1e-4)
                t1 = sync_t()
                sig = P.stress(u, Kn, Tv)
                t2 = sync_t()
                e, _ = P.field_error(sig, rf)
                print("    %-8s err %.4f%%  its %5d (max/case %d)  solve %.4f s  stress %.4f s" % (
                    lab, 100 * e, int(its.sum()), int(its.max()), t1 - t0, t2 - t1), flush=True)


if __name__ == "__main__":
    main()
