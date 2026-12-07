"""What the outside sites of the network input contribute near the specimen boundary (numerical environment, numpy only).

The bond network sees the specimen boundary through the outside sites of its input (zero coefficients, outside flag
one).  For the boundary-blind comparison, each test plate is extended by two blocks of mirrored microstructure on every
side, so that the windows of the bonds at the boundary contain no outside sites; the first input channel keeps the
normalisation of the original plate.  The coarse LPM of the original plate then takes the bond parameters that the same
network predicts on the extended plate.  Both coarse models are compared with the block-averaged fine LPM in the three
grip cases: stress-field error and the grip reaction relative to that of the fine LPM.
usage: python boundary_blind.py [--split test_id] [--s 2 3 4]   -> results/boundary_blind_SPLIT.json
"""
import argparse
import json
import os
import common  # noqa
import numpy as np
import cg
import coarse_params as CP
import windows as WIN
from cgnet_geom import bond_gather_index, pixel_features
from eval_elastic import ref_from_npz

N = 48
MARGIN = 2                                    # mirrored blocks on every side
GRIP = cg.LOADS[3:]                           # tb_ty, tb_sx, lr_tx


def model_path(s):
    return os.path.join("models", "cgnet_s%d.npz" % s)


def ml_extended(Cpix, n, s, kref):
    """network parameters of a plate whose first input channel is normalised by kref (the mean of the original plate)."""
    nc = n // s
    b0, b1 = CP.forward_bonds(nc)
    X = pixel_features(Cpix, n, n, s).astype(np.float64)
    kn1 = (Cpix[:, 0] - Cpix[:, 1]) / 2
    pad = 2 * s
    X[0, pad:pad + n, pad:pad + n] += np.log(kn1.mean() / kref)
    gi0, gi1 = bond_gather_index(b0, nc, nc), bond_gather_index(b1, nc, nc)
    cpv = cg.cell_params_from_C6(cg.voigt_cells(Cpix, n, n, s))
    kv0, tv0 = WIN.base_from_cells(cpv, b0, nc)
    kv1, tv1 = WIN.base_from_cells(cpv, b1, nc)
    cellK = kn1.reshape(nc, s, nc, s).mean(axis=(1, 3)).ravel()
    q0, _ = WIN.neighbor_of(b0, nc)
    q1, _ = WIN.neighbor_of(b1, nc)
    K00, K01 = 0.5 * (cellK[b0[:, 0]] + cellK[q0]), 0.5 * (cellK[b1[:, 0]] + cellK[q1])
    o0, o1 = CP.net(model_path(s))(X, gi0, gi1)
    Nc = nc * nc
    Kn = CP.to_slots(Nc, nc, b0, kv0 * np.exp(o0[:, 0]), b1, kv1 * np.exp(o1[:, 0]))
    Tv = CP.to_slots(Nc, nc, b0, tv0 + K00 * o0[:, 1], b1, tv1 + K01 * o1[:, 1])
    return Kn, Tv


def ml_blind(Cpix, n, s, lat):
    """bond parameters of the original plate predicted on the plate extended by MARGIN mirrored blocks per side."""
    m = MARGIN * s
    C2 = np.pad(Cpix.reshape(n, n, 3), ((m, m), (m, m), (0, 0)), mode="symmetric")
    npd = n + 2 * m
    kn1 = (Cpix[:, 0] - Cpix[:, 1]) / 2
    Kp, Tp = ml_extended(C2.reshape(-1, 3), npd, s, kref=kn1.mean())
    ncp = npd // s
    I, J = lat.ij[:, 0], lat.ij[:, 1]
    pp = (J + MARGIN) * ncp + (I + MARGIN)
    return Kp[pp] * lat.valid, Tp[pp] * lat.valid


def grip_errors(ms):
    return dict(sig=float(np.mean([m[ld]["sig"] for m in ms for ld in GRIP])),
                reaction=float(np.mean([m[ld]["G"] for m in ms for ld in GRIP])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test_id")
    ap.add_argument("--s", type=int, nargs="+", default=[2, 3, 4])
    a = ap.parse_args()
    d = dict(np.load(os.path.join("data", "%s_n%d.npz" % (a.split, N)), allow_pickle=True))
    nplates = len(d["phi"])
    out = {}
    print("grip cases, %s (%d plates): stress-field error and grip reaction relative to the fine LPM" % (a.split, nplates))
    for s in a.s:
        nc = N // s
        cm = cg.CoarseModel(nc, nc, s)
        ms = {"proposed": [], "boundary_blind": []}
        for i in range(nplates):
            ref = ref_from_npz(d, i, s, N)
            for name, (Kn, Tv) in (("proposed", CP.ml_elastic(d["Cpix"][i], N, s, model_path(s))),
                                   ("boundary_blind", ml_blind(d["Cpix"][i], N, s, cm.lat))):
                ms[name].append(cg.metrics(ref, cm.run(Kn, Tv)))
        out["s%d" % s] = {k: grip_errors(v) for k, v in ms.items()}
        for k, v in out["s%d" % s].items():
            print("  s = %d  %-15s stress-field error %.2f%%  grip reaction %+.2f%%" % (
                s, k, 100 * v["sig"], 100 * v["reaction"]), flush=True)
    json.dump(out, open(os.path.join("results", "boundary_blind_%s.json" % a.split), "w"), indent=1)


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    for _d in ("data", "models", "results", "logs"):
        os.makedirs(_d, exist_ok=True)
    main()
