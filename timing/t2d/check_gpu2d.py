"""Checks of the 2D GPU building blocks (gpu2d.py, torch environment):
  1. operator layouts (slot, cbond, grid) vs the assembled stiffness of lin2d (float64, fine and coarse lattices);
  2. computeStress vs lin2d.Lattice2D.stress;
  3. fine / Voigt bond parameters vs the numpy builders; network parameters vs the numpy forward of the network
     (el_methods.build_nn, float32 trunk);
  4. fine reference by float64 CG (used for n = 48) vs the reference stored by el_run.py (N >= 96);
  5. CG solves (float32) of the timing rows to ||r|| <= 1e-4 ||b||: iterations and stress-field errors vs the fine
     reference, for every batch size of the load cases.
usage: python check_gpu2d.py N SEED"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
import torch  # noqa: E402
import gpu2d as G2  # noqa: E402
import lin2d  # noqa: E402
import el_prob as EP  # noqa: E402
import cg  # noqa: E402
import el_methods as M  # noqa: E402

torch.backends.cudnn.conv.fp32_precision = "ieee"
torch.backends.cuda.matmul.fp32_precision = "ieee"
torch.set_num_threads(2)
dev = "cuda"
SS = (2, 3, 4)


def rel(a, b):
    return float(np.abs(a - b).max() / np.abs(b).max())


def operator_checks():
    dt = torch.float64
    for n, st in ((12, 1), (24, 2), (24, 4)):
        prob = EP.make_comp(n, 3)
        P = G2.GProblem2D(n, st, dev, dt, sb=max(st, 2), engine="cbond", sizes=(6,))
        lat = P.lat
        C = torch.as_tensor(prob["Cpix"], device=dev, dtype=dt)
        Kn, Tv = G2.voigt_params(P.op, C, n, st) if st > 1 else G2.fine_params(P.op, C)
        if st > 1:
            Kn_np, Tv_np = cg.bond_params_from_cells(lat, cg.cell_params_from_C6(cg.voigt_cells(prob["Cpix"], n, n,
                                                                                                    st)))
        else:
            Kn_np, Tv_np = EP.fine_bond_params(prob, lat)
        ep = max(rel(Kn[:-1].cpu().numpy(), Kn_np), rel(Tv[:-1].cpu().numpy(), Tv_np))
        K, _, _ = lat.stiffness(Kn_np, Tv_np)
        rng = np.random.default_rng(0)
        U = rng.standard_normal((3, lat.N, 2))
        ref = np.stack([(K @ u.ravel()).reshape(-1, 2) for u in U])
        u = torch.zeros(3, lat.N + 1, 2, device=dev, dtype=dt)
        u[:, :-1] = torch.as_tensor(U, device=dev)
        e_slot = rel(P.op.apply(u, Kn, Tv)[:, :-1].cpu().numpy(), ref)
        es = {}
        for k in ("cbond", "grid"):
            eng = G2.Engine2D(k, P.op)
            es[k] = rel(eng.back(eng.apply(eng.to(u), eng.prep(Kn, Tv)))[:, :-1].cpu().numpy(), ref)
        sref = np.stack([lat.stress(uu.ravel(), Kn_np, Tv_np) for uu in U])
        e_st = rel(P.op.stress(u, Kn, Tv)[:, :-1].cpu().numpy(), sref)
        print("n %d st %d: params %.1e | K u slot %.1e cbond %.1e grid %.1e | stress %.1e" % (
            n, st, ep, e_slot, es["cbond"], es["grid"], e_st), flush=True)
        del P
    torch.cuda.empty_cache()


def nn_checks(n, seed):
    prob = EP.make_comp(n, seed)
    C64 = torch.as_tensor(prob["Cpix"], device=dev, dtype=torch.float64)
    for s in SS:
        Kn_np, Tv_np = M.build_nn(prob, s)
        latc = EP.coarse_lattice("comp", n, s)
        opc = G2.SQ(latc, dev, torch.float64)
        net = G2.GNet2D(n, s, opc, dev)
        with torch.inference_mode():
            Kn, Tv = net.params(C64, torch.float64)
        print("  NN s=%d: Kn rel %.2e  Tv rel %.2e (vs numpy float32 forward)" % (
            s, rel(Kn[:-1].cpu().numpy(), Kn_np), rel(Tv[:-1].cpu().numpy(), Tv_np)), flush=True)


def ref_check(n, seed):
    prob = EP.make_comp(n, seed)
    for s in SS:
        r, its = G2.fine_ref_gpu(prob, s, dev)
        z = G2.stored_ref(n, seed, s)
        print("  fine reference s=%d: float64 CG (its %s) vs stored reference rel %.2e" % (s, its.tolist(), rel(r, z)),
              flush=True)


def solve_checks(n, seed):
    dt = torch.float32
    prob = EP.make_comp(n, seed)
    refs = {}
    for s in SS:
        r = G2.fine_ref_gpu(prob, s, dev)[0] if n == 48 else G2.stored_ref(n, seed, s)
        refs[s] = torch.as_tensor(r, device=dev)
    Pf = G2.GProblem2D(n, 1, dev, dt, sb=2)
    Pc = {s: G2.GProblem2D(n, s, dev, dt) for s in SS}
    nets = {s: G2.GNet2D(n, s, Pc[s].op, dev) for s in SS}
    print("engines: fine %s %s | %s" % (Pf.engine, Pf.engine_times, " | ".join(
        "s%d %s %s" % (s, Pc[s].engine, Pc[s].engine_times) for s in SS)), flush=True)
    ph = torch.as_tensor(prob["phase"], device=dev)
    C = G2.material(ph, float(prob["contrast"]), dt)
    C64 = G2.material(ph, float(prob["contrast"]), torch.float64)
    rows = [("F-cg", Pf, G2.fine_params(Pf.op, C), 2)]
    with torch.inference_mode():
        for s in SS:
            rows.append(("NN%d-cg" % s, Pc[s], nets[s].params(C64, dt), s))
            rows.append(("V%d-cg" % s, Pc[s], G2.voigt_params(Pc[s].op, C, n, s), s))
    for lab, P, (Kn, Tv), R in rows:
        for B in sorted(P.cg.group.sizes):
            u, its = P.solve(Kn, Tv, 1e-4, B=B)
            e, _ = P.field_error(P.stress(u, Kn, Tv), refs[R], R)
            print("  %-9s B %d  its %s sum %d  err %.3f%%" % (lab, B, its.tolist(), int(its.sum()), 100 * e),
                  flush=True)


def main():
    n, seed = int(sys.argv[1]), int(sys.argv[2])
    with torch.inference_mode():
        operator_checks()
    nn_checks(n, seed)
    with torch.inference_mode():
        if n != 48:
            ref_check(n, seed)
        solve_checks(n, seed)


if __name__ == "__main__":
    main()
