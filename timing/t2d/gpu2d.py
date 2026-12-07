"""All-GPU building blocks of the 2D timing (square lattice; torch environment, one CUDA device).

Every step of one analysis runs on the GPU with the same implementation for every model, as in t3d/gpu3d.py:
  * square-lattice LPM operator (force law and stress of lin2d.Lattice2D) in the ghost-row layout (N1 = N + 1 rows, the
    last a zero ghost), in two layouts: 'cbond' (direction-major arrays over the 4 forward bond directions, one gather
    per direction) and 'grid' (four fixed-stencil 2D convolutions on the full regular grid); the faster layout per model
    is chosen once per size;
  * bond parameters: fine LPM (two-end mean of the pixel parameters), Voigt rule (block-averaged stiffness), bond
    network (pixel features, forward of the I2 CGNet with its geometry-only gather indices precomputed, Voigt bases,
    scatter to both bond ends);
  * solver: conjugate gradients from zero without preconditioning (the LPM-C solverCG algorithm), ||r|| <= tol ||b||
    for every load case, with the CUDA-graph batching of gpu3d (PCGGraph, GroupCG): groups of B consecutive load
    cases, converged load cases leave the batch; B is chosen once per model and tolerance on a homogeneous specimen;
  * stresses (computeStress) and block means for the stress-field error (untimed).
Geometry-only data (lattices, load-case sets, gather indices, solver graphs) are built once per size.
"""
import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE in sys.path:
    sys.path.remove(HERE)
sys.path.insert(0, HERE)
T3D = os.path.normpath(os.path.join(HERE, "..", "t3d"))
if T3D not in sys.path:
    sys.path.append(T3D)
sys.dont_write_bytecode = True
import lin2d  # noqa: E402
import el_prob as EP  # noqa: E402
import windows as WIN  # noqa: E402
from cgnet_geom import bond_gather_index  # noqa: E402
from cgnet_torch import CGNet, apply_g  # noqa: E402
import gpu3d as GP3  # noqa: E402   (PCGGraph, GroupCG)

SLOT_COL = np.array([0, 0, 1, 1, 2, 2, 3, 3])          # slot -> per-cell Kn column (x, y, diag+, diag-)
FIELDS = os.path.join(HERE, "data", "fields")                         # fine reference fields stored by el_run.py
MODELS2D = os.path.normpath(os.path.join(HERE, "..", "..", "coarse2d", "models"))   # 2D bond networks, read-only


# ---------------------------------------------------------------------------------------------------------------------
# operators
# ---------------------------------------------------------------------------------------------------------------------
class SQ:
    """Square-lattice operator, ghost-row slot layout: u (L, N1, 2); Kn, Tv (N1, 8), zero on missing bonds."""

    def __init__(self, lat, dev, dt):
        N = lat.N
        self.lat, self.dev, self.dt, self.N, self.N1 = lat, dev, dt, N, N + 1
        nbr = np.full((N + 1, 8), N, np.int64)
        nbr[:N] = np.where(lat.valid, lat.nbr, N)
        valid = np.zeros((N + 1, 8), bool)
        valid[:N] = lat.valid
        self.nbr = torch.as_tensor(nbr, device=dev)
        self.valid = torch.as_tensor(valid, device=dev, dtype=dt)
        self.ndir = torch.as_tensor(lat.ndir, device=dev, dtype=dt)              # (8, 2)
        self.shell = torch.as_tensor(lat.shell, device=dev)
        self.slot = torch.arange(8, device=dev)[None, :]
        full = lat.valid.sum(1) == 8
        of = np.where(full[:, None], 0.5, np.where(lat.valid[:, np.arange(8) ^ 1], 0.5, 1.0))
        stw = np.zeros((N + 1, 8))
        stw[:N] = of / lat.V * lat.l0[None, :] * lat.valid
        self.stw = torch.as_tensor(stw, device=dev, dtype=dt)
        n = lat.ndir
        self.nn3 = torch.as_tensor(np.stack([n[:, 0] ** 2, n[:, 1] ** 2, n[:, 0] * n[:, 1]], 1), device=dev, dtype=dt)

    def forces(self, u, Kn, Tv):
        """code bond forces (L, N1, 8) (lin2d.Lattice2D.bond_forces)."""
        dL = ((u[:, :, None, :] - u[:, self.nbr]) * self.ndir).sum(-1) * self.valid
        TdL = Tv * dL
        S = torch.stack([dL[..., :4].sum(-1), dL[..., 4:].sum(-1)], -1)
        TS = torch.stack([TdL[..., :4].sum(-1), TdL[..., 4:].sum(-1)], -1)
        Si, TSi = S[..., self.shell], TS[..., self.shell]
        Sq, TSq = Si[:, self.nbr, self.slot], TSi[:, self.nbr, self.slot]
        return (2 * Kn * dL + 0.5 * (TSi + TSq) + 0.5 * Tv * (Si + Sq)) * self.valid

    def apply(self, u, Kn, Tv):
        return self.forces(u, Kn, Tv) @ self.ndir

    def stress(self, u, Kn, Tv):
        return (self.stw * self.forces(u, Kn, Tv)) @ self.nn3                    # (L, N1, 3) xx yy xy


class SQD:
    """SQ in direction-major layout: vectors (L, 2, N1), forward-bond arrays (L, 4, N1) for the directions d = 0..3
    (slots 0, 2, 4, 6: (1, 0), (0, 1), (1, 1), (1, -1)); shell 0 = directions 0, 1, shell 1 = directions 2, 3.  The
    backward slot of particle i in direction d is the forward bond of i - o_d, so one gather per direction suffices."""

    def __init__(self, op):
        self.N1 = N1 = op.N1
        off = (torch.arange(4, device=op.dev) * N1)[:, None]
        qf = op.nbr[:, 0::2].t()
        qb = op.nbr[:, 1::2].t()
        self.gF = (qf + off).reshape(-1)
        self.gB = (qb + off).reshape(-1)
        self.qA, self.qB = qf[:2].reshape(-1), qf[2:].reshape(-1)
        self.vF = op.valid[:, 0::2].t().contiguous()
        self.HvA, self.HvB = (0.5 * self.vF[:2]).contiguous(), (0.5 * self.vF[2:]).contiguous()
        self.nF = op.ndir[0::2].contiguous()                                       # (4, 2)
        self.nFT = self.nF.t().contiguous()

    def prep(self, Kn, Tv):
        Kb, Tb = Kn[:, 0::2].t(), Tv[:, 0::2].t()
        return ((2 * Kb[:2]).contiguous(), (2 * Kb[2:]).contiguous(), Tb.contiguous(),
                (0.5 * Tb[:2]).contiguous(), (0.5 * Tb[2:]).contiguous())

    def _g(self, X, idx, k):
        L = X.shape[0]
        return X.reshape(L, -1)[:, idx].view(L, k, self.N1)

    def apply(self, u, P):
        K2A, K2B, Tb, HTA, HTB = P
        V = torch.matmul(self.nF, u)                                               # (L, 4, N1)
        D = (V - self._g(V, self.gF, 4)) * self.vF
        E = Tb * D
        Ds = D + self._g(D, self.gB, 4)
        Es = E + self._g(E, self.gB, 4)
        S0, S1 = Ds[:, :2].sum(1), Ds[:, 2:].sum(1)
        T0, T1 = Es[:, :2].sum(1), Es[:, 2:].sum(1)
        FA = K2A * D[:, :2] + self.HvA * (T0[:, None] + self._g(T0, self.qA, 2)) \
            + HTA * (S0[:, None] + self._g(S0, self.qA, 2))
        FB = K2B * D[:, 2:] + self.HvB * (T1[:, None] + self._g(T1, self.qB, 2)) \
            + HTB * (S1[:, None] + self._g(S1, self.qB, 2))
        Fb = torch.cat([FA, FB], 1)
        return torch.matmul(self.nFT, Fb - self._g(Fb, self.gB, 4))


class SQC:
    """The same operator on the full regular grid by four fixed-stencil 2D convolutions (cuDNN): D_d(i) =
    n_d.(u_i - u_{i+o_d}), shell sums, neighbour sums, bond forces, (K u)_i = sum_d n_d (F_d(i) - F_d(i - o_d)).
    Grid layout (L, k, m, m), x fastest (particle p = j m + i -> [j, i])."""

    def __init__(self, lat, dev, dt):
        m = lat.nx
        assert lat.ny == m and lat.N == m * m
        self.m, self.N = m, lat.N
        offs = lin2d.SQ_OFFS[0::2]
        nd = lat.ndir[0::2]
        sh = lin2d.SQ_SHELL[0::2]
        c = (1, 1)

        def at(o, sgn=1):                                                 # kernel index (y, x) of offset sgn*o
            return (1 + sgn * o[1], 1 + sgn * o[0])
        W1 = np.zeros((4, 2, 3, 3))
        W2 = np.zeros((2, 4, 3, 3))
        W3 = np.zeros((4, 2, 3, 3))
        W4 = np.zeros((2, 4, 3, 3))
        for d in range(4):
            o = offs[d]
            W1[(d, slice(None)) + c] += nd[d]
            W1[(d, slice(None)) + at(o)] -= nd[d]
            W2[(sh[d], d) + c] += 1.0
            W2[(sh[d], d) + at(o, -1)] += 1.0
            W3[(d, sh[d]) + c] += 1.0
            W3[(d, sh[d]) + at(o)] += 1.0
            W4[(slice(None), d) + c] += nd[d]
            W4[(slice(None), d) + at(o, -1)] -= nd[d]
        T = lambda x: torch.as_tensor(x, device=dev, dtype=dt)     # noqa: E731
        self.W1, self.W2, self.W3, self.W4 = T(W1), T(W2), T(W3), T(W4)
        self.Mv = T(lat.valid[:, 0::2].T.reshape(4, m, m))
        self.HMv = 0.5 * self.Mv

    def grid(self, x):
        m = self.m
        return x[:, :self.N].permute(0, 2, 1).reshape(x.shape[0], x.shape[2], m, m)

    def slots(self, g):
        L, k = g.shape[:2]
        out = g.reshape(L, k, self.N).permute(0, 2, 1)
        return torch.cat([out, torch.zeros(L, 1, k, device=g.device, dtype=g.dtype)], 1)

    def prep(self, Kn, Tv):
        m = self.m
        Knb = Kn[:self.N, 0::2].t().reshape(4, m, m)
        Tvb = Tv[:self.N, 0::2].t().reshape(4, m, m)
        return (2 * Knb).contiguous(), (0.5 * Tvb).contiguous(), Tvb.contiguous()

    def apply(self, u, P):
        K2, HT, Tb = P
        D = F.conv2d(u, self.W1, padding=1) * self.Mv
        S = F.conv2d(D, self.W2, padding=1)
        TS = F.conv2d(Tb * D, self.W2, padding=1)
        Bs = F.conv2d(S, self.W3, padding=1)
        A = F.conv2d(TS, self.W3, padding=1)
        Fb = torch.addcmul(torch.addcmul(K2 * D, self.HMv, A), HT, Bs)
        return F.conv2d(Fb, self.W4, padding=1)


class Engine2D:
    def __init__(self, kind, op):
        self.kind, self.op = kind, op
        self.impl = SQD(op) if kind == "cbond" else SQC(op.lat, op.dev, op.dt)
        self.dims = (1, 2) if kind == "cbond" else (1, 2, 3)

    def vshape(self, L):
        return (L, 2, self.op.N1) if self.kind == "cbond" else (L, 2, self.impl.m, self.impl.m)

    def prep(self, Kn, Tv):
        return self.impl.prep(Kn, Tv)

    def apply(self, v, P):
        return self.impl.apply(v, P)

    def to(self, x):
        return x.transpose(1, 2).contiguous() if self.kind == "cbond" else self.impl.grid(x)

    def back(self, x):
        return x.transpose(1, 2) if self.kind == "cbond" else self.impl.slots(x)


class CGSolver2D:
    """CG from zero (the LPM-C solverCG algorithm) for the load cases of one problem, one operator layout, batching by
    gpu3d.GroupCG."""

    def __init__(self, eng, free, up, check, sizes):
        op = eng.op
        self.eng = eng
        self.fr = eng.to(free[..., None]).contiguous()
        self.up = eng.to(up).contiguous()
        z8 = torch.zeros(op.N1, 8, device=op.dev, dtype=op.dt)
        self.par = [torch.zeros_like(x) for x in eng.prep(z8, z8)]
        self.group = GP3.GroupCG(sizes, eng.vshape, self.fr.shape[1:], eng.dims, lambda v: eng.apply(v, self.par),
                                 None, check, op.dev, op.dt)

    def set_params(self, Kn, Tv):
        for d, s in zip(self.par, self.eng.prep(Kn, Tv)):
            d.copy_(s)

    def rhs(self, c0, c1):
        fr = self.fr[c0:c1]
        return -self.eng.apply(self.up[c0:c1], self.par) * fr, fr

    def solve(self, Kn, Tv, tol, B, maxit=400000):
        self.set_params(Kn, Tv)
        X, its = self.group.run(self.rhs, self.fr.shape[0], tol, B, maxit)
        return self.eng.back(self.up + X), its

    def time_per_iteration(self, Kn, Tv, reps=10):
        self.set_params(Kn, Tv)
        G = self.group.g[max(self.group.sizes)]
        b, fr = self.rhs(0, G.L)
        G.load(b, fr, 0.0)
        G.graph.replay()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            G.graph.replay()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / (reps * G.check)


# ---------------------------------------------------------------------------------------------------------------------
# problems (geometry only)
# ---------------------------------------------------------------------------------------------------------------------
class GProblem2D:
    """Lattice of factor st (1 = fine LPM, >= 2 = coarse model) carrying the boundary-value problem of factor sb (block
    layers of sb x sb fine sites), the 6 load cases of el_prob.LOADS.  Chosen once per size (set-up, not
    timed): the faster operator layout, and per tolerance the fastest batching on a homogeneous specimen."""

    def __init__(self, n, st, dev, dtype, sb=None, check=5, sizes=(1, 2, 3, 6), engine="auto"):
        sb = st if sb is None else sb
        self.n, self.st, self.sb, self.dev, self.dt = n, st, sb, dev, dtype
        if st == 1:
            lat = lin2d.Lattice2D("square", n, n, 1.0)
            IJ = lat.ij // sb
        else:
            assert sb % st == 0
            lat = EP.coarse_lattice("comp", n, st)
            IJ = lat.ij // (sb // st)
        self.lat = lat
        nc = n // sb
        L = EP.bc_layers("comp")
        N = lat.N
        fr = np.zeros((len(EP.LOADS), N + 1))
        ups = np.zeros((len(EP.LOADS), N + 1, 2))
        for l, ld in enumerate(EP.LOADS):
            fixed, up, _ = EP.prescribed(ld, lat.x, IJ, nc, nc, sb, 1.0, L)
            fr[l, :N] = ~fixed
            ups[l, :N] = np.where(fixed[:, None], up, 0.0)
        self.free = torch.as_tensor(fr, device=dev, dtype=dtype)
        self.up = torch.as_tensor(ups, device=dev, dtype=dtype)
        self.op = SQ(lat, dev, dtype)
        self.ij = torch.as_tensor(lat.ij, device=dev)
        Ch = material(torch.zeros(n * n, device=dev, dtype=torch.int8), 1.0, dtype)        # matrix material
        self.Kh, self.Th = voigt_params(self.op, Ch, n, st) if st > 1 else fine_params(self.op, Ch)
        kinds = ["cbond", "grid"] if engine == "auto" else [engine]
        best, self.engine_times = None, {}
        for k in kinds:
            S = CGSolver2D(Engine2D(k, self.op), self.free, self.up, check, sizes=(max(sizes),))
            tk = S.time_per_iteration(self.Kh, self.Th) if len(kinds) > 1 else 0.0
            self.engine_times[k] = tk
            if best is None or tk < best[0]:
                best = (tk, k, S)
            else:
                del S
        best[2].group.add(sizes)
        self.cg, self.engine = best[2], best[1]
        torch.cuda.empty_cache()
        self.batches, self.batch_times = {}, {}
        self._free_R, self._bid = {}, {}

    def batch(self, tol, reps=3):
        key = float(tol)
        if key not in self.batches:
            best = None
            for B in sorted(self.cg.group.sizes):
                ts = []
                for _ in range(reps):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    self.cg.solve(self.Kh, self.Th, tol, B)
                    torch.cuda.synchronize()
                    ts.append(time.perf_counter() - t0)
                self.batch_times[(key, B)] = min(ts)
                if best is None or min(ts) < best[0]:
                    best = (min(ts), B)
            self.batches[key] = best[1]
        return self.batches[key]

    def solve(self, Kn, Tv, tol, B=None):
        """u (6, N1, 2) and iterations (6,)."""
        if B is None:
            B = self.batch(tol)
        return self.cg.solve(Kn, Tv, tol, B)

    def stress(self, u, Kn, Tv):
        return self.op.stress(u, Kn, Tv)

    def block_sig(self, sig, R):
        """mean particle stress over R x R fine-site blocks; sig (L, N1, 3) -> (L, nb^2, 3)."""
        k, nb = R // self.st, self.n // R
        if k == 1:
            return sig[:, :self.op.N]
        if R not in self._bid:
            self._bid[R] = (self.ij[:, 1] // k) * nb + self.ij[:, 0] // k
        out = torch.zeros(sig.shape[0], nb * nb, sig.shape[2], device=sig.device, dtype=sig.dtype)
        out.index_add_(1, self._bid[R], sig[:, :self.op.N])
        return out / (k * k)

    def field_error(self, sig, ref, R):
        """stress-field error at resolution R, mean over the 6 load cases (relative error over the free cells)."""
        if R not in self._free_R:
            self._free_R[R] = [torch.as_tensor(EP.free_cells("comp", self.n, R, ld), device=self.dev)
                               for ld in EP.LOADS]
        sb = self.block_sig(sig, R).double()
        e = []
        for l in range(len(EP.LOADS)):
            m = self._free_R[R][l]
            e.append(float(torch.linalg.norm((sb[l] - ref[l])[m]) / torch.linalg.norm(ref[l][m])))
        return float(np.mean(e)), e


# ---------------------------------------------------------------------------------------------------------------------
# materials and bond parameters (outputs in the ghost-row layout (N1, 8))
# ---------------------------------------------------------------------------------------------------------------------
def material(ph, contrast, dtype):
    """pixel (C11, C12, C44) of el_prob.make_comp (plane strain; matrix E = 1, nu = 0.3; inclusions E = c, nu = 0.2)."""
    one = torch.ones((), device=ph.device, dtype=dtype)
    E = torch.where(ph == 1, contrast * one, one)
    nu = torch.where(ph == 1, 0.2 * one, 0.3 * one)
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))
    return torch.stack([lam + 2 * mu, lam, mu], -1)


def sq_params(C):
    """lin2d.square_params_from_C: (Kn1, Kn2, Tv)."""
    return torch.stack([(C[..., 0] - C[..., 1]) / 2, C[..., 2] / 2, (C[..., 1] - C[..., 2]) / 12], -1)


def _ghost(x):
    return torch.cat([x, torch.zeros(1, x.shape[1], device=x.device, dtype=x.dtype)], 0)


def fine_params(op, Cpix):
    """lin2d.bond_params_two_end_mean of the pixel parameters."""
    pp = _ghost(sq_params(Cpix))
    sh = op.shell[None, :]
    Kn = 0.5 * (pp[:, op.shell] + pp[op.nbr, sh]) * op.valid
    Tv = 0.5 * (pp[:, 2:3] + pp[op.nbr, 2]) * op.valid
    return Kn, Tv


def cell_params(C3):
    """cg.cell_params_from_C6 of the isotropic-form C6 = (C11, C11, C12, C44, 0, 0): (knx, kny, knp, knm, tv)."""
    C11, C12, C44 = C3[:, 0], C3[:, 1], C3[:, 2]
    return torch.stack([(C11 - C12) / 2, (C11 - C12) / 2, C44 / 2, C44 / 2, (C12 - C44) / 12], 1)


def voigt_cells(Cpix, n, s):
    nc = n // s
    return Cpix.view(nc, s, nc, s, 3).mean((1, 3)).reshape(-1, 3)


def bond_from_cells(opc, cp):
    """cg.bond_params_from_cells: two-end mean of per-cell parameters (Nc, 5) -> Kn, Tv (N1, 8)."""
    cpp = _ghost(cp)
    col = torch.as_tensor(SLOT_COL, device=cp.device)
    Kn = 0.5 * (cpp[:, col] + cpp[opc.nbr, col[None, :]]) * opc.valid
    Tv = 0.5 * (cpp[:, 4:5] + cpp[opc.nbr, 4]) * opc.valid
    return Kn, Tv


def voigt_params(opc, Cpix, n, s):
    return bond_from_cells(opc, cell_params(voigt_cells(Cpix, n, s)))


# ---------------------------------------------------------------------------------------------------------------------
# bond network on the GPU
# ---------------------------------------------------------------------------------------------------------------------
class GNet2D:
    """2D CGNet (cgnet_torch, D4-equivariant) on the GPU, fp32 (TF32 off).  The geometry-only parts of its forward
    (which canonical transform reads which bond at which patch position) are precomputed, so the forward has no host
    synchronisation; the arithmetic is that of CGNet.forward.  Post-processing as coarse_params.ml_elastic:
    Kn = Kn_V exp(o1), Tv = Tv_V + K0 o2 (K0 = mean Kn1 of the two end cells), the same value at both bond ends."""

    def __init__(self, n, s, opc, dev, fn=None):
        fn = fn or os.path.join(MODELS2D, "cgnet_s%d.npz" % s)
        d = np.load(fn)
        net = CGNet(s, nout=2)
        net.load_state_dict({k: torch.from_numpy(np.asarray(d[k])) for k in net.state_dict().keys()})
        self.net = net.to(dev).eval()
        nc = n // s
        self.n, self.s, self.nc, self.dev = n, s, nc, dev
        b, shell = WIN.bond_list(nc, nc)
        self.sh = []
        Hc = nc + 4
        for c, (kh, kw, head) in enumerate(((3, 4, self.net.head0), (4, 4, self.net.head1))):
            bb = b[shell == c]
            G, R0, C0 = bond_gather_index(bb, nc, nc)
            Wc = Hc - kw + 1
            ent = []
            for g in range(8):
                bi, ji = np.nonzero(G == g)
                if len(bi):
                    ent.append((g, torch.as_tensor(bi, device=dev), torch.as_tensor(R0[bi, ji] * Wc + C0[bi, ji],
                                                                                   device=dev)))
            q, kr = WIN.neighbor_of(bb, nc)
            T = lambda x: torch.as_tensor(np.asarray(x), device=dev)     # noqa: E731
            self.sh.append(dict(kh=kh, kw=kw, head=head, ent=ent, nb=len(bb), p=T(bb[:, 0]), k=T(bb[:, 1]), q=T(q),
                                kr=T(kr), col=T(SLOT_COL[bb[:, 1]])))
        self.P = 2 * s
        self.N1 = nc * nc + 1

    def features(self, Cpix):
        """cgnet_geom.pixel_features on the GPU (float64 maths, float32 output); Cpix (n^2, 3) float64."""
        n, P = self.n, self.P
        kn1 = (Cpix[:, 0] - Cpix[:, 1]) / 2
        kn2 = Cpix[:, 2] / 2
        tv = (Cpix[:, 1] - Cpix[:, 2]) / 12
        X = torch.zeros(1, 4, n + 2 * P, n + 2 * P, device=Cpix.device, dtype=torch.float32)
        X[0, 3] = 1.0
        X[0, 0, P:P + n, P:P + n] = torch.log(kn1 / kn1.mean()).view(n, n)
        X[0, 1, P:P + n, P:P + n] = (kn2 / kn1).view(n, n)
        X[0, 2, P:P + n, P:P + n] = (tv / kn1).view(n, n)
        X[0, 3, P:P + n, P:P + n] = 0.0
        return X

    def forward(self, X):
        maps = [F.pixel_unshuffle(self.net.trunk(apply_g(X, g)), self.s) for g in range(8)]
        res = []
        for e in self.sh:
            full = torch.zeros(1, e["nb"], 2, device=X.device, dtype=X.dtype)
            for g, bi, l in e["ent"]:
                U = F.unfold(maps[g], (e["kh"], e["kw"]))
                full.index_add_(1, bi, e["head"](U[:, :, l].transpose(1, 2)))
            res.append(full[0] / 4.0)
        return res

    def params(self, Cpix, dtype):
        """Cpix (n^2, 3) float64 -> network bond parameters (N1, 8) in dtype."""
        n, s, nc = self.n, self.s, self.nc
        outs = self.forward(self.features(Cpix))
        Cd = Cpix.to(dtype)
        cp = cell_params(voigt_cells(Cd, n, s))
        kn1 = (Cd[:, 0] - Cd[:, 1]) / 2
        cellK = kn1.view(nc, s, nc, s).mean((1, 3)).reshape(-1)
        Kn = torch.zeros(self.N1, 8, device=Cpix.device, dtype=dtype)
        Tv = torch.zeros_like(Kn)
        for e, o in zip(self.sh, outs):
            o = o.to(dtype)
            p, q = e["p"], e["q"]
            kv = 0.5 * (cp[p, e["col"]] + cp[q, e["col"]])
            tv = 0.5 * (cp[p, 4] + cp[q, 4])
            K0 = 0.5 * (cellK[p] + cellK[q])
            kn = kv * torch.exp(o[:, 0])
            tt = tv + K0 * o[:, 1]
            Kn[p, e["k"]] = kn
            Kn[q, e["kr"]] = kn
            Tv[p, e["k"]] = tt
            Tv[q, e["kr"]] = tt
        return Kn, Tv


# ---------------------------------------------------------------------------------------------------------------------
# references
# ---------------------------------------------------------------------------------------------------------------------
def stored_ref(n, seed, s):
    """fine reference of the s-problem stored by el_run.py (block means at R = s) -> (6, ncs^2, 3)."""
    z = np.load(os.path.join(FIELDS, "comp_%d" % n, "comp_%d_%d_s%d_fine.npz" % (n, seed, s)))
    return np.stack([z["sig_" + ld].astype(np.float64) for ld in EP.LOADS], 0)


def fine_ref_gpu(prob, s, dev, tol=1e-12):
    """fine LPM of the s-problem by float64 CG from zero to ||r|| <= 1e-12 ||b||, block means at R = s."""
    n = prob["n"]
    P = GProblem2D(n, 1, dev, torch.float64, sb=s, engine="cbond", sizes=(6,))
    ph = torch.as_tensor(prob["phase"], device=dev)
    C = material(ph, float(prob["contrast"]), torch.float64)
    Kn, Tv = fine_params(P.op, C)
    u, its = P.cg.solve(Kn, Tv, tol, 6)
    sig = P.block_sig(P.stress(u, Kn, Tv), s)
    out = sig.cpu().numpy()
    del P
    torch.cuda.empty_cache()
    return out, its
