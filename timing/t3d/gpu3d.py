"""All-GPU building blocks of the 3D timing (torch environment, one CUDA device).

Every step of one analysis runs on the GPU, with the same implementation for every method:
  * matrix-free SC LPM operators (force law and computeStress of lin3d / coarse3d/torch_lpm3d.SCT, kept here as SCT for
    the checks).  SCF (slot layout): bond projections n_k.u by one small matmul, one gather for the neighbour
    projections, shell sums by slices, one gather per shell for the neighbour shell sums; SCB: every bond stored once;
    SCD ('cbond'): SCB in direction-major layout with coalesced gathers; SCC ('grid'): four fixed-stencil 3D
    convolutions on the full grid.  Arrays carry a ghost particle (last row, zero), so no padding copies are needed.
    The faster layout per model and solver is chosen once on a homogeneous specimen (Engine, GProblem);
  * bond parameters: fine LPM (two-end mean of the voxel parameters), Voigt rule (block-averaged stiffness), patch
    homogenisation (patch3d mathematics: the free particles of every (3s)^3 window, K_ff and the right-hand sides of the
    6 unit strains from geometry-only bond vectors, batched dense Cholesky, cell energy), bond network (voxel features,
    forward, Voigt bases, scatter to both bond ends);
  * solvers, all started from zero: CG without preconditioning (the LPM-C solverCG algorithm, the default) and
    block-Jacobi PCG (inverse 3x3 diagonal block of every particle).  Every load case stops at its first iteration
    with ||r|| <= tol ||b||;
    blocks of `check` iterations are replayed as one CUDA graph (PCGGraph) and the host tests for completion after
    every block.  The load cases are solved in groups whose size is chosen per model, solver and tolerance on a
    homogeneous specimen; converged load cases leave their group (GroupCG);
  * the stress-field error of the I8 definition (untimed).
Geometry-only data (lattices, load-case sets, window index maps, patch bond vectors, solver graphs, the operator layout
and the batching choice) are built once per size and not timed.
"""
import time
import numpy as np
import torch
import geom3d as G
import net3d as NT


def inv3(D):
    a, b, c = D[..., 0, 0], D[..., 0, 1], D[..., 0, 2]
    d, e, f = D[..., 1, 0], D[..., 1, 1], D[..., 1, 2]
    g, h, i = D[..., 2, 0], D[..., 2, 1], D[..., 2, 2]
    co00 = e * i - f * h
    co01 = -(d * i - f * g)
    co02 = d * h - e * g
    det = a * co00 + b * co01 + c * co02
    r0 = torch.stack([co00, -(b * i - c * h), b * f - c * e], -1)
    r1 = torch.stack([co01, a * i - c * g, -(a * f - c * d)], -1)
    r2 = torch.stack([co02, -(a * h - b * g), a * e - b * d], -1)
    return torch.stack([r0, r1, r2], -2) / det[..., None, None]


def _nn6(n):
    return torch.stack([n[:, 0] * n[:, 0], n[:, 1] * n[:, 1], n[:, 2] * n[:, 2], n[:, 1] * n[:, 2], n[:, 0] * n[:, 2],
                        n[:, 0] * n[:, 1]], 1)                       # (18, 6) xx yy zz yz xz xy


class SCT:
    """Reference operator (copy of coarse3d/torch_lpm3d.SCT, no ghost row); used by the checks only."""

    def __init__(self, lat, device, dtype):
        N = lat.N
        self.N = N
        nbr = lat.nbr.copy()
        nbr[nbr < 0] = N
        self.nbr = torch.as_tensor(nbr, device=device)
        self.valid = torch.as_tensor(lat.valid, device=device, dtype=dtype)
        self.ndir = torch.as_tensor(lat.ndir, device=device, dtype=dtype)
        self.slot = torch.arange(18, device=device)[None, :]
        self.shell = torch.as_tensor(G.SC_SHELL, device=device)
        full = lat.valid.sum(1) == 18
        of = np.where(full[:, None], 0.5, np.where(lat.valid[:, np.arange(18) ^ 1], 0.5, 1.0))
        self.stw = torch.as_tensor(of / lat.V * lat.l0[None, :] * lat.valid, device=device, dtype=dtype)
        self.nn6 = _nn6(self.ndir)

    def _pad(self, x):
        z = torch.zeros(x.shape[:-2] + (1, x.shape[-1]), device=x.device, dtype=x.dtype)
        return torch.cat([x, z], -2)

    def forces(self, u, Kn, Tv):
        up = self._pad(u)
        dL = ((u.unsqueeze(-2) - up[..., self.nbr, :]) * self.ndir).sum(-1) * self.valid
        TdL = Tv * dL
        S = torch.stack([dL[..., :6].sum(-1), dL[..., 6:].sum(-1)], -1)
        TS = torch.stack([TdL[..., :6].sum(-1), TdL[..., 6:].sum(-1)], -1)
        Si, TSi = S[..., self.shell], TS[..., self.shell]
        Sq = self._pad(Si)[..., self.nbr, self.slot]
        TSq = self._pad(TSi)[..., self.nbr, self.slot]
        return (2 * Kn * dL + 0.5 * (TSi + TSq) + 0.5 * Tv * (Si + Sq)) * self.valid

    def apply(self, u, Kn, Tv):
        return self.forces(u, Kn, Tv) @ self.ndir

    def stress(self, u, Kn, Tv):
        return (self.stw * self.forces(u, Kn, Tv)) @ self.nn6


class SCF:
    """Matrix-free SC operator, ghost-row layout: particle arrays have N1 = N + 1 rows, the last one a zero ghost that
    stands for missing neighbours.  apply(u) = K u for u (L, N1, 3); Kn, Tv (N1, 18), zero on missing bonds."""

    def __init__(self, lat, device, dtype):
        self.lat, self.dev, self.dt = lat, device, dtype
        N = lat.N
        self.N, self.N1 = N, N + 1
        nbr = np.full((N + 1, 18), N, np.int64)
        nbr[:N] = np.where(lat.valid, lat.nbr, N)
        valid = np.zeros((N + 1, 18), bool)
        valid[:N] = lat.valid
        self.nbr = torch.as_tensor(nbr, device=device)
        self.nbrA = self.nbr[:, :6].contiguous()
        self.nbrB = self.nbr[:, 6:].contiguous()
        self.gidx = (self.nbr * 18 + torch.arange(18, device=device)[None, :]).reshape(-1)
        self.valid = torch.as_tensor(valid, device=device, dtype=dtype)
        self.vA = self.valid[:, :6].contiguous()
        self.vB = self.valid[:, 6:].contiguous()
        self.ndir = torch.as_tensor(lat.ndir, device=device, dtype=dtype)
        self.ndirT = self.ndir.t().contiguous()
        self.nA, self.nB = self.ndir[:6].contiguous(), self.ndir[6:].contiguous()
        self.shell = torch.as_tensor(G.SC_SHELL, device=device)
        self.dirs = torch.as_tensor(G.DIR_OF_SLOT, device=device)
        self.opp = torch.as_tensor(np.arange(18) ^ 1, device=device)[None, :]
        full = lat.valid.sum(1) == 18
        of = np.where(full[:, None], 0.5, np.where(lat.valid[:, np.arange(18) ^ 1], 0.5, 1.0))
        stw = np.zeros((N + 1, 18))
        stw[:N] = of / lat.V * lat.l0[None, :] * lat.valid
        self.stw = torch.as_tensor(stw, device=device, dtype=dtype)
        self.nn6 = _nn6(self.ndir)
        self.s0 = self.valid[:, :6] @ self.ndir[:6]
        self.s1 = self.valid[:, 6:] @ self.ndir[6:]
        nob = np.zeros(N + 1, bool)
        nob[:N] = lat.valid.sum(1) == 0
        nob[N] = True
        self.nobond = torch.as_tensor(nob, device=device)

    def _forces(self, u, Kn, Tv):
        L = u.shape[0]
        P = u @ self.ndirT                                                          # (L, N1, 18): n_k . u_i
        dL = (P - P.reshape(L, -1)[:, self.gidx].view(L, self.N1, 18)) * self.valid
        TdL = Tv * dL
        S0, S1 = dL[..., :6].sum(-1), dL[..., 6:].sum(-1)
        T0, T1 = TdL[..., :6].sum(-1), TdL[..., 6:].sum(-1)
        FA = 2 * Kn[:, :6] * dL[..., :6] + 0.5 * self.vA * (T0[..., None] + T0[:, self.nbrA]) \
            + 0.5 * Tv[:, :6] * (S0[..., None] + S0[:, self.nbrA])
        FB = 2 * Kn[:, 6:] * dL[..., 6:] + 0.5 * self.vB * (T1[..., None] + T1[:, self.nbrB]) \
            + 0.5 * Tv[:, 6:] * (S1[..., None] + S1[:, self.nbrB])
        return FA, FB

    def apply(self, u, Kn, Tv):
        FA, FB = self._forces(u, Kn, Tv)
        return FA @ self.nA + FB @ self.nB

    def stress(self, u, Kn, Tv):
        FA, FB = self._forces(u, Kn, Tv)
        return (self.stw * torch.cat([FA, FB], -1)) @ self.nn6                      # (L, N1, 6)

    def block_inv(self, Kn, Tv):
        """inverse 3x3 diagonal blocks (N1, 3, 3); identity where a particle has no bond (ghost)."""
        Knp = Kn[self.nbr, self.opp]
        Tvp = Tv[self.nbr, self.opp]
        coef = (Kn + Knp + Tvp) * self.valid
        D = torch.einsum("na,ad,ae->nde", coef, self.ndir, self.ndir)
        for sl, s in ((slice(0, 6), self.s0), (slice(6, 18), self.s1)):
            T = (Tv[:, sl] * self.valid[:, sl]) @ self.ndir[sl]
            D = D + 0.5 * (T[:, :, None] * s[:, None, :] + s[:, :, None] * T[:, None, :])
        eye = torch.eye(3, device=D.device, dtype=D.dtype)
        D = torch.where(self.nobond[:, None, None], eye, D)
        return inv3(D)


class SCB:
    """The same operator with every bond stored once (forward slots 0, 2, ..., 16 = directions d): D(i, d) =
    n_d.(u_i - u_q), q = i + o_d; the backward slot of i in direction d is the forward bond of i - o_d.  Ghost-row
    layout as SCF; half the bond data of SCF."""

    def __init__(self, opf):
        self.N, self.N1, self.dev, self.dt = opf.N, opf.N1, opf.dev, opf.dt
        dev = opf.dev
        ar9 = torch.arange(9, device=dev)[None, :]
        qf = opf.nbr[:, 0::2]
        qb = opf.nbr[:, 1::2]
        self.gF = (qf * 9 + ar9).reshape(-1)
        self.gB = (qb * 9 + ar9).reshape(-1)
        self.qA, self.qB = qf[:, :3].contiguous(), qf[:, 3:].contiguous()
        self.vF = opf.valid[:, 0::2].contiguous()
        self.HvA, self.HvB = 0.5 * self.vF[:, :3], 0.5 * self.vF[:, 3:]
        self.nF = opf.ndir[0::2].contiguous()
        self.nFT = self.nF.t().contiguous()

    def prep(self, Kn, Tv):
        Kb, Tb = Kn[:, 0::2], Tv[:, 0::2]
        return ((2 * Kb[:, :3]).contiguous(), (2 * Kb[:, 3:]).contiguous(), Tb.contiguous(),
                (0.5 * Tb[:, :3]).contiguous(), (0.5 * Tb[:, 3:]).contiguous())

    def _g(self, X, idx):
        L = X.shape[0]
        return X.reshape(L, -1)[:, idx].view(L, self.N1, 9)

    def apply(self, u, P):
        K2A, K2B, Tb, HTA, HTB = P
        V = u @ self.nFT                                                            # (L, N1, 9): n_d . u_i
        D = (V - self._g(V, self.gF)) * self.vF
        E = Tb * D
        Ds = D + self._g(D, self.gB)
        Es = E + self._g(E, self.gB)
        S0, S1 = Ds[..., :3].sum(-1), Ds[..., 3:].sum(-1)
        T0, T1 = Es[..., :3].sum(-1), Es[..., 3:].sum(-1)
        FA = K2A * D[..., :3] + self.HvA * (T0[..., None] + T0[:, self.qA]) + HTA * (S0[..., None] + S0[:, self.qA])
        FB = K2B * D[..., 3:] + self.HvB * (T1[..., None] + T1[:, self.qB]) + HTB * (S1[..., None] + S1[:, self.qB])
        Fb = torch.cat([FA, FB], -1)
        return (Fb - self._g(Fb, self.gB)) @ self.nF


class SCD:
    """SCB in direction-major layout: bond arrays (L, 9, N1), vectors (L, 3, N1); every gather reads the neighbours of
    one direction, i.e. a shifted, contiguous row (coalesced)."""

    def __init__(self, opf):
        self.N, self.N1, self.dev, self.dt = opf.N, opf.N1, opf.dev, opf.dt
        N1 = opf.N1
        off = (torch.arange(9, device=opf.dev) * N1)[:, None]
        qf = opf.nbr[:, 0::2].t()                                                  # (9, N1)
        qb = opf.nbr[:, 1::2].t()
        self.gF = (qf + off).reshape(-1)
        self.gB = (qb + off).reshape(-1)
        self.qA, self.qB = qf[:3].reshape(-1), qf[3:].reshape(-1)
        self.vF = opf.valid[:, 0::2].t().contiguous()                               # (9, N1)
        self.HvA, self.HvB = (0.5 * self.vF[:3]).contiguous(), (0.5 * self.vF[3:]).contiguous()
        self.nF = opf.ndir[0::2].contiguous()                                       # (9, 3)
        self.nFT = self.nF.t().contiguous()

    def prep(self, Kn, Tv):
        Kb, Tb = Kn[:, 0::2].t(), Tv[:, 0::2].t()
        return ((2 * Kb[:3]).contiguous(), (2 * Kb[3:]).contiguous(), Tb.contiguous(),
                (0.5 * Tb[:3]).contiguous(), (0.5 * Tb[3:]).contiguous())

    def _g(self, X, idx, k):
        L = X.shape[0]
        return X.reshape(L, -1)[:, idx].view(L, k, self.N1)

    def apply(self, u, P):
        K2A, K2B, Tb, HTA, HTB = P
        V = torch.matmul(self.nF, u)                                                # (L, 9, N1)
        D = (V - self._g(V, self.gF, 9)) * self.vF
        E = Tb * D
        Ds = D + self._g(D, self.gB, 9)
        Es = E + self._g(E, self.gB, 9)
        S0, S1 = Ds[:, :3].sum(1), Ds[:, 3:].sum(1)
        T0, T1 = Es[:, :3].sum(1), Es[:, 3:].sum(1)
        FA = K2A * D[:, :3] + self.HvA * (T0[:, None] + self._g(T0, self.qA, 3))             + HTA * (S0[:, None] + self._g(S0, self.qA, 3))
        FB = K2B * D[:, 3:] + self.HvB * (T1[:, None] + self._g(T1, self.qB, 6))             + HTB * (S1[:, None] + self._g(S1, self.qB, 6))
        Fb = torch.cat([FA, FB], 1)
        return torch.matmul(self.nFT, Fb - self._g(Fb, self.gB, 9))


class SCC:
    """The same operator on a full regular grid by four fixed-stencil 3D convolutions (cuDNN) and three element-wise
    products.  Bond quantities live on the 9 forward directions d (slots 0, 2, ..., 16): D_d(i) = n_d.(u_i - u_{i+o_d})
    is the elongation of the bond from i to i + o_d, the backward slot of i in direction d is the forward bond of
    i - o_d.  Shell sums S_c, TS_c (convolution of D, Tv D), neighbour sums S_c(i) + S_c(i + o_d) (convolution), bond
    forces F_d = 2 Kn_d D_d + 1/2 (TS_c(i) + TS_c(i+o_d)) + 1/2 Tv_d (S_c(i) + S_c(i+o_d)), and
    (K u)_i = sum_d n_d (F_d(i) - F_d(i - o_d)) (convolution).  Grid layout (L, 3, m, m, m), x fastest."""

    def __init__(self, lat, device, dtype):
        m = lat.nx
        assert lat.ny == m and lat.nz == m and lat.N == m ** 3
        self.m, self.N, self.dev, self.dt = m, lat.N, device, dtype
        offs = G.SC_OFFS[0::2]                                            # (9, 3) forward offsets (x, y, z)
        nd = lat.ndir[0::2]                                               # (9, 3)
        sh = G.SC_SHELL[0::2]
        c = (1, 1, 1)

        def at(o, sgn=1):                                                 # kernel index (z, y, x) of offset sgn*o
            return (1 + sgn * o[2], 1 + sgn * o[1], 1 + sgn * o[0])
        W1 = np.zeros((9, 3, 3, 3, 3))
        W2 = np.zeros((2, 9, 3, 3, 3))
        W3 = np.zeros((9, 2, 3, 3, 3))
        W4 = np.zeros((3, 9, 3, 3, 3))
        for d in range(9):
            o = offs[d]
            W1[(d, slice(None)) + c] += nd[d]
            W1[(d, slice(None)) + at(o)] -= nd[d]
            W2[(sh[d], d) + c] += 1.0
            W2[(sh[d], d) + at(o, -1)] += 1.0
            W3[(d, sh[d]) + c] += 1.0
            W3[(d, sh[d]) + at(o)] += 1.0
            W4[(slice(None), d) + c] += nd[d]
            W4[(slice(None), d) + at(o, -1)] -= nd[d]
        T = lambda x: torch.as_tensor(x, device=device, dtype=dtype)     # noqa: E731
        self.W1, self.W2, self.W3, self.W4 = T(W1), T(W2), T(W3), T(W4)
        self.Mv = T(lat.valid[:, 0::2].T.reshape(9, m, m, m))            # bond i -> i + o_d exists
        self.HMv = 0.5 * self.Mv

    def grid(self, x):
        """(L, N1, k) particle layout -> (L, k, m, m, m)."""
        m = self.m
        return x[:, :self.N].permute(0, 2, 1).reshape(x.shape[0], x.shape[2], m, m, m)

    def slots(self, g):
        """(L, k, m, m, m) -> (L, N1, k) with a zero ghost row."""
        L, k = g.shape[:2]
        out = g.reshape(L, k, self.N).permute(0, 2, 1)
        return torch.cat([out, torch.zeros(L, 1, k, device=g.device, dtype=g.dtype)], 1)

    def prep(self, Kn, Tv):
        m = self.m
        Knb = Kn[:self.N, 0::2].t().reshape(9, m, m, m)
        Tvb = Tv[:self.N, 0::2].t().reshape(9, m, m, m)
        return (2 * Knb).contiguous(), (0.5 * Tvb).contiguous(), Tvb.contiguous()

    def apply(self, u, P):
        K2, HT, Tb = P
        F_ = torch.nn.functional.conv3d
        D = F_(u, self.W1, padding=1) * self.Mv
        S = F_(D, self.W2, padding=1)
        TS = F_(Tb * D, self.W2, padding=1)
        Bs = F_(S, self.W3, padding=1)
        A = F_(TS, self.W3, padding=1)
        Fb = torch.addcmul(torch.addcmul(K2 * D, self.HMv, A), HT, Bs)
        return F_(Fb, self.W4, padding=1)


# ---------------------------------------------------------------------------------------------------------------------
# solver: CG / block-Jacobi PCG of all load cases, CUDA graph of `check` iterations
# ---------------------------------------------------------------------------------------------------------------------
class Engine:
    """How a solver graph applies K: 'slot' (SCF, vectors (L, N1, 3)), 'bond' (SCB, same layout, half the bond data) or
    'grid' (SCC, vectors (L, 3, m, m, m), full regular lattices only)."""

    def __init__(self, kind, opf, opb=None, opc=None, opd=None):
        self.kind, self.opf = kind, opf
        self.op = {"slot": None, "bond": opb, "grid": opc, "cbond": opd}[kind]
        self.dims = (1, 2, 3, 4) if kind == "grid" else (1, 2)

    def vshape(self, L):
        if self.kind == "cbond":
            return (L, 3, self.opf.N1)
        return (L, 3) + (self.op.m,) * 3 if self.kind == "grid" else (L, self.opf.N1, 3)

    def prep(self, Kn, Tv):
        return (Kn, Tv) if self.kind == "slot" else self.op.prep(Kn, Tv)

    def apply(self, v, P):
        return self.opf.apply(v, *P) if self.kind == "slot" else self.op.apply(v, P)

    def to(self, x):
        if self.kind == "cbond":
            return x.transpose(1, 2).contiguous()
        return self.op.grid(x) if self.kind == "grid" else x

    def back(self, x):
        if self.kind == "cbond":
            return x.transpose(1, 2)
        return self.op.slots(x) if self.kind == "grid" else x

    def mi(self, Mi):
        if self.kind == "cbond":
            return Mi.permute(1, 2, 0).contiguous()
        if self.kind != "grid":
            return Mi
        m = self.op.m
        return Mi[:self.op.N].permute(1, 2, 0).reshape(3, 3, m, m, m)

    def mshape(self):
        if self.kind == "cbond":
            return (3, 3, self.opf.N1)
        return (3, 3) + (self.op.m,) * 3 if self.kind == "grid" else (self.opf.N1, 3, 3)

    def prec(self, Mi, v, fr):
        if self.kind in ("grid", "cbond"):
            return (Mi[None] * v[:, None]).sum(2) * fr
        return (Mi @ v.unsqueeze(-1)).squeeze(-1) * fr


class PCGGraph:
    """Batched CG (prec None) or PCG from zero for up to L load cases of one problem size.  Static buffers; `check`
    iterations are captured once as a CUDA graph and replayed.  apply(v) -> K v (unmasked); prec(r, fr) -> z, zero on
    fixed particles.  Every load case stops at its first iteration with ||r|| <= tol ||b|| and is frozen there; unused
    slots stay inactive."""

    def __init__(self, L, vshape, frshape, dims, apply, prec, check, dev, dt):
        self.L, self.dims, self.apply, self.prec, self.check = L, dims, apply, prec, check
        self.fr = torch.zeros(frshape, device=dev, dtype=dt)
        self.x = torch.zeros(vshape, device=dev, dtype=dt)
        self.r = torch.zeros_like(self.x)
        self.p = torch.zeros_like(self.x)
        self.rz = torch.ones(L, device=dev, dtype=dt)
        self.thr = torch.zeros(L, device=dev, dtype=dt)
        self.act = torch.zeros(L, device=dev, dtype=torch.bool)
        self.its = torch.zeros(L, device=dev, dtype=torch.long)
        self.it = torch.zeros((), device=dev, dtype=torch.long)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                self._body()
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            for _ in range(check):
                self._body()
        torch.cuda.synchronize()

    def _b(self, a):
        return a.view((-1,) + (1,) * len(self.dims))

    def _z(self, r):
        return self.prec(r, self.fr) if self.prec is not None else r

    def _body(self):
        Ap = self.apply(self.p) * self.fr
        pAp = (self.p * Ap).sum(self.dims)
        alpha = self._b(torch.where(self.act, self.rz / pAp, torch.zeros_like(pAp)))
        self.x.add_(alpha * self.p)
        self.r.sub_(alpha * Ap)
        self.it.add_(1)
        conv = self.act & (self.r.square().sum(self.dims).sqrt() <= self.thr)
        self.its.copy_(torch.where(conv, self.it, self.its))
        self.act.logical_and_(~conv)
        z = self._z(self.r)
        rz2 = (self.r * z).sum(self.dims)
        beta = torch.where(self.act, rz2 / self.rz, torch.zeros_like(rz2))
        self.rz.copy_(torch.where(self.act, rz2, self.rz))
        self.p.mul_(self._b(beta)).add_(z)

    def load(self, b, fr, tol):
        """start from x = 0 for k <= L load cases: right-hand sides b (k, ...), free masks fr (k, ...)."""
        k = b.shape[0]
        self.fr.zero_()
        self.fr[:k].copy_(fr)
        self.x.zero_()
        self.r.zero_()
        self.r[:k].copy_(b)
        z = self._z(self.r)
        self.p.copy_(z)
        self.rz.copy_((self.r * z).sum(self.dims))
        self.thr.zero_()
        self.thr[:k].copy_(tol * b.square().sum(self.dims).sqrt())
        self.act.zero_()
        self.act[:k] = True
        self.its.zero_()
        self.it.zero_()

    def take(self, src, keep):
        """continue the active load cases `keep` (slot indices of graph src, tensor) in this smaller graph."""
        k = keep.numel()
        for nm in ("x", "r", "p", "fr"):
            d = getattr(self, nm)
            d.zero_()
            d[:k].copy_(getattr(src, nm)[keep])
        self.rz.fill_(1.0)
        self.rz[:k].copy_(src.rz[keep])
        self.thr.zero_()
        self.thr[:k].copy_(src.thr[keep])
        self.act.zero_()
        self.act[:k].copy_(src.act[keep])
        self.its.zero_()
        self.its[:k].copy_(src.its[keep])
        self.it.copy_(src.it)


class GroupCG:
    """Batching of the load cases of one problem: groups of B consecutive load cases are solved one after another;
    inside a group, converged load cases leave the batch and the others continue in the graph of the smallest captured
    size that holds them.  The arithmetic of every load case is that of its own (P)CG."""

    def __init__(self, sizes, vshape, frshape, dims, apply, prec, check, dev, dt):
        self.args = (vshape, tuple(frshape), dims, apply, prec, check, dev, dt)
        self.check = check
        self.g = {}
        self.add(sizes)

    def add(self, sizes):
        vshape, frshape, dims, apply, prec, check, dev, dt = self.args
        for L in sizes:
            if L not in self.g:
                self.g[L] = PCGGraph(L, vshape(L), (L,) + frshape, dims, apply, prec, check, dev, dt)
        self.sizes = sorted(self.g)

    def _fit(self, k):
        return self.g[min(s for s in self.sizes if s >= k)]

    @staticmethod
    def _store(G, js, slots, X, its):
        if js:
            jt = torch.tensor(js, device=X.device)
            ct = torch.tensor([slots[j] for j in js], device=X.device)
            X[ct] = G.x[jt]
            its[ct] = G.its[jt]

    def run(self, rhs, nL, tol, B, maxit=200000):
        """rhs(c0, c1) -> (b, fr) of load cases c0 .. c1-1; returns x (nL, ...) and iterations (nL,)."""
        X, its = None, None
        for c0 in range(0, nL, B):
            c1 = min(c0 + B, nL)
            b, fr = rhs(c0, c1)
            if X is None:
                X = torch.zeros((nL,) + tuple(b.shape[1:]), device=b.device, dtype=b.dtype)
                its = torch.zeros(nL, device=b.device, dtype=torch.long)
            G = self._fit(c1 - c0)
            G.load(b, fr, tol)
            slots = list(range(c0, c1))
            k = 0
            while True:
                G.graph.replay()
                k += self.check
                if k >= maxit:
                    break
                act = G.act[:len(slots)].tolist()
                na = sum(act)
                if na == 0:
                    break
                S = self._fit(na)
                if S.L < G.L:
                    self._store(G, [j for j in range(len(slots)) if not act[j]], slots, X, its)
                    keep = [j for j in range(len(slots)) if act[j]]
                    S.take(G, torch.tensor(keep, device=b.device))
                    slots = [slots[j] for j in keep]
                    G = S
            self._store(G, list(range(len(slots))), slots, X, its)
        return X, its


class CGSolver:
    """CG (precond False, the LPM-C solverCG algorithm) or block-Jacobi PCG for the load cases of one problem, with one
    operator layout (Engine) and a batching strategy (GroupCG)."""

    def __init__(self, eng, free, up, precond, check, sizes=(9,)):
        self.eng, self.precond = eng, precond
        opf = eng.opf
        dev, dt = opf.dev, opf.dt
        self.fr = eng.to(free[..., None]).contiguous()
        self.up = eng.to(up).contiguous()
        z18 = torch.zeros(opf.N1, 18, device=dev, dtype=dt)
        self.par = [torch.zeros_like(x) for x in eng.prep(z18, z18)]
        self.Mi = torch.zeros(eng.mshape(), device=dev, dtype=dt) if precond else None
        prec = (lambda v, fr: eng.prec(self.Mi, v, fr)) if precond else None
        self.group = GroupCG(sizes, eng.vshape, self.fr.shape[1:], eng.dims, lambda v: eng.apply(v, self.par), prec,
                             check, dev, dt)

    def set_params(self, Kn, Tv):
        for d, s in zip(self.par, self.eng.prep(Kn, Tv)):
            d.copy_(s)
        if self.precond:
            self.Mi.copy_(self.eng.mi(self.eng.opf.block_inv(Kn, Tv)))

    def rhs(self, c0, c1):
        fr = self.fr[c0:c1]
        return -self.eng.apply(self.up[c0:c1], self.par) * fr, fr

    def solve(self, Kn, Tv, tol, B, maxit=200000):
        self.set_params(Kn, Tv)
        X, its = self.group.run(self.rhs, self.fr.shape[0], tol, B, maxit)
        return self.eng.back(self.up + X), its

    def time_per_iteration(self, Kn, Tv, reps=6):
        """time per iteration of the largest graph (all its load cases active, tolerance 0)."""
        import time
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
class GProblem:
    """Lattice and the 9 load cases of one model on the GPU: fine (n^3 voxel particles) or coarse (nc^3, s = 2).
    Solvers: 'cg' (default, LPM-C) and 'bj' (block-Jacobi PCG).  Chosen once per size (set-up, not timed): the fastest
    operator layout per solver, and per solver and tolerance the fastest batching of the load cases on a homogeneous
    specimen (groups of 1, 3 or 9 load cases)."""

    def __init__(self, n, coarse, dev, dtype, s=2, solvers=("cg",), check=5, engine="auto", sizes=(1, 3, 9)):
        self.n, self.s, self.coarse = n, s, coarse
        self.dev, self.dt = dev, dtype
        nc = n // s
        self.nc, self.Nc = nc, nc ** 3
        if coarse:
            lat = G.LatticeGeom(nc, nc, nc, float(s))
            IJK = lat.ijk
        else:
            lat = G.LatticeGeom(n, n, n, 1.0)
            IJK = lat.ijk // s
        self.lat = lat
        self.op = SCF(lat, dev, dtype)
        N = lat.N
        fr = np.zeros((len(G.LOADS), N + 1))
        ups = np.zeros((len(G.LOADS), N + 1, 3))
        for l, ld in enumerate(G.LOADS):
            fixed, up, _ = G.prescribed(ld, lat.x, IJK, (nc,) * 3, s)
            fr[l, :N] = ~fixed
            ups[l, :N] = np.where(fixed[:, None], up, 0.0)
        self.free = torch.as_tensor(fr, device=dev, dtype=dtype)                     # (9, N1), ghost 0
        self.up = torch.as_tensor(ups, device=dev, dtype=dtype)                      # (9, N1, 3)
        latc = G.LatticeGeom(nc, nc, nc, s)
        self.freecell = torch.as_tensor(np.array([~G.prescribed(ld, latc.x, latc.ijk, (nc,) * 3, s)[0]
                                                  for ld in G.LOADS]), device=dev)    # (9, Nc)
        self.cid = None
        if not coarse:
            self.cid = torch.as_tensor((IJK[:, 2] * nc + IJK[:, 1]) * nc + IJK[:, 0], device=dev)
        self.opb = SCB(self.op)
        self.opc = SCC(lat, dev, dtype) if lat.N == lat.nx * lat.ny * lat.nz else None
        self.opd = SCD(self.op)
        # homogeneous specimen (matrix material) for the set-up choices
        Ch = material(torch.zeros(n ** 3, device=dev, dtype=torch.int8), 1.0, 0.2, dtype)
        self.Kh, self.Th = voigt_params(self.op, Ch, n, s) if coarse else fine_params(self.op, Ch)
        kinds = [k for k in ("slot", "bond", "cbond", "grid") if (k != "grid" or self.opc is not None)]
        if engine != "auto":
            kinds = [engine]
        self.cg, self.engine_times = {}, {}
        for sv in [x for x in solvers if x in ("cg", "bj")]:
            best = None
            for k in kinds:
                S = CGSolver(Engine(k, self.op, self.opb, self.opc, self.opd), self.free, self.up, sv == "bj", check,
                             sizes=(max(sizes),))
                tk = S.time_per_iteration(self.Kh, self.Th) if len(kinds) > 1 else 0.0
                self.engine_times[(sv, k)] = tk
                if best is None or tk < best[0]:
                    best = (tk, k, S)
                else:
                    del S
            best[2].group.add(sizes)
            self.cg[sv] = best[2]
            torch.cuda.empty_cache()
        self.engines = {sv: S.eng.kind for sv, S in self.cg.items()}
        self.batches, self.batch_times = {}, {}

    def batch(self, solver, tol, reps=3):
        """fastest batching for (solver, tol) on the homogeneous specimen (chosen once, not timed)."""
        key = (solver, float(tol))
        if key not in self.batches:
            cands = tuple(sorted(self.cg[solver].group.sizes))
            best = None
            for B in cands:
                ts = []
                for _ in range(reps):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    self.solve(solver, self.Kh, self.Th, tol, B=B)
                    torch.cuda.synchronize()
                    ts.append(time.perf_counter() - t0)
                self.batch_times[(solver, float(tol), B)] = min(ts)
                if best is None or min(ts) < best[0]:
                    best = (min(ts), B)
            self.batches[key] = best[1]
        return self.batches[key]

    def solve(self, solver, Kn, Tv, tol, B=None):
        """u (9, N1, 3) and iterations (9,) of the 9 load cases."""
        if B is None:
            B = self.batch(solver, tol)
        return self.cg[solver].solve(Kn, Tv, tol, B)

    def stress(self, u, Kn, Tv):
        return self.op.stress(u, Kn, Tv)

    def block_mean(self, sig):
        out = torch.zeros(sig.shape[0], self.Nc, sig.shape[2], device=sig.device, dtype=sig.dtype)
        out.index_add_(1, self.cid, sig)
        return out / self.s ** 3

    def field_error(self, sig, ref):
        """I8 stress-field error, mean over the 9 load cases; sig (9, N1, 6); ref (9, Nc, 6) float64 on the device."""
        sg = sig[:, :self.op.N]
        sg = (sg if self.coarse else self.block_mean(sg)).double()
        e = []
        for l in range(sg.shape[0]):
            m = self.freecell[l]
            e.append(float(torch.linalg.norm((sg[l] - ref[l])[m]) / torch.linalg.norm(ref[l][m])))
        return float(np.mean(e)), e


# ---------------------------------------------------------------------------------------------------------------------
# materials and classical bond parameters (outputs in the ghost-row layout (N1, 18))
# ---------------------------------------------------------------------------------------------------------------------
def material(ph, contrast, nu_i, dtype):
    """voxel (C11, C12, C44) (n^3, 3) of the I8 two-phase material (matrix E = 1, nu = 0.2)."""
    one = torch.ones((), device=ph.device, dtype=dtype)
    E = torch.where(ph == 1, contrast * one, one)
    nu = torch.where(ph == 1, nu_i * one, 0.2 * one)
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))
    return torch.stack([lam + 2 * mu, lam, mu], -1)


def sc_params(C, r):
    return torch.stack([r * (C[..., 0] - C[..., 1] - C[..., 2]), r * C[..., 2], r * (C[..., 1] - C[..., 2]) / 18.0], -1)


def _ghost(x):
    return torch.cat([x, torch.zeros(1, x.shape[1], device=x.device, dtype=x.dtype)], 0)


def fine_params(op, Cv):
    """two-end mean of the voxel SC parameters (geom3d.bond_params_two_end_mean)."""
    pp = _ghost(sc_params(Cv, 0.5))
    sh = op.shell[None, :]
    Kn = 0.5 * (pp[:, sh[0]] + pp[op.nbr, sh]) * op.valid
    Tv = 0.5 * (pp[:, 2:3] + pp[op.nbr, 2]) * op.valid
    return Kn, Tv


def iso_C66(C3):
    N = C3.shape[0]
    C = torch.zeros(N, 6, 6, device=C3.device, dtype=C3.dtype)
    C[:, :3, :3] = C3[:, 1][:, None, None]
    i3 = torch.arange(3, device=C3.device)
    C[:, i3, i3] = C3[:, 0][:, None]
    C[:, i3 + 3, i3 + 3] = C3[:, 2][:, None]
    return C


def cell_params(C, r):
    """geom3d.cell_params_from_C66: per-cell (9 direction Kn, Tv) of the generalised SC map, (Nc, 10)."""
    def c(a, b):
        return C[:, a - 1, b - 1]
    T = (c(1, 2) - c(6, 6) + c(1, 3) - c(5, 5) + c(2, 3) - c(4, 4)) / 3.0
    return torch.stack([r * (c(1, 1) - c(5, 5) - c(6, 6) - T), r * (c(2, 2) - c(4, 4) - c(6, 6) - T),
                        r * (c(3, 3) - c(4, 4) - c(5, 5) - T),
                        r * (c(6, 6) + 0.5 * (c(1, 6) + c(2, 6))), r * (c(6, 6) - 0.5 * (c(1, 6) + c(2, 6))),
                        r * (c(5, 5) + 0.5 * (c(1, 5) + c(3, 5))), r * (c(5, 5) - 0.5 * (c(1, 5) + c(3, 5))),
                        r * (c(4, 4) + 0.5 * (c(2, 4) + c(3, 4))), r * (c(4, 4) - 0.5 * (c(2, 4) + c(3, 4))),
                        r * T / 18.0], 1)


def bond_from_cells(op, cp):
    """geom3d.bond_params_from_cells: two-end mean of per-cell parameters (Nc, 10) -> Kn, Tv (N1, 18)."""
    cpp = _ghost(cp)
    d = op.dirs[None, :]
    Kn = 0.5 * (cpp[:, op.dirs] + cpp[op.nbr, d]) * op.valid
    Tv = 0.5 * (cpp[:, 9:10] + cpp[op.nbr, 9]) * op.valid
    return Kn, Tv


def voigt_params(opc, Cv, n, s):
    nc = n // s
    C3 = Cv.view(nc, s, nc, s, nc, s, 3).mean((1, 3, 5)).reshape(-1, 3)
    return bond_from_cells(opc, cell_params(iso_C66(C3), s / 2.0))


# ---------------------------------------------------------------------------------------------------------------------
# patch homogenisation (patch3d) on the GPU
# ---------------------------------------------------------------------------------------------------------------------
class GPatch:
    """patch3d.patch_C for all cells at once.  Window = cell + s voxels on every side ((3s)^3, reflect-padded at the
    domain boundary), the two outer voxel layers prescribed affine for the 6 unit strains, the interior relaxed, C from
    the energy of the cell particles.  With the bond vectors g_ik (d dL_ik / d u_free) the stiffness of the free
    particles is K_ff = sum_i g_i^T H_i g_i, H_i = diag(Kn_i) + 1/2 sum_c (t_c 1_c^T + 1_c t_c^T), the Hessian of the
    particle energy (patch3d._assemble)."""

    def __init__(self, n, s, dev, dtype, ring=2, chunk=8192):
        self.n, self.s, self.dev, self.dt, self.chunk = n, s, dev, dtype, chunk
        nc = n // s
        self.nc, self.Nc = nc, nc ** 3
        W = 3 * s
        lat = G.LatticeGeom(W, W, W, 1.0)
        ijk, nbr, valid, ndir = lat.ijk, lat.nbr, lat.valid, lat.ndir
        fixed = np.any((ijk < ring) | (ijk >= W - ring), 1)
        free = np.nonzero(~fixed)[0]
        nf3 = 3 * len(free)
        fidx = -np.ones(lat.N, np.int64)
        fidx[free] = np.arange(len(free))
        q0 = np.where(valid, nbr, 0)
        rel = (~fixed) | np.any(valid & ~fixed[q0], 1)                  # free, or bonded to a free particle
        R = np.nonzero(rel)[0]
        g = np.zeros((len(R), 18, nf3))
        for a, i in enumerate(R):
            for k in range(18):
                if not valid[i, k]:
                    continue
                q = nbr[i, k]
                if fidx[i] >= 0:
                    g[a, k, 3 * fidx[i]:3 * fidx[i] + 3] += ndir[k]
                if fidx[q] >= 0:
                    g[a, k, 3 * fidx[q]:3 * fidx[q] + 3] -= ndir[k]
        xl = (ijk + 0.5 - 1.5 * s).astype(np.float64)
        UA = np.stack([G.affine_disp(xl, G.unit_strain(k)) for k in range(6)], 0)
        UA[:, ~fixed] = 0.0                                              # prescribed part only
        dLfix = ((UA[:, R][:, :, None, :] - UA[:, q0[R]]) * ndir[None, None]).sum(-1) * valid[R][None]   # (6, |R|, 18)
        cell = np.all((ijk >= s) & (ijk < 2 * s), 1)
        cR = np.array([a for a, i in enumerate(R) if cell[i]])
        msk = np.stack([G.SC_SHELL == 0, G.SC_SHELL == 1], 0).astype(np.float64)       # (2, 18)
        nz = np.nonzero(np.abs(g).sum(2) > 0)
        GG = np.einsum("bp,bq->bpq", g[nz], g[nz]).reshape(len(nz[0]), nf3 * nf3)

        def T(x, dt=dtype):
            return torch.as_tensor(x, device=dev, dtype=dt)
        self.nf3, self.nR = nf3, len(R)
        self.R, self.qR = T(R, torch.long), T(q0[R], torch.long)
        self.validR = T(valid[R])
        self.shell = T(G.SC_SHELL, torch.long)
        self.ar18 = torch.arange(18, device=dev)
        self.g = T(g)
        self.gm = T(np.einsum("akp,ck->akcp", g, msk))                                 # (|R|, 18, 2, nf3)
        self.A = T(np.einsum("akp,ck->acp", g, msk))                                   # (|R|, 2, nf3)
        self.nz_a, self.nz_k = T(nz[0], torch.long), T(nz[1], torch.long)
        self.GG = T(GG)
        self.dLfix = T(dLfix)
        self.cR = T(cR, torch.long)
        self.dLfix_c = T(dLfix[:, cR])
        self.g_c = T(g[cR])
        self.Vc = float(s ** 3)
        # voxel index of every window particle (reflect padding folded into the index)
        kk, jj, ii = np.meshgrid(np.arange(nc), np.arange(nc), np.arange(nc), indexing="ij")
        starts = np.stack([kk.ravel(), jj.ravel(), ii.ravel()], 1) * s                 # (Nc, 3) (k, j, i)
        off = np.stack(np.meshgrid(np.arange(W), np.arange(W), np.arange(W), indexing="ij"), -1).reshape(-1, 3)
        t = starts[:, None, :] + off[None] - s                                         # unpadded (k, j, i)
        t = np.where(t < 0, -t, np.where(t >= n, 2 * (n - 1) - t, t))
        self.gidx = T((t[..., 0] * n + t[..., 1]) * n + t[..., 2], torch.long)        # (Nc, W^3)

    def _Hx(self, Kn, Tv, x):
        """(H x)_k = Kn_k x_k + 1/2 (Tv_k S_c(k) + TS_c(k)); Kn, Tv (m, P, 18), x (m or 1, 6, P, 18)."""
        Kn, Tv = Kn[:, None], Tv[:, None]
        Tx = Tv * x
        S = torch.stack([x[..., :6].sum(-1), x[..., 6:].sum(-1)], -1)[..., self.shell]
        TS = torch.stack([Tx[..., :6].sum(-1), Tx[..., 6:].sum(-1)], -1)[..., self.shell]
        return Kn * x + 0.5 * (Tv * S + TS)

    def cells_C(self, pp):
        """pp (n^3, 3) voxel SC parameters (Kn1, Kn2, Tv) -> per-cell homogenised C (Nc, 6, 6)."""
        C = torch.empty(self.Nc, 6, 6, device=self.dev, dtype=self.dt)
        sh = self.shell
        for c0 in range(0, self.Nc, self.chunk):
            gi = self.gidx[c0:c0 + self.chunk]
            m = gi.shape[0]
            Pr = pp[gi[:, self.R]]                                                     # (m, |R|, 3)
            Pq = pp[gi[:, self.qR]]                                                    # (m, |R|, 18, 3)
            Kn = 0.5 * (Pr[:, :, sh] + Pq[:, :, self.ar18, sh]) * self.validR
            Tv = 0.5 * (Pr[:, :, 2:3] + Pq[..., 2]) * self.validR
            K = (Kn[:, self.nz_a, self.nz_k] @ self.GG).view(m, self.nf3, self.nf3)
            Bt = torch.einsum("mak,akcp->macp", Tv, self.gm)
            K2 = torch.einsum("macp,acq->mpq", Bt, self.A)
            K = K + 0.5 * (K2 + K2.transpose(1, 2))
            y = self._Hx(Kn, Tv, self.dLfix[None])                                     # (m, 6, |R|, 18)
            B = -torch.einsum("akp,mjak->mpj", self.g, y)                              # (m, nf3, 6)
            L, _ = torch.linalg.cholesky_ex(K)
            X = torch.cholesky_solve(B, L)
            dLc = self.dLfix_c[None] + torch.einsum("ikp,mpj->mjik", self.g_c, X)       # (m, 6, ncell, 18)
            yc = self._Hx(Kn[:, self.cR], Tv[:, self.cR], dLc)
            C[c0:c0 + m] = torch.einsum("mjik,mlik->mjl", dLc, yc) / self.Vc
        return C

    def params(self, opc, Cv):
        return bond_from_cells(opc, cell_params(self.cells_C(sc_params(Cv, 0.5)), self.s / 2.0))


# ---------------------------------------------------------------------------------------------------------------------
# bond network on the GPU
# ---------------------------------------------------------------------------------------------------------------------
class GNet:
    """I8 BondNet (fp32, TF32 off): voxel features, forward, Kn = Kn_V exp(o1), Tv = Tv_V + Kn_V o2 at both bond ends."""

    def __init__(self, fn, n, s, dev):
        self.n, self.s, self.nc, self.dev = n, s, n // s, dev
        net = NT.BondNet(s)
        net.load_state_dict(torch.load(fn, map_location="cpu"))
        self.net = net.to(dev).eval()
        gw = self.net.windows(self.nc, dev)
        lat_c = G.LatticeGeom(self.nc, self.nc, self.nc, s)
        self.idx = []
        for g in gw:
            b = g["bonds"]
            q = lat_c.nbr[b[:, 0], b[:, 1]]
            self.idx.append(tuple(torch.as_tensor(x, device=dev) for x in (b[:, 0], b[:, 1], q, b[:, 1] ^ 1)))
        self.P = 2 * s
        self.npd = n + 2 * self.P

    def features(self, ph, contrast, nu_i):
        """net3d.voxel_features on the GPU (float64 maths, float32 output)."""
        n, P = self.n, self.P
        one = torch.ones((), device=ph.device, dtype=torch.float64)
        E = torch.where(ph == 1, contrast * one, one)
        nu = torch.where(ph == 1, nu_i * one, 0.2 * one)
        mu = E / (2 * (1 + nu))
        lam = E * nu / ((1 + nu) * (1 - 2 * nu))
        X = torch.zeros(1, 3, self.npd, self.npd, self.npd, device=ph.device, dtype=torch.float32)
        X[0, 2] = 1.0
        X[0, 0, P:P + n, P:P + n, P:P + n] = torch.log(mu / mu.mean()).view(n, n, n)
        X[0, 1, P:P + n, P:P + n, P:P + n] = ((lam - mu) / (18 * mu)).view(n, n, n)
        X[0, 2, P:P + n, P:P + n, P:P + n] = 0.0
        return X

    def params(self, ph, contrast, nu_i, KnV, TvV):
        """KnV, TvV: Voigt bond parameters (N1, 18) -> network bond parameters (N1, 18)."""
        outs = self.net(self.features(ph, contrast, nu_i), self.nc)
        Kn = torch.zeros_like(KnV)
        Tv = torch.zeros_like(TvV)
        for (p, k, q, kr), o in zip(self.idx, outs):
            o = o[0].to(KnV.dtype)
            kv, tv = KnV[p, k], TvV[p, k]
            kn = kv * torch.exp(o[:, 0])
            tt = tv + kv * o[:, 1]
            Kn[p, k] = kn
            Kn[q, kr] = kn
            Tv[p, k] = tt
            Tv[q, kr] = tt
        return Kn, Tv
