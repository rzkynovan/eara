"""Aggregation rules, Aggregation Exposure, EARA (Algorithm 1), DP baselines,
and Renyi-DP accounting.

Every rule returns (delta, omega): the aggregated update and the influence
weight omega_j >= 0 (sum 1) of each of its inputs (Section III-D).
"""
import itertools
import math
import numpy as np
import torch

ALPHA_GRID = [1.5] + list(range(2, 65))  # alpha' in {1.5, 2, 3, ..., 64}


# ---------------------------------------------------------------- base rules
def fedavg(H, p=None):
    m = H.shape[0]
    p = torch.full((m,), 1.0 / m) if p is None else p / p.sum()
    return (p[:, None] * H).sum(0), p.clone()


def krum(H, f):
    """Eq. (2): input with the smallest sum of squared distances to its m-f-2
    nearest other inputs. Ties go to the smallest index."""
    m = H.shape[0]
    nb = m - f - 2
    assert nb >= 1, f"Krum needs m >= f + 3 (m={m}, f={f})"
    D = torch.cdist(H, H).pow(2)
    D.fill_diagonal_(float("inf"))
    scores = D.topk(nb, dim=1, largest=False).values.sum(1)
    j = int(torch.argmin(scores))
    omega = torch.zeros(m)
    omega[j] = 1.0
    return H[j].clone(), omega


LAST_MEDIAN_NORM = {}


def median(H):
    """Coordinate-wise lower median [h]_(ceil(m/2)); every output coordinate
    equals the value of exactly one input (stable sort breaks ties by index).
    omega_j = share of coordinates taken from input j (count definition). The
    norm definition, omega_j = ||Delta restricted to j's coordinates||^2 / ||Delta||^2,
    is stored in LAST_MEDIAN_NORM["omega"] for the SQ2 comparison (reviewer #36)."""
    m, d = H.shape
    r = math.ceil(m / 2) - 1
    vals, idx = torch.sort(H, dim=0, stable=True)
    src = idx[r]
    omega = torch.bincount(src, minlength=m).float() / d
    v2 = vals[r] ** 2
    LAST_MEDIAN_NORM["omega"] = torch.bincount(src, weights=v2, minlength=m).float() / (v2.sum() + 1e-30)
    return vals[r].clone(), omega


def smea(H, f):
    """Smallest maximum eigenvalue averaging (Allouah et al., ICML 2023):
    average of the size m-f subset whose empirical covariance has the smallest
    largest eigenvalue (computed through the centred Gram matrix)."""
    m = H.shape[0]
    s = m - f
    G = H @ H.T
    best, best_set = None, None
    for S in itertools.combinations(range(m), s):
        S = list(S)
        Gs = G[S][:, S]
        J = torch.eye(s) - 1.0 / s
        lam = torch.linalg.eigvalsh(J @ Gs @ J / s)[-1]
        if best is None or lam < best:
            best, best_set = lam, S
    omega = torch.zeros(m)
    omega[best_set] = 1.0 / s
    return H[best_set].mean(0), omega


def nnm(H, f):
    """Nearest-neighbor mixing (Allouah et al., AISTATS 2023): replace each
    input by the mean of its m-f nearest inputs (itself included).
    Returns the mixed inputs and the mixing matrix M (mixed = M @ H)."""
    m = H.shape[0]
    D = torch.cdist(H, H)
    nn_idx = D.topk(m - f, dim=1, largest=False).indices
    M = torch.zeros(m, m)
    M.scatter_(1, nn_idx, 1.0 / (m - f))
    return M @ H, M


def nnm_krum(H, f):
    """NNM followed by Krum; omega over the original inputs = M^T omega_mixed."""
    Hm, M = nnm(H, f)
    delta, wm = krum(Hm, f)
    return delta, M.T @ wm


def apply_rule(rule, H, f):
    if rule == "nnm":
        return nnm_krum(H, f)
    if rule == "krum":
        return krum(H, f)
    if rule == "median":
        return median(H)
    if rule == "fedavg":
        return fedavg(H)
    if rule == "smea":
        return smea(H, f)
    raise ValueError(rule)


def m_min(rule, f):
    return 2 * f + 3 if rule in ("krum", "nnm") else 2 * f + 1


def random_buckets(ids, k, gen):
    """Random partition of ids into floor(|ids|/k) buckets of size >= k."""
    ids = list(ids)
    perm = torch.randperm(len(ids), generator=gen).tolist()
    ids = [ids[i] for i in perm]
    m = len(ids) // k
    return [ids[j::m] for j in range(m)] if m > 0 else []


def clip(G, C):
    norms = G.norm(dim=1, keepdim=True)
    return G * torch.clamp(C / (norms + 1e-12), max=1.0)


# ---------------------------------------------------------------- accounting
def eps_from_rdp_slope(s, delta):
    """Mechanism with RDP rho(alpha') = alpha' * s for all orders; return the
    smallest epsilon of eq. (9) over the grid of orders."""
    if s <= 0:
        return 0.0
    return min(a * s + math.log(1 / delta) / (a - 1) for a in ALPHA_GRID)


def sigma0(C, k, alpha, T, B):
    """Eq. (5): sigma0 = (2C/k) * sqrt(alpha*T / (2B))."""
    return (2 * C / k) * math.sqrt(alpha * T / (2 * B))


# ---------------------------------------------------------------- exposure
class Exposure:
    """Per-round e_i, cumulative E_i and average E_bar_i (eq. 4)."""

    def __init__(self, n):
        self.n = n
        self.E = torch.zeros(n)
        self.t = 0
        self.history = []  # per-round e_i (n,)

    def update(self, e):
        self.t += 1
        self.E += e
        self.history.append(e.clone())

    @property
    def Ebar(self):
        return self.E / max(self.t, 1)


# ---------------------------------------------------------------- EARA
class EARA:
    """Algorithm 1. State: average exposure, spent budget b_i, active set."""

    def __init__(self, n, rule, f, k, C, lam, B, alpha, T, delta, seed, sigma0_override=None):
        self.n, self.rule, self.f, self.k, self.C = n, rule, f, k, C
        self.lam, self.B, self.alpha, self.delta = lam, B, alpha, delta
        self.s0 = sigma0(C, k, alpha, T, B) if sigma0_override is None else sigma0_override
        self.mmin = m_min(rule, f)
        self.exp = Exposure(n)
        self.b = torch.zeros(n)        # spent budget at order alpha
        self.slope = torch.zeros(n)    # sum of (2C)^2/(2|S|^2 sigma^2): RDP = alpha' * slope
        self.active = list(range(n))
        self.excluded_at = {}          # client -> round index of exclusion
        self.gen = torch.Generator().manual_seed(seed)
        self.stopped = False
        self.last = {}

    def aggregate(self, G):
        """G: (n, d) raw client updates (rows of excluded clients ignored).
        Returns Delta or None when the server stops (line 5)."""
        t = self.exp.t
        Gc = clip(G, self.C)                                            # line 2
        sig = self.s0 * (1 + self.lam * self.exp.Ebar)                  # eq. (5)
        rho_bar = self.alpha * (2 * self.C) ** 2 / (2 * self.k ** 2 * sig ** 2)  # eq. (7)
        new_active = [i for i in self.active if self.b[i] + rho_bar[i] <= self.B * (1 + 1e-9)]  # line 4
        for i in self.active:
            if i not in new_active:
                self.excluded_at[i] = t
        self.active = new_active
        if len(self.active) // self.k < self.mmin:                     # line 5
            self.stopped = True
            return None
        buckets = random_buckets(self.active, self.k, self.gen)        # line 7
        H = []
        for S in buckets:                                              # lines 8-10
            sj = float(sig[S].max())
            noise = torch.randn(G.shape[1], generator=self.gen) * sj
            H.append(Gc[S].mean(0) + noise)
            cost = (2 * self.C) ** 2 / (2 * len(S) ** 2 * sj ** 2)
            self.b[S] += self.alpha * cost
            self.slope[S] += cost
        H = torch.stack(H)
        delta, omega = apply_rule(self.rule, H, self.f)                # line 12
        e = torch.zeros(self.n)
        for j, S in enumerate(buckets):
            e[S] = omega[j] / len(S)
        self.exp.update(e)
        self.last = dict(buckets=buckets, omega=omega, sigma=sig.clone(), tau=float(sig[self.active].mean()))
        if self.rule == "median":
            en = torch.zeros(self.n)
            for j, S in enumerate(buckets):
                en[S] = LAST_MEDIAN_NORM["omega"][j] / len(S)
            self.last["e_norm"] = en
        return delta

    def eps(self):
        """Per-client epsilon from the actual accumulated cost (grid over alpha')."""
        return torch.tensor([eps_from_rdp_slope(float(s), self.delta) for s in self.slope])


# ---------------------------------------------------------------- baselines
class Baseline:
    """Standalone rules (SQ1/SQ2) and always-on DP baselines (SQ3).

    method in {fedavg, krum, median, bucketing, nnm, smea}. If sigma_local > 0,
    every clipped client update receives N(0, sigma_local^2 I) in every round
    (always-on DP, sensitivity 2C per client); the rule is post-processing.
    """

    def __init__(self, n, method, f, C=None, sigma_local=0.0, k=2, bucket_rule="krum", nnm_rule="krum",
                 delta=1e-5, seed=0, p=None):
        self.n, self.method, self.f, self.C = n, method, f, C
        self.sigma_local, self.k = sigma_local, k
        self.bucket_rule, self.nnm_rule = bucket_rule, nnm_rule
        self.delta = delta
        self.p = p
        self.exp = Exposure(n)
        self.gen = torch.Generator().manual_seed(seed)
        self.slope = torch.zeros(n)
        self.stopped = False
        self.last = {}

    def aggregate(self, G):
        H = clip(G, self.C) if self.C is not None else G.clone()
        if self.sigma_local > 0:
            H = H + torch.randn(H.shape, generator=self.gen) * self.sigma_local
            self.slope += (2 * self.C) ** 2 / (2 * self.sigma_local ** 2)
        m = self.method
        if m == "fedavg":
            delta, w = fedavg(H, self.p)
        elif m in ("krum", "median", "smea"):
            delta, w = apply_rule(m, H, self.f)
        elif m == "bucketing":
            buckets = random_buckets(range(self.n), self.k, self.gen)
            Hb = torch.stack([H[S].mean(0) for S in buckets])
            delta, wb = apply_rule(self.bucket_rule, Hb, self.f)
            w = torch.zeros(self.n)
            for j, S in enumerate(buckets):
                w[S] = wb[j] / len(S)
        elif m == "nnm":
            Hm, M = nnm(H, self.f)
            delta, wm = apply_rule(self.nnm_rule, Hm, self.f)
            w = M.T @ wm
        else:
            raise ValueError(m)
        self.exp.update(w)
        self.last = dict(omega=w)
        if m == "median":
            self.last["e_norm"] = LAST_MEDIAN_NORM["omega"].clone()
        # per-coordinate noise std on each aggregation input (used by the sigma-aware attacker)
        self.last["tau"] = self.sigma_local / (self.k ** 0.5) if m == "bucketing" else self.sigma_local
        return delta

    def eps(self):
        return torch.tensor([eps_from_rdp_slope(float(s), self.delta) for s in self.slope])
