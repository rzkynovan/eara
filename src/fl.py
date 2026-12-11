"""Federated training loop (Section III-A) with label flipping, the adaptive
attacker of Section III-A, and storage of what the honest-but-curious client
observes for the offline Inverting Gradients attack (Section III-F)."""
import json
import math
import os
import time
import numpy as np
import torch
import torch.nn.functional as F

from . import data as D
from . import model as Mdl
from . import agg as A


def local_update(flat, w, x, y, K, lr):
    """K local SGD steps on one batch (x, y) of b images; returns g = w - w^{t,K}."""
    wk = w.clone().requires_grad_(True)
    for _ in range(K):
        loss = F.cross_entropy(flat.forward(wk, x), y)
        (grad,) = torch.autograd.grad(loss, wk)
        wk = (wk - lr * grad).detach().requires_grad_(True)
    return (w - wk).detach()


@torch.no_grad()
def accuracy(flat, w, x, y, bs=1000):
    correct = 0
    for i in range(0, len(y), bs):
        correct += (flat.forward(w, x[i:i + bs]).argmax(1) == y[i:i + bs]).sum().item()
    return correct / len(y)


def adaptive_shift(g_flip, honest_clipped, C):
    """Adaptive attacker: scale the label-flipped update to norm C and move it
    toward the honest mean until its distance to that mean is the median
    honest distance, so that it looks like a typical honest update."""
    g = g_flip * (C / (g_flip.norm() + 1e-12))
    mu = honest_clipped.mean(0)
    r = (honest_clipped - mu).norm(dim=1).median()
    dist = (g - mu).norm()
    gamma = max(0.0, 1.0 - float(r / (dist + 1e-12)))
    return (1 - gamma) * g + gamma * mu


def alie_z(n, f):
    """z_max of 'A little is enough' (Baruch et al., NeurIPS 2019)."""
    from scipy.stats import norm
    s = math.floor(n / 2 + 1) - f
    return float(norm.ppf((n - s) / n))


def strong_attack(kind, hon, n, f, tau=0.0, kk=1, ipm_eps=0.1):
    """Byzantine update built from the honest (clipped) updates.
    alie: mu - z*std (coordinate-wise); ipm: -eps*mu (Xie et al., UAI 2019);
    alie_sigma: ALIE that also hides in the known aggregation noise: with kk
    inputs per bucket and per-coordinate noise std tau on each aggregation input,
    the deviation is z*kk*sqrt(std^2/kk + tau^2)."""
    mu, sd = hon.mean(0), hon.std(0)
    if kind == "ipm":
        return -ipm_eps * mu
    z = alie_z(n, f)
    if kind == "alie":
        return mu - z * sd
    if kind == "alie_sigma":
        return mu - z * kk * torch.sqrt(sd ** 2 / kk + tau ** 2)
    raise ValueError(kind)


def build_aggregator(cfg, n, p):
    m = cfg["method"]
    if m == "eara":
        return A.EARA(n, cfg["rule"], cfg["f"], cfg["k"], cfg["C"], cfg["lam"], cfg["B"], cfg["alpha"],
                      cfg["T"], cfg["delta"], cfg["seed"] + 101, sigma0_override=cfg.get("sigma0"))
    sig_l = 0.0
    if cfg.get("dp", False):
        # always-on DP at the same privacy level as EARA: local Gaussian with
        # sensitivity 2C and the same total RDP budget B at order alpha over T rounds
        sig_l = 2 * cfg["C"] * (cfg["alpha"] * cfg["T"] / (2 * cfg["B"])) ** 0.5
    return A.Baseline(n, m, cfg["f"], C=cfg.get("C"), sigma_local=sig_l, k=cfg.get("k", 2),
                      bucket_rule=cfg.get("rule", "krum"), nnm_rule=cfg.get("rule", "krum"),
                      delta=cfg.get("delta", 1e-5), seed=cfg["seed"] + 101, p=p)


def run(cfg, out_dir):
    """cfg keys: dataset, noniid, n, f, b, K, lr, eta, T, method, rule, C, k, lam,
    B, alpha, delta, dp, adaptive, seed, attack_rounds, eval_every."""
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    os.makedirs(out_dir, exist_ok=True)
    ds = D.load(cfg["dataset"])
    n, f = cfg["n"], cfg["f"]
    parts = D.partition(ds["ytr"].numpy(), n, cfg["noniid"], cfg["seed"])
    sizes = torch.tensor([len(p) for p in parts]).float()
    p = sizes / sizes.sum()
    byz = list(range(f))                 # clients 0..f-1 are Byzantine (label flipping)
    curious = n - 1                      # the honest-but-curious client (trains honestly)
    honest = [i for i in range(n) if i not in byz]

    model = Mdl.build(ds)
    flat = Mdl.Flat(model)
    w = flat.get()
    aggr = build_aggregator(cfg, n, p)
    gen = torch.Generator().manual_seed(cfg["seed"] + 7)
    C_cls = ds["classes"]
    attack_rounds = set(cfg.get("attack_rounds", []))
    snaps, sb_snaps, cur_sel, e_norm_hist = {}, {}, [], []
    log = dict(cfg=cfg, acc=[], d=flat.d, part_sizes=sizes.tolist(),
               part_labels=[np.bincount(ds["ytr"][pp].numpy(), minlength=C_cls).tolist() for pp in parts],
               byz=byz, curious=curious)
    t0 = time.time()
    T_run = cfg["T"] + cfg.get("extra_rounds", 0)
    for t in range(T_run):
        G, batches = [], []
        for i in range(n):
            idx = parts[i][torch.randint(len(parts[i]), (cfg["b"],), generator=gen)]
            x, y = ds["xtr"][idx], ds["ytr"][idx]
            y_used = (C_cls - 1 - y) if i in byz else y
            G.append(local_update(flat, w, x, y_used, cfg["K"], cfg["lr"]))
            batches.append(idx)
        G = torch.stack(G)
        if cfg.get("adaptive") and f > 0:
            Gc = A.clip(G, cfg["C"])
            hon = Gc[honest]
            for i in byz:
                G[i] = adaptive_shift(G[i], hon, cfg["C"])
        atk = cfg.get("attack", "lf")
        if atk != "lf" and f > 0:
            hon = (A.clip(G, cfg["C"]) if cfg.get("C") else G)[honest]
            bucketed = cfg["method"] in ("eara", "bucketing")
            tau = aggr.last.get("tau", 0.0) if aggr.last else (
                getattr(aggr, "s0", 0.0) if isinstance(aggr, A.EARA) else getattr(aggr, "sigma_local", 0.0))
            gb = strong_attack(atk, hon, n, f, tau=tau, kk=cfg.get("k", 2) if bucketed else 1)
            for i in byz:
                G[i] = gb
        delta = aggr.aggregate(G)
        if delta is None:                # EARA server stops (Algorithm 1, line 5)
            log["stopped_at"] = t
            break
        w_next = w - cfg["eta"] * delta
        if "e_norm" in aggr.last:
            e_norm_hist.append(aggr.last["e_norm"].clone())
        if isinstance(aggr, A.EARA):
            sel = int(torch.argmax(aggr.last["omega"]))
            S_sel = aggr.last["buckets"][sel]
            if curious in S_sel:
                cur_sel.append(t)
                # reviewer #27: curious client shares the selected bucket with its partner(s)
                if cfg.get("samebucket") and t >= cfg.get("samebucket_from", 100) and len(sb_snaps) < cfg["samebucket"]:
                    sb_snaps[t] = dict(w=w.clone(), w_next=w_next.clone(), batches=torch.stack(batches),
                                       S=list(S_sel), gc_cur=A.clip(G, cfg["C"])[curious].clone())
        if t in attack_rounds:
            snaps[t] = dict(w=w.clone(), w_next=w_next.clone(), batches=torch.stack(batches),
                            e=aggr.exp.history[-1].clone())
            if "e_norm" in aggr.last:
                snaps[t]["e_norm"] = aggr.last["e_norm"].clone()
        w = w_next
        if (t + 1) % cfg["eval_every"] == 0 or t + 1 == T_run:
            log["acc"].append((t + 1, accuracy(flat, w, ds["xte"], ds["yte"])))
    log["time_s"] = time.time() - t0
    log["final_acc"] = log["acc"][-1][1] if log["acc"] else None
    log["rounds_run"] = aggr.exp.t
    log["E"] = aggr.exp.E.tolist()
    log["e_hist"] = torch.stack(aggr.exp.history).tolist() if aggr.exp.history else []
    log["eps"] = aggr.eps().tolist() if hasattr(aggr, "eps") else None
    if isinstance(aggr, A.EARA):
        log["excluded_at"] = aggr.excluded_at
        log["sigma0"] = aggr.s0
        log["budget_spent"] = aggr.b.tolist()
    elif getattr(aggr, "sigma_local", 0) > 0:
        log["sigma_local"] = aggr.sigma_local
    log["curious_selected_rounds"] = cur_sel
    if e_norm_hist:
        log["E_norm"] = torch.stack(e_norm_hist).sum(0).tolist()
    torch.save(dict(snaps=snaps, w_final=w, sb_snaps=sb_snaps), os.path.join(out_dir, "snaps.pt"))
    with open(os.path.join(out_dir, "log.json"), "w") as fh:
        json.dump(log, fh)
    return log
