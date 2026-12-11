"""All experiment configurations of Sections IV-V, run as parallel jobs.

Usage: python -m src.experiments <stage> [--workers 8] [--lam L]
Stages: sq1 (also gives SQ2 data), lamval, sq3, curve, adaptive, ksens, exclusion
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"
import argparse
import json
import multiprocessing as mp
import os
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
BASE = dict(n=20, f=2, b=4, K=2, lr=0.1, eta=1.0, T=1000, eval_every=100, alpha=8.0, delta=1e-5, seed=0)
ATT = [100, 500, 900]
DATASETS = ["cifar10", "chmnist", "lfw"]
B_MAIN = 1e8
B_CURVE = [1e7, 1e8, 1e9]


def cfg(**kw):
    c = dict(BASE)
    c.update(kw)
    return c


def sq3_methods(lam):
    """EARA (Krum / Median) and the always-on-DP baselines at the same privacy level."""
    return {
        "eara_krum": dict(method="eara", rule="krum", lam=lam, k=2),
        "eara_median": dict(method="eara", rule="median", lam=lam, k=2),
        "eara_krum_lam0": dict(method="eara", rule="krum", lam=0.0, k=2),
        "bucketing_dp": dict(method="bucketing", rule="krum", dp=True, k=2),
        "smea_dp": dict(method="smea", dp=True),
        "nnm_dp": dict(method="nnm", rule="krum", dp=True),
        "krum_dp": dict(method="krum", dp=True),
    }


def jobs(stage, lam):
    J = []
    if stage == "sq1":
        for ds in DATASETS:
            for nid in (False, True):
                for m in ("fedavg", "krum", "median"):
                    J.append((f"sq1/{ds}_{'noniid' if nid else 'iid'}_{m}",
                              cfg(dataset=ds, noniid=nid, method=m, attack_rounds=ATT)))
    elif stage == "lamval":  # validation run (seed 1) to choose lambda, Section III-D
        for L in (0.0, 5.0, 20.0, 50.0):
            J.append((f"lamval/cifar10_noniid_eara_krum_lam{L:g}",
                      cfg(dataset="cifar10", noniid=True, method="eara", rule="krum", lam=L, k=2,
                          C=0.5, B=B_MAIN, seed=1, attack_rounds=ATT)))
    elif stage == "sq3":
        for ds in DATASETS:
            for name, m in sq3_methods(lam).items():
                J.append((f"sq3/{ds}_noniid_{name}",
                          cfg(dataset=ds, noniid=True, C=0.5, B=B_MAIN, attack_rounds=ATT, **m)))
    elif stage == "curve":
        for Bv in B_CURVE:
            if Bv == B_MAIN:
                continue
            for name, m in sq3_methods(lam).items():
                J.append((f"curve/cifar10_noniid_{name}_B{Bv:g}",
                          cfg(dataset="cifar10", noniid=True, C=0.5, B=Bv, attack_rounds=[500], **m)))
    elif stage == "adaptive":
        for name, m in sq3_methods(lam).items():
            J.append((f"adaptive/cifar10_noniid_{name}",
                      cfg(dataset="cifar10", noniid=True, C=0.5, B=B_MAIN, adaptive=True, **m)))
    elif stage == "ksens":
        for k in (2, 3, 4):
            J.append((f"ksens/cifar10_noniid_eara_krum_k{k}_f1",
                      cfg(dataset="cifar10", noniid=True, method="eara", rule="krum", lam=lam, k=k, f=1,
                          C=0.5, B=B_MAIN, attack_rounds=[500])))
        J.append(("ksens/cifar10_noniid_krum_dp_f1",
                  cfg(dataset="cifar10", noniid=True, method="krum", dp=True, f=1, C=0.5, B=B_MAIN)))
    elif stage == "exclusion":
        from . import agg as A
        s0 = A.sigma0(0.5, 2, 8.0, 1000, B_MAIN)
        J.append(("exclusion/cifar10_noniid_eara_krum_extra300",
                  cfg(dataset="cifar10", noniid=True, method="eara", rule="krum", lam=lam, k=2, C=0.5,
                      B=B_MAIN, extra_rounds=300)))
        J.append(("exclusion/cifar10_noniid_eara_krum_halfsigma0",
                  cfg(dataset="cifar10", noniid=True, method="eara", rule="krum", lam=lam, k=2, C=0.5,
                      B=B_MAIN, sigma0=s0 / 2)))
    elif stage == "nnm":  # improvement 3A: exposure-aware noise inside NNM
        for ds in DATASETS:
            for name, L in (("eara_nnm", lam), ("eara_nnm_lam0", 0.0)):
                J.append((f"sq3/{ds}_noniid_{name}",
                          cfg(dataset=ds, noniid=True, method="eara", rule="nnm", lam=L, k=2, C=0.5, B=B_MAIN,
                              attack_rounds=ATT)))
    elif stage == "ablation":  # reviewer #41: bucketing only (no noise) and noise only (no mixing, k=1)
        for ds in DATASETS:
            J.append((f"ablation/{ds}_noniid_bucketing_only",
                      cfg(dataset=ds, noniid=True, method="bucketing", rule="krum", k=2, C=0.5, attack_rounds=ATT)))
            J.append((f"ablation/{ds}_noniid_noise_only",
                      cfg(dataset=ds, noniid=True, method="eara", rule="krum", lam=lam, k=1, C=0.5, B=B_MAIN,
                          attack_rounds=ATT)))
    elif stage == "strong":  # reviewer #25/#33: ALIE, IPM and a sigma-aware ALIE
        meth = dict(sq3_methods(lam))
        meth["eara_nnm"] = dict(method="eara", rule="nnm", lam=lam, k=2)
        meth["krum_nodp"] = dict(method="krum")
        meth["median_nodp"] = dict(method="median")
        meth["fedavg_nodp"] = dict(method="fedavg")
        for atk in ("alie", "ipm", "alie_sigma"):
            for name, m in meth.items():
                if atk == "alie_sigma" and name.endswith("nodp"):
                    continue
                J.append((f"strong/cifar10_noniid_{name}_{atk}",
                          cfg(dataset="cifar10", noniid=True, C=0.5, B=B_MAIN, attack=atk, **m)))
    elif stage == "samebucket":  # reviewer #27
        for ds in DATASETS:
            for name, L in (("eara_krum", lam), ("eara_krum_lam0", 0.0)):
                J.append((f"samebucket/{ds}_noniid_{name}",
                          cfg(dataset=ds, noniid=True, method="eara", rule="krum", lam=L, k=2, C=0.5, B=B_MAIN,
                              samebucket=3)))
    elif stage == "mednorm":  # reviewer #36: re-run seed-0 Median training to log the norm-based exposure
        for ds in DATASETS:
            for nid in (False, True):
                J.append((f"mednorm/{ds}_{'noniid' if nid else 'iid'}_median",
                          cfg(dataset=ds, noniid=nid, method="median", attack_rounds=ATT)))
    elif stage == "seeds":  # reviewer #41 / improvement 1c: seeds 1 and 2
        for sd in (1, 2):
            for ds in DATASETS:
                meth = dict(sq3_methods(lam))
                meth["eara_nnm"] = dict(method="eara", rule="nnm", lam=lam, k=2)
                for name, m in meth.items():
                    J.append((f"sq3/{ds}_noniid_{name}_s{sd}",
                              cfg(dataset=ds, noniid=True, C=0.5, B=B_MAIN, attack_rounds=ATT, seed=sd, **m)))
            for ds in DATASETS:
                for nid in (True, False):
                    for m in ("fedavg", "krum", "median"):
                        J.append((f"sq1/{ds}_{'noniid' if nid else 'iid'}_{m}_s{sd}",
                                  cfg(dataset=ds, noniid=nid, method=m, attack_rounds=ATT, seed=sd)))
    return J


def work(args):
    name, c, iters = args
    import torch
    torch.set_num_threads(1)
    from . import fl
    from .run_attack import attack_run
    out = os.path.join(RES, name)
    t0 = time.time()
    try:
        if not os.path.exists(os.path.join(out, "log.json")):
            fl.run(c, out)
        if c.get("attack_rounds") and not name.startswith("mednorm/"):
            attack_run(out, iters, save_images=True)
        if c.get("samebucket"):
            from .run_attack import samebucket_run
            samebucket_run(out, iters)
        return f"OK {name} {time.time() - t0:.0f}s"
    except Exception:
        return f"FAIL {name}\n{traceback.format_exc()}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", help="one stage or several joined by '+'")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--lam", type=float, default=None)
    ap.add_argument("--iters", type=int, default=1500)
    a = ap.parse_args()
    lam = a.lam
    if lam is None:
        p = os.path.join(RES, "lambda_choice.json")
        lam = json.load(open(p))["lam"] if os.path.exists(p) else 0.0
    J = [j for st in a.stage.split("+") for j in jobs(st, lam)]
    print(f"stage {a.stage}: {len(J)} jobs, lam={lam}", flush=True)
    ctx = mp.get_context("spawn")
    with ctx.Pool(a.workers, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(work, [(n, c, a.iters) for n, c in J]):
            print(time.strftime("%H:%M:%S"), r, flush=True)
