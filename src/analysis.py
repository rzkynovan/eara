"""Tables and figures for Section V from results/*/log.json and attack.json.

Leakage of a run is reported two ways:
- "max-client": in each attacked round, the best reconstruction over the 17
  honest target clients (what the curious client obtains from that round),
  averaged over the attacked rounds;
- "mean": the mean over all (round, target) pairs.
Image metrics are averaged over the b images of a batch.
"""
import glob
import json
import os
import numpy as np
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")


def load(run):
    d = os.path.join(RES, run)
    log = json.load(open(os.path.join(d, "log.json")))
    att = json.load(open(os.path.join(d, "attack.json"))) if os.path.exists(os.path.join(d, "attack.json")) else {}
    return log, att


def leakage(att):
    """Per (round, client) batch-mean metrics and summaries."""
    if not att:
        return None
    rows = []
    for k, v in att.items():
        rows.append(dict(round=v["round"], client=v["client"], e=v["e"], psnr=np.mean(v["psnr"]),
                         ssim=np.mean(v["ssim"]), lpips=np.mean(v["lpips"]), psnr_best_img=np.max(v["psnr"])))
    rounds = sorted({r["round"] for r in rows})
    mx = dict(psnr=[], ssim=[], lpips=[])
    for t in rounds:
        rr = [r for r in rows if r["round"] == t]
        best = max(rr, key=lambda r: r["psnr"])
        for m in mx:
            mx[m].append(best[m])
    return dict(rows=rows,
                max_psnr=np.mean(mx["psnr"]), max_ssim=np.mean(mx["ssim"]), max_lpips=np.mean(mx["lpips"]),
                mean_psnr=np.mean([r["psnr"] for r in rows]), mean_ssim=np.mean([r["ssim"] for r in rows]),
                mean_lpips=np.mean([r["lpips"] for r in rows]), n=len(rows))


def gini(x):
    x = np.sort(np.asarray(x, dtype=float))
    if x.sum() == 0:
        return 0.0
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def summary(run):
    log, att = load(run)
    L = leakage(att)
    out = dict(run=run, acc=log["final_acc"], rounds=log["rounds_run"], stopped=log.get("stopped_at"))
    if L:
        out.update({k: v for k, v in L.items() if k != "rows"})
    honest = [i for i in range(log["cfg"]["n"]) if i not in log["byz"] and i != log["curious"]]
    E = np.array(log["E"])
    out["E_honest"] = E[honest].tolist()
    out["gini_E"] = gini(E[honest])
    out["E_max_share"] = float(E[honest].max() / max(E.sum(), 1e-12))
    if log.get("eps"):
        eps = np.array(log["eps"])
        out["eps_max"] = float(eps[honest].max())
        out["eps_min"] = float(eps[honest].min())
        cfg = log["cfg"]
        if cfg.get("method") == "eara":
            # Reported epsilon (Sec. III-E / App. A remark): conservative bound valid for all orders,
            # rho(a') = rounds * a' (2C)^2 / (2 k^2 sigma0^2); the realized filter value is eps_max.
            from .agg import eps_from_rdp_slope
            rounds = log.get("rounds_run", cfg["T"])
            s = rounds * (2 * cfg["C"]) ** 2 / (2 * cfg["k"] ** 2 * log["sigma0"] ** 2)
            out["eps_realized"] = out["eps_max"]
            out["eps_max"] = out["eps_min"] = eps_from_rdp_slope(s, cfg["delta"])
    out["excluded_at"] = log.get("excluded_at")
    return out


def sq2_correlations(run):
    """Round level: per-round exposure e_i^t vs batch-mean PSNR (pooled over rounds).
    Client level: cumulative exposure E_i^T vs the client's best PSNR over attacked rounds."""
    log, att = load(run)
    L = leakage(att)
    if not L:
        return None
    rows = L["rows"]
    e = [r["e"] for r in rows]
    p = [r["psnr"] for r in rows]
    rho_r = spearmanr(e, p).correlation if len(set(e)) > 1 else float("nan")
    E = np.array(log["E"])
    clients = sorted({r["client"] for r in rows})
    best = [max(r["psnr"] for r in rows if r["client"] == c) for c in clients]
    rho_c = spearmanr(E[clients], best).correlation if len(set(E[clients])) > 1 else float("nan")
    # leakage of selected/most exposed inputs vs the rest, per round
    hi = [r["psnr"] for r in rows if r["e"] >= 0.5]
    lo = [r["psnr"] for r in rows if r["e"] < 0.5]
    return dict(run=run, rho_round=rho_r, rho_client=rho_c, n_pairs=len(rows),
                psnr_high_e=float(np.mean(hi)) if hi else float("nan"),
                psnr_low_e=float(np.mean(lo)) if lo else float("nan"))


def all_runs(prefix):
    return sorted(os.path.relpath(os.path.dirname(p), RES) for p in glob.glob(os.path.join(RES, prefix, "*", "log.json")))


if __name__ == "__main__":
    import sys
    pre = sys.argv[1] if len(sys.argv) > 1 else "sq1"
    for r in all_runs(pre):
        s = summary(r)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()
                          if k not in ("E_honest",)}))
