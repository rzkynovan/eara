"""Analysis for the revision (lecturer comments, REVISI_DOSEN.md):
multi-seed tables with mean +- std and tests (#41), Median exposure by norm (#36),
realized per-client epsilon (#46), ablation (#41), strong attacks (#25/#33),
same-bucket subtraction attack (#27), EARA-NNM (improvement 3A).

Usage: python -m src.revision   (writes paper_results/rev_*.json and paper/tables/rev_*.tex)
"""
import json
import os
import numpy as np
import torch
from scipy.stats import spearmanr, wilcoxon

from .analysis import RES, ROOT, load, leakage, summary, gini

TAB = os.path.join(ROOT, "paper_results")
TEX = os.path.join(ROOT, "paper", "tables")
DS = ["cifar10", "chmnist", "lfw"]
DSN = {"cifar10": "CIFAR-10", "chmnist": "CH-MNIST", "lfw": "LFW"}
SEEDS = (0, 1, 2)
SQ3M = ["eara_krum", "eara_krum_lam0", "eara_nnm", "eara_median", "bucketing_dp", "smea_dp", "nnm_dp", "krum_dp"]
MN = {"eara_krum": "EARA-Krum", "eara_krum_lam0": r"EARA-Krum ($\lambda{=}0$)", "eara_nnm": "EARA-NNM",
      "eara_median": "EARA-Median", "bucketing_dp": "Bucketing+DP", "smea_dp": "SMEA+DP", "nnm_dp": "NNM+DP",
      "krum_dp": "Krum+DP", "krum_nodp": "Krum (no DP)", "median_nodp": "Median (no DP)",
      "fedavg_nodp": "FedAvg (no DP)", "eara_nnm_lam0": r"EARA-NNM ($\lambda{=}0$)"}


def ex(run):
    return os.path.exists(os.path.join(RES, run, "log.json"))


def has_att(run):
    return os.path.exists(os.path.join(RES, run, "attack.json"))


def seed_runs(base):
    return [r for r in (base if s == 0 else f"{base}_s{s}" for s in SEEDS) if ex(r)]


def per_round_max(att):
    """max-client PSNR / SSIM per attacked round."""
    L = leakage(att)
    out = {}
    for t in sorted({r["round"] for r in L["rows"]}):
        rr = [r for r in L["rows"] if r["round"] == t]
        b = max(rr, key=lambda r: r["psnr"])
        out[t] = (b["psnr"], b["ssim"], b["lpips"])
    return out


def ms(v, d=2):
    v = [x for x in v if x is not None and not (isinstance(x, float) and np.isnan(x))]
    if not v:
        return None, None, 0
    return float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, len(v)


def fmt(m, s, d=2, n=None):
    if m is None:
        return "--"
    return f"{m:.{d}f}" if (s is None or n == 1) else f"{m:.{d}f}$\\pm${s:.{d}f}"


def paired_p(a_runs, b_runs, metric=0):
    """Wilcoxon signed-rank on per-(seed, round) max-client leakage, pairs matched by seed and round."""
    x, y = [], []
    for ra, rb in zip(a_runs, b_runs):
        if not (has_att(ra) and has_att(rb)):
            continue
        pa, pb = per_round_max(load(ra)[1]), per_round_max(load(rb)[1])
        for t in pa:
            if t in pb:
                x.append(pa[t][metric]); y.append(pb[t][metric])
    if len(x) < 5 or np.allclose(np.array(x) - np.array(y), 0):
        return None, len(x)
    return float(wilcoxon(x, y).pvalue), len(x)


def match_seeds(base_a, base_b):
    A, B = [], []
    for s in SEEDS:
        ra = base_a if s == 0 else f"{base_a}_s{s}"
        rb = base_b if s == 0 else f"{base_b}_s{s}"
        if ex(ra) and ex(rb):
            A.append(ra); B.append(rb)
    return A, B


# ------------------------------------------------------------------ SQ1 (3 seeds)
def sq1():
    rows = []
    for ds in DS:
        for dist in ("iid", "noniid"):
            for r in ("fedavg", "krum", "median"):
                runs = [x for x in seed_runs(f"sq1/{ds}_{dist}_{r}") if has_att(x)]
                S = [summary(x) for x in runs]
                row = dict(ds=ds, dist=dist, rule=r, seeds=len(S))
                for k in ("acc", "max_psnr", "max_ssim", "max_lpips", "mean_psnr"):
                    row[k], row[k + "_sd"], _ = ms([s.get(k) for s in S])
                rows.append(row)
            for r in ("krum", "median"):
                A, B = match_seeds(f"sq1/{ds}_{dist}_{r}", f"sq1/{ds}_{dist}_fedavg")
                p, n = paired_p(A, B)
                next(x for x in rows if x["ds"] == ds and x["dist"] == dist and x["rule"] == r).update(p_vs_fedavg=p, n_pairs=n)
    json.dump(rows, open(os.path.join(TAB, "rev_sq1.json"), "w"), indent=1)
    return rows


# ------------------------------------------------------------------ SQ2 (3 seeds, Median count vs norm)
def _mednorm_e(run):
    """e_norm at the attacked rounds; seed-0 Median runs were re-trained in mednorm/ (deterministic)."""
    st = None
    if run.startswith("sq1/") and run.endswith("_median"):
        alt = run.replace("sq1/", "mednorm/")
        if ex(alt):
            la, lb = load(alt)[0], load(run)[0]
            if np.allclose(la["E"], lb["E"], atol=1e-6):
                st = torch.load(os.path.join(RES, alt, "snaps.pt"))["snaps"]
    if st is None:
        p = os.path.join(RES, run, "snaps.pt")
        st = torch.load(p)["snaps"] if os.path.exists(p) else {}
    return {t: s["e_norm"] for t, s in st.items() if "e_norm" in s}


def sq2():
    rows = []
    for ds in DS:
        for dist in ("iid", "noniid"):
            for r in ("krum", "median", "fedavg"):
                rr, rn, gi, pooled_e, pooled_p = [], [], [], [], []
                for run in seed_runs(f"sq1/{ds}_{dist}_{r}"):
                    if not has_att(run):
                        continue
                    log, att = load(run)
                    L = leakage(att)["rows"]
                    e = [x["e"] for x in L]; p = [x["psnr"] for x in L]
                    rr.append(spearmanr(e, p).correlation if len(set(e)) > 1 else np.nan)
                    pooled_e += e; pooled_p += p
                    honest = [i for i in range(log["cfg"]["n"]) if i not in log["byz"] and i != log["curious"]]
                    gi.append(gini(np.array(log["E"])[honest]))
                    if r == "median":
                        en = _mednorm_e(run)
                        if en:
                            ee = [float(en[x["round"]][x["client"]]) for x in L if x["round"] in en]
                            pp = [x["psnr"] for x in L if x["round"] in en]
                            rn.append(spearmanr(ee, pp).correlation)
                row = dict(ds=ds, dist=dist, rule=r, seeds=len(rr))
                row["rho"], row["rho_sd"], _ = ms(rr)
                row["rho_norm"], row["rho_norm_sd"], row["n_norm"] = ms(rn)
                row["gini"], row["gini_sd"], _ = ms(gi)
                if len(set(pooled_e)) > 1:
                    res = spearmanr(pooled_e, pooled_p)
                    row["rho_pooled"], row["p_pooled"], row["n_pooled"] = float(res.correlation), float(res.pvalue), len(pooled_e)
                rows.append(row)
    json.dump(rows, open(os.path.join(TAB, "rev_sq2.json"), "w"), indent=1)
    return rows


# ------------------------------------------------------------------ SQ3 (3 seeds)
def sq3():
    rows = []
    for ds in DS:
        for m in SQ3M:
            runs = seed_runs(f"sq3/{ds}_noniid_{m}")
            if not runs:
                continue
            S = [summary(x) for x in runs]
            row = dict(ds=ds, method=m, seeds=len(S))
            for k in ("acc", "max_psnr", "max_ssim", "max_lpips", "mean_psnr", "gini_E"):
                row[k], row[k + "_sd"], _ = ms([s.get(k) for s in S])
            if m.startswith("eara"):
                # realized per-client epsilon from the actually paid costs (filter accounting)
                re = []
                for x in runs:
                    log = load(x)[0]
                    honest = [i for i in range(log["cfg"]["n"]) if i not in log["byz"] and i != log["curious"]]
                    re.append(np.array(log["eps"])[honest])
                re = np.concatenate(re)
                row.update(eps_real_min=float(re.min()), eps_real_med=float(np.median(re)), eps_real_max=float(re.max()))
                row["eps_bound"] = S[0].get("eps_max")
                sel = [len(load(x)[0].get("curious_selected_rounds", [])) / max(load(x)[0]["rounds_run"], 1)
                       for x in runs if "curious_selected_rounds" in load(x)[0]]
                row["curious_sel_frac"] = float(np.mean(sel)) if sel else None
            rows.append(row)
        # tests: EARA-Krum vs every other method (paired by seed and round for leakage)
        for m in SQ3M[1:]:
            A, B = match_seeds(f"sq3/{ds}_noniid_eara_krum", f"sq3/{ds}_noniid_{m}")
            p, n = paired_p(A, B)
            for x in rows:
                if x["ds"] == ds and x["method"] == m:
                    x.update(p_psnr_vs_eara=p, n_pairs=n)
    # accuracy tests pooled over datasets and seeds (9 pairs)
    acc_tests = {}
    for m in SQ3M[1:]:
        x, y = [], []
        for ds in DS:
            A, B = match_seeds(f"sq3/{ds}_noniid_eara_krum", f"sq3/{ds}_noniid_{m}")
            for a, b in zip(A, B):
                x.append(load(a)[0]["final_acc"]); y.append(load(b)[0]["final_acc"])
        if len(x) >= 5:
            acc_tests[m] = dict(diff=float(np.mean(np.array(x) - np.array(y))), p=float(wilcoxon(x, y).pvalue), n=len(x))
    json.dump(dict(rows=rows, acc_tests=acc_tests), open(os.path.join(TAB, "rev_sq3.json"), "w"), indent=1)
    return rows, acc_tests


# ------------------------------------------------------------------ ablation, strong attacks, same bucket
def ablation():
    rows = []
    for ds in DS:
        for name, run in (("krum_nodp", f"sq1/{ds}_noniid_krum"), ("bucketing_only", f"ablation/{ds}_noniid_bucketing_only"),
                          ("noise_only", f"ablation/{ds}_noniid_noise_only"), ("eara_krum_lam0", f"sq3/{ds}_noniid_eara_krum_lam0"),
                          ("eara_krum", f"sq3/{ds}_noniid_eara_krum")):
            if ex(run) and has_att(run):
                s = summary(run)
                rows.append(dict(ds=ds, variant=name, **{k: s.get(k) for k in ("acc", "max_psnr", "max_ssim", "max_lpips", "mean_psnr", "gini_E")}))
    json.dump(rows, open(os.path.join(TAB, "rev_ablation.json"), "w"), indent=1)
    return rows


def strong():
    meths = SQ3M + ["krum_nodp", "median_nodp", "fedavg_nodp"]
    rows = []
    for m in meths:
        row = dict(method=m)
        lf = {"krum_nodp": "sq1/cifar10_noniid_krum", "median_nodp": "sq1/cifar10_noniid_median",
              "fedavg_nodp": "sq1/cifar10_noniid_fedavg"}.get(m, f"sq3/cifar10_noniid_{m}")
        row["lf"] = load(lf)[0]["final_acc"] if ex(lf) else None
        ad = f"adaptive/cifar10_noniid_{m}"
        row["adaptive"] = load(ad)[0]["final_acc"] if ex(ad) else None
        for atk in ("alie", "ipm", "alie_sigma"):
            r = f"strong/cifar10_noniid_{m}_{atk}"
            row[atk] = load(r)[0]["final_acc"] if ex(r) else None
        rows.append(row)
    json.dump(rows, open(os.path.join(TAB, "rev_strong.json"), "w"), indent=1)
    return rows


def samebucket():
    rows = []
    for ds in DS:
        for name in ("eara_krum", "eara_krum_lam0"):
            run = f"samebucket/{ds}_noniid_{name}"
            p = os.path.join(RES, run, "samebucket.json")
            if not os.path.exists(p):
                continue
            res = json.load(open(p))
            log = load(run)[0]
            row = dict(ds=ds, method=name, sel_frac=len(log["curious_selected_rounds"]) / log["rounds_run"])
            for mode in ("plain", "subtract"):
                v = [x for x in res.values() if x["mode"] == mode]
                row[mode + "_psnr"] = float(np.mean([np.mean(x["psnr"]) for x in v])) if v else None
                row[mode + "_ssim"] = float(np.mean([np.mean(x["ssim"]) for x in v])) if v else None
                row[mode + "_n"] = len(v)
            rows.append(row)
    json.dump(rows, open(os.path.join(TAB, "rev_samebucket.json"), "w"), indent=1)
    return rows


if __name__ == "__main__":
    for fn in (sq1, sq2, sq3, ablation, strong, samebucket):
        try:
            fn()
            print("ok", fn.__name__)
        except Exception as e:  # partial results while runs are still going
            import traceback; traceback.print_exc()
            print("FAIL", fn.__name__, e)
