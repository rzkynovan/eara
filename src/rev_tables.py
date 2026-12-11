"""LaTeX tables for the revision (3 seeds, mean +- std), from paper_results/rev_*.json.

Usage: python -m src.rev_tables   (run after python -m src.revision)
Writes paper/tables/rev_sq1.tex, rev_sq2.tex, rev_sq3.tex, rev_robust.tex, rev_ablation.tex.
"""
import json
import os
import numpy as np
from scipy.stats import spearmanr

from .analysis import load, leakage
from .revision import TAB, TEX, DS, DSN, MN, SQ3M, seed_runs, has_att, ms

os.makedirs(TEX, exist_ok=True)
PM = r"$\pm$"


def J(name):
    return json.load(open(os.path.join(TAB, f"rev_{name}.json")))


def f(m, s, d, scale=1.0, bold=False):
    if m is None:
        return "--"
    t = f"{m*scale:.{d}f}" + ("" if s is None else f"{PM}{s*scale:.{d}f}")
    t = t.replace("-", "$-$")
    return r"\textbf{" + t + "}" if bold else t


def pv(p):
    if p is None:
        return "--"
    return f"{p:.3f}" if p >= 0.001 else "$<$0.001"


def write(name, lines):
    open(os.path.join(TEX, name), "w").write("\n".join(lines) + "\n")


# ---------------------------------------------------------------- SQ1
def t_sq1():
    R = J("sq1")
    g = lambda ds, dist, r: next(x for x in R if x["ds"] == ds and x["dist"] == dist and x["rule"] == r)
    L = [r"\begin{tabular}{llcccccc}", r"\toprule",
         r"Dataset & Rule & \multicolumn{2}{c}{Acc.\ (\%)} & \multicolumn{2}{c}{Max PSNR (dB)\,$\uparrow$} & \multicolumn{2}{c}{Max SSIM\,$\uparrow$}\\",
         r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
         r" & & IID & non-IID & IID & non-IID & IID & non-IID\\", r"\midrule"]
    for i, ds in enumerate(DS):
        if i:
            L.append(r"\midrule")
        for r in ("fedavg", "krum", "median"):
            cells = []
            for k, d, sc in (("acc", 1, 100), ("max_psnr", 2, 1), ("max_ssim", 3, 1)):
                for dist in ("iid", "noniid"):
                    x = g(ds, dist, r)
                    best = k != "acc" and x[k] == max(g(ds, dist, q)[k] for q in ("fedavg", "krum", "median"))
                    c = f(x[k], x[k + "_sd"], d, sc, best)
                    if k == "max_psnr" and r != "fedavg" and x.get("p_vs_fedavg") is not None and x["p_vs_fedavg"] < 0.05:
                        c += r"$^{*}$"
                    cells.append(c)
            L.append(f"{DSN[ds] if r == 'fedavg' else ''} & {dict(fedavg='FedAvg', krum='Krum', median='Median')[r]} & " + " & ".join(cells) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("rev_sq1.tex", L)


# ---------------------------------------------------------------- SQ2 (+ per-client and selected/unselected PSNR)
def sq2_extra():
    out = {}
    for ds in DS:
        for dist in ("iid", "noniid"):
            for r in ("krum", "median", "fedavg"):
                rc, hi, lo = [], [], []
                for run in seed_runs(f"sq1/{ds}_{dist}_{r}"):
                    if not has_att(run):
                        continue
                    log, att = load(run)
                    rows = leakage(att)["rows"]
                    E = np.array(log["E"])
                    cl = sorted({x["client"] for x in rows})
                    best = [max(x["psnr"] for x in rows if x["client"] == c) for c in cl]
                    if len(set(E[cl])) > 1:
                        rc.append(spearmanr(E[cl], best).correlation)
                    hi += [x["psnr"] for x in rows if x["e"] >= 0.5]
                    lo += [x["psnr"] for x in rows if x["e"] < 0.5]
                m, s, _ = ms(rc)
                out[(ds, dist, r)] = dict(rho_client=m, rho_client_sd=s,
                                          psnr_hi=float(np.mean(hi)) if hi else None,
                                          psnr_lo=float(np.mean(lo)) if lo else None)
    return out


def t_sq2():
    R = J("sq2")
    X = sq2_extra()
    L = [r"\begin{tabular}{lllccccccc}", r"\toprule",
         r"Dataset & Data & Rule & $\rho_{\mathrm{round}}$ & $p$ & $\rho_{\mathrm{norm}}$ & $\rho_{\mathrm{client}}$ & PSNR$_{e\ge .5}$ & PSNR$_{e<.5}$ & Gini($E$)\\",
         r"\midrule"]
    for i, ds in enumerate(DS):
        if i:
            L.append(r"\midrule")
        first = True
        for dist in ("iid", "noniid"):
            for r in ("krum", "median", "fedavg"):
                x = next(y for y in R if y["ds"] == ds and y["dist"] == dist and y["rule"] == r)
                e = X[(ds, dist, r)]
                hi = "--" if e["psnr_hi"] is None else f"{e['psnr_hi']:.2f}"
                lo = "--" if e["psnr_lo"] is None else f"{e['psnr_lo']:.2f}"
                L.append(" & ".join([DSN[ds] if first else "", ("IID" if dist == "iid" else "non-IID") if r == "krum" else "",
                                     dict(krum="Krum", median="Median", fedavg="FedAvg")[r],
                                     f(x["rho"], x["rho_sd"], 2), pv(x.get("p_pooled")),
                                     f(x["rho_norm"], x["rho_norm_sd"], 2) if r == "median" else "--",
                                     f(e["rho_client"], e["rho_client_sd"], 2), hi, lo,
                                     f(x["gini"], x["gini_sd"], 2)]) + r"\\")
                first = False
    L += [r"\bottomrule", r"\end{tabular}"]
    write("rev_sq2.tex", L)
    json.dump({"|".join(k): v for k, v in X.items()}, open(os.path.join(TAB, "rev_sq2_extra.json"), "w"), indent=1)


# ---------------------------------------------------------------- SQ3
def t_sq3():
    D = J("sq3")
    R = D["rows"]
    order = ["eara_krum", "eara_krum_lam0", "eara_nnm", "eara_median", "bucketing_dp", "smea_dp", "nnm_dp", "krum_dp"]
    L = [r"\begin{tabular}{llccccccc}", r"\toprule",
         r"Dataset & Method & Acc.\ (\%) & Max PSNR (dB)\,$\downarrow$ & $p_{\mathrm{PSNR}}$ & Max SSIM\,$\downarrow$ & Max LPIPS\,$\uparrow$ & Gini($E$) & $\tilde\varepsilon_i$ ($10^7$)\\",
         r"\midrule"]
    for i, ds in enumerate(DS):
        if i:
            L.append(r"\midrule")
        rows = [next(x for x in R if x["ds"] == ds and x["method"] == m) for m in order]
        ba = max(x["acc"] for x in rows)
        bp = min(x["max_psnr"] for x in rows)
        bs = min(x["max_ssim"] for x in rows)
        for j, x in enumerate(rows):
            eps = "1.88" if x["method"] not in ("eara_krum", "eara_nnm", "eara_median") else f"{x['eps_real_med']/1e7:.2f}"
            L.append(" & ".join([DSN[ds] if j == 0 else "", MN[x["method"]],
                                 f(x["acc"], x["acc_sd"], 1, 100, x["acc"] == ba),
                                 f(x["max_psnr"], x["max_psnr_sd"], 2, 1, x["max_psnr"] == bp),
                                 "--" if x["method"] == "eara_krum" else pv(x.get("p_psnr_vs_eara")),
                                 f(x["max_ssim"], x["max_ssim_sd"], 3, 1, x["max_ssim"] == bs),
                                 f(x["max_lpips"], x["max_lpips_sd"], 3),
                                 f(x["gini_E"], x["gini_E_sd"], 2), eps]) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("rev_sq3.tex", L)


# ---------------------------------------------------------------- robustness (CIFAR-10, seed 0)
def t_robust():
    R = J("strong")
    order = ["eara_krum", "eara_krum_lam0", "eara_nnm", "eara_median", "bucketing_dp", "smea_dp", "nnm_dp", "krum_dp",
             "krum_nodp", "median_nodp", "fedavg_nodp"]
    L = [r"\begin{tabular}{lccccc}", r"\toprule",
         r"Method & LF & Adaptive & ALIE & IPM & ALIE-$\sigma$\\", r"\midrule"]
    for m in order:
        x = next(y for y in R if y["method"] == m)
        if m == "krum_nodp":
            L.append(r"\midrule")
        c = ["--" if x[k] is None else f"{100*x[k]:.1f}" for k in ("lf", "adaptive", "alie", "ipm", "alie_sigma")]
        L.append(MN[m] + " & " + " & ".join(c) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("rev_robust.tex", L)


# ---------------------------------------------------------------- ablation (seed 0)
def t_ablation():
    R = J("ablation")
    names = dict(krum_nodp="Krum (no DP)", bucketing_only="Bucketing only", noise_only="Noise only",
                 eara_krum_lam0=r"EARA-Krum ($\lambda{=}0$)", eara_krum="EARA-Krum")
    L = [r"\begin{tabular}{llcccc}", r"\toprule",
         r"Dataset & Variant & Acc.\ (\%) & Max PSNR & Max SSIM & Gini($E$)\\", r"\midrule"]
    for i, ds in enumerate(DS):
        if i:
            L.append(r"\midrule")
        for j, v in enumerate(names):
            x = next(y for y in R if y["ds"] == ds and y["variant"] == v)
            L.append(" & ".join([DSN[ds] if j == 0 else "", names[v], f"{100*x['acc']:.1f}", f"{x['max_psnr']:.2f}",
                                 f"{x['max_ssim']:.3f}", f"{x['gini_E']:.3f}"]) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("rev_ablation.tex", L)


if __name__ == "__main__":
    for fn in (t_sq1, t_sq2, t_sq3, t_robust, t_ablation):
        fn()
        print("ok", fn.__name__)
