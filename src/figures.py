"""Figures and LaTeX/Markdown tables for Section V.

Usage: python -m src.figures sq1|sq2|sq3|all
"""
import json
import os
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .analysis import RES, ROOT, load, leakage, summary, sq2_correlations, gini

FIG = os.path.join(ROOT, "figures")
TAB = os.path.join(ROOT, "paper_results")
DS = ["cifar10", "chmnist", "lfw"]
DSN = {"cifar10": "CIFAR-10", "chmnist": "CH-MNIST", "lfw": "LFW"}
RULES = ["fedavg", "krum", "median"]
RN = {"fedavg": "FedAvg", "krum": "Krum", "median": "Median"}
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6})


def _ex(run):
    return os.path.exists(os.path.join(RES, run, "log.json"))


# ------------------------------------------------------------------ SQ1
def sq1():
    rows = []
    for ds in DS:
        for dist in ("iid", "noniid"):
            for r in RULES:
                run = f"sq1/{ds}_{dist}_{r}"
                if not _ex(run):
                    continue
                s = summary(run)
                rows.append(dict(ds=ds, dist=dist, rule=r, **{k: s.get(k) for k in
                            ("acc", "max_psnr", "max_ssim", "max_lpips", "mean_psnr", "mean_ssim", "mean_lpips", "n")}))
    json.dump(rows, open(os.path.join(TAB, "sq1_table.json"), "w"), indent=1)
    lines = ["| Dataset | Data | Rule | Acc. | Max-client PSNR ↑ | SSIM ↑ | LPIPS ↓ | Mean PSNR | Mean SSIM | Mean LPIPS | pairs |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        f = lambda v, p=2: "–" if v is None else f"{v:.{p}f}"
        lines.append(f"| {DSN[r['ds']]} | {r['dist']} | {RN[r['rule']]} | {f(r['acc'],3)} | {f(r['max_psnr'])} | "
                     f"{f(r['max_ssim'],3)} | {f(r['max_lpips'],3)} | {f(r['mean_psnr'])} | {f(r['mean_ssim'],3)} | "
                     f"{f(r['mean_lpips'],3)} | {r['n']} |")
    open(os.path.join(TAB, "sq1_table.md"), "w").write("\n".join(lines) + "\n")
    # bar chart: max-client PSNR and SSIM
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.2))
    width = 0.13
    for ai, met in enumerate(("max_psnr", "max_ssim")):
        ax = axes[ai]
        for j, (dist, r) in enumerate([(d, r) for d in ("iid", "noniid") for r in RULES]):
            vals = [next((x[met] for x in rows if x["ds"] == ds and x["dist"] == dist and x["rule"] == r), np.nan)
                    for ds in DS]
            ax.bar(np.arange(3) + (j - 2.5) * width, vals, width, label=f"{RN[r]} ({'IID' if dist == 'iid' else 'non-IID'})",
                   color=["#4C72B0", "#C44E52", "#55A868"][RULES.index(r)], alpha=1.0 if dist == "iid" else 0.55,
                   hatch="" if dist == "iid" else "//", edgecolor="k", linewidth=0.3)
        ax.set_xticks(range(3))
        ax.set_xticklabels([DSN[d] for d in DS])
        ax.set_ylabel("PSNR (dB)" if met == "max_psnr" else "SSIM")
        ax.set_title("Max-client " + ("PSNR" if met == "max_psnr" else "SSIM"))
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, fontsize=6, ncol=6, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(os.path.join(FIG, "fig5_sq1_leakage.png"), dpi=300)
    fig.savefig(os.path.join(FIG, "fig5_sq1_leakage.pdf"))
    plt.close(fig)
    return rows


def recon_grid(runs, labels, out, t=500, nimg=4, title=None):
    """For each dataset row: truth of the most exposed honest client in the Krum run, then the
    reconstruction of that same client/round under every run in `runs`."""
    fig, axes = plt.subplots(len(DS), 1 + len(runs), figsize=(7, len(DS) * 7 / (1 + len(runs)) / nimg + 0.6))
    for di, ds in enumerate(DS):
        ref = runs[1].format(ds=ds) if len(runs) > 1 else runs[0].format(ds=ds)
        _, att = load(ref)
        cands = [v for v in att.values() if v["round"] == t]
        if not cands:
            continue
        best = max(cands, key=lambda v: np.mean(v["psnr"]))
        key = f"{t}:{best['client']}"
        cols = []
        for run in runs:
            run = run.format(ds=ds)
            p = os.path.join(RES, run, "attack_imgs.pt")
            im = torch.load(p)[key] if os.path.exists(p) else None
            cols.append(im)
        def tile(x):
            x = x[:nimg].float()
            x = torch.cat(list(x), dim=2) if x.shape[0] > 1 else x[0]
            x = x.permute(1, 2, 0).numpy()
            return x[..., 0] if x.shape[-1] == 1 else x
        imgs = [tile(cols[0]["true"]) if cols[0] is not None else None] + [tile(c["rec"]) if c is not None else None for c in cols]
        heads = ["Ground truth"] + labels
        for ci, im in enumerate(imgs):
            ax = axes[di, ci]
            ax.axis("off")
            if im is not None:
                ax.imshow(im, cmap="gray" if im.ndim == 2 else None, vmin=0, vmax=1)
            if di == 0:
                ax.set_title(heads[ci], fontsize=7)
            if ci == 0:
                ax.text(-0.08, 0.5, DSN[ds], transform=ax.transAxes, rotation=90, va="center", ha="right", fontsize=7)
    fig.tight_layout(pad=0.2)
    fig.savefig(os.path.join(FIG, out + ".png"), dpi=300)
    fig.savefig(os.path.join(FIG, out + ".pdf"))
    plt.close(fig)


# ------------------------------------------------------------------ SQ2
def sq2():
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(7, 2.1))
    for ds_i, ds in enumerate(DS):
        ax = axes[ds_i]
        for r, mk in (("krum", "o"), ("median", "s"), ("fedavg", "^")):
            for dist, col in (("iid", "#4C72B0"), ("noniid", "#C44E52")):
                run = f"sq1/{ds}_{dist}_{r}"
                if not _ex(run):
                    continue
                c = sq2_correlations(run)
                s = summary(run)
                if c is None:
                    continue
                rows.append(dict(ds=ds, dist=dist, rule=r, rho_round=c["rho_round"], rho_client=c["rho_client"],
                                 psnr_high_e=c["psnr_high_e"], psnr_low_e=c["psnr_low_e"], gini=s["gini_E"],
                                 E_max_share=s["E_max_share"]))
                L = leakage(load(run)[1])
                ax.scatter([x["e"] for x in L["rows"]], [x["psnr"] for x in L["rows"]], s=6, marker=mk,
                           facecolors="none" if dist == "noniid" else col, edgecolors=col, linewidths=0.5,
                           label=f"{RN[r]} {'IID' if dist == 'iid' else 'non-IID'}")
        ax.set_xscale("symlog", linthresh=0.01)
        ax.set_xlabel("per-round exposure $e_i^t$")
        if ds_i == 0:
            ax.set_ylabel("PSNR of reconstruction (dB)")
        ax.set_title(DSN[ds])
    h, l = axes[-1].get_legend_handles_labels()
    fig.legend(h, l, fontsize=6, ncol=6, frameon=False, loc="lower center", markerscale=2.5, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(os.path.join(FIG, "fig6_sq2_exposure_leakage.png"), dpi=300)
    fig.savefig(os.path.join(FIG, "fig6_sq2_exposure_leakage.pdf"))
    plt.close(fig)
    json.dump(rows, open(os.path.join(TAB, "sq2_table.json"), "w"), indent=1)
    lines = ["| Dataset | Data | Rule | Spearman ρ (round: e vs PSNR) | Spearman ρ (client: E vs best PSNR) | PSNR e≥0.5 | PSNR e<0.5 | Gini(E) | max share of E |",
             "|---|---|---|---|---|---|---|---|---|"]
    f = lambda v, p=3: "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{p}f}"
    for r in rows:
        lines.append(f"| {DSN[r['ds']]} | {r['dist']} | {RN[r['rule']]} | {f(r['rho_round'])} | {f(r['rho_client'])} | "
                     f"{f(r['psnr_high_e'],2)} | {f(r['psnr_low_e'],2)} | {f(r['gini'])} | {f(r['E_max_share'])} |")
    open(os.path.join(TAB, "sq2_table.md"), "w").write("\n".join(lines) + "\n")
    # Lorenz curves of cumulative exposure
    fig, axes = plt.subplots(1, 3, figsize=(7, 2.0))
    for ds_i, ds in enumerate(DS):
        ax = axes[ds_i]
        for r, ls in (("krum", "-"), ("median", "--"), ("fedavg", ":")):
            for dist, col in (("iid", "#4C72B0"), ("noniid", "#C44E52")):
                run = f"sq1/{ds}_{dist}_{r}"
                if not _ex(run):
                    continue
                E = np.sort(summary(run)["E_honest"])
                cum = np.concatenate([[0], np.cumsum(E) / max(E.sum(), 1e-12)])
                ax.plot(np.linspace(0, 1, len(cum)), cum, ls, color=col, lw=0.9,
                        label=f"{RN[r]} {'IID' if dist == 'iid' else 'non-IID'}")
        ax.plot([0, 1], [0, 1], color="gray", lw=0.4)
        ax.set_title(DSN[ds])
        ax.set_xlabel("share of honest clients")
        if ds_i == 0:
            ax.set_ylabel("share of cumulative exposure")
    axes[-1].legend(fontsize=5, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig7_sq2_lorenz.png"), dpi=300)
    fig.savefig(os.path.join(FIG, "fig7_sq2_lorenz.pdf"))
    plt.close(fig)
    return rows


# ------------------------------------------------------------------ SQ3
SQ3M = ["eara_krum", "eara_median", "eara_krum_lam0", "bucketing_dp", "smea_dp", "nnm_dp", "krum_dp"]
SQ3N = {"eara_krum": "EARA-Krum", "eara_median": "EARA-Median", "eara_krum_lam0": "EARA-Krum (λ=0)",
        "bucketing_dp": "Bucketing+DP", "smea_dp": "SMEA+DP", "nnm_dp": "NNM+DP", "krum_dp": "Krum+DP"}


def sq3():
    rows = []
    for ds in DS:
        for m in SQ3M:
            run = f"sq3/{ds}_noniid_{m}"
            if not _ex(run):
                continue
            s = summary(run)
            adv = f"adaptive/{ds}_noniid_{m}"
            rows.append(dict(ds=ds, method=m, acc=s["acc"], max_psnr=s.get("max_psnr"), max_ssim=s.get("max_ssim"),
                             max_lpips=s.get("max_lpips"), mean_psnr=s.get("mean_psnr"), eps=s.get("eps_max"),
                             rounds=s["rounds"], stopped=s["stopped"],
                             acc_adaptive=summary(adv)["acc"] if _ex(adv) else None))
    json.dump(rows, open(os.path.join(TAB, "sq3_table.json"), "w"), indent=1)
    f = lambda v, p=2: "–" if v is None else f"{v:.{p}f}"
    lines = ["| Dataset | Method | Acc. (label flipping) | Acc. (adaptive) | Max-client PSNR | SSIM | LPIPS | Mean PSNR | ε |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {DSN[r['ds']]} | {SQ3N[r['method']]} | {f(r['acc'],3)} | {f(r['acc_adaptive'],3)} | {f(r['max_psnr'])} | "
                     f"{f(r['max_ssim'],3)} | {f(r['max_lpips'],3)} | {f(r['mean_psnr'])} | {f(r['eps'],1) if r['eps'] is None or r['eps'] < 1e4 else '%.2e' % r['eps']} |")
    open(os.path.join(TAB, "sq3_table.md"), "w").write("\n".join(lines) + "\n")
    # privacy-utility curve on CIFAR-10
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.2))
    for m in SQ3M:
        xs, acc, ps = [], [], []
        for Bv in (1e7, 1e8, 1e9):
            run = f"sq3/cifar10_noniid_{m}" if Bv == 1e8 else f"curve/cifar10_noniid_{m}_B{Bv:g}"
            if not _ex(run):
                continue
            s = summary(run)
            L = leakage(load(run)[1])
            xs.append(s.get("eps_max", np.nan))
            acc.append(s["acc"])
            ps.append(max(x["psnr"] for x in L["rows"] if x["round"] == 500) if L else np.nan)
        if xs:
            axes[0].plot(xs, acc, "o-", ms=3, lw=0.9, label=SQ3N[m])
            axes[1].plot(xs, ps, "o-", ms=3, lw=0.9, label=SQ3N[m])
    for ax, yl in zip(axes, ("test accuracy", "max-client PSNR, round 500 (dB)")):
        ax.set_xscale("log")
        ax.set_xlabel("ε (δ = 10⁻⁵)")
        ax.set_ylabel(yl)
    axes[0].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig9_sq3_privacy_utility.png"), dpi=300)
    fig.savefig(os.path.join(FIG, "fig9_sq3_privacy_utility.pdf"))
    plt.close(fig)
    return rows


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    os.makedirs(TAB, exist_ok=True)
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("sq1", "all"):
        sq1()
        recon_grid(["sq1/{ds}_noniid_fedavg", "sq1/{ds}_noniid_krum", "sq1/{ds}_noniid_median"],
                   ["FedAvg", "Krum", "Median"], "fig8_sq1_reconstructions")
    if what in ("sq2", "all"):
        sq2()
    if what in ("sq3", "all"):
        sq3()
        recon_grid(["sq1/{ds}_noniid_krum", "sq3/{ds}_noniid_krum_dp", "sq3/{ds}_noniid_eara_krum"],
                   ["Krum (no DP)", "Krum+DP", "EARA-Krum"], "fig10_sq3_reconstructions")
