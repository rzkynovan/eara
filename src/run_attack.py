"""Offline Inverting Gradients on the stored global models of one run.

For every stored round t and every honest target client i (the curious client
excluded), the attacker uses Delta^t = (w^t - w^{t+1}) / eta, the labels of
client i's batch (worst case for the defender) and simulates K local steps.
"""
import argparse
import json
import os
import torch

from . import data as D
from . import model as Mdl
from . import attack as Att


def attack_run(run_dir, iters, targets=None, rounds=None, save_images=True):
    torch.set_num_threads(1)
    log = json.load(open(os.path.join(run_dir, "log.json")))
    cfg = log["cfg"]
    ds = D.load(cfg["dataset"])
    flat = Mdl.Flat(Mdl.build(ds))
    st = torch.load(os.path.join(run_dir, "snaps.pt"))
    snaps = st["snaps"]
    n = cfg["n"]
    byz, curious = set(log["byz"]), log["curious"]
    if targets is None:
        targets = [i for i in range(n) if i not in byz and i != curious]
    out_path = os.path.join(run_dir, "attack.json")
    res = json.load(open(out_path)) if os.path.exists(out_path) else {}
    imgs = {}
    for t in sorted(snaps):
        if rounds is not None and t not in rounds:
            continue
        s = snaps[t]
        delta = (s["w"] - s["w_next"]) / cfg["eta"]
        for i in targets:
            key = f"{t}:{i}"
            if key in res:
                continue
            idx = s["batches"][i]
            x_true, y_true = ds["xtr"][idx], ds["ytr"][idx]
            rec = Att.invert(flat, s["w"], delta, y_true, cfg["K"], cfg["lr"], x_true.shape[1:],
                             iters=iters, seed=1000 * t + i)
            m = Att.evaluate(rec, x_true)
            m.update(e=float(s["e"][i]), round=t, client=i)
            if "e_norm" in s:
                m["e_norm"] = float(s["e_norm"][i])
            res[key] = m
            if save_images:
                imgs[key] = dict(rec=rec.half(), true=x_true.half())
            with open(out_path, "w") as fh:
                json.dump(res, fh)
    if save_images and imgs:
        p = os.path.join(run_dir, "attack_imgs.pt")
        old = torch.load(p) if os.path.exists(p) else {}
        old.update(imgs)
        torch.save(old, p)
    return res


def samebucket_run(run_dir, iters):
    """Reviewer #27. In rounds where the curious client c sits in the bucket S that
    Krum selects, Delta = mean_{j in S} clip(g_j) + noise. For each partner i in S
    the attacker inverts (a) Delta itself and (b) |S| * Delta - clip(g_c), which
    removes its own contribution and leaves the partner's update plus |S| * noise."""
    torch.set_num_threads(1)
    log = json.load(open(os.path.join(run_dir, "log.json")))
    cfg = log["cfg"]
    ds = D.load(cfg["dataset"])
    flat = Mdl.Flat(Mdl.build(ds))
    sb = torch.load(os.path.join(run_dir, "snaps.pt"))["sb_snaps"]
    c = log["curious"]
    out_path = os.path.join(run_dir, "samebucket.json")
    res = json.load(open(out_path)) if os.path.exists(out_path) else {}
    for t, s in sorted(sb.items()):
        delta = (s["w"] - s["w_next"]) / cfg["eta"]
        S = s["S"]
        for i in S:
            if i == c or i in log["byz"]:
                continue
            idx = s["batches"][i]
            x_true, y_true = ds["xtr"][idx], ds["ytr"][idx]
            for mode, target in (("plain", delta), ("subtract", len(S) * delta - s["gc_cur"])):
                key = f"{t}:{i}:{mode}"
                if key in res:
                    continue
                rec = Att.invert(flat, s["w"], target, y_true, cfg["K"], cfg["lr"], x_true.shape[1:],
                                 iters=iters, seed=1000 * t + i)
                m = Att.evaluate(rec, x_true)
                m.update(round=t, client=i, mode=mode, bucket=S)
                res[key] = m
                with open(out_path, "w") as fh:
                    json.dump(res, fh)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--targets", type=str, default=None)
    a = ap.parse_args()
    tg = [int(v) for v in a.targets.split(",")] if a.targets else None
    attack_run(a.run_dir, a.iters, tg)
