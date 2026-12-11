"""Train one configuration. Usage: python -m src.run_train '<json cfg>' <out_dir>"""
import json
import sys
import torch

from . import fl

DEFAULTS = dict(n=20, f=2, b=8, K=4, lr=0.05, eta=1.0, T=300, method="fedavg", rule="krum", C=None,
                k=2, lam=0.0, B=None, alpha=8.0, delta=1e-5, dp=False, adaptive=False, noniid=False,
                seed=0, attack_rounds=[], eval_every=25)

if __name__ == "__main__":
    torch.set_num_threads(1)
    cfg = dict(DEFAULTS)
    cfg.update(json.loads(sys.argv[1]))
    log = fl.run(cfg, sys.argv[2])
    print(json.dumps(dict(out=sys.argv[2], final_acc=log["final_acc"], time_s=round(log["time_s"], 1),
                          rounds=log["rounds_run"])))
