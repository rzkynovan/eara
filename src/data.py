"""Datasets (CIFAR-10, CH-MNIST, LFW) and client partitions.

Images are kept in [0, 1]; normalization lives inside the model so that the
inversion attacker optimizes images directly in pixel space.
"""
import os
import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
CACHE = os.path.join(ROOT, "cache")


def _cache(name, build):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"{name}.pt")
    if os.path.exists(path):
        return torch.load(path, weights_only=False)
    out = build()
    torch.save(out, path)
    return out


def _cifar10():
    import torchvision
    tr = torchvision.datasets.CIFAR10(ROOT, train=True, download=False)
    te = torchvision.datasets.CIFAR10(ROOT, train=False, download=False)
    f = lambda d: torch.tensor(d.data).permute(0, 3, 1, 2).float() / 255.0
    return dict(xtr=f(tr), ytr=torch.tensor(tr.targets), xte=f(te), yte=torch.tensor(te.targets),
                classes=10, name="cifar10")


def _chmnist(seed=0):
    """Kather et al. (2016) colorectal histology, 5000 tiles, 8 classes.
    Converted to 64x64 grayscale, as in the CH-MNIST version used by FL work."""
    from PIL import Image
    base = os.path.join(ROOT, "chmnist", "Kather_texture_2016_image_tiles_5000")
    classes = sorted(d for d in os.listdir(base) if not d.startswith("."))
    xs, ys = [], []
    for c, cname in enumerate(classes):
        for fn in sorted(os.listdir(os.path.join(base, cname))):
            if not fn.lower().endswith((".tif", ".tiff", ".png", ".jpg")):
                continue
            im = Image.open(os.path.join(base, cname, fn)).convert("L").resize((64, 64), Image.BILINEAR)
            xs.append(np.asarray(im, dtype=np.float32) / 255.0)
            ys.append(c)
    x = torch.tensor(np.stack(xs)).unsqueeze(1)
    y = torch.tensor(ys)
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(y), generator=g)
    x, y = x[perm], y[perm]
    n_te = 1000  # 4000 train / 1000 test
    return dict(xtr=x[n_te:], ytr=y[n_te:], xte=x[:n_te], yte=y[:n_te], classes=len(classes),
                class_names=classes, name="chmnist")


def _lfw(seed=0):
    """LFW people with at least 20 images each, colour, resized to 32x32."""
    from sklearn.datasets import fetch_lfw_people
    import torch.nn.functional as F
    d = fetch_lfw_people(data_home=os.path.join(ROOT, "lfw"), min_faces_per_person=20,
                         color=True, resize=0.5, download_if_missing=False)
    x = torch.tensor(d.images).float().permute(0, 3, 1, 2)
    x = x / 255.0 if x.max() > 1.5 else x
    x = F.interpolate(x, size=(32, 32), mode="bilinear", align_corners=False, antialias=True).clamp(0, 1)
    y = torch.tensor(d.target)
    g = torch.Generator().manual_seed(seed)
    tr_idx, te_idx = [], []
    for c in range(len(d.target_names)):  # stratified 80/20 split
        idx = (y == c).nonzero().flatten()
        idx = idx[torch.randperm(len(idx), generator=g)]
        n_te = max(1, int(round(0.2 * len(idx))))
        te_idx.append(idx[:n_te]); tr_idx.append(idx[n_te:])
    tr_idx, te_idx = torch.cat(tr_idx), torch.cat(te_idx)
    return dict(xtr=x[tr_idx], ytr=y[tr_idx], xte=x[te_idx], yte=y[te_idx], classes=len(d.target_names),
                class_names=[str(v) for v in d.target_names], name="lfw")


def load(name):
    if name == "cifar10":
        return _cache("cifar10", _cifar10)
    if name == "chmnist":
        return _cache("chmnist", _chmnist)
    if name == "lfw":
        return _cache("lfw", _lfw)
    raise ValueError(name)


def partition(y, n, noniid, seed, dir_alpha=0.5):
    """Split sample indices over n clients: uniform at random (IID) or with
    per-class Dirichlet(dir_alpha) proportions (non-IID label distributions)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    if not noniid:
        idx = rng.permutation(len(y))
        return [torch.tensor(s) for s in np.array_split(idx, n)]
    classes = np.unique(y)
    while True:
        parts = [[] for _ in range(n)]
        for c in classes:
            idx = rng.permutation(np.where(y == c)[0])
            prop = rng.dirichlet(dir_alpha * np.ones(n))
            cuts = (np.cumsum(prop) * len(idx)).astype(int)[:-1]
            for i, s in enumerate(np.split(idx, cuts)):
                parts[i].extend(s.tolist())
        if min(len(p) for p in parts) >= 16:  # every client can fill a batch
            return [torch.tensor(rng.permutation(p)) for p in parts]
