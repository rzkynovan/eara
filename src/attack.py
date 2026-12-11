"""Inverting Gradients (Geiping et al., NeurIPS 2020) by the honest-but-curious
client, eq. (3): cosine loss between the simulated K-step update U(x, y; w^t)
and the observed aggregate Delta^t, plus a total-variation prior; signed
gradients with Adam and step decay. Plus PSNR / SSIM / LPIPS evaluation."""
import math
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from skimage.metrics import structural_similarity

_LPIPS = None


def tv(x):
    return (x[:, :, 1:, :] - x[:, :, :-1, :]).abs().mean() + (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean()


def simulate_update(flat, w, x, y, K, lr):
    """U(x, y; w): K local SGD steps from w on the batch (x, y), differentiable in x."""
    wk = w
    for _ in range(K):
        loss = F.cross_entropy(flat.forward(wk, x), y)
        (g,) = torch.autograd.grad(loss, wk, create_graph=True)
        wk = wk - lr * g
    return w - wk


def invert(flat, w, delta_obs, y, K, lr, shape, iters=1000, lr_att=0.1, beta_tv=0.1, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand((len(y),) + tuple(shape), generator=g).requires_grad_(True)
    w = w.detach().clone().requires_grad_(True)
    target = delta_obs.detach()
    tnorm = target.norm() + 1e-12
    opt = torch.optim.Adam([x], lr=lr_att)
    sched = torch.optim.lr_scheduler.MultiStepLR(
        opt, milestones=[int(iters * 3 / 8), int(iters * 5 / 8), int(iters * 7 / 8)], gamma=0.1)
    for _ in range(iters):
        opt.zero_grad()
        U = simulate_update(flat, w, x, y, K, lr)
        loss = 1 - (U * target).sum() / (U.norm() * tnorm + 1e-12) + beta_tv * tv(x)
        (gx,) = torch.autograd.grad(loss, x)
        x.grad = gx.sign()
        opt.step()
        sched.step()
        with torch.no_grad():
            x.clamp_(0, 1)
    return x.detach()


def _lpips_model():
    global _LPIPS
    if _LPIPS is None:
        import lpips
        _LPIPS = lpips.LPIPS(net="alex", verbose=False).eval()
    return _LPIPS


def _psnr(a, b):
    mse = ((a - b) ** 2).mean().item()
    return 10 * math.log10(1.0 / max(mse, 1e-10))


def evaluate(rec, truth):
    """Match reconstructions to ground-truth images (Hungarian on PSNR) and return
    per-image PSNR, SSIM, LPIPS for the matched pairs."""
    b = len(truth)
    P = np.array([[_psnr(rec[i], truth[j]) for j in range(b)] for i in range(b)])
    ri, cj = linear_sum_assignment(-P)
    psnr, ssim, lp = [], [], []
    net = _lpips_model()
    for i, j in zip(ri, cj):
        a, t = rec[i], truth[j]
        psnr.append(float(P[i, j]))
        an, tn = a.permute(1, 2, 0).numpy(), t.permute(1, 2, 0).numpy()
        ssim.append(float(structural_similarity(an, tn, data_range=1.0, channel_axis=2,
                                          win_size=min(7, an.shape[0] - (1 - an.shape[0] % 2)))))
        A3, T3 = a.unsqueeze(0), t.unsqueeze(0)
        if A3.shape[1] == 1:
            A3, T3 = A3.repeat(1, 3, 1, 1), T3.repeat(1, 3, 1, 1)
        if A3.shape[-1] < 64:  # LPIPS (AlexNet) evaluated at 64x64
            A3 = F.interpolate(A3, size=64, mode="bilinear", align_corners=False)
            T3 = F.interpolate(T3, size=64, mode="bilinear", align_corners=False)
        with torch.no_grad():
            lp.append(float(net(A3 * 2 - 1, T3 * 2 - 1)))
    return dict(psnr=psnr, ssim=ssim, lpips=lp)
