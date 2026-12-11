# EARA: Exposure-Aware Robust Aggregation

Code and results for *Exposure-Aware Robust Aggregation (EARA)* in federated learning.

Byzantine-robust rules such as Krum publish an update that comes from one client. A curious peer that sees the global models can then invert that client's update. EARA measures each client's **Aggregation Exposure**, the share of the published update that comes from that client. It then does three things:

1. checks each client's Rényi-DP budget,
2. averages the updates in random buckets of size *k*,
3. scales each bucket's Gaussian noise with its members' exposure.

The experiments cover 20 simulated clients on CIFAR-10, CH-MNIST (Kather 2016 colorectal histology) and LFW. Two clients are Byzantine, and one honest-but-curious client runs the Inverting Gradients attack.

## Setup

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash scripts/download_data.sh      # CIFAR-10, CH-MNIST (Zenodo 53169), LFW -> data/
```

The datasets are not stored in this repository. `scripts/download_data.sh` downloads them from the official sources and checks the SHA-256 checksum of the CH-MNIST archive. The first run builds tensor caches in `data/cache/`.

## Running the experiments

All configurations are defined in `src/experiments.py` and run as parallel single-thread jobs. Each run writes `log.json` (training, exposure, privacy accounting) and `attack.json` (PSNR/SSIM/LPIPS per round and target) to `results/<stage>/<run>/`.

```bash
python -m src.experiments sq1 --workers 8          # SQ1/SQ2: FedAvg, Krum, Median, IID and non-IID
python -m src.experiments lamval --workers 4       # choice of lambda (validation, seed 1)
python -m src.experiments sq3 --workers 8          # SQ3: EARA vs +DP baselines, B = 1e8
python -m src.experiments curve+adaptive+ksens+exclusion --workers 8
python -m src.experiments nnm+ablation+samebucket+mednorm+strong+seeds --workers 9
```

| Stage | What it runs |
|---|---|
| `sq1` | FedAvg, Krum and Median without DP on 3 datasets × IID/non-IID |
| `lamval` | EARA-Krum with λ ∈ {0, 5, 20, 50} on the validation seed |
| `sq3` | EARA-Krum, EARA-Krum (λ=0), EARA-Median, Bucketing/SMEA/NNM/Krum + DP |
| `curve` | privacy–utility curve, B ∈ {1e7, 1e8, 1e9} (CIFAR-10) |
| `adaptive`, `strong` | adaptive attacker; ALIE, IPM, noise-aware ALIE |
| `ksens`, `exclusion` | bucket size k ∈ {2, 3, 4}; budget filter past T and with σ₀ halved |
| `nnm`, `ablation`, `samebucket`, `mednorm` | EARA-NNM; bucketing-only and noise-only; same-bucket subtraction attack; norm-based Median exposure |
| `seeds` | seeds 1 and 2 for SQ1–SQ3 |

On an Apple M1 Pro (10 cores), one run takes 25–35 min for CIFAR-10 and LFW, and about 90 min for CH-MNIST, of which about 25 min is the attack. The full set of stages takes several days of CPU time.

## Analysis

```bash
python -m src.revision      # 3-seed means, Wilcoxon tests -> paper_results/rev_*.json
python -m src.rev_tables    # LaTeX tables -> paper/tables/rev_*.tex
python -m src.figures all   # figures
```

`paper_results/` and `results/**/{log,attack}.json` contain the outputs used for the reported numbers. Model snapshots (`snaps.pt`) and reconstructed images (`attack_imgs.pt`) are not included: they are large, and the reconstructions contain images from the datasets.

## Layout

```
src/
  fl.py           federated training loop, exposure tracking
  agg.py          robust rules (Krum, Median, NNM, SMEA, bucketing) and EARA (budget filter, bucketing, exposure-aware noise, RDP accounting)
  attack.py       Inverting Gradients (Geiping et al., 2020)
  run_train.py    one training run;  run_attack.py  offline attack on stored global models
  data.py         datasets and IID / Dirichlet(0.5) partitions
  model.py        small CNN (about 4.8e4 parameters)
  experiments.py  all experiment stages
  analysis.py, revision.py, rev_tables.py, figures.py   metrics, statistics, tables, figures
scripts/download_data.sh
paper_results/    aggregated results (JSON)
results/          per-run logs and attack metrics (JSON)
```

## Datasets

- **CIFAR-10**: Krizhevsky, *Learning Multiple Layers of Features from Tiny Images*, 2009.
- **CH-MNIST**: Kather et al., *Multi-class texture analysis in colorectal cancer histology*, Sci. Rep. 6, 27988, 2016. Zenodo record 53169, CC BY 4.0. The images are converted to 64×64 grayscale.
- **LFW**: Huang et al., *Labeled Faces in the Wild*, 2007. The experiments use the people with at least 20 images, resized to 32×32.
