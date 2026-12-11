# V. RESULTS AND DISCUSSION

*(English, ready to paste. Tables IV–VI correspond to `sq1_table.md`, `sq2_table.md`, `sq3_table.md`. All numbers are from seed 0 and are produced by `python -m src.figures all` from `results/`. Tables: `paper_results/sq{1,2,3}_table.md`. Figures: `figures/fig5`–`fig10`.)*

## A. SQ1: Does robust aggregation increase leakage?

Table IV and Fig. 5 report reconstruction quality for FedAvg, Krum, and the coordinate-wise Median.

**Krum leaks the most.** Krum gives the highest max-client PSNR in all six dataset–distribution settings.
- Compared with FedAvg, max-client PSNR rises by 3.3/2.7 dB on CIFAR-10 (IID/non-IID), 6.0/5.7 dB on CH-MNIST, and 3.4/3.5 dB on LFW.
- Max-client SSIM is also highest for Krum in five of the six settings. It reaches 0.29 on CIFAR-10 IID and 0.36 on CH-MNIST non-IID, against 0.07–0.24 for FedAvg.
- Fig. 8 shows the effect: for the client Krum selects, the reconstructions keep the outline of the object or the tissue layout. Under FedAvg, the same client's reconstructions are noise.

**The excess leakage sits on the selected client.** Mean leakage over all round–target pairs differs by at most 1.9 dB between the rules (e.g., 9.7 vs. 8.8 dB on CIFAR-10 IID). The gain under Krum is concentrated in the one client it selects in each round, and the curious client only needs that one.

**The Median does not leak more than FedAvg.** Its max-client PSNR lies within 0.95 dB of FedAvg in five settings and is 1.4 dB higher on LFW IID. Its SSIM exceeds FedAvg's only on CH-MNIST IID (0.25 vs. 0.10).
- This finding qualifies the hypothesis of Section I for coordinate-wise rules.
- The Median takes each coordinate from a different client. The published update therefore matches no single client's update, even though one client can supply up to 44% of the coordinates (Section V-B).
- Selection rules (Krum) and coordinate-wise rules (Median) should therefore be treated separately: the first concentrates leakage, the second concentrates exposure.

**Utility.** With *f* = 2 label-flipping clients out of 20, FedAvg reaches the best accuracy in every setting (0.48/0.46 on CIFAR-10, 0.70/0.66 on CH-MNIST, 0.42/0.42 on LFW). Krum and Median stay 0.12–0.36 below it.
- With *b* = 4, the honest updates are noisy, so Krum (one update) and the Median (a per-coordinate order statistic) discard much useful signal.
- At this attack strength, robustness is paid for with both accuracy and, for Krum, privacy. This is the cost EARA is meant to reduce.

## B. SQ2: Does exposure predict leakage?

Table V and Figs. 6–7 relate Aggregation Exposure to leakage.

**Per-round exposure predicts leakage under Krum.**
- The Spearman correlation between a target's exposure *eᵢᵗ* and its PSNR in that round is +0.34 to +0.41 in all six Krum settings.
- Targets with *eᵢᵗ* = 1 (selected) are reconstructed at 13.1–17.9 dB. Unselected targets are reconstructed at 8.8–10.6 dB (Fig. 6), which is the floor reached by FedAvg.
- Under the Median, the correlation is between −0.18 and +0.18. Under FedAvg with IID data, exposure is constant (1/*n*) and carries no information.

**Cumulative exposure is not a stable predictor of a client's worst-case leakage.**
- The correlation between *Eᵢᵀ* and a client's best PSNR over the three attacked rounds is weak and changes sign: −0.19 to +0.36 under Krum, −0.46 to +0.48 under the Median.
- With three attacked rounds per client, the best PSNR mainly depends on whether the client happened to be selected in one of those rounds, not on how often it was selected overall.
- We therefore use exposure as a per-round signal of risk, which is what EARA does through Ē in (5), and not as a per-client leakage score.

**Exposure is unequal, and more so with non-IID data** (Fig. 7).
- The Gini coefficient of *Eᵢᵀ* over honest clients rises from IID to non-IID data under FedAvg (0 → 0.11–0.24, because the weights then follow data size) and under Krum (0.07–0.14 → 0.15–0.34).
- The Median is the most unequal rule (Gini 0.41–0.53). One client supplies 26–44% of all coordinates over training.
- Clients with atypical data are selected more or less often than the others. This is the inequality that exposure-aware noise in EARA is designed to even out.

## C. SQ3: EARA versus robust baselines with always-on DP

Table VI compares all methods on non-IID data at *B* = 10⁸. With α = 8 and δ = 10⁻⁵, every method then has the same reported ε = 1.9·10⁷ (Section III-E). Fig. 9 shows the privacy–utility curve on CIFAR-10, and Fig. 10 shows reconstructions.

**Scale of ε.** A value of ε ≈ 10⁷ is no meaningful formal guarantee. With *n* = 20 clients, no method learned anything at *B* ≤ 10⁶ (pilot runs, Section IV), which is consistent with the robustness–privacy–utility trilemma [20]. The results below therefore compare how much privacy noise *at equal accounting* buys against a real reconstruction attack. They are not a claim of practical client-level DP.

**EARA removes most of Krum's excess leakage.** Compared with Krum without DP on the same non-IID data (Section V-A):
- max-client PSNR falls from 13.1/17.9/15.7 dB to 11.5/12.6/12.9 dB on CIFAR-10/CH-MNIST/LFW, a drop of 1.6/5.3/2.8 dB;
- max-client SSIM falls from 0.19/0.36/0.25 to 0.05/0.07/0.06.

The reconstructions in Fig. 10 no longer show the object, the tissue structure, or the face.

**EARA versus Krum with always-on DP.** At the same ε:
- EARA-Krum has 8.1/23.6/11.1 percentage points higher accuracy (0.343/0.656/0.329 vs. 0.262/0.420/0.218);
- its max-client PSNR is within 0.9 dB of Krum+DP, and its SSIM is lower on all three datasets;
- its exposure is far more even: the Gini coefficient is 0.013/0.018/0.007, against 0.111/0.252/0.104 for Krum+DP.

Bucketing lets one noisy bucket mean, rather than one noisy update, be selected. EARA adds the exposure-aware noise and the filter on top of this.

**EARA does not dominate the averaging-based defenses.** NNM+DP and SMEA+DP reach the highest accuracy on CIFAR-10 (0.439 and 0.448) and LFW (0.374 each), and NNM+DP also on CH-MNIST (0.696 vs. 0.656 for EARA-Krum). Their max-client leakage is comparable: 10.4–12.4 dB for NNM and 11.1–13.1 dB for SMEA, against 11.5–12.9 dB for EARA-Krum.
- These rules average about *n* − *f* noisy updates, so the noise in the published update shrinks by roughly √18.
- EARA-Krum selects one bucket mean of *k* = 2 clients, so it averages only two.
- At equal ε, how many clients a rule averages over matters more for utility than the exposure-aware noise. We expect EARA to be more useful for rules that select or trim, where exposure is concentrated.

**Ablation: λ = 5 vs. λ = 0.**
- Exposure-aware noise reduces the exposure Gini by a factor of 4–9 (0.052/0.116/0.061 → 0.013/0.018/0.007) and halves max-client SSIM on CH-MNIST (0.138 → 0.069) and LFW (0.123 → 0.063). Max-client PSNR changes by at most 0.13 dB.
- Accuracy changes by −2.0, +14.9, and −1.3 percentage points.
- The benefit of λ > 0 is therefore a more even distribution of exposure and a lower structural similarity of the worst reconstruction. Lower PSNR is not part of that benefit.

**EARA-Median is not useful at this scale.** Its accuracy is 0.16–0.23, close to chance on CIFAR-10. On CH-MNIST it leaks more than every other DP method (14.1 dB, SSIM 0.27). With *m* = 10 noisy bucket means, the per-coordinate median sits on the noise rather than on the signal.

**Privacy–utility curve** (CIFAR-10, Fig. 9; ε = 1.9·10⁶, 1.9·10⁷, 1.9·10⁸):
- EARA-Krum reaches 0.141/0.343/0.409 accuracy, against 0.102/0.262/0.349 for Krum+DP and 0.098/0.363/0.379 for bucketing+DP. At the weakest privacy level, it is the best Krum-based method.
- At ε = 1.9·10⁶, only SMEA+DP (0.394) and NNM+DP (0.405) learn.
- Round-500 leakage stays between 10.0 and 13.5 dB for all methods. The one exception is Krum+DP at ε = 1.9·10⁶ (14.6 dB), whose model has not left the initialization (accuracy 0.10), where inversion is easier.

**Adaptive attacker** (CIFAR-10, *B* = 10⁸; accuracy under label flipping → adaptive):
- EARA-Krum 0.343 → 0.331, EARA-Krum (λ = 0) 0.363 → 0.355, bucketing+DP 0.363 → 0.334, SMEA+DP 0.448 → 0.444, NNM+DP 0.439 → 0.440;
- Krum+DP 0.262 → 0.172 (−9.0 points), EARA-Median 0.163 → 0.130.

An adaptive update that is scaled to norm *C* and placed at the median distance from the honest updates is selected by Krum when it acts alone. In a random bucket, it is averaged with an honest update first.

**Bucket size *k*** (CIFAR-10, *f* = 1, *B* = 10⁸):
- *k* = 2/3/4 gives accuracy 0.397/0.409/0.428 and max-client PSNR 11.20/11.15/11.12 dB (SSIM 0.083/0.020/0.020).
- Krum+DP with *f* = 1 reaches 0.248.

A larger *k* averages more clients per bucket and lowers the noise needed by (5), so it helps both utility and privacy, as long as ⌊*n*/*k*⌋ ≥ 2*f* + 3 holds.

**Exclusion by the filter** (CIFAR-10, *B* = 10⁸):
- *Running past T.* In 1,300 rounds, no client is excluded. Each client spends only 82.3–82.8% of *B*, because with λ = 5 the noise σᵢ exceeds σ₀ and every round costs less than the worst case *B*/*T*.
- *Halving σ₀.* The worst-case cost per round becomes 4*B*/*T*.
  - The first two clients (honest clients 11 and 18) are excluded in round 391.
  - Training stops in round 397, when 10 clients have been excluded and ⌊|𝒜|/*k*⌋ = 5 < *m*_min = 7. Accuracy is then 0.31.
  - Clients with the lowest exposure receive the least noise and therefore exhaust their budget first. Still, all ten exclusions fall within seven rounds.
- In practice, the filter acts as a budget-driven stopping rule rather than removing selected clients early. Proposition 1(b) — no exclusion before *T* with σ₀ from (5) — holds in all our runs.

### λ selection (validation run)

On the validation run (CIFAR-10, non-IID, seed 1, *B* = 10⁸, EARA-Krum):

| λ | Acc. | Max-client PSNR | Max SSIM | Gini(E) |
|---|---|---|---|---|
| 0 | 0.391 | 11.48 | 0.068 | 0.055 |
| 5 | 0.348 | 11.49 | 0.043 | 0.009 |
| 20 | 0.299 | 11.25 | 0.043 | 0.004 |
| 50 | 0.195 | 12.40 | 0.043 | 0.002 |

- We use λ = 5, the smallest value that cuts the Gini coefficient of exposure by more than 80%.
- Larger λ costs a further 5–15 percentage points of accuracy without reducing leakage.
- Max-client PSNR is already close to the attack floor at λ = 0 (11.5 dB vs. 13.1 dB for Krum without DP on the same data). λ mainly evens out exposure rather than lowering the worst-case reconstruction.
