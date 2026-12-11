# ABSTRACT — results and conclusion sentences

*(English. These sentences replace the result/conclusion placeholders in the draft's abstract; the motivation and method sentences of the draft are unchanged.)*

On CIFAR-10, CH-MNIST, and LFW with 20 simulated clients, Krum raises the reconstruction quality of the most-leaking client by 2.7–6.0 dB PSNR over FedAvg. A client's per-round Aggregation Exposure correlates with how well it is reconstructed (Spearman ρ = 0.34–0.41), whereas the coordinate-wise Median does not leak more than FedAvg.

At the same (ε, δ), EARA with Krum lowers the worst-case PSNR by 1.6–5.3 dB relative to Krum without noise and reaches 8–24 percentage points higher accuracy than Krum with always-on DP. It also cuts the inequality of exposure (Gini 0.10–0.25 → ≤ 0.02).

Robust aggregation that selects updates should therefore account for whose data it exposes, although averaging-based rules (NNM, SMEA) with DP remain competitive and the ε reachable with 20 clients is far from a meaningful formal guarantee.

---

# VI. LIMITATIONS AND CONCLUSION

## A. Limitations

**The privacy level.** With *n* = 20 clients, all methods learned only at *B* ≥ 10⁷, i.e., ε ≈ 10⁶–10⁸.
- Our comparisons at "equal ε" are therefore comparisons of equally accounted noise. They are not a claim of practical client-level DP.
- Meaningful ε needs far more clients per round, as in cross-device FL [34], which a 20-client simulation cannot show.
- For EARA, the filter's realized budget at α = 8 is lower than the reported bound (ε ≈ 1.2·10⁷ vs. 1.9·10⁷ at *B* = 10⁸), because σᵢ ≥ σ₀. We report the conservative value.

**What is protected.** Proposition 1 covers the sequence of published models.
- The server sees raw client updates before it clips them and adds noise. A curious server is outside our threat model.
- Protecting against it needs secure aggregation or local noise, which costs the utility measured for the always-on DP baselines.

**The attack.**
- We evaluate one attack (Inverting Gradients) at three rounds per run. The attacker knows the target's labels.
- The attack is strongest early in training and on small batches (*b* = 4, *K* = 2), which we chose as the worst case for the defender. Larger batches and more local steps leak less (Section IV).
- Absolute PSNR values (10–18 dB) are lower than those reported for single-image gradients, because the curious client only sees the aggregate.
- Fig. 8 and Fig. 10 show the client with the best reconstruction under Krum, which is the worst case, not a typical one.

**Statistical scope.**
- All results come from one seed (seed 0; λ was validated on seed 1), so differences below about 1 dB PSNR or a few accuracy points should not be read as significant.
- The model is a small CNN (*d* ≈ 4.8·10⁴). Larger models may leak more [10].
- The adaptive attacker was evaluated for accuracy only.

**The Median.** The coordinate-wise Median did not leak more than FedAvg, and EARA-Median had low accuracy. Our hypothesis and EARA's benefit therefore apply to selection-based rules such as Krum, not to coordinate-wise rules.

## B. Conclusion

We asked whether Byzantine-robust aggregation increases privacy leakage, whether a client's Aggregation Exposure predicts that leakage, and whether exposure-aware noise can reduce it.

- **SQ1.** Selection-based robust aggregation increases leakage: Krum raised the worst-case reconstruction PSNR by 2.7–6.0 dB over FedAvg on all three datasets. The coordinate-wise Median did not.
- **SQ2.** Per-round exposure predicts leakage under Krum (ρ = 0.34–0.41): selected clients are reconstructed at 13–18 dB, unselected ones at the FedAvg floor. Cumulative exposure is unequal, more so with non-IID data, but it is not a reliable per-client predictor of the worst reconstruction.
- **SQ3.** At equal accounted privacy, EARA-Krum removed most of Krum's excess leakage. Compared with Krum with always-on DP, it gained 8–24 accuracy points, was more stable under an adaptive attacker, and spread exposure almost evenly. Exposure-aware noise (λ > 0) mainly evened out exposure and lowered the structural similarity of the worst reconstruction. Averaging-based rules with DP were as accurate or more accurate at comparable leakage.

Robust aggregation therefore has a privacy cost that falls on the clients it selects, and Aggregation Exposure makes that cost measurable. Future work should evaluate EARA with many more clients (so that ε becomes meaningful), against a curious server, with several seeds, and combined with averaging-based robust rules.
