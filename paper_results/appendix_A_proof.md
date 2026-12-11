# APPENDIX A — PROOF OF PROPOSITION 1

*(English, ready to paste into the paper. Notation follows Table II.)*

**Proof.** Fix an honest client *i*, an order α > 1, and two neighboring federations that differ only in the dataset of client *i* (client-level neighboring [34]). The randomness of the bucket assignment and of the Gaussian noise is independent of the data. An observer sees the sequence of published models *w*¹, *w*², …. We bound its Rényi divergence round by round, then compose.

*(i) Sensitivity.* Replacing *Dᵢ* changes the clipped update by at most ‖ḡᵢᵗ − ḡᵢ′ᵗ‖₂ ≤ 2*C*, because both updates have norm at most *C*. Only the mean of the bucket *Sⱼ* that contains *i* depends on *Dᵢ*, and that mean changes by at most 2*C*/|*Sⱼ*|.

*(ii) Per-round cost.* The Gaussian mechanism with ℓ₂-sensitivity Δ and noise 𝒩(0, σ²I) is (α, αΔ²/(2σ²))-RDP [39, Cor. 3]. With Δ = 2*C*/|*Sⱼ*| and σ = σⱼᵗ, releasing the noisy bucket mean h̃ⱼᵗ in (6) is (α, ρᵢᵗ)-RDP for client *i*, with ρᵢᵗ as in (8). The other bucket means do not depend on *Dᵢ* and cost nothing. If *i* is not active in round *t*, the round costs *i* nothing.

*(iii) Post-processing.* The robust rule *R*, the model update (1), the influence weights ωᵗ, and the exposure update (4) are functions of the released noisy bucket means and of earlier outputs only. By the post-processing property of RDP [39], publishing *w*ᵗ⁺¹ costs no more than releasing the bucket means.

*(iv) Adaptive composition with a filter.* In round *t*, the noise scale σᵢᵗ, the admission decision, and the bucket sizes depend only on outputs of rounds 1, …, *t*−1 (through Ēᵢᵗ⁻¹ and *bᵢ*) and on data-independent randomness. The per-round privacy parameters are therefore chosen adaptively. The Rényi filter of Feldman and Zrnic [25, Thm. 3.1] states that an adaptively composed sequence of mechanisms, in which each mechanism is (α, ρₜ)-RDP with ρₜ chosen from previous outputs, satisfies (α, *B*)-RDP whenever Σₜ ρₜ ≤ *B* holds with probability one. Algorithm 1 admits client *i* to round *t* only if *bᵢ* + ρ̄ᵢᵗ ≤ *B*, and then charges ρᵢᵗ ≤ ρ̄ᵢᵗ. This holds because |*Sⱼ*| ≥ *k* and σⱼᵗ ≥ σᵢᵗ. Hence Σₜ ρᵢᵗ ≤ *B* always, and client *i* satisfies (α, *B*)-RDP with respect to the sequence of published models. This argument does not use the behavior of any other client, so it holds against Byzantine and adaptive participants.

*(v) Conversion.* An (α, *B*)-RDP mechanism is (*B* + log(1/δ)/(α−1), δ)-DP for every δ ∈ (0, 1) [39, Prop. 3], which gives (9). This proves (a).

*(b) No exclusion before T.* With σ₀ = (2*C*/*k*)√(α*T*/(2*B*)) from (5) and σᵢᵗ ≥ σ₀, the worst-case cost (7) is ρ̄ᵢᵗ ≤ α(2*C*)²/(2*k*²σ₀²) = *B*/*T*. After *t* < *T* rounds, *bᵢ* ≤ *tB*/*T*, so *bᵢ* + ρ̄ᵢᵗ ≤ (*t*+1)*B*/*T* ≤ *B*. Client *i* is therefore admitted in every round *t* ≤ *T*. ∎

*Remark (choice of order).* The filter enforces the budget only at its fixed order α. For other orders, we use a bound that does not depend on the adaptive choices. In every round, |*Sⱼ*| ≥ *k* and σⱼᵗ ≥ σ₀ hold deterministically, so each round costs at most α′(2*C*)²/(2*k*²σ₀²) at any order α′ > 1. Over at most *T* rounds, every client is therefore (α′, *T*α′(2*C*)²/(2*k*²σ₀²))-RDP for all α′ > 1. The reported ε is the minimum of (9) over α′ ∈ {1.5, 2, 3, …, 64}. The individual spent budget *bᵢ* ≤ *B* at order α is reported per client as the filter's own accounting [25].
