# IV. EXPERIMENTAL SETUP

*(English, ready to paste. Bracketed citation numbers follow the numbers used in the draft's text.)*

**Datasets.** We use three image classification datasets.
- *CIFAR-10* (32×32 color, 10 classes, 50,000 training and 10,000 test images) allows comparison with prior work.
- *CH-MNIST* consists of the 5,000 colorectal histology tiles of Kather et al., which form 8 tissue classes. As in the FL literature, we convert them to 64×64 grayscale images and split them at random into 4,000 training and 1,000 test images.
- *LFW* consists of face images of the 62 people with at least 20 photographs each (3,023 images). We resize them to 32×32 color and split them per person into 80% training and 20% test images.

CH-MNIST and LFW serve as the privacy-sensitive data of the hospital and face scenarios.

**Federation.** There are *n* = 20 clients.
- Training data are split either IID (uniformly at random, in equal parts) or non-IID (for every class, a Dirichlet(0.5) draw decides each client's share of that class).
- Clients 1 and 2 are Byzantine (*f* = 2). They flip every label *y* to *C* − 1 − *y* for *C* classes.
- Client 20 is the honest-but-curious client. It trains honestly and attacks offline.
- The model is a small convolutional network with three 3×3 convolutional layers (16, 32, and 32 channels, ReLU, no batch normalization), adaptive average pooling to 4×4, and two fully connected layers (64 units, then the class layer). This gives *d* ≈ 4.8·10⁴ parameters. Input normalization is part of the network, so the attacker optimizes images in [0, 1].
- In every round, each client draws one batch of *b* = 4 images and runs *K* = 2 local SGD steps with learning rate 0.1 on that batch. The server uses η = 1 and trains for *T* = 1000 rounds.
- We chose *b* = 4 and *K* = 2 as the worst case for the defender. In a pilot run, Inverting Gradients on the update selected by Krum reached a PSNR of 16.0 dB with *b* = 4, *K* = 2, but only 11.7 dB with *b* = 8, *K* = 4.

**Attack.** The curious client attacks the published aggregates Δᵗ of rounds *t* ∈ {100, 500, 900}.
- It targets each of the 17 honest clients other than itself in turn. Each time, it uses that client's labels (worst case for the defender, Section III-A) and solves (3) with *K* = 2 simulated local steps.
- The optimizer is 1,500 iterations of Adam on signed gradients (learning rate 0.1, divided by 10 after 3/8, 5/8, and 7/8 of the iterations), with a total-variation weight β = 0.1 and a uniform random initialization. We chose β to give the strongest attack (the worst case for the defender): on the client selected by Krum in round 500 of the CIFAR-10 IID run, β ∈ {10⁻⁴, 10⁻², 0.05, 0.1, 0.3} gave PSNRs of 9.7, 11.9, 11.9, 13.8, and 13.2 dB.
- Reconstructions are matched to the client's true images by the Hungarian method on PSNR. We report PSNR, SSIM, and LPIPS (AlexNet, at 64×64), averaged over the *b* images of a batch.
- Per run, we report two quantities. *Max-client leakage* is the best reconstruction over the 17 targets in a round, averaged over the three rounds; it is what the curious client actually obtains. *Mean leakage* is the average over all round–target pairs.

**SQ1 and SQ2.** FedAvg (equal weights), Krum (with *f* = 2), and the coordinate-wise lower Median are applied to the raw client updates. Each rule is run on every dataset under IID and non-IID data. Aggregation Exposure is recorded in every round.
- For SQ2, we correlate the per-round exposure *eᵢᵗ* of a target with the PSNR of its reconstruction in that round (Spearman ρ, pooled over rounds).
- We also correlate the cumulative exposure *Eᵢᵀ* with the client's best PSNR over the attacked rounds.
- We measure inequality of exposure with the Gini coefficient of *Eᵢᵀ* over the honest clients.

**SQ3.** We compare the following methods, all with clipping norm *C* = 0.5, Rényi order α = 8, and δ = 10⁻⁵:
- EARA with Krum and with Median (bucket size *k* = 2, so *m* = 10 buckets and *m*_min = 7 for Krum, 5 for Median);
- EARA with λ = 0 (uniform noise, ablation);
- *always-on DP* versions of bucketing (Krum on random buckets of size 2), SMEA, NNM (followed by Krum), and Krum.

In the always-on DP baselines, every clipped update receives Gaussian noise of standard deviation σ_L = 2*C*√(α*T*/(2*B*)) in every round. This gives each client the same Rényi budget *B* at order α as EARA, and hence the same (ε, δ). The robust rule is then post-processing. EARA uses σ₀ from (5).
- λ is chosen on a separate validation run (CIFAR-10, non-IID, seed 1) from {0, 5, 20, 50}.
- The main comparison uses *B* = 10⁸ on non-IID data for all three datasets. A privacy–utility curve on CIFAR-10 uses *B* ∈ {10⁷, 10⁸, 10⁹}.
- The adaptive attacker (Section III-A) is evaluated on CIFAR-10. The sensitivity to *k* pairs *k* ∈ {2, 3, 4} with *f* = 1, because ⌊*n*/*k*⌋ ≥ 2*f* + 3 must hold.
- To show which clients the filter removes, we run EARA past *T* (1,300 rounds) and with σ₀ halved.

We report test accuracy after the last round. ε is the smallest value of (9) over α′ ∈ {1.5, 2, …, 64}, using the per-round bound of Section III-E.

**TABLE III. IMPLEMENTATION**

| Item | Value |
|---|---|
| Framework | Python 3.11.8, PyTorch 2.9.0, torchvision 0.24.0, lpips 0.1.4, scikit-image 0.22.0, SciPy 1.11.4, NumPy 1.26.4, scikit-learn 1.4.2 |
| Hardware | Apple M1 Pro (10 CPU cores), 16 GB RAM, macOS 15.3.2; all runs on CPU, one thread per job, 8 jobs in parallel |
| Clients, rounds | *n* = 20, *f* = 2 (1 for *k* ≥ 3), *T* = 1000 |
| Local training | *b* = 4, *K* = 2, learning rate 0.1, η = 1 |
| EARA | *C* = 0.5, *k* = 2, α = 8, δ = 10⁻⁵, σ₀ from (5), λ from validation |
| Attack | Inverting Gradients, 1500 iterations, β = 0.1, rounds {100, 500, 900}, 17 targets |
| Seeds | 0 (main), 1 (λ validation) |
| Code | `eara/src/` (data.py, model.py, agg.py, fl.py, attack.py, experiments.py, analysis.py) |
