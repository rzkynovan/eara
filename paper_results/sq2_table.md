| Dataset | Data | Rule | Spearman ρ (round: e vs PSNR) | Spearman ρ (client: E vs best PSNR) | PSNR e≥0.5 | PSNR e<0.5 | Gini(E) | max share of E |
|---|---|---|---|---|---|---|---|---|
| CIFAR-10 | iid | Krum | 0.396 | -0.163 | 13.51 | 9.49 | 0.073 | 0.064 |
| CIFAR-10 | noniid | Krum | 0.408 | -0.108 | 13.08 | 8.80 | 0.148 | 0.080 |
| CIFAR-10 | iid | Median | -0.179 | -0.137 | – | 7.99 | 0.414 | 0.255 |
| CIFAR-10 | noniid | Median | -0.111 | 0.475 | – | 8.36 | 0.500 | 0.353 |
| CIFAR-10 | iid | FedAvg | – | – | – | 8.80 | 0.000 | 0.050 |
| CIFAR-10 | noniid | FedAvg | 0.215 | 0.620 | – | 8.80 | 0.204 | 0.092 |
| CH-MNIST | iid | Krum | 0.408 | -0.187 | 17.40 | 10.58 | 0.105 | 0.077 |
| CH-MNIST | noniid | Krum | 0.391 | 0.360 | 17.89 | 9.99 | 0.339 | 0.132 |
| CH-MNIST | iid | Median | -0.156 | -0.461 | – | 9.05 | 0.426 | 0.334 |
| CH-MNIST | noniid | Median | 0.056 | 0.216 | – | 9.05 | 0.519 | 0.435 |
| CH-MNIST | iid | FedAvg | – | – | – | 9.65 | 0.000 | 0.050 |
| CH-MNIST | noniid | FedAvg | -0.065 | -0.025 | – | 9.31 | 0.242 | 0.081 |
| LFW | iid | Krum | 0.385 | -0.067 | 14.63 | 9.21 | 0.144 | 0.072 |
| LFW | noniid | Krum | 0.340 | 0.042 | 15.51 | 10.04 | 0.267 | 0.118 |
| LFW | iid | Median | 0.181 | 0.022 | – | 9.55 | 0.527 | 0.431 |
| LFW | noniid | Median | -0.082 | -0.304 | 10.83 | 9.97 | 0.503 | 0.375 |
| LFW | iid | FedAvg | – | – | – | 10.33 | 0.000 | 0.050 |
| LFW | noniid | FedAvg | 0.059 | 0.022 | – | 10.20 | 0.108 | 0.077 |
