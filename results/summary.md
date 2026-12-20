# Ablation summary

Δ loss = ablation_loss − baseline_loss (nats/token). Positive = worse without the component.

## cpt_ckpt__cpt_val

Baseline loss 1.9599, perplexity 7.099, 130,944 evaluated tokens, 84 ablations.

- **attention** (2): mean Δ +0.1113, max Δ +0.1593 (L21), min Δ +0.0632 (L7)
- **mamba** (26): mean Δ +0.1860, max Δ +2.1671 (L0), min Δ +0.0202 (L15)
- **mlp** (28): mean Δ +0.2229, max Δ +1.4555 (L0), min Δ +0.0198 (L14)
- **layer** (28): mean Δ +0.4220, max Δ +2.9479 (L0), min Δ +0.0345 (L14)

### Most harmful (top 15)

| rank | experiment | component | layer | ablation loss | Δ loss | ppl |
|---:|---|---|---:|---:|---:|---:|
| 1 | layer_L00 | layer | 0 | 4.9078 | +2.9479 | 135.35 |
| 2 | mamba_L00 | mamba | 0 | 4.1270 | +2.1671 | 61.99 |
| 3 | mlp_L00 | mlp | 0 | 3.4154 | +1.4555 | 30.43 |
| 4 | layer_L01 | layer | 1 | 3.2034 | +1.2435 | 24.62 |
| 5 | layer_L27 | layer | 27 | 2.9311 | +0.9712 | 18.75 |
| 6 | mlp_L01 | mlp | 1 | 2.8307 | +0.8708 | 16.96 |
| 7 | layer_L20 | layer | 20 | 2.7289 | +0.7690 | 15.32 |
| 8 | layer_L02 | layer | 2 | 2.7060 | +0.7461 | 14.97 |
| 9 | layer_L22 | layer | 22 | 2.6380 | +0.6781 | 13.99 |
| 10 | mlp_L27 | mlp | 27 | 2.5500 | +0.5901 | 12.81 |
| 11 | layer_L24 | layer | 24 | 2.5003 | +0.5404 | 12.19 |
| 12 | layer_L21 | layer | 21 | 2.4844 | +0.5245 | 11.99 |
| 13 | layer_L26 | layer | 26 | 2.4789 | +0.5190 | 11.93 |
| 14 | layer_L23 | layer | 23 | 2.4659 | +0.5060 | 11.77 |
| 15 | layer_L25 | layer | 25 | 2.4498 | +0.4899 | 11.59 |

### Least harmful (bottom 15)

| rank | experiment | component | layer | ablation loss | Δ loss | ppl |
|---:|---|---|---:|---:|---:|---:|
| 1 | mlp_L14 | mlp | 14 | 1.9797 | +0.0198 | 7.24 |
| 2 | mamba_L15 | mamba | 15 | 1.9801 | +0.0202 | 7.24 |
| 3 | mamba_L14 | mamba | 14 | 1.9805 | +0.0206 | 7.25 |
| 4 | mlp_L13 | mlp | 13 | 1.9857 | +0.0258 | 7.28 |
| 5 | mlp_L15 | mlp | 15 | 1.9864 | +0.0265 | 7.29 |
| 6 | mlp_L16 | mlp | 16 | 1.9921 | +0.0322 | 7.33 |
| 7 | mamba_L08 | mamba | 8 | 1.9934 | +0.0335 | 7.34 |
| 8 | mamba_L13 | mamba | 13 | 1.9938 | +0.0339 | 7.34 |
| 9 | mlp_L10 | mlp | 10 | 1.9941 | +0.0342 | 7.35 |
| 10 | layer_L14 | layer | 14 | 1.9944 | +0.0345 | 7.35 |
| 11 | mlp_L11 | mlp | 11 | 1.9957 | +0.0358 | 7.36 |
| 12 | mlp_L12 | mlp | 12 | 1.9986 | +0.0387 | 7.38 |
| 13 | mamba_L17 | mamba | 17 | 2.0001 | +0.0402 | 7.39 |
| 14 | mamba_L12 | mamba | 12 | 2.0001 | +0.0402 | 7.39 |
| 15 | mamba_L09 | mamba | 9 | 2.0011 | +0.0412 | 7.40 |

![delta](plots/cpt_ckpt__cpt_val_delta.png)

![top](plots/cpt_ckpt__cpt_val_top.png)

## cpt_ckpt__sft_val

Baseline loss 1.6921, perplexity 5.431, 80,399 evaluated tokens, 84 ablations.

- **attention** (2): mean Δ +0.1484, max Δ +0.2028 (L21), min Δ +0.0940 (L7)
- **mamba** (26): mean Δ +0.1810, max Δ +2.1887 (L0), min Δ -0.0179 (L12)
- **mlp** (28): mean Δ +0.1917, max Δ +1.4879 (L0), min Δ -0.0335 (L6)
- **layer** (28): mean Δ +0.3858, max Δ +2.9044 (L0), min Δ +0.0136 (L9)

### Most harmful (top 15)

| rank | experiment | component | layer | ablation loss | Δ loss | ppl |
|---:|---|---|---:|---:|---:|---:|
| 1 | layer_L00 | layer | 0 | 4.5965 | +2.9044 | 99.14 |
| 2 | mamba_L00 | mamba | 0 | 3.8808 | +2.1887 | 48.46 |
| 3 | mlp_L00 | mlp | 0 | 3.1800 | +1.4879 | 24.05 |
| 4 | layer_L01 | layer | 1 | 3.0848 | +1.3927 | 21.86 |
| 5 | mlp_L01 | mlp | 1 | 2.6553 | +0.9631 | 14.23 |
| 6 | layer_L27 | layer | 27 | 2.5915 | +0.8994 | 13.35 |
| 7 | layer_L02 | layer | 2 | 2.5680 | +0.8759 | 13.04 |
| 8 | layer_L22 | layer | 22 | 2.3618 | +0.6697 | 10.61 |
| 9 | layer_L21 | layer | 21 | 2.3509 | +0.6588 | 10.50 |
| 10 | layer_L24 | layer | 24 | 2.2654 | +0.5733 | 9.63 |
| 11 | layer_L25 | layer | 25 | 2.2118 | +0.5197 | 9.13 |
| 12 | layer_L26 | layer | 26 | 2.1956 | +0.5035 | 8.99 |
| 13 | mlp_L27 | mlp | 27 | 2.1843 | +0.4922 | 8.88 |
| 14 | mlp_L02 | mlp | 2 | 2.1716 | +0.4795 | 8.77 |
| 15 | layer_L23 | layer | 23 | 2.0559 | +0.3638 | 7.81 |

### Least harmful (bottom 15)

| rank | experiment | component | layer | ablation loss | Δ loss | ppl |
|---:|---|---|---:|---:|---:|---:|
| 1 | mlp_L06 | mlp | 6 | 1.6586 | -0.0335 | 5.25 |
| 2 | mlp_L07 | mlp | 7 | 1.6653 | -0.0269 | 5.29 |
| 3 | mamba_L12 | mamba | 12 | 1.6743 | -0.0179 | 5.33 |
| 4 | mlp_L13 | mlp | 13 | 1.6853 | -0.0068 | 5.39 |
| 5 | mamba_L09 | mamba | 9 | 1.6984 | +0.0063 | 5.47 |
| 6 | mlp_L09 | mlp | 9 | 1.6986 | +0.0065 | 5.47 |
| 7 | mlp_L11 | mlp | 11 | 1.7000 | +0.0079 | 5.47 |
| 8 | mlp_L14 | mlp | 14 | 1.7030 | +0.0108 | 5.49 |
| 9 | mlp_L15 | mlp | 15 | 1.7044 | +0.0123 | 5.50 |
| 10 | layer_L09 | layer | 9 | 1.7057 | +0.0136 | 5.51 |
| 11 | mlp_L10 | mlp | 10 | 1.7074 | +0.0153 | 5.51 |
| 12 | mlp_L05 | mlp | 5 | 1.7077 | +0.0155 | 5.52 |
| 13 | mlp_L08 | mlp | 8 | 1.7080 | +0.0159 | 5.52 |
| 14 | mlp_L12 | mlp | 12 | 1.7114 | +0.0192 | 5.54 |
| 15 | layer_L12 | layer | 12 | 1.7122 | +0.0200 | 5.54 |

![delta](plots/cpt_ckpt__sft_val_delta.png)

![top](plots/cpt_ckpt__sft_val_top.png)

## sft_ckpt__cpt_val

Baseline loss 1.9874, perplexity 7.297, 130,944 evaluated tokens, 84 ablations.

- **attention** (2): mean Δ +0.1106, max Δ +0.1603 (L21), min Δ +0.0609 (L7)
- **mamba** (26): mean Δ +0.1855, max Δ +2.1555 (L0), min Δ +0.0186 (L15)
- **mlp** (28): mean Δ +0.2192, max Δ +1.4288 (L0), min Δ +0.0183 (L14)
- **layer** (28): mean Δ +0.4135, max Δ +2.9491 (L0), min Δ +0.0316 (L14)

### Most harmful (top 15)

| rank | experiment | component | layer | ablation loss | Δ loss | ppl |
|---:|---|---|---:|---:|---:|---:|
| 1 | layer_L00 | layer | 0 | 4.9366 | +2.9491 | 139.29 |
| 2 | mamba_L00 | mamba | 0 | 4.1429 | +2.1555 | 62.99 |
| 3 | mlp_L00 | mlp | 0 | 3.4162 | +1.4288 | 30.45 |
| 4 | layer_L01 | layer | 1 | 3.1498 | +1.1623 | 23.33 |
| 5 | layer_L27 | layer | 27 | 2.9737 | +0.9862 | 19.56 |
| 6 | mlp_L01 | mlp | 1 | 2.7740 | +0.7865 | 16.02 |
| 7 | layer_L22 | layer | 22 | 2.6878 | +0.7004 | 14.70 |
| 8 | layer_L02 | layer | 2 | 2.6546 | +0.6672 | 14.22 |
| 9 | layer_L20 | layer | 20 | 2.6268 | +0.6394 | 13.83 |
| 10 | mlp_L27 | mlp | 27 | 2.5877 | +0.6003 | 13.30 |
| 11 | layer_L24 | layer | 24 | 2.5392 | +0.5518 | 12.67 |
| 12 | layer_L21 | layer | 21 | 2.5174 | +0.5300 | 12.40 |
| 13 | layer_L26 | layer | 26 | 2.5000 | +0.5126 | 12.18 |
| 14 | layer_L23 | layer | 23 | 2.4959 | +0.5084 | 12.13 |
| 15 | layer_L25 | layer | 25 | 2.4892 | +0.5017 | 12.05 |

### Least harmful (bottom 15)

| rank | experiment | component | layer | ablation loss | Δ loss | ppl |
|---:|---|---|---:|---:|---:|---:|
| 1 | mlp_L14 | mlp | 14 | 2.0057 | +0.0183 | 7.43 |
| 2 | mamba_L15 | mamba | 15 | 2.0060 | +0.0186 | 7.43 |
| 3 | mamba_L14 | mamba | 14 | 2.0064 | +0.0189 | 7.44 |
| 4 | mlp_L13 | mlp | 13 | 2.0116 | +0.0241 | 7.48 |
| 5 | mlp_L15 | mlp | 15 | 2.0132 | +0.0258 | 7.49 |
| 6 | mlp_L16 | mlp | 16 | 2.0167 | +0.0293 | 7.51 |
| 7 | layer_L14 | layer | 14 | 2.0190 | +0.0316 | 7.53 |
| 8 | mamba_L13 | mamba | 13 | 2.0215 | +0.0340 | 7.55 |
| 9 | mlp_L10 | mlp | 10 | 2.0232 | +0.0358 | 7.56 |
| 10 | mlp_L11 | mlp | 11 | 2.0238 | +0.0363 | 7.57 |
| 11 | mamba_L08 | mamba | 8 | 2.0257 | +0.0382 | 7.58 |
| 12 | mlp_L12 | mlp | 12 | 2.0267 | +0.0392 | 7.59 |
| 13 | mamba_L17 | mamba | 17 | 2.0268 | +0.0394 | 7.59 |
| 14 | mamba_L12 | mamba | 12 | 2.0274 | +0.0399 | 7.59 |
| 15 | mlp_L09 | mlp | 9 | 2.0278 | +0.0404 | 7.60 |

![delta](plots/sft_ckpt__cpt_val_delta.png)

![top](plots/sft_ckpt__cpt_val_top.png)

## sft_ckpt__sft_val

Baseline loss 1.3207, perplexity 3.746, 80,399 evaluated tokens, 84 ablations.

- **attention** (2): mean Δ +0.1119, max Δ +0.1730 (L21), min Δ +0.0508 (L7)
- **mamba** (26): mean Δ +0.1674, max Δ +2.0753 (L0), min Δ +0.0192 (L14)
- **mlp** (28): mean Δ +0.1968, max Δ +1.5041 (L0), min Δ +0.0170 (L13)
- **layer** (28): mean Δ +0.3933, max Δ +3.2553 (L0), min Δ +0.0319 (L14)

### Most harmful (top 15)

| rank | experiment | component | layer | ablation loss | Δ loss | ppl |
|---:|---|---|---:|---:|---:|---:|
| 1 | layer_L00 | layer | 0 | 4.5760 | +3.2553 | 97.13 |
| 2 | mamba_L00 | mamba | 0 | 3.3960 | +2.0753 | 29.84 |
| 3 | mlp_L00 | mlp | 0 | 2.8248 | +1.5041 | 16.86 |
| 4 | layer_L01 | layer | 1 | 2.5107 | +1.1900 | 12.31 |
| 5 | layer_L27 | layer | 27 | 2.2091 | +0.8884 | 9.11 |
| 6 | mlp_L01 | mlp | 1 | 2.1026 | +0.7819 | 8.19 |
| 7 | layer_L22 | layer | 22 | 1.9907 | +0.6700 | 7.32 |
| 8 | layer_L02 | layer | 2 | 1.9654 | +0.6447 | 7.14 |
| 9 | layer_L24 | layer | 24 | 1.8590 | +0.5382 | 6.42 |
| 10 | layer_L21 | layer | 21 | 1.8327 | +0.5120 | 6.25 |
| 11 | mlp_L27 | mlp | 27 | 1.8324 | +0.5117 | 6.25 |
| 12 | layer_L26 | layer | 26 | 1.8226 | +0.5018 | 6.19 |
| 13 | layer_L25 | layer | 25 | 1.7935 | +0.4728 | 6.01 |
| 14 | layer_L23 | layer | 23 | 1.7844 | +0.4637 | 5.96 |
| 15 | layer_L20 | layer | 20 | 1.7347 | +0.4140 | 5.67 |

### Least harmful (bottom 15)

| rank | experiment | component | layer | ablation loss | Δ loss | ppl |
|---:|---|---|---:|---:|---:|---:|
| 1 | mlp_L13 | mlp | 13 | 1.3377 | +0.0170 | 3.81 |
| 2 | mlp_L14 | mlp | 14 | 1.3382 | +0.0175 | 3.81 |
| 3 | mamba_L14 | mamba | 14 | 1.3399 | +0.0192 | 3.82 |
| 4 | mamba_L15 | mamba | 15 | 1.3437 | +0.0230 | 3.83 |
| 5 | mlp_L15 | mlp | 15 | 1.3439 | +0.0232 | 3.83 |
| 6 | mlp_L10 | mlp | 10 | 1.3447 | +0.0240 | 3.84 |
| 7 | mamba_L08 | mamba | 8 | 1.3459 | +0.0252 | 3.84 |
| 8 | mamba_L13 | mamba | 13 | 1.3462 | +0.0254 | 3.84 |
| 9 | mlp_L16 | mlp | 16 | 1.3470 | +0.0263 | 3.85 |
| 10 | mamba_L09 | mamba | 9 | 1.3478 | +0.0271 | 3.85 |
| 11 | mamba_L12 | mamba | 12 | 1.3480 | +0.0273 | 3.85 |
| 12 | mlp_L09 | mlp | 9 | 1.3503 | +0.0296 | 3.86 |
| 13 | mlp_L11 | mlp | 11 | 1.3506 | +0.0299 | 3.86 |
| 14 | mlp_L12 | mlp | 12 | 1.3516 | +0.0309 | 3.86 |
| 15 | mamba_L10 | mamba | 10 | 1.3521 | +0.0314 | 3.87 |

![delta](plots/sft_ckpt__sft_val_delta.png)

![top](plots/sft_ckpt__sft_val_top.png)

## CPT vs SFT on cpt_val

![cmp](plots/cpt_vs_sft_cpt_val.png)

## CPT vs SFT on sft_val

![cmp](plots/cpt_vs_sft_sft_val.png)

