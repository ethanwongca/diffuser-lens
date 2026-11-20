# Run summary: maze2d-large-v1
Run: `<repo>/runs/maze2d-large-v1_full`; wall threshold 0.05

## 1. Planner failures

| collection | plans | wall failure | rollout success | success if wall hit | success if clear |
|---|---|---|---|---|---|
| train | 10000 | 20.2% | 91.8% | 72.3% | 96.7% |
| heldout | 1000 | 20.5% | 91.1% | 71.2% | 96.2% |
| pairs_train | 10000 | 32.0% | 85.9% | 71.2% | 92.8% |
| pairs_test | 5000 | 31.9% | 86.0% | 70.9% | 93.1% |

Mixed (start cell, goal cell) pairs used for the within-pair collections: 50

## 2. SAE quality and faithfulness

Reconstruction on held-out plans; splice-in = plan with the block update replaced by the SAE reconstruction (Multi2D: random goals). Plan L2 is the mean waypoint distance to the unmodified plan; ablating the block is the floor.

| block | SAE | expl. var. | norm. MSE | L0 | dead | success (base / ablate / SAE) | plan L2 (ablate / SAE) |
|---|---|---|---|---|---|---|---|
| model.downs.2.1 | 2048 | 0.912 | 0.069 | 16.0 | 0.0% | 0.90 / 0.49 / 0.86 | 2.310 / 0.264 |
| model.downs.2.1 | 4096 | 0.923 | 0.061 | 16.0 | 0.0% | 0.90 / 0.49 / 0.87 | 2.310 / 0.191 |
| model.mid_block2 | 2048 | 0.814 | 0.154 | 16.0 | 0.0% | 0.90 / 0.68 / 0.89 | 1.598 / 0.286 |
| model.mid_block2 | 4096 | 0.831 | 0.139 | 16.0 | 0.0% | 0.90 / 0.68 / 0.89 | 1.598 / 0.237 |
| model.ups.0.1 | 1024 | 0.838 | 0.128 | 16.0 | 0.0% | 0.90 / 0.64 / 0.88 | 1.711 / 0.170 |
| model.ups.0.1 | 2048 | 0.844 | 0.120 | 16.0 | 0.0% | 0.90 / 0.64 / 0.90 | 1.711 / 0.143 |

## 3. Feature labels

Per denoising step t: share of features with |Spearman rho| > 0.5 over all tokens (a common labelling threshold), over only the tokens where the feature fires, and share that are selective (property mean where firing > 1 sd from overall).

| block | t | active | rho all tokens | rho firing tokens | selective | selective features per property |
|---|---|---|---|---|---|---|
| model.downs.2.1 | 192 | 3975/4096 | 0.0% | 11.4% | 82.5% | x 975, y 1060, vx 489, vy 444, speed 601, wall_distance 60, goal_distance 1100 |
| model.downs.2.1 | 128 | 4046/4096 | 0.0% | 10.8% | 88.2% | x 985, y 1028, vx 793, vy 739, speed 704, wall_distance 78, goal_distance 966 |
| model.downs.2.1 | 64 | 3952/4096 | 0.0% | 10.8% | 89.9% | x 801, y 894, vx 789, vy 741, speed 724, wall_distance 69, goal_distance 748 |
| model.downs.2.1 | 0 | 3404/4096 | 0.1% | 13.3% | 89.8% | x 536, y 582, vx 545, vy 508, speed 477, wall_distance 59, goal_distance 379 |
| model.downs.2.1 | candidates | success feature 3023, failure feature 3723, wall feature 2479 (selectivity -2.50) | | | | |
| model.mid_block2 | 192 | 4095/4096 | 0.0% | 14.7% | 68.8% | x 611, y 745, vx 757, vy 755, speed 382, wall_distance 57, goal_distance 479 |
| model.mid_block2 | 128 | 4095/4096 | 0.0% | 12.4% | 78.0% | x 581, y 668, vx 941, vy 930, speed 628, wall_distance 78, goal_distance 382 |
| model.mid_block2 | 64 | 4085/4096 | 0.0% | 10.8% | 82.2% | x 486, y 550, vx 853, vy 827, speed 616, wall_distance 80, goal_distance 272 |
| model.mid_block2 | 0 | 3370/4096 | 0.0% | 12.3% | 83.2% | x 338, y 395, vx 514, vy 511, speed 380, wall_distance 76, goal_distance 117 |
| model.mid_block2 | candidates | success feature 1185, failure feature 2193, wall feature 2607 (selectivity -2.46) | | | | |
| model.ups.0.1 | 192 | 2046/2048 | 0.0% | 2.2% | 65.7% | x 208, y 172, vx 470, vy 450, speed 190, wall_distance 16, goal_distance 67 |
| model.ups.0.1 | 128 | 2047/2048 | 0.0% | 3.7% | 70.1% | x 237, y 181, vx 497, vy 471, speed 268, wall_distance 20, goal_distance 45 |
| model.ups.0.1 | 64 | 2045/2048 | 0.0% | 4.9% | 68.5% | x 240, y 214, vx 416, vy 396, speed 252, wall_distance 28, goal_distance 49 |
| model.ups.0.1 | 0 | 1265/2048 | 0.4% | 19.0% | 70.8% | x 169, y 143, vx 168, vy 119, speed 176, wall_distance 23, goal_distance 70 |
| model.ups.0.1 | candidates | success feature 2023, failure feature 927, wall feature 187 (selectivity -1.26) | | | | |

### Feature maps

Each panel: held-out plans; points are block positions (the mean of the waypoints they cover), coloured by the feature activation where it fires. Panels are the most selective feature per property, plus the steering candidates.

![model.downs.2.1](features_model.downs.2.1.png)

![model.mid_block2](features_model.mid_block2.png)

![model.ups.0.1](features_model.ups.0.1.png)


## 4. Early failure detection

Logistic regression per denoising step (t = T-1 is the first, noisiest step). `random`: random starts/goals, AUC over all test plans. `pairs`: each batch repeats one start/goal, so within-pair AUC measures only what the diffusion noise decides (0.5 = chance).

**random** (roc_auc), at the first, 1/4, 1/2 and last recorded step:

| block | test fail | sae | raw | plan | cond |
|---|---|---|---|---|---|
| model.downs.2.1 | 20.5% | 0.70 / 0.68 / 0.74 / 0.77 | 0.74 / 0.76 / 0.78 / 0.82 | 0.56 / 0.56 / 0.60 / 0.66 | 0.71 / 0.71 / 0.71 / 0.71 |
| model.mid_block2 | 20.5% | 0.68 / 0.76 / 0.82 / 0.82 | 0.74 / 0.81 / 0.84 / 0.87 | 0.56 / 0.56 / 0.60 / 0.66 | 0.71 / 0.71 / 0.71 / 0.71 |
| model.ups.0.1 | 20.5% | 0.70 / 0.79 / 0.82 / 0.83 | 0.71 / 0.84 / 0.85 / 0.85 | 0.56 / 0.56 / 0.60 / 0.66 | 0.71 / 0.71 / 0.71 / 0.71 |
| model.ups.1.1 | 20.5% | – | 0.66 / 0.76 / 0.77 / 0.68 | 0.56 / 0.56 / 0.60 / 0.66 | 0.71 / 0.71 / 0.71 / 0.71 |

![detection random](detection_random.png)

95% bootstrap intervals over test batches, at 1/4 and 1/2 of the recorded steps:

| block | sae | raw |
|---|---|---|
| model.downs.2.1 | 0.68 [0.65, 0.72] / 0.74 [0.70, 0.77] | 0.76 [0.73, 0.80] / 0.78 [0.76, 0.82] |
| model.mid_block2 | 0.76 [0.72, 0.80] / 0.82 [0.80, 0.84] | 0.81 [0.78, 0.84] / 0.84 [0.82, 0.87] |
| model.ups.0.1 | 0.79 [0.76, 0.82] / 0.82 [0.79, 0.85] | 0.84 [0.81, 0.86] / 0.85 [0.83, 0.87] |
| model.ups.1.1 | – | 0.76 [0.72, 0.80] / 0.77 [0.72, 0.81] |

**pairs** (within_condition_auc), at the first, 1/4, 1/2 and last recorded step:

| block | test fail | sae | raw | plan | cond |
|---|---|---|---|---|---|
| model.downs.2.1 | 31.9% | 0.51 / 0.60 / 0.65 / 0.74 | 0.49 / 0.63 / 0.67 / 0.75 | 0.49 / 0.52 / 0.52 / 0.55 | 0.50 / 0.50 / 0.50 / 0.50 |
| model.mid_block2 | 31.9% | 0.51 / 0.66 / 0.75 / 0.78 | 0.49 / 0.68 / 0.74 / 0.81 | 0.49 / 0.52 / 0.52 / 0.55 | 0.50 / 0.50 / 0.50 / 0.50 |
| model.ups.0.1 | 31.9% | 0.49 / 0.70 / 0.77 / 0.79 | 0.51 / 0.70 / 0.75 / 0.78 | 0.49 / 0.52 / 0.52 / 0.55 | 0.50 / 0.50 / 0.50 / 0.50 |
| model.ups.1.1 | 31.9% | – | 0.50 / 0.65 / 0.66 / 0.61 | 0.49 / 0.52 / 0.52 / 0.55 | 0.50 / 0.50 / 0.50 / 0.50 |

![detection pairs](detection_pairs.png)

95% bootstrap intervals over test batches, at 1/4 and 1/2 of the recorded steps:

| block | sae | raw |
|---|---|---|
| model.downs.2.1 | 0.60 [0.58, 0.62] / 0.65 [0.63, 0.67] | 0.63 [0.61, 0.65] / 0.67 [0.64, 0.69] |
| model.mid_block2 | 0.66 [0.64, 0.68] / 0.75 [0.73, 0.77] | 0.68 [0.66, 0.70] / 0.74 [0.72, 0.76] |
| model.ups.0.1 | 0.70 [0.68, 0.73] / 0.77 [0.75, 0.78] | 0.70 [0.68, 0.72] / 0.75 [0.73, 0.77] |
| model.ups.1.1 | – | 0.65 [0.63, 0.67] / 0.66 [0.64, 0.68] |

## 5. Steering (round 2: selection set)

On start/goal pairs that fail. fixed = share of baseline wall hits removed, broken = share of clean baseline plans that now hit a wall, net = fixed − broken (95% interval over conditions). Features and directions come from the step range they are applied in. Per variant and range, the strength with the largest net is shown; the second table compares variants at the same plan change (L2 to the baseline plan, interpolated over strengths), since breakage grows with how far a plan is moved.

**model.downs.2.1**: 1280 plans, baseline collision 52.2%, rollout success 66.0%

| variant | range | alpha | collision | fixed | broken | net [95% CI] | fixed and reaches goal | L2 to base | jerk ratio |
|---|---|---|---|---|---|---|---|---|---|
| ablate_fail | early | 1 | 50.6% | 7.3% | 4.7% | +2.6% [-0.7%, +6.3%] | 6.9% | 0.087 | 1.00 |
| ablate_fail | middle | 1 | 51.9% | 0.6% | 0.0% | +0.6% [+0.1%, +1.2%] | 0.4% | 0.005 | 1.00 |
| ablate_fail | late | 1 | 50.8% | 4.9% | 2.5% | +2.5% [+0.4%, +5.3%] | 4.6% | 0.019 | 1.00 |
| pair_raw | early | 2 | 47.7% | 24.3% | 17.2% | +7.1% [+1.0%, +13.8%] | 18.6% | 0.360 | 1.00 |
| pair_raw | middle | 1 | 52.9% | 2.1% | 3.8% | -1.7% [-3.6%, +0.1%] | 1.3% | 0.027 | 1.00 |
| pair_raw | late | 1 | 47.3% | 15.6% | 6.7% | +8.9% [+4.3%, +13.7%] | 9.1% | 0.063 | 1.00 |
| pair_sae | early | 1 | 51.7% | 15.0% | 15.4% | -0.4% [-5.0%, +4.6%] | 9.4% | 0.239 | 0.99 |
| pair_sae | middle | 1 | 52.6% | 3.1% | 4.2% | -1.1% [-3.4%, +1.1%] | 1.8% | 0.033 | 1.00 |
| pair_sae | late | 1 | 58.1% | 4.8% | 17.6% | -12.9% [-19.0%, -7.4%] | 1.5% | 0.065 | 1.00 |
| probe_raw | early | 1 | 54.5% | 13.3% | 19.3% | -6.0% [-10.2%, -1.6%] | 9.4% | 0.230 | 1.00 |
| probe_raw | middle | 1 | 52.8% | 2.4% | 3.9% | -1.5% [-3.4%, +0.1%] | 1.3% | 0.022 | 1.00 |
| probe_raw | late | 1 | 61.6% | 6.1% | 26.5% | -20.3% [-27.3%, -13.4%] | 1.5% | 0.124 | 1.01 |
| probe_sae | early | 1 | 53.0% | 8.5% | 10.9% | -2.4% [-5.8%, +1.2%] | 6.7% | 0.148 | 1.00 |
| probe_sae | middle | 2 | 52.7% | 3.7% | 5.1% | -1.3% [-4.1%, +1.1%] | 2.7% | 0.041 | 1.00 |
| probe_sae | late | 1 | 65.6% | 7.0% | 35.8% | -28.7% [-37.1%, -20.5%] | 1.9% | 0.148 | 1.01 |
| random | early | 1 | 51.5% | 14.4% | 14.2% | +0.2% [-3.9%, +4.4%] | 9.1% | 0.203 | 1.00 |
| random | middle | 2 | 50.5% | 9.4% | 6.9% | +2.6% [-0.1%, +5.4%] | 5.8% | 0.085 | 1.00 |
| random | late | 1 | 51.6% | 7.6% | 7.2% | +0.4% [-2.3%, +3.8%] | 4.5% | 0.066 | 1.00 |
| raw_direction | early | 2 | 52.6% | 21.1% | 23.9% | -2.7% [-8.9%, +3.2%] | 16.5% | 0.358 | 1.00 |
| raw_direction | middle | 1 | 52.0% | 2.4% | 2.1% | +0.3% [-1.5%, +2.2%] | 1.5% | 0.037 | 1.00 |
| raw_direction | late | 1 | 44.8% | 25.4% | 12.3% | +13.2% [+6.8%, +20.0%] | 17.7% | 0.129 | 1.01 |
| sae | early | 1 | 55.4% | 11.5% | 19.3% | -7.8% [-12.1%, -2.5%] | 8.7% | 0.250 | 1.01 |
| sae | middle | 1 | 52.9% | 3.1% | 4.9% | -1.8% [-3.8%, +0.3%] | 2.2% | 0.048 | 1.00 |
| sae | late | 1 | 54.4% | 8.2% | 13.6% | -5.3% [-11.4%, +0.9%] | 3.9% | 0.067 | 1.00 |
| sae_masked | early | 1 | 52.3% | 0.3% | 0.5% | -0.2% [-1.0%, +0.7%] | 0.3% | 0.004 | 1.00 |
| sae_masked | middle | 4 | 51.9% | 0.6% | 0.0% | +0.6% [+0.0%, +1.4%] | 0.4% | 0.001 | 1.00 |
| sae_masked | late | 16 | 52.0% | 0.4% | 0.0% | +0.4% [+0.0%, +1.0%] | 0.3% | 0.001 | 1.00 |
| sae_neg_fail | early | 1 | 54.8% | 14.1% | 20.8% | -6.7% [-11.7%, -1.5%] | 11.4% | 0.251 | 1.00 |
| sae_neg_fail | middle | 1 | 52.7% | 3.0% | 4.2% | -1.3% [-3.6%, +0.9%] | 1.8% | 0.065 | 1.00 |
| sae_neg_fail | late | 1 | 44.2% | 26.0% | 11.8% | +14.3% [+7.9%, +20.3%] | 16.8% | 0.178 | 1.02 |

At matched plan change, fixed / broken:

| variant | range | L2 = 0.1 | L2 = 0.25 | L2 = 0.5 |
|---|---|---|---|---|
| pair_raw | early | 7% / 6% | 17% / 15% | 28% / 26% |
| pair_raw | middle | 7% / 13% | 9% / 26% | 11% / 41% |
| pair_raw | late | 18% / 13% | 24% / 46% | 17% / 70% |
| pair_sae | early | 6% / 6% | 15% / 16% | 23% / 29% |
| pair_sae | middle | 6% / 11% | 10% / 24% | 16% / 46% |
| pair_sae | late | 7% / 27% | 9% / 50% | 7% / 66% |
| probe_raw | early | 6% / 8% | 14% / 21% | 19% / 40% |
| probe_raw | middle | 7% / 14% | 11% / 29% | 14% / 42% |
| probe_raw | late | 5% / 21% | 4% / 59% | 2% / 80% |
| probe_sae | early | 6% / 7% | 13% / 21% | 19% / 39% |
| probe_sae | middle | 8% / 13% | 13% / 28% | 16% / 49% |
| probe_sae | late | 5% / 24% | 5% / 53% | 3% / 71% |
| random | early | 7% / 7% | 17% / 17% | 23% / 31% |
| random | middle | 11% / 8% | 16% / 23% | 15% / 50% |
| random | late | 10% / 11% | 18% / 29% | 20% / 47% |
| raw_direction | early | 6% / 7% | 14% / 17% | 23% / 31% |
| raw_direction | middle | 5% / 6% | 8% / 15% | 10% / 34% |
| raw_direction | late | 20% / 9% | 31% / 29% | 28% / 53% |
| sae | early | 5% / 8% | 12% / 19% | 17% / 33% |
| sae | middle | 4% / 9% | 5% / 20% | 5% / 38% |
| sae | late | 10% / 23% | 8% / 60% | 5% / 82% |
| sae_masked | early | – | – | – |
| sae_masked | middle | – | – | – |
| sae_masked | late | – | – | – |
| sae_neg_fail | early | 6% / 8% | 14% / 21% | 20% / 42% |
| sae_neg_fail | middle | 4% / 7% | 6% / 18% | 7% / 35% |
| sae_neg_fail | late | 15% / 7% | 28% / 19% | 29% / 40% |

![steering model.downs.2.1](steering_model.downs.2.1.png)

**model.mid_block2**: 1280 plans, baseline collision 52.2%, rollout success 66.0%

| variant | range | alpha | collision | fixed | broken | net [95% CI] | fixed and reaches goal | L2 to base | jerk ratio |
|---|---|---|---|---|---|---|---|---|---|
| ablate_fail | early | 1 | 51.9% | 4.3% | 4.1% | +0.3% [-2.2%, +2.6%] | 3.9% | 0.055 | 1.00 |
| ablate_fail | middle | 1 | 52.2% | 0.6% | 0.7% | -0.1% [-0.7%, +0.5%] | 0.3% | 0.002 | 1.00 |
| ablate_fail | late | 1 | 52.0% | 2.2% | 2.1% | +0.1% [-1.4%, +1.4%] | 1.5% | 0.010 | 1.00 |
| pair_raw | early | 1 | 53.1% | 10.3% | 13.2% | -2.9% [-6.8%, +1.6%] | 8.4% | 0.197 | 1.00 |
| pair_raw | middle | 1 | 53.3% | 1.9% | 4.4% | -2.5% [-4.4%, -0.5%] | 1.5% | 0.029 | 1.00 |
| pair_raw | late | 1 | 54.8% | 18.1% | 25.3% | -7.2% [-13.9%, -1.1%] | 12.1% | 0.187 | 1.02 |
| pair_sae | early | 1 | 55.3% | 7.6% | 14.9% | -7.2% [-11.0%, -3.4%] | 6.0% | 0.157 | 1.00 |
| pair_sae | middle | 1 | 52.4% | 1.3% | 2.0% | -0.6% [-2.1%, +0.7%] | 0.6% | 0.018 | 1.00 |
| pair_sae | late | 1 | 64.4% | 5.2% | 31.2% | -26.0% [-36.3%, -15.5%] | 3.3% | 0.109 | 1.01 |
| probe_raw | early | 1 | 54.8% | 6.7% | 12.9% | -6.2% [-9.5%, -2.8%] | 4.2% | 0.129 | 1.00 |
| probe_raw | middle | 1 | 52.4% | 1.0% | 1.6% | -0.6% [-1.7%, +0.5%] | 0.6% | 0.017 | 1.00 |
| probe_raw | late | 1 | 53.5% | 6.4% | 9.8% | -3.4% [-8.3%, +1.6%] | 3.9% | 0.045 | 1.00 |
| probe_sae | early | 1 | 53.0% | 9.7% | 12.4% | -2.7% [-6.3%, +1.5%] | 8.2% | 0.145 | 1.00 |
| probe_sae | middle | 1 | 52.3% | 1.9% | 2.5% | -0.5% [-2.1%, +1.2%] | 1.3% | 0.021 | 1.00 |
| probe_sae | late | 2 | 40.9% | 32.9% | 12.3% | +20.7% [+12.6%, +28.3%] | 25.4% | 0.181 | 1.01 |
| random | early | 1 | 53.3% | 5.7% | 8.5% | -2.8% [-5.6%, +0.1%] | 4.3% | 0.108 | 1.00 |
| random | middle | 1 | 52.3% | 1.6% | 2.0% | -0.3% [-1.8%, +1.2%] | 1.2% | 0.017 | 1.00 |
| random | late | 1 | 51.0% | 6.7% | 4.9% | +1.8% [-2.2%, +5.4%] | 3.7% | 0.037 | 1.00 |
| raw_direction | early | 1 | 53.5% | 9.4% | 13.1% | -3.6% [-7.4%, -0.1%] | 7.2% | 0.180 | 1.00 |
| raw_direction | middle | 1 | 53.0% | 1.5% | 3.4% | -1.9% [-3.9%, +0.0%] | 1.0% | 0.032 | 1.00 |
| raw_direction | late | 1 | 45.8% | 20.2% | 8.7% | +11.5% [+6.4%, +16.7%] | 15.1% | 0.131 | 1.01 |
| sae | early | 1 | 56.0% | 6.7% | 15.4% | -8.6% [-12.2%, -4.9%] | 5.4% | 0.170 | 1.00 |
| sae | middle | 1 | 52.3% | 1.6% | 2.0% | -0.3% [-1.7%, +1.1%] | 1.2% | 0.024 | 1.00 |
| sae | late | 1 | 52.7% | 3.9% | 5.2% | -1.3% [-4.1%, +1.2%] | 2.1% | 0.042 | 1.00 |
| sae_masked | early | 2 | 52.0% | 0.4% | 0.2% | +0.3% [-0.3%, +0.9%] | 0.3% | 0.005 | 1.00 |
| sae_masked | middle | 8 | 51.6% | 1.0% | 0.0% | +1.0% [+0.4%, +1.9%] | 0.7% | 0.002 | 1.00 |
| sae_masked | late | 16 | 50.9% | 2.4% | 0.0% | +2.4% [+1.0%, +3.9%] | 1.6% | 0.002 | 1.00 |
| sae_neg_fail | early | 1 | 53.4% | 5.8% | 8.8% | -3.0% [-6.3%, +0.2%] | 4.3% | 0.113 | 1.00 |
| sae_neg_fail | middle | 2 | 52.0% | 4.6% | 4.6% | +0.1% [-2.4%, +2.4%] | 2.7% | 0.047 | 1.00 |
| sae_neg_fail | late | 1 | 64.3% | 4.9% | 30.7% | -25.8% [-33.4%, -18.5%] | 2.8% | 0.061 | 1.00 |

At matched plan change, fixed / broken:

| variant | range | L2 = 0.1 | L2 = 0.25 | L2 = 0.5 |
|---|---|---|---|---|
| pair_raw | early | 5% / 7% | 12% / 16% | 19% / 33% |
| pair_raw | middle | 5% / 12% | 7% / 26% | 8% / 43% |
| pair_raw | late | 10% / 14% | 18% / 34% | 15% / 59% |
| pair_sae | early | 5% / 9% | 12% / 23% | 19% / 38% |
| pair_sae | middle | 5% / 9% | 9% / 23% | 13% / 39% |
| pair_sae | late | 5% / 29% | 7% / 39% | 7% / 46% |
| probe_raw | early | 5% / 10% | 11% / 23% | 17% / 43% |
| probe_raw | middle | 6% / 13% | – | – |
| probe_raw | late | 10% / 23% | 12% / 46% | 9% / 66% |
| probe_sae | early | 7% / 9% | 16% / 19% | 25% / 29% |
| probe_sae | middle | 5% / 8% | 11% / 26% | – |
| probe_sae | late | 25% / 6% | 32% / 25% | 23% / 61% |
| random | early | 5% / 8% | 12% / 19% | 17% / 38% |
| random | middle | 7% / 13% | 12% / 28% | – |
| random | late | 15% / 15% | 16% / 36% | 12% / 65% |
| raw_direction | early | 5% / 7% | 12% / 18% | 18% / 31% |
| raw_direction | middle | 3% / 9% | 8% / 22% | 10% / 40% |
| raw_direction | late | 15% / 7% | 27% / 26% | 22% / 53% |
| sae | early | 4% / 9% | 10% / 22% | 16% / 41% |
| sae | middle | 3% / 10% | 5% / 24% | 7% / 47% |
| sae | late | 7% / 11% | 10% / 29% | 9% / 61% |
| sae_masked | early | – | – | – |
| sae_masked | middle | – | – | – |
| sae_masked | late | – | – | – |
| sae_neg_fail | early | 5% / 8% | 12% / 17% | 19% / 30% |
| sae_neg_fail | middle | 8% / 9% | 15% / 23% | 17% / 45% |
| sae_neg_fail | late | 7% / 45% | 9% / 71% | 7% / 83% |

![steering model.mid_block2](steering_model.mid_block2.png)

**model.ups.0.1**: 1280 plans, baseline collision 52.2%, rollout success 66.0%

| variant | range | alpha | collision | fixed | broken | net [95% CI] | fixed and reaches goal | L2 to base | jerk ratio |
|---|---|---|---|---|---|---|---|---|---|
| ablate_fail | early | 1 | 52.7% | 2.4% | 3.8% | -1.4% [-3.3%, +0.3%] | 1.8% | 0.037 | 1.00 |
| ablate_fail | middle | 1 | 52.3% | 0.6% | 1.0% | -0.4% [-1.5%, +0.7%] | 0.6% | 0.010 | 1.00 |
| ablate_fail | late | 1 | 56.4% | 8.4% | 18.0% | -9.6% [-15.7%, -3.6%] | 7.0% | 0.106 | 1.02 |
| pair_raw | early | 1 | 55.6% | 3.7% | 11.3% | -7.5% [-9.9%, -5.2%] | 2.8% | 0.110 | 1.00 |
| pair_raw | middle | 1 | 52.6% | 1.6% | 2.6% | -1.0% [-2.4%, +0.6%] | 0.9% | 0.026 | 1.00 |
| pair_raw | late | 1 | 75.8% | 15.1% | 65.8% | -50.7% [-67.0%, -33.6%] | 11.4% | 0.432 | 1.04 |
| pair_sae | early | 1 | 53.7% | 3.1% | 6.5% | -3.4% [-5.4%, -1.4%] | 2.7% | 0.076 | 1.00 |
| pair_sae | middle | 1 | 52.2% | 1.5% | 1.6% | -0.1% [-1.3%, +1.0%] | 1.0% | 0.017 | 1.00 |
| pair_sae | late | 1 | 63.1% | 6.9% | 30.4% | -23.5% [-32.2%, -15.2%] | 2.7% | 0.156 | 1.02 |
| probe_raw | early | 1 | 53.0% | 2.1% | 3.9% | -1.8% [-3.5%, -0.1%] | 1.5% | 0.032 | 1.00 |
| probe_raw | middle | 1 | 51.9% | 1.6% | 1.1% | +0.5% [-0.6%, +1.8%] | 0.7% | 0.010 | 1.00 |
| probe_raw | late | 1 | 58.8% | 3.9% | 18.0% | -14.1% [-19.0%, -9.8%] | 1.5% | 0.058 | 1.01 |
| probe_sae | early | 1 | 54.1% | 2.7% | 6.9% | -4.2% [-6.4%, -2.0%] | 1.8% | 0.070 | 1.00 |
| probe_sae | middle | 1 | 52.3% | 0.3% | 0.5% | -0.2% [-0.9%, +0.4%] | 0.1% | 0.008 | 1.00 |
| probe_sae | late | 1 | 52.1% | 13.2% | 14.2% | -1.0% [-7.7%, +5.4%] | 10.2% | 0.223 | 1.01 |
| random | early | 1 | 53.5% | 1.6% | 4.6% | -2.9% [-4.9%, -1.0%] | 1.3% | 0.037 | 1.00 |
| random | middle | 2 | 52.7% | 1.2% | 2.3% | -1.1% [-2.5%, +0.2%] | 0.6% | 0.016 | 1.00 |
| random | late | 1 | 46.0% | 22.6% | 11.8% | +10.8% [+3.9%, +17.9%] | 16.3% | 0.118 | 1.00 |
| raw_direction | early | 2 | 53.0% | 10.9% | 13.7% | -2.8% [-6.0%, +0.6%] | 8.4% | 0.243 | 1.00 |
| raw_direction | middle | 1 | 52.5% | 2.2% | 3.1% | -0.9% [-2.5%, +0.9%] | 1.0% | 0.032 | 1.00 |
| raw_direction | late | 16 | 99.9% | 0.1% | 100.0% | -99.9% [-100.0%, -99.5%] | 0.0% | 4.022 | 2.36 |
| sae | early | 2 | 52.9% | 8.7% | 10.9% | -2.3% [-5.4%, +1.3%] | 6.4% | 0.142 | 1.00 |
| sae | middle | 1 | 52.4% | 0.3% | 0.8% | -0.5% [-1.3%, +0.3%] | 0.1% | 0.004 | 1.00 |
| sae | late | 2 | 45.3% | 17.2% | 4.4% | +12.8% [+8.5%, +17.0%] | 10.6% | 0.081 | 1.04 |
| sae_masked | early | 4 | 52.0% | 0.3% | 0.0% | +0.3% [+0.0%, +0.9%] | 0.0% | 0.000 | 1.00 |
| sae_masked | middle | 2 | 52.1% | 0.1% | 0.0% | +0.1% [+0.0%, +0.5%] | 0.0% | 0.000 | 1.00 |
| sae_masked | late | 16 | 52.1% | 0.6% | 0.5% | +0.1% [-0.6%, +0.8%] | 0.0% | 0.002 | 1.00 |
| sae_neg_fail | early | 1 | 52.3% | 7.2% | 8.0% | -0.8% [-3.4%, +1.6%] | 5.8% | 0.124 | 1.00 |
| sae_neg_fail | middle | 1 | 52.3% | 0.9% | 1.3% | -0.4% [-1.6%, +0.8%] | 0.6% | 0.014 | 1.00 |
| sae_neg_fail | late | 1 | 51.2% | 21.9% | 21.7% | +0.1% [-9.9%, +9.1%] | 14.7% | 0.207 | 1.01 |

At matched plan change, fixed / broken:

| variant | range | L2 = 0.1 | L2 = 0.25 | L2 = 0.5 |
|---|---|---|---|---|
| pair_raw | early | 3% / 10% | 10% / 20% | 18% / 32% |
| pair_raw | middle | 5% / 10% | 5% / 21% | 5% / 36% |
| pair_raw | late | 3% / 15% | 9% / 38% | 15% / 67% |
| pair_sae | early | 4% / 8% | 10% / 19% | 19% / 36% |
| pair_sae | middle | 4% / 11% | 6% / 23% | – |
| pair_sae | late | 4% / 20% | 8% / 41% | 8% / 66% |
| probe_raw | early | 6% / 9% | 14% / 20% | – |
| probe_raw | middle | 9% / 12% | – | – |
| probe_raw | late | 5% / 32% | 4% / 75% | 1% / 100% |
| probe_sae | early | 4% / 10% | 9% / 22% | 14% / 40% |
| probe_sae | middle | 5% / 14% | – | – |
| probe_sae | late | 6% / 6% | 13% / 18% | 15% / 52% |
| random | early | 5% / 9% | 12% / 21% | – |
| random | middle | 7% / 12% | – | – |
| random | late | 19% / 10% | 27% / 33% | 12% / 82% |
| raw_direction | early | 4% / 7% | 11% / 14% | 19% / 25% |
| raw_direction | middle | 4% / 7% | 5% / 17% | 6% / 31% |
| raw_direction | late | 0% / 18% | 0% / 45% | 0% / 91% |
| sae | early | 6% / 8% | 11% / 18% | 21% / 31% |
| sae | middle | – | – | – |
| sae | late | 19% / 6% | 29% / 18% | 22% / 56% |
| sae_masked | early | – | – | – |
| sae_masked | middle | – | – | – |
| sae_masked | late | – | – | – |
| sae_neg_fail | early | 6% / 6% | 12% / 15% | 19% / 27% |
| sae_neg_fail | middle | 4% / 9% | 6% / 20% | – |
| sae_neg_fail | late | 11% / 10% | 18% / 36% | 4% / 91% |

![steering model.ups.0.1](steering_model.ups.0.1.png)

## 6. Activation patching

Within one start/goal, replace a plan's block update with that of another plan (same noise otherwise) during a window of steps. swap: donor with the opposite outcome; same: donor with the same outcome (control). fixed = failing plans that no longer hit a wall; broken = clean plans that now do; follows = patched plan ends closer to the donor's plan than to its own. CI: 95% interval of swap − same.

**model.downs.2.1**: 64 mixed conditions, 1280 plans, 52.2% fail

| window | t | fixed swap / same [CI] | broken swap / same [CI] | follows donor (swap) |
|---|---|---|---|---|
| early | 255-171 | 51% / 30% [+17%, +26%] | 47% / 26% [+14%, +26%] | 66% |
| middle | 170-86 | 46% / 22% [+20%, +29%] | 45% / 26% [+13%, +25%] | 59% |
| late | 85-0 | 19% / 7% [+9%, +16%] | 80% / 61% [+13%, +26%] | 61% |
| all | 255-0 | 70% / 12% [+53%, +64%] | 78% / 22% [+51%, +61%] | 96% |
| w1of8 | 255-224 | 17% / 16% [-2%, +4%] | 17% / 15% [-1%, +5%] | 14% |
| w2of8 | 223-192 | 37% / 29% [+4%, +12%] | 36% / 24% [+8%, +16%] | 42% |
| w3of8 | 191-160 | 38% / 23% [+11%, +19%] | 36% / 23% [+8%, +19%] | 40% |
| w4of8 | 159-128 | 22% / 14% [+4%, +12%] | 23% / 19% [+0%, +8%] | 17% |
| w5of8 | 127-96 | 10% / 7% [+0%, +6%] | 10% / 10% [-2%, +3%] | 3% |
| w6of8 | 95-64 | 8% / 4% [+2%, +5%] | 7% / 6% [-1%, +3%] | 1% |
| w7of8 | 63-32 | 6% / 3% [+1%, +4%] | 8% / 8% [-2%, +3%] | 1% |
| w8of8 | 31-0 | 14% / 7% [+5%, +11%] | 79% / 61% [+11%, +24%] | 34% |
| first1of8 | 255-224 | 17% / 16% [-2%, +4%] | 17% / 15% [-1%, +5%] | 14% |
| first2of8 | 255-192 | 41% / 32% [+6%, +13%] | 40% / 25% [+9%, +20%] | 48% |
| first3of8 | 255-160 | 55% / 29% [+21%, +31%] | 50% / 26% [+18%, +31%] | 71% |
| first4of8 | 255-128 | 63% / 27% [+31%, +42%] | 55% / 23% [+26%, +39%] | 79% |
| first5of8 | 255-96 | 66% / 26% [+34%, +46%] | 60% / 22% [+32%, +44%] | 83% |
| first6of8 | 255-64 | 68% / 25% [+37%, +48%] | 62% / 20% [+35%, +47%] | 86% |
| first7of8 | 255-32 | 69% / 24% [+40%, +50%] | 64% / 20% [+38%, +50%] | 87% |

**model.mid_block2**: 64 mixed conditions, 1280 plans, 52.2% fail

| window | t | fixed swap / same [CI] | broken swap / same [CI] | follows donor (swap) |
|---|---|---|---|---|
| early | 255-171 | 57% / 28% [+23%, +33%] | 53% / 25% [+22%, +35%] | 72% |
| middle | 170-86 | 63% / 17% [+41%, +52%] | 68% / 24% [+38%, +49%] | 84% |
| late | 85-0 | 38% / 13% [+19%, +30%] | 73% / 40% [+28%, +39%] | 74% |
| all | 255-0 | 82% / 12% [+66%, +75%] | 84% / 10% [+68%, +78%] | 99% |
| w1of8 | 255-224 | 20% / 18% [-1%, +6%] | 18% / 17% [-3%, +4%] | 15% |
| w2of8 | 223-192 | 41% / 27% [+10%, +18%] | 36% / 26% [+4%, +16%] | 46% |
| w3of8 | 191-160 | 44% / 22% [+18%, +26%] | 42% / 25% [+12%, +22%] | 48% |
| w4of8 | 159-128 | 28% / 16% [+8%, +15%] | 31% / 20% [+6%, +16%] | 26% |
| w5of8 | 127-96 | 16% / 10% [+4%, +10%] | 14% / 14% [-3%, +4%] | 7% |
| w6of8 | 95-64 | 9% / 7% [-0%, +5%] | 10% / 7% [+1%, +6%] | 2% |
| w7of8 | 63-32 | 8% / 5% [+1%, +4%] | 14% / 9% [+2%, +7%] | 2% |
| w8of8 | 31-0 | 24% / 11% [+8%, +17%] | 70% / 44% [+20%, +31%] | 39% |
| first1of8 | 255-224 | 20% / 18% [-1%, +6%] | 18% / 17% [-3%, +4%] | 15% |
| first2of8 | 255-192 | 43% / 30% [+9%, +18%] | 41% / 26% [+9%, +20%] | 52% |
| first3of8 | 255-160 | 60% / 26% [+29%, +39%] | 59% / 23% [+30%, +42%] | 79% |
| first4of8 | 255-128 | 71% / 21% [+45%, +56%] | 68% / 20% [+43%, +54%] | 90% |
| first5of8 | 255-96 | 74% / 18% [+52%, +62%] | 71% / 19% [+47%, +57%] | 94% |
| first6of8 | 255-64 | 78% / 16% [+57%, +67%] | 74% / 16% [+53%, +63%] | 96% |
| first7of8 | 255-32 | 78% / 15% [+57%, +67%] | 76% / 14% [+57%, +66%] | 97% |

**model.ups.0.1**: 64 mixed conditions, 1280 plans, 52.2% fail

| window | t | fixed swap / same [CI] | broken swap / same [CI] | follows donor (swap) |
|---|---|---|---|---|
| early | 255-171 | 59% / 27% [+27%, +36%] | 55% / 27% [+23%, +33%] | 74% |
| middle | 170-86 | 61% / 18% [+37%, +49%] | 66% / 24% [+35%, +49%] | 78% |
| late | 85-0 | 20% / 7% [+9%, +19%] | 82% / 56% [+20%, +32%] | 72% |
| all | 255-0 | 82% / 10% [+68%, +78%] | 87% / 12% [+69%, +80%] | 100% |
| w1of8 | 255-224 | 17% / 16% [-2%, +4%] | 18% / 18% [-3%, +4%] | 15% |
| w2of8 | 223-192 | 39% / 26% [+9%, +18%] | 39% / 28% [+6%, +17%] | 44% |
| w3of8 | 191-160 | 32% / 21% [+8%, +16%] | 34% / 24% [+5%, +15%] | 31% |
| w4of8 | 159-128 | 21% / 13% [+4%, +12%] | 20% / 14% [+2%, +9%] | 10% |
| w5of8 | 127-96 | 11% / 8% [+0%, +5%] | 12% / 8% [+1%, +6%] | 2% |
| w6of8 | 95-64 | 9% / 6% [+1%, +4%] | 10% / 7% [+0%, +5%] | 2% |
| w7of8 | 63-32 | 8% / 7% [-1%, +3%] | 12% / 10% [-1%, +5%] | 2% |
| w8of8 | 31-0 | 12% / 4% [+5%, +12%] | 80% / 57% [+16%, +29%] | 37% |
| first1of8 | 255-224 | 17% / 16% [-2%, +4%] | 18% / 18% [-3%, +4%] | 15% |
| first2of8 | 255-192 | 46% / 29% [+12%, +21%] | 43% / 27% [+11%, +21%] | 54% |
| first3of8 | 255-160 | 63% / 24% [+34%, +44%] | 61% / 23% [+33%, +44%] | 81% |
| first4of8 | 255-128 | 73% / 19% [+49%, +59%] | 72% / 19% [+48%, +59%] | 92% |
| first5of8 | 255-96 | 78% / 17% [+56%, +66%] | 76% / 16% [+54%, +66%] | 95% |
| first6of8 | 255-64 | 83% / 15% [+63%, +73%] | 78% / 14% [+60%, +70%] | 98% |
| first7of8 | 255-32 | 84% / 14% [+65%, +74%] | 80% / 14% [+60%, +71%] | 98% |

![patching](patching.png)

## 7. Detect and restart

At step t, restart a plan with new noise if the detector flags it (at most 4 tries; cost in units of one full plan). random: restart at the same rate regardless of the plan. final: check the finished plan for a wall hit (full cost per try). Shown: the detector threshold with the lowest failure rate, and the final check with the budget closest to that cost.

**random**

| block | t (share of steps) | features | detector fail @ cost | random fail @ cost | final check fail @ cost | single try |
|---|---|---|---|---|---|---|
| model.downs.2.1 | 224 (12%) | sae | 14.4% @ 1.00 | 14.4% @ 1.00 | 14.4% @ 1.00 | 14.4% |
| model.downs.2.1 | 224 (12%) | raw | 14.4% @ 1.00 | 14.4% @ 1.00 | 14.4% @ 1.00 | 14.4% |
| model.downs.2.1 | 224 (12%) | plan | 12.8% @ 1.02 | 14.4% @ 1.02 | 14.4% @ 1.00 | 14.4% |
| model.downs.2.1 | 192 (25%) | sae | 14.4% @ 1.00 | 14.4% @ 1.00 | 14.4% @ 1.00 | 14.4% |
| model.downs.2.1 | 192 (25%) | raw | 14.4% @ 1.00 | 14.4% @ 1.00 | 14.4% @ 1.00 | 14.4% |
| model.downs.2.1 | 192 (25%) | plan | 14.0% @ 1.02 | 14.4% @ 1.01 | 14.4% @ 1.00 | 14.4% |
| model.downs.2.1 | 128 (50%) | sae | 13.6% @ 1.17 | 14.4% @ 1.18 | 7.6% @ 1.14 | 14.4% |
| model.downs.2.1 | 128 (50%) | raw | 12.0% @ 1.16 | 15.6% @ 1.09 | 7.6% @ 1.14 | 14.4% |
| model.downs.2.1 | 128 (50%) | plan | 14.0% @ 1.02 | 14.4% @ 1.03 | 14.4% @ 1.00 | 14.4% |
| model.mid_block2 | 224 (12%) | sae | 14.4% @ 1.00 | 14.4% @ 1.00 | 14.4% @ 1.00 | 14.4% |
| model.mid_block2 | 224 (12%) | raw | 14.4% @ 1.00 | 14.4% @ 1.00 | 14.4% @ 1.00 | 14.4% |
| model.mid_block2 | 224 (12%) | plan | 12.8% @ 1.02 | 14.4% @ 1.02 | 14.4% @ 1.00 | 14.4% |
| model.mid_block2 | 192 (25%) | sae | 12.4% @ 1.23 | 15.2% @ 1.17 | 4.4% @ 1.22 | 14.4% |
| model.mid_block2 | 192 (25%) | raw | 11.6% @ 1.28 | 21.6% @ 1.20 | 3.6% @ 1.26 | 14.4% |
| model.mid_block2 | 192 (25%) | plan | 14.0% @ 1.02 | 14.4% @ 1.01 | 14.4% @ 1.00 | 14.4% |
| model.mid_block2 | 128 (50%) | sae | 12.8% @ 1.08 | 16.0% @ 1.06 | 7.6% @ 1.14 | 14.4% |
| model.mid_block2 | 128 (50%) | raw | 11.2% @ 1.32 | 17.2% @ 1.19 | 3.6% @ 1.26 | 14.4% |
| model.mid_block2 | 128 (50%) | plan | 14.0% @ 1.02 | 14.4% @ 1.03 | 14.4% @ 1.00 | 14.4% |
| model.ups.0.1 | 224 (12%) | sae | 12.8% @ 1.03 | 14.8% @ 1.01 | 14.4% @ 1.00 | 14.4% |
| model.ups.0.1 | 224 (12%) | raw | 14.4% @ 1.00 | 14.4% @ 1.00 | 14.4% @ 1.00 | 14.4% |
| model.ups.0.1 | 224 (12%) | plan | 12.8% @ 1.02 | 14.4% @ 1.02 | 14.4% @ 1.00 | 14.4% |
| model.ups.0.1 | 192 (25%) | sae | 12.8% @ 1.33 | 18.0% @ 1.29 | 3.6% @ 1.26 | 14.4% |
| model.ups.0.1 | 192 (25%) | raw | 12.4% @ 1.09 | 15.6% @ 1.05 | 7.6% @ 1.14 | 14.4% |
| model.ups.0.1 | 192 (25%) | plan | 14.0% @ 1.02 | 14.4% @ 1.01 | 14.4% @ 1.00 | 14.4% |
| model.ups.0.1 | 128 (50%) | sae | 9.2% @ 1.42 | 17.6% @ 1.36 | 3.6% @ 1.26 | 14.4% |
| model.ups.0.1 | 128 (50%) | raw | 9.6% @ 1.17 | 15.2% @ 1.08 | 7.6% @ 1.14 | 14.4% |
| model.ups.0.1 | 128 (50%) | plan | 14.0% @ 1.02 | 14.4% @ 1.03 | 14.4% @ 1.00 | 14.4% |

![restart random](restart_random.png)

**pairs**

| block | t (share of steps) | features | detector fail @ cost | random fail @ cost | final check fail @ cost | single try |
|---|---|---|---|---|---|---|
| model.downs.2.1 | 224 (12%) | sae | 22.0% @ 1.05 | 25.0% @ 1.05 | 28.0% @ 1.00 | 28.0% |
| model.downs.2.1 | 224 (12%) | raw | 24.0% @ 1.27 | 27.0% @ 1.23 | 8.0% @ 1.28 | 28.0% |
| model.downs.2.1 | 224 (12%) | plan | 24.0% @ 1.03 | 27.0% @ 1.02 | 28.0% @ 1.00 | 28.0% |
| model.downs.2.1 | 192 (25%) | sae | 17.0% @ 1.40 | 25.0% @ 1.40 | 3.0% @ 1.40 | 28.0% |
| model.downs.2.1 | 192 (25%) | raw | 23.0% @ 1.29 | 21.0% @ 1.21 | 8.0% @ 1.28 | 28.0% |
| model.downs.2.1 | 192 (25%) | plan | 24.0% @ 1.56 | 30.0% @ 1.57 | 3.0% @ 1.40 | 28.0% |
| model.downs.2.1 | 128 (50%) | sae | 22.0% @ 1.56 | 29.0% @ 1.59 | 3.0% @ 1.40 | 28.0% |
| model.downs.2.1 | 128 (50%) | raw | 22.0% @ 1.19 | 31.0% @ 1.23 | 8.0% @ 1.28 | 28.0% |
| model.downs.2.1 | 128 (50%) | plan | 19.0% @ 2.08 | 29.0% @ 1.99 | 3.0% @ 1.40 | 28.0% |
| model.mid_block2 | 224 (12%) | sae | 22.0% @ 1.09 | 27.0% @ 1.07 | 28.0% @ 1.00 | 28.0% |
| model.mid_block2 | 224 (12%) | raw | 24.0% @ 1.20 | 26.0% @ 1.19 | 8.0% @ 1.28 | 28.0% |
| model.mid_block2 | 224 (12%) | plan | 24.0% @ 1.03 | 27.0% @ 1.02 | 28.0% @ 1.00 | 28.0% |
| model.mid_block2 | 192 (25%) | sae | 24.0% @ 1.05 | 30.0% @ 1.06 | 28.0% @ 1.00 | 28.0% |
| model.mid_block2 | 192 (25%) | raw | 18.0% @ 1.39 | 26.0% @ 1.35 | 3.0% @ 1.40 | 28.0% |
| model.mid_block2 | 192 (25%) | plan | 24.0% @ 1.56 | 30.0% @ 1.57 | 3.0% @ 1.40 | 28.0% |
| model.mid_block2 | 128 (50%) | sae | 16.0% @ 1.37 | 18.0% @ 1.36 | 4.0% @ 1.36 | 28.0% |
| model.mid_block2 | 128 (50%) | raw | 19.0% @ 1.23 | 31.0% @ 1.23 | 8.0% @ 1.28 | 28.0% |
| model.mid_block2 | 128 (50%) | plan | 19.0% @ 2.08 | 29.0% @ 1.99 | 3.0% @ 1.40 | 28.0% |
| model.ups.0.1 | 224 (12%) | sae | 21.0% @ 1.13 | 23.0% @ 1.14 | 28.0% @ 1.00 | 28.0% |
| model.ups.0.1 | 224 (12%) | raw | 22.0% @ 1.06 | 25.0% @ 1.07 | 28.0% @ 1.00 | 28.0% |
| model.ups.0.1 | 224 (12%) | plan | 24.0% @ 1.03 | 27.0% @ 1.02 | 28.0% @ 1.00 | 28.0% |
| model.ups.0.1 | 192 (25%) | sae | 13.0% @ 1.30 | 28.0% @ 1.30 | 8.0% @ 1.28 | 28.0% |
| model.ups.0.1 | 192 (25%) | raw | 18.0% @ 1.25 | 21.0% @ 1.21 | 8.0% @ 1.28 | 28.0% |
| model.ups.0.1 | 192 (25%) | plan | 24.0% @ 1.56 | 30.0% @ 1.57 | 3.0% @ 1.40 | 28.0% |
| model.ups.0.1 | 128 (50%) | sae | 16.0% @ 1.47 | 36.0% @ 1.43 | 3.0% @ 1.40 | 28.0% |
| model.ups.0.1 | 128 (50%) | raw | 16.0% @ 1.22 | 29.0% @ 1.19 | 8.0% @ 1.28 | 28.0% |
| model.ups.0.1 | 128 (50%) | plan | 19.0% @ 2.08 | 29.0% @ 1.99 | 3.0% @ 1.40 | 28.0% |

![restart pairs](restart_pairs.png)

## 8. SAE seeds

The chosen SAE size per block, trained with 3 seeds (the main SAE and seed1, seed2): mean ± sd over seeds.

| block | n | expl. var. | splice success | splice L2 | within-pair AUC @1/4 | @1/2 | random AUC @1/2 | selective features (mid t) |
|---|---|---|---|---|---|---|---|---|
| model.downs.2.1 | 3 | 0.923 ± 0.000 | 0.87 ± 0.00 | 0.199 ± 0.006 | 0.59 ± 0.01 | 0.65 ± 0.01 | 0.75 ± 0.02 | 87.4% ± 0.6% |
| model.mid_block2 | 3 | 0.831 ± 0.001 | 0.89 ± 0.00 | 0.247 ± 0.029 | 0.67 ± 0.01 | 0.74 ± 0.01 | 0.84 ± 0.01 | 78.1% ± 0.3% |
| model.ups.0.1 | 3 | 0.843 ± 0.001 | 0.89 ± 0.01 | 0.151 ± 0.008 | 0.71 ± 0.01 | 0.76 ± 0.00 | 0.83 ± 0.01 | 69.0% ± 0.9% |

## 9. Steering on held-out conditions

The strength chosen in round 2 (section 5: best net per variant and range, among strengths run again here) is rerun with no reselection on new conditions of the same 8 pairs (held-out) and on the next 8 pairs (new pairs). net = fixed − broken [95% CI over conditions].

**model.downs.2.1**: held-out baseline collision 48.9%, new pairs 43.7%

| variant | range | alpha | round 2 net | held-out fixed / broken | held-out net [CI] | new pairs net [CI] | held-out L2 |
|---|---|---|---|---|---|---|---|
| sae | early | 1 | -7.8% | 14.7% / 15.0% | -0.3% [-5.2%, +5.1%] | +5.0% [-1.3%, +11.7%] | 0.254 |
| sae | middle | 1 | -1.8% | 2.2% / 5.0% | -2.8% [-4.8%, -0.9%] | -1.4% [-4.2%, +1.3%] | 0.051 |
| sae | late | 1 | -5.3% | 5.1% / 15.9% | -10.8% [-16.0%, -5.6%] | +2.0% [-1.8%, +6.3%] | 0.066 |
| sae_neg_fail | early | 1 | -6.7% | 15.2% / 17.6% | -2.4% [-7.5%, +3.2%] | +3.8% [-0.5%, +8.1%] | 0.228 |
| sae_neg_fail | middle | 1 | -1.3% | 3.4% / 4.1% | -0.8% [-3.0%, +1.6%] | +1.9% [-0.2%, +4.4%] | 0.049 |
| sae_neg_fail | late | 1 | +14.3% | 29.4% / 12.8% | +16.5% [+10.1%, +22.8%] | -7.5% [-12.7%, -2.1%] | 0.173 |
| probe_sae | early | 1 | -2.4% | 10.1% / 10.1% | -0.0% [-3.4%, +3.2%] | -1.8% [-4.8%, +1.3%] | 0.154 |
| probe_sae | middle | 2 | -1.3% | 3.4% / 5.5% | -2.1% [-4.9%, +0.7%] | +0.8% [-1.0%, +2.5%] | 0.042 |
| probe_sae | late | 1 | -28.7% | 7.0% / 39.1% | -32.1% [-39.3%, -24.7%] | -20.8% [-27.1%, -14.5%] | 0.143 |
| probe_raw | early | 1 | -6.0% | 14.5% / 18.3% | -3.8% [-8.6%, +1.7%] | -8.5% [-13.8%, -3.4%] | 0.230 |
| probe_raw | middle | 1 | -1.5% | 2.7% / 2.8% | -0.0% [-1.9%, +1.6%] | -0.4% [-1.8%, +1.0%] | 0.025 |
| probe_raw | late | 1 | -20.3% | 7.8% / 31.0% | -23.2% [-30.8%, -15.3%] | -21.7% [-29.7%, -12.8%] | 0.121 |
| raw_direction | early | 2 | -2.7% | 21.4% / 21.7% | -0.3% [-6.8%, +6.4%] | +11.3% [+5.8%, +17.2%] | 0.357 |
| raw_direction | middle | 1 | +0.3% | 2.7% / 2.8% | -0.0% [-1.8%, +1.6%] | +1.8% [-0.1%, +3.7%] | 0.032 |
| raw_direction | late | 1 | +13.2% | 27.5% / 15.7% | +11.7% [+3.9%, +19.4%] | -1.5% [-6.5%, +3.4%] | 0.130 |
| random | early | 1 | +0.2% | 16.8% / 10.7% | +6.1% [+1.6%, +10.8%] | +0.9% [-4.0%, +5.2%] | 0.206 |
| random | middle | 2 | +2.6% | 4.2% / 2.9% | +1.2% [-0.5%, +3.0%] | +2.0% [-0.9%, +4.8%] | 0.043 |
| random | late | 1 | +0.4% | 4.5% / 29.4% | -24.9% [-33.0%, -16.8%] | +4.6% [+0.9%, +8.5%] | 0.067 |

**model.mid_block2**: held-out baseline collision 48.9%, new pairs 43.7%

| variant | range | alpha | round 2 net | held-out fixed / broken | held-out net [CI] | new pairs net [CI] | held-out L2 |
|---|---|---|---|---|---|---|---|
| sae | early | 1 | -8.6% | 12.0% / 14.7% | -2.7% [-7.0%, +2.1%] | -1.3% [-5.1%, +2.8%] | 0.185 |
| sae | middle | 1 | -0.3% | 2.2% / 3.7% | -1.4% [-3.3%, +0.2%] | +1.1% [-0.6%, +3.1%] | 0.028 |
| sae | late | 1 | -1.3% | 3.7% / 5.2% | -1.5% [-4.4%, +1.0%] | -3.4% [-5.4%, -1.4%] | 0.043 |
| sae_neg_fail | early | 1 | -3.0% | 7.2% / 8.0% | -0.8% [-3.9%, +2.5%] | +6.5% [+3.0%, +10.2%] | 0.105 |
| sae_neg_fail | middle | 2 | +0.1% | 4.6% / 2.9% | +1.7% [-0.5%, +4.0%] | +0.1% [-2.3%, +2.6%] | 0.039 |
| sae_neg_fail | late | 1 | -25.8% | 4.3% / 29.4% | -25.0% [-31.7%, -18.0%] | -11.6% [-17.3%, -5.7%] | 0.062 |
| probe_sae | early | 1 | -2.7% | 11.3% / 11.6% | -0.3% [-5.0%, +4.8%] | +4.0% [+1.0%, +6.9%] | 0.131 |
| probe_sae | middle | 1 | -0.5% | 1.8% / 2.0% | -0.2% [-1.8%, +1.2%] | +0.6% [-1.0%, +2.4%] | 0.021 |
| probe_sae | late | 2 | +20.7% | 33.4% / 15.4% | +17.9% [+10.1%, +25.9%] | +1.6% [-6.8%, +9.5%] | 0.185 |
| probe_raw | early | 1 | -6.2% | 7.3% / 11.2% | -3.8% [-7.2%, -0.3%] | +3.5% [-0.8%, +7.7%] | 0.121 |
| probe_raw | middle | 1 | -0.6% | 2.2% / 2.8% | -0.5% [-2.2%, +1.2%] | -0.6% [-1.9%, +0.7%] | 0.016 |
| probe_raw | late | 1 | -3.4% | 4.6% / 11.0% | -6.4% [-11.0%, -1.9%] | +2.0% [-1.0%, +5.1%] | 0.044 |
| raw_direction | early | 1 | -3.6% | 11.7% / 12.1% | -0.4% [-4.4%, +3.7%] | +4.1% [+0.9%, +7.9%] | 0.162 |
| raw_direction | middle | 1 | -1.9% | 2.1% / 3.1% | -1.0% [-2.5%, +0.6%] | -0.5% [-2.0%, +1.3%] | 0.027 |
| raw_direction | late | 1 | +11.5% | 20.6% / 10.9% | +9.8% [+4.3%, +15.2%] | -0.9% [-7.0%, +4.6%] | 0.129 |
| random | early | 1 | -2.8% | 7.2% / 8.3% | -1.1% [-4.4%, +2.4%] | -2.7% [-6.1%, +0.5%] | 0.092 |
| random | middle | 1 | -0.3% | 1.6% / 2.1% | -0.5% [-1.8%, +0.8%] | +0.1% [-1.2%, +1.5%] | 0.018 |
| random | late | 1 | +1.8% | 12.1% / 5.7% | +6.5% [+1.5%, +11.8%] | -0.3% [-3.3%, +3.0%] | 0.047 |

**model.ups.0.1**: held-out baseline collision 48.9%, new pairs 43.7%

| variant | range | alpha | round 2 net | held-out fixed / broken | held-out net [CI] | new pairs net [CI] | held-out L2 |
|---|---|---|---|---|---|---|---|
| sae | early | 2 | -2.3% | 10.4% / 11.0% | -0.6% [-4.3%, +3.7%] | +2.4% [-0.6%, +5.8%] | 0.135 |
| sae | middle | 1 | -0.5% | 0.5% / 0.5% | +0.0% [-0.6%, +0.6%] | +0.2% [-0.7%, +1.1%] | 0.005 |
| sae | late | 2 | +12.8% | 15.3% / 6.4% | +8.9% [+4.7%, +13.3%] | +6.0% [+1.8%, +9.6%] | 0.082 |
| sae_neg_fail | early | 1 | -0.8% | 8.1% / 7.3% | +0.8% [-2.3%, +4.2%] | +3.0% [-0.1%, +6.4%] | 0.090 |
| sae_neg_fail | middle | 1 | -0.4% | 1.0% / 1.1% | -0.1% [-1.4%, +1.1%] | +0.1% [-0.9%, +1.1%] | 0.014 |
| sae_neg_fail | late | 1 | +0.1% | 23.3% / 24.9% | -1.6% [-11.2%, +7.7%] | -26.6% [-32.3%, -20.7%] | 0.210 |
| probe_sae | early | 1 | -4.2% | 3.8% / 6.0% | -2.1% [-4.8%, +0.4%] | -1.0% [-3.4%, +1.2%] | 0.065 |
| probe_sae | middle | 1 | -0.2% | 0.0% / 1.1% | -1.1% [-1.9%, -0.4%] | -0.1% [-0.9%, +0.8%] | 0.007 |
| probe_sae | late | 1 | -1.0% | 13.9% / 14.4% | -0.5% [-6.3%, +5.1%] | +9.7% [+5.3%, +14.2%] | 0.224 |
| probe_raw | early | 1 | -1.8% | 3.2% / 2.3% | +0.9% [-0.8%, +2.8%] | +2.0% [-0.1%, +4.3%] | 0.031 |
| probe_raw | middle | 1 | +0.5% | 1.0% / 1.5% | -0.6% [-1.7%, +0.6%] | +0.3% [-0.8%, +1.4%] | 0.010 |
| probe_raw | late | 1 | -14.1% | 4.0% / 17.9% | -13.9% [-17.7%, -9.5%] | -12.2% [-17.7%, -7.0%] | 0.059 |
| raw_direction | early | 2 | -2.8% | 14.2% / 15.4% | -1.2% [-6.0%, +4.3%] | +6.2% [+2.5%, +9.9%] | 0.219 |
| raw_direction | middle | 1 | -0.9% | 2.4% / 3.1% | -0.7% [-2.5%, +1.5%] | +0.8% [-0.7%, +2.7%] | 0.030 |
| raw_direction | late | 1 | -100.0% | 0.0% / 100.0% | -100.0% [-100.0%, -100.0%] | -99.6% [-100.0%, -98.9%] | 0.546 |
| random | early | 1 | -2.9% | 5.3% / 4.9% | +0.4% [-2.1%, +3.1%] | +4.0% [+1.1%, +7.2%] | 0.067 |
| random | middle | 2 | -1.1% | 2.2% / 5.2% | -3.0% [-5.1%, -0.6%] | -0.1% [-2.2%, +1.9%] | 0.033 |
| random | late | 1 | +10.8% | 1.1% / 88.2% | -87.1% [-93.4%, -80.0%] | -28.9% [-35.7%, -21.3%] | 0.362 |

## 10. SAE feature patching

During the first half of the steps, move only k SAE features of a plan's update to the donor's values (same start/goal, opposite outcome; the rest of the update is kept). top_diff: the k features that differ most from the donor, per plan and step; assoc: a fixed set, the k features most associated with success/failure; random: k random features. all: every feature; raw: the whole update (patch.py). same: donor with the same outcome (control).

**model.downs.2.1**: 64 mixed conditions, window t 255-128; top assoc features [3023, 3723, 1795, 1854, 2644, 2549, 1548, 2566]

| patch | fixed swap [CI] | fixed same | broken swap | broken same | follows donor (swap) |
|---|---|---|---|---|---|
| all | 64% [59%, 68%] | 26% | 56% | 21% | 80% |
| assoc_k1 | 1% [0%, 1%] | – | 1% | – | 0% |
| assoc_k4 | 1% [0%, 1%] | – | 1% | – | 0% |
| assoc_k16 | 2% [1%, 4%] | – | 3% | – | 1% |
| assoc_k64 | 6% [5%, 9%] | – | 8% | – | 4% |
| assoc_k256 | 25% [21%, 29%] | – | 20% | – | 18% |
| random_k1 | 0% [0%, 0%] | – | 0% | – | 0% |
| random_k4 | 0% [0%, 0%] | – | 0% | – | 0% |
| random_k16 | 2% [1%, 4%] | – | 3% | – | 1% |
| random_k64 | 6% [5%, 9%] | – | 5% | – | 3% |
| random_k256 | 12% [10%, 16%] | – | 12% | – | 7% |
| raw | 64% [59%, 68%] | 28% | 58% | 21% | 80% |
| top_diff_k1 | 10% [8%, 12%] | 7% | 8% | 9% | 4% |
| top_diff_k4 | 18% [15%, 22%] | 15% | 14% | 13% | 10% |
| top_diff_k16 | 30% [26%, 34%] | 23% | 23% | 18% | 25% |
| top_diff_k64 | 51% [46%, 55%] | 29% | 40% | 25% | 57% |
| top_diff_k256 | 61% [56%, 65%] | 27% | 55% | 22% | 77% |

**model.mid_block2**: 64 mixed conditions, window t 255-128; top assoc features [1185, 518, 999, 259, 167, 706, 473, 2592]

| patch | fixed swap [CI] | fixed same | broken swap | broken same | follows donor (swap) |
|---|---|---|---|---|---|
| all | 72% [68%, 76%] | 22% | 67% | 17% | 90% |
| assoc_k1 | 0% [0%, 1%] | – | 1% | – | 0% |
| assoc_k4 | 0% [0%, 1%] | – | 1% | – | 0% |
| assoc_k16 | 2% [1%, 3%] | – | 2% | – | 1% |
| assoc_k64 | 8% [6%, 10%] | – | 9% | – | 3% |
| assoc_k256 | 17% [14%, 21%] | – | 15% | – | 11% |
| random_k1 | 0% [0%, 1%] | – | 0% | – | 0% |
| random_k4 | 1% [0%, 2%] | – | 0% | – | 0% |
| random_k16 | 1% [0%, 2%] | – | 1% | – | 0% |
| random_k64 | 4% [2%, 5%] | – | 3% | – | 2% |
| random_k256 | 8% [6%, 10%] | – | 8% | – | 3% |
| raw | 71% [66%, 75%] | 21% | 66% | 16% | 90% |
| top_diff_k1 | 7% [5%, 10%] | 7% | 7% | 7% | 3% |
| top_diff_k4 | 19% [15%, 22%] | 15% | 14% | 13% | 10% |
| top_diff_k16 | 31% [27%, 35%] | 24% | 24% | 20% | 25% |
| top_diff_k64 | 51% [45%, 56%] | 29% | 41% | 25% | 56% |
| top_diff_k256 | 68% [64%, 72%] | 24% | 62% | 21% | 84% |

**model.ups.0.1**: 64 mixed conditions, window t 255-128; top assoc features [922, 1378, 927, 1660, 1746, 736, 2023, 1262]

| patch | fixed swap [CI] | fixed same | broken swap | broken same | follows donor (swap) |
|---|---|---|---|---|---|
| all | 70% [66%, 75%] | 23% | 69% | 16% | 91% |
| assoc_k1 | 0% [0%, 0%] | – | 0% | – | 0% |
| assoc_k4 | 0% [0%, 1%] | – | 1% | – | 0% |
| assoc_k16 | 4% [2%, 5%] | – | 5% | – | 2% |
| assoc_k64 | 6% [4%, 8%] | – | 9% | – | 4% |
| assoc_k256 | 17% [13%, 20%] | – | 16% | – | 11% |
| random_k1 | 0% [0%, 0%] | – | 0% | – | 0% |
| random_k4 | 1% [0%, 1%] | – | 2% | – | 0% |
| random_k16 | 2% [1%, 3%] | – | 2% | – | 0% |
| random_k64 | 6% [4%, 7%] | – | 6% | – | 2% |
| random_k256 | 13% [10%, 16%] | – | 13% | – | 7% |
| raw | 71% [67%, 75%] | 23% | 70% | 18% | 91% |
| top_diff_k1 | 5% [3%, 7%] | 5% | 8% | 8% | 3% |
| top_diff_k4 | 11% [8%, 14%] | 11% | 14% | 13% | 7% |
| top_diff_k16 | 22% [18%, 26%] | 17% | 27% | 19% | 19% |
| top_diff_k64 | 42% [37%, 47%] | 26% | 39% | 25% | 45% |
| top_diff_k256 | 64% [60%, 69%] | 26% | 61% | 22% | 80% |

![feature patching](patch_features.png)

## Appendix A. Steering, round 1

The first steering round (5 variants, strengths 4-32, features taken from the middle steps for every range, a fixed-threshold wall mask). Best net (fixed − broken) per variant and range. Every row breaks about as many clean plans as it fixes, or more, and breakage follows plan change: this motivated round 2. Rounds 2's variants that also failed (sae_masked, ablate_fail, pair_sae, pair_raw) are in section 5 and are not run again.

| block | variant | range | alpha | fixed | broken | net | L2 |
|---|---|---|---|---|---|---|---|
| model.downs.2.1 | random | early | 4 | 24.7% | 46.1% | -21.4% | 0.729 |
| model.downs.2.1 | random | middle | 4 | 9.7% | 14.4% | -4.6% | 0.164 |
| model.downs.2.1 | random | late | 4 | 2.2% | 90.0% | -87.8% | 0.574 |
| model.downs.2.1 | raw_direction | early | 4 | 30.2% | 35.9% | -5.7% | 0.780 |
| model.downs.2.1 | raw_direction | middle | 4 | 8.1% | 12.9% | -4.8% | 0.207 |
| model.downs.2.1 | raw_direction | late | 4 | 19.3% | 71.6% | -52.3% | 0.742 |
| model.downs.2.1 | sae | early | 4 | 16.6% | 61.8% | -45.1% | 1.082 |
| model.downs.2.1 | sae | middle | 4 | 4.8% | 53.4% | -48.6% | 0.746 |
| model.downs.2.1 | sae | late | 32 | 21.1% | 73.7% | -52.6% | 4.716 |
| model.downs.2.1 | sae_masked | early | 4 | 1.0% | 2.5% | -1.4% | 0.014 |
| model.downs.2.1 | sae_masked | middle | 4 | 0.4% | 0.2% | +0.3% | 0.000 |
| model.downs.2.1 | sae_masked | late | 4 | 0.0% | 0.0% | +0.0% | 0.000 |
| model.downs.2.1 | sae_neg_fail | early | 4 | 19.9% | 54.7% | -34.8% | 1.004 |
| model.downs.2.1 | sae_neg_fail | middle | 4 | 7.5% | 25.8% | -18.3% | 0.346 |
| model.downs.2.1 | sae_neg_fail | late | 4 | 5.1% | 90.8% | -85.8% | 1.428 |
| model.mid_block2 | random | early | 4 | 14.1% | 36.3% | -22.2% | 0.456 |
| model.mid_block2 | random | middle | 4 | 4.5% | 10.8% | -6.3% | 0.071 |
| model.mid_block2 | random | late | 4 | 1.0% | 83.5% | -82.4% | 0.384 |
| model.mid_block2 | raw_direction | early | 4 | 19.2% | 38.2% | -19.1% | 0.664 |
| model.mid_block2 | raw_direction | middle | 4 | 5.8% | 17.3% | -11.5% | 0.189 |
| model.mid_block2 | raw_direction | late | 4 | 6.9% | 89.9% | -83.0% | 0.893 |
| model.mid_block2 | sae | early | 4 | 16.8% | 49.2% | -32.4% | 0.611 |
| model.mid_block2 | sae | middle | 4 | 4.6% | 22.2% | -17.6% | 0.246 |
| model.mid_block2 | sae | late | 4 | 3.9% | 87.6% | -83.7% | 0.874 |
| model.mid_block2 | sae_masked | early | 4 | 0.7% | 0.8% | -0.1% | 0.008 |
| model.mid_block2 | sae_masked | middle | 32 | 3.1% | 1.3% | +1.8% | 0.010 |
| model.mid_block2 | sae_masked | late | 32 | 0.4% | 0.0% | +0.4% | 0.000 |
| model.mid_block2 | sae_neg_fail | early | 4 | 23.5% | 28.9% | -5.4% | 0.501 |
| model.mid_block2 | sae_neg_fail | middle | 4 | 9.4% | 10.3% | -0.9% | 0.106 |
| model.mid_block2 | sae_neg_fail | late | 4 | 7.9% | 75.2% | -67.2% | 0.313 |
| model.ups.0.1 | random | early | 4 | 10.5% | 17.6% | -7.2% | 0.208 |
| model.ups.0.1 | random | middle | 4 | 3.7% | 6.0% | -2.3% | 0.049 |
| model.ups.0.1 | random | late | 4 | 0.0% | 100.0% | -100.0% | 0.867 |
| model.ups.0.1 | raw_direction | early | 4 | 23.1% | 36.3% | -13.2% | 0.734 |
| model.ups.0.1 | raw_direction | middle | 4 | 6.6% | 25.8% | -19.2% | 0.398 |
| model.ups.0.1 | raw_direction | late | 32 | 15.0% | 86.3% | -71.3% | 4.243 |
| model.ups.0.1 | sae | early | 4 | 7.6% | 13.9% | -6.3% | 0.152 |
| model.ups.0.1 | sae | middle | 4 | 2.4% | 4.9% | -2.5% | 0.029 |
| model.ups.0.1 | sae | late | 4 | 10.3% | 50.7% | -40.3% | 0.246 |
| model.ups.0.1 | sae_masked | early | 4 | 0.1% | 0.0% | +0.1% | 0.000 |
| model.ups.0.1 | sae_masked | middle | 4 | 0.1% | 0.0% | +0.1% | 0.000 |
| model.ups.0.1 | sae_masked | late | 4 | 0.1% | 0.0% | +0.1% | 0.000 |
| model.ups.0.1 | sae_neg_fail | early | 4 | 14.4% | 19.6% | -5.2% | 0.322 |
| model.ups.0.1 | sae_neg_fail | middle | 4 | 4.2% | 9.0% | -4.8% | 0.103 |
| model.ups.0.1 | sae_neg_fail | late | 8 | 0.3% | 98.0% | -97.7% | 3.795 |
