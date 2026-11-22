# diffuser-lens

Sparse autoencoders on a diffusion planner: when does Diffuser decide to walk through a wall?

By Ethan Wong, November 20, 2026.

This repository has the code, trained models and results of an interpretability study of
[Diffuser](https://github.com/jannerm/diffuser) (Janner et al., 2022) on D4RL's
`maze2d-large-v1`. We train TopK sparse autoencoders (SAEs) on three blocks of the
planner's U-Net, using the setup of [sdxl-unbox](https://github.com/surkovv/sdxl-unbox)
(Surkov et al., 2024). With them we ask four questions:

1. Are the SAEs faithful enough to stand in for the blocks?
2. Can we tell from the activations that a plan will pass through a wall before the plan
   itself shows it?
3. Do the activations cause the failure, and when during denoising is it decided?
4. Is the decision carried by a few SAE features, and can we steer the planner away from
   walls with them?

<p align="center">
  <img src="results/maze2d-large-v1/denoising.gif" width="75%"><br>
  <em>Two plans with the same start (○) and goal (★) and different diffusion noise, as they are denoised. The second ends in a wall (red dots).</em>
</p>

## Summary of results

- **SAEs are faithful.** Explained variance is 0.83 to 0.92. With a block replaced by its
  SAE reconstruction, the planner still succeeds 87 to 90% of the time (90% unmodified,
  49 to 68% with the block removed). Three SAE seeds agree to within 0.001.
- **Failure is predictable early.** Among plans with the same start and goal, a linear
  probe on SAE features predicts which ones will hit a wall with AUC 0.75 to 0.77 halfway
  through denoising. The partially denoised plan at that point gives 0.52.
- **The block update decides the outcome.** For mid_block2, putting a successful plan's
  update into a failing plan (same start and goal) fixes 82% of failures. A donor with the
  same outcome fixes 12%. It also works in reverse. Patching only the first half of the
  steps already fixes 71 to 73% (mid_block2 and ups.0.1).
- **The decision is spread over many features.** Moving all SAE features to the donor's
  values works as well as moving the whole update (72% vs 71%), so the SAE captures what
  matters. No small or fixed set of features does:
  - the 256 features that differ most from the donor fix 68%
  - the top 16 fix 31%, against 24% for the same-outcome control
  - the 256 features most associated with failure fix 17%, against 8% for 256 random ones
- **Steering helps only late and locally.** Adding one direction early or in the middle of
  denoising never beats a random direction of the same size. Late steering along the SAE
  failure detector's direction gives +18% net on held-out start/goals (95% CI +10 to +26).
  It works by small local corrections, and it does not carry over to new start/goal pairs.
- **Restarting on a predicted failure does not pay off.** It beats random restarts, but
  simply checking the finished plan for collisions is better (3.6% failures at 1.26× the
  cost of one plan, against 9.2% at 1.42×).

All tables with confidence intervals are in
[`results/maze2d-large-v1/summary.md`](results/maze2d-large-v1/summary.md), and the raw
numbers are in [`results/maze2d-large-v1/data/`](results/maze2d-large-v1/data/). How each
number was produced is in [`docs/methods.md`](docs/methods.md).

## Results

### Failure can be predicted early

<p align="center"><img src="results/maze2d-large-v1/detection_pairs.png" width="100%"></p>

Within-pair AUC of a logistic regression at each denoising step (t = 255 is pure noise).
Every test batch shares one start and goal, so only the noise differs between its plans.
0.5 is chance. Shaded bands are 95% bootstrap intervals. `sae` is SAE features, `raw` is
the raw block update, `plan` is the partially denoised plan, and `cond` is the start and
goal alone. `ups.1.1` has no SAE.

| block | within-pair AUC, t = 188 | t = 124 | random start/goals, AUC at t = 124 |
|---|---|---|---|
| downs.2.1 | 0.60 [0.58, 0.62] | 0.65 [0.63, 0.67] | 0.74 [0.70, 0.77] |
| mid_block2 | 0.66 [0.64, 0.68] | 0.75 [0.73, 0.77] | 0.82 [0.80, 0.84] |
| ups.0.1 | 0.70 [0.68, 0.73] | 0.77 [0.75, 0.78] | 0.82 [0.79, 0.85] |

### The block update carries the route, set in the first half of denoising

<p align="center"><img src="results/maze2d-large-v1/patching.gif" width="100%"></p>

The failing plan (left) is rerun with the same noise, but for the first half of denoising its mid_block2 update is replaced by the donor's (middle). It now takes the donor's route (right).

<p align="center"><img src="results/maze2d-large-v1/patching.png" width="90%"></p>

The left plot patches one window of 32 steps; most of the effect is around t = 223 to 160.
The right plot patches the first k/8 of the steps. Solid lines use a donor with the
opposite outcome. Dotted lines use a donor with the same outcome, which shows how much
any swap disrupts the plan.

### The SAE holds the decision, spread over many features

<p align="center"><img src="results/maze2d-large-v1/patch_features.png" width="100%"></p>

Here only k SAE features are moved to the donor's values during the first half of the
steps:

- `top_diff`: per plan and step, the k features that differ most from the donor's
- `assoc`: a fixed set, ranked by association with failure
- `random`: k random features

The horizontal lines are whole-update and all-feature patching.

### Steering only helps late, and only locally

<p align="center"><img src="results/maze2d-large-v1/example_steering.png" width="100%"></p>

| setting (strength chosen in round 2) | round 2 | held-out start/goals | new pairs |
|---|---|---|---|
| mid_block2, SAE detector direction, late | +21% | +18% [+10, +26] | +2% [−7, +10] |
| downs.2.1, minus failure feature, late | +14% | +17% [+10, +23] | −8% [−13, −2] |
| ups.0.1, success feature, late | +13% | +9% [+5, +13] | +6% [+2, +10] |
| any variant, early or middle | ≤ 0 | about 0 | about 0 |

Net is the share of colliding plans fixed minus the share of clean plans broken. How many
plans break depends on how far they are moved, so `summary.md` also compares variants at
equal plan change.

### What the features encode

<p align="center"><img src="results/maze2d-large-v1/features_model.mid_block2.png" width="100%"></p>

These panels show the most selective mid_block2 feature for each plan property, on held-out
plans. 66 to 90% of features are selective for some property, mostly position, velocity
and distance to the goal; few track distance to walls. Spearman ρ over all tokens is near
zero for every sparse feature, so we report ρ over the tokens where a feature fires, and
selectivity.

### What did not work

These are kept in the appendix of [`summary.md`](results/maze2d-large-v1/summary.md):

- Steering round 1: one SAE feature or the raw mean-difference direction at strengths 4 to
  32. Every setting broke about as many clean plans as it fixed.
- Round 2: steering only where a wall feature fires, ablating failure features, and
  features or directions chosen per start/goal pair. None beat a random feature.
- Detect-and-restart (above).

## Reproducing

You need Python 3.11 and MuJoCo 2.1.0 (the build script downloads MuJoCo). The scripts
are written as Slurm jobs, but each one also runs with `bash`.

```bash
git clone <this repo> diffuser-lens && cd diffuser-lens
bash setup/install.sh            # fetches diffuser @ 13b4d40, applies a 2-line Python 3.11 patch, links the checkpoints
sbatch setup/build_env.sh        # builds the environment in diffuser/.imitation_env
sbatch setup/check_install.sh    # runs the shipped planner and SAEs; ends with "[ check ] OK"
```

To regenerate everything in `results/`:

```bash
bash src/large/pipeline_large.sh both    # a small smoke run first, then the full run if it passes
```

This submits the whole study as dependent jobs: collections, labels, SAE training,
every experiment, then the summary and figures. Results go to
`runs/maze2d-large-v1_full/summary/`. You don't need to retrain the planner: the trained
one is in `checkpoints/planner/` (`setup/train_planner.sh` retrains it).

```
diffuser-lens/
├── src/scripts/       one script per experiment (see docs/methods.md)
├── src/SAE/           SAE model, training loop, data loader and configs (from sdxl-unbox)
├── src/utils/hooks.py U-Net intervention hooks (from sdxl-unbox, ported to 1-D) and patching hooks
├── src/large/         the pipeline: pipeline_large.sh submits stage.sh for every step
├── setup/             install, environment, install check, planner training, diffuser patch
├── checkpoints/       trained planner and the SAE used for each block
├── results/           summary.md, figures and per-experiment JSONs
└── docs/methods.md    what each experiment does
```

## Code provenance and attribution

Each copied block of code is tagged where it is used:

| Tag | Meaning |
|---|---|
| `[DIFFUSER]` | copied from [jannerm/diffuser](https://github.com/jannerm/diffuser) (`maze2d` branch, 13b4d40) |
| `[SDXL-UNBOX]` | copied from [surkovv/sdxl-unbox](https://github.com/surkovv/sdxl-unbox) (4152bc9), which adapts [openai/sparse_autoencoder](https://github.com/openai/sparse_autoencoder) |
| `[D4RL]` | geometry read from D4RL's `pointmaze/maze_model.py` |
| `[ADAPTED]` | copied from one of the above, then changed; the change is noted next to it |
| `[NEW]` | written for this project |

`grep -rn '\[ADAPTED\]\|\[NEW\]' src/` lists everything that is not a direct copy.
No license is granted for this project's own code for now. The code copied from
diffuser and sdxl-unbox keeps its own MIT license and copyright notices, which are
reproduced in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) together with the other
projects used.

## Citation

Please cite this repository ([CITATION.cff](CITATION.cff)) and the work it builds on:

```bibtex
@inproceedings{janner2022diffuser,
  title     = {Planning with Diffusion for Flexible Behavior Synthesis},
  author    = {Michael Janner and Yilun Du and Joshua B. Tenenbaum and Sergey Levine},
  booktitle = {International Conference on Machine Learning},
  year      = {2022},
}

@misc{surkov2024unpackingsdxlturbointerpreting,
  title         = {Unpacking SDXL Turbo: Interpreting Text-to-Image Models with Sparse Autoencoders},
  author        = {Viacheslav Surkov and Chris Wendler and Mikhail Terekhov and Justin Deschenaux and Robert West and Caglar Gulcehre},
  year          = {2024},
  eprint        = {2410.22366},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2410.22366},
}

@misc{gao2024scaling,
  title         = {Scaling and evaluating sparse autoencoders},
  author        = {Leo Gao and Tom Dupré la Tour and Henk Tillman and Gabriel Goh and Rajan Troll and Alec Radford and Ilya Sutskever and Jan Leike and Jeffrey Wu},
  year          = {2024},
  eprint        = {2406.04093},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
}

@misc{fu2020d4rl,
  title         = {D4RL: Datasets for Deep Data-Driven Reinforcement Learning},
  author        = {Justin Fu and Aviral Kumar and Ofir Nachum and George Tucker and Sergey Levine},
  year          = {2020},
  eprint        = {2004.07219},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
}
```

## Acknowledgements

The planner, its training code and the planning code come from Diffuser by Michael Janner,
Yilun Du, Joshua B. Tenenbaum and Sergey Levine, whose diffusion model builds on Phil
Wang's [denoising-diffusion-pytorch](https://github.com/lucidrains/denoising-diffusion-pytorch).
The SAE, its training loop, the data loader and the hooks come from sdxl-unbox by
Viacheslav Surkov and colleagues, which adapts OpenAI's
[sparse_autoencoder](https://github.com/openai/sparse_autoencoder). The environments and
data are D4RL's Maze2D, simulated with MuJoCo through mujoco-py.
