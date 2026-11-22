# Methods

How each result in `results/maze2d-large-v1/` was produced. Script names refer to
`src/scripts/`; `src/large/stage.sh` has the exact arguments of every run.

## Planner and activations

The planner is Diffuser trained on `maze2d-large-v1` with the repository's default
configuration (horizon 384, 256 diffusion steps). We hook four residual blocks of its
U-Net: `downs.2.1`, `mid_block2`, `ups.0.1` and `ups.1.1`. For each block we record its
update, `output - input`, as sdxl-unbox does. One token is one position of the block's
1-D feature map at one denoising step. We keep every 4th step (64 of 256).

Collections (`collect_activations.py`), each seeded by batch index with disjoint seed
ranges:

| name | plans | starts/goals |
|---|---|---|
| train | 10,000 | random, one per plan |
| heldout | 1,000 | random, one per plan |
| pairs_train / pairs_test | 10,000 / 5,000 | batches of 50 plans cycling over 50 "mixed" start/goal cell pairs; every plan in a batch shares one start and goal, so only the noise differs |
| restart | 2,000 | 250 random start/goals, 8 plans each |

Mixed pairs are the (start cell, goal cell) pairs whose plans in `train` fail between
10% and 90% of the time (`pair_failure_rates.py`).

## Failure label

A plan fails if any waypoint overlaps a wall by more than 0.05, with the ball's radius
0.1 (`label_failures.py`). Real states in the D4RL dataset never overlap a wall by more
than 0.032, so this cannot happen physically. Each plan is also rolled out with
Diffuser's controller to check whether it reaches the goal.

## SAEs

TopK SAEs (k = 16) from sdxl-unbox, with its default settings (auxk 256, lr 1e-4, batch
4096), trained on `train` (`train_sae.py`, configs in `src/SAE/`). Two widths per block
(8x and 16x the block width). The one with the higher held-out explained variance is used
everywhere else. That SAE size was also retrained with two more seeds; the seed
results are in `data/seeds/`.

Faithfulness (`eval_sae.py`): on held-out plans, we replace the block's update by its SAE
reconstruction (splice-in) or drop it (ablation), and compare success rate and mean
waypoint distance to the unmodified plan.

## Failure detection

`failure_detection.py`. At each of 17 denoising steps, a logistic regression
(standardized, balanced classes) predicts whether the final plan fails. Inputs:

- `sae`: SAE features averaged over positions
- `raw`: raw block update averaged over positions
- `plan`: the partially denoised plan going into that step
- `cond`: start and goal only

On `train` → `heldout` we report ROC-AUC. On `pairs_train` → `pairs_test` we report
within-pair AUC, computed inside each batch (one start/goal) and averaged, so start/goal
difficulty cannot help. Intervals are 95% bootstrap over test batches.

## Feature labels

`feature_properties.py`. For each feature and each plan property (x, y, velocity, speed,
wall distance, goal distance), averaged over the waypoints a position covers, we compute:

- Spearman ρ over all tokens. This is near zero for every feature, because a sparse
  feature is 0 on about 99.6% of tokens.
- Spearman ρ over the tokens where the feature fires.
- Selectivity: the property's mean where the feature fires minus its overall mean, in
  standard deviations. A feature counts as selective above 1.

The same script ranks features by how much they differ between failing and clean plans
of the same batch (batch means subtracted). It also fits the within-pair failure
detector used for steering.

## Activation patching

`patch.py`. Same conditions as steering (8 pairs × 8 start/goals × 20 plans). For each
condition with both outcomes, we record the block's update at every step, then rerun
with the same noise. In the rerun, a window of steps uses another plan's recorded update
in place of the plan's own; the plan keeps its own input. Donors:

- `swap`: a plan with the opposite outcome
- `same`: a plan with the same outcome, to control for the disruption of swapping

Windows: thirds of the steps, all steps, 8 windows of 32 steps, and the first k/8 of the
steps. fixed = failing plans that no longer fail; broken = clean plans that now fail.

`patch_features.py` does the same over the first half of the steps, but moves only k SAE
features to the donor's values. The rest of the update, including the SAE's
reconstruction error, is kept. Three ways to pick the features:

- `top_diff`: per plan and step, the k features that differ most from the donor's
- `assoc`: the k features most associated with failure
- `random`: k random features

## Steering

`steer.py`. On 8 start/goal pairs that often fail (1,280 plans), a direction is added
to the block's update at every position during the early, middle or late third of the
steps. Every direction has unit norm and is scaled by alpha times the median typical
activation of the SAE's features, so all variants push equally hard. Variants:

- `sae`: the success feature
- `sae_neg_fail`: minus the failure feature
- `probe_sae`: the decoded weights of the within-pair failure detector on SAE features
- `probe_raw`: the same detector's weights on raw activations
- `raw_direction`: mean(success) − mean(failure) in raw activations
- `random`: a random feature

Features and directions come from the step range they are applied in. net = fixed −
broken. The 95% intervals bootstrap over conditions; every configuration uses the
baseline's noise, so comparisons are paired.

Rounds, all kept in `results/`:

1. Round 1 (`data/rounds/round1_steering/`): five variants at strengths 4–32, all
   features taken from the middle steps, and a fixed-threshold wall mask. It was produced
   by an earlier version of `steer.py` that is not in this repository.
2. Round 2 (`data/steering/`): the six variants above, plus wall-masked steering,
   ablation of failure features and per-pair features (`--variants` to rerun them), at
   strengths 1–16.
3. Round 3: round 2's best strength per variant and range, fixed in advance, rerun on
   new conditions of the same pairs (`data/steering_confirm/`) and on 8 new pairs
   (`data/steering_newpairs/`).

## Detect and restart

`restart.py`. A plan's activations up to step t do not depend on later steps. So
"stop at t and restart with new noise" can be simulated exactly from finished plans,
using the candidate plans of a batch in order, up to 4 tries. Policies:

- `detector`: restart if the failure probability at t exceeds a threshold
- `random`: restart at the same rate, ignoring the plan
- `final`: restart if the finished plan hits a wall; each try costs a full plan

## Where the numbers are

`summarize_run.py` turns a run into `summary.md`, `summary.json` and the figures;
`make_figures.py` and `make_gifs.py` draw the example figures and animations. `results/maze2d-large-v1/data/` holds the
per-experiment JSONs (`eval/`, `failure_detection/`, `features/`, `patching/`,
`patch_features/`, `steering*/`, `restart/`, `seeds/`).
