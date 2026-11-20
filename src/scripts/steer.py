'''
Steering: add a direction to one U-Net block's update during denoising and measure what
it does to the final plan. Conditions come from the start/goal pairs that sometimes or
always produce a plan through a wall (pair_failure_rates.py).

Variants (the default list runs the first six; the rest are kept for round 2's appendix), each run for every --alphas strength and --ranges step range on the same
conditions and diffusion noise as the unsteered baseline. Features and directions are
taken from the same step range they are applied in (feature_properties.py computes one
set per range):
    sae            add the feature most associated with success
    sae_masked     same, only at the top --mask_frac positions of the wall feature
    sae_neg_fail   subtract the feature most associated with failure
    random         add a random active SAE feature
    raw_direction  add the unit raw-activation direction mean(success) - mean(failure)
    probe_sae      add the decoded direction of the within-pair failure detector trained
                   on SAE features (towards success)
    probe_raw      add the direction of the same detector trained on raw activations
    pair_sae       add the success feature of this start/goal pair (from its own plans)
    pair_raw       add this pair's raw direction mean(success) - mean(failure)
    ablate_fail    remove the top --n_ablate failure features where they fire (no
                   strength: run once per range)
Every additive variant adds alpha x scale per steered position along a unit-norm
direction (SAE decoder columns are unit norm), where scale is the median typical
activation of the SAE's active features, so the perturbation size is the same across
variants.

Metrics per configuration: wall-collision rate of the final plans, rollout success,
the share of baseline collisions that steering removes (and that still reach the goal),
the share of clean baseline plans it breaks, l2 distance to the baseline plan, jerk, and
95% bootstrap intervals over conditions for the collision change and fixed - broken.

Tags:
    [SDXL-UNBOX]  copied from github.com/surkovv/sdxl-unbox @ 4152bc9
    [DIFFUSER]    copied from github.com/jannerm/diffuser (maze2d branch) @ 13b4d40
    [ADAPTED]     copied from one of the above (or from this repo), then changed
    [NEW]         written for this project

Run from the diffuser repo root:
    cd diffuser && python ../src/scripts/steer.py --block model.mid_block2 --sae_path <dir>
'''
import os

# [NEW] repo root: $DIFFUSER_LENS_ROOT, or two levels above this file (src/<dir>/)
ROOT = os.environ.get('DIFFUSER_LENS_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
import sys
import json
from functools import partial

import numpy as np
import torch
from tqdm import tqdm

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from SAE.sae import SparseAutoencoder
from utils.hooks import TimedHook, add_feature, add_feature_topk_positions, add_direction, ablate_features
from collect_activations import locate_block, format_conditions, sample_start_and_goal_in_cells
from label_failures import wall_centres, wall_overlap, rollout, MAZES
from feature_properties import pair_key
from steps import step_ranges

import diffuser.datasets as datasets
import diffuser.utils as utils


# [ADAPTED] diffuser scripts/plan_maze2d.py: Parser; fields after `config` are [NEW]
class Parser(utils.Parser):
    dataset: str = 'maze2d-umaze-v1'
    config: str = 'config.maze2d'
    block: str = 'model.mid_block2'
    sae_path: str = ''
    features_dir: str = ROOT + '/results/features'
    # '' = results/pairs/<dataset>.json
    pairs: str = ''
    min_failure_rate: float = 0.05
    min_plans: int = 20
    # 0 = every pair that qualifies; otherwise the max_pairs with the highest failure rate
    max_pairs: int = 0
    n_conditions: int = 8
    plans_per_condition: int = 20
    alphas: str = '1,2,4,8,16'
    ranges: str = 'early,middle,late'
    # sae_masked, pair_sae, pair_raw and ablate_fail are still available but not run by
    # default: round 2 found them no better than random (kept to reproduce the appendix)
    variants: str = 'sae,sae_neg_fail,random,raw_direction,probe_sae,probe_raw'
    # skip the first pair_offset qualifying pairs (e.g. to test on pairs not steered before)
    pair_offset: int = 0
    mask_frac: float = 0.25
    n_ablate: int = 10
    n_bootstrap: int = 1000
    seed_start: int = 40000
    no_rollouts: bool = False
    overlap_threshold: float = 0.02
    out_path: str = ROOT + '/results/steering'


# [NEW] jerk: mean norm of the third difference of positions, per plan
def jerk(xy):
    return np.linalg.norm(np.diff(xy, n=3, axis=1), axis=-1).mean(axis=1)


# [NEW] 95% bootstrap interval of stat(indices), resampling whole conditions (clusters)
def cluster_bootstrap(stat, clusters, n, seed=0):
    rng = np.random.RandomState(seed)
    ids = np.unique(clusters)
    members = [np.flatnonzero(clusters == c) for c in ids]
    vals = [stat(np.concatenate([members[j] for j in rng.randint(len(ids), size=len(ids))])) for _ in range(n)]
    return [float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))]


def main():
    # [DIFFUSER] scripts/plan_maze2d.py: setup and loading
    args = Parser().parse_args('plan')
    env = datasets.load_environment(args.dataset)
    diffusion_experiment = utils.load_diffusion(args.logbase, args.dataset, args.diffusion_loadpath, epoch=args.diffusion_epoch)
    diffusion = diffusion_experiment.ema
    normalizer = diffusion_experiment.dataset.normalizer
    action_dim = normalizer.action_dim

    # [NEW] everything below
    T = diffusion.n_timesteps
    ## early / middle / late thirds of the timesteps, as in feature_properties.py
    STEP_RANGES = step_ranges(T)
    root = ROOT
    pairs_path = args.pairs or f'{root}/results/pairs/{args.dataset}.json'
    sae = SparseAutoencoder.load_from_disk(args.sae_path).cuda().eval()
    features_dir = os.path.join(args.features_dir, args.dataset, args.block)
    fp = json.load(open(os.path.join(features_dir, 'feature_properties.json')))
    candidates, association = fp['steering_candidates'], fp['failure_association']
    directions = np.load(os.path.join(features_dir, 'steering_directions.npz'))
    act_scale = directions['act_scale']
    active = np.flatnonzero(act_scale > 0)
    scale = float(np.median(act_scale[active]))
    decoder = sae.decoder.weight.detach().float()  # [ d_model x n_dirs ], unit-norm columns
    unit = lambda v: torch.as_tensor(np.asarray(v) / (np.linalg.norm(v) + 1e-12), dtype=torch.float32)
    pair_keys = directions['pair_keys'].tolist()

    ## per step range: features from that range's failure association, directions from its plans
    per_range = {}
    for r in STEP_RANGES:
        probe_latent = torch.as_tensor(directions[f'probe_sae_{r}'], dtype=torch.float32, device=decoder.device)
        per_range[r] = {
            'success_feature': association[r]['top_success_features'][0][0],
            'failure_feature': association[r]['top_failure_features'][0][0],
            'ablate_features': [f for f, _ in association[r]['top_failure_features'][:args.n_ablate]],
            'raw_direction': unit(directions[f'raw_direction_{r}']),
            'probe_raw': unit(directions[f'probe_raw_{r}']),
            ## a latent-space direction v moves the block's update by decoder @ v
            'probe_sae': unit((decoder @ probe_latent).cpu().numpy()),
            'pair_success': dict(zip(pair_keys, directions[f'pair_success_feature_{r}'].tolist())),
            'pair_raw': dict(zip(pair_keys, directions[f'pair_raw_direction_{r}'])),
        }
    rng = np.random.RandomState(args.seed_start)
    excluded = [per_range[r][k] for r in per_range for k in ['success_feature', 'failure_feature']]
    random_feature = int(rng.choice(active[~np.isin(active, excluded)]))
    print(f'[ steer ] wall feature {candidates["wall_feature"]} | random feature {random_feature} | scale {scale:.3f} | '
          + ' | '.join(f'{r}: success {v["success_feature"]} failure {v["failure_feature"]}' for r, v in per_range.items()))

    fallbacks = {'pair_sae': set(), 'pair_raw': set()}

    def make_hook(variant, value, r, key):
        c = per_range[r]
        if variant == 'sae':
            return partial(add_feature, sae, c['success_feature'], value)
        if variant == 'sae_masked':
            return partial(add_feature_topk_positions, sae, c['success_feature'], value, candidates['wall_feature'], args.mask_frac)
        if variant == 'sae_neg_fail':
            return partial(add_feature, sae, c['failure_feature'], -value)
        if variant == 'random':
            return partial(add_feature, sae, random_feature, value)
        if variant in ('raw_direction', 'probe_sae', 'probe_raw'):
            return partial(add_direction, c[variant], value)
        if variant == 'pair_sae':
            if key not in c['pair_success']:
                fallbacks[variant].add(key)
            return partial(add_feature, sae, c['pair_success'].get(key, c['success_feature']), value)
        if variant == 'pair_raw':
            if key not in c['pair_raw']:
                fallbacks[variant].add(key)
            return partial(add_direction, unit(c['pair_raw'][key]) if key in c['pair_raw'] else c['raw_direction'], value)
        if variant == 'ablate_fail':
            return partial(ablate_features, sae, c['ablate_features'], 1.)
        raise ValueError(variant)

    configs = [('baseline', 0., None)]
    for variant in args.variants.split(','):
        for alpha in (['1'] if variant == 'ablate_fail' else args.alphas.split(',')):
            for r in args.ranges.split(','):
                configs.append((variant, float(alpha), r))
    name = lambda c: c[0] if c[0] == 'baseline' else f'{c[0]}_a{c[1]:g}_{c[2]}'

    pairs = [p for p in json.load(open(pairs_path))['pairs'] if p['failure_rate'] >= args.min_failure_rate and p['n'] >= args.min_plans]
    pairs = sorted(pairs, key=lambda p: -p['failure_rate'])[args.pair_offset:]
    pairs = pairs[:args.max_pairs or None]
    centres = wall_centres(MAZES[args.dataset])
    plans = {name(c): [] for c in configs}
    meta = {'pair': [], 'condition': [], 'start': [], 'goal': []}

    for pi, pair in enumerate(pairs):
        for c in tqdm(range(args.n_conditions), desc=f'pair {pair["start_cell"]}->{pair["goal_cell"]}'):
            seed = args.seed_start + pi * 1000 + c
            env.seed(seed)
            start, goal = sample_start_and_goal_in_cells(env, pair['start_cell'], pair['goal_cell'])
            key = pair_key(start, goal)
            n = args.plans_per_condition
            # [DIFFUSER] scripts/plan_maze2d.py: cond = {0: start, horizon - 1: goal}
            cond = format_conditions(normalizer, {0: np.repeat(start[None], n, 0), diffusion.horizon - 1: np.repeat(goal[None], n, 0)})
            for config in configs:
                variant, alpha, r = config
                hook = None
                if variant != 'baseline':
                    hi, lo = STEP_RANGES[r]
                    # [SDXL-UNBOX] utils/hooks.py TimedHook: call index s runs at t = T - 1 - s;
                    # a fresh hook per sample so its step counter starts at 0
                    hook = TimedHook(make_hook(variant, alpha * scale, r, key), T, apply_at_steps=set(T - 1 - t for t in range(hi, lo - 1, -1)))
                torch.manual_seed(seed)
                handle = locate_block(diffusion, args.block).register_forward_hook(hook) if hook else None
                sample = diffusion(cond, verbose=False)
                if handle: handle.remove()
                # [DIFFUSER] guides/policies.py: Policy.__call__, unnormalize observations
                obs = normalizer.unnormalize(utils.to_np(sample)[:, :, action_dim:], 'observations')
                plans[name(config)].append(obs)
            meta['pair'] += [pi] * n
            meta['condition'] += [seed] * n
            meta['start'].append(np.repeat(start[None], n, 0))
            meta['goal'].append(np.repeat(goal[None], n, 0))

    plans = {k: np.concatenate(v) for k, v in plans.items()}
    starts, goals = np.concatenate(meta['start']), np.concatenate(meta['goal'])
    pair_idx, conditions = np.array(meta['pair']), np.array(meta['condition'])

    base = plans['baseline']
    base_collide = wall_overlap(base[..., :2], centres).max(-1) > args.overlap_threshold
    base_jerk = jerk(base[..., :2])

    def evaluate(obs):
        collide = wall_overlap(obs[..., :2], centres).max(-1) > args.overlap_threshold
        fixed = lambda i: (~collide[i][base_collide[i]]).mean() if base_collide[i].any() else np.nan
        broken = lambda i: collide[i][~base_collide[i]].mean() if (~base_collide[i]).any() else np.nan
        everything = np.arange(len(obs))
        out = {
            'collision_rate': float(collide.mean()),
            'fixed_rate': float(fixed(everything)),
            'broken_rate': float(broken(everything)),
            'l2_to_baseline': float(np.linalg.norm(obs[..., :2] - base[..., :2], axis=-1).mean()),
            'jerk_ratio': float(jerk(obs[..., :2]).mean() / base_jerk.mean()),
            'per_pair_collision_rate': [float(collide[pair_idx == i].mean()) for i in range(len(pairs))],
            ## [NEW] 95% intervals over conditions (same noise as the baseline, so paired)
            'delta_collision_ci': cluster_bootstrap(lambda i: collide[i].mean() - base_collide[i].mean(), conditions, args.n_bootstrap),
            'net_ci': cluster_bootstrap(lambda i: np.nan_to_num(fixed(i)) - np.nan_to_num(broken(i)), conditions, args.n_bootstrap),
        }
        if not args.no_rollouts:
            success = np.array([rollout(env, obs[i], starts[i], goals[i])['success'] for i in range(len(obs))])
            out['rollout_success'] = float(success.mean())
            out['fixed_and_reaches_goal'] = float((~collide & success)[base_collide].mean()) if base_collide.any() else float('nan')
        return out

    ## diffuser's parsed args include classes; keep plain values
    ## [NEW] fix: vars(args) also holds argparse internals such as `_actions`, a list of
    ## _StoreAction objects that passed the old type filter and crashed json.dump; drop
    ## private keys and keep only plain values (or lists of them)
    plain = (str, int, float, bool, type(None))
    plain_args = {k: v for k, v in vars(args).items() if not k.startswith('_')
                  and (isinstance(v, plain) or (isinstance(v, list) and all(isinstance(x, plain) for x in v)))}
    results = {'args': plain_args, 'candidates': candidates, 'random_feature': random_feature, 'scale': scale,
               'per_range_features': {r: {k: v[k] for k in ['success_feature', 'failure_feature', 'ablate_features']} for r, v in per_range.items()},
               'pairs': pairs, 'n_plans': int(len(base)), 'configs': {}}
    for config in tqdm(configs, desc='evaluate'):
        results['configs'][name(config)] = evaluate(plans[name(config)])
        r = results['configs'][name(config)]
        print(f'[ steer ] {name(config):28s} | collide {r["collision_rate"]:.3f} | fixed {r["fixed_rate"]:.3f} | '
              f'broken {r["broken_rate"]:.3f} | net CI [{r["net_ci"][0]:+.3f}, {r["net_ci"][1]:+.3f}] | '
              f'l2 {r["l2_to_baseline"]:.3f} | jerk x{r["jerk_ratio"]:.2f}'
              + (f' | reach {r["rollout_success"]:.3f} | fixed+reach {r["fixed_and_reaches_goal"]:.3f}' if not args.no_rollouts else ''))
    results['pair_fallbacks'] = {k: sorted(v) for k, v in fallbacks.items()}
    if any(fallbacks.values()):
        print(f'[ steer ] pairs without their own candidates (global ones used): {results["pair_fallbacks"]}')

    out = os.path.join(args.out_path, args.dataset, args.block)
    os.makedirs(out, exist_ok=True)
    json.dump(results, open(os.path.join(out, 'steering.json'), 'w'), indent=2)
    np.savez_compressed(os.path.join(out, 'steering_plans.npz'), starts=starts, goals=goals, pair=pair_idx,
                        **{k: v[..., :2].astype(np.float16) for k, v in plans.items()})
    print(f'[ steer ] Saved {out}')


if __name__ == '__main__':
    main()
