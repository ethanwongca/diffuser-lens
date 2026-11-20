'''
Label a block's SAE features and pick steering candidates.

1. Properties: on a collection with random starts/goals, correlate each feature's
   activation at each block position with properties of the final plan over the plan
   timesteps that position covers. Per denoising step, reports the fraction of features
   with |Spearman rho| > --rho_threshold over all tokens (a common labelling threshold), over
   only the tokens where the feature fires, and with |selectivity| > --selectivity_threshold
   (see active_token_stats).
2. Failure association: on a --fixed_conditions collection (batches share a start/goal),
   compare plans whose final plan hits a wall with plans that don't, after subtracting
   each batch's mean, so start/goal effects cancel. Done for early/middle/late steps.
3. Steering candidates, saved for steer.py: the feature most associated with success,
   the one most associated with failure, the feature that fires nearest walls (used as a
   mask), each feature's typical activation, and the raw-activation direction
   mean(success) - mean(failure) for each step range. Also per step range: the weights
   of a within-pair failure detector on SAE and on raw features (steered along by
   steer.py's probe_* variants), and per (start cell, goal cell) pair the top success /
   failure features and raw direction from that pair's plans only (pair_* variants).

Everything here is [NEW]; it reads collect_activations.py / label_failures.py outputs,
encodes with SAE/sae.py ([SDXL-UNBOX]) and reuses label_failures.py's wall geometry.

Run from the diffuser repo root (label_failures imports d4rl):
    cd diffuser && python ../src/scripts/feature_properties.py --block model.mid_block2 --sae_path <dir> ...
'''
import os

# [NEW] repo root: $DIFFUSER_LENS_ROOT, or two levels above this file (src/<dir>/)
ROOT = os.environ.get('DIFFUSER_LENS_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
import sys
import json
import argparse

import numpy as np
import torch
import webdataset as wds
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from SAE.sae import SparseAutoencoder
from label_failures import wall_centres, wall_overlap, MAZES
from steps import read_step_info, step_indices, step_ranges

PROPERTIES = ['x', 'y', 'vx', 'vy', 'speed', 'wall_distance', 'goal_distance']


def batch_seed(sample):
    return int(sample['__key__'].split('_')[-1])


def read_plans(plans_dir):
    plans = {batch_seed(s): s for s in wds.WebDataset(os.path.join(plans_dir, 'plans.tar')).decode()}
    seeds = sorted(plans)
    cat = lambda key: np.concatenate([plans[s][key] for s in seeds])
    return cat('observations.npy'), cat('goals.npy'), seeds


# per-timestep properties of final plans: [n_plans, horizon, n_properties]
def plan_properties(observations, goals, centres):
    xy, v = observations[..., :2], observations[..., 2:4]
    return np.stack([
        xy[..., 0], xy[..., 1], v[..., 0], v[..., 1],
        np.linalg.norm(v, axis=-1),
        ## distance from the ball's surface to the nearest wall (negative inside a wall)
        -wall_overlap(xy, centres),
        np.linalg.norm(xy - goals[:, None, :2], axis=-1),
    ], axis=-1)


# Spearman rho between every feature column and every property column: [n_feats, n_props]
def spearman(features, properties):
    alive = features.std(axis=0) > 0
    rho = np.zeros((features.shape[1], properties.shape[1]))
    if alive.any():
        rf = rankdata(features[:, alive], axis=0)
        rp = rankdata(properties, axis=0)
        rf = (rf - rf.mean(0)) / rf.std(0)
        rp = (rp - rp.mean(0)) / rp.std(0)
        rho[alive] = rf.T @ rp / len(rf)
    return rho, alive


# Sparse features are 0 on almost every token, so Spearman over all tokens is dominated
# by ties at 0 and stays small. Two measures that look only where a feature fires:
#   rho_active   Spearman between activation and property over the tokens where it fires
#   selectivity  (property mean where it fires - overall mean) / overall std
# Both need at least `min_active` firing tokens; NaN otherwise. Returns [n_feats, n_props] each.
def active_token_stats(features, properties, min_active):
    n_feats, n_props = features.shape[1], properties.shape[1]
    rho_active = np.full((n_feats, n_props), np.nan)
    selectivity = np.full((n_feats, n_props), np.nan)
    mu, sd = properties.mean(0), properties.std(0) + 1e-8
    for f in range(n_feats):
        on = features[:, f] > 0
        if on.sum() < min_active:
            continue
        selectivity[f] = (properties[on].mean(0) - mu) / sd
        rf = rankdata(features[on, f])
        if rf.std() == 0:
            continue
        rp = rankdata(properties[on], axis=0)
        rho_active[f] = ((rf - rf.mean()) / rf.std()) @ ((rp - rp.mean(0)) / (rp.std(0) + 1e-8)) / on.sum()
    return rho_active, selectivity


# [NEW] direction of a failure detector in feature space: the same classifier as
# failure_detection.py (standardize + balanced logistic regression). Its weights are in
# standardized units, so divide by each feature's std; returns a unit vector pointing
# towards success (minus the failure weights).
def detector_direction(x, y, C):
    scaler = StandardScaler().fit(x)
    clf = LogisticRegression(C=C, class_weight='balanced', max_iter=5000).fit(scaler.transform(x), y)
    w = -clf.coef_[0] / scaler.scale_
    return (w / (np.linalg.norm(w) + 1e-12)).astype(np.float32)


# [NEW] 'sx,sy->gx,gy' key of a (start cell, goal cell) pair, as in pair_failure_rates.py
def pair_key(start, goal):
    s, g = np.round(start[:2]).astype(int), np.round(goal[:2]).astype(int)
    return f'{s[0]},{s[1]}->{g[0]},{g[1]}'


@torch.no_grad()
def encode(sae, diff):
    ## [ batch x steps x channels x positions ] -> [ batch x steps x positions x n_dirs ],
    ## same token layout as SAE/dataset_iterator.py
    tokens = diff.permute((0, 1, 3, 2)).float()
    latents = sae.encode(tokens.reshape(-1, tokens.shape[-1]).cuda())
    return latents.reshape(*tokens.shape[:-1], -1)


def main():
    parser = argparse.ArgumentParser()
    root = ROOT
    parser.add_argument('--block', default='model.mid_block2')
    parser.add_argument('--sae_path', required=True)
    parser.add_argument('--props_dir', required=True, help='collection with random starts/goals')
    parser.add_argument('--pairs_dir', required=True, help='--fixed_conditions collection with failure_labels.npz')
    parser.add_argument('--dataset', default='maze2d-umaze-v1')
    parser.add_argument('--timesteps', default='', help="comma-separated; '' = 3/4, 1/2, 1/4 of T and 0, rounded to recorded steps")
    parser.add_argument('--rho_threshold', type=float, default=0.5)
    parser.add_argument('--selectivity_threshold', type=float, default=1.0)
    parser.add_argument('--min_active', type=int, default=50)
    parser.add_argument('--overlap_threshold', type=float, default=0.02)
    parser.add_argument('--probe_C', type=float, default=1.0, help='inverse L2 strength of the detector behind probe_* steering')
    parser.add_argument('--min_pair_plans', type=int, default=20, help='plans in mixed batches a pair needs for pair_* candidates')
    parser.add_argument('--out_path', default=f'{root}/results/features')
    args = parser.parse_args()

    sae = SparseAutoencoder.load_from_disk(args.sae_path).cuda().eval()
    centres = wall_centres(MAZES[args.dataset])
    ## recorded timesteps and T (steps.py); both collections must record the same steps
    recorded, T = read_step_info(args.props_dir)
    assert (read_step_info(args.pairs_dir)[0] == recorded).all(), 'collections record different steps'
    if args.timesteps:
        timesteps = [int(t) for t in args.timesteps.split(',')]
    else:
        ## for T = 64: 48, 32, 16, 0; snapped to the nearest recorded timestep
        timesteps = [int(recorded[np.abs(recorded - round(f * T)).argmin()]) for f in (0.75, 0.5, 0.25, 0)]
    STEP_RANGES = step_ranges(T)
    results = {'args': vars(args), 'properties': PROPERTIES}

    #---------------------------------- 1. properties ----------------------------------#
    observations, goals, seeds = read_plans(args.props_dir)
    props = plan_properties(observations, goals, centres)

    by_seed, scale_sum, scale_count = {}, 0, 0
    dataset = wds.WebDataset(os.path.join(args.props_dir, f'{args.block}.tar')).decode('torch')
    for sample in tqdm(dataset, desc='properties: encode'):
        latents = encode(sae, sample['diff.pth'][:, step_indices(recorded, timesteps)])
        by_seed[batch_seed(sample)] = latents.half().cpu()
        scale_sum = scale_sum + latents.sum(dim=(0, 1, 2)).cpu()
        scale_count = scale_count + (latents > 0).sum(dim=(0, 1, 2)).cpu()
    assert sorted(by_seed) == seeds, 'activations and plans cover different batches'
    ## [ plans x steps x positions x n_dirs ]
    latents = torch.cat([by_seed[s] for s in seeds]).float().numpy()
    ## typical activation when active, used to scale steering strength
    act_scale = (scale_sum / scale_count.clamp(min=1)).numpy()

    n_positions = latents.shape[2]
    per_position = observations.shape[1] // n_positions
    ## average properties over the plan timesteps each block position covers
    token_props = props.reshape(len(props), n_positions, per_position, -1).mean(axis=2).reshape(-1, len(PROPERTIES))

    rho, selectivity = {}, {}
    results['interpretability'] = []
    for i, t in enumerate(timesteps):
        tokens = latents[:, i].reshape(-1, latents.shape[-1])
        rho[t], alive = spearman(tokens, token_props)
        rho_active, selectivity[t] = active_token_stats(tokens, token_props, args.min_active)
        strong = (np.abs(rho[t]) > args.rho_threshold).any(axis=1)
        strong_active = (np.abs(np.nan_to_num(rho_active)) > args.rho_threshold).any(axis=1)
        selective = (np.abs(np.nan_to_num(selectivity[t])) > args.selectivity_threshold).any(axis=1)
        measured = ~np.isnan(selectivity[t]).all(axis=1)
        row = {
            't': t,
            'n_features': int(len(strong)), 'n_active': int(alive.sum()), 'n_measured': int(measured.sum()),
            ## |rho| over all tokens
            'fraction_strong_of_all': float(strong.mean()),
            'fraction_strong_of_active': float(strong[alive].mean()) if alive.any() else 0.,
            'max_abs_rho': float(np.abs(rho[t]).max()),
            ## over the tokens where each feature fires (features with >= min_active of them)
            'fraction_strong_rho_active': float(strong_active[measured].mean()) if measured.any() else 0.,
            'fraction_selective': float(selective[measured].mean()) if measured.any() else 0.,
            'per_property_selective': {p: int((np.abs(np.nan_to_num(selectivity[t][:, j])) > args.selectivity_threshold).sum())
                                       for j, p in enumerate(PROPERTIES)},
            'top_features': {p: [[int(f), float(rho[t][f, j])] for f in np.argsort(-np.abs(rho[t][:, j]))[:10]]
                             for j, p in enumerate(PROPERTIES)},
            'top_selective_features': {p: [[int(f), float(selectivity[t][f, j])]
                                           for f in np.argsort(-np.abs(np.nan_to_num(selectivity[t][:, j])))[:10]]
                                       for j, p in enumerate(PROPERTIES)},
        }
        results['interpretability'].append(row)
        print(f'[ feature_properties ] t={t:2d} | active {row["n_active"]}/{row["n_features"]} | '
              f'|rho|>{args.rho_threshold} all tokens: {row["fraction_strong_of_active"]:.1%} (max {row["max_abs_rho"]:.2f}) | '
              f'on active tokens: {row["fraction_strong_rho_active"]:.1%} | '
              f'selective (>{args.selectivity_threshold} sd): {row["fraction_selective"]:.1%} of {row["n_measured"]} | '
              + ' '.join(f'{p}:{n}' for p, n in row['per_property_selective'].items()))

    #------------------------------ 2. failure association ------------------------------#
    labels = np.load(os.path.join(args.pairs_dir, 'failure_labels.npz'))
    fail = labels['max_wall_overlap'] > args.overlap_threshold
    ## recorded steps that fall in each range
    range_steps = {name: [i for i, t in enumerate(recorded) if lo <= t <= hi] for name, (hi, lo) in STEP_RANGES.items()}

    pooled_sae = {name: {} for name in STEP_RANGES}
    pooled_raw = {name: {} for name in STEP_RANGES}
    dataset = wds.WebDataset(os.path.join(args.pairs_dir, f'{args.block}.tar')).decode('torch')
    for sample in tqdm(dataset, desc='failure association: encode'):
        diff = sample['diff.pth']
        for name, steps in range_steps.items():
            ## mean over the range's steps and the block's positions
            pooled_sae[name][batch_seed(sample)] = encode(sae, diff[:, steps]).mean(dim=(1, 2)).cpu()
            pooled_raw[name][batch_seed(sample)] = diff[:, steps].float().mean(dim=(1, 3))
    pair_seeds = sorted(pooled_sae['early'])
    assert (np.unique(labels['seed']) == np.array(pair_seeds)).all() and (np.diff(labels['seed']) >= 0).all()
    groups = labels['seed']
    mixed = np.isin(groups, [g for g in np.unique(groups) if 0 < fail[groups == g].mean() < 1])
    results['failure_association'] = {'n_plans': int(len(fail)), 'n_in_mixed_batches': int(mixed.sum()),
                                      'n_mixed_batches': int(len(np.unique(groups[mixed])))}

    ## subtract each batch's mean so only within-start/goal differences remain
    def centred(pooled):
        x = torch.cat([pooled[s] for s in pair_seeds]).numpy().astype(np.float64)
        for g in np.unique(groups):
            x[groups == g] -= x[groups == g].mean(axis=0)
        return x[mixed]

    y = fail[mixed]
    ## [NEW] (start cell, goal cell) pair of every plan in a mixed batch
    pair_plans = {batch_seed(s): s for s in wds.WebDataset(os.path.join(args.pairs_dir, 'plans.tar')).decode()}
    plan_pair = np.concatenate([[pair_key(st, gl) for st, gl in zip(pair_plans[sd]['starts.npy'], pair_plans[sd]['goals.npy'])]
                                for sd in pair_seeds])[mixed]
    pair_names = sorted(k for k in set(plan_pair) if (plan_pair == k).sum() >= args.min_pair_plans
                        and 0 < y[plan_pair == k].mean() < 1)
    directions, extra = {}, {'pair_keys': np.array(pair_names)}
    for name in STEP_RANGES:
        x = centred(pooled_sae[name])
        ## standardized mean difference, success minus failure
        effect = (x[~y].mean(0) - x[y].mean(0)) / (x.std(0) + 1e-8)
        raw = centred(pooled_raw[name])
        direction = raw[~y].mean(0) - raw[y].mean(0)
        directions[name] = direction / np.linalg.norm(direction)
        results['failure_association'][name] = {
            'top_success_features': [[int(f), float(effect[f])] for f in np.argsort(-effect)[:10]],
            'top_failure_features': [[int(f), float(effect[f])] for f in np.argsort(effect)[:10]],
        }
        ## [NEW] full success-minus-failure effect per feature (patch_features.py ranks by it)
        extra[f'effect_{name}'] = effect.astype(np.float32)
        ## [NEW] detector directions (towards success): SAE latent space and raw activation space
        extra[f'probe_sae_{name}'] = detector_direction(x, y, args.probe_C)
        extra[f'probe_raw_{name}'] = detector_direction(raw, y, args.probe_C)
        ## [NEW] per-pair candidates, from that pair's (batch-centred) plans only
        pair_succ, pair_fail, pair_raw = [], [], []
        for k in pair_names:
            m = plan_pair == k
            e = (x[m][~y[m]].mean(0) - x[m][y[m]].mean(0)) / (x[m].std(0) + 1e-8)
            pair_succ.append(int(np.argmax(e))); pair_fail.append(int(np.argmin(e)))
            d = raw[m][~y[m]].mean(0) - raw[m][y[m]].mean(0)
            pair_raw.append(d / (np.linalg.norm(d) + 1e-12))
        extra[f'pair_success_feature_{name}'] = np.array(pair_succ, dtype=np.int64)
        extra[f'pair_failure_feature_{name}'] = np.array(pair_fail, dtype=np.int64)
        extra[f'pair_raw_direction_{name}'] = np.array(pair_raw, dtype=np.float32).reshape(len(pair_names), raw.shape[1])
        results['failure_association'][name]['pair_success_features'] = dict(zip(pair_names, pair_succ))
        results['failure_association'][name]['pair_failure_features'] = dict(zip(pair_names, pair_fail))
        print(f'[ feature_properties ] {name} | success features '
              + str(results['failure_association'][name]['top_success_features'][:3])
              + ' | failure features ' + str(results['failure_association'][name]['top_failure_features'][:3]))

    #------------------------------ 3. steering candidates ------------------------------#
    j = PROPERTIES.index('wall_distance')
    ## fires near walls: lowest wall distance where it fires, relative to overall
    ## (selectivity), averaged over steps; features without enough firing tokens excluded
    wall_selectivity = np.nanmean([selectivity[t][:, j] for t in timesteps], axis=0)
    wall_feature = int(np.nanargmin(wall_selectivity))
    wall_rho = np.mean([rho[t][:, j] for t in timesteps], axis=0)
    success_feature = results['failure_association']['middle']['top_success_features'][0][0]
    failure_feature = results['failure_association']['middle']['top_failure_features'][0][0]
    ## "fires strongly": above the median of its nonzero activations
    wall_acts = latents[..., wall_feature]
    wall_threshold = float(np.median(wall_acts[wall_acts > 0])) if (wall_acts > 0).any() else 0.
    results['steering_candidates'] = {
        'success_feature': success_feature, 'failure_feature': failure_feature,
        'wall_feature': wall_feature, 'wall_feature_rho': float(wall_rho[wall_feature]),
        'wall_feature_selectivity': float(wall_selectivity[wall_feature]),
        'wall_threshold': wall_threshold,
        'act_scale': {k: float(act_scale[f]) for k, f in
                      [('success_feature', success_feature), ('failure_feature', failure_feature), ('wall_feature', wall_feature)]},
    }
    print(f'[ feature_properties ] candidates: {results["steering_candidates"]}')

    out = os.path.join(args.out_path, args.dataset, args.block)
    os.makedirs(out, exist_ok=True)
    json.dump(results, open(os.path.join(out, 'feature_properties.json'), 'w'), indent=2)
    np.savez(os.path.join(out, 'steering_directions.npz'), act_scale=act_scale,
             **{f'raw_direction_{k}': v for k, v in directions.items()}, **extra)
    print(f'[ feature_properties ] Saved {out}')


if __name__ == '__main__':
    main()
