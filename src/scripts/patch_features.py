'''
SAE feature patching: how many SAE features carry the route decision that activation
patching (patch.py) transfers?

Same conditions, donors and window logic as patch.py. During --window (default: the first
half of the steps, where patch.py finds most of the effect), instead of replacing the whole
update, move only k SAE features of each plan's update to the donor's values (the rest of
the update and the plan's own SAE error are kept; utils/hooks.py FeaturePatch).
Feature selections, each for every k in --ks:
    top_diff   per plan and step, the k features that differ most from the donor's
               (adaptive: how sparse is the change that transfers the outcome?)
    assoc      a fixed set: the k features with the largest within-pair success/failure
               effect (feature_properties.py, mean |effect| over early and middle steps)
    random     a fixed set of k random active features (control)
plus all features (update = donor's SAE reconstruction + own error) and the raw update
(patch.py's PatchUpdate) for reference. Donors: swap (opposite outcome) for all; same
(same outcome, the control for disruption) for top_diff, all and raw.

Everything here is [NEW]; it reuses patch.py's conditions and utils/hooks.py.

Run from the diffuser repo root:
    cd diffuser && python ../src/scripts/patch_features.py --block model.mid_block2 --sae_path <dir> --pairs <pairs.json>
'''
import os

# [NEW] repo root: $DIFFUSER_LENS_ROOT, or two levels above this file (src/<dir>/)
ROOT = os.environ.get('DIFFUSER_LENS_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
import sys
import json

import numpy as np
import torch
from tqdm import tqdm

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from SAE.sae import SparseAutoencoder
from utils.hooks import RecordUpdate, PatchUpdate, FeaturePatch
from collect_activations import locate_block, format_conditions, sample_start_and_goal_in_cells
from label_failures import wall_centres, wall_overlap, MAZES
from steer import cluster_bootstrap

import diffuser.datasets as datasets
import diffuser.utils as utils


# [ADAPTED] diffuser scripts/plan_maze2d.py: Parser; fields after `config` are [NEW]
class Parser(utils.Parser):
    dataset: str = 'maze2d-large-v1'
    config: str = 'config.maze2d'
    block: str = 'model.mid_block2'
    sae_path: str = ''
    features_dir: str = ''
    pairs: str = ''
    min_failure_rate: float = 0.05
    min_plans: int = 20
    max_pairs: int = 0
    n_conditions: int = 8
    plans_per_condition: int = 20
    seed_start: int = 40000
    # fraction of the steps patched, from the first (noisiest) step
    window_fraction: float = 0.5
    ks: str = '1,4,16,64,256'
    n_bootstrap: int = 1000
    overlap_threshold: float = 0.05
    out_path: str = ROOT + '/results/patch_features'


def main():
    # [DIFFUSER] scripts/plan_maze2d.py: setup and loading
    args = Parser().parse_args('plan')
    env = datasets.load_environment(args.dataset)
    diffusion_experiment = utils.load_diffusion(args.logbase, args.dataset, args.diffusion_loadpath, epoch=args.diffusion_epoch)
    diffusion = diffusion_experiment.ema
    normalizer = diffusion_experiment.dataset.normalizer
    action_dim = normalizer.action_dim

    T = diffusion.n_timesteps
    n_steps = int(round(args.window_fraction * T))
    ## call indices 0 .. n_steps - 1 run at t = T - 1 .. T - n_steps
    steps = set(range(n_steps))
    sae = SparseAutoencoder.load_from_disk(args.sae_path).cuda().eval()
    d = np.load(os.path.join(args.features_dir, args.dataset, args.block, 'steering_directions.npz'))
    ks = [int(k) for k in args.ks.split(',')]
    effect = np.nanmean([np.abs(d['effect_early']), np.abs(d['effect_middle'])], axis=0)
    assoc = np.argsort(-effect)[:max(ks)]
    rng = np.random.RandomState(args.seed_start)
    active = np.flatnonzero(d['act_scale'] > 0)
    random_set = rng.permutation(active)[:max(ks)]
    print(f'[ patch_features ] window t {T - 1}-{T - n_steps} | top assoc features {assoc[:10].tolist()}')

    ## (name, donor mode, hook factory)
    configs = [('raw', mode, lambda u, dn: PatchUpdate(u, dn, steps)) for mode in ['swap', 'same']]
    configs += [('all', mode, lambda u, dn: FeaturePatch(sae, u, dn, steps, k=None)) for mode in ['swap', 'same']]
    for k in ks:
        configs += [(f'top_diff_k{k}', mode, lambda u, dn, k=k: FeaturePatch(sae, u, dn, steps, k=k, select='top_diff'))
                    for mode in ['swap', 'same']]
        configs += [(f'assoc_k{k}', 'swap', lambda u, dn, k=k: FeaturePatch(sae, u, dn, steps, k=k, select='fixed', feature_idxs=assoc)),
                    (f'random_k{k}', 'swap', lambda u, dn, k=k: FeaturePatch(sae, u, dn, steps, k=k, select='fixed', feature_idxs=random_set))]

    pairs = [p for p in json.load(open(args.pairs))['pairs'] if p['failure_rate'] >= args.min_failure_rate and p['n'] >= args.min_plans]
    pairs = sorted(pairs, key=lambda p: -p['failure_rate'])[:args.max_pairs or None]
    centres = wall_centres(MAZES[args.dataset])
    collides = lambda obs: wall_overlap(obs[..., :2], centres).max(-1) > args.overlap_threshold
    block = locate_block(diffusion, args.block)

    def plan(cond, seed, hook):
        torch.manual_seed(seed)
        handle = block.register_forward_hook(hook)
        sample = diffusion(cond, verbose=False)
        handle.remove()
        # [DIFFUSER] guides/policies.py: Policy.__call__, unnormalize observations
        return normalizer.unnormalize(utils.to_np(sample)[:, :, action_dim:], 'observations')

    rec = {'condition': [], 'base_collide': []}
    rec.update({f'{name}/{mode}/{k}': [] for name, mode, _ in configs for k in ['collide', 'valid', 'follows']})
    n_conditions = 0
    for pi, pair in enumerate(pairs):
        for c in tqdm(range(args.n_conditions), desc=f'pair {pair["start_cell"]}->{pair["goal_cell"]}'):
            ## same seeds and starts/goals as patch.py (donors are redrawn)
            seed = args.seed_start + pi * 1000 + c
            env.seed(seed)
            start, goal = sample_start_and_goal_in_cells(env, pair['start_cell'], pair['goal_cell'])
            n = args.plans_per_condition
            # [DIFFUSER] scripts/plan_maze2d.py: cond = {0: start, horizon - 1: goal}
            cond = format_conditions(normalizer, {0: np.repeat(start[None], n, 0), diffusion.horizon - 1: np.repeat(goal[None], n, 0)})
            recorder = RecordUpdate()
            base = plan(cond, seed, recorder)
            fail = collides(base)
            if fail.all() or (~fail).all():
                continue
            n_conditions += 1
            rec['condition'].append(np.full(n, seed)); rec['base_collide'].append(fail)
            idx_fail, idx_clean = np.flatnonzero(fail), np.flatnonzero(~fail)
            donors = {'swap': np.array([rng.choice(idx_clean if f else idx_fail) for f in fail])}
            same = []
            for i, f in enumerate(fail):
                others = (idx_fail if f else idx_clean)
                others = others[others != i]
                same.append(rng.choice(others) if len(others) else i)
            donors['same'] = np.array(same)
            for name, mode, make in configs:
                donor = donors[mode]
                obs = plan(cond, seed, make(recorder.updates, torch.as_tensor(donor, device='cuda')))
                d_own = np.linalg.norm(obs[..., :2] - base[..., :2], axis=-1).mean(1)
                d_donor = np.linalg.norm(obs[..., :2] - base[donor, :, :2], axis=-1).mean(1)
                rec[f'{name}/{mode}/collide'].append(collides(obs))
                rec[f'{name}/{mode}/valid'].append(donor != np.arange(n))
                rec[f'{name}/{mode}/follows'].append(d_donor < d_own)
            del recorder

    rec = {k: np.concatenate(v) for k, v in rec.items()}
    cond_ids, fail = rec['condition'], rec['base_collide']

    def rates(name, mode, i):
        col, val, fol = (rec[f'{name}/{mode}/{k}'][i] for k in ['collide', 'valid', 'follows'])
        f = fail[i]
        return {'fixed': float((~col[f & val]).mean()) if (f & val).any() else np.nan,
                'broken': float(col[~f & val].mean()) if (~f & val).any() else np.nan,
                'follows_donor': float(fol[val].mean()) if val.any() else np.nan}

    everything = np.arange(len(fail))
    results = {'args': {k: v for k, v in vars(args).items() if not k.startswith('_') and isinstance(v, (str, int, float, bool))},
               'window': [T - 1, T - n_steps], 'assoc_features': assoc.tolist(), 'random_features': random_set.tolist(),
               'n_conditions': n_conditions, 'n_plans': int(len(fail)), 'base_failure_rate': float(fail.mean()), 'configs': {}}
    for name, mode, _ in configs:
        r = rates(name, mode, everything)
        ## interval of fixed + broken - 1 would mix; report each rate's interval
        r['fixed_ci'] = cluster_bootstrap(lambda i: rates(name, mode, i)['fixed'], cond_ids, args.n_bootstrap)
        r['broken_ci'] = cluster_bootstrap(lambda i: rates(name, mode, i)['broken'], cond_ids, args.n_bootstrap)
        results['configs'][f'{name}/{mode}'] = r
        print(f'[ patch_features ] {name:14s} {mode:4s} | fixed {r["fixed"]:.3f} [{r["fixed_ci"][0]:.3f}, {r["fixed_ci"][1]:.3f}] | '
              f'broken {r["broken"]:.3f} | follows {r["follows_donor"]:.3f}')

    out = os.path.join(args.out_path, args.dataset, args.block)
    os.makedirs(out, exist_ok=True)
    json.dump(results, open(os.path.join(out, 'patch_features.json'), 'w'), indent=2, default=float)
    print(f'[ patch_features ] {n_conditions} conditions | Saved {out}')


if __name__ == '__main__':
    main()
