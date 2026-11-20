'''
Activation patching: does one U-Net block's update carry the decision that sends a plan
through a wall?

Conditions are the same as steer.py's (same pairs, starts/goals and diffusion noise, so the
same baseline plans). Within one condition, plans differ only in their noise. For every
condition whose plans include both outcomes:
  1. Run the baseline and record the block's update (output - input) at every step.
  2. Give every plan a donor from the same batch and rerun with the same noise, replacing
     the plan's update by the donor's recorded update during a window of steps (the plan
     keeps its own input):
        swap  donor has the opposite outcome (a failing plan gets a clean donor, a clean
              plan a failing one)
        same  donor has the same outcome (a different plan): the control for how much
              swapping in any other plan's update changes the outcome
  Windows: early / middle / late thirds, all steps, 8 equal windows, and the first k/8
  of the steps (prefixes), which show when the outcome is fixed.

If swap fixes far more failures than same (and breaks clean plans), the block's update
carries the route decision during that window; this is the ceiling for steering at the
block. Metrics: fixed (failing recipients that no longer collide), broken (clean
recipients that now collide), follows donor (patched plan closer to the donor's plan than
to its own baseline), with 95% bootstrap intervals over conditions for swap - same.

Everything here is [NEW]; it reuses steer.py's conditions and the hooks in utils/hooks.py.

Run from the diffuser repo root:
    cd diffuser && python ../src/scripts/patch.py --block model.mid_block2 --pairs <pairs.json>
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
from utils.hooks import RecordUpdate, PatchUpdate
from collect_activations import locate_block, format_conditions, sample_start_and_goal_in_cells
from label_failures import wall_centres, wall_overlap, MAZES
from steer import cluster_bootstrap
from steps import step_ranges

import diffuser.datasets as datasets
import diffuser.utils as utils


# [ADAPTED] diffuser scripts/plan_maze2d.py: Parser; fields after `config` are [NEW]
class Parser(utils.Parser):
    dataset: str = 'maze2d-large-v1'
    config: str = 'config.maze2d'
    block: str = 'model.mid_block2'
    pairs: str = ''
    min_failure_rate: float = 0.05
    min_plans: int = 20
    max_pairs: int = 0
    n_conditions: int = 8
    plans_per_condition: int = 20
    seed_start: int = 40000
    n_windows: int = 8
    n_bootstrap: int = 1000
    overlap_threshold: float = 0.05
    out_path: str = ROOT + '/results/patching'


def main():
    # [DIFFUSER] scripts/plan_maze2d.py: setup and loading
    args = Parser().parse_args('plan')
    env = datasets.load_environment(args.dataset)
    diffusion_experiment = utils.load_diffusion(args.logbase, args.dataset, args.diffusion_loadpath, epoch=args.diffusion_epoch)
    diffusion = diffusion_experiment.ema
    normalizer = diffusion_experiment.dataset.normalizer
    action_dim = normalizer.action_dim

    T = diffusion.n_timesteps
    ## windows as (first t, last t), t = T - 1 is the first, noisiest step
    windows = {r: (hi, lo) for r, (hi, lo) in step_ranges(T).items()}
    windows['all'] = (T - 1, 0)
    edges = np.linspace(T, 0, args.n_windows + 1).round().astype(int)
    for k in range(args.n_windows):
        windows[f'w{k + 1}of{args.n_windows}'] = (edges[k] - 1, edges[k + 1])
    for k in range(1, args.n_windows):
        windows[f'first{k}of{args.n_windows}'] = (T - 1, edges[k])
    ## call index s runs at t = T - 1 - s (TimedHook convention)
    window_steps = {w: set(T - 1 - t for t in range(hi, lo - 1, -1)) for w, (hi, lo) in windows.items()}

    pairs = [p for p in json.load(open(args.pairs))['pairs'] if p['failure_rate'] >= args.min_failure_rate and p['n'] >= args.min_plans]
    pairs = sorted(pairs, key=lambda p: -p['failure_rate'])[:args.max_pairs or None]
    centres = wall_centres(MAZES[args.dataset])
    collides = lambda obs: wall_overlap(obs[..., :2], centres).max(-1) > args.overlap_threshold
    block = locate_block(diffusion, args.block)
    rng = np.random.RandomState(args.seed_start)

    def plan(cond, seed, hook):
        torch.manual_seed(seed)
        handle = block.register_forward_hook(hook)
        sample = diffusion(cond, verbose=False)
        handle.remove()
        # [DIFFUSER] guides/policies.py: Policy.__call__, unnormalize observations
        return normalizer.unnormalize(utils.to_np(sample)[:, :, action_dim:], 'observations')

    ## per plan, concatenated over mixed conditions
    rec = {'condition': [], 'base_collide': []}
    rec.update({f'{mode}/{w}/{k}': [] for mode in ['swap', 'same'] for w in windows for k in ['collide', 'valid', 'follows']})
    n_conditions, n_skipped = 0, 0
    for pi, pair in enumerate(pairs):
        for c in tqdm(range(args.n_conditions), desc=f'pair {pair["start_cell"]}->{pair["goal_cell"]}'):
            seed = args.seed_start + pi * 1000 + c
            env.seed(seed)
            start, goal = sample_start_and_goal_in_cells(env, pair['start_cell'], pair['goal_cell'])
            n = args.plans_per_condition
            # [DIFFUSER] scripts/plan_maze2d.py: cond = {0: start, horizon - 1: goal}
            cond = format_conditions(normalizer, {0: np.repeat(start[None], n, 0), diffusion.horizon - 1: np.repeat(goal[None], n, 0)})
            recorder = RecordUpdate()
            base = plan(cond, seed, recorder)
            assert len(recorder.updates) == T
            fail = collides(base)
            if pi == 0 and c == 0:
                ## sanity check: patching every plan with its own update must reproduce it
                ident = plan(cond, seed, PatchUpdate(recorder.updates, torch.arange(n, device='cuda'), window_steps['all']))
                gap = float(np.abs(ident - base).max())
                print(f'[ patch ] self-patch reproduces the baseline to max |diff| = {gap:.2e}')
                assert gap < 1e-3, 'patching with the recorded updates does not reproduce the plan'
            if fail.all() or (~fail).all():
                n_skipped += 1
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
            for mode, donor in donors.items():
                valid = donor != np.arange(n)
                for w, steps in window_steps.items():
                    obs = plan(cond, seed, PatchUpdate(recorder.updates, torch.as_tensor(donor, device='cuda'), steps))
                    d_own = np.linalg.norm(obs[..., :2] - base[..., :2], axis=-1).mean(1)
                    d_donor = np.linalg.norm(obs[..., :2] - base[donor, :, :2], axis=-1).mean(1)
                    rec[f'{mode}/{w}/collide'].append(collides(obs))
                    rec[f'{mode}/{w}/valid'].append(valid)
                    rec[f'{mode}/{w}/follows'].append(d_donor < d_own)
            del recorder

    if n_conditions == 0:
        print(f'[ patch ] no condition had both outcomes ({n_skipped} skipped); nothing to patch')
        return
    rec = {k: np.concatenate(v) for k, v in rec.items()}
    cond_ids, fail = rec['condition'], rec['base_collide']
    print(f'[ patch ] {n_conditions} mixed conditions ({n_skipped} with one outcome skipped), '
          f'{len(fail)} plans, {fail.mean():.1%} fail')

    def rates(mode, w, i):
        col, val, fol = (rec[f'{mode}/{w}/{k}'][i] for k in ['collide', 'valid', 'follows'])
        f, v = fail[i], val
        return {
            'fixed': float((~col[f & v]).mean()) if (f & v).any() else np.nan,
            'broken': float(col[~f & v].mean()) if (~f & v).any() else np.nan,
            'follows_donor': float(fol[v].mean()) if v.any() else np.nan,
        }

    results = {'args': {k: v for k, v in vars(args).items() if not k.startswith('_') and isinstance(v, (str, int, float, bool))},
               'windows': {w: list(map(int, v)) for w, v in windows.items()},
               'n_conditions': n_conditions, 'n_skipped': n_skipped, 'n_plans': int(len(fail)),
               'base_failure_rate': float(fail.mean()), 'per_window': {}}
    everything = np.arange(len(fail))
    for w in windows:
        row = {mode: rates(mode, w, everything) for mode in ['swap', 'same']}
        for k in ['fixed', 'broken']:
            row[f'{k}_swap_minus_same_ci'] = cluster_bootstrap(
                lambda i: rates('swap', w, i)[k] - rates('same', w, i)[k], cond_ids, args.n_bootstrap)
        results['per_window'][w] = row
        print(f'[ patch ] {w:12s} t {windows[w][0]:3d}-{windows[w][1]:3d} | swap fixed {row["swap"]["fixed"]:.3f} '
              f'broken {row["swap"]["broken"]:.3f} follows {row["swap"]["follows_donor"]:.3f} | same fixed {row["same"]["fixed"]:.3f} '
              f'broken {row["same"]["broken"]:.3f} | fixed swap-same CI [{row["fixed_swap_minus_same_ci"][0]:+.3f}, '
              f'{row["fixed_swap_minus_same_ci"][1]:+.3f}]')

    out = os.path.join(args.out_path, args.dataset, args.block)
    os.makedirs(out, exist_ok=True)
    json.dump(results, open(os.path.join(out, 'patching.json'), 'w'), indent=2, default=float)
    np.savez_compressed(os.path.join(out, 'patching_plans.npz'), **rec)
    print(f'[ patch ] Saved {out}')


if __name__ == '__main__':
    main()
