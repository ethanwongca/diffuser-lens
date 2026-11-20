'''
Example figures for the README, from a finished run (src/large/pipeline_large.sh):
    example_denoising.png   two plans for one start/goal (only the noise differs): the
                            partially denoised plan at five steps; one ends in a wall
    example_patching.png    a failing plan, a successful plan for the same start/goal, and
                            the failing plan rerun with the successful plan's mid_block2
                            update swapped in for the first half of denoising
    example_steering.png    held-out plans fixed by steering mid_block2 late along the SAE
                            failure detector's direction (probe_sae, alpha 2)

Examples are picked as clear illustrations; the rates are in summary.md.
Everything here is [NEW]; it reuses the planner loading of the other scripts.

Run from the diffuser repo root:
    cd diffuser && python ../src/scripts/make_figures.py --run <run dir>
'''
import os
import sys
import glob
import json

import numpy as np
import torch
import webdataset as wds
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from utils.hooks import RecordUpdate, PatchUpdate
from collect_activations import locate_block, format_conditions, sample_start_and_goal_in_cells
from label_failures import wall_centres, wall_overlap, MAZES
from summarize_run import draw_maze

import diffuser.datasets as datasets
import diffuser.utils as utils


# [ADAPTED] diffuser scripts/plan_maze2d.py: Parser; fields after `config` are [NEW]
class Parser(utils.Parser):
    dataset: str = 'maze2d-large-v1'
    config: str = 'config.maze2d'
    run: str = ''
    block: str = 'model.mid_block2'
    overlap_threshold: float = 0.05
    out_dir: str = ''


def plot_plan(ax, xy, color, label=None, lw=1.6):
    ax.plot(xy[:, 0], xy[:, 1], color=color, lw=lw, label=label)


def mark_hits(ax, xy, centres, threshold):
    hit = wall_overlap(xy, centres) > threshold
    if hit.any():
        ax.scatter(xy[hit, 0], xy[hit, 1], s=14, c='red', zorder=5, lw=0)


def endpoints(ax, start, goal):
    ax.scatter(*start[:2], s=60, c='white', edgecolors='k', zorder=6, label='start')
    ax.scatter(*goal[:2], s=90, marker='*', c='gold', edgecolors='k', zorder=6, label='goal')


def main():
    args = Parser().parse_args('plan')
    out = args.out_dir or os.path.join(args.run, 'summary')
    os.makedirs(out, exist_ok=True)
    centres = wall_centres(MAZES[args.dataset])
    collides = lambda xy: wall_overlap(xy, centres).max(-1) > args.overlap_threshold

    # [DIFFUSER] scripts/plan_maze2d.py: setup and loading
    env = datasets.load_environment(args.dataset)
    experiment = utils.load_diffusion(args.logbase, args.dataset, args.diffusion_loadpath, epoch=args.diffusion_epoch)
    diffusion, normalizer = experiment.ema, experiment.dataset.normalizer
    action_dim = normalizer.action_dim
    T = diffusion.n_timesteps

    #------------------------------------------------ 1. denoising of two plans, same start/goal
    plans_dir = sorted(glob.glob(os.path.join(args.run, 'acts', 'pairs_test', args.dataset, '*/')))[-1]
    for sample in wds.WebDataset(os.path.join(plans_dir, 'plans.tar')).decode():
        obs = sample['observations.npy']
        fail = collides(obs[..., :2])
        if 0.3 < fail.mean() < 0.7:
            break
    chain = sample['diffusion.npy'].astype(np.float32)  # [ batch x recorded x horizon x transition ], normalized
    recorded = np.asarray(sample['timesteps.npy'])
    i_fail, i_ok = int(np.flatnonzero(fail)[0]), int(np.flatnonzero(~fail)[0])
    show_t = [int(recorded[np.abs(recorded - t).argmin()]) for t in (T - 1, 3 * T // 4, T // 2, T // 4)]
    fig, axes = plt.subplots(2, len(show_t) + 1, figsize=(3.0 * (len(show_t) + 1), 6.2))
    for row, (i, name, color) in enumerate([(i_ok, 'reaches goal cleanly', 'tab:green'), (i_fail, 'passes through a wall', 'tab:red')]):
        for col, t in enumerate(show_t + ['final']):
            ax = axes[row, col]
            draw_maze(ax, centres)
            if t == 'final':
                xy = obs[i, :, :2]
                ax.set_title('final plan', fontsize=9)
            else:
                s = int(np.flatnonzero(recorded == t)[0])
                xy = normalizer.unnormalize(chain[i, s, :, action_dim:], 'observations')[:, :2]
                ax.set_title(f'input to step t = {t}', fontsize=9)
            plot_plan(ax, xy, color, lw=1.2)
            if t == 'final':
                mark_hits(ax, xy, centres, args.overlap_threshold)
            endpoints(ax, sample['starts.npy'][i], sample['goals.npy'][i])
        axes[row, 0].set_ylabel(name, fontsize=10)
    fig.suptitle('Same start and goal, different diffusion noise: the plan as it is denoised (t = 255 is pure noise)', fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(out, 'example_denoising.png'), dpi=130); plt.close(fig)

    #------------------------------------------------ 2. activation patching example
    pairs = json.load(open(os.path.join(args.run, 'pairs.json')))['pairs']
    pairs = sorted([p for p in pairs if p['n'] >= 20 and 0.3 < p['failure_rate'] < 0.7], key=lambda p: -p['n'])
    block = locate_block(diffusion, args.block)
    half = set(range(T // 2))
    found = None
    for pi, pair in enumerate(pairs[:20]):
        seed = 80000 + pi
        env.seed(seed)
        start, goal = sample_start_and_goal_in_cells(env, pair['start_cell'], pair['goal_cell'])
        n = 20
        cond = format_conditions(normalizer, {0: np.repeat(start[None], n, 0), diffusion.horizon - 1: np.repeat(goal[None], n, 0)})
        rec = RecordUpdate()
        torch.manual_seed(seed); h = block.register_forward_hook(rec)
        base = normalizer.unnormalize(utils.to_np(diffusion(cond, verbose=False))[:, :, action_dim:], 'observations')[..., :2]
        h.remove()
        fail = collides(base)
        if fail.all() or (~fail).all():
            continue
        f_idx, ok_idx = np.flatnonzero(fail), np.flatnonzero(~fail)
        donor = np.arange(n)
        donor[f_idx] = ok_idx[np.arange(len(f_idx)) % len(ok_idx)]
        torch.manual_seed(seed); h = block.register_forward_hook(PatchUpdate(rec.updates, torch.as_tensor(donor, device='cuda'), half))
        patched = normalizer.unnormalize(utils.to_np(diffusion(cond, verbose=False))[:, :, action_dim:], 'observations')[..., :2]
        h.remove()
        fixed = [i for i in f_idx if not collides(patched[i:i + 1])[0]]
        if fixed:
            i = fixed[0]
            found = (base[i], base[donor[i]], patched[i], start, goal)
            break
    if found:
        b, d, p, start, goal = found
        fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.8))
        for ax, (xy, title, color) in zip(axes, [(b, 'failing plan', 'tab:red'), (d, 'donor: same start/goal, other noise', 'tab:green'),
                                                 (p, f'failing plan, {args.block} update\nfrom the donor for the first half of steps', 'tab:blue')]):
            draw_maze(ax, centres)
            if ax is axes[2]:
                plot_plan(ax, b, 'tab:red', lw=0.8)
            plot_plan(ax, xy, color)
            mark_hits(ax, xy, centres, args.overlap_threshold)
            endpoints(ax, start, goal)
            ax.set_title(title, fontsize=9)
        fig.suptitle('Activation patching: the block update carries the route (82% of failures fixed vs 12% for a same-outcome donor)', fontsize=10)
        fig.tight_layout(); fig.savefig(os.path.join(out, 'example_patching.png'), dpi=130); plt.close(fig)
    else:
        print('[ make_figures ] no fixed example found for patching')

    #------------------------------------------------ 3. steering example (held-out conditions)
    sp = np.load(os.path.join(args.run, 'results', 'steering_confirm', args.dataset, args.block, 'steering_plans.npz'))
    base, steered = sp['baseline'].astype(np.float32), sp['probe_sae_a2_late'].astype(np.float32)
    fixed = np.flatnonzero(collides(base) & ~collides(steered))
    pick, seen = [], set()
    for i in fixed:  # one example per start/goal pair
        if int(sp['pair'][i]) not in seen:
            pick.append(i); seen.add(int(sp['pair'][i]))
        if len(pick) == 3:
            break
    fig, axes = plt.subplots(1, len(pick), figsize=(3.6 * len(pick), 3.8))
    for ax, i in zip(np.atleast_1d(axes), pick):
        draw_maze(ax, centres)
        plot_plan(ax, base[i], 'tab:red', 'unsteered', lw=1.0)
        mark_hits(ax, base[i], centres, args.overlap_threshold)
        plot_plan(ax, steered[i], 'tab:blue', 'steered')
        endpoints(ax, sp['starts'][i], sp['goals'][i])
    np.atleast_1d(axes)[0].legend(fontsize=7, loc='lower left')
    fig.suptitle('Steering mid_block2 late along the SAE failure-detector direction (held-out conditions: +18% net)', fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(out, 'example_steering.png'), dpi=130); plt.close(fig)
    print(f'[ make_figures ] Saved to {out}')


if __name__ == '__main__':
    main()
