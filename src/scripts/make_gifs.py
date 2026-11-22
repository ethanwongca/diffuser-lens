'''
Animated versions of two README figures (large type, flat colours, for slides too), from a finished run (src/large/pipeline_large.sh):
    denoising.gif   two plans for one start/goal (only the noise differs) as they are denoised;
                    one ends cleanly, the other in a wall
    patching.gif    a failing plan, a donor with the same start/goal, and the failing plan
                    rerun with the donor's mid_block2 update for the first half of the steps

Examples are picked as clear illustrations (the same ones as make_figures.py); the rates
are in summary.md. Everything here is [NEW].

Run from the diffuser repo root:
    cd diffuser && python ../src/scripts/make_gifs.py --run <run dir>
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
from matplotlib.animation import FuncAnimation, PillowWriter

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
    fps: int = 12
    hold: int = 18
    out_dir: str = ''


## 1970s NASA-manual palette: warm-grey walls, black for a clean plan, red for a wall hit
INK, PAPER, RED, WALL = '#1B1B1B', '#FFFFFF', '#E03C31', '#CCC6BB'


def animate(path, panels, titles, colors, frame_t, centres, starts, goals, threshold, fps, hold, note=None):
    '''panels: list of [n_frames, horizon, 2] arrays; frame_t: the t shown on each frame.'''
    n = len(panels[0])
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'text.color': INK})
    ## 4.4 x 5.4 in per panel at 100 dpi = 440 x 540 px: large type, even sizes (odd widths skew GIF frames)
    fig, axes = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 5.4), facecolor=PAPER)
    axes = np.atleast_1d(axes)
    lines, hits = [], []
    for ax, title, color, s, g in zip(axes, titles, colors, starts, goals):
        ax.set_facecolor(PAPER)
        draw_maze(ax, centres)
        for patch in ax.patches:
            patch.set_color(WALL)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(title, fontsize=26, fontweight='bold', loc='left', pad=12)
        lines.append(ax.plot([], [], color=color, lw=2.2, solid_capstyle='round')[0])
        hits.append(ax.scatter([], [], s=60, c=RED, edgecolors=INK, linewidths=0.6, zorder=5))
        ax.scatter(*s[:2], s=150, c=PAPER, edgecolors=INK, linewidths=2, zorder=6)
        ax.scatter(*g[:2], s=170, marker='s', c=INK, zorder=6)
    head = fig.text(0.015, 0.965, '', fontsize=24, fontweight='bold', va='top')

    def draw(i):
        i = min(i, n - 1)
        last = i == n - 1
        for k, xy in enumerate(panels):
            lines[k].set_data(xy[i, :, 0], xy[i, :, 1])
            lines[k].set_linewidth(2.6 if last else 1.0)
            lines[k].set_alpha(1.0 if last else 0.55)
            hit = wall_overlap(xy[i], centres) > threshold if last else np.zeros(len(xy[i]), bool)
            hits[k].set_offsets(xy[i][hit] if hit.any() else np.empty((0, 2)))
        t = frame_t[i]
        step = 'Final plan' if t is None else f'Step t = {t:3d} of 255'
        head.set_text(step + (f'      {note(t)}' if note else ''))
        return lines + hits + [head]

    fig.subplots_adjust(left=0.015, right=0.985, bottom=0.015, top=0.78, wspace=0.06)
    anim = FuncAnimation(fig, draw, frames=n + hold, blit=False)
    anim.save(path, writer=PillowWriter(fps=fps), dpi=100, savefig_kwargs={'facecolor': PAPER})
    plt.close(fig)
    print(f'[ make_gifs ] Saved {path} ({os.path.getsize(path) / 1e6:.1f} MB)')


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
    unnorm = lambda x: normalizer.unnormalize(x[..., action_dim:], 'observations')[..., :2]

    #------------------------------------------------ 1. denoising (same batch as make_figures.py)
    plans_dir = sorted(glob.glob(os.path.join(args.run, 'acts', 'pairs_test', args.dataset, '*/')))[-1]
    for sample in wds.WebDataset(os.path.join(plans_dir, 'plans.tar')).decode():
        obs = sample['observations.npy']
        fail = collides(obs[..., :2])
        if 0.3 < fail.mean() < 0.7:
            break
    chain = sample['diffusion.npy'].astype(np.float32)  # [ batch x recorded x horizon x transition ]
    recorded = [int(t) for t in sample['timesteps.npy']]
    i_fail, i_ok = int(np.flatnonzero(fail)[0]), int(np.flatnonzero(~fail)[0])
    ## every 2nd recorded step (every 8th denoising step) keeps the files small
    panels = [np.concatenate([unnorm(chain[i])[::2], obs[i, None, :, :2]]) for i in (i_ok, i_fail)]
    animate(os.path.join(out, 'denoising.gif'), panels, ['Clean plan', 'Hits a wall'],
            [INK, RED], recorded[::2] + [None], centres,
            [sample['starts.npy'][i] for i in (i_ok, i_fail)], [sample['goals.npy'][i] for i in (i_ok, i_fail)],
            args.overlap_threshold, args.fps, args.hold)

    #------------------------------------------------ 2. activation patching (same search as make_figures.py)
    pairs = json.load(open(os.path.join(args.run, 'pairs.json')))['pairs']
    pairs = sorted([p for p in pairs if p['n'] >= 20 and 0.3 < p['failure_rate'] < 0.7], key=lambda p: -p['n'])
    block = locate_block(diffusion, args.block)
    half = set(range(T // 2))
    for pi, pair in enumerate(pairs[:20]):
        seed = 80000 + pi
        env.seed(seed)
        start, goal = sample_start_and_goal_in_cells(env, pair['start_cell'], pair['goal_cell'])
        n = 20
        cond = format_conditions(normalizer, {0: np.repeat(start[None], n, 0), diffusion.horizon - 1: np.repeat(goal[None], n, 0)})
        rec = RecordUpdate()
        torch.manual_seed(seed); h = block.register_forward_hook(rec)
        x, base_chain = diffusion(cond, verbose=False, return_diffusion=True)
        h.remove()
        base = unnorm(utils.to_np(x))
        fail = collides(base)
        if fail.all() or (~fail).all():
            continue
        f_idx, ok_idx = np.flatnonzero(fail), np.flatnonzero(~fail)
        donor = np.arange(n)
        donor[f_idx] = ok_idx[np.arange(len(f_idx)) % len(ok_idx)]
        torch.manual_seed(seed); h = block.register_forward_hook(PatchUpdate(rec.updates, torch.as_tensor(donor, device='cuda'), half))
        xp, patched_chain = diffusion(cond, verbose=False, return_diffusion=True)
        h.remove()
        patched = unnorm(utils.to_np(xp))
        fixed = [i for i in f_idx if not collides(patched[i:i + 1])[0]]
        if not fixed:
            continue
        i = fixed[0]
        ## chain index s is the plan after s steps (s = 0 is noise); keep every 8th, then the final plan
        keep = list(range(0, T, 8))
        bc, pc = unnorm(utils.to_np(base_chain)), unnorm(utils.to_np(patched_chain))
        panels = [np.concatenate([c[j, keep], c[j, -1:]]) for c, j in [(bc, i), (bc, donor[i]), (pc, i)]]
        frame_t = [T - 1 - s for s in keep] + [None]
        animate(os.path.join(out, 'patching.gif'), panels,
                ['Failing plan', 'Donor plan', 'Patched plan'],
                [RED, INK, INK], frame_t, centres, [start] * 3, [goal] * 3,
                args.overlap_threshold, args.fps, args.hold,
                note=lambda t: '' if t is None else ('Patch: on' if t >= T // 2 else 'Patch: off'))
        break
    else:
        print('[ make_gifs ] no fixed example found for patching')


if __name__ == '__main__':
    main()
