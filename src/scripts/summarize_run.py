'''
[NEW] Collect the outputs of one pipeline run (src/large/pipeline_large.sh) into
<run>/summary/: summary.md (tables), summary.json (the key numbers) and figures:
    detection_<study>.png   ROC-AUC per denoising step for each feature set and block
    steering_<block>.png    fixed - broken against plan change (L2), per variant and range
    features_<block>.png    where labelled SAE features fire on the maze (held-out plans)
    patching.png            activation patching: fixed / broken per window of steps
    restart_<setting>.png   detect and restart: collision rate against compute
Also: 95% intervals for detection, steering at matched plan change, and SAE seeds
(mean and sd over the main SAE and <run>/seeds/seed*/).

Every section is independent: a missing or failed stage is reported and skipped, so this
can run on a partial run.

Run from the diffuser repo root (label_failures imports d4rl):
    cd diffuser && python ../src/scripts/summarize_run.py --run <run dir> --heldout_dir <collection> ...
'''
import os
import sys
import json
import glob
import argparse
import traceback

import numpy as np
import torch
import webdataset as wds
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from SAE.sae import SparseAutoencoder
from label_failures import wall_centres, WALL_HALF_SIZE, MAZES
from steps import read_step_info, step_indices

BLOCKS = ['model.downs.2.1', 'model.mid_block2', 'model.ups.0.1', 'model.ups.1.1']
SAE_BLOCKS = BLOCKS[:3]
COLORS = {'sae': '#3366cc', 'raw': '#dc8a14', 'plan': '#109618', 'cond': '#888888'}


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def section(fn, md, name):
    try:
        fn()
    except Exception:
        md.append(f'\n_{name}: failed or missing_\n\n```\n{traceback.format_exc(limit=3)}\n```\n')


def draw_maze(ax, centres):
    for c in centres:
        ax.add_patch(Rectangle(c - WALL_HALF_SIZE, 2 * WALL_HALF_SIZE, 2 * WALL_HALF_SIZE, color='0.25', lw=0))
    lo, hi = centres.min(0) - WALL_HALF_SIZE, centres.max(0) + WALL_HALF_SIZE
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    p.add_argument('--dataset', default='maze2d-large-v1')
    p.add_argument('--train_dir', default='')
    p.add_argument('--heldout_dir', default='')
    p.add_argument('--overlap_threshold', type=float, default=0.05)
    p.add_argument('--n_map_plans', type=int, default=300, help='held-out plans drawn in the feature maps')
    args = p.parse_args()

    out = os.path.join(args.run, 'summary')
    os.makedirs(out, exist_ok=True)
    md, key = [f'# Run summary: {args.dataset}\n', f'Run: `{args.run}`; wall threshold {args.overlap_threshold}\n'], {}
    centres = wall_centres(MAZES[args.dataset])

    #------------------------------------------------------------------ 1. planner
    def planner():
        md.append('\n## 1. Planner failures\n\n| collection | plans | wall failure | rollout success | success if wall hit | success if clear |\n|---|---|---|---|---|---|\n')
        key['planner'] = {}
        dirs = {'train': args.train_dir, 'heldout': args.heldout_dir}
        for name in ['pairs_train', 'pairs_test']:
            found = sorted(glob.glob(os.path.join(args.run, 'acts', name, args.dataset, '*/')))
            if found:
                dirs[name] = found[-1]
        for name, d in dirs.items():
            f = os.path.join(d, 'failure_labels.npz')
            if not d or not os.path.exists(f):
                md.append(f'| {name} | missing | | | | |\n'); continue
            lab = np.load(f)
            fail = lab['max_wall_overlap'] > args.overlap_threshold
            succ = lab['success'] if 'success' in lab else np.full(len(fail), np.nan)
            row = {'n': int(len(fail)), 'wall_failure': float(fail.mean()), 'rollout_success': float(np.mean(succ)),
                   'success_if_hit': float(succ[fail].mean()) if fail.any() else float('nan'),
                   'success_if_clear': float(succ[~fail].mean()) if (~fail).any() else float('nan')}
            key['planner'][name] = row
            md.append(f'| {name} | {row["n"]} | {row["wall_failure"]:.1%} | {row["rollout_success"]:.1%} | '
                      f'{row["success_if_hit"]:.1%} | {row["success_if_clear"]:.1%} |\n')
        pairs = load(os.path.join(args.run, 'mixed_pairs.json'))
        if pairs:
            md.append(f'\nMixed (start cell, goal cell) pairs used for the within-pair collections: {len(pairs["mixed"])}\n')
    section(planner, md, 'planner')

    #------------------------------------------------------------------ 2. SAEs
    def saes():
        md.append('\n## 2. SAE quality and faithfulness\n\nReconstruction on held-out plans; splice-in = plan with the block update replaced by '
                  'the SAE reconstruction (Multi2D: random goals). Plan L2 is the mean waypoint distance to the unmodified plan; '
                  'ablating the block is the floor.\n\n'
                  '| block | SAE | expl. var. | norm. MSE | L0 | dead | success (base / ablate / SAE) | plan L2 (ablate / SAE) |\n|---|---|---|---|---|---|---|---|\n')
        key['sae'] = {}
        for block in SAE_BLOCKS:
            r = load(os.path.join(args.run, 'eval', args.dataset, block, 'results.json'))
            if r is None:
                md.append(f'| {block} | missing | | | | | | |\n'); continue
            sp = r['splice_in']['multi2d']
            for name, rec in r['reconstruction'].items():
                o = rec['overall']
                size = name.split('_hidden')[1].split('_')[0]
                key['sae'][f'{block}/{size}'] = {**o, 'splice_success': sp[name]['success_rate'],
                                                 'splice_l2': sp[name]['plan_l2_to_baseline'],
                                                 'base_success': sp['baseline']['success_rate'],
                                                 'ablate_l2': sp['ablate_block']['plan_l2_to_baseline']}
                md.append(f'| {block} | {size} | {o["explained_variance"]:.3f} | {o["normalized_mse"]:.3f} | {o["l0"]:.1f} | '
                          f'{o["dead_fraction"]:.1%} | {sp["baseline"]["success_rate"]:.2f} / {sp["ablate_block"]["success_rate"]:.2f} / '
                          f'{sp[name]["success_rate"]:.2f} | {sp["ablate_block"]["plan_l2_to_baseline"]:.3f} / {sp[name]["plan_l2_to_baseline"]:.3f} |\n')
    section(saes, md, 'SAEs')

    #------------------------------------------------------------------ 3. features
    def features():
        md.append('\n## 3. Feature labels\n\nPer denoising step t: share of features with |Spearman rho| > 0.5 over all tokens (a '
                  'common labelling threshold), over only the tokens where the feature fires, and share that are selective '
                  '(property mean where firing > 1 sd from overall).\n\n'
                  '| block | t | active | rho all tokens | rho firing tokens | selective | selective features per property |\n|---|---|---|---|---|---|---|\n')
        key['features'] = {}
        for block in SAE_BLOCKS:
            r = load(os.path.join(args.run, 'results', 'features', args.dataset, block, 'feature_properties.json'))
            if r is None:
                md.append(f'| {block} | missing | | | | | |\n'); continue
            key['features'][block] = {'interpretability': [{k: v for k, v in row.items() if not k.startswith('top')}
                                                           for row in r['interpretability']],
                                      'candidates': r['steering_candidates']}
            for row in r['interpretability']:
                md.append(f'| {block} | {row["t"]} | {row["n_active"]}/{row["n_features"]} | {row["fraction_strong_of_active"]:.1%} | '
                          f'{row["fraction_strong_rho_active"]:.1%} | {row["fraction_selective"]:.1%} | '
                          + ', '.join(f'{k} {v}' for k, v in row['per_property_selective'].items()) + ' |\n')
            c = r['steering_candidates']
            md.append(f'| {block} | candidates | success feature {c["success_feature"]}, failure feature {c["failure_feature"]}, '
                      f'wall feature {c["wall_feature"]} (selectivity {c["wall_feature_selectivity"]:.2f}) | | | | |\n')
    section(features, md, 'features')

    #------------------------------------------------------------------ 4. feature maps
    def feature_maps():
        md.append('\n### Feature maps\n\nEach panel: held-out plans; points are block positions (the mean of the waypoints they '
                  'cover), coloured by the feature activation where it fires. Panels are the most selective feature per '
                  'property, plus the steering candidates.\n\n')
        plans = {int(s['__key__'].split('_')[-1]): s for s in wds.WebDataset(os.path.join(args.heldout_dir, 'plans.tar')).decode()}
        seeds = sorted(plans)
        obs = np.concatenate([plans[s]['observations.npy'] for s in seeds])[:args.n_map_plans]
        recorded, T = read_step_info(args.heldout_dir)
        for block in SAE_BLOCKS:
            fp = load(os.path.join(args.run, 'results', 'features', args.dataset, block, 'feature_properties.json'))
            if fp is None:
                continue
            ev = load(os.path.join(args.run, 'eval', args.dataset, block, 'results.json'))
            best = max(ev['reconstruction'], key=lambda k: ev['reconstruction'][k]['overall']['explained_variance'])
            sae = SparseAutoencoder.load_from_disk(os.path.join(args.run, 'sae', best, 'final')).cuda().eval()
            ## middle of denoising, where the route should already be set
            t_map = int(recorded[np.abs(recorded - T // 2).argmin()])
            idx = step_indices(recorded, [t_map])
            acts = {}
            for s in wds.WebDataset(os.path.join(args.heldout_dir, f'{block}.tar')).decode('torch'):
                diff = s['diff.pth'][:, idx].float()[:, 0]  # [ batch x channels x positions ]
                with torch.no_grad():
                    lat = sae.encode(diff.permute(0, 2, 1).reshape(-1, diff.shape[1]).cuda())
                acts[int(s['__key__'].split('_')[-1])] = lat.reshape(diff.shape[0], diff.shape[2], -1).cpu().numpy()
            lat = np.concatenate([acts[s] for s in seeds])[:args.n_map_plans]
            n_pos = lat.shape[1]
            xy = obs[..., :2].reshape(len(obs), n_pos, -1, 2).mean(axis=2)

            row = min(fp['interpretability'], key=lambda r: abs(r['t'] - t_map))
            panels = []
            for prop, top in row['top_selective_features'].items():
                if top and not np.isnan(top[0][1]):
                    panels.append((f'{prop} ({top[0][1]:+.1f} sd)', top[0][0]))
            c = fp['steering_candidates']
            panels += [('success feature', c['success_feature']), ('failure feature', c['failure_feature']),
                       ('wall feature', c['wall_feature'])]
            ncol = 5
            fig, axes = plt.subplots(int(np.ceil(len(panels) / ncol)), ncol, figsize=(3.2 * ncol, 2.6 * int(np.ceil(len(panels) / ncol))))
            for ax, (title, f) in zip(axes.flat, panels):
                draw_maze(ax, centres)
                a = lat[..., f].ravel(); on = a > 0
                ax.scatter(*xy.reshape(-1, 2)[~on].T, s=1, c='0.85', lw=0)
                ax.scatter(*xy.reshape(-1, 2)[on].T, s=3, c=a[on], cmap='viridis', lw=0)
                ax.set_title(f'f{f}: {title}\nfires {on.mean():.1%}', fontsize=8)
            for ax in list(axes.flat)[len(panels):]:
                ax.axis('off')
            fig.suptitle(f'{block}, t = {t_map}')
            fig.tight_layout()
            fig.savefig(os.path.join(out, f'features_{block}.png'), dpi=120)
            plt.close(fig)
            md.append(f'![{block}](features_{block}.png)\n\n')
    if args.heldout_dir:
        section(feature_maps, md, 'feature maps')

    #------------------------------------------------------------------ 5. detection
    def detection():
        md.append('\n## 4. Early failure detection\n\nLogistic regression per denoising step (t = T-1 is the first, noisiest step). '
                  '`random`: random starts/goals, AUC over all test plans. `pairs`: each batch repeats one start/goal, '
                  'so within-pair AUC measures only what the diffusion noise decides (0.5 = chance).\n')
        key['detection'] = {}
        for study, tag, metric in [('random', '', 'roc_auc'), ('pairs', '_pairs', 'within_condition_auc')]:
            fig, axes = plt.subplots(1, 4, figsize=(16, 3.4), sharey=True)
            md.append(f'\n**{study}** ({metric}), at the first, 1/4, 1/2 and last recorded step:\n\n'
                      '| block | test fail | ' + ' | '.join(['sae', 'raw', 'plan', 'cond']) + ' |\n|---|---|---|---|---|---|\n')
            for ax, block in zip(axes, BLOCKS):
                r = load(os.path.join(args.run, 'results', 'failure_detection', args.dataset, f'{block}{tag}.json'))
                ax.set_title(block, fontsize=9)
                if r is None:
                    md.append(f'| {block} | missing | | | | |\n'); continue
                ts = [row['t'] for row in r['per_step']]
                cells = []
                for name in ['sae', 'raw', 'plan', 'cond']:
                    if name not in r['per_step'][0]:
                        cells.append('–'); continue
                    v = [row[name][metric] for row in r['per_step']]
                    ax.plot(ts, v, 'o-', ms=3, color=COLORS[name], label=name)
                    ci = [row[name].get(metric + '_ci') for row in r['per_step']]
                    if all(ci):
                        ax.fill_between(ts, [c[0] for c in ci], [c[1] for c in ci], color=COLORS[name], alpha=0.15, lw=0)
                        key['detection'][f'{study}/{block}/{name}/ci'] = dict(zip(map(str, ts), ci))
                    pick = [v[0], v[len(v) // 4], v[len(v) // 2], v[-1]]
                    cells.append(' / '.join(f'{x:.2f}' for x in pick))
                    key['detection'][f'{study}/{block}/{name}'] = dict(zip(map(str, ts), v))
                md.append(f'| {block} | {r["test_failure_rate"]:.1%} | ' + ' | '.join(cells) + ' |\n')
                ax.axhline(0.5, color='k', lw=0.5, ls=':')
                ax.invert_xaxis(); ax.set_xlabel('denoising step t (noisy → clean)')
            axes[0].set_ylabel(metric); axes[0].legend(fontsize=8)
            fig.tight_layout(); fig.savefig(os.path.join(out, f'detection_{study}.png'), dpi=120); plt.close(fig)
            md.append(f'\n![detection {study}](detection_{study}.png)\n')
            ## [NEW] 95% intervals at 1/4 and 1/2 of the recorded steps
            rows = []
            for block in BLOCKS:
                r = load(os.path.join(args.run, 'results', 'failure_detection', args.dataset, f'{block}{tag}.json'))
                if r is None or metric + '_ci' not in r['per_step'][0].get('raw', {}):
                    continue
                cells = []
                for name in ['sae', 'raw']:
                    if name not in r['per_step'][0]:
                        cells.append('–'); continue
                    q = [r['per_step'][len(r['per_step']) // 4], r['per_step'][len(r['per_step']) // 2]]
                    cells.append(' / '.join(f'{x[name][metric]:.2f} [{x[name][metric + "_ci"][0]:.2f}, {x[name][metric + "_ci"][1]:.2f}]' for x in q))
                rows.append(f'| {block} | ' + ' | '.join(cells) + ' |\n')
            if rows:
                md.append(f'\n95% bootstrap intervals over test batches, at 1/4 and 1/2 of the recorded steps:\n\n| block | sae | raw |\n|---|---|---|\n' + ''.join(rows))
    section(detection, md, 'detection')

    #------------------------------------------------------------------ 6. steering
    def steering():
        md.append('\n## 5. Steering (round 2: selection set)\n\nOn start/goal pairs that fail. fixed = share of baseline wall hits removed, broken = share '
                  'of clean baseline plans that now hit a wall, net = fixed − broken (95% interval over conditions). Features and '
                  'directions come from the step range they are applied in. Per variant and range, the strength with the largest '
                  'net is shown; the second table compares variants at the same plan change (L2 to the baseline plan, '
                  'interpolated over strengths), since breakage grows with how far a plan is moved.\n')
        key['steering'] = {}
        L2_MATCH = [0.1, 0.25, 0.5]
        for block in SAE_BLOCKS:
            r = load(os.path.join(args.run, 'results', 'steering', args.dataset, block, 'steering.json'))
            if r is None:
                md.append(f'\n{block}: missing\n'); continue
            cfg = r['configs']; base = cfg['baseline']
            md.append(f'\n**{block}**: {r["n_plans"]} plans, baseline collision {base["collision_rate"]:.1%}'
                      + (f', rollout success {base["rollout_success"]:.1%}' if 'rollout_success' in base else '') + '\n\n'
                      '| variant | range | alpha | collision | fixed | broken | net [95% CI] | fixed and reaches goal | L2 to base | jerk ratio |\n|---|---|---|---|---|---|---|---|---|---|\n')
            variants = sorted({k.split('_a')[0] for k in cfg if k != 'baseline'})
            ranges = ['early', 'middle', 'late']
            matched = []
            fig, axes = plt.subplots(1, 3, figsize=(15, 3.6), sharey=True)
            for variant in variants:
                for ax, rg in zip(axes, ranges):
                    ks = sorted([k for k in cfg if k.startswith(variant + '_a') and k.endswith('_' + rg)],
                                key=lambda k: float(k.split('_a')[1].split('_')[0]))
                    if not ks:
                        continue
                    alphas = [float(k.split('_a')[1].split('_')[0]) for k in ks]
                    net = [np.nan_to_num(cfg[k]['fixed_rate']) - np.nan_to_num(cfg[k]['broken_rate']) for k in ks]
                    l2 = [cfg[k]['l2_to_baseline'] for k in ks]
                    ax.plot(l2, net, 'o-', ms=3, label=variant)
                    best = ks[int(np.argmax(net))]
                    c = cfg[best]
                    key['steering'][f'{block}/{variant}/{rg}'] = {'best': best, **{k: v for k, v in c.items() if k != 'per_pair_collision_rate'}}
                    ci = c.get('net_ci', [np.nan, np.nan])
                    md.append(f'| {variant} | {rg} | {alphas[int(np.argmax(net))]:g} | {c["collision_rate"]:.1%} | {c["fixed_rate"]:.1%} | '
                              f'{c["broken_rate"]:.1%} | {max(net):+.1%} [{ci[0]:+.1%}, {ci[1]:+.1%}] | {c.get("fixed_and_reaches_goal", float("nan")):.1%} | '
                              f'{c["l2_to_baseline"]:.3f} | {c["jerk_ratio"]:.2f} |\n')
                    ## fixed and broken at matched L2: interpolate over strengths, from (0, 0, 0) unsteered
                    if len(ks) > 1:
                        order = np.argsort([0.] + l2)
                        xs = np.array([0.] + l2)[order]
                        fx = np.array([0.] + [np.nan_to_num(cfg[k]['fixed_rate']) for k in ks])[order]
                        br = np.array([0.] + [np.nan_to_num(cfg[k]['broken_rate']) for k in ks])[order]
                        cells = []
                        for m in L2_MATCH:
                            if m > xs.max():
                                cells.append('–'); continue
                            f_, b_ = np.interp(m, xs, fx), np.interp(m, xs, br)
                            cells.append(f'{f_:.0%} / {b_:.0%}')
                            key['steering'][f'{block}/{variant}/{rg}/l2_{m}'] = {'fixed': float(f_), 'broken': float(b_)}
                        matched.append(f'| {variant} | {rg} | ' + ' | '.join(cells) + ' |\n')
            for ax, rg in zip(axes, ranges):
                ax.axhline(0, color='k', lw=0.5, ls=':')
                ax.set_title(f'{block}: {rg} steps', fontsize=9); ax.set_xscale('log'); ax.set_xlabel('plan L2 to baseline')
            axes[0].set_ylabel('fixed − broken'); axes[0].legend(fontsize=6, ncol=2)
            fig.tight_layout(); fig.savefig(os.path.join(out, f'steering_{block}.png'), dpi=120); plt.close(fig)
            if matched:
                md.append('\nAt matched plan change, fixed / broken:\n\n| variant | range | ' + ' | '.join(f'L2 = {m}' for m in L2_MATCH)
                          + ' |\n|---|---|' + '---|' * len(L2_MATCH) + '\n' + ''.join(matched))
            md.append(f'\n![steering {block}](steering_{block}.png)\n')
    section(steering, md, 'steering')

    #------------------------------------------------------------------ 7. patching
    def patching():
        md.append('\n## 6. Activation patching\n\nWithin one start/goal, replace a plan\'s block update with that of another plan '
                  '(same noise otherwise) during a window of steps. swap: donor with the opposite outcome; same: donor with the '
                  'same outcome (control). fixed = failing plans that no longer hit a wall; broken = clean plans that now do; '
                  'follows = patched plan ends closer to the donor\'s plan than to its own. CI: 95% interval of swap − same.\n')
        key['patching'] = {}
        fig, axes = plt.subplots(1, 2, figsize=(13, 3.6))
        for block in SAE_BLOCKS:
            r = load(os.path.join(args.run, 'results', 'patching', args.dataset, block, 'patching.json'))
            if r is None:
                md.append(f'\n{block}: missing\n'); continue
            key['patching'][block] = r['per_window']
            md.append(f'\n**{block}**: {r["n_conditions"]} mixed conditions, {r["n_plans"]} plans, {r["base_failure_rate"]:.1%} fail\n\n'
                      '| window | t | fixed swap / same [CI] | broken swap / same [CI] | follows donor (swap) |\n|---|---|---|---|---|\n')
            for w, row in r['per_window'].items():
                hi, lo = r['windows'][w]
                fc, bc = row['fixed_swap_minus_same_ci'], row['broken_swap_minus_same_ci']
                md.append(f'| {w} | {hi}-{lo} | {row["swap"]["fixed"]:.0%} / {row["same"]["fixed"]:.0%} [{fc[0]:+.0%}, {fc[1]:+.0%}] | '
                          f'{row["swap"]["broken"]:.0%} / {row["same"]["broken"]:.0%} [{bc[0]:+.0%}, {bc[1]:+.0%}] | {row["swap"]["follows_donor"]:.0%} |\n')
            for ax, kind in zip(axes, ['w', 'first']):
                ws = [w for w in r['per_window'] if w.startswith(kind) and 'of' in w]
                x = [r['windows'][w][1] for w in ws]
                ax.plot(x, [r['per_window'][w]['swap']['fixed'] for w in ws], 'o-', label=f'{block} swap')
                ax.plot(x, [r['per_window'][w]['same']['fixed'] for w in ws], 'o:', label=f'{block} same', alpha=0.6)
        axes[0].set_title('one window of T/8 steps (x = its last t)', fontsize=9)
        axes[1].set_title('first k/8 of the steps (x = last patched t)', fontsize=9)
        for ax in axes:
            ax.invert_xaxis(); ax.set_xlabel('t'); ax.set_ylabel('fixed rate')
        axes[0].legend(fontsize=6)
        fig.tight_layout(); fig.savefig(os.path.join(out, 'patching.png'), dpi=120); plt.close(fig)
        md.append('\n![patching](patching.png)\n')
    section(patching, md, 'patching')

    #------------------------------------------------------------------ 8. restart
    def restart():
        md.append('\n## 7. Detect and restart\n\nAt step t, restart a plan with new noise if the detector flags it (at most 4 '
                  'tries; cost in units of one full plan). random: restart at the same rate regardless of the plan. final: check '
                  'the finished plan for a wall hit (full cost per try). Shown: the detector threshold with the lowest failure '
                  'rate, and the final check with the budget closest to that cost.\n')
        key['restart'] = {}
        for setting in ['random', 'pairs']:
            fig, axes = plt.subplots(1, 3, figsize=(15, 3.6), sharey=True)
            md.append(f'\n**{setting}**\n\n| block | t (share of steps) | features | detector fail @ cost | random fail @ cost | final check fail @ cost | single try |\n|---|---|---|---|---|---|---|\n')
            for ax, block in zip(axes, SAE_BLOCKS):
                r = load(os.path.join(args.run, 'results', 'restart', args.dataset, f'{block}_{setting}.json'))
                ax.set_title(f'{block} ({setting})', fontsize=9)
                if r is None:
                    md.append(f'| {block} | missing | | | | | |\n'); continue
                key['restart'][f'{setting}/{block}'] = r
                fin = r['final_by_tries']
                ax.plot([f['cost'] for f in fin], [f['failure_rate'] for f in fin], 'k^-', label='final check')
                for row in r['per_step']:
                    for name, curve in row['curves'].items():
                        best = min(curve, key=lambda c: c['detector']['failure_rate'] + 1e-3 * c['detector']['cost'])
                        f_match = min(fin, key=lambda f: abs(f['cost'] - best['detector']['cost']))
                        md.append(f'| {block} | {row["t"]} ({row["fraction_of_steps_to_decide"]:.0%}) | {name} | '
                                  f'{best["detector"]["failure_rate"]:.1%} @ {best["detector"]["cost"]:.2f} | '
                                  f'{best["random"]["failure_rate"]:.1%} @ {best["random"]["cost"]:.2f} | '
                                  f'{f_match["failure_rate"]:.1%} @ {f_match["cost"]:.2f} | {r["single_try_failure_rate"]:.1%} |\n')
                        if name == 'sae':
                            ax.plot([c['detector']['cost'] for c in curve], [c['detector']['failure_rate'] for c in curve], '.-',
                                    label=f'sae, t={row["t"]}')
                ax.set_xlabel('cost (full plans)')
            axes[0].set_ylabel('wall failure rate'); axes[0].legend(fontsize=6)
            fig.tight_layout(); fig.savefig(os.path.join(out, f'restart_{setting}.png'), dpi=120); plt.close(fig)
            md.append(f'\n![restart {setting}](restart_{setting}.png)\n')
    section(restart, md, 'restart')

    #------------------------------------------------------------------ 9. seeds
    def seeds():
        seed_dirs = sorted(glob.glob(os.path.join(args.run, 'seeds', 'seed*')))
        if not seed_dirs:
            return
        md.append(f'\n## 8. SAE seeds\n\nThe chosen SAE size per block, trained with {len(seed_dirs) + 1} seeds (the main SAE and '
                  f'{", ".join(os.path.basename(d) for d in seed_dirs)}): mean ± sd over seeds.\n\n'
                  '| block | n | expl. var. | splice success | splice L2 | within-pair AUC @1/4 | @1/2 | random AUC @1/2 | selective features (mid t) |\n'
                  '|---|---|---|---|---|---|---|---|---|\n')
        key['seeds'] = {}
        for block in SAE_BLOCKS:
            vals = {k: [] for k in ['ev', 'ss', 'sl2', 'w4', 'w2', 'r2', 'sel']}
            for d in [args.run] + seed_dirs:
                main = d == args.run
                ev = load(os.path.join(d, 'eval', args.dataset, block, 'results.json'))
                dp = load(os.path.join(d, 'results' if main else '', 'failure_detection', args.dataset, f'{block}_pairs.json'))
                dr = load(os.path.join(d, 'results' if main else '', 'failure_detection', args.dataset, f'{block}.json'))
                fp = load(os.path.join(d, 'results' if main else '', 'features', args.dataset, block, 'feature_properties.json'))
                if ev is None or dp is None or dr is None:
                    continue
                if main:  ## the main run evaluates both sizes; take the chosen (best) one
                    name = max(ev['reconstruction'], key=lambda k: ev['reconstruction'][k]['overall']['explained_variance'])
                else:
                    name = list(ev['reconstruction'])[0]
                vals['ev'].append(ev['reconstruction'][name]['overall']['explained_variance'])
                vals['ss'].append(ev['splice_in']['multi2d'][name]['success_rate'])
                vals['sl2'].append(ev['splice_in']['multi2d'][name]['plan_l2_to_baseline'])
                ps, rs = dp['per_step'], dr['per_step']
                vals['w4'].append(ps[len(ps) // 4]['sae']['within_condition_auc'])
                vals['w2'].append(ps[len(ps) // 2]['sae']['within_condition_auc'])
                vals['r2'].append(rs[len(rs) // 2]['sae']['roc_auc'])
                if fp is not None:
                    vals['sel'].append(fp['interpretability'][1]['fraction_selective'])
            key['seeds'][block] = vals
            ms = lambda v, f='{:.3f}': (f.format(np.mean(v)) + ' ± ' + f.format(np.std(v))) if v else '–'
            md.append(f'| {block} | {len(vals["ev"])} | {ms(vals["ev"])} | {ms(vals["ss"], "{:.2f}")} | {ms(vals["sl2"])} | '
                      f'{ms(vals["w4"], "{:.2f}")} | {ms(vals["w2"], "{:.2f}")} | {ms(vals["r2"], "{:.2f}")} | {ms(vals["sel"], "{:.1%}")} |\n')
    section(seeds, md, 'seeds')

    #------------------------------------------------------------------ 10. held-out steering
    def steering_heldout():
        sel_dir = os.path.join(args.run, 'results', 'steering', args.dataset)
        if not os.path.isdir(os.path.join(args.run, 'results', 'steering_confirm')):
            return
        md.append('\n## 9. Steering on held-out conditions\n\nThe strength chosen in round 2 (section 5: best net per variant and '
                  'range, among strengths run again here) is rerun with no reselection on new conditions of the same 8 pairs '
                  '(held-out) and on the next 8 pairs (new pairs). net = fixed − broken [95% CI over conditions].\n')
        key['steering_heldout'] = {}
        for block in SAE_BLOCKS:
            sel = load(os.path.join(sel_dir, block, 'steering.json'))
            conf = load(os.path.join(args.run, 'results', 'steering_confirm', args.dataset, block, 'steering.json'))
            newp = load(os.path.join(args.run, 'results', 'steering_newpairs', args.dataset, block, 'steering.json'))
            if sel is None or conf is None:
                md.append(f'\n{block}: missing\n'); continue
            md.append(f'\n**{block}**: held-out baseline collision {conf["configs"]["baseline"]["collision_rate"]:.1%}'
                      + (f', new pairs {newp["configs"]["baseline"]["collision_rate"]:.1%}' if newp else '') + '\n\n'
                      '| variant | range | alpha | round 2 net | held-out fixed / broken | held-out net [CI] | new pairs net [CI] | held-out L2 |\n'
                      '|---|---|---|---|---|---|---|---|\n')
            for variant in ['sae', 'sae_neg_fail', 'probe_sae', 'probe_raw', 'raw_direction', 'random']:
                for rg in ['early', 'middle', 'late']:
                    ks = [k for k in sel['configs'] if k.startswith(variant + '_a') and k.endswith('_' + rg) and k in conf['configs']]
                    if not ks:
                        continue
                    net = lambda c: np.nan_to_num(c['fixed_rate']) - np.nan_to_num(c['broken_rate'])
                    best = max(ks, key=lambda k: net(sel['configs'][k]))
                    c, n2 = conf['configs'][best], (newp['configs'].get(best) if newp else None)
                    alpha = best.split('_a')[1].split('_')[0]
                    row = {'alpha': float(alpha), 'selection_net': net(sel['configs'][best]), 'heldout': {k: v for k, v in c.items() if k != 'per_pair_collision_rate'},
                           'newpairs': {k: v for k, v in n2.items() if k != 'per_pair_collision_rate'} if n2 else None}
                    key['steering_heldout'][f'{block}/{variant}/{rg}'] = row
                    fmt = lambda x: f'{net(x):+.1%} [{x["net_ci"][0]:+.1%}, {x["net_ci"][1]:+.1%}]' if x else '–'
                    md.append(f'| {variant} | {rg} | {alpha} | {row["selection_net"]:+.1%} | {c["fixed_rate"]:.1%} / {c["broken_rate"]:.1%} | '
                              f'{fmt(c)} | {fmt(n2)} | {c["l2_to_baseline"]:.3f} |\n')
    section(steering_heldout, md, 'held-out steering')

    #------------------------------------------------------------------ 11. feature patching
    def feature_patching():
        if not os.path.isdir(os.path.join(args.run, 'results', 'patch_features')):
            return
        md.append('\n## 10. SAE feature patching\n\nDuring the first half of the steps, move only k SAE features of a plan\'s update to '
                  'the donor\'s values (same start/goal, opposite outcome; the rest of the update is kept). top_diff: the k features '
                  'that differ most from the donor, per plan and step; assoc: a fixed set, the k features most associated with '
                  'success/failure; random: k random features. all: every feature; raw: the whole update (patch.py). '
                  'same: donor with the same outcome (control).\n')
        key['patch_features'] = {}
        fig, axes = plt.subplots(1, 3, figsize=(15, 3.6), sharey=True)
        for ax, block in zip(axes, SAE_BLOCKS):
            r = load(os.path.join(args.run, 'results', 'patch_features', args.dataset, block, 'patch_features.json'))
            ax.set_title(block, fontsize=9)
            if r is None:
                md.append(f'\n{block}: missing\n'); continue
            cfg = r['configs']
            key['patch_features'][block] = cfg
            md.append(f'\n**{block}**: {r["n_conditions"]} mixed conditions, window t {r["window"][0]}-{r["window"][1]}; '
                      f'top assoc features {r["assoc_features"][:8]}\n\n'
                      '| patch | fixed swap [CI] | fixed same | broken swap | broken same | follows donor (swap) |\n|---|---|---|---|---|---|\n')
            for name in sorted({k.split('/')[0] for k in cfg}, key=lambda n: (n.split('_k')[0], int(n.split('_k')[1]) if '_k' in n else 0)):
                sw, sm = cfg.get(f'{name}/swap'), cfg.get(f'{name}/same')
                md.append(f'| {name} | {sw["fixed"]:.0%} [{sw["fixed_ci"][0]:.0%}, {sw["fixed_ci"][1]:.0%}] | '
                          f'{sm["fixed"]:.0%} | {sw["broken"]:.0%} | {sm["broken"]:.0%} | {sw["follows_donor"]:.0%} |\n'
                          if sm else f'| {name} | {sw["fixed"]:.0%} [{sw["fixed_ci"][0]:.0%}, {sw["fixed_ci"][1]:.0%}] | – | {sw["broken"]:.0%} | – | {sw["follows_donor"]:.0%} |\n')
            ks = sorted({int(k.split('_k')[1].split('/')[0]) for k in cfg if '_k' in k})
            for sel_name in ['top_diff', 'assoc', 'random']:
                ax.plot(ks, [cfg[f'{sel_name}_k{k}/swap']['fixed'] for k in ks], 'o-', label=sel_name)
            ax.plot(ks, [cfg[f'top_diff_k{k}/same']['fixed'] for k in ks], 'o:', color='0.5', label='top_diff, same donor')
            ax.axhline(cfg['raw/swap']['fixed'], color='k', lw=1, label='raw update')
            ax.axhline(cfg['all/swap']['fixed'], color='k', lw=1, ls='--', label='all SAE features')
            ax.set_xscale('log', base=2); ax.set_xlabel('k features patched')
        axes[0].set_ylabel('fixed rate'); axes[0].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(os.path.join(out, 'patch_features.png'), dpi=120); plt.close(fig)
        md.append('\n![feature patching](patch_features.png)\n')
    section(feature_patching, md, 'feature patching')

    #------------------------------------------------------------------ appendix: round 1
    def appendix_round1():
        v1 = os.path.join(args.run, 'v1', 'results', 'steering', args.dataset)
        if not os.path.isdir(v1):
            return
        md.append('\n## Appendix A. Steering, round 1\n\nThe first steering round (5 variants, strengths 4-32, features taken from the '
                  'middle steps for every range, a fixed-threshold wall mask). Best net (fixed − broken) per variant and range. '
                  'Every row breaks about as many clean plans as it fixes, or more, and breakage follows plan change: this '
                  'motivated round 2. Rounds 2\'s variants that also failed (sae_masked, ablate_fail, pair_sae, pair_raw) are '
                  'in section 5 and are not run again.\n\n| block | variant | range | alpha | fixed | broken | net | L2 |\n|---|---|---|---|---|---|---|---|\n')
        for block in SAE_BLOCKS:
            r = load(os.path.join(v1, block, 'steering.json'))
            if r is None:
                continue
            cfg = r['configs']
            for variant in sorted({k.split('_a')[0] for k in cfg if k != 'baseline'}):
                for rg in ['early', 'middle', 'late']:
                    ks = [k for k in cfg if k.startswith(variant + '_a') and k.endswith('_' + rg)]
                    if not ks:
                        continue
                    net = lambda k: np.nan_to_num(cfg[k]['fixed_rate']) - np.nan_to_num(cfg[k]['broken_rate'])
                    best = max(ks, key=net); c = cfg[best]
                    md.append(f'| {block} | {variant} | {rg} | {best.split("_a")[1].split("_")[0]} | {c["fixed_rate"]:.1%} | '
                              f'{c["broken_rate"]:.1%} | {net(best):+.1%} | {c["l2_to_baseline"]:.3f} |\n')
    section(appendix_round1, md, 'appendix round 1')

    open(os.path.join(out, 'summary.md'), 'w').write(''.join(md))
    json.dump(key, open(os.path.join(out, 'summary.json'), 'w'), indent=1, default=float)
    print(''.join(md))
    print(f'[ summarize_run ] Saved {out}')


if __name__ == '__main__':
    main()
