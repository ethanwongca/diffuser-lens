'''
Detect and restart: use the early failure detector to abandon a plan partway through
denoising and start again with new noise, and measure collisions against compute.

The test collection is a --fixed_conditions collection: each batch repeats one start/goal,
so its plans are independent candidates for that condition (different noise only). A
plan's activations up to step t do not depend on later steps, so stopping at t and
restarting is simulated exactly from the full plans: candidate i of a condition is tried
i-th. Policies, each with at most --max_tries candidates per condition (the last is always
accepted):
    detector   at step t, restart if the detector's failure probability > threshold
               (cost of a rejected try: the T - t steps run so far)
    random     restart with the same probability as the detector, regardless of the plan
               (the control: does the detector pick the right plans to drop?)
    final      check the finished plan for a wall hit and restart if it has one (full
               cost per try; Maze2D's walls are known, so this is the practical upper bound)
Detectors are the logistic regressions of failure_detection.py (same features, same
classifier), trained on --train_dir at each decision step, on SAE features, raw
activations, or the partially denoised plan.

Everything here is [NEW]; it reuses failure_detection.py's feature loading.

Run from anywhere (no diffuser imports):
    python src/scripts/restart.py --train_dir <collection> --test_dir <fixed-condition collection> ...
'''
import os
import sys
import json
import argparse

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from SAE.sae import SparseAutoencoder
from failure_detection import load_split
from steps import read_step_info, step_indices


# one condition's candidates in try order -> (failed, cost in units of T)
def run_policy(reject, fail, frac_to_decide):
    for i in range(len(fail)):
        if i == len(fail) - 1 or not reject[i]:
            return fail[i], i * frac_to_decide + 1.
    raise AssertionError


def simulate(prob, fail, groups, threshold, frac_to_decide, max_tries, rng):
    out = {'detector': [], 'random': [], 'final': []}
    reject_rate = []
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)[:max_tries]
        p, f = prob[idx], fail[idx]
        reject = p > threshold
        reject_rate.append(reject[:-1].mean() if len(idx) > 1 else 0.)
        out['detector'].append(run_policy(reject, f, frac_to_decide))
    q = float(np.mean(reject_rate))
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)[:max_tries]
        f = fail[idx]
        out['random'].append(run_policy(rng.rand(len(idx)) < q, f, frac_to_decide))
        out['final'].append(run_policy(f, f, 1.))
    return {k: {'failure_rate': float(np.mean([v[0] for v in vals])), 'cost': float(np.mean([v[1] for v in vals]))}
            for k, vals in out.items()} | {'reject_rate': q}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_dir', required=True)
    parser.add_argument('--test_dir', required=True, help='--fixed_conditions collection with failure_labels.npz')
    parser.add_argument('--block', default='model.mid_block2')
    parser.add_argument('--sae_path', default='')
    parser.add_argument('--dataset', default='maze2d-large-v1')
    parser.add_argument('--fractions', default='0.875,0.75,0.5', help='decision steps as fractions of T (snapped to recorded steps)')
    parser.add_argument('--max_tries', type=int, default=4)
    parser.add_argument('--overlap_threshold', type=float, default=0.05)
    parser.add_argument('--C', type=float, default=1.0)
    parser.add_argument('--tag', default='')
    parser.add_argument('--out_path', required=True)
    args = parser.parse_args()

    recorded, T = read_step_info(args.train_dir)
    assert (read_step_info(args.test_dir)[0] == recorded).all(), 'train and test record different steps'
    timesteps = sorted({int(recorded[np.abs(recorded - round(f * T)).argmin()]) for f in map(float, args.fractions.split(','))}, reverse=True)
    indices = step_indices(recorded, timesteps)
    sae = SparseAutoencoder.load_from_disk(args.sae_path).cuda().eval() if args.sae_path else None
    train_x, train_y, *_ = load_split(args.train_dir, args.train_dir, args.block, sae, indices, args.overlap_threshold)
    test_x, test_y, _, _, groups = load_split(args.test_dir, args.test_dir, args.block, sae, indices, args.overlap_threshold)
    n_cond = len(np.unique(groups))
    print(f'[ restart ] train {len(train_y)} plans ({train_y.mean():.1%} fail) | test {n_cond} conditions, '
          f'{len(test_y)} plans ({test_y.mean():.1%} fail), {args.max_tries} tries each')

    rng = np.random.RandomState(0)
    first = np.array([np.flatnonzero(groups == g)[0] for g in np.unique(groups)])
    results = {'args': vars(args), 'T': T, 'n_conditions': n_cond, 'single_try_failure_rate': float(test_y[first].mean()),
               'per_step': []}
    ## final-plan check with a budget of 1..max_tries tries (cost T per try)
    results['final_by_tries'] = [simulate(np.zeros(len(test_y)), test_y, groups, 1., 1., m, rng)['final'] | {'tries': m}
                                 for m in range(1, args.max_tries + 1)]
    for i, t in enumerate(timesteps):
        frac = (T - t) / T  # share of the T steps run before deciding at t
        row = {'t': t, 'fraction_of_steps_to_decide': frac, 'curves': {}}
        for name in [n for n in ['sae', 'raw', 'plan'] if n in train_x]:
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=args.C, class_weight='balanced', max_iter=5000))
            clf.fit(train_x[name][:, i].astype(np.float32), train_y)
            prob = clf.predict_proba(test_x[name][:, i].astype(np.float32))[:, 1]
            ## thresholds: quantiles of the test probabilities, from rejecting almost all to none
            curve = [{'threshold': float(th), **simulate(prob, test_y, groups, th, frac, args.max_tries, rng)}
                     for th in np.quantile(prob, np.linspace(0.05, 1.0, 20))]
            row['curves'][name] = curve
            best = min(curve, key=lambda c: c['detector']['failure_rate'] + 1e-3 * c['detector']['cost'])
            print(f'[ restart ] t={t:3d} ({frac:.0%} of steps) {name:4s} | best: fail {best["detector"]["failure_rate"]:.3f} '
                  f'at cost {best["detector"]["cost"]:.2f}T (random at same reject rate: {best["random"]["failure_rate"]:.3f} '
                  f'at {best["random"]["cost"]:.2f}T) | final-check: {best["final"]["failure_rate"]:.3f} at {best["final"]["cost"]:.2f}T')
        results['per_step'].append(row)

    os.makedirs(os.path.join(args.out_path, args.dataset), exist_ok=True)
    out = os.path.join(args.out_path, args.dataset, f'{args.block}{args.tag}.json')
    json.dump(results, open(out, 'w'), indent=1)
    print(f'[ restart ] single try: fail {results["single_try_failure_rate"]:.3f} at 1T | Saved {out}')


if __name__ == '__main__':
    main()
