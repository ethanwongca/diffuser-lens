'''
[NEW] Failure rate for each (start cell, goal cell) pair in a collection, from
plans.tar (collect_activations.py) and failure_labels.npz (label_failures.py).

Starts and goals are a maze cell plus uniform(-0.1, 0.1) noise (d4rl maze_model.py:
reset_model / set_target), so rounding recovers the cell.

Writes pair_failure_rates.json next to the labels, and prints the pairs whose plans
sometimes fail and sometimes don't: the ones where the outcome depends on the
diffusion noise rather than on the task alone.

    python src/scripts/pair_failure_rates.py --plans_dir <collection>
'''
import os
import json
import argparse
from collections import defaultdict

import numpy as np
import webdataset as wds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plans_dir', required=True)
    parser.add_argument('--overlap_threshold', type=float, default=0.02)
    parser.add_argument('--mixed_low', type=float, default=0.1)
    parser.add_argument('--mixed_high', type=float, default=0.9)
    parser.add_argument('--min_plans', type=int, default=20, help='pairs with fewer plans are not counted as mixed')
    parser.add_argument('--max_mixed', type=int, default=0, help='0 = all; otherwise keep the N mixed pairs with rate closest to 50%%')
    args = parser.parse_args()

    starts, goals = {}, {}
    for sample in wds.WebDataset(os.path.join(args.plans_dir, 'plans.tar')).decode():
        seed = int(sample['__key__'].split('_')[-1])
        starts[seed], goals[seed] = sample['starts.npy'], sample['goals.npy']
    seeds = sorted(starts)
    starts = np.concatenate([starts[s] for s in seeds])
    goals = np.concatenate([goals[s] for s in seeds])

    labels = np.load(os.path.join(args.plans_dir, 'failure_labels.npz'))
    assert (np.unique(labels['seed']) == np.array(seeds)).all() and (np.diff(labels['seed']) >= 0).all()
    fail = labels['max_wall_overlap'] > args.overlap_threshold

    start_cells = np.round(starts[:, :2]).astype(int)
    goal_cells = np.round(goals[:, :2]).astype(int)
    counts = defaultdict(lambda: [0, 0])
    for s, g, f in zip(map(tuple, start_cells), map(tuple, goal_cells), fail):
        counts[(s, g)][0] += 1
        counts[(s, g)][1] += int(f)

    rows = sorted(
        ({'start_cell': list(map(int, s)), 'goal_cell': list(map(int, g)), 'n': n, 'n_fail': k, 'failure_rate': k / n}
         for (s, g), (n, k) in counts.items()),
        key=lambda r: -r['failure_rate'])

    print(f'{len(fail)} plans, {fail.mean():.2%} fail, {len(rows)} (start cell, goal cell) pairs')
    print(f'{"start":>8} {"goal":>8} {"n":>5} {"fail":>5} {"rate":>6}')
    for r in rows:
        if r['n_fail'] > 0:
            print(f'{str(tuple(r["start_cell"])):>8} {str(tuple(r["goal_cell"])):>8} {r["n"]:5d} {r["n_fail"]:5d} {r["failure_rate"]:6.1%}')
    n_never = sum(r['n_fail'] == 0 for r in rows)
    print(f'... {n_never} pairs never fail')

    mixed = [r for r in rows if args.mixed_low <= r['failure_rate'] <= args.mixed_high and r['n'] >= args.min_plans]
    # [NEW] --max_mixed: big mazes have thousands of pairs; keep the most uncertain ones
    if args.max_mixed:
        mixed = sorted(mixed, key=lambda r: (abs(r['failure_rate'] - 0.5), -r['n']))[:args.max_mixed]
    print(f'mixed pairs ({args.mixed_low:.0%}-{args.mixed_high:.0%} failure, >= {args.min_plans} plans): {len(mixed)}, '
          f'covering {sum(r["n_fail"] for r in mixed)} of {fail.sum()} failures')

    out = os.path.join(args.plans_dir, 'pair_failure_rates.json')
    json.dump({'pairs': rows, 'mixed': mixed, 'args': vars(args)}, open(out, 'w'), indent=2)
    print(f'saved {out}')


if __name__ == '__main__':
    main()
