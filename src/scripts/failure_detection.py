'''
Failure detection: for each denoising step, train a logistic regression on a plan's
features to predict whether the final plan fails. Feature sets, all given the same
classifier:
    sae   SAE features at one U-Net block, averaged over the plan's time positions
    raw   the block's raw update (diff), averaged over time positions
    plan  the partially denoised plan tau^k going into that step (horizon x transition)
    cond  the start and goal only (state, cell one-hots, and a one-hot of the
          (start cell, goal cell) pair); the same at every step, so it measures how much
          of the outcome the task alone decides

Failure = the final plan overlaps a wall by more than --overlap_threshold
(label_failures.py: max_wall_overlap). Metrics are on a separate held-out collection.

With --within_condition (for collections made with collect_activations.py
--fixed_conditions, where each batch repeats one start/goal), ROC-AUC is also computed
inside each batch and averaged over batches that contain both outcomes. Start and goal
are then constant within a group, so this measures only what the diffusion noise decides.

95% intervals: bootstrap over batches (conditions), --n_bootstrap resamples. For the
within-condition AUC, which is a mean over batches, the per-batch AUCs are resampled.

Everything here is [NEW]; it reads the outputs of collect_activations.py and
label_failures.py and uses SAE/sae.py ([SDXL-UNBOX]) to encode.

Run from anywhere (no diffuser imports):
    python src/scripts/failure_detection.py --train_dir <collection> --test_dir <collection> ...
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
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from SAE.sae import SparseAutoencoder
from steps import read_step_info, step_indices, default_timesteps


def batch_seed(sample):
    return int(sample['__key__'].split('_')[-1])


# per-plan features at the chosen stacked step indices, ordered by (batch seed, index)
#   sae : [n_plans, n_steps, n_dirs] (None without an SAE)   raw : [n_plans, n_steps, d_model]
@torch.no_grad()
def block_features(acts_dir, block, sae, step_indices):
    sae_feats, raw_feats, seeds = {}, {}, []
    dataset = wds.WebDataset(os.path.join(acts_dir, f'{block}.tar')).decode('torch')
    for sample in tqdm(dataset, desc=f'{block} features'):
        ## [ batch x recorded steps x channels x horizon ]
        diff = sample['diff.pth'][:, step_indices].float()
        raw_feats[batch_seed(sample)] = diff.mean(dim=-1).half()
        if sae is not None:
            ## same token layout as SAE/dataset_iterator.py: channels last, then flatten
            tokens = diff.permute((0, 1, 3, 2))
            latents = sae.encode(tokens.reshape(-1, tokens.shape[-1]).cuda())
            latents = latents.reshape(*tokens.shape[:-1], -1).mean(dim=2)
            sae_feats[batch_seed(sample)] = latents.half().cpu()
        seeds.append(batch_seed(sample))
    seeds = sorted(seeds)
    sae_x = torch.cat([sae_feats[s] for s in seeds]).numpy() if sae is not None else None
    return sae_x, torch.cat([raw_feats[s] for s in seeds]).numpy(), seeds


# partially denoised plans going into each chosen step, final observations, starts, goals
#   plan : [n_plans, n_steps, horizon * transition]
def plan_features(plans_dir, step_indices):
    chains, observations, starts, goals = {}, {}, {}, {}
    for sample in wds.WebDataset(os.path.join(plans_dir, 'plans.tar')).decode():
        seed = batch_seed(sample)
        ## [ batch x recorded steps (+1 in old collections) x horizon x transition ];
        ## entry i is the input to recorded step i
        chain = sample['diffusion.npy'][:, step_indices]
        chains[seed] = chain.reshape(*chain.shape[:2], -1)
        observations[seed] = sample['observations.npy']
        starts[seed], goals[seed] = sample['starts.npy'], sample['goals.npy']
    seeds = sorted(chains)
    cat = lambda d: np.concatenate([d[s] for s in seeds])
    return cat(chains), cat(observations), cat(starts), cat(goals), seeds


# final plans only, for collections saved without diffusion.npy
def final_observations(plans_dir):
    observations = {}
    for sample in wds.WebDataset(os.path.join(plans_dir, 'plans.tar')).decode():
        observations[batch_seed(sample)] = sample['observations.npy']
    return np.concatenate([observations[s] for s in sorted(observations)])


# start/goal features; `vocab` holds the cell and pair indices shared by train and test.
# Starts and goals are a cell plus uniform(-0.1, 0.1) (d4rl maze_model.py), so rounding
# recovers the cell. Returned as [n_plans, 1, d] to broadcast over steps.
def cond_features(starts, goals, vocab):
    start_cells = [tuple(c) for c in np.round(starts[:, :2]).astype(int)]
    goal_cells = [tuple(c) for c in np.round(goals[:, :2]).astype(int)]
    one_hot = lambda keys, index: np.eye(len(index))[[index[k] for k in keys]]
    x = np.concatenate([
        starts, goals[:, :2],
        one_hot(start_cells, vocab['cells']),
        one_hot(goal_cells, vocab['cells']),
        one_hot(list(zip(start_cells, goal_cells)), vocab['pairs']),
    ], axis=1)
    return x[:, None].astype(np.float32)


def load_split(acts_dir, plans_dir, block, sae, step_indices, threshold):
    sae_x, raw_x, act_seeds = block_features(acts_dir, block, sae, step_indices)
    plan_x, plan_obs, starts, goals, plan_seeds = plan_features(plans_dir, step_indices)
    labels = np.load(os.path.join(acts_dir, 'failure_labels.npz'))

    ## all three sources must cover the same batches, and labels are per plan in seed order
    assert act_seeds == plan_seeds, 'activations and plans cover different batches'
    assert (np.unique(labels['seed']) == np.array(act_seeds)).all(), 'labels cover different batches'
    assert (np.diff(labels['seed']) >= 0).all(), 'labels not in seed order'
    y = labels['max_wall_overlap'] > threshold

    ## plans_dir may be a regenerated copy (for old collections without diffusion.npy);
    ## check it reproduces the plans the activations came from
    if plans_dir != acts_dir:
        orig_obs = final_observations(acts_dir)
        gap = np.abs(orig_obs - plan_obs).max()
        print(f'[ failure_detection ] {plans_dir} vs {acts_dir}: max |final plan difference| = {gap:.2e}')
        assert gap < 1e-2, 'regenerated plans do not match the collected ones'

    x = {'raw': raw_x, 'plan': plan_x}
    if sae_x is not None:
        x['sae'] = sae_x
    return x, y, starts, goals, labels['seed']


def build_vocab(*start_goal_pairs):
    cells, pairs = set(), set()
    for starts, goals in start_goal_pairs:
        s = [tuple(c) for c in np.round(starts[:, :2]).astype(int)]
        g = [tuple(c) for c in np.round(goals[:, :2]).astype(int)]
        cells.update(s + g)
        pairs.update(zip(s, g))
    return {'cells': {c: i for i, c in enumerate(sorted(cells))},
            'pairs': {p: i for i, p in enumerate(sorted(pairs))}}


# mean ROC-AUC over groups (batches) that contain both outcomes
def within_group_auc(y, prob, groups):
    aucs = [roc_auc_score(y[groups == g], prob[groups == g])
            for g in np.unique(groups) if 0 < y[groups == g].mean() < 1]
    return (float(np.mean(aucs)) if aucs else float('nan')), len(aucs)


# 95% bootstrap intervals, resampling whole batches: ROC-AUC over all plans, and the mean
# of the per-batch AUCs (within-condition AUC)
def bootstrap_ci(y, prob, groups, n, within, seed=0):
    rng = np.random.RandomState(seed)
    ids = np.unique(groups)
    members = [np.flatnonzero(groups == g) for g in ids]
    vals = []
    for _ in range(n):
        i = np.concatenate([members[j] for j in rng.randint(len(ids), size=len(ids))])
        if 0 < y[i].mean() < 1:
            vals.append(roc_auc_score(y[i], prob[i]))
    out = {'roc_auc_ci': [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else [np.nan, np.nan]}
    if within:
        per = np.array([roc_auc_score(y[groups == g], prob[groups == g]) for g in ids if 0 < y[groups == g].mean() < 1])
        if len(per):
            means = per[rng.randint(len(per), size=(n, len(per)))].mean(1)
            out['within_condition_auc_ci'] = [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]
    return out


def main():
    parser = argparse.ArgumentParser()
    root = ROOT
    parser.add_argument('--train_dir', default=f'{root}/activations/maze2d-umaze-v1/2026-11-05_11-06-05')
    parser.add_argument('--train_plans_dir', default=None, help='folder with plans.tar incl. diffusion.npy; defaults to --train_dir')
    parser.add_argument('--test_dir', required=True)
    parser.add_argument('--block', default='model.mid_block2')
    parser.add_argument('--sae_path', default=f'{root}/sae_checkpoints/more_data/model.mid_block2_k16_hidden4096_auxk256_bs4096_lr0.0001/final',
                        help="'' for raw/plan/cond only (blocks without an SAE)")
    parser.add_argument('--dataset', default='maze2d-umaze-v1', help='only names the output folder')
    parser.add_argument('--timesteps', default='', help="comma-separated; '' = about 17 evenly spaced recorded steps")
    parser.add_argument('--overlap_threshold', type=float, default=0.02)
    parser.add_argument('--C', type=float, default=1.0)
    parser.add_argument('--within_condition', action='store_true')
    parser.add_argument('--tag', default='', help='suffix for the output file')
    parser.add_argument('--n_bootstrap', type=int, default=200)
    parser.add_argument('--out_path', default=f'{root}/results/failure_detection')
    args = parser.parse_args()

    ## positions on the recorded step axis (steps.py); train and test must record the same steps
    recorded, _ = read_step_info(args.train_plans_dir or args.train_dir)
    assert (read_step_info(args.test_dir)[0] == recorded).all(), 'train and test record different steps'
    timesteps = [int(t) for t in args.timesteps.split(',')] if args.timesteps else default_timesteps(recorded)
    indices = step_indices(recorded, timesteps)

    sae = SparseAutoencoder.load_from_disk(args.sae_path).cuda().eval() if args.sae_path else None
    train_x, train_y, train_s, train_g, _ = load_split(args.train_dir, args.train_plans_dir or args.train_dir, args.block, sae, indices, args.overlap_threshold)
    test_x, test_y, test_s, test_g, test_groups = load_split(args.test_dir, args.test_dir, args.block, sae, indices, args.overlap_threshold)
    vocab = build_vocab((train_s, train_g), (test_s, test_g))
    train_x['cond'] = cond_features(train_s, train_g, vocab)
    test_x['cond'] = cond_features(test_s, test_g, vocab)
    print(f'[ failure_detection ] train: {len(train_y)} plans, {train_y.mean():.2%} fail | '
          f'test: {len(test_y)} plans, {test_y.mean():.2%} fail')

    names = [n for n in ['sae', 'raw', 'plan', 'cond'] if n in train_x]
    results = {
        'args': vars(args),
        'n_train': int(len(train_y)), 'train_failure_rate': float(train_y.mean()),
        'n_test': int(len(test_y)), 'test_failure_rate': float(test_y.mean()),
        'per_step': [],
    }
    for i, t in enumerate(timesteps):
        row = {'t': t}
        for name in names:
            j = min(i, train_x[name].shape[1] - 1)
            ## balanced weights: failures are a few percent of plans
            clf = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=args.C, class_weight='balanced', max_iter=5000),
            )
            clf.fit(train_x[name][:, j].astype(np.float32), train_y)
            x = test_x[name][:, j].astype(np.float32)
            prob = clf.predict_proba(x)[:, 1]
            pred = clf.predict(x)
            row[name] = {
                'accuracy': float(accuracy_score(test_y, pred)),
                'roc_auc': float(roc_auc_score(test_y, prob)),
                'f1': float(f1_score(test_y, pred)),
            }
            if args.within_condition:
                row[name]['within_condition_auc'], row[name]['n_mixed_conditions'] = within_group_auc(test_y, prob, test_groups)
            if args.n_bootstrap:
                row[name].update(bootstrap_ci(test_y, prob, test_groups, args.n_bootstrap, args.within_condition))
        results['per_step'].append(row)
        print(f'[ failure_detection ] t={t:2d} | ' + ' | '.join(
            f'{name}: auc {row[name]["roc_auc"]:.3f} f1 {row[name]["f1"]:.3f}'
            + (f' within {row[name]["within_condition_auc"]:.3f}' if args.within_condition else '')
            for name in names))

    out_dir = os.path.join(args.out_path, args.dataset)
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f'{args.block}{args.tag}.json')
    json.dump(results, open(out, 'w'), indent=2)
    print(f'[ failure_detection ] Saved {out}')


if __name__ == '__main__':
    main()
