'''
Evaluate SAEs trained on a diffuser U-Net block in Maze2D:
    1. reconstruction on held-out plans, overall and per denoising timestep
    2. splice-in: plan with the block's update replaced by its SAE reconstruction,
       roll the plan out in Maze2D, and compare scores with the unmodified model
       (and with the block ablated, as a floor)

Tags, as in collect_activations.py:
    [SDXL-UNBOX]  copied from github.com/surkovv/sdxl-unbox @ 4152bc9
    [DIFFUSER]    copied from github.com/jannerm/diffuser (maze2d branch) @ 13b4d40
    [ADAPTED]     copied from one of the above (or from this repo), then changed
    [NEW]         written for this project

Run from the diffuser repo root:
    cd diffuser && python ../src/scripts/eval_sae.py --sae_paths <dir>,<dir>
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
from utils.hooks import reconstruct_sae_hook, ablate_block
from train_sae import explained_variance, normalized_mse
from collect_activations import locate_block, run_with_cache, sample_starts_and_goals, format_conditions

from diffuser.guides.policies import Policy
import diffuser.datasets as datasets
import diffuser.utils as utils


# [ADAPTED] diffuser scripts/plan_maze2d.py: Parser; fields after `config` are [NEW]
class Parser(utils.Parser):
    dataset: str = 'maze2d-umaze-v1'
    config: str = 'config.maze2d'
    sae_paths: str = ','.join([
        ROOT + '/sae_checkpoints/model.mid_block2_k16_hidden2048_auxk256_bs4096_lr0.0001/final',
        ROOT + '/sae_checkpoints/model.mid_block2_k16_hidden4096_auxk256_bs4096_lr0.0001/final',
    ])
    block: str = 'model.mid_block2'
    out_path: str = ROOT + '/eval'
    # held-out seeds start well past collect_activations.py's default range (0-199)
    heldout_start: int = 10000
    heldout_batches: int = 10
    plans_per_batch: int = 50
    n_episodes: int = 100
    # [NEW] as collect_activations.py --record_every: keep steps whose t is a multiple of it
    record_every: int = 1


#------------------------------ 1. reconstruction ------------------------------#

# [ADAPTED] collect_activations.py: main loop body, without the tar writers
# changed: activations stay in memory and only `diff` for one block is kept
@torch.no_grad()
def heldout_diffs(env, diffusion, normalizer, block, seeds, plans_per_batch, recorded):
    diffs = []
    for seed in tqdm(seeds, desc='held-out plans'):
        env.seed(seed)
        torch.manual_seed(seed)
        starts, goals = sample_starts_and_goals(env, plans_per_batch)
        cond = format_conditions(normalizer, {0: starts, diffusion.horizon - 1: goals})
        _, cache = run_with_cache(diffusion, cond, positions_to_cache=[block], save_input=True, save_output=True)
        # same float16 round trip as the stored training data
        diffs.append((cache['output'][block] - cache['input'][block])[:, recorded].half().cpu())
    ## [ batch x n_diffusion_steps x channels x horizon ]
    return torch.cat(diffs)


# [NEW] metrics for one SAE on [batch, steps, C, horizon] diffs
@torch.no_grad()
def reconstruction_metrics(sae, diffs, timesteps):
    # [ADAPTED] dataset_iterator.py: channels last, then flatten to tokens;
    # changed: keep the step axis in front so metrics can be split by timestep
    x = diffs.permute((1, 0, 3, 2)).float()
    n_steps, d_model = x.shape[0], x.shape[-1]

    recons_all, latents_all, per_t = [], [], []
    for s in range(n_steps):
        xs = x[s].reshape(-1, d_model).to(sae.device)
        latents = sae.encode(xs)
        # [SDXL-UNBOX] utils/hooks.py: reconstruct_sae_hook
        recons = sae.decoder(latents) + sae.pre_bias
        per_t.append({
            't': int(timesteps[s]),
            'explained_variance': explained_variance(recons, xs).item(),
            'normalized_mse': normalized_mse(recons, xs).item(),
            'l0': (latents > 0).float().sum(-1).mean().item(),
        })
        recons_all.append(recons)
        latents_all.append((latents > 0).any(0))

    xs = x.reshape(-1, d_model).to(sae.device)
    recons = torch.cat(recons_all)
    fired = torch.stack(latents_all).any(0)
    overall = {
        'n_tokens': xs.shape[0],
        'explained_variance': explained_variance(recons, xs).item(),
        'normalized_mse': normalized_mse(recons, xs).item(),
        'l0': float(np.mean([p['l0'] for p in per_t])),
        'dead_fraction': 1 - fired.float().mean().item(),
    }
    return overall, per_t


#------------------------------- 2. splice-in --------------------------------#

# [ADAPTED] diffuser scripts/plan_maze2d.py: main loop, for one episode
# changed: env and torch seeded per episode so every variant sees the same start,
# goal and diffusion noise; `hook_fn` is registered on `block` while the plan is
# sampled; per-step printing, rendering and json writing removed; returns results
def run_episode(env, diffusion, policy, seed, conditional, block, hook_fn=None):
    env.seed(seed)
    torch.manual_seed(seed)

    observation = env.reset()

    if conditional:
        env.set_target()

    ## set conditioning xy position to be the goal
    target = env._target
    cond = {
        diffusion.horizon - 1: np.array([*target, 0, 0]),
    }

    ## observations for rendering
    rollout = [observation.copy()]

    total_reward = 0
    for t in range(env.max_episode_steps):

        state = env.state_vector().copy()

        ## can replan if desired, but the open-loop plans are good enough for maze2d
        ## that we really only need to plan once
        if t == 0:
            cond[0] = observation

            handle = locate_block(diffusion, block).register_forward_hook(hook_fn) if hook_fn else None
            action, samples = policy(cond, batch_size=1)
            if handle: handle.remove()
            actions = samples.actions[0]
            sequence = samples.observations[0]

        if t < len(sequence) - 1:
            next_waypoint = sequence[t+1]
        else:
            next_waypoint = sequence[-1].copy()
            next_waypoint[2:] = 0

        ## can use actions or define a simple controller based on state predictions
        action = next_waypoint[:2] - state[:2] + (next_waypoint[2:] - state[2:])

        next_observation, reward, terminal, _ = env.step(action)
        total_reward += reward
        score = env.get_normalized_score(total_reward)

        ## update rollout observations
        rollout.append(next_observation.copy())

        if terminal:
            break

        observation = next_observation

    return {
        'score': score,
        'return': total_reward,
        'plan': sequence,
        'rollout': np.array(rollout),
    }


# [NEW] summary statistics for a list of episodes, plan distance against baseline
def summarize(episodes, baseline=None):
    scores = np.array([e['score'] for e in episodes])
    summary = {
        'score_mean': float(scores.mean() * 100),
        'score_stderr': float(scores.std() / np.sqrt(len(scores)) * 100),
        'success_rate': float(np.mean([e['return'] > 0 for e in episodes])),
    }
    if baseline is not None:
        summary['plan_l2_to_baseline'] = float(np.mean([
            np.linalg.norm(e['plan'][:, :2] - b['plan'][:, :2], axis=-1).mean()
            for e, b in zip(episodes, baseline)
        ]))
    return summary


def main():
    # [DIFFUSER] scripts/plan_maze2d.py: setup and loading
    args = Parser().parse_args('plan')
    env = datasets.load_environment(args.dataset)
    diffusion_experiment = utils.load_diffusion(args.logbase, args.dataset, args.diffusion_loadpath, epoch=args.diffusion_epoch)
    diffusion = diffusion_experiment.ema
    dataset = diffusion_experiment.dataset
    renderer = diffusion_experiment.renderer
    policy = Policy(diffusion, dataset.normalizer)

    # [NEW] everything below
    out_path = os.path.join(args.out_path, args.dataset, args.block)
    os.makedirs(out_path, exist_ok=True)
    print(f'[ eval_sae ] Saving to {out_path}')

    saes = {
        os.path.basename(os.path.dirname(p)): SparseAutoencoder.load_from_disk(p).cuda().eval()
        for p in args.sae_paths.split(',')
    }
    results = {'args': {
        'dataset': args.dataset, 'block': args.block, 'sae_paths': args.sae_paths,
        'diffusion_epoch': diffusion_experiment.epoch,
        'heldout_seeds': [args.heldout_start, args.heldout_start + args.heldout_batches],
        'n_episodes': args.n_episodes,
    }}

    ## 1. reconstruction on held-out plans
    timesteps = np.arange(diffusion.n_timesteps)[::-1].copy()
    recorded = np.flatnonzero(timesteps % args.record_every == 0)
    timesteps = timesteps[recorded]
    seeds = range(args.heldout_start, args.heldout_start + args.heldout_batches)
    diffs = heldout_diffs(env, diffusion, dataset.normalizer, args.block, seeds, args.plans_per_batch, recorded)
    results['reconstruction'] = {}
    for name, sae in saes.items():
        overall, per_t = reconstruction_metrics(sae, diffs, timesteps)
        results['reconstruction'][name] = {'overall': overall, 'per_t': per_t}
        print(f'[ eval_sae ] {name} | ' + ' | '.join(f'{k}: {v:.4f}' for k, v in overall.items()))
    del diffs

    ## 2. splice-in rollouts
    variants = {
        'baseline': None,
        'ablate_block': ablate_block,
        **{name: partial(reconstruct_sae_hook, sae) for name, sae in saes.items()},
    }
    results['splice_in'] = {}
    # Maze2D (fixed goal) and Multi2D (random goal), as in Table 1 of the paper
    for setting, conditional in [('maze2d', False), ('multi2d', True)]:
        episodes = {}
        for variant, hook_fn in variants.items():
            episodes[variant] = [
                run_episode(env, diffusion, policy, seed, conditional, args.block, hook_fn)
                for seed in tqdm(range(args.n_episodes), desc=f'{setting} | {variant}')
            ]
        baseline = episodes['baseline']
        results['splice_in'][setting] = {
            variant: summarize(eps, None if variant == 'baseline' else baseline)
            for variant, eps in episodes.items()
        }
        for variant, summary in results['splice_in'][setting].items():
            print(f'[ eval_sae ] {setting} | {variant} | ' + ' | '.join(f'{k}: {v:.3f}' for k, v in summary.items()))

        np.savez_compressed(
            os.path.join(out_path, f'{setting}_episodes.npz'),
            **{f'{variant}_plans': np.stack([e['plan'] for e in eps]) for variant, eps in episodes.items()},
            **{f'{variant}_scores': np.array([e['score'] for e in eps]) for variant, eps in episodes.items()},
        )
        # [DIFFUSER] scripts/plan_maze2d.py: renderer.composite, first 10 episodes per variant
        for variant, eps in episodes.items():
            renderer.composite(os.path.join(out_path, f'{setting}_{variant}_plans.png'),
                np.stack([e['plan'] for e in eps[:10]]), ncol=min(5, len(eps[:10])))  # [ADAPTED] ncol must divide the count

    json.dump(results, open(os.path.join(out_path, 'results.json'), 'w'), indent=2)
    print(f'[ eval_sae ] Saved results to {os.path.join(out_path, "results.json")}')


if __name__ == '__main__':
    main()
