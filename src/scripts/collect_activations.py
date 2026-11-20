'''
Collect diffuser U-Net activations while it plans in Maze2D, written in the
webdataset layout that sdxl-unbox's SAE training reads.

Merges three sources; every block below is tagged so it can be checked:
    [SDXL-UNBOX]  copied from github.com/surkovv/sdxl-unbox @ 4152bc9
    [DIFFUSER]    copied from github.com/jannerm/diffuser (maze2d branch) @ 13b4d40
    [ADAPTED]     copied from one of the above, then changed (the change is stated)
    [NEW]         written for this project

Run from the diffuser repo root (diffuser's Parser resolves `logs/` and
`config.maze2d` relative to it):
    cd diffuser && python ../src/scripts/collect_activations.py --dataset maze2d-umaze-v1
'''
import os

# [NEW] repo root: $DIFFUSER_LENS_ROOT, or two levels above this file (src/<dir>/)
ROOT = os.environ.get('DIFFUSER_LENS_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
import json
import datetime

import numpy as np
import torch
import webdataset as wds
from tqdm import tqdm

import diffuser.datasets as datasets
import diffuser.utils as utils


# [ADAPTED] diffuser scripts/plan_maze2d.py: Parser
# changed: the fields after `config` are new; they stand in for the arguments of
# sdxl-unbox scripts/collect_latents_dataset.py:main (save_path, start_at,
# finish_at, dataset_batch_size) plus `blocks`, which is hard-coded upstream
class Parser(utils.Parser):
    dataset: str = 'maze2d-umaze-v1'
    config: str = 'config.maze2d'
    save_path: str = ROOT + '/activations'
    blocks: str = 'model.downs.2.1,model.mid_block2,model.ups.0.1,model.ups.1.1'
    start_at: int = 0
    finish_at: int = 200
    plans_per_batch: int = 50
    # [NEW] also save the plan after every denoising step (diffuser's return_diffusion)
    save_diffusion: bool = True
    # [NEW] every plan in a batch shares one start/goal, so plans in a batch differ only
    # in diffusion noise; with `pairs` (a pair_failure_rates.py json, its 'mixed' list)
    # batch b uses pair b % len(pairs), otherwise the start/goal is sampled as usual
    fixed_conditions: bool = False
    pairs: str = ''
    # [NEW] keep only steps whose timestep t is a multiple of record_every (t = 0 always
    # kept), e.g. 4 for maze2d-large's 256 steps; 1 keeps every step
    record_every: int = 1
    # [NEW] skip output.pth (the SAE pipeline only reads diff.pth); halves disk use
    diff_only: bool = False


# [SDXL-UNBOX] SDLens/hooked_sd_pipeline.py: retrieve
def retrieve(io):
    if isinstance(io, tuple):
        if len(io) == 1:
            return io[0]
        else:
            raise ValueError("A tuple should have length of 1")
    elif isinstance(io, torch.Tensor):
        return io
    else:
        raise ValueError("Input/Output must be a tensor, or 1-element tuple")


# [ADAPTED] SDLens/hooked_sd_pipeline.py: HookedDiffusionAbstractPipeline._locate_block
# changed: free function rooted at the GaussianDiffusion module instead of `self.pipe`,
# so positions read like 'model.mid_block2'
def locate_block(root, position):
    block = root
    for step in position.split('.'):
        if step.isdigit():
            step = int(step)
            block = block[step]
        else:
            block = getattr(block, step)
    return block


# [ADAPTED] SDLens/hooked_sd_pipeline.py: HookedDiffusionAbstractPipeline._register_cache_hook
# changed: diffuser calls each ResidualTemporalBlock as block(x, t), so `input` is a
# 2-tuple and retrieve(input) would raise; keep input[0] (x). Dropped the attention
# and 'noise' branches (diffuser's U-Net has neither) and with_kwargs (unused).
def register_cache_hook(root, position, cache_input, cache_output):
    block = locate_block(root, position)

    def hook(module, input, output):
        if cache_input is not None:
            if position not in cache_input:
                cache_input[position] = []
            cache_input[position].append(input[0])

        if cache_output is not None:
            if position not in cache_output:
                cache_output[position] = []
            cache_output[position].append(retrieve(output))

    return block.register_forward_hook(hook)


# [ADAPTED] SDLens/hooked_sd_pipeline.py: HookedDiffusionAbstractPipeline.run_with_cache
# changed: runs diffuser's reverse process `diffusion(cond)` instead of `self.pipe(...)`;
# dropped the hooked-scheduler cleanup. Each block is called once per denoising step,
# so stacking on dim=1 gives [batch, n_diffusion_steps, channels, horizon], the same
# step axis as upstream's [batch, steps, C, H, W].
# [ADAPTED] also forwards **kwargs to diffusion(), e.g. return_diffusion=True
def run_with_cache(diffusion, cond, positions_to_cache, save_input=False, save_output=True, **kwargs):
    cache_input, cache_output = dict() if save_input else None, dict() if save_output else None
    hooks = [
        register_cache_hook(diffusion, position, cache_input, cache_output) for position in positions_to_cache
    ]
    output = diffusion(cond, verbose=False, **kwargs)
    for hook in hooks:
        hook.remove()

    cache_dict = {}
    if save_input:
        for position, block in cache_input.items():
            cache_input[position] = torch.stack(block, dim=1)
        cache_dict['input'] = cache_input

    if save_output:
        for position, block in cache_output.items():
            cache_output[position] = torch.stack(block, dim=1)
        cache_dict['output'] = cache_output
    return output, cache_dict


# [NEW] one random start and goal per plan (the Multi2D setting from the paper)
def sample_starts_and_goals(env, n_plans):
    starts, goals = [], []
    for _ in range(n_plans):
        # [DIFFUSER] scripts/plan_maze2d.py: reset for the start, set_target for a
        # random goal (the `args.conditional` branch), goal velocity zeroed
        observation = env.reset()
        env.set_target()
        starts.append(observation)
        goals.append(np.array([*env._target, 0, 0]))
    return np.stack(starts), np.stack(goals)


# [NEW] one start and goal drawn inside the given cells, the same way d4rl samples them
# (maze_model.py: reset_to_location adds uniform(-0.1, 0.1) and N(0, 0.1) velocity to
# the start; set_target adds uniform(-0.1, 0.1) to the goal)
def sample_start_and_goal_in_cells(env, start_cell, goal_cell):
    observation = env.reset_to_location(start_cell)
    goal = np.array(goal_cell, dtype=np.float64) + env.np_random.uniform(low=-.1, high=.1, size=2)
    env.set_target(goal)
    return observation, np.array([*goal, 0, 0])

# [ADAPTED] diffuser guides/policies.py: Policy._format_conditions
# changed: dropped the einops.repeat, because each plan in the batch has its own
# start/goal instead of one condition repeated batch_size times
def format_conditions(normalizer, conditions):
    conditions = utils.apply_dict(
        normalizer.normalize,
        conditions,
        'observations',
    )
    conditions = utils.to_torch(conditions, dtype=torch.float32, device='cuda:0')
    return conditions


def main():
    # [DIFFUSER] scripts/plan_maze2d.py: setup and loading
    args = Parser().parse_args('plan')
    env = datasets.load_environment(args.dataset)
    diffusion_experiment = utils.load_diffusion(args.logbase, args.dataset, args.diffusion_loadpath, epoch=args.diffusion_epoch)
    diffusion = diffusion_experiment.ema
    dataset = diffusion_experiment.dataset
    normalizer = dataset.normalizer
    action_dim = normalizer.action_dim

    # [NEW] --blocks '' saves plans only (e.g. to add trajectories to an old collection)
    blocks_to_save = [block for block in args.blocks.split(',') if block]
    # [NEW] see `fixed_conditions` above
    pairs = json.load(open(args.pairs))['mixed'] if args.pairs else []
    assert not pairs or args.fixed_conditions, '--pairs needs --fixed_conditions'

    # [NEW] the SAE trains on diff = output - input, so the block must keep its channel
    # count (e.g. ups.N.0 takes the skip concat and halves channels; it is excluded)
    for position in blocks_to_save:
        block = locate_block(diffusion, position)
        assert not isinstance(block.residual_conv, torch.nn.Conv1d), \
            f'{position} changes channel count; output - input is undefined'

    # [NEW] denoising timestep t for each entry on the stacked step axis, in the
    # order GaussianDiffusion.p_sample_loop visits them (stacked index s runs at
    # t = T - 1 - s); `recorded` are the stacked indices kept (see record_every)
    T = diffusion.n_timesteps
    all_timesteps = np.arange(T)[::-1].copy()
    recorded = np.flatnonzero(all_timesteps % args.record_every == 0)
    timesteps = all_timesteps[recorded]
    info = {'n_diffusion_steps': int(T), 'record_every': args.record_every, 'horizon': int(diffusion.horizon)}

    # [ADAPTED] scripts/collect_latents_dataset.py: one timestamped folder,
    # one tar per block plus one for the generated outputs
    # changed: upstream names the folder str(ct), which contains a space; use strftime
    ct = datetime.datetime.now()
    save_path = os.path.join(args.save_path, args.dataset, ct.strftime('%Y-%m-%d_%H-%M-%S'))
    os.makedirs(save_path, exist_ok=True)

    writers = {
        block: wds.TarWriter(f'{save_path}/{block}.tar') for block in blocks_to_save
    }
    # [ADAPTED] upstream: writers['images']; here the outputs are plans
    writers.update({'plans': wds.TarWriter(f'{save_path}/plans.tar')})

    print(f'[ collect_activations ] Saving to {save_path}')

    # [ADAPTED] scripts/collect_latents_dataset.py: main loop over batches with the
    # batch index as seed; batches come from sampled starts/goals instead of a caption
    # dataloader, so iterate the index range directly
    for num_document in tqdm(range(args.start_at, args.finish_at)):
        # [NEW] seed env (start/goal) and torch (diffusion noise) per batch
        env.seed(num_document)
        torch.manual_seed(num_document)

        # [NEW] --fixed_conditions: one start/goal repeated across the batch
        if args.fixed_conditions:
            if pairs:
                pair = pairs[num_document % len(pairs)]
                start, goal = sample_start_and_goal_in_cells(env, pair['start_cell'], pair['goal_cell'])
            else:
                start, goal = (x[0] for x in sample_starts_and_goals(env, 1))
            starts = np.repeat(start[None], args.plans_per_batch, axis=0)
            goals = np.repeat(goal[None], args.plans_per_batch, axis=0)
        else:
            starts, goals = sample_starts_and_goals(env, args.plans_per_batch)

        # [DIFFUSER] scripts/plan_maze2d.py: cond = {0: start, horizon - 1: goal}
        cond = {
            0: starts,
            diffusion.horizon - 1: goals,
        }
        cond = format_conditions(normalizer, cond)

        sample, cache = run_with_cache(
            diffusion, cond,
            positions_to_cache=blocks_to_save,
            save_input=True,
            save_output=True,
            return_diffusion=args.save_diffusion,
        )
        # [NEW] with return_diffusion, GaussianDiffusion.p_sample_loop returns (x, chain);
        # chain is [batch, n_diffusion_steps + 1, horizon, transition], normalized, where
        # index 0 is the initial noise and index s is the plan after s denoising steps,
        # i.e. the input to the step that writes stacked activation index s
        if args.save_diffusion:
            sample, chain = sample

        # [DIFFUSER] guides/policies.py: Policy.__call__, split and unnormalize the plan
        sample = utils.to_np(sample)
        actions = normalizer.unnormalize(sample[:, :, :action_dim], 'actions')
        observations = normalizer.unnormalize(sample[:, :, action_dim:], 'observations')

        gen_args = {
            'dataset': args.dataset,
            'diffusion_epoch': diffusion_experiment.epoch,
            'seed': num_document,
            'plans_per_batch': args.plans_per_batch,
        }

        # [ADAPTED] scripts/collect_latents_dataset.py: per-block samples
        # changed: tensors moved to CPU and stored as float16 (upstream writes them as-is);
        # only the recorded steps are kept, and output.pth is skipped with --diff_only
        for block in blocks_to_save:
            output = cache['output'][block][:, recorded]
            sample_dict = {
                "__key__": f"sample_{num_document}",
                "diff.pth": (output - cache['input'][block][:, recorded]).half().cpu(),
                "gen_args.json": gen_args,
            }
            if not args.diff_only:
                sample_dict["output.pth"] = output.half().cpu()
            writers[block].write(sample_dict)

        # [ADAPTED] upstream writes the generated images; [NEW] fields: the plan, its
        # conditions and the timestep of each step, for interpreting features later
        plans_dict = {
            "__key__": f"sample_{num_document}",
            "observations.npy": observations,
            "actions.npy": actions,
            "starts.npy": starts,
            "goals.npy": goals,
            "timesteps.npy": timesteps,
            "info.json": info,
        }
        # [NEW] float16 to match the activations; entry i is the input to recorded step i,
        # so it lines up with the activations' step axis
        if args.save_diffusion:
            plans_dict["diffusion.npy"] = utils.to_np(chain[:, recorded]).astype(np.float16)
        writers['plans'].write(plans_dict)

    for block, writer in writers.items():
        writer.close()


if __name__ == '__main__':
    main()
