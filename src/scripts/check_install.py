'''
Quick check that the environment, the shipped planner and the shipped SAEs work together:
plans a few maze2d-large trajectories, records each SAE block's update, and reports the
SAE's explained variance and how far plans move when the block is replaced by its SAE
reconstruction (splice-in) or skipped (ablation).

Everything here is [NEW]; it uses the same hooks as the experiments (utils/hooks.py).

Run from the diffuser repo root:
    cd diffuser && python ../src/scripts/check_install.py
'''
import os
import sys
import glob

import numpy as np
import torch

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from SAE.sae import SparseAutoencoder
from utils.hooks import RecordUpdate, reconstruct_sae_hook, ablate_block
from collect_activations import locate_block, format_conditions, sample_starts_and_goals
from functools import partial

import diffuser.datasets as datasets
import diffuser.utils as utils

ROOT = os.environ.get('DIFFUSER_LENS_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))


# [ADAPTED] diffuser scripts/plan_maze2d.py: Parser; fields after `config` are [NEW]
class Parser(utils.Parser):
    dataset: str = 'maze2d-large-v1'
    config: str = 'config.maze2d'
    n_plans: int = 8
    seed: int = 0


def main():
    args = Parser().parse_args('plan')
    # [DIFFUSER] scripts/plan_maze2d.py: setup and loading
    env = datasets.load_environment(args.dataset)
    experiment = utils.load_diffusion(args.logbase, args.dataset, args.diffusion_loadpath, epoch=args.diffusion_epoch)
    diffusion, normalizer = experiment.ema, experiment.dataset.normalizer
    print(f'[ check ] planner {args.dataset} epoch {experiment.epoch}: horizon {diffusion.horizon}, {diffusion.n_timesteps} diffusion steps')

    env.seed(args.seed)
    starts, goals = sample_starts_and_goals(env, args.n_plans)
    cond = format_conditions(normalizer, {0: starts, diffusion.horizon - 1: goals})

    def plan(block=None, hook=None):
        torch.manual_seed(args.seed)
        h = locate_block(diffusion, block).register_forward_hook(hook) if hook else None
        x = diffusion(cond, verbose=False)
        if h: h.remove()
        return normalizer.unnormalize(utils.to_np(x)[:, :, normalizer.action_dim:], 'observations')[..., :2]

    base = plan()
    saes = sorted(glob.glob(os.path.join(ROOT, 'checkpoints', 'sae', '*', 'final')))
    assert saes, f'no SAEs in {ROOT}/checkpoints/sae'
    ok = True
    for path in saes:
        block = os.path.basename(os.path.dirname(path)).split('_k')[0]
        sae = SparseAutoencoder.load_from_disk(path).cuda().eval()
        rec = RecordUpdate()
        again = plan(block, rec)
        assert np.abs(again - base).max() < 1e-4, 'planning is not deterministic under a seed'
        x = torch.stack(rec.updates, 1).permute(0, 1, 3, 2).reshape(-1, sae.pre_bias.shape[0]).float()
        with torch.no_grad():
            recon = sae.decoder(sae.encode(x)) + sae.pre_bias
        ev = float(1 - ((x - recon) ** 2).sum() / ((x - x.mean(0)) ** 2).sum())
        l2_sae = float(np.linalg.norm(plan(block, partial(reconstruct_sae_hook, sae)) - base, axis=-1).mean())
        l2_abl = float(np.linalg.norm(plan(block, ablate_block) - base, axis=-1).mean())
        print(f'[ check ] {block:18s} SAE {os.path.basename(os.path.dirname(path))} | explained variance {ev:.3f} | '
              f'plan L2 splice-in {l2_sae:.3f} vs ablate {l2_abl:.3f}')
        ok &= ev > 0.5 and l2_sae < l2_abl
    print('[ check ] OK' if ok else '[ check ] FAILED: SAE reconstructions are worse than expected')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
