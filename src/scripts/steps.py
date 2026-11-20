'''
[NEW] Denoising-step bookkeeping shared by failure_detection.py, feature_properties.py
and steer.py, so they work for any number of diffusion steps and for collections that
record only every k-th step (collect_activations.py --record_every).
'''
import os

import numpy as np
import webdataset as wds


# early / middle / late thirds of the diffusion timesteps t (t = T - 1 is the first,
# noisiest step). For T = 64: early 63-43, middle 42-22, late 21-0.
def step_ranges(T):
    lo_mid, lo_early = int(np.ceil(T / 3)), int(np.ceil(2 * T / 3))
    return {'early': (T - 1, lo_early), 'middle': (lo_early - 1, lo_mid), 'late': (lo_mid - 1, 0)}


# timesteps recorded in a collection (order of the activations' step axis) and T.
# Collections made before info.json existed recorded every step, so T = their length.
def read_step_info(collection_dir):
    sample = next(iter(wds.WebDataset(os.path.join(collection_dir, 'plans.tar')).decode()))
    timesteps = np.asarray(sample['timesteps.npy'])
    T = sample['info.json']['n_diffusion_steps'] if 'info.json' in sample else len(timesteps)
    return timesteps, int(T)


# positions on the step axis of the requested timesteps
def step_indices(timesteps, wanted):
    where = {int(t): i for i, t in enumerate(timesteps)}
    missing = [t for t in wanted if t not in where]
    assert not missing, f'timesteps {missing} not recorded; recorded: {timesteps.tolist()}'
    return [where[t] for t in wanted]


# about n evenly spaced recorded timesteps, always including the first and last
def default_timesteps(timesteps, n=17):
    idx = np.unique(np.linspace(0, len(timesteps) - 1, n).round().astype(int))
    return [int(timesteps[i]) for i in idx]
