# [SDXL-UNBOX] copy of SAE/sae_utils.py from github.com/surkovv/sdxl-unbox @ 4152bc9
# with one [ADAPTED] line, marked below
import torch
from dataclasses import dataclass, field
import os

@dataclass
class SAETrainingConfig:
    d_model: int
    n_dirs: int
    k: int
    block_name: str
    bs: int
    save_path_base: str
    auxk: int = 256
    lr: float = 1e-4
    eps: float = 6.25e-10
    dead_toks_threshold: int = 10_000_000
    auxk_coef: float = 1/32
    # [ADAPTED] optional training seed; when set it is appended to the name and save path
    seed: int = None

    @property
    def sae_name(self):
        return f'{self.block_name}_k{self.k}_hidden{self.n_dirs}_auxk{self.auxk}_bs{self.bs}_lr{self.lr}' + (f'_seed{self.seed}' if self.seed is not None else '')

    @property
    def save_path(self):
        # [ADAPTED] upstream reads the bare name `save_path_base`, which is undefined here
        # and raises NameError at the first checkpoint save; use the field instead
        return os.path.join(self.save_path_base, self.sae_name)  # [ADAPTED] via sae_name, which carries the seed


@dataclass
class Config:
    saes: list[SAETrainingConfig]
    paths_to_latents: list[str]
    log_interval: int
    save_interval: int
    bs: int
    block_name: str
    wandb_project: str = 'sdxl_sae_train'
    wandb_name: str = 'multiple_sae'
    num_in_buffer: int = 50  # [ADAPTED] upstream hard-codes ActivationsDataloader's default (50)

    def __init__(self, cfg_json):
        # [ADAPTED] also passes the optional top-level 'seed' to every SAE
        self.saes = [SAETrainingConfig(**sae_cfg, block_name=cfg_json['block_name'], bs=cfg_json['bs'], save_path_base=cfg_json['save_path_base'],
                                       seed=cfg_json.get('seed'))
                    for sae_cfg in cfg_json['sae_configs']]

        self.save_path_base = cfg_json['save_path_base']
        self.paths_to_latents = cfg_json['paths_to_latents']
        self.log_interval = cfg_json['log_interval']
        self.save_interval = cfg_json['save_interval']
        self.bs = cfg_json['bs']
        self.block_name = cfg_json['block_name']
        # [ADAPTED] optional: samples held in the shuffle buffer. maze2d-large's d_model-256
        # blocks run out of GPU memory at upstream's 50 (the buffer plus its shuffled copy)
        self.num_in_buffer = cfg_json.get('num_in_buffer', 50)
        self.seed = cfg_json.get('seed')
