'''
Hooks for intervening on diffuser's U-Net with a trained SAE.

Ported from sdxl-unbox utils/hooks.py (github.com/surkovv/sdxl-unbox @ 4152bc9).
Tags: [SDXL-UNBOX] copied as-is, [ADAPTED] copied then changed, [NEW] written here.

Changes common to every [ADAPTED] hook below:
  - SDXL activations are [B, C, H, W]; diffuser's are [B, C, horizon], so
    permute((0, 2, 3, 1)) -> permute((0, 2, 1)) and back with the same permute.
  - SDXL blocks return a 1-tuple; diffuser's ResidualTemporalBlock returns a tensor,
    so output[0] -> output and the hooks return a tensor. `input` is still a tuple,
    (x, t), so input[0] is unchanged.
  - Only the "turbo" variants are ported. The "base" variants split the batch into
    uncond/cond halves for classifier-free guidance, which diffuser's maze2d does not use.

Use with register_forward_hook, e.g.
    from functools import partial
    block = diffusion.model.mid_block2
    handle = block.register_forward_hook(partial(add_feature, sae, 123, 5.0))
'''
import math
import torch

# [SDXL-UNBOX] TimedHook: applies hook_fn only at the given call indices. A block is
# called once per denoising step, so with total_steps = n_diffusion_steps the index
# counts steps from the noisiest (t = T-1) to the cleanest (t = 0).
class TimedHook:
    def __init__(self, hook_fn, total_steps, apply_at_steps=None):
        self.hook_fn = hook_fn
        self.total_steps = total_steps
        self.apply_at_steps = apply_at_steps
        self.current_step = 0

    def identity(self, module, input, output):
        return output

    def __call__(self, module, input, output):
        if self.apply_at_steps is not None:
            if self.current_step in self.apply_at_steps:
                self.__increment()
                return self.hook_fn(module, input, output)
            else:
                self.__increment()
                return self.identity(module, input, output)

        return self.identity(module, input, output)

    def __increment(self):
        if self.current_step < self.total_steps:
            self.current_step += 1
        else:
            self.current_step = 0


# [ADAPTED] add_feature: add `value` x feature direction at every horizon position
@torch.no_grad()
def add_feature(sae, feature_idx, value, module, input, output):
    diff = (output - input[0]).permute((0, 2, 1)).to(sae.device)
    activated = sae.encode(diff)
    mask = torch.zeros_like(activated, device=diff.device)
    mask[..., feature_idx] = value
    to_add = mask @ sae.decoder.weight.T
    return output + to_add.permute(0, 2, 1).to(output.device)


# [ADAPTED] add_feature_on_area_turbo: add the feature with a per-position strength.
# activation_map is [horizon] (one value per position at this block's resolution) or
# [batch, horizon]. Upstream checks len(activation_map) == 2 for an [H, W] map;
# [ADAPTED] the 1-D equivalent is activation_map.dim() == 1.
@torch.no_grad()
def add_feature_on_area(sae, feature_idx, activation_map, module, input, output):
    diff = (output - input[0]).permute((0, 2, 1)).to(sae.device)
    activated = sae.encode(diff)
    mask = torch.zeros_like(activated, device=diff.device)
    if activation_map.dim() == 1:
        activation_map = activation_map.unsqueeze(0)
    mask[..., feature_idx] = activation_map.to(mask.device)
    to_add = mask @ sae.decoder.weight.T
    return output + to_add.permute(0, 2, 1).to(output.device)


# [ADAPTED] add_feature_on_area_turbo, with the per-position map computed at each call:
# `value` wherever `mask_feature_idx` fires above `threshold` in this block's update,
# 0 elsewhere (steering only where e.g. a wall feature marks a likely collision)
@torch.no_grad()
def add_feature_where_active(sae, feature_idx, value, mask_feature_idx, threshold, module, input, output):
    diff = (output - input[0]).permute((0, 2, 1)).to(sae.device)
    activated = sae.encode(diff)
    mask = torch.zeros_like(activated, device=diff.device)
    ## [ batch x horizon ]
    activation_map = (activated[..., mask_feature_idx] > threshold).float() * value
    mask[..., feature_idx] = activation_map
    to_add = mask @ sae.decoder.weight.T
    return output + to_add.permute(0, 2, 1).to(output.device)


# [NEW] add a fixed vector (d_model) at every position, e.g. a direction computed from
# raw activations; the non-SAE counterpart of add_feature
@torch.no_grad()
def add_direction(direction, value, module, input, output):
    return output + value * direction.to(output.device, output.dtype)[None, :, None]


# [ADAPTED] replace_with_feature_turbo: drop the block's update and write only
# `value` x feature direction in its place
@torch.no_grad()
def replace_with_feature(sae, feature_idx, value, module, input, output):
    diff = (output - input[0]).permute((0, 2, 1)).to(sae.device)
    activated = sae.encode(diff)
    mask = torch.zeros_like(activated, device=diff.device)
    mask[..., feature_idx] = value
    to_add = mask @ sae.decoder.weight.T
    return input[0] + to_add.permute(0, 2, 1).to(output.device)


# [ADAPTED] reconstruct_sae_hook: replace the block's update with its SAE
# reconstruction (the splice-in test for faithfulness)
@torch.no_grad()
def reconstruct_sae_hook(sae, module, input, output):
    diff = (output - input[0]).permute((0, 2, 1)).to(sae.device)
    activated = sae.encode(diff)
    reconstructed = sae.decoder(activated) + sae.pre_bias
    return input[0] + reconstructed.permute(0, 2, 1).to(output.device)


# [ADAPTED] ablate_block: skip the block's update. Upstream returns the input tuple;
# diffuser's input is (x, t), so return x.
@torch.no_grad()
def ablate_block(module, input, output):
    return input[0]


# [ADAPTED] add_feature_where_active, with the mask as the top `frac` of positions by the
# mask feature's activation in each plan (where it fires at all) instead of a fixed
# threshold: a fixed threshold was almost never crossed on maze2d-large, so the variant
# steered nothing. Every plan gets ceil(frac x horizon) steered positions at most.
@torch.no_grad()
def add_feature_topk_positions(sae, feature_idx, value, mask_feature_idx, frac, module, input, output):
    diff = (output - input[0]).permute((0, 2, 1)).to(sae.device)
    activated = sae.encode(diff)
    ## [ batch x horizon ]
    mask_acts = activated[..., mask_feature_idx]
    k = max(1, int(math.ceil(frac * mask_acts.shape[1])))
    top = torch.zeros_like(mask_acts).scatter_(1, mask_acts.topk(k, dim=1).indices, 1.)
    activation_map = top * (mask_acts > 0).float() * value
    mask = torch.zeros_like(activated, device=diff.device)
    mask[..., feature_idx] = activation_map
    to_add = mask @ sae.decoder.weight.T
    return output + to_add.permute(0, 2, 1).to(output.device)


# [NEW] ablate SAE features where they fire: subtract each feature's own contribution
# (activation x decoder column) from the block's update, leaving everything else,
# including the SAE's reconstruction error, untouched. `scale` = 1 removes them fully.
@torch.no_grad()
def ablate_features(sae, feature_idxs, scale, module, input, output):
    diff = (output - input[0]).permute((0, 2, 1)).to(sae.device)
    activated = sae.encode(diff)
    idx = torch.as_tensor(feature_idxs, device=activated.device)
    to_sub = activated[..., idx] @ sae.decoder.weight[:, idx].T
    return output - scale * to_sub.permute(0, 2, 1).to(output.device)


# [NEW] records the block's update (output - input) at every call, i.e. every denoising
# step, in call order (index s runs at t = T - 1 - s)
class RecordUpdate:
    def __init__(self):
        self.updates = []

    @torch.no_grad()
    def __call__(self, module, input, output):
        self.updates.append((output - input[0]).detach().clone())
        return output


# [NEW] activation patching: at the given call indices, replace each plan's update with
# the recorded update of its donor plan (donor_updates[s][donor[i]]), keeping the plan's
# own input. Other steps are left unchanged.
class PatchUpdate:
    def __init__(self, donor_updates, donor, apply_at_steps):
        self.donor_updates, self.donor, self.apply_at_steps = donor_updates, donor, apply_at_steps
        self.current_step = 0

    @torch.no_grad()
    def __call__(self, module, input, output):
        s = self.current_step
        self.current_step += 1
        if s not in self.apply_at_steps:
            return output
        return input[0] + self.donor_updates[s][self.donor].to(output.device, output.dtype)


# [NEW] SAE feature patching: at the given call indices, move the selected SAE features
# of each plan's update to the donor's values (donor update recorded, encoded live),
# keeping everything else, including the plan's own SAE reconstruction error:
#   update += decoder @ (mask * (z_donor - z_own))
# select: 'top_diff' = per plan and step, the k features whose activations differ most
# from the donor's (summed over positions); 'fixed' = the given feature indices;
# k = None moves every feature (the update becomes donor reconstruction + own error).
class FeaturePatch:
    def __init__(self, sae, donor_updates, donor, apply_at_steps, k=None, select='top_diff', feature_idxs=None):
        self.sae, self.donor_updates, self.donor = sae, donor_updates, donor
        self.apply_at_steps, self.k, self.select = apply_at_steps, k, select
        self.feature_idxs = None if feature_idxs is None else torch.as_tensor(feature_idxs, device=sae.device)
        self.current_step = 0

    @torch.no_grad()
    def __call__(self, module, input, output):
        s = self.current_step
        self.current_step += 1
        if s not in self.apply_at_steps:
            return output
        own = (output - input[0]).permute((0, 2, 1)).to(self.sae.device)
        donor = self.donor_updates[s][self.donor].permute((0, 2, 1)).to(self.sae.device)
        delta = self.sae.encode(donor) - self.sae.encode(own)  # [ batch x horizon x n_dirs ]
        if self.k is not None:
            mask = torch.zeros(delta.shape[0], delta.shape[-1], device=delta.device)
            if self.select == 'top_diff':
                mask.scatter_(1, delta.abs().sum(1).topk(self.k, dim=1).indices, 1.)
            else:
                mask[:, self.feature_idxs[:self.k]] = 1.
            delta = delta * mask[:, None, :]
        to_add = delta @ self.sae.decoder.weight.T
        return output + to_add.permute(0, 2, 1).to(output.device, output.dtype)
