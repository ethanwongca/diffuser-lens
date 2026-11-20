# Third-party code and notices

diffuser-lens copies and adapts code from the projects below. Every copied or adapted
block in `src/` is tagged at the point of use (`[DIFFUSER]`, `[SDXL-UNBOX]`, `[D4RL]`,
`[ADAPTED]`; see the README), with the upstream file and commit.

| Project | Used for | License |
|---|---|---|
| [jannerm/diffuser](https://github.com/jannerm/diffuser) (`maze2d` branch, commit 13b4d40) | the planner; planning, loading and rollout code in `src/scripts/` | MIT (below) |
| [surkovv/sdxl-unbox](https://github.com/surkovv/sdxl-unbox) (commit 4152bc9) | `src/SAE/` (SAE model, data loader, training loop), `src/utils/hooks.py`, the caching hooks in `collect_activations.py` (from its `SDLens/`) | MIT (below) |
| [openai/sparse_autoencoder](https://github.com/openai/sparse_autoencoder) | the TopK SAE and training loop that sdxl-unbox's `SAE/sae.py` and `scripts/train_sae.py` adapt | MIT ([LICENSE](https://github.com/openai/sparse_autoencoder/blob/main/LICENSE)) |
| [lucidrains/denoising-diffusion-pytorch](https://github.com/lucidrains/denoising-diffusion-pytorch) | the diffusion model that diffuser's implementation is based on (not copied here; credited in diffuser's license) | MIT |
| [Farama-Foundation/D4RL](https://github.com/Farama-Foundation/D4RL) (commit f2a05c0) | Maze2D environments and datasets (installed, not copied); wall geometry constants read from `pointmaze/maze_model.py` (`[D4RL]` tags) | Apache-2.0 |

diffuser itself is fetched by `setup/install.sh` and patched with `setup/diffuser_py311.patch`;
it is not redistributed here. `checkpoints/planner/` holds a planner trained with
diffuser's code and default maze2d-large configuration.

---

## diffuser

```
MIT License

Copyright (c) 2020 Phil Wang
Copyright (c) 2022 Michael Janner and Yilun Du

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## sdxl-unbox

```
MIT License

Copyright (c) 2024 Viacheslav Surkov

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
