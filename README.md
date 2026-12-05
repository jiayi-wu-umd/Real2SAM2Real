<div align="center">

# Real2SAM2Real: Generative 3D Caches as Complementary Context for Video Diffusion

<p>
  <a href="https://jiayi-wu-leo.github.io/">Jiayi Wu</a><sup>*</sup> &nbsp;·&nbsp;
  <a href="https://www.hm-cai.com/">Haoming Cai</a><sup>*</sup> &nbsp;·&nbsp;
  <a href="https://robotics.umd.edu/clark/faculty/1168/Cornelia-Ferm%C3%BCller">Cornelia Fermüller</a> &nbsp;·&nbsp;
  <a href="https://www.cs.umd.edu/people/metzler">Christopher Metzler</a> &nbsp;·&nbsp;
  <a href="https://robotics.umd.edu/clark/faculty/350/Yiannis-Aloimonos">Yiannis Aloimonos</a>
</p>

**University of Maryland, College Park** &nbsp;·&nbsp; <sup>*</sup>Equal contribution

[![Project Page](https://img.shields.io/badge/Project-Page-yellow?logo=data:image/svg%2Bxml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ5ZWxsb3ciIHN0cm9rZS13aWR0aD0iMiIgc3Ryb2tlLWxpbmVjYXA9InJvdW5kIiBzdHJva2UtbGluZWpvaW49InJvdW5kIj48Y2lyY2xlIGN4PSIxMiIgY3k9IjEyIiByPSIxMCIvPjxsaW5lIHgxPSIyIiB5MT0iMTIiIHgyPSIyMiIgeTI9IjEyIi8+PHBhdGggZD0iTTEyIDJhMTUuMyAxNS4zIDAgMCAxIDQgMTAgMTUuMyAxNS4zIDAgMCAxLTQgMTAgMTUuMyAxNS4zIDAgMCAxLTQtMTAgMTUuMyAxNS4zIDAgMCAxIDQtMTB6Ii8+PC9zdmc+)](https://jiayi-wu-leo.github.io/real2sam2real/)
[![Paper](https://img.shields.io/badge/Paper-arXiv-b31b1b?logo=arxiv&logoColor=red)](https://arxiv.org/abs/2606.00299)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-blue)](https://huggingface.co/JiayiWuLeo/Real2SAM2Real)
[![Code](https://img.shields.io/badge/Code-GitHub-181717?logo=github)](https://github.com/jiayi-wu-umd/Real2SAM2Real)

</div>

---

> **TL;DR** — Real2SAM2Real complements the priors of a video diffusion model with a coarse
> 3D foreground cache. Generative 3D lifting estimates topologically complete object and
> human meshes, including unobserved surfaces, from a single reference image. Normal maps
> rendered from this cache under a specified camera trajectory and foreground motion guide
> video synthesis, while the reference image provides the appearance. The decoupled
> conditioning supports camera control and multi-instance motion control, including
> articulated humans.

<div align="center">
<img src="assets/teaser_figure.jpg" alt="Real2SAM2Real teaser" width="100%">
</div>

This repository contains the inference code. The model weights are hosted on
[Hugging Face](https://huggingface.co/JiayiWuLeo/Real2SAM2Real).

## Installation

```bash
git clone https://github.com/jiayi-wu-umd/Real2SAM2Real.git
cd Real2SAM2Real

conda create -n real2sam2real python=3.10 -y
conda activate real2sam2real
pip install -r requirements.txt
```

If you need a specific CUDA build of PyTorch, install it first by following the
instructions on [pytorch.org](https://pytorch.org/get-started/locally/). `flash-attn` is
optional and is used automatically when it is installed.

Tested on Linux with Python 3.10 and PyTorch 2.11.

## Model weights

Download the base model and the Real2SAM2Real weights into `models/`:

```bash
hf download alibaba-pai/Wan2.2-Fun-A14B-InP --local-dir models/Wan2.2-Fun-A14B-InP
hf download JiayiWuLeo/Real2SAM2Real --local-dir models/Real2SAM2Real
```

Expected layout:

```
models/
├── Wan2.2-Fun-A14B-InP/
│   ├── high_noise_model/        config.json, diffusion_pytorch_model.safetensors
│   ├── low_noise_model/         config.json, diffusion_pytorch_model.safetensors
│   ├── Wan2.1_VAE.pth
│   ├── models_t5_umt5-xxl-enc-bf16.pth
│   └── google/umt5-xxl/
└── Real2SAM2Real/
    ├── config.json
    ├── real2sam2real_high_noise.safetensors
    └── real2sam2real_low_noise.safetensors
```

## Quick start

Give the inputs of a clip directly on the command line:

```bash
python inference.py \
    --base_model models/Wan2.2-Fun-A14B-InP \
    --weights models/Real2SAM2Real \
    --reference scene.png --normal orbit.mp4 \
    --prompt "Three classic sports cars are parked in a row ... only the camera moves." \
    --output outputs
```

This writes `outputs/orbit_generated.mp4`.

| Argument | Meaning |
|---|---|
| `--reference` | the reference image: one image of the scene. It becomes one frame of the result |
| `--normal` | the normal-map video: the surface normals of the foreground of the 3D cache, rendered under the camera trajectory and the foreground motion to generate; black where there is no foreground |
| `--prompt` | the text prompt: details that the reference image and the 3D cache do not provide, such as effects, secondary motion and a finer description of the camera motion |
| `--reference_frame` | index of the generated frame that the reference image shows (default 0, the first frame). The normal-map video must show the view of the reference image at this frame |

<details>
<summary>Options of <code>inference.py</code> (also shown by <code>python inference.py --help</code>)</summary>

| Option | Default | Meaning |
|---|---|---|
| `--reference`, `--normal`, `--prompt`, `--reference_frame` | | the inputs of one clip, see above |
| `--input` | | for [batch inference](#batch-inference): a directory of job directories; a single job directory or json file also works |
| `--output` | | directory for the results |
| `--base_model`, `--weights` | | the two model folders |
| `--seed` | 42 | seed of the initial noise; in batch inference it overrides the seeds of the `job.json` files |
| `--height`, `--width` | 720, 1280 | working resolution, multiples of 16; the model was trained at 720×1280 |
| `--steps` | 25 | denoising steps |
| `--guidance_scale` | 4.5 | classifier-free guidance on the text prompt; values up to 1 disable it |
| `--fps` | 16 | frame rate of the saved videos |
| `--expert_swap` | `auto` | `on` keeps only the expert in use (high-noise or low-noise) on the GPU, which fits 80 GB cards; `off` keeps both there; `auto` picks `on` for GPUs with less than 100 GB |
| `--save_grid` | | also save `<name>_grid.mp4`: reference image, normal-map video and result side by side |
| `--inputs_only` | | only prepare the inputs and save `<name>_grid.mp4`; needs neither the model nor a GPU |
| `--overwrite` | | redo jobs whose result already exists |

</details>

## Batch inference

To run many clips in one call, with the model loaded once, give each clip its own
directory with a `job.json` and pass the parent directory as `--input`:

```
jobs/
├── clip_a/
│   ├── job.json
│   ├── reference.png
│   └── normal.mp4
└── clip_b/
    └── ...
```

```bash
python inference.py \
    --base_model models/Wan2.2-Fun-A14B-InP \
    --weights models/Real2SAM2Real \
    --input jobs --output outputs
```

A `job.json` names the inputs of one clip, with paths relative to its directory:

```json
{
  "reference": "reference.png",
  "normal": "normal.mp4",
  "prompt": "A black dresser stands against a light gray wall ... only the camera moves.",
  "reference_frame": 0,
  "seed": 42
}
```

`reference`, `normal`, `prompt` and `reference_frame` are the inputs described under
[Quick start](#quick-start); `reference_frame` (default 0) and `seed` (default 42) are
optional. The results are named after the job directories: `clip_a_generated.mp4`,
`clip_b_generated.mp4`.

## Examples

`examples/` holds six jobs: one with a moving camera, two with a moving object, and three
with people in motion. In `human_motion_coat_twirl` the reference image is a frame from the
middle of the clip (`reference_frame`):

<div align="center">
<img src="assets/examples.jpg" alt="The six examples: reference image, normal maps and result" width="100%">
</div>

Each row shows the reference image, then three frames of the normal-map video above the
same frames of the result.

Run them as a batch:

```bash
python inference.py \
    --base_model models/Wan2.2-Fun-A14B-InP \
    --weights models/Real2SAM2Real \
    --input examples --output outputs
```

or a single one with `--input examples/camera_orbit_cars`.

## Preparing your own inputs

1. **Reference image.** One image of the scene: a photograph or a frame of a video. Any
   resolution works; 1280×720 is used as it is, other sizes are scaled to cover 1280×720
   and centre-cropped.
2. **3D cache.** Lift the foreground of the reference image to coarse 3D: one mesh per
   object from a generative image-to-3D model such as
   [SAM 3D](https://github.com/facebookresearch/sam-3d-objects), and an SMPL body per
   person, placed in one scene as seen by the camera of the reference image. The
   background is not part of the cache. Move the camera, the objects and the bodies as
   you like.
3. **Normal-map video.** Render the surface normals of the cache from the moving camera:
   81 frames (five seconds at 16 fps), black where no mesh is visible. Normals are unit
   vectors in camera space, stored as colors `(n + 1) / 2`: red is `+x` (right), green is
   `+y` (up) and blue is `+z` (toward the camera). At the reference frame the render must
   show the scene from the viewpoint of the reference image. A video with another number
   of frames is sampled evenly over its length, and other sizes are scaled to cover
   1280×720 and centre-cropped like the reference image.
4. **Prompt.** The text mainly supplies the details that the reference image and the 3D
   cache cannot provide: effects such as flames or water, secondary motion such as
   facial expressions and the dynamics of clothing, and a finer description of the camera
   motion. The examples also describe the scene. Those in which only the camera or only
   one object moves end by saying so: *"All objects and the entire environment remain
   completely stationary throughout; only the camera moves."* and *"The camera is fixed
   and does not move at all; only the manipulated object moves, while every other object
   and the background stay completely still."* Prompts are cut at 512 tokens.

The tools that build and render the 3D cache are not part of this repository.

## Acknowledgements

Real2SAM2Real is built on [Wan2.2](https://github.com/Wan-Video/Wan2.2) and its
[Wan2.2-Fun-A14B-InP](https://huggingface.co/alibaba-pai/Wan2.2-Fun-A14B-InP) variant, and
this repository includes a small part of
[VideoX-Fun](https://github.com/aigc-apps/VideoX-Fun) (see [NOTICE](NOTICE)). The training
data is constructed from [DL3DV](https://dl3dv-10k.github.io/DL3DV-10K/),
[HumanVid](https://humanvid.github.io/) and
[OpenVid-HD](https://huggingface.co/datasets/nkp37/OpenVid-1M). We thank the authors of
these projects for making their work available.

## License

The code is released under the [Apache License 2.0](LICENSE). Third-party components are
listed in [NOTICE](NOTICE). The Real2SAM2Real weights are a derivative adapter for
Wan2.2-Fun-A14B-InP and require the base model, which is distributed by its authors under
its own license. The example media contain or are derived from images and videos of
third-party sources and remain subject to the terms of those sources.

## Citation

```bibtex
@article{wu2026real2sam2real,
  title={Real2SAM2Real: Generative 3D Caches as Complementary Context for Video Diffusion},
  author={Wu, Jiayi and Cai, Haoming and Fermuller, Cornelia and Metzler, Christopher and Aloimonos, Yiannis},
  journal={arXiv preprint arXiv:2606.00299},
  year={2026}
}
```
