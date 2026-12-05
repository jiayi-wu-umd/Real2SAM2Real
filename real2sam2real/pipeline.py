"""The Real2SAM2Real model: loading, expert routing and sampling.

Each of the two experts of Wan2.2-Fun-A14B-InP (high noise, low noise) is the
base expert plus the LoRA and the geometry patch embedding of the Real2SAM2Real
weights. Next to the noisy video latents the model receives the mask of the
reference frame (4 channels) and the latents of a video that holds the
reference image at its frame (16), concatenated channel-wise, and the latents
of the normal-map video (16), added to the video tokens through the geometry
patch embedding.
"""

import gc
import inspect
import json
import math
import os
import time
import warnings
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.image_processor import VaeImageProcessor
from diffusers.utils.torch_utils import randn_tensor
from omegaconf import OmegaConf
from peft import LoraConfig, inject_adapter_in_model, set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoTokenizer

from videox_fun.models import AutoencoderKLWan, WanT5EncoderModel
from videox_fun.utils.utils import filter_kwargs

from .conditioning import Conditioning
from .transformer import GEOMETRY_LAYER, Real2Sam2RealTransformer3DModel

BASE_MODEL_ID = "alibaba-pai/Wan2.2-Fun-A14B-InP"
DEFAULT_CONFIG = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "wan2.2_fun_a14b_inp.yaml"
)

HIGH_NOISE_WEIGHTS = "real2sam2real_high_noise.safetensors"
LOW_NOISE_WEIGHTS = "real2sam2real_low_noise.safetensors"
WEIGHTS_CONFIG = "config.json"
WEIGHTS_CONFIG_KEYS = ("boundary", "lora_rank", "lora_alpha", "lora_target_modules", "negative_prompt")

MAX_PROMPT_TOKENS = 512
NUM_TRAIN_TIMESTEPS = 1000
EXPERT_SWAP_BELOW_GB = 100


class ModelFilesError(FileNotFoundError):
    """A model folder is missing files; the message lists what is expected."""


def _log(message: str) -> None:
    print(f"[Real2SAM2Real] {message}", flush=True)


# Copied from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion.retrieve_timesteps
def retrieve_timesteps(
    scheduler,
    num_inference_steps: Optional[int] = None,
    device: Optional[Union[str, torch.device]] = None,
    timesteps: Optional[List[int]] = None,
    sigmas: Optional[List[float]] = None,
    **kwargs,
):
    """
    Calls the scheduler's `set_timesteps` method and retrieves timesteps from the scheduler after the call. Handles
    custom timesteps. Any kwargs will be supplied to `scheduler.set_timesteps`.

    Args:
        scheduler (`SchedulerMixin`):
            The scheduler to get timesteps from.
        num_inference_steps (`int`):
            The number of diffusion steps used when generating samples with a pre-trained model. If used, `timesteps`
            must be `None`.
        device (`str` or `torch.device`, *optional*):
            The device to which the timesteps should be moved to. If `None`, the timesteps are not moved.
        timesteps (`List[int]`, *optional*):
            Custom timesteps used to override the timestep spacing strategy of the scheduler. If `timesteps` is passed,
            `num_inference_steps` and `sigmas` must be `None`.
        sigmas (`List[float]`, *optional*):
            Custom sigmas used to override the timestep spacing strategy of the scheduler. If `sigmas` is passed,
            `num_inference_steps` and `timesteps` must be `None`.

    Returns:
        `Tuple[torch.Tensor, int]`: A tuple where the first element is the timestep schedule from the scheduler and the
        second element is the number of inference steps.
    """
    if timesteps is not None and sigmas is not None:
        raise ValueError("Only one of `timesteps` or `sigmas` can be passed. Please choose one to set custom values")
    if timesteps is not None:
        accepts_timesteps = "timesteps" in set(inspect.signature(scheduler.set_timesteps).parameters.keys())
        if not accepts_timesteps:
            raise ValueError(
                f"The current scheduler class {scheduler.__class__}'s `set_timesteps` does not support custom"
                f" timestep schedules. Please check whether you are using the correct scheduler."
            )
        scheduler.set_timesteps(timesteps=timesteps, device=device, **kwargs)
        timesteps = scheduler.timesteps
        num_inference_steps = len(timesteps)
    elif sigmas is not None:
        accept_sigmas = "sigmas" in set(inspect.signature(scheduler.set_timesteps).parameters.keys())
        if not accept_sigmas:
            raise ValueError(
                f"The current scheduler class {scheduler.__class__}'s `set_timesteps` does not support custom"
                f" sigmas schedules. Please check whether you are using the correct scheduler."
            )
        scheduler.set_timesteps(sigmas=sigmas, device=device, **kwargs)
        timesteps = scheduler.timesteps
        num_inference_steps = len(timesteps)
    else:
        scheduler.set_timesteps(num_inference_steps, device=device, **kwargs)
        timesteps = scheduler.timesteps
    return timesteps, num_inference_steps


def mask_channels(given: torch.Tensor, latent_frames: int, latent_height: int, latent_width: int) -> torch.Tensor:
    """(1, 1, F, H, W) map of the given pixels -> (1, 4, f, h, w) mask channels of the model input.

    The first frame is repeated four times, then every group of four frames
    becomes the four channels of one latent frame. Spatially the mask is resized
    to the latent grid, the first latent frame on its own.
    """
    height, width = given.shape[-2:]
    given = torch.cat([torch.repeat_interleave(given[:, :, 0:1], repeats=4, dim=2), given[:, :, 1:]], dim=2)
    given = given.view(1, given.shape[2] // 4, 4, height, width).transpose(1, 2)  # (1, 4, f, H, W)
    first = F.interpolate(
        given[:, :, 0:1], size=[1, latent_height, latent_width], mode="trilinear", align_corners=False
    )
    if latent_frames == 1:
        return first
    rest = F.interpolate(
        given[:, :, 1:], size=[latent_frames - 1, latent_height, latent_width], mode="trilinear", align_corners=False
    )
    return torch.cat([first, rest], dim=2)


class ExpertRouter:
    """Sends each denoising step to the expert of its noise level.

    The high-noise expert handles timesteps ``t >= boundary * 1000``, the
    low-noise expert the rest. With ``swap`` only the expert in use is on the GPU
    and the other one waits on the CPU.
    """

    def __init__(
        self,
        low_noise: torch.nn.Module,
        high_noise: torch.nn.Module,
        boundary: float,
        device: str,
        swap: bool,
        num_train_timesteps: int = NUM_TRAIN_TIMESTEPS,
    ):
        self.low_noise, self.high_noise = low_noise, high_noise
        self.threshold = float(boundary) * num_train_timesteps
        self.config = low_noise.config
        self.device, self.swap = device, swap
        self.active: Optional[str] = None  # "high-noise" | "low-noise"; None before the first step

    def _activate(self, name: str) -> None:
        if self.active == name:
            return
        if self.swap:
            stay = self.high_noise if name == "high-noise" else self.low_noise
            park = self.low_noise if name == "high-noise" else self.high_noise
            park.to("cpu")
            gc.collect()
            torch.cuda.empty_cache()
            stay.to(self.device)
            _log(f"{name} expert moved to {self.device}")
        self.active = name

    def __call__(self, **inputs: Any) -> torch.Tensor:
        """Run the expert that owns timestep ``inputs["t"]`` on ``inputs``."""
        t = inputs["t"]
        use_high_noise = bool(float(t.flatten()[0].item()) >= self.threshold)
        self._activate("high-noise" if use_high_noise else "low-noise")
        return (self.high_noise if use_high_noise else self.low_noise)(**inputs)


def _missing_files(folder: str, expected: List[str]) -> List[str]:
    """The entries of ``expected`` (a trailing ``/`` marks a directory) absent from ``folder``."""
    missing = []
    for relative in expected:
        path = os.path.join(folder, relative)
        present = os.path.isdir(path) if relative.endswith("/") else os.path.isfile(path)
        if not present:
            missing.append(relative)
    return missing


def _require_files(folder: str, expected: List[str], what: str, option: str) -> None:
    missing = _missing_files(folder, expected) if os.path.isdir(folder) else list(expected)
    if not missing:
        return
    problem = f"is missing {len(missing)} file(s)" if os.path.isdir(folder) else "is not a directory"
    lines = [f"{what} folder '{folder}' {problem}.", f"{option} must point to a local folder that contains:"]
    lines += [f"  {relative}{'   <-- missing' if relative in missing else ''}" for relative in expected]
    raise ModelFilesError("\n".join(lines))


def _require_cuda(device: str) -> None:
    """Fail if the model cannot run on ``device``."""
    if torch.device(device).type != "cuda":
        raise ValueError(f"Real2SAM2Real runs on a CUDA device, got device={device!r}")
    if not torch.cuda.is_available():
        raise RuntimeError("no CUDA device is available; Real2SAM2Real needs a GPU to generate")


def base_model_files(config: Any) -> List[str]:
    """Files of the base model that Real2SAM2Real reads, relative to the base model folder."""
    transformer = config["transformer_additional_kwargs"]
    files = []
    for key in ("transformer_high_noise_model_subpath", "transformer_low_noise_model_subpath"):
        subfolder = os.path.normpath(transformer[key])
        files.append(os.path.join(subfolder, "config.json"))
        files.append(os.path.join(subfolder, "diffusion_pytorch_model.safetensors"))
    files.append(os.path.normpath(config["vae_kwargs"]["vae_subpath"]))
    files.append(os.path.normpath(config["text_encoder_kwargs"]["text_encoder_subpath"]))
    files.append(os.path.normpath(config["text_encoder_kwargs"]["tokenizer_subpath"]) + "/")
    return files


def read_weights_config(weights: str) -> Dict[str, Any]:
    """Read ``config.json`` of the Real2SAM2Real weights folder.

    Fields used: ``boundary``, ``lora_rank``, ``lora_alpha``, ``lora_target_modules``, ``negative_prompt``.
    """
    path = os.path.join(weights, WEIGHTS_CONFIG)
    with open(path, encoding="utf-8") as f:
        config = json.load(f)
    absent = [key for key in WEIGHTS_CONFIG_KEYS if key not in config]
    if absent:
        raise ModelFilesError(f"{path} lacks the field(s) {absent}; it must define {list(WEIGHTS_CONFIG_KEYS)}")
    targets = config["lora_target_modules"]
    if not isinstance(targets, list) or not targets or not all(isinstance(name, str) for name in targets):
        raise ModelFilesError(f"{path}: 'lora_target_modules' must be a non-empty list of module names")
    return config


def load_expert(
    base_dir: str,
    weights_file: str,
    transformer_kwargs: Dict[str, Any],
    lora_rank: int,
    lora_alpha: int,
    lora_target_modules: List[str],
    dtype: torch.dtype,
) -> Real2Sam2RealTransformer3DModel:
    """Build one Real2SAM2Real expert: base expert + LoRA + geometry patch embedding.

    Args:
        base_dir: folder of the base expert (``config.json`` and its weights).
        weights_file: the Real2SAM2Real ``.safetensors`` file of this expert.
        transformer_kwargs: architecture options for the base loader. The loader
            adds entries to this dict, so pass a fresh one per expert.
        lora_rank, lora_alpha, lora_target_modules: the LoRA layout of the weight file.
        dtype: parameter dtype of the returned model.
    """
    model = Real2Sam2RealTransformer3DModel.from_pretrained(
        base_dir,
        transformer_additional_kwargs=transformer_kwargs,
        low_cpu_mem_usage=True,
        torch_dtype=dtype,
    )
    lora_config = LoraConfig(r=lora_rank, lora_alpha=lora_alpha, target_modules=lora_target_modules)
    model = inject_adapter_in_model(lora_config, model)

    state = load_file(weights_file)
    lora_state = {k: v for k, v in state.items() if "lora" in k.lower()}
    prefix = GEOMETRY_LAYER + "."
    geometry_state = {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
    absent = [f"{prefix}{kind}" for kind in ("weight", "bias") if kind not in geometry_state]
    if not lora_state or absent:
        raise ModelFilesError(
            f"{weights_file} is not a Real2SAM2Real expert: found {len(lora_state)} LoRA tensors, "
            f"missing tensors {absent}"
        )

    result = set_peft_model_state_dict(model, lora_state)
    if result.unexpected_keys:
        raise ModelFilesError(
            f"{weights_file}: {len(result.unexpected_keys)} LoRA tensors do not match the model "
            f"(first: {result.unexpected_keys[0]}); check 'lora_target_modules' in {WEIGHTS_CONFIG}"
        )
    model.geometry_patch_embedding.load_state_dict(geometry_state)
    _log(f"{os.path.basename(weights_file)}: {len(lora_state)} LoRA tensors + {GEOMETRY_LAYER}")
    return model.to(dtype).eval()


class Real2Sam2RealPipeline:
    """Runs the Real2SAM2Real model on a :class:`~real2sam2real.conditioning.Conditioning`.

    Usually built with :meth:`from_pretrained`::

        pipeline = Real2Sam2RealPipeline.from_pretrained("path/to/Wan2.2-Fun-A14B-InP", "path/to/Real2SAM2Real")
        video = pipeline(build_conditioning(load_job("path/to/job")))   # (1, 3, F, H, W) in [0, 1]

    Args:
        vae: the video autoencoder of the base model.
        text_encoder, tokenizer: the umT5 text encoder of the base model.
        low_noise_expert, high_noise_expert: the two Real2SAM2Real experts.
        scheduler: flow-matching Euler scheduler.
        boundary: the high-noise expert runs while ``t >= boundary * 1000``.
        negative_prompt: text of the unconditional branch of classifier-free guidance.
        device: CUDA device everything runs on.
        dtype: dtype of the model weights and latents.
        expert_swap: keep only the expert in use on the GPU (see :class:`ExpertRouter`).
    """

    def __init__(
        self,
        vae: torch.nn.Module,
        text_encoder: torch.nn.Module,
        tokenizer: Any,
        low_noise_expert: torch.nn.Module,
        high_noise_expert: torch.nn.Module,
        scheduler: FlowMatchEulerDiscreteScheduler,
        boundary: float = 0.9,
        negative_prompt: str = "",
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        expert_swap: bool = False,
    ):
        self.vae = vae
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer
        self.scheduler = scheduler
        self.negative_prompt = negative_prompt
        self.device = device
        self.dtype = dtype
        self.show_progress = True
        self.image_processor = VaeImageProcessor(vae_scale_factor=vae.config.spatial_compression_ratio)
        self.mask_processor = VaeImageProcessor(
            vae_scale_factor=vae.config.spatial_compression_ratio,
            do_normalize=False,
            do_binarize=True,
            do_convert_grayscale=True,
        )

        vae.to(device)
        text_encoder.to(device)
        low_noise_expert.to(device)
        if not expert_swap:
            high_noise_expert.to(device)
        self.transformer = ExpertRouter(low_noise_expert, high_noise_expert, boundary, device=device, swap=expert_swap)

    @classmethod
    def from_pretrained(
        cls,
        base_model: str,
        weights: str,
        config: Optional[str] = None,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        expert_swap: str = "auto",
    ) -> "Real2Sam2RealPipeline":
        """Load the base model and the Real2SAM2Real weights.

        Args:
            base_model: local folder of ``alibaba-pai/Wan2.2-Fun-A14B-InP``.
            weights: local folder of the Real2SAM2Real weights (``real2sam2real_high_noise.safetensors``,
                ``real2sam2real_low_noise.safetensors``, ``config.json``).
            config: yaml description of the base model; defaults to
                ``configs/wan2.2_fun_a14b_inp.yaml`` of this repository.
            device: CUDA device, e.g. ``"cuda"`` or ``"cuda:1"``.
            dtype: dtype of the weights and latents.
            expert_swap: ``"on"`` keeps only the expert in use on the GPU, ``"off"``
                keeps both there, ``"auto"`` chooses ``"on"`` for GPUs with less than 100 GB.

        Raises:
            ModelFilesError: a folder is incomplete; the message lists the expected files.
        """
        if expert_swap not in ("auto", "on", "off"):
            raise ValueError(f"expert_swap must be 'auto', 'on' or 'off', got {expert_swap!r}")
        cfg = OmegaConf.load(config or DEFAULT_CONFIG)
        _require_files(base_model, base_model_files(cfg), f"The base model ({BASE_MODEL_ID})", "--base_model")
        _require_files(
            weights, [HIGH_NOISE_WEIGHTS, LOW_NOISE_WEIGHTS, WEIGHTS_CONFIG], "The Real2SAM2Real weights", "--weights"
        )
        weights_config = read_weights_config(weights)
        _require_cuda(device)
        if expert_swap == "auto":
            total_gb = torch.cuda.get_device_properties(device).total_memory / 1024**3
            swap = total_gb < EXPERT_SWAP_BELOW_GB
        else:
            swap = expert_swap == "on"

        def expert(subpath_key: str, weights_name: str) -> Real2Sam2RealTransformer3DModel:
            transformer_kwargs = OmegaConf.to_container(cfg["transformer_additional_kwargs"])
            return load_expert(
                os.path.join(base_model, transformer_kwargs[subpath_key]),
                os.path.join(weights, weights_name),
                transformer_kwargs,
                lora_rank=weights_config["lora_rank"],
                lora_alpha=weights_config["lora_alpha"],
                lora_target_modules=weights_config["lora_target_modules"],
                dtype=dtype,
            )

        low_noise_expert = expert("transformer_low_noise_model_subpath", LOW_NOISE_WEIGHTS)
        high_noise_expert = expert("transformer_high_noise_model_subpath", HIGH_NOISE_WEIGHTS)

        vae = (
            AutoencoderKLWan.from_pretrained(
                os.path.join(base_model, cfg["vae_kwargs"]["vae_subpath"]),
                additional_kwargs=OmegaConf.to_container(cfg["vae_kwargs"]),
            )
            .to(dtype)
            .eval()
        )
        tokenizer = AutoTokenizer.from_pretrained(
            os.path.join(base_model, cfg["text_encoder_kwargs"]["tokenizer_subpath"])
        )
        text_encoder = WanT5EncoderModel.from_pretrained(
            os.path.join(base_model, cfg["text_encoder_kwargs"]["text_encoder_subpath"]),
            additional_kwargs=OmegaConf.to_container(cfg["text_encoder_kwargs"]),
            low_cpu_mem_usage=True,
            torch_dtype=dtype,
        ).eval()
        scheduler = FlowMatchEulerDiscreteScheduler(
            **filter_kwargs(FlowMatchEulerDiscreteScheduler, OmegaConf.to_container(cfg["scheduler_kwargs"]))
        )

        boundary = weights_config["boundary"]
        _log(
            f"expert routing: t >= {boundary * NUM_TRAIN_TIMESTEPS:.0f} -> high-noise expert; "
            f"expert swapping {'on' if swap else 'off'}"
        )
        return cls(
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            low_noise_expert=low_noise_expert,
            high_noise_expert=high_noise_expert,
            scheduler=scheduler,
            boundary=boundary,
            negative_prompt=weights_config["negative_prompt"],
            device=device,
            dtype=dtype,
            expert_swap=swap,
        )

    def _text_embeddings(self, prompts: List[str]) -> List[torch.Tensor]:
        """umT5 embeddings of each prompt, cut to the prompt's own token count."""
        text_inputs = self.tokenizer(
            prompts,
            padding="max_length",
            max_length=MAX_PROMPT_TOKENS,
            truncation=True,
            add_special_tokens=True,
            return_tensors="pt",
        )
        text_input_ids = text_inputs.input_ids
        prompt_attention_mask = text_inputs.attention_mask
        untruncated_ids = self.tokenizer(prompts, padding="longest", return_tensors="pt").input_ids
        if untruncated_ids.shape[-1] >= text_input_ids.shape[-1] and not torch.equal(text_input_ids, untruncated_ids):
            removed_text = self.tokenizer.batch_decode(untruncated_ids[:, MAX_PROMPT_TOKENS - 1 : -1])
            warnings.warn(
                f"the prompt is longer than {MAX_PROMPT_TOKENS} tokens; this part is ignored: {removed_text}",
                stacklevel=2,
            )

        seq_lens = prompt_attention_mask.gt(0).sum(dim=1).long()
        prompt_embeds = self.text_encoder(
            text_input_ids.to(self.device), attention_mask=prompt_attention_mask.to(self.device)
        )[0]
        prompt_embeds = prompt_embeds.to(dtype=self.text_encoder.dtype, device=self.device)
        return [u[:v] for u, v in zip(prompt_embeds, seq_lens)]

    def encode_prompt(
        self, prompt: str, negative_prompt: Optional[str] = None, do_classifier_free_guidance: bool = True
    ) -> Tuple[List[torch.Tensor], Optional[List[torch.Tensor]]]:
        """Encode the prompt and, for classifier-free guidance, the negative prompt.

        Returns:
            ``(prompt_embeds, negative_prompt_embeds)``: each a list with one
            ``(tokens, dim)`` tensor; the second is None without guidance.
        """
        prompt_embeds = self._text_embeddings([prompt])
        negative_prompt_embeds = None
        if do_classifier_free_guidance:
            negative_prompt_embeds = self._text_embeddings([negative_prompt or ""])
        return prompt_embeds, negative_prompt_embeds

    def _to_model_range(self, frames: torch.Tensor) -> torch.Tensor:
        """(F, 3, H, W) frames in [0, 1] -> (1, 3, F, H, W) float32 in [-1, 1]."""
        num_frames, _, height, width = frames.shape
        video = self.image_processor.preprocess(frames, height=height, width=width).to(dtype=torch.float32)
        return video.view(1, num_frames, 3, height, width).permute(0, 2, 1, 3, 4)

    def _encode(self, video: torch.Tensor) -> torch.Tensor:
        """(1, 3, F, H, W) video in [-1, 1] -> (1, 16, f, h, w) latents (the posterior mode)."""
        return self.vae.encode(video.to(device=self.device, dtype=self.dtype))[0].mode()

    def decode_latents(self, latents: torch.Tensor) -> torch.Tensor:
        """Latents -> (B, 3, F, H, W) float32 video in [0, 1] on the CPU."""
        frames = self.vae.decode(latents.to(self.vae.dtype)).sample
        frames = (frames / 2 + 0.5).clamp(0, 1)
        return frames.cpu().float()

    @torch.no_grad()
    def __call__(
        self,
        cond: Conditioning,
        num_inference_steps: int = 25,
        guidance_scale: float = 4.5,
        negative_prompt: Optional[str] = None,
    ) -> torch.Tensor:
        """Generate the video.

        Args:
            cond: the conditioning inputs, from :func:`~real2sam2real.conditioning.build_conditioning`.
            num_inference_steps: number of denoising steps.
            guidance_scale: classifier-free guidance scale on the text prompt; values
                <= 1 disable guidance.
            negative_prompt: text of the unconditional branch; defaults to the one
                of the weights folder.

        Returns:
            (1, 3, F, H, W) float32 CPU tensor in [0, 1], F = ``cond.num_frames``.
        """
        device, dtype = self.device, self.dtype
        num_frames, height, width = cond.num_frames, cond.height, cond.width
        do_cfg = guidance_scale > 1.0
        if negative_prompt is None:
            negative_prompt = self.negative_prompt
        generator = torch.Generator(device=device).manual_seed(cond.seed)

        prompt_embeds, negative_prompt_embeds = self.encode_prompt(cond.prompt, negative_prompt, do_cfg)
        timesteps, num_inference_steps = retrieve_timesteps(self.scheduler, num_inference_steps, device, mu=1)

        spatial, temporal = self.vae.config.spatial_compression_ratio, self.vae.config.temporal_compression_ratio
        latent_frames, latent_height, latent_width = (num_frames - 1) // temporal + 1, height // spatial, width // spatial
        latents = randn_tensor(
            (1, self.vae.config.latent_channels, latent_frames, latent_height, latent_width),
            generator=generator,
            device=device,
            dtype=dtype,
        )

        reference = torch.from_numpy(cond.reference).float().div_(255.0).permute(2, 0, 1)  # (3, H, W) in [0, 1]
        appearance = torch.zeros(num_frames, 3, height, width)
        appearance[cond.reference_frame] = reference
        to_generate = torch.ones(num_frames, 1, height, width) * 255
        to_generate[cond.reference_frame] = 0

        appearance = self._to_model_range(appearance)
        to_generate = self.mask_processor.preprocess(to_generate, height=height, width=width).to(dtype=torch.float32)
        to_generate = to_generate.view(1, num_frames, 1, height, width).permute(0, 2, 1, 3, 4)  # (1, 1, F, H, W)
        appearance = appearance * (torch.tile(to_generate, [1, 3, 1, 1, 1]) < 0.5)
        appearance_latents = self._encode(appearance)
        mask_latents = mask_channels(1 - to_generate, latent_frames, latent_height, latent_width).to(device, dtype)
        y = torch.cat([mask_latents, appearance_latents], dim=1).to(device, dtype)  # (1, 20, f, h, w)

        normals = torch.from_numpy(cond.normals).float().div_(255.0).permute(0, 3, 1, 2)  # (F, 3, H, W) in [0, 1]
        geometry = self._encode(self._to_model_range(normals)).to(device, dtype)

        patch_size = self.transformer.config.patch_size
        seq_len = math.ceil((latent_height * latent_width) / (patch_size[1] * patch_size[2]) * latent_frames)

        start = time.time()
        for step, t in enumerate(timesteps):
            inputs = dict(x=latents, t=t.expand(1), seq_len=seq_len, y=y, geometry=geometry)
            with torch.autocast("cuda", dtype=dtype), torch.cuda.device(device=device):
                noise_pred = self.transformer(context=prompt_embeds, **inputs)
                if do_cfg:
                    noise_uncond = self.transformer(context=negative_prompt_embeds, **inputs)
            if do_cfg:
                noise_pred = noise_uncond + guidance_scale * (noise_pred - noise_uncond)
            latents = self.scheduler.step(noise_pred, t, latents, generator=generator, return_dict=False)[0]
            if self.show_progress:
                _log(
                    f"step {step + 1:>{len(str(num_inference_steps))}}/{num_inference_steps} "
                    f"({self.transformer.active} expert, {time.time() - start:.0f} s)"
                )

        return self.decode_latents(latents)[:, :, :num_frames]
