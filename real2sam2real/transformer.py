"""The Real2SAM2Real denoiser: a Wan2.2 Fun-InP expert with a geometry patch embedding.

The geometry patch embedding is a 3D convolution with the kernel and stride of
the patch embedding. It patchifies the latents of the normal-map video, and the
result is added to the video tokens. The reference image enters through the
inpainting input of the base model, concatenated channel-wise with the noisy
latents.

``forward`` follows the ``forward`` of the base model
(``videox_fun/models/wan_transformer3d.py``), reduced to the inputs
Real2SAM2Real uses.
"""

from typing import Any, List

import torch
import torch.nn as nn

from videox_fun.models import Wan2_2Transformer3DModel
from videox_fun.models.wan_transformer3d import sinusoidal_embedding_1d

GEOMETRY_LAYER = "geometry_patch_embedding"
GEOMETRY_LATENT_CHANNELS = 16


class Real2Sam2RealTransformer3DModel(Wan2_2Transformer3DModel):
    """A Wan2.2 Fun-InP expert with a geometry patch embedding next to its patch embedding."""

    @classmethod
    def from_pretrained(cls, *args: Any, **kwargs: Any) -> "Real2Sam2RealTransformer3DModel":
        """Load a base expert and attach a zero-initialized geometry patch embedding.

        Takes the arguments of the base loader.
        """
        model = super().from_pretrained(*args, **kwargs)
        model.add_geometry_patch_embedding()
        return model

    def add_geometry_patch_embedding(self) -> None:
        """Create the geometry patch embedding, initialized to zero."""
        patch_size = tuple(self.config.patch_size)
        layer = nn.Conv3d(GEOMETRY_LATENT_CHANNELS, self.config.dim, kernel_size=patch_size, stride=patch_size)
        nn.init.zeros_(layer.weight)
        nn.init.zeros_(layer.bias)
        reference = self.patch_embedding.weight
        self.geometry_patch_embedding = layer.to(device=reference.device, dtype=reference.dtype)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        context: List[torch.Tensor],
        seq_len: int,
        y: torch.Tensor,
        geometry: torch.Tensor,
    ) -> torch.Tensor:
        """Predict the flow-matching velocity of the noisy video latents.

        Args:
            x: noisy video latents, (B, 16, f, h, w).
            t: diffusion timestep of each sample, (B,).
            context: text embeddings, one (tokens, dim) tensor per sample.
            seq_len: number of video tokens of one sample, ``f * (h / 2) * (w / 2)``.
            y: appearance condition concatenated to ``x`` along channels, (B, 20, f, h, w):
                the mask of the given frames (4) and the latents of the video that
                holds the reference image (16).
            geometry: latents of the normal-map video, (B, 16, f, h, w).

        Returns:
            (B, 16, f, h, w), the velocity for ``x``.
        """
        device = self.patch_embedding.weight.device
        dtype = x.dtype
        if self.freqs.device != device:
            self.freqs = self.freqs.to(device)

        x = [torch.cat([u, v], dim=0) for u, v in zip(x, y)]
        x = [self.patch_embedding(u.unsqueeze(0)) for u in x]

        geometry_tokens = [self.geometry_patch_embedding(u.unsqueeze(0)) for u in geometry]
        x = [u + v for u, v in zip(x, geometry_tokens)]

        grid_sizes = torch.stack([torch.tensor(u.shape[2:], dtype=torch.long) for u in x])
        x = [u.flatten(2).transpose(1, 2) for u in x]
        seq_lens = torch.tensor([u.size(1) for u in x], dtype=torch.long)
        assert seq_lens.max() <= seq_len
        x = torch.cat([torch.cat([u, u.new_zeros(1, seq_len - u.size(1), u.size(2))], dim=1) for u in x])

        with torch.autocast(device.type, dtype=torch.float32):
            e = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, t).float())
            e0 = self.time_projection(e).unflatten(1, (6, self.dim))

        context = self.text_embedding(
            torch.stack([torch.cat([u, u.new_zeros(self.text_len - u.size(0), u.size(1))]) for u in context])
        )

        for block in self.blocks:
            x = block(
                x,
                e=e0,
                seq_lens=seq_lens,
                grid_sizes=grid_sizes,
                freqs=self.freqs,
                context=context,
                context_lens=None,
                dtype=dtype,
                t=t,
            )
        x = self.head(x, e)

        return torch.stack(self.unpatchify(x, grid_sizes))
