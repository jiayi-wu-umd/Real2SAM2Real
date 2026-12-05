"""Conditioning inputs of the model, built from a job.

* the reference image: one image of the scene, which is also one frame of the
  result;
* the normal-map video: the surface normals of the foreground instances, black
  elsewhere;
* the text prompt.

Inputs that do not have the working resolution are scaled to cover it and
centre-cropped. The frames of the normal-map video are spread evenly over the
frames to generate.
"""

from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .job import Job

DEFAULT_SEED = 42
DEFAULT_HEIGHT, DEFAULT_WIDTH = 720, 1280
NUM_FRAMES = 81
MODEL_FPS = 16
SIZE_MULTIPLE = 16


@dataclass
class Conditioning:
    """The inputs of one generation, at the working resolution.

    Attributes:
        name: name of the job.
        reference: (H, W, 3) uint8 RGB reference image.
        normals: (F, H, W, 3) uint8 RGB normal-map video, black outside the
            foreground instances.
        reference_frame: index of the generated frame that ``reference`` shows.
        prompt: text prompt, ``""`` for none.
        seed: seed of the initial noise.
    """

    name: str
    reference: np.ndarray
    normals: np.ndarray
    reference_frame: int
    prompt: str
    seed: int

    @property
    def num_frames(self) -> int:
        return self.normals.shape[0]

    @property
    def height(self) -> int:
        return self.normals.shape[1]

    @property
    def width(self) -> int:
        return self.normals.shape[2]


def _fit(array: np.ndarray, height: int, width: int) -> np.ndarray:
    """Scale an (H, W, C) array to cover (height, width) and centre-crop it."""
    source_height, source_width = array.shape[:2]
    if (source_height, source_width) == (height, width):
        return array
    scale = max(width / source_width, height / source_height)
    new_width = max(width, int(round(source_width * scale)))
    new_height = max(height, int(round(source_height * scale)))
    resized = cv2.resize(
        array, (new_width, new_height), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    )
    top, left = (new_height - height) // 2, (new_width - width) // 2
    return resized[top : top + height, left : left + width]


def _read_video(path: str) -> List[np.ndarray]:
    """All frames of a video as (H, W, 3) uint8 RGB arrays."""
    capture = cv2.VideoCapture(path)
    if not capture.isOpened():
        raise ValueError(f"cannot open the video {path}")
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    capture.release()
    if not frames:
        raise ValueError(f"the video {path} has no readable frame")
    return frames


def build_conditioning(
    job: Job,
    height: int = DEFAULT_HEIGHT,
    width: int = DEFAULT_WIDTH,
    seed: Optional[int] = None,
    num_frames: int = NUM_FRAMES,
) -> Conditioning:
    """Read the media of a job and prepare the inputs of the model.

    Args:
        job: the job, from :func:`~real2sam2real.job.load_job` or :func:`~real2sam2real.job.make_job`.
        height, width: working resolution, multiples of 16.
        seed: seed of the initial noise; overrides the job's seed (default 42).
        num_frames: number of frames to generate, of the form 4k+1.

    Raises:
        ValueError: an input cannot be read or the inputs do not fit together.
    """
    if height % SIZE_MULTIPLE or width % SIZE_MULTIPLE:
        raise ValueError(f"height and width must be multiples of {SIZE_MULTIPLE}, got {height} x {width}")
    if num_frames < 1 or (num_frames - 1) % 4:
        raise ValueError(f"the number of frames must be of the form 4k+1, got {num_frames}")
    if not 0 <= job.reference_frame < num_frames:
        raise ValueError(
            f"reference_frame is {job.reference_frame}, but the {num_frames} generated frames are "
            f"numbered 0 to {num_frames - 1}"
        )

    frames = _read_video(job.normal)
    indices = np.linspace(0, len(frames) - 1, num_frames, dtype=int)
    normals = np.empty((num_frames, height, width, 3), dtype=np.uint8)
    for position, index in enumerate(indices):
        normals[position] = _fit(frames[index], height, width)

    try:
        image = np.array(Image.open(job.reference).convert("RGB"))
    except OSError as error:
        raise ValueError(f"cannot read the reference image {job.reference}: {error}") from error
    reference = _fit(image, height, width)

    if seed is None:
        seed = DEFAULT_SEED if job.seed is None else job.seed
    return Conditioning(
        name=job.name,
        reference=reference,
        normals=normals,
        reference_frame=job.reference_frame,
        prompt=job.prompt,
        seed=seed,
    )


def overview(cond: Conditioning, video: Optional[torch.Tensor] = None) -> torch.Tensor:
    """The conditioning inputs, and optionally the result, as one video.

    Three panels at half resolution, side by side, padded with black to
    multiples of 16::

        reference image | normal-map video | result (black without ``video``)

    Args:
        cond: the conditioning inputs.
        video: the generated video, (1, 3, F, H, W) in [0, 1].

    Returns:
        (1, 3, F, h, w) float32 in [0, 1], with h >= H / 2 and w >= 3 * W / 2.
    """
    num_frames, height, width = cond.num_frames, cond.height, cond.width

    def half(frames: torch.Tensor) -> torch.Tensor:  # (F, 3, H, W) -> (F, 3, H/2, W/2)
        return F.avg_pool2d(frames, kernel_size=2)

    reference = torch.from_numpy(cond.reference).permute(2, 0, 1).float()[None] / 255.0
    reference = half(reference).expand(num_frames, -1, -1, -1)
    normals = half(torch.from_numpy(cond.normals).permute(0, 3, 1, 2).float() / 255.0)
    if video is None:
        result = torch.zeros(num_frames, 3, height // 2, width // 2)
    else:
        result = half(video[0].permute(1, 0, 2, 3).float().cpu())

    grid = torch.cat([reference, normals, result], dim=3)  # (F, 3, H/2, 3W/2)
    pad_height, pad_width = -grid.shape[2] % SIZE_MULTIPLE, -grid.shape[3] % SIZE_MULTIPLE
    grid = F.pad(grid, (pad_width // 2, pad_width - pad_width // 2, pad_height // 2, pad_height - pad_height // 2))
    return grid.permute(1, 0, 2, 3)[None].contiguous()
