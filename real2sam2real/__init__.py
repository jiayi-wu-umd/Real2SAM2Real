"""Real2SAM2Real: generative 3D caches as complementary context for video diffusion.

Typical use::

    from real2sam2real import Real2Sam2RealPipeline, build_conditioning, load_job

    pipeline = Real2Sam2RealPipeline.from_pretrained("path/to/Wan2.2-Fun-A14B-InP", "path/to/Real2SAM2Real")
    cond = build_conditioning(load_job("path/to/job"))
    video = pipeline(cond)          # (1, 3, F, H, W) float32 in [0, 1]
"""

from .conditioning import Conditioning, build_conditioning, overview
from .job import Job, JobError, find_jobs, load_job, make_job

__all__ = [
    "Conditioning",
    "Job",
    "JobError",
    "ModelFilesError",
    "Real2Sam2RealPipeline",
    "build_conditioning",
    "find_jobs",
    "load_job",
    "make_job",
    "overview",
]


def __getattr__(name: str):
    if name in ("Real2Sam2RealPipeline", "ModelFilesError"):
        from . import pipeline

        return getattr(pipeline, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
