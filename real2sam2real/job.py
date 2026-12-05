"""Reading and validating generation jobs (``job.json``).

A job names the inputs of Real2SAM2Real::

    {
      "reference": "reference.png",
      "normal": "normal.mp4",
      "prompt": "The camera orbits to the left around the parked cars ...",
      "reference_frame": 0,
      "seed": 42
    }
"""

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

JOB_FILE = "job.json"
KNOWN_FIELDS = ("reference", "normal", "prompt", "reference_frame", "seed")


class JobError(ValueError):
    """A job description is incomplete or inconsistent; the message says how."""


@dataclass
class Job:
    """One generation job, with absolute paths.

    Attributes:
        name: name of the result files (the job's directory name, or the stem of
            the json file when it is not called ``job.json``).
        root: directory that relative paths of the job are resolved against.
        reference: the reference image.
        normal: the normal-map video.
        prompt: the text prompt; ``""`` when absent.
        reference_frame: index of the generated frame that the reference image
            shows (0 = the first frame).
        seed: seed of the initial noise, or None to use the default.
    """

    name: str
    root: str
    reference: str
    normal: str
    prompt: str = ""
    reference_frame: int = 0
    seed: Optional[int] = None


def _check_inputs(where: str, reference: str, normal: str, reference_frame: Any) -> None:
    if not os.path.isfile(reference):
        raise JobError(f"{where}: reference image not found: {reference}")
    if not os.path.isfile(normal):
        raise JobError(f"{where}: normal-map video not found: {normal}")
    if isinstance(reference_frame, bool) or not isinstance(reference_frame, int) or reference_frame < 0:
        raise JobError(f"{where}: 'reference_frame' must be a non-negative integer, got {reference_frame!r}")


def make_job(
    name: str,
    reference: str,
    normal: str,
    prompt: str = "",
    reference_frame: int = 0,
    seed: Optional[int] = None,
) -> Job:
    """Build a job from paths given directly (relative to the working directory)."""
    reference, normal = os.path.abspath(reference), os.path.abspath(normal)
    _check_inputs(f"job '{name}'", reference, normal, reference_frame)
    return Job(
        name=name,
        root=os.getcwd(),
        reference=reference,
        normal=normal,
        prompt=prompt,
        reference_frame=reference_frame,
        seed=seed,
    )


def load_job(path: str) -> Job:
    """Read a job from a ``job.json`` file or from a directory that contains one.

    Raises:
        FileNotFoundError: there is no job at ``path``.
        JobError: the description is invalid.
    """
    job_file = os.path.join(path, JOB_FILE) if os.path.isdir(path) else path
    if not os.path.isfile(job_file):
        raise FileNotFoundError(f"no job found at '{path}' (expected a {JOB_FILE} file or a directory containing one)")
    root = os.path.dirname(os.path.abspath(job_file))
    stem = os.path.splitext(os.path.basename(job_file))[0]
    name = os.path.basename(root) if os.path.basename(job_file) == JOB_FILE else stem

    try:
        with open(job_file, encoding="utf-8") as f:
            data: Dict[str, Any] = json.load(f)
    except json.JSONDecodeError as error:
        raise JobError(f"{job_file}: not valid JSON ({error})") from error
    if not isinstance(data, dict):
        raise JobError(f"{job_file}: the top level must be a JSON object")
    unknown = sorted(set(data) - set(KNOWN_FIELDS))
    if unknown:
        raise JobError(f"{job_file}: unknown field(s) {unknown}; the fields are {list(KNOWN_FIELDS)}")

    for field in ("reference", "normal"):
        if not isinstance(data.get(field), str) or not data[field]:
            raise JobError(f"{job_file}: '{field}' is required and must be a path")
    prompt = data.get("prompt") or ""
    if not isinstance(prompt, str):
        raise JobError(f"{job_file}: 'prompt' must be a string")
    reference_frame = data.get("reference_frame", 0)
    seed = data.get("seed")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or seed < 0):
        raise JobError(f"{job_file}: 'seed' must be a non-negative integer")

    reference = os.path.normpath(os.path.join(root, data["reference"]))
    normal = os.path.normpath(os.path.join(root, data["normal"]))
    _check_inputs(job_file, reference, normal, reference_frame)
    return Job(
        name=name,
        root=root,
        reference=reference,
        normal=normal,
        prompt=prompt.strip(),
        reference_frame=reference_frame,
        seed=seed,
    )


def find_jobs(path: str) -> List[str]:
    """The job files below ``path``, sorted by name.

    ``path`` may be a json file, a job directory, or a directory whose
    sub-directories are job directories.

    Raises:
        FileNotFoundError: ``path`` holds no job.
    """
    if os.path.isfile(path):
        return [path]
    if os.path.isfile(os.path.join(path, JOB_FILE)):
        return [os.path.join(path, JOB_FILE)]
    if os.path.isdir(path):
        jobs = [
            os.path.join(path, entry, JOB_FILE)
            for entry in sorted(os.listdir(path))
            if os.path.isfile(os.path.join(path, entry, JOB_FILE))
        ]
        if jobs:
            return jobs
    raise FileNotFoundError(
        f"no job found at '{path}': expected a json file, a directory with a {JOB_FILE}, "
        f"or a directory of such directories"
    )
