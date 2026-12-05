"""Run Real2SAM2Real.

The inputs of a run are a reference image, a normal-map video and a text
prompt, given directly on the command line or, for batch inference, by one
``job.json`` per clip.
"""

import argparse
import os
import sys
import time
import warnings
from typing import Dict, List, Optional

from real2sam2real.job import Job, JobError, find_jobs, load_job, make_job

DESCRIPTION = """\
Real2SAM2Real inference: generate a video of the scene shown by a reference image that
follows the camera trajectory and the foreground motion of a normal-map video.

Runs whose result already exists in --output are skipped unless --overwrite is given.
"""

EPILOG = """\
files written per run:
  <output>/<name>_generated.mp4   the generated video
  <output>/<name>_grid.mp4        with --save_grid or --inputs_only, an overview:
                                    reference image | normal-map video | result
<name> is the name of the normal-map video file (orbit.mp4 gives orbit_generated.mp4), or,
in batch inference, the name of the job directory.

examples:
  # run one clip given directly on the command line; writes outputs/orbit_generated.mp4
  python inference.py --base_model path/to/Wan2.2-Fun-A14B-InP --weights path/to/Real2SAM2Real \\
      --reference scene.png --normal orbit.mp4 \\
      --prompt "The camera orbits to the left around the parked cars." --output outputs

  # batch inference: run every job directory (each with a job.json) below a directory
  python inference.py --base_model path/to/Wan2.2-Fun-A14B-InP --weights path/to/Real2SAM2Real \\
      --input examples --output outputs --save_grid

  # check the inputs on CPU, without loading the model
  python inference.py --input examples/camera_orbit_cars --output outputs --inputs_only
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=DESCRIPTION, epilog=EPILOG, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    jobs = parser.add_argument_group(
        "the inputs: either --reference, --normal and --prompt, or --input for batch inference"
    )
    jobs.add_argument(
        "--reference", metavar="IMAGE", help="reference image of the scene; it becomes one frame of the result"
    )
    jobs.add_argument(
        "--normal",
        metavar="VIDEO",
        help="normal-map video of the foreground instances (black elsewhere), rendered under the "
        "camera trajectory and the foreground motion to generate",
    )
    jobs.add_argument(
        "--prompt",
        default="",
        metavar="TEXT",
        help="text prompt: details that the reference image and the normal-map video do not provide, such as "
        "effects, secondary motion and a finer description of the camera motion",
    )
    jobs.add_argument(
        "--reference_frame",
        type=int,
        default=0,
        metavar="N",
        help="index of the generated frame that the reference image shows; the normal-map video must "
        "show the view of the reference image at this frame (default: %(default)s, the first frame)",
    )
    jobs.add_argument(
        "--input",
        metavar="PATH",
        help="batch inference: a directory of job directories, each containing a job.json. A single job "
        "directory or job json file also works",
    )

    parser.add_argument("--output", required=True, metavar="DIR", help="directory the results are written to")
    parser.add_argument(
        "--base_model",
        default=None,
        metavar="DIR",
        help="local folder of alibaba-pai/Wan2.2-Fun-A14B-InP, containing high_noise_model/, "
        "low_noise_model/, Wan2.1_VAE.pth, models_t5_umt5-xxl-enc-bf16.pth and google/umt5-xxl/ "
        "(not needed with --inputs_only)",
    )
    parser.add_argument(
        "--weights",
        default=None,
        metavar="DIR",
        help="local folder of the Real2SAM2Real weights, containing real2sam2real_high_noise.safetensors, "
        "real2sam2real_low_noise.safetensors and config.json (not needed with --inputs_only)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        metavar="N",
        help="seed of the initial noise; overrides 'seed' of the job.json (default: the job's seed, or 42)",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=720,
        metavar="N",
        help="height of the generated video, a multiple of 16 (default: %(default)s, the training resolution)",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1280,
        metavar="N",
        help="width of the generated video, a multiple of 16 (default: %(default)s, the training resolution)",
    )
    parser.add_argument("--steps", type=int, default=25, metavar="N", help="denoising steps (default: %(default)s)")
    parser.add_argument(
        "--guidance_scale",
        type=float,
        default=4.5,
        metavar="S",
        help="classifier-free guidance scale on the text prompt; <= 1 disables guidance (default: %(default)s)",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=16,
        metavar="N",
        help="frame rate of the saved videos; the model works at 16 fps (default: %(default)s)",
    )
    parser.add_argument(
        "--expert_swap",
        choices=["auto", "on", "off"],
        default="auto",
        help="'on' keeps only the expert in use (high-noise or low-noise) on the GPU, 'off' keeps both "
        "there, 'auto' picks 'on' for GPUs with less than 100 GB (default: %(default)s)",
    )
    parser.add_argument(
        "--save_grid", action="store_true", help="also save <name>_grid.mp4, the inputs next to the result"
    )
    parser.add_argument(
        "--inputs_only",
        action="store_true",
        help="only prepare the inputs and save <name>_grid.mp4; the model is not loaded and no GPU "
        "is needed. Use it to check a job",
    )
    parser.add_argument("--overwrite", action="store_true", help="redo jobs whose result already exists")
    return parser


def output_files(output_dir: str, name: str) -> Dict[str, str]:
    return {
        "video": os.path.join(output_dir, f"{name}_generated.mp4"),
        "grid": os.path.join(output_dir, f"{name}_grid.mp4"),
    }


def save_video(video, path: str, fps: int) -> None:
    """Save a (1, 3, F, H, W) video in [0, 1] as mp4."""
    from videox_fun.utils.utils import save_videos_grid

    partial = path[: -len(".mp4")] + ".partial.mp4"
    save_videos_grid(video, partial, rescale=False, n_rows=1, fps=fps)
    os.replace(partial, path)


def load_jobs(parser: argparse.ArgumentParser, args: argparse.Namespace) -> List[Job]:
    """Read and validate every job description before anything is run."""
    direct = [args.reference, args.normal]
    if args.input and any(direct):
        parser.error("give either --input or --reference/--normal, not both")
    if not args.input:
        if not all(direct):
            parser.error("give --input, or both --reference and --normal")
        name = os.path.splitext(os.path.basename(args.normal))[0]
        try:
            return [
                make_job(
                    name,
                    args.reference,
                    args.normal,
                    prompt=args.prompt.strip(),
                    reference_frame=args.reference_frame,
                )
            ]
        except JobError as error:
            parser.error(str(error))

    try:
        job_files = find_jobs(args.input)
    except FileNotFoundError as error:
        parser.error(str(error))
    jobs, errors = [], []
    for job_file in job_files:
        try:
            jobs.append(load_job(job_file))
        except (JobError, FileNotFoundError) as error:
            errors.append(str(error))
    if errors:
        for error in errors:
            print(f"error: {error}", file=sys.stderr)
        parser.exit(2, f"{len(errors)} of {len(job_files)} job description(s) are invalid; nothing was run\n")
    return jobs


def load_pipeline(parser: argparse.ArgumentParser, args: argparse.Namespace):
    """Load the model."""
    import torch

    warnings.filterwarnings("ignore", message=r".*torch\.cuda\.amp\.autocast.*", category=FutureWarning)
    from real2sam2real.pipeline import ModelFilesError, Real2Sam2RealPipeline

    try:
        return Real2Sam2RealPipeline.from_pretrained(args.base_model, args.weights, expert_swap=args.expert_swap)
    except ModelFilesError as error:
        parser.exit(2, f"error: {error}\n")
    except RuntimeError as error:
        if torch.cuda.is_available():
            raise
        parser.exit(2, f"error: {error} (--inputs_only checks the inputs of a job on CPU)\n")


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.inputs_only and not (args.base_model and args.weights):
        parser.error("--base_model and --weights are required (or pass --inputs_only to only check the inputs)")
    for name in ("height", "width", "steps", "fps"):
        if getattr(args, name) < 1:
            parser.error(f"--{name} must be a positive integer")

    jobs = load_jobs(parser, args)
    output_dir = os.path.abspath(args.output)
    os.makedirs(output_dir, exist_ok=True)
    result_kind = "grid" if args.inputs_only else "video"
    pending = {
        job.name
        for job in jobs
        if args.overwrite or not os.path.isfile(output_files(output_dir, job.name)[result_kind])
    }
    print(f"{len(jobs)} job(s), {len(pending)} to run -> {output_dir}", flush=True)

    pipeline = None
    if pending and not args.inputs_only:
        pipeline = load_pipeline(parser, args)

    from real2sam2real.conditioning import build_conditioning, overview

    failed = 0
    for index, job in enumerate(jobs, start=1):
        files = output_files(output_dir, job.name)
        print(f"[{index}/{len(jobs)}] {job.name}", flush=True)
        if job.name not in pending:
            print(f"      {files[result_kind]} exists, skipped (--overwrite redoes it)", flush=True)
            continue

        start = time.time()
        try:
            cond = build_conditioning(job, height=args.height, width=args.width, seed=args.seed)
        except (ValueError, OSError) as error:
            failed += 1
            print(f"      FAILED to prepare the inputs: {error}", file=sys.stderr, flush=True)
            continue
        print(
            f"      {cond.width}x{cond.height}, {cond.num_frames} frames, reference image at frame "
            f"{cond.reference_frame}, seed {cond.seed}\n"
            f"      prompt: {cond.prompt or '(none)'}",
            flush=True,
        )

        if args.inputs_only:
            save_video(overview(cond), files["grid"], fps=args.fps)
            print(f"      saved {files['grid']} ({time.time() - start:.0f} s)", flush=True)
            continue

        video = pipeline(cond, num_inference_steps=args.steps, guidance_scale=args.guidance_scale)
        if args.save_grid:
            save_video(overview(cond, video), files["grid"], fps=args.fps)
        save_video(video, files["video"], fps=args.fps)
        print(f"      saved {files['video']} ({time.time() - start:.0f} s)", flush=True)

    if failed:
        print(f"{failed} job(s) failed", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
