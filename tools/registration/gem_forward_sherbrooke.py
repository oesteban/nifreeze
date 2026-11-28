# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
#
# Copyright The NiPreps Developers <nipreps@gmail.com>
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# We support and encourage derived works from this project, please read
# about our expectations at
#
#     https://www.nipreps.org/community/licensing/
#
"""GEM's forward model against today's formulation, on Sherbrooke's data (#779).

Each draw injects head motion and eddy currents into DIPY's Sherbrooke 3-shell data, with
the sizes of the phantom's end-to-end test: every diffusion-weighted volume moved by 2° and
2 mm, and eddy currents of degree 1 that follow the gradient, reaching 4 mm in the mask.
The default command then runs on each copy with each version of the code, and each run is
scored as ``test/test_e2e_motion.py`` scores the default run.

Steps (each resumable):

``prepare``
    The brain mask (``median_otsu`` on the b=0) and, for each draw, the copy
    (``draw-<seed>/copy.h5``) and its truth (``truth.npz``: each volume's head motion and
    eddy currents, RAS+).
``run``
    A queue of runs (draw, version, repeat), one per slot of CPUs at a time: the command line
    (``--seed 12345 --n-jobs 6 --omp-nthreads 6``) under ``taskset`` and ``/usr/bin/time -v``,
    from each version's source tree (``PYTHONPATH``). Each run keeps its estimates
    (``estimates.npz``), its scores (``scores.json``), its log and its time; its images
    are deleted.
    With ``--head-motion true`` (Tests 2 and 3), each run skips the head-motion step: the
    copy's head motion is set to the truth, and the command line's GEM passes run from it
    (``gem-only``, in the version's tree). Its folder is ``true-<version>-<repeat>``.
``summary``
    The pilot's run-to-run spread and paired differences, and the number of draws the
    working hypothesis sets: N = (1.96 SD(d) / 0.01)², between 10 and 30.
``compare``
    The paired differences between two sets of runs (``--runs A B``, folder names such as
    ``forward-1`` and ``today-1``) over the draws both have: each score's mean, the mean
    difference A - B with its 95% interval (t distribution), and how often A is worse.

Example (the pilot)::

    python tools/registration/gem_forward_sherbrooke.py prepare --work W --draws 0 1
    python tools/registration/gem_forward_sherbrooke.py run --work W --draws 0 1 --repeats 2 \\
        --version today=<main tree> --version forward=<#778 tree>
    python tools/registration/gem_forward_sherbrooke.py summary --work W
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import attrs
import nibabel as nb
import nitransforms as nt
import numpy as np
from scipy.spatial.transform import Rotation

MOTION = 2.0
"""Rotation (degrees) and translation (mm) of every diffusion-weighted volume."""
EDDY_MM = 4.0
"""Largest displacement (mm) of the eddy currents within the mask."""
PHASE_ENCODING = "j"
"""Sherbrooke's phase encoding, as #752 took it."""
SEED = 12345
"""The command line's seed."""
SLOTS = ("6-8,24-26", "9-11,27-29", "12-14,30-32", "15-17,33-35")
"""Four slots of 3 physical cores and their SMT siblings (hos65851)."""
THREADS = 6
"""Threads and jobs of each run."""


def log(message: str) -> None:
    print(time.strftime("%Y-%m-%d %H:%M:%S"), message, flush=True)


def inputs() -> tuple[Path, Path, Path]:
    """DIPY's Sherbrooke data: the DWI, its b-vectors and its b-values (fetched once)."""
    import dipy.data as dpd

    dwi, bval, bvec = dpd.get_fnames(name="sherbrooke_3shell")
    return Path(dwi), Path(bvec), Path(bval)


def brain_mask(dwi: Path, bval: Path, path: Path) -> Path:
    """A brain mask from ``median_otsu`` on the b=0 volumes (as ``tools/gem_sherbrooke.py``)."""
    from dipy.segment.mask import median_otsu

    if not path.exists():
        img = nb.Nifti1Image.from_filename(dwi)
        b0 = np.flatnonzero(np.loadtxt(bval) < 50).tolist()
        _, mask = median_otsu(np.asanyarray(img.dataobj), vol_idx=b0)
        nb.Nifti1Image(mask.astype("uint8"), img.affine).to_filename(path)
    return path


def prepare(work: Path, draws: list[int]) -> None:
    """The mask, and each draw's copy and truth."""
    from nifreeze.data.dmri.io import from_nii
    from nifreeze.testing.perturbations import (
        eddy_distortion,
        mask_centroid,
        perturb,
        perturbation_plan,
    )

    work.mkdir(parents=True, exist_ok=True)
    dwi_path, bvec, bval = inputs()
    mask_path = brain_mask(dwi_path, bval, work / "brainmask.nii.gz")
    dataset = from_nii(dwi_path, brainmask_file=mask_path, bvec_file=bvec, bval_file=bval)
    dataset.phase_encoding = PHASE_ENCODING
    mask = np.asanyarray(dataset.brainmask, dtype=bool)
    center = mask_centroid(dataset, mask)
    for seed in draws:
        folder = work / f"draw-{seed:02d}"
        if (folder / "truth.npz").exists():
            continue
        folder.mkdir(exist_ok=True)
        plan = perturbation_plan(
            len(dataset), magnitudes=[MOTION], counts=[len(dataset)], seeds=[seed], center=center
        )
        distortion = eddy_distortion(
            dataset, EDDY_MM, axis="ijk".index(PHASE_ENCODING), degree=1, seed=seed, mask=mask
        )
        perturbation = attrs.evolve(plan[0], distortion=distortion)
        moved = perturb(dataset, perturbation)
        moved.phase_encoding = PHASE_ENCODING
        moved.to_filename(folder / "copy.partial.h5")
        motion = np.repeat(np.eye(4)[np.newaxis], len(dataset), axis=0)
        for index, matrix in zip(perturbation.moved, perturbation.motions, strict=True):
            motion[index] = matrix
        np.savez(
            folder / "truth.partial.npz",
            motion=motion,
            eddy=distortion.matrices(),
            bvals=np.asarray(dataset.gradients)[:, 3],
        )
        (folder / "copy.partial.h5").rename(folder / "copy.h5")
        (folder / "truth.partial.npz").rename(folder / "truth.npz")
        log(f"draw {seed}: {len(dataset)} volumes moved and distorted")


# Scoring, as test/test_e2e_motion.py scores the default run (_check_eddy)


def _errors(mask: nb.Nifti1Image, estimated: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Largest displacement (mm) within the mask between estimated and true transforms."""
    from nifreeze.registration.utils import displacements_within_mask

    return np.array(
        [
            displacements_within_mask(mask, nt.linear.Affine(est), nt.linear.Affine(ref)).max()
            for est, ref in zip(estimated, truth, strict=True)
        ]
    )


def _remove_offset(estimated: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Remove the transform shared by all the estimates (the frame of the model's targets)."""
    offsets = np.array(
        [np.linalg.inv(ref) @ est for est, ref in zip(estimated, truth, strict=True)]
    )
    common = np.eye(4)
    common[:3, :3] = Rotation.from_matrix(offsets[:, :3, :3]).mean().as_matrix()
    common[:3, 3] = offsets[:, :3, 3].mean(axis=0)
    return np.array([est @ np.linalg.inv(common) for est in estimated])


def _summary(errors: np.ndarray, shells: np.ndarray) -> dict:
    def stats(values):
        return {
            "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95)),
            "max": float(values.max()),
        }

    return {
        "all": stats(errors),
        "shells": {f"{shell:g}": stats(errors[shells == shell]) for shell in np.unique(shells)},
    }


def score(work: Path, seed: int, motion: np.ndarray, eddy: np.ndarray) -> dict:
    """Head motion, eddy currents and the whole mapping against the draw's truth."""
    mask = nb.load(work / "brainmask.nii.gz")
    truth = np.load(work / f"draw-{seed:02d}" / "truth.npz")
    head, whole = truth["motion"], truth["eddy"] @ truth["motion"]
    shells = np.round(truth["bvals"], -2)
    identity = np.stack([np.eye(4)] * len(head))
    return {
        "head_motion": _summary(_errors(mask, _remove_offset(motion, head), head), shells),
        "eddy_currents": _summary(_errors(mask, eddy @ head, whole), shells),
        "whole": _summary(_errors(mask, _remove_offset(eddy @ motion, whole), whole), shells),
        "without_eddy": _summary(_errors(mask, _remove_offset(motion, whole), whole), shells),
        "applied": {
            "whole": _summary(_errors(mask, identity, whole), shells),
            "eddy_currents": _summary(_errors(mask, head, whole), shells),
        },
    }


def _version(tree: Path) -> str:
    return subprocess.run(
        ["git", "-C", str(tree), "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _arguments(work: Path, seed: int, output: Path) -> list[str]:
    """The command line's arguments for one copy."""
    return [
        str(work / f"draw-{seed:02d}" / "copy.h5"),
        *("--brainmask", str(work / "brainmask.nii.gz"), "--phase-encoding", PHASE_ENCODING),
        *("--seed", str(SEED), "--n-jobs", str(THREADS), "--omp-nthreads", str(THREADS)),
        *("--write-hdf5", "--output-dir", str(output)),
    ]


def gem_only(work: Path, seed: int, output: Path) -> None:
    """The command line's GEM passes from the true head motion (no head-motion step).

    It runs in the version's tree, as ``nifreeze.cli.run.main`` does after its head-motion
    estimators, and keeps the estimates (``estimates.npz`` in ``output``).
    """
    from nifreeze.cli.parser import parse_args
    from nifreeze.cli.run import gem_passes
    from nifreeze.data import load
    from nifreeze.estimator import GEM_NAME, Estimator

    args, extra_kwargs, _, model_kwargs = parse_args(_arguments(work, seed, output))
    dataset = load(args.input_file, brainmask_file=args.brainmask, **extra_kwargs)
    dataset.phase_encoding = args.phase_encoding
    dataset.motion = np.array(np.load(work / f"draw-{seed:02d}" / "truth.npz")["motion"])
    estimator = None
    for _ in range(gem_passes(args.gem_passes, dataset)):
        estimator = Estimator(
            args.eddy_model,
            prev=estimator,
            single_fit=args.eddy_single_fit,
            model_kwargs=model_kwargs,
            estimates="eddy",
            backend=GEM_NAME,
        )
    assert estimator is not None
    estimator.run(
        dataset,
        align_kwargs=None if args.align_config is None else {"align_config": args.align_config},
        omp_nthreads=args.nthreads,
        n_jobs=args.n_jobs,
        debug_dir=args.debug_dir,
        instant_update=args.instant_update,
        seed=args.seed,
    )
    np.savez(output / "estimates.npz", motion=dataset.motion, eddy=dataset.eddy)


def _task(work: Path, seed: int, name: str, tree: Path, repeat: int, cpus: str, head: str) -> None:
    """One run on one copy, scored and compacted."""
    from nifreeze.data import dmri

    true_motion = head == "true"
    label = f"true-{name}" if true_motion else name
    folder = work / f"draw-{seed:02d}" / f"{label}-{repeat}"
    if (folder / "scores.json").exists():
        return
    shutil.rmtree(folder, ignore_errors=True)
    output = folder / "output"
    output.mkdir(parents=True)
    prefix = ["taskset", "-c", cpus, "/usr/bin/time", "-v", sys.executable]
    if true_motion:
        command = [*prefix, __file__, "gem-only", "--work", str(work), "--draws", str(seed)]
        command += ["--output", str(output)]
    else:
        command = [*prefix, "-m", "nifreeze.cli.run", *_arguments(work, seed, output)]
    env = os.environ | {"PYTHONPATH": str(tree / "src")}
    began = time.monotonic()
    with (folder / "cli.log").open("w") as stream:
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, env=env, check=True)
    seconds = time.monotonic() - began
    rss = re.search(
        r"Maximum resident set size \(kbytes\): (\d+)", (folder / "cli.log").read_text()
    )
    if true_motion:
        estimates = np.load(output / "estimates.npz")
        motion, eddy = estimates["motion"], estimates["eddy"]
    else:
        dataset = dmri.DWI.from_filename(next(output.glob("*.h5")))
        assert dataset.motion is not None and dataset.eddy is not None
        motion, eddy = np.asarray(dataset.motion), np.asarray(dataset.eddy)
    np.savez(folder / "estimates.npz", motion=motion, eddy=eddy)
    scores = score(work, seed, motion, eddy)
    scores["run"] = {
        "draw": seed,
        "version": name,
        "head_motion": head,
        "commit": _version(tree),
        "repeat": repeat,
        "seconds": seconds,
        "peak_rss_gb": int(rss.group(1)) / 1e6 if rss else None,
        "cpus": cpus,
    }
    shutil.rmtree(output)
    (folder / "scores.json").write_text(json.dumps(scores, indent=1))
    eddy = scores["eddy_currents"]["all"]
    log(
        f"done draw {seed} {label}-{repeat}: eddy median {eddy['median']:.3f} p95 "
        f"{eddy['p95']:.3f} mm, {seconds / 60:.1f} min"
    )


def run(work: Path, draws: list[int], versions: dict[str, Path], repeats: int, head: str) -> None:
    """Every run not done yet, one per slot at a time, each version alternating."""
    tasks: queue.Queue = queue.Queue()
    for repeat in range(1, repeats + 1):
        for seed in draws:
            for name, tree in versions.items():
                tasks.put((seed, name, tree, repeat))
    log(
        f"{tasks.qsize()} runs, head motion {head}; versions "
        + ", ".join(f"{n} {_version(t)}" for n, t in versions.items())
    )
    failures = []

    def worker(cpus: str) -> None:
        while True:
            try:
                seed, name, tree, repeat = tasks.get_nowait()
            except queue.Empty:
                return
            try:
                _task(work, seed, name, tree, repeat, cpus, head)
            except Exception as exc:  # keep the other runs going; report at the end
                failures.append((seed, name, repeat, repr(exc)))
                log(f"FAILED draw {seed} {name}-{repeat}: {exc!r}")

    threads = [threading.Thread(target=worker, args=(cpus,)) for cpus in SLOTS]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    log(f"runs finished, {len(failures)} failed")


def summary(work: Path) -> dict:
    """The runs' eddy-current medians, the pilot's spreads, and N."""
    runs: dict[int, dict[str, list[float]]] = {}
    for path in sorted(work.glob("draw-*/*/scores.json")):
        scores = json.loads(path.read_text())
        meta = scores["run"]
        value = scores["eddy_currents"]["all"]["median"]
        runs.setdefault(meta["draw"], {}).setdefault(meta["version"], []).append(value)
    paired = {
        seed: float(np.mean(by["forward"]) - np.mean(by["today"]))
        for seed, by in runs.items()
        if by.get("forward") and by.get("today")
    }
    repeats = {
        f"{seed} {name}": float(np.ptp(values))
        for seed, by in runs.items()
        for name, values in by.items()
        if len(values) > 1
    }
    result = {"medians": runs, "paired": paired, "repeat_ranges": repeats}
    if len(paired) > 1:
        sd = float(np.std(list(paired.values()), ddof=1))
        result["sd_paired"] = sd
        result["n_draws"] = int(min(30, max(10, np.ceil((1.96 * sd / 0.01) ** 2))))
    (work / "summary.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    return result


SCORES = ("eddy_currents", "whole", "head_motion")
"""The scores ``compare`` reports, each as its median and 95th percentile."""


def compare(work: Path, first: str, second: str) -> dict:
    """The paired differences ``first - second`` over the draws both sets of runs have."""
    from scipy import stats

    pairs = []
    for folder in sorted(work.glob("draw-*")):
        a, b = folder / first / "scores.json", folder / second / "scores.json"
        if a.exists() and b.exists():
            pairs.append((json.loads(a.read_text()), json.loads(b.read_text())))
    n = len(pairs)
    rows = {}
    keys = [(s, q, None) for s in SCORES for q in ("median", "p95")]
    shells = sorted(pairs[0][0]["eddy_currents"]["shells"], key=float) if pairs else []
    keys += [("eddy_currents", "median", shell) for shell in shells]
    for key in keys:
        name, stat, shell = key

        def value(scores, name=name, stat=stat, shell=shell):
            part = scores[name]["all"] if shell is None else scores[name]["shells"][shell]
            return part[stat]

        a = np.array([value(x) for x, _ in pairs])
        b = np.array([value(y) for _, y in pairs])
        d = a - b
        half = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
        label = f"{name} {stat}" + ("" if shell is None else f" b={shell}")
        rows[label] = {
            first: float(a.mean()),
            second: float(b.mean()),
            "d": float(d.mean()),
            "low": float(d.mean() - half),
            "high": float(d.mean() + half),
            "sd": float(d.std(ddof=1)) if n > 1 else None,
            "worse": int(np.sum(d > 0)),
            "n": n,
        }
        print(
            f"{label:30s} n {n}  {first} {a.mean():.3f}  {second} {b.mean():.3f}  "
            f"d {d.mean():+.4f}  95% [{d.mean() - half:+.4f}, {d.mean() + half:+.4f}]  "
            f"{first} worse in {np.sum(d > 0)}/{n}"
        )
    (work / f"compare-{first}-{second}.json").write_text(json.dumps(rows, indent=1))
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=("prepare", "run", "summary", "compare", "gem-only"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--draws", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument(
        "--version", action="append", default=[], help="name=source tree (e.g. today=...)"
    )
    parser.add_argument("--head-motion", choices=("estimated", "true"), default="estimated")
    parser.add_argument("--runs", nargs=2, metavar=("A", "B"), help="compare: A - B")
    parser.add_argument("--output", type=Path, help="gem-only: the run's output folder")
    args = parser.parse_args(argv)
    if args.step == "prepare":
        prepare(args.work, args.draws)
    elif args.step == "run":
        versions = {name: Path(tree) for name, tree in (v.split("=", 1) for v in args.version)}
        run(args.work, args.draws, versions, args.repeats, args.head_motion)
    elif args.step == "compare":
        compare(args.work, *args.runs)
    elif args.step == "gem-only":
        gem_only(args.work, args.draws[0], args.output)
    else:
        summary(args.work)


if __name__ == "__main__":
    main()
