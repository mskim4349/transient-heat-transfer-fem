#!/usr/bin/env python3
"""
Transient-heat FEM dataset generator -- single entry point.

Generates line-heating (flame/weld) transient heat-conduction datasets for
graph-neural-network surrogates, in two regimes:

    in   -- in-distribution training regime
    ood  -- out-of-distribution extrapolation regime (large plates in 2D,
           stiffened panels in 3D)

for both 2D (triangles) and 3D (tetrahedra) geometries, with the SAME C-Mn
steel material and moving-Gaussian heat source across regimes.

Usage
-----
    python generate.py --dim 2 --dist in  --n_sims 40 --n_val 10
    python generate.py --dim 3 --dist in  --n_sims 60 --n_val 10
    python generate.py --dim 2 --dist ood --n_sims 20 --scale 5
    python generate.py --dim 3 --dist ood --n_sims 4  --scale 10

Add ``--dry-run`` to print the resolved plan (and the underlying command)
without launching anything -- useful for a quick sanity check before a real run.

Parallelism
-----------
Simulations are fanned out across ``--workers`` independent workers and each
sample is solved with FEniCSx. A sample whose output already exists is skipped,
so a run can be interrupted and resumed by simply re-invoking the same command.
Workers require a working container runtime; the heavy numerics stack is
provided by the runtime image, so nothing beyond ``requirements.txt`` is needed
on the host. (Set the image with ``--image`` if you mirror it elsewhere.)
"""
import os
import sys
import time
import shutil
import argparse
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from distributions import (  # noqa: E402
    IN_AREA, OOD_AREA, OOD_2D_RANGES, GENERATOR, VALID_SCALES,
)

DEFAULT_IMAGE = "dolfinx/dolfinx:stable"


def default_workers():
    """A safe default worker count: leave a couple of cores for the host."""
    n = os.cpu_count() or 4
    return max(1, min(8, n - 2))


def build_plan(args):
    """Resolve (dim, dist, scale, counts) into a generator script + argv.

    Returns (script_path, argv_list, summary_dict). All simulations run with
    cwd = ROOT so the container mount covers both src/ and outputs/.
    """
    dim, dist = args.dim, args.dist
    script = SRC / GENERATOR[(dim, dist)]

    if args.name:
        out_name = args.name
    else:
        tag = f"{dist}_{dim}d"
        if dist == "ood":
            tag += f"_x{args.scale}"
        out_name = f"{tag}_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir = (ROOT / "outputs" / out_name).resolve()

    common = [
        "--output_dir", str(out_dir),
        "--n_containers", str(args.workers),
        "--docker_image", args.image,
        "--dt_save", str(args.dt_save),
        "--seed", str(args.seed),
    ]

    summary = {
        "dim": dim, "dist": dist,
        "output_dir": str(out_dir),
        "workers": args.workers, "seed": args.seed,
        "generator": script.name,
    }

    if dist == "in":
        area = IN_AREA[dim]
        summary.update(area=area, n_train=args.n_sims, n_val=args.n_val)
        argv = common + ["--n_train", str(args.n_sims), "--n_val", str(args.n_val)]
        if dim == 2:
            argv += ["--workdir_host", str(ROOT)]
        else:  # 3D rect: area is a real CLI knob
            argv += ["--area", str(area)]
        return script, argv, summary

    # --- OOD ---
    area = OOD_AREA[dim][args.scale]
    summary.update(area=area, scale=args.scale)

    if dim == 2:
        # validation_2d has no train/val split: split n_sims across the two
        # remaining heat-path types (simul + seqml). spot was removed.
        n_simul = (args.n_sims + 1) // 2
        n_seqml = args.n_sims // 2
        summary.update(n_simul=n_simul, n_seqml=n_seqml, **OOD_2D_RANGES)
        argv = common + [
            "--n_simul", str(n_simul),
            "--n_seqml", str(n_seqml),
            "--plate_area", f"{area},{area}",
            "--workdir_host", str(ROOT),
        ]
        for k, v in OOD_2D_RANGES.items():
            argv += [f"--{k}", v]
        return script, argv, summary

    # 3D OOD: stiffened panels are validation/eval sets -> n_val only.
    summary.update(n_train=0, n_val=args.n_sims, stiffeners="3 long + 2 transverse")
    argv = common + [
        "--n_train", "0",
        "--n_val", str(args.n_sims),
        "--area", str(area),
    ]
    return script, argv, summary


def print_summary(summary, argv, script):
    print("=" * 66)
    print("  Transient-heat FEM dataset - generation plan")
    print("=" * 66)
    order = ["dim", "dist", "scale", "area", "n_train", "n_val",
             "n_simul", "n_seqml", "workers", "seed", "generator", "output_dir"]
    for k in order:
        if k in summary:
            print(f"  {k:>12} : {summary[k]}")
    extra = [k for k in summary if k not in order]
    if extra:
        print("  " + "-" * 62)
        for k in extra:
            print(f"  {k:>12} : {summary[k]}")
    print("=" * 66)
    printable = " ".join(
        (f'"{a}"' if " " in a or "," in a else a) for a in [
            sys.executable, str(script), *argv]
    )
    print("  command:")
    print("    " + printable)
    print("=" * 66)


def main():
    p = argparse.ArgumentParser(
        description="Generate transient line-heating FEM datasets "
                    "(in-distribution or OOD; 2D or 3D).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--dim", type=int, required=True, choices=(2, 3),
                   help="Geometry dimension: 2 (triangles) or 3 (tetrahedra).")
    p.add_argument("--dist", required=True, choices=("in", "ood"),
                   help="Sampling regime: in-distribution or out-of-distribution.")
    p.add_argument("--n_sims", type=int, required=True,
                   help="Number of simulations to generate (primary count).")
    p.add_argument("--n_val", type=int, default=0,
                   help="Extra validation samples (in-distribution only).")
    p.add_argument("--scale", type=int, default=10, choices=VALID_SCALES,
                   help="OOD extrapolation scale label (ignored for --dist in).")
    p.add_argument("--workers", type=int, default=default_workers(),
                   help="Parallel workers (independent, resumable).")
    p.add_argument("--seed", type=int, default=42, help="RNG seed.")
    p.add_argument("--dt_save", type=float, default=0.1,
                   help="Mandatory output save interval [s].")
    p.add_argument("--name", default=None,
                   help="Output subdirectory name (default: auto + timestamp).")
    p.add_argument("--image", default=DEFAULT_IMAGE,
                   help="Container image providing the FEniCSx stack.")
    p.add_argument("--dry-run", action="store_true", dest="dry_run",
                   help="Print the resolved plan and command, then exit.")
    args = p.parse_args()

    script, argv, summary = build_plan(args)
    print_summary(summary, argv, script)

    if args.dry_run:
        print("  [dry-run] nothing launched.")
        return 0

    if shutil.which("docker") is None:
        print("\n[ERROR] 'docker' not found on PATH. Install a container runtime "
              "and ensure the daemon is running, or re-run with --dry-run.")
        return 2

    (ROOT / "outputs").mkdir(exist_ok=True)
    print(f"\n[run] launching {summary['generator']} "
          f"({args.workers} workers)...\n")
    # cwd = ROOT so the container mount (which defaults to cwd for the 3D
    # generators) covers both src/ (scripts) and outputs/ (results).
    proc = subprocess.run([sys.executable, str(script), *argv], cwd=str(ROOT))
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
