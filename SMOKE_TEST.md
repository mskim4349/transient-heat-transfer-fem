# Smoke test

A minimal end-to-end check that the toolchain works on your machine before
launching a full generation run. Each command below generates **one** small
simulation with a **single** worker, so the whole suite finishes quickly and is
gentle on the host.

## 0. Prerequisites

```bash
pip install -r requirements.txt
docker info            # daemon must be running
```

The first real run pulls `dolfinx/dolfinx:stable` (~2 GB) once; allow extra time
for that initial pull.

## 1. Plan check (no container, instant)

Confirm every regime resolves to a sane command:

```bash
python generate.py --dim 2 --dist in  --n_sims 1 --dry-run
python generate.py --dim 3 --dist in  --n_sims 1 --dry-run
python generate.py --dim 2 --dist ood --n_sims 2 --scale 5  --dry-run
python generate.py --dim 3 --dist ood --n_sims 1 --scale 10 --dry-run
```

## 2. One-sim end-to-end (container, real solve)

```bash
python generate.py --dim 2 --dist in  --n_sims 1 --workers 1 --name smoke_2d_in
python generate.py --dim 3 --dist in  --n_sims 1 --workers 1 --name smoke_3d_in
python generate.py --dim 2 --dist ood --n_sims 2 --workers 1 --scale 5  --name smoke_2d_ood
python generate.py --dim 3 --dist ood --n_sims 1 --workers 1 --scale 10 --name smoke_3d_ood
```

Rough single-sim wall time is minutes for 2D and longer for 3D (grows with mesh
size). Keep `--workers` small here; scale it up only for full runs.

## 3. What to verify

For each `outputs/smoke_*/` folder:

- `sample_0000.h5` exists (plus the merged `heat_*.h5`); no `error_sample_*.log`.
- The console reports a physically plausible peak temperature (below melting,
  and high enough to matter — line heating should reach a few hundred °C).
- Open a merged file and confirm the structure:

  ```python
  import h5py
  f = h5py.File("outputs/smoke_2d_in/heat_2d_train.h5", "r")
  g = f["simulation_0000"]
  print(list(g.keys()))                      # fields + mesh + metadata
  print(dict(g["metadata/heat_source"].attrs))
  print(dict(g["metadata/material"].attrs))  # C-Mn steel
  ```

- Node counts scale as expected across regimes (2D OOD 5x ~2x the in-dist nodes;
  3D OOD stiffened meshes are the largest).

## 4. Resumability

Re-run any command from step 2 verbatim — it should report the existing sample
as skipped and exit fast, instead of recomputing it.
