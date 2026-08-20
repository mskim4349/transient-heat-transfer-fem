# Transient-heat-transfer FEM dataset generator

Dataset generator for:

> Myung-Sung Kim and Hayoung Chung, "Label-Free Online Training of GNN
> Surrogates for Transient Heat Transfer with a Moving Heat Source,"
> *Applied Thermal Engineering* (under review), 2026.

Companion repository: [`online-gnn-thermal-surrogate`](https://github.com/mskim4349/online-gnn-thermal-surrogate)
— the GNN surrogate trained and evaluated on the datasets produced here.

Finite-element datasets of **transient line-heating (flame / weld) heat
conduction** on steel plates, for training and stress-testing graph-neural-
network surrogates. A moving Gaussian heat source sweeps a plate while the
nonlinear heat equation is integrated with adaptive time stepping; every solver
frame (nodal temperature field on the FEM mesh) is written to HDF5.

Two geometries and two sampling regimes share **one** material model and **one**
heat-source model:

|            | in-distribution (`in`)                | out-of-distribution (`ood`)                       |
|------------|---------------------------------------|---------------------------------------------------|
| **2D**     | rectangular plate, triangles          | much larger plate (5x / 10x area)                 |
| **3D**     | rectangular plate, tetrahedra         | **stiffened panel** (3 longitudinal + 2 transverse frames) |

The `in` regime reproduces the training distribution; the `ood` regime is for
evaluating extrapolation of a trained surrogate to larger graphs and unseen
structural geometry.

## Requirements

* A container runtime (Docker) installed and running. The FEniCSx numerics
  stack (DOLFINx, gmsh, PETSc, mpi4py) is provided by the
  `dolfinx/dolfinx:stable` image and pulled automatically on first run — you do
  **not** install it on the host.
* Python 3.9+ on the host with `pip install -r requirements.txt`
  (just `numpy` and `h5py` — used to launch and merge).

## Quickstart

```bash
# in-distribution training sets (paper: 40 sims in 2D, 60 sims in 3D)
python generate.py --dim 2 --dist in  --n_sims 40 --n_val 10
python generate.py --dim 3 --dist in  --n_sims 60 --n_val 10

# out-of-distribution extrapolation sets
python generate.py --dim 2 --dist ood --n_sims 20 --scale 5     # 5x-area 2D
python generate.py --dim 2 --dist ood --n_sims 4  --scale 10    # 10x-area 2D
python generate.py --dim 3 --dist ood --n_sims 4  --scale 5     # stiffened panel
python generate.py --dim 3 --dist ood --n_sims 4  --scale 10    # stiffened panel
```

Add `--dry-run` to any command to print the resolved plan without launching
anything. Results land in `outputs/<name>/` as per-sample `sample_XXXX.h5`,
merged into `heat_{2,3}d_{train,val}.h5` (2D OOD merges into
`heat_2d_validation.h5`, 3D OOD into `heat_3d_stiffened_val.h5`).

The in-distribution generators use fixed LHS seeds (42 for train, 123 for
val) so that re-running the commands above reproduces the paper datasets
sample-for-sample.

`--workers N` sets the number of parallel workers (default: a few below your
core count). Runs are **resumable** — a sample whose `.h5` already exists is
skipped, so you can interrupt and re-run the same command to continue.

## Material (identical in every regime)

C-Mn structural steel, temperature-dependent, mm-tonne-s units:

* density `rho = 7.850e-6` tonne/mm^3
* thermal conductivity `k(T)` and specific heat `cp(T)`: 9-point piecewise-linear
  tables over 0–1450 °C (cp peaks at 720 °C for the A1 transformation), constant
  extrapolation outside the range
* boundary condition: combined convection + radiation film coefficient
  `h_film(T)` on all exterior faces (Ghafouri et al. 2020, Eq. 6)
* ambient / initial temperature 25 °C

## Sampling regimes

Plate area is fixed within a run; aspect ratio (and the heat path) are sampled by
Latin-hypercube. Mesh element size is **3 mm** and `dt_save` is **0.1 s**
everywhere. Heat source is a moving Gaussian, `P = Q_peak · 2π·σ²`.

### In-distribution

| quantity        | 2D (`in`)                 | 3D (`in`)                          |
|-----------------|---------------------------|------------------------------------|
| element         | triangles (Tri3)          | tetrahedra (Tet4)                  |
| plate area      | 30,000 mm²                | 30,000 mm² (same as 2D)            |
| aspect ratio    | 0.25 – 1.0                | 0.25 – 1.0                         |
| thickness       | —                         | 9 – 12 mm; Y-rotation {0°, 90°}    |
| heat lines      | 2 – 3 parallel            | 2 – 3 parallel                     |
| torch speed     | 5 – 10 mm/s               | 5 – 10 mm/s                        |
| σ (/ σ_z)       | 10 mm                     | 10 mm / 5 mm depth                 |
| Q_peak → P      | 0.8 W/mm² → ≈503 W        | 1.12 W/mm³ (volumetric) → ≈8.8 kW  |
| cooling         | 30 s                      | 30 s                               |
| mean nodes      | ≈4,400                    | ≈14,200                            |

### Out-of-distribution (`--scale 5` or `10`)

| quantity     | 2D (`ood`)                                   | 3D (`ood`)                                          |
|--------------|----------------------------------------------|-----------------------------------------------------|
| geometry     | large rectangular plate                      | **stiffened panel** (3 longitudinal + 2 transverse) |
| plate area   | 5x = 150,000 mm² · 10x = 300,000 mm²         | 5x = 90,000 mm² · 10x = 180,000 mm²                 |
| heat path    | `simul` (simultaneous lines, 3–4, uniform direction) + `seqml` (two line groups differing by 30–150°, 6–8 total, heated sequentially) | flame-straightening order across frames / stiffeners / bays, 8 lines, 5 mm/s |
| cooling      | 30 s (same as training)                      | 100 s (extended, cooling-dominated regime)          |
| everything else | same material, σ, Q_peak, mesh size, ramp, dt_save as in-distribution                            |

**On the OOD scale labels.** For 2D, `5`/`10` are literal area multiples of the
30,000 mm² training plate (150,000 / 300,000 mm²). For 3D, `5`/`10` are labels by
**node count**, not area: the stiffened panels' true plate areas are 90,000 and
180,000 mm² (3× / 6× the training area), giving ≈77,684 and ≈153,170 nodes —
5.5× and 10.8× the ≈14,200-node in-distribution 3D mesh. Graph size grows
accordingly, which is the point — the
OOD sets push a surrogate to meshes larger than anything it trained on.

## Output format

Each merged HDF5 file holds one group per simulation
(`simulation_XXXX`) containing the time series of nodal temperature fields, the
FEM mesh (nodes + connectivity), and a `metadata/` subgroup with `domain`,
`heat_source`, `material`, and `boundary_conditions` attributes. The solver can
also emit XDMF directly for ParaView (the per-sample entry point accepts
`--save_xdmf`).

## Repository layout

```
generate.py            single entry point (CLI wrapper)
requirements.txt       host-side deps
src/
  distributions.py         in / ood presets (areas, OOD ranges, generator map)
  thermal_solver_2d.py     2D nonlinear transient heat solver (FEniCSx); embeds the C-Mn k(T)/cp(T)/h_film(T) material
  thermal_solver_3d.py     3D solver (rectangular + stiffened-panel meshing); same material
  post_optimize_meshes.py  standalone tet-mesh valence optimization utility (flips + relocation)
  hdf5_writer_{2,3}d.py     chunked HDF5 writer
  run_single_simulation_{2,3}d.py   per-sample entry (runs inside the container)
  database_generator_rect_2d.py             2D in-distribution generator
  database_generator_rect_3d.py             3D in-distribution generator
  database_generator_validation_2d.py       2D OOD (large-plate) generator
  database_generator_stiffened_3d.py        3D OOD (stiffened-panel) generator
outputs/               generated datasets (git-ignored)
```

## License and citation

MIT — see [LICENSE](LICENSE).

If you use this generator or the datasets it produces, please cite the
associated paper as described in [CITATION.cff](CITATION.cff).
