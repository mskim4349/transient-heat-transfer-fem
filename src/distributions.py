"""
Sampling-distribution presets for the transient-heat FEM dataset generator.

Two regimes are exposed through the top-level ``generate.py``:

* ``in``  -- the in-distribution training regime. Same plate/heat-source/material
            distribution the surrogate was trained on.
* ``ood`` -- an out-of-distribution (extrapolation) regime for stress-testing a
            trained surrogate: much larger plates (2D) and stiffened panels (3D).

All physical constants (C-Mn steel k(T)/cp(T)/rho, the Ghafouri h_film(T)
convection+radiation BC, the moving-Gaussian line-heating source, the ABAQUS-
style adaptive time stepping) live inside the solver / per-dimension generator
and are IDENTICAL across regimes. Only the knobs listed here change between
``in`` and ``ood``; everything else is inherited from the generator's built-in
FIXED_PARAMS so the two regimes stay physically consistent.

Units: mm-tonne-s (area mm^2, length mm, power W, speed mm/s, time s).
"""

# ------------------------------------------------------------------
# In-distribution plate area [mm^2] (training regime).
#   2D triangles, 3D tetrahedra. mesh_size fixed at 3 mm in both.
# ------------------------------------------------------------------
IN_AREA = {
    2: 30_000.0,    # 2D training plate area
    3: 30_000.0,    # 3D training plate area (same as 2D; ~14,200 tet nodes)
}

# ------------------------------------------------------------------
# OOD plate area [mm^2] per "scale" label.
#
# 2D: a clean multiple of the 30,000 mm^2 training area
#       scale 5  -> 150,000 (= 5x),  scale 10 -> 300,000 (= 10x).
#     Node count scales with area (mesh_size fixed), so these push a GNN to
#     ~2x / ~4x the training graph size.
#
# 3D: the two stiffened-panel extrapolation sets actually generated on disk.
#     The historical "5x"/"10x" folder LABELS are unreliable (the launch .bat
#     files were mislabeled); these are the TRUE areas read back from the
#     stored dataset metadata. The 10x value equals the stiffened generator's
#     built-in default (180,000). By AREA these are 3x / 6x the 30,000 mm^2
#     training plate, but the "5x/10x" labels are by NODE COUNT: ~77,684 (90k)
#     and ~153,170 (180k) nodes are 5.5x / 10.8x the ~14,200-node in-dist mesh.
# ------------------------------------------------------------------
OOD_AREA = {
    2: {5: 150_000.0, 10: 300_000.0},
    3: {5:  90_000.0, 10: 180_000.0},
}

# ------------------------------------------------------------------
# 2D OOD heat-path sampling ranges.
#
# These reproduce the distribution of the on-disk 2D extrapolation sets, which
# were generated with VARIED line/speed ranges (not the single-value defaults
# currently hard-coded in database_generator_validation_2d.py). generate.py
# passes these explicitly so `--dist ood` matches the real extrapolation data:
#   simul: 3-4 simultaneous parallel lines, torch 5-10 mm/s, any angle
#   seqml: two sets of 3-4 lines heated sequentially, 4-8 s inter-line jump
# Wide aspect ratio (0.25-1.0) as in the training regime.
# ------------------------------------------------------------------
OOD_2D_RANGES = {
    "plate_ratio":     "0.25,1.0",
    "simul_n_lines":   "3,4",
    "simul_speed":     "5,10",
    "simul_angle":     "0,180",
    "seqml_n_lines":   "3,4",
    "seqml_speed":     "5,10",
    "seqml_angle":     "0,180",
    "seqml_jump_time": "4,8",
}

# ------------------------------------------------------------------
# Which generator script (in src/) backs each (dim, dist) combination.
# ------------------------------------------------------------------
GENERATOR = {
    (2, "in"):  "database_generator_rect_2d.py",
    (3, "in"):  "database_generator_rect_3d.py",
    (2, "ood"): "database_generator_validation_2d.py",
    (3, "ood"): "database_generator_stiffened_3d.py",
}

VALID_SCALES = (5, 10)
