"""
Run a single 2D heat diffusion simulation.

Per-sample entry point, executed inside the Docker container.
JSON parameter file → simulation → H5 output (+ optional XDMF).

Supports:
- Legacy: single torch_speed/torch_angle mode
- Multi-line: 6D waypoints [t, x, y, vx, vy, active] with active flag

Usage:
    python3 run_single_simulation_2d.py \
        --params sample_0000_params.json \
        --output sample_0000.h5 \
        --sample_id 0
"""

import os
import sys
import json
import time
import argparse
import numpy as np

from thermal_solver_2d import ThermalSolver2D, SimulationParams
from hdf5_writer_2d import _write_single_simulation

import h5py

try:
    from mpi4py import MPI
    _rank = MPI.COMM_WORLD.Get_rank()
except ImportError:
    _rank = 0


def main():
    parser = argparse.ArgumentParser(description='Run single 2D heat diffusion simulation')
    parser.add_argument('--params', type=str, required=True, help='Parameters JSON file')
    parser.add_argument('--output', type=str, required=True, help='Output HDF5 file')
    parser.add_argument('--sample_id', type=int, required=True, help='Sample ID')
    parser.add_argument('--save_xdmf', action='store_true', help='Save XDMF for ParaView')
    parser.add_argument('--xdmf_dir', type=str, default=None, help='XDMF output directory')
    args = parser.parse_args()

    # Load parameters
    with open(args.params, 'r') as f:
        params_dict = json.load(f)

    # Parse waypoints (6D: [t, x, y, vx, vy, active])
    waypoints = params_dict.get('waypoints', None)
    if waypoints is not None and len(waypoints) == 0:
        waypoints = None

    # Parse holes (list of polygons for mesh cutouts)
    holes = params_dict.get('holes', None)
    if holes is not None and len(holes) == 0:
        holes = None

    # Parse extra_waypoints (for simultaneous multi-source heating)
    extra_waypoints = params_dict.get('extra_waypoints', None)
    if extra_waypoints is not None and len(extra_waypoints) == 0:
        extra_waypoints = None

    sim_params = SimulationParams(
        Lx=params_dict.get('Lx', 100.0),
        Ly=params_dict.get('Ly', 100.0),
        nx=params_dict.get('nx', 40),
        ny=params_dict.get('ny', 40),
        x0=params_dict['x0'],
        y0=params_dict['y0'],
        P=params_dict['P'],
        sigma=params_dict['sigma'],
        torch_speed=params_dict.get('torch_speed', 0.0),
        torch_angle=params_dict.get('torch_angle', 0.0),
        waypoints=waypoints,
        n_lines=int(params_dict.get('n_lines', 1)),
        line_spacing=params_dict.get('line_spacing', 0.0),
        line_angle=params_dict.get('line_angle', 0.0),
        cooling_time=params_dict.get('cooling_time', 50.0),
        corner_points=params_dict.get('corner_points', None),
        holes=holes,
        extra_waypoints=extra_waypoints,
        mesh_size=params_dict.get('mesh_size', 0.0),
        mesh_seed=int(params_dict.get('mesh_seed', 0)),
        T_ambient=params_dict.get('T_ambient', 25.0),
        # Adaptive time stepping
        dt_save=params_dict.get('dt_save', 0.1),
        dt_initial=params_dict.get('dt_initial', 0.05),
        dt_min=params_dict.get('dt_min', 1e-4),
        dt_max_weld=params_dict.get('dt_max_weld', 0.1),
        dt_max_cool=params_dict.get('dt_max_cool', 0.1),
        I_opt=int(params_dict.get('I_opt', 4)),
        I_max=int(params_dict.get('I_max', 10)),
        t_heat_off=params_dict.get('t_heat_off', -1.0),
    )

    n_lines_actual = params_dict.get('n_lines_actual', params_dict.get('n_lines', 1))
    mode_str = f"multi-line ({n_lines_actual} lines)" if waypoints else "single"

    if _rank == 0:
        print(f"\n{'='*60}")
        print(f"Sample {args.sample_id}: P={sim_params.P:.0f}W, "
              f"sigma={sim_params.sigma:.1f}mm, "
              f"mode={mode_str}")
        print(f"{'='*60}")

    t0 = time.time()

    # Solve
    solver = ThermalSolver2D(sim_params)

    xdmf_dir = args.xdmf_dir
    if args.save_xdmf and xdmf_dir is None:
        xdmf_dir = os.path.dirname(args.output) or "."

    # STA file: same location as output H5, with .sta extension
    sta_path = os.path.splitext(args.output)[0] + '.sta'

    results = solver.solve(save_xdmf=args.save_xdmf, xdmf_dir=xdmf_dir,
                           sta_path=sta_path)

    if results.get('aborted', False):
        if _rank == 0:
            elapsed = time.time() - t0
            T_max = float(np.max(results['temperature'][-1]))
            print(f"\n[ABORT] Sample {args.sample_id} aborted at t={results['times'][-1]:.2f}s "
                  f"(T_max={T_max:.1f}C) after {elapsed:.1f}s. Max cutbacks reached.")
        sys.exit(1)

    # Only rank 0 has full results and writes H5
    if _rank == 0:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        sample_name = f'simulation_{args.sample_id:04d}'

        with h5py.File(args.output, 'w') as f:
            sim_grp = f.create_group(sample_name)
            _write_single_simulation(sim_grp, results)

        elapsed = time.time() - t0
        T_max = float(np.max(results['temperature'][-1]))
        print(f"\n[OK] Sample {args.sample_id} done in {elapsed:.1f}s. "
              f"T_max={T_max:.1f}C. Output: {args.output}")


if __name__ == "__main__":
    main()
