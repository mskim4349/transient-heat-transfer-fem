"""
3D Heat Diffusion HDF5 Writer.

thermal_solver_3d.py results saved to HDF5 format.

coords are natively [N, 3] (no z-padding needed).
elements are [n_cells, 4] for tetrahedra.

HDF5 structure:
    simulation_XXXX/
      mesh/node_coords [N,3], edge_index [2,E], elements [n_cells,4],
           boundary_nodes [B], boundary_normals [B,3]
      outputs/temperature [T,N], heat_source [T,N]
      time/dt_array [T-1]
"""

import numpy as np
import h5py
from typing import Dict


def write_3d_database(results_list: list, output_path: str, split: str = 'train'):
    """Write multiple simulation results to a single HDF5 file.

    Args:
        results_list: list of dicts from ThermalSolver3D.solve()
        output_path: output .h5 file path
        split: 'train' or 'val' (for filename)
    """
    print(f"[HDF5Writer3D] Writing {len(results_list)} simulations to {output_path}")

    with h5py.File(output_path, 'w') as f:
        for sim_idx, results in enumerate(results_list):
            sim_key = f'simulation_{sim_idx:04d}'
            sim_grp = f.create_group(sim_key)

            _write_single_simulation(sim_grp, results)

            if (sim_idx + 1) % 10 == 0:
                print(f"  Written {sim_idx + 1}/{len(results_list)}")

    print(f"[HDF5Writer3D] Done: {output_path}")


def _write_single_simulation(grp: h5py.Group, results: Dict):
    """Write a single simulation to an HDF5 group."""
    coords_3d = results['coords']        # [N, 3] (native 3D, no padding needed)
    T_history = results['temperature']    # [n_t, N]
    Q_history = results['heat_source']    # [n_t, N]
    edge_index = results['edge_index']    # [2, E]
    cells = results.get('cells', None)    # [n_cells, 4] tet connectivity
    bnd_nodes = results['boundary_nodes']     # [B]
    bnd_normals = results['boundary_normals'] # [B, 3]
    dt_array = results['dt_array']        # [n_steps]

    n_nodes = coords_3d.shape[0]
    n_t = T_history.shape[0]

    # ============================================================
    # mesh/
    # ============================================================
    mesh_grp = grp.create_group('mesh')

    # node_coords: [N, 3] directly
    mesh_grp.create_dataset('node_coords', data=coords_3d.astype(np.float64))

    # edge_index: [2, E]
    mesh_grp.create_dataset('edge_index', data=edge_index.astype(np.int64))

    # elements (tet connectivity for XDMF post-processing)
    if cells is not None:
        mesh_grp.create_dataset('elements', data=cells.astype(np.int64))

    # boundary
    mesh_grp.create_dataset('boundary_nodes', data=bnd_nodes.astype(np.int32))
    mesh_grp.create_dataset('boundary_normals', data=bnd_normals.astype(np.float32))

    # ============================================================
    # outputs/
    # ============================================================
    out_grp = grp.create_group('outputs')

    # Temperature: [n_t, N]
    out_grp.create_dataset('temperature', data=T_history.astype(np.float32))

    # Heat source at nodes (Gaussian)
    out_grp.create_dataset('heat_source',
                           data=Q_history.astype(np.float32))

    # ============================================================
    # time/
    # ============================================================
    time_grp = grp.create_group('time')
    time_grp.create_dataset('dt_array', data=dt_array.astype(np.float32))

    # ============================================================
    # metadata/
    # ============================================================
    params = results['params']
    meta_grp = grp.create_group('metadata')

    domain_grp = meta_grp.create_group('domain')
    Lz = getattr(params, 'Lz', 0.0)
    if params.corner_points is not None:
        pts = np.array(params.corner_points)
        domain_grp.attrs['bounds'] = [float(pts[:, 0].min()), float(pts[:, 0].max()),
                                       float(pts[:, 1].min()), float(pts[:, 1].max()),
                                       0.0, float(Lz)]
        domain_grp.attrs['corner_points'] = pts.astype(np.float64)
        domain_grp.attrs['shape'] = 'box'
    else:
        domain_grp.attrs['bounds'] = [0.0, params.Lx, 0.0, params.Ly, 0.0, float(Lz)]
        domain_grp.attrs['shape'] = 'box'
    domain_grp.attrs['size'] = [params.Lx, params.Ly, float(Lz)]

    # Rotation metadata
    domain_grp.attrs['rotation_y'] = getattr(params, 'rotation_y', 0)

    # Double curvature metadata
    domain_grp.attrs['use_curvature'] = getattr(params, 'use_curvature', False)
    curv_rx = getattr(params, 'curvature_radius_x', None)
    curv_ry = getattr(params, 'curvature_radius_y', None)
    if curv_rx is not None:
        domain_grp.attrs['curvature_radius_x'] = float(curv_rx)
    if curv_ry is not None:
        domain_grp.attrs['curvature_radius_y'] = float(curv_ry)

    hs_grp = meta_grp.create_group('heat_source')
    hs_grp.attrs['type'] = '3d_gaussian_depth_decay'
    hs_grp.attrs['P'] = params.P
    hs_grp.attrs['sigma'] = params.sigma
    hs_grp.attrs['sigma_z'] = float(getattr(params, 'sigma_z', 0.0) or 0.0)
    hs_grp.attrs['x0'] = params.x0
    hs_grp.attrs['y0'] = params.y0
    hs_grp.attrs['torch_speed'] = params.torch_speed
    hs_grp.attrs['torch_angle'] = params.torch_angle

    # Multi-line metadata
    hs_grp.attrs['n_lines'] = getattr(params, 'n_lines', 1)
    hs_grp.attrs['line_spacing'] = getattr(params, 'line_spacing', 0.0)
    hs_grp.attrs['line_angle'] = getattr(params, 'line_angle', 0.0)
    hs_grp.attrs['cooling_time'] = getattr(params, 'cooling_time', 50.0)

    # Save waypoints as dataset (6D: [t, x, y, vx, vy, active])
    if params.waypoints is not None and len(params.waypoints) > 0:
        wp_arr = np.array(params.waypoints, dtype=np.float64)
        hs_grp.create_dataset('waypoints', data=wp_arr)
        hs_grp.attrs['has_waypoints'] = True
    else:
        hs_grp.attrs['has_waypoints'] = False

    bc_grp = meta_grp.create_group('boundary_conditions')
    bc_grp.attrs['T_ambient'] = params.T_ambient
    bc_grp.attrs['bc_model'] = 'h_film(T) Ghafouri2020'

    mat_grp = meta_grp.create_group('material')
    mat_grp.attrs['name'] = 'C-Mn_steel'
