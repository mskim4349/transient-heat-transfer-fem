"""
Parallel Docker Database Generator for 3D Heat Diffusion (v3 - Rectangle LHS).

Fixed rectangular box plates with LHS-sampled aspect ratio (constant area).
Equation-based line heating parameterization:
  - alpha:     heating direction [0, 90] deg
  - beta:      Y-line rotation (midpoint distributor), constrained by cx
  - cx_frac:   Y-line center x-position [0.4, 0.6]
  - d_shorten: symmetric shortening (50% chance d=0 for full edge-to-edge)
  - rotation_y: plate Y-axis rotation {0, 90} deg
  - curvature: double curvature (R_x, R_y) with sign randomization

LHS Parameters (12D):
  - ratio, alpha, cx_frac, beta_frac, n_lines, speed, d_shorten_raw,
    jump_time, rotation_y_raw, Lz, curvature_radius_x, curvature_radius_y

Fixed:
  - area = 30,000 mm^2, sigma = 10 mm, Q_peak = 14.0 W/mm^2, mesh = 3 mm

Usage:
    python database_generator_rect_3d.py \\
        --output_dir db_rect_3d --n_train 50 --n_val 10 --n_containers 4
"""

import os
import sys
import json
import time
import signal
import argparse
import subprocess
import threading
import numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed


_shutdown_requested = False


def signal_handler(signum, frame):
    global _shutdown_requested
    _shutdown_requested = True
    print("\n[SHUTDOWN] Signal received. Finishing current containers...")


signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)


# ============================================================
# LHS Sampling
# ============================================================
def lhs_sample(n_samples, n_dims, seed=42):
    rng = np.random.default_rng(seed)
    samples = np.zeros((n_samples, n_dims))
    for d in range(n_dims):
        lower = np.arange(n_samples) / n_samples
        upper = (np.arange(n_samples) + 1) / n_samples
        points = rng.uniform(lower, upper)
        rng.shuffle(points)
        samples[:, d] = points
    return samples


# ============================================================
# Geometry Helpers
# ============================================================
def clip_line_to_rect(sx, sy, ex, ey, W, H):
    """Clip line segment to [0,W]x[0,H] via Cohen-Sutherland."""
    INSIDE, LEFT, RIGHT, BOTTOM, TOP = 0, 1, 2, 4, 8

    def outcode(x, y):
        code = INSIDE
        if x < 0:    code |= LEFT
        elif x > W:  code |= RIGHT
        if y < 0:    code |= BOTTOM
        elif y > H:  code |= TOP
        return code

    x0, y0, x1, y1 = sx, sy, ex, ey
    code0, code1 = outcode(x0, y0), outcode(x1, y1)

    for _ in range(20):
        if not (code0 | code1):
            return x0, y0, x1, y1
        if code0 & code1:
            return None
        code_out = code0 if code0 else code1
        dx, dy = x1 - x0, y1 - y0
        if code_out & TOP:
            x = x0 + dx * (H - y0) / dy if abs(dy) > 1e-12 else x0; y = H
        elif code_out & BOTTOM:
            x = x0 + dx * (0 - y0) / dy if abs(dy) > 1e-12 else x0; y = 0.0
        elif code_out & RIGHT:
            y = y0 + dy * (W - x0) / dx if abs(dx) > 1e-12 else y0; x = W
        elif code_out & LEFT:
            y = y0 + dy * (0 - x0) / dx if abs(dx) > 1e-12 else y0; x = 0.0
        if code_out == code0:
            x0, y0 = x, y; code0 = outcode(x0, y0)
        else:
            x1, y1 = x, y; code1 = outcode(x1, y1)
    return None


def compute_fwd_bwd(mx, my, cos_a, sin_a, W, H):
    """Compute forward/backward reach from (mx,my) in direction (cos_a, sin_a)
    to plate boundary [0,W]x[0,H]."""
    cands_f, cands_b = [], []
    if abs(cos_a) > 1e-12:
        t = (W - mx) / cos_a
        (cands_f if t > 0 else cands_b).append(abs(t))
        t = -mx / cos_a
        (cands_f if t > 0 else cands_b).append(abs(t))
    if abs(sin_a) > 1e-12:
        t = (H - my) / sin_a
        (cands_f if t > 0 else cands_b).append(abs(t))
        t = -my / sin_a
        (cands_f if t > 0 else cands_b).append(abs(t))
    t_fwd = min(cands_f) if cands_f else 0
    t_bwd = min(cands_b) if cands_b else 0
    return t_fwd, t_bwd


# ============================================================
# Waypoint Generation (v2: equation-based parameterization)
# ============================================================
def compute_waypoints(W, H, alpha_deg, cx_frac, beta_frac,
                         n_lines, d_shorten, torch_speed,
                         ramp_time=2.0, jump_time=3.0,
                         min_line_length=15.0):
    """Compute 6D waypoints using equation-based parameterization.

    Two reference lines through plate center:
      - X-line (alpha): determines heating direction
      - Y-line (beta):  determines midpoint positions

    Args:
        W, H: plate dimensions [mm] (X=long, Y=short)
        alpha_deg: heating direction [0, 90] deg
        cx_frac: Y-line center x-position [0.4, 0.6] as fraction of W
        beta_frac: Y-line rotation [-1, 1] normalized
        n_lines: {2, 3} parallel heating lines
        d_shorten: symmetric shortening [0, 0.45]. 0=full edge-to-edge
        torch_speed: [mm/s]
        ramp_time: per-line ramp duration [s]
        jump_time: inter-line reposition time [s]

    Returns:
        waypoints: list of [t, x, y, vx, vy, active]
        metadata: dict
    """
    alpha = np.radians(alpha_deg)
    cx = cx_frac * W

    # Beta from normalized fraction
    beta_max_ccw = np.arctan2(2 * cx, H)
    beta_max_cw  = np.arctan2(2 * (W - cx), H)
    beta = beta_frac * beta_max_ccw if beta_frac >= 0 else beta_frac * beta_max_cw

    # Direction vectors
    dy_vec = np.array([-np.sin(beta), np.cos(beta)])  # Y-line direction
    dx_vec = np.array([np.cos(alpha), np.sin(alpha)])  # heating direction
    cos_a, sin_a = dx_vec

    # Y-line center
    O = np.array([cx, H / 2])

    # Midpoint positions along Y-line
    if n_lines == 1:
        s_values = [0]
    elif n_lines == 2:
        s_values = [-1/3, 1/3]
    else:
        s_values = [-1/4, 0, 1/4]

    # Compute midpoints (clamped to plate)
    raw_midpoints = []
    for s in s_values:
        M = O + s * H * dy_vec
        mx = float(np.clip(M[0], 2, W - 2))
        my = float(np.clip(M[1], 2, H - 2))
        raw_midpoints.append(np.array([mx, my]))

    # Compute forward/backward reach per midpoint
    fwd_bwd_list = [compute_fwd_bwd(M[0], M[1], cos_a, sin_a, W, H)
                    for M in raw_midpoints]

    # Build line segments
    line_segments = []  # (start_xy, end_xy, seg_len)
    for M, (t_fwd, t_bwd) in zip(raw_midpoints, fwd_bwd_list):
        if d_shorten == 0:
            # Full edge-to-edge: each line reaches both boundaries
            start = M - t_bwd * dx_vec
            end   = M + t_fwd * dx_vec
        else:
            # Common length (symmetric), then shorten
            t_half_common = min(min(tf, tb) for tf, tb in fwd_bwd_list)
            actual_half = t_half_common * (1 - d_shorten)
            start = M - actual_half * dx_vec
            end   = M + actual_half * dx_vec

        clipped = clip_line_to_rect(start[0], start[1], end[0], end[1], W, H)
        if clipped is None:
            continue
        sx, sy, ex, ey = clipped
        seg_len = float(np.sqrt((ex - sx)**2 + (ey - sy)**2))
        if seg_len < min_line_length:
            continue
        line_segments.append((np.array([sx, sy]), np.array([ex, ey]), seg_len))

    if len(line_segments) == 0:
        # Fallback: single line at center
        cx_f, cy_f = W / 2, H / 2
        waypoints = [[0.0, cx_f, cy_f, 0.0, 0.0, 1.0],
                     [1.0, cx_f, cy_f, 0.0, 0.0, 0.0]]
        metadata = {
            'n_lines_actual': 0, 'T_weld_end': 1.0,
            'total_heated_distance': 0.0, 'line_lengths': [],
        }
        return waypoints, metadata

    actual_n_lines = len(line_segments)
    ramp_dist = torch_speed * ramp_time

    # Build 6D waypoints
    waypoints = []
    current_time = 0.0
    total_heated_distance = 0.0
    line_lengths = []

    for line_idx, (start_xy, end_xy, seg_len) in enumerate(line_segments):
        travel_time = seg_len / torch_speed
        actual_ramp_dist = min(ramp_dist, seg_len / 4.0)
        actual_ramp_time = actual_ramp_dist / torch_speed

        direction = (end_xy - start_xy) / seg_len
        v = direction * torch_speed
        p_ramp_up_end = start_xy + direction * actual_ramp_dist
        p_ramp_down_start = end_xy - direction * actual_ramp_dist

        # WP1: start (active=0)
        waypoints.append([current_time,
                          float(start_xy[0]), float(start_xy[1]),
                          float(v[0]), float(v[1]), 0.0])

        # WP2: ramp-up complete (active=1)
        current_time += actual_ramp_time
        waypoints.append([current_time,
                          float(p_ramp_up_end[0]), float(p_ramp_up_end[1]),
                          float(v[0]), float(v[1]), 1.0])

        # WP3: ramp-down begins (active=1)
        current_time += travel_time - 2.0 * actual_ramp_time
        waypoints.append([current_time,
                          float(p_ramp_down_start[0]), float(p_ramp_down_start[1]),
                          float(v[0]), float(v[1]), 1.0])

        # WP4: end (active=0)
        current_time += actual_ramp_time
        waypoints.append([current_time,
                          float(end_xy[0]), float(end_xy[1]),
                          float(v[0]), float(v[1]), 0.0])

        total_heated_distance += seg_len
        line_lengths.append(seg_len)

        # Jump to next line (except last)
        if line_idx < actual_n_lines - 1:
            next_start_xy, _, _ = line_segments[line_idx + 1]
            current_time += jump_time
            waypoints.append([current_time,
                              float(next_start_xy[0]), float(next_start_xy[1]),
                              0.0, 0.0, 0.0])

    metadata = {
        'n_lines_actual': actual_n_lines,
        'n_lines_requested': n_lines,
        'T_weld_end': current_time,
        'total_heated_distance': total_heated_distance,
        'line_lengths': line_lengths,
        'alpha_deg': alpha_deg,
        'beta_deg': float(np.degrees(beta)),
        'cx_frac': cx_frac,
        'd_shorten': d_shorten,
        'torch_speed': torch_speed,
        'jump_time': jump_time,
        'ramp_time': ramp_time,
    }

    return waypoints, metadata


# ============================================================
# Parameter Ranges (LHS) -- 12D
# ============================================================
PARAM_RANGES = {
    'ratio':          (0.25,  1.0,   'float'),   # plate aspect (W=long, H=short)
    'alpha':          (0.0,   90.0,  'float'),   # heating direction [deg]
    'cx_frac':        (0.40,  0.60,  'float'),   # Y-line center x-position
    'beta_frac':      (-1.0,  1.0,   'float'),   # Y-line rotation (normalized)
    'n_lines':        (2,     3,     'int'),     # parallel lines {2, 3} (same as 2D)
    'speed':          (5.0,   10.0,  'float'),   # mm/s torch speed
    'd_shorten_raw':  (0.0,   1.0,   'float'),   # raw LHS -> 50% d=0, 50% (0, 0.45]
    'jump_time':      (1.0,   8.0,   'float'),   # s, inter-line reposition
    'rotation_y_raw': (0.0,   1.0,   'float'),   # raw LHS -> {0, 90} deg Y-axis rotation
    'Lz':             (9.0,   12.0,  'float'),   # mm (plate thickness)
    'curvature_radius_x': (500.0, 1000.0, 'float'),  # mm (parabolic curvature magnitude)
    'curvature_radius_y': (500.0, 1000.0, 'float'),  # mm (parabolic curvature magnitude)
}

FIXED_PARAMS = {
    'area':           30000.0,     # mm^2 (same as 2D training)
    'sigma':          10.0,        # mm
    'Q_peak':         14.0,        # W/mm^2 (calibrate for T_max < 800C)
    'sigma_z':        5.0,         # mm (z-depth Gaussian sigma, 0 = auto 2*sigma)
    'mesh_size':      3.0,         # mm (same as 2D)
    'T_ambient':      25.0,        # C
    'ramp_time':      2.0,         # s
    'cooling_time':   30.0,        # s (same as 2D)
    'dt_initial':     0.0001,
    'dt_min':         1e-5,
    'dt_max_weld':    0.1,
    'dt_max_cool':    0.1,
    'I_opt':          6,
    'I_max':          10,
}


# ============================================================
# Parameter Generation
# ============================================================
def generate_params_list(n_samples, args, seed=42):
    """Generate simulation parameters via 12D LHS."""
    if n_samples == 0:
        return []

    param_names = list(PARAM_RANGES.keys())
    n_dims = len(param_names)
    lhs = lhs_sample(n_samples, n_dims=n_dims, seed=seed)
    rng = np.random.default_rng(seed + 1000)

    area      = args.area if getattr(args, 'area', None) else FIXED_PARAMS['area']
    sigma     = FIXED_PARAMS['sigma']
    sigma_z   = FIXED_PARAMS['sigma_z']
    Q_peak    = FIXED_PARAMS['Q_peak']
    mesh_size = args.mesh_size if getattr(args, 'mesh_size', None) else FIXED_PARAMS['mesh_size']

    params_list = []
    for i in range(n_samples):
        sampled = {}
        for j, name in enumerate(param_names):
            lo, hi, ptype = PARAM_RANGES[name]
            val = lo + lhs[i, j] * (hi - lo)
            if ptype == 'int':
                val = int(np.round(val))
                val = max(int(lo), min(int(hi), val))
            sampled[name] = val

        ratio         = float(sampled['ratio'])
        alpha_deg     = float(sampled['alpha'])
        cx_frac       = float(sampled['cx_frac'])
        beta_frac     = float(sampled['beta_frac'])
        n_lines       = int(sampled['n_lines'])
        torch_speed   = float(sampled['speed'])
        d_raw         = float(sampled['d_shorten_raw'])

        jump_time     = float(sampled['jump_time'])
        rot_y_raw     = float(sampled['rotation_y_raw'])
        Lz            = float(sampled['Lz'])
        curv_rx       = float(sampled['curvature_radius_x'])
        curv_ry       = float(sampled['curvature_radius_y'])

        # Curvature: only apply when --use_curvature flag is set
        use_curvature = getattr(args, 'use_curvature', False)
        if use_curvature:
            # Sign randomization: +R = concave up (bowl), -R = concave down (dome)
            if rng.random() < 0.5:
                curv_rx = -curv_rx
            if rng.random() < 0.5:
                curv_ry = -curv_ry

        # d_shorten: 50% chance d=0 (full edge-to-edge), 50% in (0, 0.45]
        d_shorten = 0.0 if d_raw < 0.5 else (d_raw - 0.5) * 2.0 * 0.45

        # rotation_y: uniform 2-class discretization {0, 90} deg
        if rot_y_raw < 0.5:
            rotation_y_deg = 0.0
        else:
            rotation_y_deg = 90.0

        # Plate dimensions: X=long, Y=short (max 200mm)
        W = float(np.sqrt(area / ratio))
        H = float(np.sqrt(area * ratio))

        # Estimate nz from Lz and mesh_size
        nz = max(2, int(np.round(Lz / mesh_size)))

        corner_points = [[0.0, 0.0], [W, 0.0], [W, H], [0.0, H]]

        P = float(Q_peak * 2.0 * np.pi * sigma**2)
        mesh_seed = int(rng.integers(1, 1000000))

        ramp_time    = FIXED_PARAMS['ramp_time']
        cooling_time = args.cooling_time if getattr(args, 'cooling_time', None) else FIXED_PARAMS['cooling_time']

        waypoints, wp_meta = compute_waypoints(
            W=W, H=H,
            alpha_deg=alpha_deg,
            cx_frac=cx_frac,
            beta_frac=beta_frac,
            n_lines=n_lines,
            d_shorten=d_shorten,
            torch_speed=torch_speed,
            ramp_time=ramp_time,
            jump_time=jump_time,
        )

        x0 = waypoints[0][1] if waypoints else W / 2
        y0 = waypoints[0][2] if waypoints else H / 2

        T_weld_end = wp_meta['T_weld_end']
        T_sim_end  = T_weld_end + cooling_time
        est_nodes  = int(area / mesh_size**2 * (nz + 1))

        params_list.append({
            'Lx': W, 'Ly': H, 'Lz': Lz,
            'nz': nz,
            'corner_points': corner_points,
            'n_vertices': 4,
            'polygon_area': W * H,
            'est_nodes': est_nodes,
            'mesh_size': mesh_size,
            'mesh_seed': mesh_seed,
            'x0': x0, 'y0': y0,
            'P': P,
            'sigma': sigma,
            'sigma_z': sigma_z,
            'torch_speed': torch_speed,
            'torch_angle': 0.0,
            'T_ambient': FIXED_PARAMS['T_ambient'],
            'dt_save': args.dt_save,
            'dt_initial': FIXED_PARAMS['dt_initial'],
            'dt_min': FIXED_PARAMS['dt_min'],
            'dt_max_weld': FIXED_PARAMS['dt_max_weld'],
            'dt_max_cool': FIXED_PARAMS['dt_max_cool'],
            'I_opt': FIXED_PARAMS['I_opt'],
            'I_max': FIXED_PARAMS['I_max'],
            't_heat_off': -1.0,
            'waypoints': waypoints,
            'n_lines': n_lines,
            'n_lines_actual': wp_meta['n_lines_actual'],
            'line_spacing': 0.0,
            'line_angle': alpha_deg,
            'cooling_time': cooling_time,
            'T_weld_end': T_weld_end,
            'T_sim_end': T_sim_end,
            'total_heated_distance': wp_meta['total_heated_distance'],
            'line_lengths': wp_meta['line_lengths'],
            '_ratio': ratio,
            '_alpha': alpha_deg,
            '_cx_frac': cx_frac,
            '_beta_frac': beta_frac,
            '_beta_deg': wp_meta.get('beta_deg', 0),
            '_d_shorten': d_shorten,
            'rotation_x': 0,
            'rotation_y': int(rotation_y_deg),
            'rotation_z': 0,
            'rotation_y_deg': rotation_y_deg,
            'use_curvature': use_curvature,
            'curvature_radius_x': curv_rx if use_curvature else None,
            'curvature_radius_y': curv_ry if use_curvature else None,
        })

        curv_str = f" Rx={curv_rx:.0f} Ry={curv_ry:.0f}" if use_curvature else ""
        print(f"  Sample {i:3d}: {W:.0f}x{H:.0f}x{Lz:.0f}mm (r={ratio:.2f}), "
              f"alpha={alpha_deg:.0f} deg beta={wp_meta.get('beta_deg',0):.0f} deg "
              f"{wp_meta['n_lines_actual']}L d={d_shorten:.0%} "
              f"v={torch_speed:.1f}mm/s nz={nz} rot_y={int(rotation_y_deg)}deg"
              f"{curv_str}")

    return params_list


# ============================================================
# Docker Container Manager
# ============================================================
class DockerContainerManager3D:
    def __init__(self, n_containers=10, image="dolfinx/dolfinx:stable",
                 workdir_host=None, mpi_np=1):
        self.n_containers = n_containers
        self.image = image
        self.mpi_np = mpi_np
        self.workdir_host = workdir_host or str(Path.cwd())
        # Script location (dir of this generator file). run_single_simulation_3d.py
        # lives here. Inside docker this needs to be addressed relative to
        # the mounted workdir_host.
        self._script_dir = Path(__file__).resolve().parent
        try:
            self._script_rel = (
                self._script_dir.relative_to(Path(self.workdir_host).resolve())
            )
            self._script_rel_posix = str(self._script_rel).replace('\\', '/')
        except ValueError:
            self._script_rel_posix = None  # fallback: assume cwd == script_dir
        self.counter = 0
        self.lock = threading.Lock()

    def _get_container_name(self, sample_id):
        with self.lock:
            self.counter += 1
            ts = int(time.time() * 1000) % 1000000
            return f"fenicsx-3d-{sample_id:04d}-{ts}"

    def run_sample(self, sample_id, params, output_dir, save_xdmf=False, save_msh=False):
        container_name = self._get_container_name(sample_id)
        t0 = time.time()
        try:
            output_dir_abs = Path(output_dir).resolve()
            workdir_abs = Path(self.workdir_host).resolve()

            temp_dir = output_dir_abs / "temp_params"
            temp_dir.mkdir(parents=True, exist_ok=True)
            param_file = temp_dir / f"sample_{sample_id:04d}_params.json"
            with open(param_file, 'w') as f:
                json.dump(params, f)

            output_file = output_dir_abs / f"sample_{sample_id:04d}.h5"
            workdir_docker = str(workdir_abs).replace('\\', '/').replace('C:', '/c').replace('c:', '/c')
            param_rel = str(param_file.relative_to(workdir_abs)).replace('\\', '/')
            output_rel = str(output_file.relative_to(workdir_abs)).replace('\\', '/')

            # Prefix script path so it is addressable from /root/workdir when
            # workdir_host is a parent that contains both scripts and output.
            script_name = 'run_single_simulation_3d.py'
            if self._script_rel_posix and self._script_rel_posix != '.':
                script_path_in_docker = f'{self._script_rel_posix}/{script_name}'
            else:
                script_path_in_docker = script_name

            python_args = [
                script_path_in_docker,
                '--params', param_rel,
                '--output', output_rel,
                '--sample_id', str(sample_id),
            ]
            if save_xdmf:
                xdmf_dir = str((output_dir_abs / f"xdmf_sample_{sample_id:04d}").relative_to(workdir_abs)).replace('\\', '/')
                python_args.extend(['--save_xdmf', '--xdmf_dir', xdmf_dir])
            if save_msh:
                python_args.append('--save_msh')

            if self.mpi_np > 1:
                run_cmd = f'mpirun -np {self.mpi_np} python3 -u ' + ' '.join(python_args)
            else:
                run_cmd = 'python3 -u ' + ' '.join(python_args)

            full_cmd = ' && '.join([
                'pip3 install h5py gmsh --quiet 2>/dev/null',
                run_cmd
            ])

            docker_cmd = [
                'docker', 'run', '--rm',
                '--name', container_name,
                '--cpus', str(self.mpi_np),
                '-v', f'{workdir_docker}:/root/workdir',
                '-w', '/root/workdir',
                self.image,
                '/bin/bash', '-c', full_cmd
            ]

            result = subprocess.run(
                docker_cmd, capture_output=True, text=True,
                encoding='utf-8', errors='replace', timeout=108000)

            elapsed = time.time() - t0

            if result.returncode == 0 and output_file.exists():
                t_max_str = ""
                for line in result.stdout.split('\n'):
                    if 'T_max=' in line and 'Final' in line:
                        t_max_str = line.strip()
                        break
                print(f"  [OK] Sample {sample_id:4d} | {elapsed:5.1f}s | {t_max_str}")
                return (sample_id, True, elapsed)
            else:
                print(f"  [FAIL] Sample {sample_id:4d} | exit={result.returncode}")
                err_log = output_dir_abs / f"error_sample_{sample_id:04d}.log"
                with open(err_log, 'w', encoding='utf-8') as f:
                    f.write(f"STDOUT:\n{result.stdout[-3000:] if result.stdout else ''}\n")
                    f.write(f"STDERR:\n{result.stderr[-3000:] if result.stderr else ''}\n")
                return (sample_id, False, elapsed)

        except subprocess.TimeoutExpired:
            print(f"  [TIMEOUT] Sample {sample_id:4d}")
            subprocess.run(['docker', 'stop', container_name],
                           capture_output=True, timeout=10)
            subprocess.run(['docker', 'rm', '-f', container_name],
                           capture_output=True, timeout=10)
            return (sample_id, False, time.time() - t0)
        except Exception as e:
            print(f"  [ERROR] Sample {sample_id:4d}: {e}")
            return (sample_id, False, time.time() - t0)


# ============================================================
# Merge
# ============================================================
def merge_samples(output_dir, n_train, n_val):
    import h5py
    output_dir = Path(output_dir)

    for split, start_id, count in [('train', 0, n_train), ('val', n_train, n_val)]:
        if count == 0:
            continue
        out_path = output_dir / f"heat_3d_{split}.h5"
        print(f"  Merging {split}: {count} samples -> {out_path}")

        merged_count = 0
        with h5py.File(out_path, 'w') as f_out:
            for i in range(count):
                sample_id = start_id + i
                sample_file = output_dir / f"sample_{sample_id:04d}.h5"
                if not sample_file.exists():
                    print(f"    [WARN] Missing: {sample_file}")
                    continue
                with h5py.File(sample_file, 'r') as f_in:
                    src_key = list(f_in.keys())[0]
                    dst_key = f'simulation_{merged_count:04d}'
                    f_in.copy(src_key, f_out, name=dst_key)
                    merged_count += 1
        print(f"    -> {merged_count}/{count} samples merged")
    return True


# ============================================================
# Main
# ============================================================
def generate_database(args):
    global _shutdown_requested

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[1/4] Generating LHS parameters...")
    train_params = generate_params_list(args.n_train, args, seed=42)
    val_params   = generate_params_list(args.n_val, args, seed=123)

    all_params = []
    for i, p in enumerate(train_params):
        p['split'] = 'train'
        p['sample_id'] = i
        all_params.append(p)
    for i, p in enumerate(val_params):
        p['split'] = 'val'
        p['sample_id'] = args.n_train + i
        all_params.append(p)

    print(f"  Train: {args.n_train}, Val: {args.n_val}, Total: {len(all_params)}")

    n_lines_dist = {}
    rot_y_dist = {}
    for p in all_params:
        nl = p.get('n_lines_actual', p.get('n_lines', 1))
        n_lines_dist[nl] = n_lines_dist.get(nl, 0) + 1
        ry = p.get('rotation_y', 0)
        rot_y_dist[ry] = rot_y_dist.get(ry, 0) + 1
    print(f"  Line count distribution: {dict(sorted(n_lines_dist.items()))}")
    print(f"  Rotation Y distribution: {dict(sorted(rot_y_dist.items()))}")

    print(f"\n[2/4] Checking existing samples...")
    pending = []
    for p in all_params:
        sid = p['sample_id']
        h5_file = output_dir / f"sample_{sid:04d}.h5"
        if h5_file.exists():
            print(f"  [SKIP] Sample {sid}")
        else:
            pending.append(p)

    if getattr(args, 'reverse', False):
        pending.reverse()
        print(f"  [REVERSE] Processing from high sample ID first")

    print(f"  Pending: {len(pending)}, Skipped: {len(all_params) - len(pending)}")

    if not pending:
        print("\n[OK] All samples already exist!")
        merge_samples(output_dir, args.n_train, args.n_val)
        return True

    print(f"\n[3/4] Running {len(pending)} samples in {args.n_containers} parallel containers...")
    print(f"{'='*60}")

    mpi_np = getattr(args, 'mpi_np', 1)
    manager = DockerContainerManager3D(
        n_containers=args.n_containers,
        image=args.docker_image,
        workdir_host=str(Path.cwd()),
        mpi_np=mpi_np,
    )

    results = []
    success = 0
    fail = 0
    t_start = time.time()

    with ThreadPoolExecutor(max_workers=args.n_containers) as executor:
        futures = {}
        for p in pending:
            if _shutdown_requested:
                break
            sid = p['sample_id']
            future = executor.submit(
                manager.run_sample, sid, p, str(output_dir), False,
                args.save_msh)
            futures[future] = sid

        for future in as_completed(futures):
            if _shutdown_requested:
                break
            try:
                result = future.result()
                results.append(result)
                if result[1]:
                    success += 1
                else:
                    fail += 1
            except Exception as e:
                sid = futures[future]
                print(f"  [ERROR] Sample {sid}: {e}")
                fail += 1

            done = success + fail
            remaining = len(pending) - done
            elapsed = time.time() - t_start
            if done > 0 and remaining > 0:
                eta = (elapsed / done) * remaining
                print(f"  [PROGRESS] {done}/{len(pending)} "
                      f"({success} OK, {fail} FAIL) "
                      f"ETA: {eta/60:.1f}min")

    print(f"\n{'='*60}")
    print(f"[3/4] Complete: {success} OK, {fail} FAIL, "
          f"{time.time()-t_start:.1f}s total")

    print(f"\n[4/4] Merging into train/val H5 files...")
    merge_success = merge_samples(output_dir, args.n_train, args.n_val)

    temp_dir = output_dir / "temp_params"
    if temp_dir.exists():
        import shutil
        shutil.rmtree(temp_dir, ignore_errors=True)

    return merge_success


def main():
    parser = argparse.ArgumentParser(
        description='3D Heat Diffusion DB Generator (v3 - Rectangle LHS, equation-based)')

    parser.add_argument('--output_dir', type=str, default='db_rect_3d')
    parser.add_argument('--n_train', type=int, default=50)
    parser.add_argument('--n_val', type=int, default=10)
    parser.add_argument('--n_containers', type=int, default=4)
    parser.add_argument('--docker_image', type=str, default='dolfinx/dolfinx:stable')
    parser.add_argument('--mpi_np', type=int, default=1)
    parser.add_argument('--dt_save', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=42,
                        help='Reserved. The LHS seeds are fixed internally to '
                             '42 (train) / 123 (val) so that the published '
                             'paper datasets are reproduced exactly; this '
                             'flag is currently not applied.')
    parser.add_argument('--save_msh', action=argparse.BooleanOptionalAction,
                        default=True,
                        help='Save per-sample .msh files (gmsh format). '
                             'Disable with --no-save_msh.')
    parser.add_argument('--use_curvature', action='store_true',
                        help='Enable double curvature (R_x, R_y) via LHS sampling')
    # Quick test overrides
    parser.add_argument('--mesh_size', type=float, default=None,
                        help='Override mesh_size (default from FIXED_PARAMS)')
    parser.add_argument('--cooling_time', type=float, default=None,
                        help='Override cooling_time (default from FIXED_PARAMS)')
    parser.add_argument('--area', type=float, default=None,
                        help='Override plate area (default from FIXED_PARAMS)')
    parser.add_argument('--reverse', action='store_true',
                        help='Process samples in reverse order (high ID first)')

    args = parser.parse_args()

    print(f"{'='*60}")
    print(f"3D HEAT DIFFUSION DB GENERATOR (v3 - Equation-based)")
    print(f"{'='*60}")
    print(f"  Output:     {args.output_dir}")
    print(f"  Train:      {args.n_train} samples")
    print(f"  Val:        {args.n_val} samples")
    print(f"  Containers: {args.n_containers}")
    print(f"  Curvature:  {'ON' if args.use_curvature else 'OFF'}")
    print(f"  LHS ({len(PARAM_RANGES)}D):")
    for name, (lo, hi, ptype) in PARAM_RANGES.items():
        print(f"    {name:22s}: [{lo}, {hi}] ({ptype})")
    print(f"  Fixed:")
    for name, val in FIXED_PARAMS.items():
        print(f"    {name:22s}: {val}")
    print(f"{'='*60}")

    success = generate_database(args)

    if success:
        print(f"\n{'='*60}")
        print(f"SUCCESS!")
        print(f"  Train: {args.output_dir}/heat_3d_train.h5")
        print(f"  Val:   {args.output_dir}/heat_3d_val.h5")
        print(f"{'='*60}")
    else:
        print(f"\n[ERROR] Generation failed!")
        sys.exit(1)


if __name__ == "__main__":
    main()
