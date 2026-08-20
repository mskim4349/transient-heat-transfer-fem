"""
Validation Database Generator v2 for 2D Heat Diffusion.

2 validation types (rectangular plate):
  1. simul  -- Simultaneous parallel lines (multi-source, with angle)
  2. seqml  -- Sequential multi-line: two sets of parallel lines at different
              angles, heated one line at a time sequentially.

Usage:
    python database_generator_validation_2d.py \\
        --output_dir db_validation \\
        --n_containers 4 \\
        --n_simul 10 --n_seqml 10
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


# ============================================================
# Signal handling
# ============================================================
_shutdown_requested = False


def signal_handler(signum, frame):
    global _shutdown_requested
    _shutdown_requested = True
    print("\n[SHUTDOWN] Signal received. Finishing current containers...")


signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)


# ============================================================
# Helper: parse "lo,hi" range string
# ============================================================
def parse_range(s):
    """Parse a comma-separated range string into (lo, hi) tuple."""
    parts = s.split(',')
    if len(parts) == 1:
        v = float(parts[0])
        return (v, v)
    return (float(parts[0]), float(parts[1]))


# ============================================================
# Fixed params (shared across all types)
# ============================================================
def get_fixed_params(args):
    """Return dict of fixed simulation parameters."""
    sigma = args.sigma
    Q_peak = args.Q_peak
    P = Q_peak * 2.0 * np.pi * sigma ** 2
    return {
        'sigma': sigma,
        'Q_peak': Q_peak,
        'P': P,
        'mesh_size': args.mesh_size,
        'T_ambient': 25.0,
        'ramp_time': 2.0,
        'cooling_time': 30.0,   # same as training (paper Sec. 3.4); 3D stiffened extends to 100 s
        'dt_save': args.dt_save,
        'dt_initial': 0.0001,
        'dt_min': 1e-5,
        'dt_max_weld': 0.1,
        'dt_max_cool': 0.1,
        'I_opt': 6,
        'I_max': 10,
    }


# ============================================================
# Geometry helpers
# ============================================================
def clip_line_to_rect(sx, sy, ex, ey, W, H):
    """Clip line segment to [0,W]x[0,H] via Cohen-Sutherland."""
    INSIDE, LEFT, RIGHT, BOTTOM, TOP = 0, 1, 2, 4, 8

    def outcode(x, y):
        code = INSIDE
        if x < 0:
            code |= LEFT
        elif x > W:
            code |= RIGHT
        if y < 0:
            code |= BOTTOM
        elif y > H:
            code |= TOP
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
            x = x0 + dx * (H - y0) / dy if abs(dy) > 1e-12 else x0
            y = H
        elif code_out & BOTTOM:
            x = x0 + dx * (0 - y0) / dy if abs(dy) > 1e-12 else x0
            y = 0.0
        elif code_out & RIGHT:
            y = y0 + dy * (W - x0) / dx if abs(dx) > 1e-12 else y0
            x = W
        elif code_out & LEFT:
            y = y0 + dy * (0 - x0) / dx if abs(dx) > 1e-12 else y0
            x = 0.0
        if code_out == code0:
            x0, y0 = x, y
            code0 = outcode(x0, y0)
        else:
            x1, y1 = x, y
            code1 = outcode(x1, y1)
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
# Plate geometry (rectangular, same as training set)
# ============================================================
def generate_rect_plate(area_range, ratio_range, rng):
    """Generate rectangular plate with random area and random aspect ratio."""
    if isinstance(area_range, (list, tuple)):
        area = float(rng.uniform(area_range[0], area_range[1]))
    else:
        area = float(area_range)
    ratio = rng.uniform(*ratio_range)
    W = float(np.sqrt(area / ratio))
    H = float(np.sqrt(area * ratio))
    corners = [[0.0, 0.0], [W, 0.0], [W, H], [0.0, H]]
    return W, H, corners, ratio, area


# ============================================================
# Waypoint builders
# ============================================================
def _build_single_line_waypoints(start_xy, end_xy, seg_len, speed, ramp_time):
    """Build 4 waypoints for a single line: start->ramp-up->ramp-down->end."""
    ramp_dist = speed * ramp_time
    actual_ramp_dist = min(ramp_dist, seg_len / 4.0)
    actual_ramp_time = actual_ramp_dist / speed

    travel_time = seg_len / speed

    direction = (end_xy - start_xy) / seg_len
    v = direction * speed
    p_ramp_up_end = start_xy + direction * actual_ramp_dist
    p_ramp_down_start = end_xy - direction * actual_ramp_dist

    t = 0.0
    wps = []
    wps.append([t, float(start_xy[0]), float(start_xy[1]),
                float(v[0]), float(v[1]), 0.0])
    t += actual_ramp_time
    wps.append([t, float(p_ramp_up_end[0]), float(p_ramp_up_end[1]),
                float(v[0]), float(v[1]), 1.0])
    t += travel_time - 2.0 * actual_ramp_time
    wps.append([t, float(p_ramp_down_start[0]), float(p_ramp_down_start[1]),
                float(v[0]), float(v[1]), 1.0])
    t += actual_ramp_time
    wps.append([t, float(end_xy[0]), float(end_xy[1]),
                float(v[0]), float(v[1]), 0.0])
    return wps, t


def _generate_parallel_lines(W, H, sigma, cos_a, sin_a, n_lines):
    """Generate parallel line segments across plate at given angle.

    Returns list of (start_xy, end_xy, seg_len) tuples.
    """
    perp_x, perp_y = -sin_a, cos_a
    min_spacing = 6.0 * sigma
    total_span = min_spacing * (n_lines - 1) if n_lines > 1 else 0
    center_perp = H / 2.0

    offsets = (np.linspace(-total_span / 2, total_span / 2, n_lines)
               if n_lines > 1 else [0.0])

    line_segments = []
    for off in offsets:
        mx = float(np.clip(W / 2.0 + perp_x * off, 2, W - 2))
        my = float(np.clip(center_perp + perp_y * off, 2, H - 2))
        t_fwd, t_bwd = compute_fwd_bwd(mx, my, cos_a, sin_a, W, H)
        t_fwd = max(0, t_fwd - sigma)
        t_bwd = max(0, t_bwd - sigma)
        sx, sy = mx - cos_a * t_bwd, my - sin_a * t_bwd
        ex, ey = mx + cos_a * t_fwd, my + sin_a * t_fwd
        clipped = clip_line_to_rect(sx, sy, ex, ey, W, H)
        if clipped is None:
            continue
        sx, sy, ex, ey = clipped
        seg_len = float(np.sqrt((ex - sx) ** 2 + (ey - sy) ** 2))
        if seg_len < 15.0:
            continue
        line_segments.append((np.array([sx, sy]), np.array([ex, ey]), seg_len))

    return line_segments


def build_simul_waypoints(W, H, sigma, speed, rng, n_lines_range,
                          alpha_range, ramp_time):
    """Build waypoints for simultaneous parallel lines.

    Uses extra_waypoints for true simultaneous multi-source heating.
    Primary waypoints = first line, extra_waypoints = remaining lines.
    All lines start at t=0 and move simultaneously.

    Returns:
        primary_waypoints: list of [t, x, y, vx, vy, active] (first line)
        extra_waypoints_list: list of waypoint lists (remaining lines)
        metadata: dict
    """
    n_lines = rng.integers(int(n_lines_range[0]), int(n_lines_range[1]) + 1)
    alpha_deg = rng.uniform(alpha_range[0], alpha_range[1])
    alpha = np.radians(alpha_deg)
    cos_a = np.cos(alpha)
    sin_a = np.sin(alpha)

    line_segments = _generate_parallel_lines(W, H, sigma, cos_a, sin_a,
                                             n_lines)

    if len(line_segments) == 0:
        cx, cy = W / 2.0, H / 2.0
        wp = [[0.0, cx, cy, 0.0, 0.0, 0.0],
              [ramp_time, cx, cy, 0.0, 0.0, 1.0],
              [ramp_time + 2.0, cx, cy, 0.0, 0.0, 1.0],
              [2.0 * ramp_time + 2.0, cx, cy, 0.0, 0.0, 0.0]]
        return wp, [], {'n_lines_actual': 0,
                        'T_weld_end': 2.0 * ramp_time + 2.0,
                        'total_heated_distance': 0.0, 'line_lengths': []}

    # Build waypoints for each line (all starting at t=0, simultaneous)
    all_line_wps = []
    total_heated_distance = 0.0
    line_lengths = []
    max_t = 0.0

    for start_xy, end_xy, seg_len in line_segments:
        wps, t_end = _build_single_line_waypoints(start_xy, end_xy, seg_len,
                                                   speed, ramp_time)
        all_line_wps.append(wps)
        total_heated_distance += seg_len
        line_lengths.append(seg_len)
        max_t = max(max_t, t_end)

    primary_waypoints = all_line_wps[0]
    extra_waypoints_list = all_line_wps[1:] if len(all_line_wps) > 1 else []

    metadata = {
        'n_lines_actual': len(line_segments),
        'T_weld_end': max_t,
        'total_heated_distance': total_heated_distance,
        'line_lengths': line_lengths,
        'alpha_deg': float(alpha_deg),
    }
    return primary_waypoints, extra_waypoints_list, metadata


def build_seqml_waypoints(W, H, sigma, speed, rng, n_lines_range,
                          alpha_range, jump_range, ramp_time):
    """Build waypoints for sequential multi-line heating.

    Two sets of parallel lines at different angles, all heated sequentially.
    Set A: n_lines_A lines at angle_A
    Set B: n_lines_B lines at angle_B
    angle_B = angle_A + delta, where delta in [30,150] or [210,330]

    All lines heated one by one with jump_time between them.

    Returns:
        waypoints: list of [t, x, y, vx, vy, active]
        metadata: dict
    """
    # Set A
    n_lines_A = rng.integers(int(n_lines_range[0]), int(n_lines_range[1]) + 1)
    alpha_A_deg = rng.uniform(alpha_range[0], alpha_range[1])
    alpha_A = np.radians(alpha_A_deg)

    # Set B: angle offset with constraint
    # delta in [30, 150] or [210, 330]
    if rng.random() < 0.5:
        delta_deg = rng.uniform(30, 150)
    else:
        delta_deg = rng.uniform(210, 330)
    alpha_B_deg = alpha_A_deg + delta_deg
    alpha_B = np.radians(alpha_B_deg)

    n_lines_B = rng.integers(int(n_lines_range[0]), int(n_lines_range[1]) + 1)

    # Generate line segments for each set
    cos_A, sin_A = np.cos(alpha_A), np.sin(alpha_A)
    cos_B, sin_B = np.cos(alpha_B), np.sin(alpha_B)

    lines_A = _generate_parallel_lines(W, H, sigma, cos_A, sin_A, n_lines_A)
    lines_B = _generate_parallel_lines(W, H, sigma, cos_B, sin_B, n_lines_B)

    all_lines = lines_A + lines_B

    if len(all_lines) == 0:
        cx, cy = W / 2.0, H / 2.0
        wp = [[0.0, cx, cy, 0.0, 0.0, 0.0],
              [ramp_time, cx, cy, 0.0, 0.0, 1.0],
              [ramp_time + 2.0, cx, cy, 0.0, 0.0, 1.0],
              [2.0 * ramp_time + 2.0, cx, cy, 0.0, 0.0, 0.0]]
        return wp, {'n_lines_actual': 0,
                    'T_weld_end': 2.0 * ramp_time + 2.0,
                    'total_heated_distance': 0.0, 'line_lengths': []}

    # Build sequential waypoints for all lines
    waypoints = []
    current_time = 0.0
    total_heated_distance = 0.0
    line_lengths = []
    n_actual = len(all_lines)

    for line_idx, (start_xy, end_xy, seg_len) in enumerate(all_lines):
        wps, line_duration = _build_single_line_waypoints(
            start_xy, end_xy, seg_len, speed, ramp_time)

        # Offset waypoints by current_time
        for wp in wps:
            wp[0] += current_time
            waypoints.append(wp)

        current_time += line_duration
        total_heated_distance += seg_len
        line_lengths.append(seg_len)

        # Jump to next line (except last)
        if line_idx < n_actual - 1:
            jump_time = float(rng.uniform(jump_range[0], jump_range[1]))
            current_time += jump_time
            # Add idle waypoint at next line start position
            next_start = all_lines[line_idx + 1][0]
            waypoints.append([current_time,
                              float(next_start[0]), float(next_start[1]),
                              0.0, 0.0, 0.0])

    metadata = {
        'n_lines_actual': n_actual,
        'n_lines_A': len(lines_A),
        'n_lines_B': len(lines_B),
        'T_weld_end': current_time,
        'total_heated_distance': total_heated_distance,
        'line_lengths': line_lengths,
        'alpha_A_deg': float(alpha_A_deg),
        'alpha_B_deg': float(alpha_B_deg),
        'delta_deg': float(delta_deg),
    }
    return waypoints, metadata


# ============================================================
# Parameter generators
# ============================================================
def _build_base_params(W, H, corners, polygon_area, waypoints, wp_meta,
                       fixed, mesh_seed, rng, val_type):
    """Build the complete params dict in the exact training set format."""
    sigma = fixed['sigma']
    P = fixed['P']
    mesh_size = fixed['mesh_size']
    cooling_time = fixed['cooling_time']

    x0 = waypoints[0][1] if waypoints else W / 2.0
    y0 = waypoints[0][2] if waypoints else H / 2.0

    T_weld_end = wp_meta.get('T_weld_end', 0.0)
    T_sim_end = T_weld_end + cooling_time

    torch_speed = wp_meta.get('torch_speed', 0.0)
    if torch_speed == 0.0 and wp_meta.get('total_heated_distance', 0) > 0:
        torch_speed = wp_meta['total_heated_distance'] / max(T_weld_end, 1.0)

    est_nodes = int(polygon_area / mesh_size ** 2)
    n_vertices = len(corners)

    params = {
        'Lx': float(W),
        'Ly': float(H),
        'corner_points': corners,
        'n_vertices': n_vertices,
        'polygon_area': float(polygon_area),
        'est_nodes': est_nodes,
        'mesh_size': float(mesh_size),
        'mesh_seed': int(mesh_seed),
        'x0': float(x0),
        'y0': float(y0),
        'P': float(P),
        'sigma': float(sigma),
        'torch_speed': float(torch_speed),
        'torch_angle': 0.0,
        'T_ambient': float(fixed['T_ambient']),
        'dt_save': float(fixed['dt_save']),
        'dt_initial': float(fixed['dt_initial']),
        'dt_min': float(fixed['dt_min']),
        'dt_max_weld': float(fixed['dt_max_weld']),
        'dt_max_cool': float(fixed['dt_max_cool']),
        'I_opt': int(fixed['I_opt']),
        'I_max': int(fixed['I_max']),
        't_heat_off': -1.0,
        'waypoints': waypoints,
        'n_lines': int(wp_meta.get('n_lines_actual', 1)),
        'n_lines_actual': int(wp_meta.get('n_lines_actual', 1)),
        'line_spacing': 0.0,
        'line_angle': float(wp_meta.get('alpha_deg', 0.0)),
        'cooling_time': float(cooling_time),
        'T_weld_end': float(T_weld_end),
        'T_sim_end': float(T_sim_end),
        'total_heated_distance': float(
            wp_meta.get('total_heated_distance', 0.0)),
        'line_lengths': wp_meta.get('line_lengths', []),
        '_val_type': val_type,
    }
    return params


def generate_simul_params(idx, args, fixed, rng):
    """Generate one simultaneous parallel lines sample (true multi-source)."""
    area_range = parse_range(args.plate_area)
    ratio_range = parse_range(args.plate_ratio)
    W, H, corners, ratio, area = generate_rect_plate(area_range, ratio_range,
                                                      rng)

    n_lines_range = parse_range(args.simul_n_lines)
    speed_range = parse_range(args.simul_speed)
    speed = rng.uniform(speed_range[0], speed_range[1])
    alpha_range = parse_range(args.simul_angle)

    primary_wps, extra_wps_list, wp_meta = build_simul_waypoints(
        W, H, fixed['sigma'], speed, rng,
        n_lines_range, alpha_range, fixed['ramp_time'])
    wp_meta['torch_speed'] = speed

    mesh_seed = int(rng.integers(1, 1000000))
    polygon_area = W * H
    params = _build_base_params(W, H, corners, polygon_area,
                                primary_wps, wp_meta, fixed, mesh_seed,
                                rng, 'simul')
    params['_ratio'] = ratio

    if extra_wps_list:
        params['extra_waypoints'] = extra_wps_list

    print(f"    simul-{idx}: {W:.0f}x{H:.0f}mm, "
          f"{wp_meta['n_lines_actual']} lines (simultaneous), "
          f"angle={wp_meta.get('alpha_deg', 0):.1f}deg, v={speed:.1f}mm/s")
    return params


def generate_seqml_params(idx, args, fixed, rng):
    """Generate one sequential multi-line sample (two angle sets)."""
    area_range = parse_range(args.plate_area)
    ratio_range = parse_range(args.plate_ratio)
    W, H, corners, ratio, area = generate_rect_plate(area_range, ratio_range,
                                                      rng)

    n_lines_range = parse_range(args.seqml_n_lines)
    speed_range = parse_range(args.seqml_speed)
    speed = rng.uniform(speed_range[0], speed_range[1])
    alpha_range = parse_range(args.seqml_angle)
    jump_range = parse_range(args.seqml_jump_time)

    waypoints, wp_meta = build_seqml_waypoints(
        W, H, fixed['sigma'], speed, rng,
        n_lines_range, alpha_range, jump_range, fixed['ramp_time'])
    wp_meta['torch_speed'] = speed

    mesh_seed = int(rng.integers(1, 1000000))
    polygon_area = W * H
    params = _build_base_params(W, H, corners, polygon_area,
                                waypoints, wp_meta, fixed, mesh_seed,
                                rng, 'seqml')
    params['_ratio'] = ratio
    params['_n_lines_A'] = wp_meta.get('n_lines_A', 0)
    params['_n_lines_B'] = wp_meta.get('n_lines_B', 0)
    params['_alpha_A_deg'] = wp_meta.get('alpha_A_deg', 0)
    params['_alpha_B_deg'] = wp_meta.get('alpha_B_deg', 0)
    params['_delta_deg'] = wp_meta.get('delta_deg', 0)

    print(f"    seqml-{idx}: {W:.0f}x{H:.0f}mm, "
          f"A={wp_meta.get('n_lines_A', 0)}L@{wp_meta.get('alpha_A_deg', 0):.0f}deg + "
          f"B={wp_meta.get('n_lines_B', 0)}L@{wp_meta.get('alpha_B_deg', 0):.0f}deg "
          f"(delta={wp_meta.get('delta_deg', 0):.0f}deg), "
          f"v={speed:.1f}mm/s, T_weld={wp_meta['T_weld_end']:.1f}s")
    return params


# ============================================================
# Docker Container Manager
# ============================================================
class DockerContainerManager:
    """Manages Docker containers for running FEniCSx simulations."""

    def __init__(self, n_containers=10, image="dolfinx/dolfinx:stable",
                 workdir_host=None, mpi_np=1):
        self.n_containers = n_containers
        self.image = image
        self.mpi_np = mpi_np
        self.workdir_host = workdir_host or str(Path.cwd())
        # Script location (run_single_simulation_2d.py lives beside this file).
        # When workdir_host is a parent that contains both scripts and output,
        # we need to address the script relative to the Docker mount.
        self._script_dir = Path(__file__).resolve().parent
        try:
            rel = self._script_dir.relative_to(
                Path(self.workdir_host).resolve())
            self._script_rel_posix = str(rel).replace('\\', '/')
        except ValueError:
            self._script_rel_posix = None
        self.counter = 0
        self.lock = threading.Lock()

    def _get_container_name(self, sample_id):
        with self.lock:
            self.counter += 1
            ts = int(time.time() * 1000) % 1000000
            return f"fenicsx-val2-{sample_id:04d}-{ts}"

    def run_sample(self, sample_id, params, output_dir, save_xdmf=False):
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
            workdir_docker = str(workdir_abs).replace('\\', '/').replace(
                'C:', '/c').replace('c:', '/c')
            param_rel = str(param_file.relative_to(workdir_abs)).replace(
                '\\', '/')
            output_rel = str(output_file.relative_to(workdir_abs)).replace(
                '\\', '/')

            # Prefix script path so it is addressable from /root/workdir when
            # workdir_host is a parent that contains both scripts and output.
            script_name = 'run_single_simulation_2d.py'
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
                xdmf_dir = str(
                    (output_dir_abs / f"xdmf_sample_{sample_id:04d}"
                     ).relative_to(workdir_abs)).replace('\\', '/')
                python_args.extend(['--save_xdmf', '--xdmf_dir', xdmf_dir])

            if self.mpi_np > 1:
                run_cmd = (f'mpirun -np {self.mpi_np} python3 -u '
                           + ' '.join(python_args))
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
                print(f"  [OK] Sample {sample_id:4d} | {elapsed:5.1f}s | "
                      f"{t_max_str}")
                return (sample_id, True, elapsed)
            else:
                print(f"  [FAIL] Sample {sample_id:4d} | "
                      f"exit={result.returncode}")
                err_log = output_dir_abs / \
                    f"error_sample_{sample_id:04d}.log"
                with open(err_log, 'w', encoding='utf-8') as f:
                    f.write(f"STDOUT:\n"
                            f"{result.stdout[-3000:] if result.stdout else ''}"
                            f"\n")
                    f.write(f"STDERR:\n"
                            f"{result.stderr[-3000:] if result.stderr else ''}"
                            f"\n")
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
def merge_all_samples(output_dir, sample_ids):
    """Merge all completed samples into a single validation H5 file."""
    import h5py
    output_dir = Path(output_dir)
    out_path = output_dir / "heat_2d_validation.h5"
    print(f"  Merging {len(sample_ids)} samples -> {out_path}")

    merged_count = 0
    with h5py.File(out_path, 'w') as f_out:
        for sid in sorted(sample_ids):
            sample_file = output_dir / f"sample_{sid:04d}.h5"
            if not sample_file.exists():
                print(f"    [WARN] Missing: {sample_file}")
                continue
            with h5py.File(sample_file, 'r') as f_in:
                src_key = list(f_in.keys())[0]
                dst_key = f'simulation_{merged_count:04d}'
                f_in.copy(src_key, f_out, name=dst_key)
                merged_count += 1
    print(f"    -> {merged_count}/{len(sample_ids)} samples merged")
    return merged_count > 0


# ============================================================
# Main
# ============================================================
def generate_all_params(args, fixed, rng):
    """Generate parameter dicts for all requested validation types."""
    all_params = []
    sample_id = 0

    type_configs = [
        ('simul', args.n_simul, generate_simul_params),
        ('seqml', args.n_seqml, generate_seqml_params),
    ]

    for type_name, count, gen_func in type_configs:
        if count <= 0:
            continue
        print(f"\n  Generating {count} '{type_name}' samples...")
        for i in range(count):
            params = gen_func(i, args, fixed, rng)
            params['sample_id'] = sample_id
            params['_val_type'] = type_name
            all_params.append(params)
            sample_id += 1

    return all_params


def main():
    parser = argparse.ArgumentParser(
        description='Validation Database Generator v2 for 2D Heat Diffusion '
                    '(2 types: simul, seqml)')

    # Output / infrastructure
    parser.add_argument('--output_dir', type=str, default='db_validation')
    parser.add_argument('--n_containers', type=int, default=4)
    parser.add_argument('--docker_image', type=str,
                        default='dolfinx/dolfinx:stable')
    parser.add_argument('--mpi_np', type=int, default=1)
    parser.add_argument('--dt_save', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=999)
    parser.add_argument('--workdir_host', type=str, default=None,
                        help='Host path to mount as /root/workdir inside Docker. '
                             'Must contain BOTH the generator scripts and the '
                             'output_dir. Defaults to Path.cwd().')

    # Per-type sample counts
    parser.add_argument('--n_simul', type=int, default=10)
    parser.add_argument('--n_seqml', type=int, default=10)


    # Simul params
    parser.add_argument('--simul_n_lines', type=str, default='4',
                        help='Number of simultaneous lines range (lo,hi)')
    parser.add_argument('--simul_speed', type=str, default='5',
                        help='Simultaneous lines speed range in mm/s (lo,hi)')
    parser.add_argument('--simul_angle', type=str, default='0,180',
                        help='Line angle range in degrees (lo,hi)')

    # SeqML params
    parser.add_argument('--seqml_n_lines', type=str, default='4',
                        help='Number of lines per set range (lo,hi)')
    parser.add_argument('--seqml_speed', type=str, default='5',
                        help='SeqML torch speed range in mm/s (lo,hi)')
    parser.add_argument('--seqml_angle', type=str, default='0,180',
                        help='Set A angle range in degrees (lo,hi)')
    parser.add_argument('--seqml_jump_time', type=str, default='5',
                        help='Jump time between lines in seconds (lo,hi)')

    # Plate params
    parser.add_argument('--plate_area', type=str, default='300000,300000',
                        help='Plate area range in mm^2 (lo,hi)')
    parser.add_argument('--plate_ratio', type=str, default='0.3,0.3',
                        help='Plate aspect ratio range (lo,hi)')

    # Fixed heat source params
    parser.add_argument('--sigma', type=float, default=10.0,
                        help='Heat source sigma in mm')
    parser.add_argument('--Q_peak', type=float, default=0.8,
                        help='Peak heat flux in W/mm^2')
    parser.add_argument('--mesh_size', type=float, default=3.0,
                        help='Mesh element size in mm')

    args = parser.parse_args()

    # Compute derived values
    fixed = get_fixed_params(args)
    rng = np.random.default_rng(args.seed)

    total = args.n_simul + args.n_seqml

    print(f"{'=' * 60}")
    print(f"VALIDATION DATABASE GENERATOR v2 for 2D Heat Diffusion")
    print(f"{'=' * 60}")
    print(f"  Output:     {args.output_dir}")
    print(f"  Containers: {args.n_containers}")
    print(f"  Total:      {total} samples")
    print(f"  Seed:       {args.seed}")
    print(f"  ---")
    print(f"  Types:")
    print(f"    simul: {args.n_simul}  (n_lines={args.simul_n_lines}, "
          f"angle={args.simul_angle}deg, v={args.simul_speed}mm/s)")
    print(f"    seqml: {args.n_seqml}  (n_lines/set={args.seqml_n_lines}, "
          f"angle_A={args.seqml_angle}deg, "
          f"jump={args.seqml_jump_time}s, v={args.seqml_speed}mm/s)")
    print(f"  ---")
    print(f"  Fixed: sigma={fixed['sigma']}mm, Q_peak={args.Q_peak}W/mm2, "
          f"P={fixed['P']:.1f}W")
    print(f"  Cooling: {fixed['cooling_time']}s")
    print(f"  Mesh: {fixed['mesh_size']}mm, dt_save={fixed['dt_save']}s")
    print(f"  Plate area: {args.plate_area}mm2, ratio: {args.plate_ratio}")
    print(f"{'=' * 60}")

    if total == 0:
        print("\n[INFO] No samples requested. Exiting.")
        return

    # Step 1: Generate all parameters
    print(f"\n[1/3] Generating parameters for {total} validation samples...")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_params = generate_all_params(args, fixed, rng)

    type_counts = {}
    for p in all_params:
        vt = p.get('_val_type', 'unknown')
        type_counts[vt] = type_counts.get(vt, 0) + 1
    print(f"\n  Type distribution: {type_counts}")
    print(f"  Total: {len(all_params)} samples")

    # Step 2: Check existing and run Docker
    print(f"\n[2/3] Checking existing samples and running simulations...")
    pending = []
    for p in all_params:
        sid = p['sample_id']
        h5_file = output_dir / f"sample_{sid:04d}.h5"
        if h5_file.exists():
            print(f"  [SKIP] Sample {sid} ({p['_val_type']})")
        else:
            pending.append(p)

    skipped = len(all_params) - len(pending)
    print(f"  Pending: {len(pending)}, Skipped: {skipped}")

    if pending:
        print(f"\n  Running {len(pending)} samples in "
              f"{args.n_containers} parallel containers...")
        print(f"  {'=' * 50}")

        manager = DockerContainerManager(
            n_containers=args.n_containers,
            image=args.docker_image,
            workdir_host=args.workdir_host or str(Path.cwd()),
            mpi_np=args.mpi_np,
        )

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
                    manager.run_sample, sid, p, str(output_dir), False)
                futures[future] = sid

            for future in as_completed(futures):
                if _shutdown_requested:
                    break
                try:
                    result = future.result()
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
                          f"ETA: {eta / 60:.1f}min")

        print(f"\n  {'=' * 50}")
        print(f"  Complete: {success} OK, {fail} FAIL, "
              f"{time.time() - t_start:.1f}s total")
    else:
        print("\n  [OK] All samples already exist!")

    # Step 3: Merge
    print(f"\n[3/3] Merging into validation H5 file...")
    sample_ids = [p['sample_id'] for p in all_params]
    merge_ok = merge_all_samples(str(output_dir), sample_ids)

    # Clean up temp params
    temp_dir = output_dir / "temp_params"
    if temp_dir.exists():
        import shutil
        shutil.rmtree(temp_dir, ignore_errors=True)

    if merge_ok:
        print(f"\n{'=' * 60}")
        print(f"SUCCESS!")
        print(f"  Validation: {args.output_dir}/heat_2d_validation.h5")
        print(f"{'=' * 60}")
    else:
        print(f"\n[ERROR] Merge failed or no samples completed!")
        sys.exit(1)


if __name__ == "__main__":
    main()
