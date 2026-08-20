"""
Parallel Docker Database Generator for 3D Stiffened Panel Heat Diffusion.

Stiffened panel geometry: base plate + longitudinal flat-bar stiffeners + transverse frames.
Heating on top surface (opposite to stiffeners), flame-straightening order
(thickest member first):
  Phase 1a: along frame lines      (deepest members)
  Phase 1b: along stiffener lines  (shallower members)
  Phase 2 : between-bay midlines   (plate only)

Per-line-type speed ranges:
  on_stiffener: slow  (more mass below)
  on_frame:     slowest (thickest member)
  between_bay:  fastest (thin plate only)

LHS Parameters (11D):
  ratio, n_long, n_trans, h_web_long_frac, h_web_trans_frac,
  speed_stiff, speed_frame, speed_bay, Q_peak, cooling_time, jump_time

Usage:
    python database_generator_stiffened_3d.py \\
        --output_dir db_stiffened_3d --n_train 50 --n_val 10 --n_containers 4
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
# Speed Ranges per Line Type [mm/s]
# ============================================================
SPEED_RANGES = {
    # Paper Sec. 4.1: torch speed fixed at 5 mm/s (lower bound of the training
    # range) for every heating line, maximizing heat input per unit length.
    'on_stiffener': (5.0, 5.0),
    'on_frame':     (5.0, 5.0),
    'between_bay':  (5.0, 5.0),
}


# ============================================================
# LHS Parameter Ranges (11D)
# ============================================================
PARAM_RANGES = {
    'ratio':            (0.5,   0.5,   'float'),  # plate aspect Ly/Lx
    'n_long':           (3,     3,     'int'),    # longitudinal stiffeners
    'n_trans':          (2,     2,     'int'),    # transverse frames
    'h_web_long_frac':  (0.7,   0.7,   'float'),  # h_web_long / (Ly/(n_long+1))
    'h_web_trans_frac': (0.5,   0.5,   'float'),  # h_web_trans / (Lx/(n_trans+1))
    'speed_stiff':      (SPEED_RANGES['on_stiffener'][0],
                         SPEED_RANGES['on_stiffener'][1], 'float'),
    'speed_frame':      (SPEED_RANGES['on_frame'][0],
                         SPEED_RANGES['on_frame'][1],     'float'),
    'speed_bay':        (SPEED_RANGES['between_bay'][0],
                         SPEED_RANGES['between_bay'][1],  'float'),
    'Q_peak':           (14.0,  14.0,  'float'),  # W/mm^2
    'cooling_time':     (100.0, 100.0, 'float'),  # s (paper: extended 30->100 s)
    'jump_time':        (1.0,   8.0,  'float'),  # s, inter-line reposition
}

FIXED_PARAMS = {
    'area':         180000.0,   # mm^2 (plate area; overridden per scale, 90k/180k)
    'Lz':           12.0,       # mm (plate thickness)
    't_web_long':   9.0,        # mm (stiffener web thickness)
    't_web_trans':  9.0,        # mm (frame web thickness)
    'sigma':        10.0,       # mm (Gaussian sigma)
    'sigma_z':      5.0,        # mm (z-depth sigma)
    'mesh_size':    3.0,        # mm
    'T_ambient':    25.0,       # C
    'ramp_time':    2.0,        # s
    'dt_initial':   0.0001,
    'dt_min':       1e-5,
    'dt_max_weld':  0.1,
    'dt_max_cool':  0.1,
    'I_opt':        6,
    'I_max':        10,
}


# ============================================================
# Waypoint Generation for Stiffened Panel
# ============================================================
def generate_stiffened_waypoints(
    Lx, Ly, n_long, n_trans,
    speed_stiff, speed_frame, speed_bay,
    ramp_time=2.0, jump_time=5.0,
    seed=42,
):
    """Generate 6D waypoints for stiffened panel line heating.

    Heating order follows flame-straightening practice (thickest first):
      Phase 1a: on-frame    (Y-dir, deepest members)
      Phase 1b: on-stiffener (X-dir, shallower members)
      Phase 2 : between-bay  (Y-dir, plate only)

    Each line gets its type-specific speed.
    Additional per-line variation via seed.
    """
    rng = np.random.default_rng(seed)

    spacing_long = Ly / (n_long + 1)
    spacing_trans = Lx / (n_trans + 1)

    y_stiff = [spacing_long * (i + 1) for i in range(n_long)]
    x_frame = [spacing_trans * (j + 1) for j in range(n_trans)]

    x_boundaries = [0.0] + x_frame + [Lx]
    x_between = [(x_boundaries[k] + x_boundaries[k + 1]) / 2.0
                 for k in range(len(x_boundaries) - 1)]

    lines = []

    # Phase 1a: On-frame (Y-direction)  -- thickest/deepest members first
    for j, x in enumerate(x_frame):
        speed = speed_frame * rng.uniform(0.9, 1.1)
        speed = np.clip(speed, *SPEED_RANGES['on_frame'])
        lines.append({
            'type': 'on_frame', 'phase': 1,
            'label': f'frame_{j+1}',
            'start': (x, 0.0), 'end': (x, Ly),
            'direction': 'Y', 'length': Ly, 'speed': float(speed),
        })

    # Phase 1b: On-stiffener (X-direction)  -- shallower members second
    for i, y in enumerate(y_stiff):
        # Add small per-line variation (+-10%)
        speed = speed_stiff * rng.uniform(0.9, 1.1)
        speed = np.clip(speed, *SPEED_RANGES['on_stiffener'])
        lines.append({
            'type': 'on_stiffener', 'phase': 1,
            'label': f'stiff_{i+1}',
            'start': (0.0, y), 'end': (Lx, y),
            'direction': 'X', 'length': Lx, 'speed': float(speed),
        })

    # Phase 2: Between-frame (Y-direction)
    for k, x in enumerate(x_between):
        speed = speed_bay * rng.uniform(0.9, 1.1)
        speed = np.clip(speed, *SPEED_RANGES['between_bay'])
        lines.append({
            'type': 'between_bay', 'phase': 2,
            'label': f'bay_{k+1}',
            'start': (x, 0.0), 'end': (x, Ly),
            'direction': 'Y', 'length': Ly, 'speed': float(speed),
        })

    # Build 6D waypoints
    waypoints = []
    current_time = 0.0

    for li, line in enumerate(lines):
        sx, sy = line['start']
        ex, ey = line['end']
        speed = line['speed']
        length = line['length']
        travel_time = length / speed

        dx = ex - sx
        dy = ey - sy
        dist = np.sqrt(dx**2 + dy**2)
        dir_x, dir_y = dx / dist, dy / dist
        vx, vy = dir_x * speed, dir_y * speed

        ramp_dist = min(speed * ramp_time, length / 4.0)
        ramp_t = ramp_dist / speed

        rx, ry = sx + dir_x * ramp_dist, sy + dir_y * ramp_dist
        dx_end = ex - dir_x * ramp_dist
        dy_end = ey - dir_y * ramp_dist

        # WP1: start (inactive)
        waypoints.append([current_time, sx, sy, vx, vy, 0.0])
        # WP2: ramp-up done (active)
        current_time += ramp_t
        waypoints.append([current_time, rx, ry, vx, vy, 1.0])
        # WP3: ramp-down start (active)
        current_time += travel_time - 2 * ramp_t
        waypoints.append([current_time, dx_end, dy_end, vx, vy, 1.0])
        # WP4: end (inactive)
        current_time += ramp_t
        waypoints.append([current_time, ex, ey, vx, vy, 0.0])

        line['t_start'] = waypoints[-4][0]
        line['t_end'] = current_time

        # Jump to next line
        if li < len(lines) - 1:
            current_time += jump_time
            next_sx, next_sy = lines[li + 1]['start']
            waypoints.append([current_time, next_sx, next_sy, 0.0, 0.0, 0.0])

    return waypoints, lines, current_time


# ============================================================
# Parameter Generation
# ============================================================
def generate_params_list(n_samples, args, seed=42):
    """Generate stiffened panel simulation parameters via 10D LHS."""
    if n_samples == 0:
        return []

    param_names = list(PARAM_RANGES.keys())
    n_dims = len(param_names)
    lhs = lhs_sample(n_samples, n_dims=n_dims, seed=seed)
    rng = np.random.default_rng(seed + 1000)

    area     = float(getattr(args, 'area', None) or FIXED_PARAMS['area'])
    Lz       = float(getattr(args, 'Lz', None) or FIXED_PARAMS['Lz'])
    sigma    = FIXED_PARAMS['sigma']
    sigma_z  = FIXED_PARAMS['sigma_z']
    mesh_size = FIXED_PARAMS['mesh_size']
    t_web_long  = FIXED_PARAMS['t_web_long']
    t_web_trans = FIXED_PARAMS['t_web_trans']
    ramp_time   = FIXED_PARAMS['ramp_time']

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
        n_long        = int(sampled['n_long'])
        n_trans       = int(sampled['n_trans'])
        h_frac_long   = float(sampled['h_web_long_frac'])
        h_frac_trans  = float(sampled['h_web_trans_frac'])
        speed_stiff   = float(sampled['speed_stiff'])
        speed_frame   = float(sampled['speed_frame'])
        speed_bay     = float(sampled['speed_bay'])
        Q_peak        = float(sampled['Q_peak'])
        cooling_time  = float(sampled['cooling_time'])
        jump_time     = float(sampled['jump_time'])

        # Plate dimensions
        Lx = float(np.sqrt(area / ratio))
        Ly = float(np.sqrt(area * ratio))

        # Stiffener heights from spacing fractions
        spacing_long = Ly / (n_long + 1)
        spacing_trans = Lx / (n_trans + 1)
        h_web_long = float(h_frac_long * spacing_long)
        h_web_trans = float(h_frac_trans * spacing_trans)

        # Clamp heights to reasonable range
        h_web_long = max(20.0, min(150.0, h_web_long))
        h_web_trans = max(30.0, min(200.0, h_web_trans))

        # Power
        P = float(Q_peak * 2.0 * np.pi * sigma**2)

        mesh_seed = int(rng.integers(1, 1000000))

        # Generate waypoints
        waypoints, wp_lines, T_weld_end = generate_stiffened_waypoints(
            Lx=Lx, Ly=Ly,
            n_long=n_long, n_trans=n_trans,
            speed_stiff=speed_stiff,
            speed_frame=speed_frame,
            speed_bay=speed_bay,
            ramp_time=ramp_time,
            jump_time=jump_time,
            seed=seed + i * 7,
        )

        x0 = waypoints[0][1] if waypoints else Lx / 2
        y0 = waypoints[0][2] if waypoints else Ly / 2

        T_sim_end = T_weld_end + cooling_time
        n_total_lines = len(wp_lines)

        # Stiffener geometry dict
        stiffeners = {
            'n_long': n_long,
            'h_web_long': h_web_long,
            't_web_long': t_web_long,
            'n_trans': n_trans,
            'h_web_trans': h_web_trans,
            't_web_trans': t_web_trans,
        }

        corner_points = [[0.0, 0.0], [Lx, 0.0], [Lx, Ly], [0.0, Ly]]

        params_list.append({
            'Lx': Lx, 'Ly': Ly, 'Lz': Lz,
            'nz': max(2, int(np.round(Lz / mesh_size))),
            'corner_points': corner_points,
            'stiffeners': stiffeners,
            'mesh_size': mesh_size,
            'mesh_seed': mesh_seed,
            'x0': x0, 'y0': y0,
            'P': P,
            'sigma': sigma,
            'sigma_z': sigma_z,
            'torch_speed': speed_stiff,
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
            'n_lines': n_total_lines,
            'n_lines_actual': n_total_lines,
            'line_spacing': 0.0,
            'line_angle': 0.0,
            'cooling_time': cooling_time,
            'T_weld_end': T_weld_end,
            'T_sim_end': T_sim_end,
            'total_heated_distance': sum(l['length'] for l in wp_lines),
            'line_lengths': [l['length'] for l in wp_lines],
            # LHS meta
            '_ratio': ratio,
            '_n_long': n_long,
            '_n_trans': n_trans,
            '_h_web_long': h_web_long,
            '_h_web_trans': h_web_trans,
            '_speed_stiff': speed_stiff,
            '_speed_frame': speed_frame,
            '_speed_bay': speed_bay,
            '_Q_peak': Q_peak,
            '_line_speeds': [l['speed'] for l in wp_lines],
            '_line_types': [l['type'] for l in wp_lines],
        })

        print(f"  Sample {i:3d}: {Lx:.0f}x{Ly:.0f}x{Lz:.0f}mm (r={ratio:.2f}), "
              f"stiff={n_long}L+{n_trans}T, h_L={h_web_long:.0f} h_T={h_web_trans:.0f}, "
              f"{n_total_lines} lines, v=[{speed_stiff:.1f}/{speed_frame:.1f}/{speed_bay:.1f}]")

    return params_list


# ============================================================
# Docker Container Manager (reused from rect_3d)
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
            return f"fenicsx-stiff-{sample_id:04d}-{ts}"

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
        out_path = output_dir / f"heat_3d_stiffened_{split}.h5"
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

    print(f"\n[2/4] Checking existing samples...")
    pending = []
    for p in all_params:
        sid = p['sample_id']
        h5_file = output_dir / f"sample_{sid:04d}.h5"
        if h5_file.exists():
            print(f"  [SKIP] Sample {sid}")
        else:
            pending.append(p)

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
        description='3D Stiffened Panel Heat Diffusion DB Generator')

    parser.add_argument('--output_dir', type=str, default='db_stiffened_3d')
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
    parser.add_argument('--area', type=float, default=None,
                        help='Plate area in mm^2 (default: FIXED_PARAMS='
                             '180000, the 10x-scale panel; the 5x-scale '
                             'panel uses 90000).')
    parser.add_argument('--Lz', type=float, default=None,
                        help='Plate thickness in mm (default: FIXED_PARAMS=12).')

    args = parser.parse_args()

    print(f"{'='*65}")
    print(f"3D STIFFENED PANEL HEAT DIFFUSION DB GENERATOR")
    print(f"{'='*65}")
    print(f"  Output:     {args.output_dir}")
    print(f"  Train:      {args.n_train} samples")
    print(f"  Val:        {args.n_val} samples")
    print(f"  Containers: {args.n_containers}")
    print(f"  LHS ({len(PARAM_RANGES)}D):")
    for name, (lo, hi, ptype) in PARAM_RANGES.items():
        print(f"    {name:22s}: [{lo}, {hi}] ({ptype})")
    print(f"  Fixed:")
    for name, val in FIXED_PARAMS.items():
        print(f"    {name:22s}: {val}")
    print(f"  Speed ranges:")
    for ltype, (lo, hi) in SPEED_RANGES.items():
        print(f"    {ltype:22s}: [{lo}, {hi}] mm/s")
    print(f"{'='*65}")

    success = generate_database(args)

    if success:
        print(f"\n{'='*65}")
        print(f"SUCCESS!")
        print(f"  Train: {args.output_dir}/heat_3d_stiffened_train.h5")
        print(f"  Val:   {args.output_dir}/heat_3d_stiffened_val.h5")
        print(f"{'='*65}")
    else:
        print(f"\n[ERROR] Generation failed!")
        sys.exit(1)


if __name__ == "__main__":
    main()
