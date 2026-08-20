"""
Tet-mesh valence optimization by edge flips + vertex relocation.

Used two ways:
- As a library: thermal_solver_3d.py imports TetMesh / optimize_mesh to
  optimize the gmsh mesh in-place before the FEM solve.
- As a CLI post-processor over an existing database directory:
  optimizes each sample_*.msh (written to *_optimized.msh) and stores the
  optimized edge_index/elements under separate HDF5 keys (temperature and
  the other FEM data are left untouched).

Usage:
    python post_optimize_meshes.py --db_dir db_3d_rect_XXXXXXXX
    python post_optimize_meshes.py --db_dir db_3d_rect_XXXXXXXX --val_target 30 --gamma_min 0.4
"""
import argparse
import glob
import os
import time
import numpy as np
import gmsh
import h5py
import heapq
from itertools import combinations


# ── Parameters ───────────────────────────────────────────────────────

VAL_TARGET = 30
GAMMA_MIN  = 0.4
MAX_K      = 8


# ── Geometry ─────────────────────────────────────────────────────────

def tet_vol_signed(coords, n0, n1, n2, n3):
    p0, p1, p2, p3 = coords[n0], coords[n1], coords[n2], coords[n3]
    return np.dot(p1 - p0, np.cross(p2 - p0, p3 - p0)) / 6.0


def scalar_gamma(coords, n0, n1, n2, n3):
    p = coords[[n0, n1, n2, n3]]
    d1 = p[1]-p[0]; d2 = p[2]-p[0]; d3 = p[3]-p[0]
    cr = np.cross(d2, d3)
    V6 = abs(float(d1 @ cr))
    if V6 < 1e-28: return 0.0
    A2 = (np.linalg.norm(np.cross(d1, d2))
          + np.linalg.norm(np.cross(d1, d3))
          + np.linalg.norm(cr)
          + np.linalg.norm(np.cross(p[2]-p[1], p[3]-p[1])))
    r = V6 / max(A2, 1e-30)
    a11=2*(d1@d1); a12=2*(d1@d2); a13=2*(d1@d3)
    a22=2*(d2@d2); a23=2*(d2@d3); a33=2*(d3@d3)
    b1=d1@d1; b2=d2@d2; b3=d3@d3
    det = float(a11*(a22*a33-a23**2)-a12*(a12*a33-a23*a13)+a13*(a12*a23-a22*a13))
    if abs(det) < 1e-28: return 0.0
    x=(b1*(a22*a33-a23**2)-a12*(b2*a33-a23*b3)+a13*(b2*a23-a22*b3))/det
    y=(a11*(b2*a33-a23*b3)-b1*(a12*a33-a23*a13)+a13*(a12*b3-b2*a13))/det
    z=(a11*(a22*b3-b2*a23)-a12*(a12*b3-b2*a13)+b1*(a12*a23-a22*a13))/det
    cc = x*d1+y*d2+z*d3
    R = float(np.linalg.norm(cc))
    if R < 1e-28: return 0.0
    return 3.0*r/R


# ── TetMesh ──────────────────────────────────────────────────────────

class TetMesh:
    def __init__(self, coords, tet_list):
        self.coords = coords
        self.tets = {}
        self.node2tets = {}
        self.edge2tets = {}
        self._next = len(tet_list)
        for i, t in enumerate(tet_list):
            self._reg(i, t)

    def _reg(self, ti, tet):
        self.tets[ti] = tuple(tet)
        for n in tet:
            self.node2tets.setdefault(n, set()).add(ti)
        for e in combinations(sorted(tet), 2):
            self.edge2tets.setdefault(e, set()).add(ti)

    def _unreg(self, ti):
        tet = self.tets.pop(ti)
        for n in tet:
            self.node2tets[n].discard(ti)
        for e in combinations(sorted(tet), 2):
            s = self.edge2tets.get(e)
            if s:
                s.discard(ti)
                if not s: del self.edge2tets[e]

    def _add(self, tet):
        ti = self._next; self._next += 1
        self._reg(ti, tet)

    def val(self, n):
        return len(self.node2tets.get(n, ()))

    def stats(self):
        vs = np.array([len(s) for s in self.node2tets.values()])
        return vs.max(), int((vs > 30).sum()), len(self.tets)

    def edge_ring(self, edge):
        a, b = edge
        ts = self.edge2tets.get(edge)
        if ts is None or len(ts) < 3: return None
        ti_list = list(ts); k = len(ti_list)
        tet_opps = {}
        for ti in ti_list:
            opp = [n for n in self.tets[ti] if n != a and n != b]
            if len(opp) != 2: return None
            tet_opps[ti] = tuple(opp)
        used = {ti_list[0]}
        o1, o2 = tet_opps[ti_list[0]]
        ring = [o1]; cur = o2
        for _ in range(k - 1):
            ring.append(cur); found = False
            for ti in ti_list:
                if ti in used: continue
                p, q = tet_opps[ti]
                if p == cur: used.add(ti); cur = q; found = True; break
                elif q == cur: used.add(ti); cur = p; found = True; break
            if not found: return None
        if cur != ring[0]: return None
        return ring

    def _detect_boundary_nodes(self):
        """Nodes of surface faces (faces belonging to exactly one tet) = boundary."""
        if hasattr(self, '_bnd_set'):
            return self._bnd_set
        face_count = {}
        for ti, tet in self.tets.items():
            for face in combinations(tet, 3):
                f = tuple(sorted(face))
                face_count[f] = face_count.get(f, 0) + 1
        self._bnd_set = set()
        for f, c in face_count.items():
            if c == 1:
                self._bnd_set.update(f)
        return self._bnd_set

    def relocate_node(self, node, iterations=5):
        tis = list(self.node2tets.get(node, ()))
        if not tis: return False
        # boundary nodes must not move (preserves the geometry)
        if node in self._detect_boundary_nodes():
            return False
        neighbors = set()
        for ti in tis:
            if ti in self.tets: neighbors.update(self.tets[ti])
        neighbors.discard(node)
        if not neighbors: return False

        def min_gamma_at(pos):
            old = self.coords[node].copy(); self.coords[node] = pos
            g_min = 1.0
            for ti in tis:
                if ti not in self.tets: continue
                if tet_vol_signed(self.coords, *self.tets[ti]) < 1e-15:
                    self.coords[node] = old; return -1.0
                g_min = min(g_min, scalar_gamma(self.coords, *self.tets[ti]))
            self.coords[node] = old; return g_min

        orig_pos = self.coords[node].copy()
        best_g = min_gamma_at(orig_pos); best_pos = orig_pos.copy()
        centroid = np.mean(self.coords[list(neighbors)], axis=0)
        for i in range(iterations):
            alpha = (i + 1) / iterations
            candidate = (1-alpha)*orig_pos + alpha*centroid
            g = min_gamma_at(candidate)
            if g > best_g: best_g = g; best_pos = candidate.copy()
        if best_g > min_gamma_at(orig_pos) + 1e-6:
            self.coords[node] = best_pos; return True
        return False

    def edge_flip(self, edge, max_allowed):
        a, b = edge
        ring = self.edge_ring(edge)
        if ring is None: return None
        k = len(ring)
        if k < 3 or k > MAX_K: return None

        old_tis = list(self.edge2tets[edge])
        old_counts = {}
        for ti in old_tis:
            for n in self.tets[ti]: old_counts[n] = old_counts.get(n, 0) + 1

        co = self.coords
        for ci in sorted(range(k), key=lambda i: self.val(ring[i])):
            p0 = ring[ci]; new_tets = []; valid = True; gamma_ok = True
            for j in range(1, k-1):
                pi = ring[(ci+j)%k]; pj = ring[(ci+j+1)%k]
                for apex in (a, b):
                    t = (apex, p0, pi, pj)
                    v = tet_vol_signed(co, *t)
                    if v < 0: t = (apex, p0, pj, pi); v = -v
                    if v < 1e-15: valid = False; break
                    if scalar_gamma(co, *t) < GAMMA_MIN: gamma_ok = False
                    new_tets.append(t)
                if not valid: break
            if not valid: continue

            nc = {}
            for t in new_tets:
                for n in t: nc[n] = nc.get(n, 0) + 1
            ok = True
            for n in set(list(old_counts) + list(nc)):
                if self.val(n) - old_counts.get(n,0) + nc.get(n,0) >= max_allowed:
                    ok = False; break
            if not ok: continue

            # cavity convexity check: volume must be preserved by the flip
            # (a non-convex cavity gives a volume mismatch -> overlaps + voids)
            old_vol = sum(abs(tet_vol_signed(co, *self.tets[ti]))
                         for ti in old_tis)
            new_vol = sum(abs(tet_vol_signed(co, *t)) for t in new_tets)
            if abs(new_vol - old_vol) > 1e-6 * old_vol:
                continue

            if gamma_ok:
                affected = set(old_counts.keys())
                for ti in old_tis: self._unreg(ti)
                for t in new_tets: self._add(t); affected.update(t)
                return affected

            # gamma fail → try flip + relocation
            old_data = [(ti, self.tets[ti]) for ti in old_tis]
            old_p0 = co[p0].copy()
            for ti in old_tis: self._unreg(ti)
            added = []
            for t in new_tets:
                ti_n = self._next; self._add(t); added.append(ti_n)

            if self.relocate_node(p0):
                if all(scalar_gamma(co, *self.tets[ti2]) >= GAMMA_MIN
                       for ti2 in added if ti2 in self.tets):
                    affected = set(old_counts.keys())
                    for t in new_tets: affected.update(t)
                    affected.add(p0)
                    return affected

            co[p0] = old_p0
            for ti2 in added:
                if ti2 in self.tets: self._unreg(ti2)
            for ti, tet in old_data: self._reg(ti, tet)

        return None


# ── Optimization ─────────────────────────────────────────────────────

def optimize_mesh(mesh, target):
    heap = [(-mesh.val(n), n) for n in mesh.node2tets if mesh.val(n) > target]
    heapq.heapify(heap)
    total = 0
    while heap:
        neg_v, node = heapq.heappop(heap)
        cur_v = mesh.val(node)
        if cur_v != -neg_v or cur_v <= target: continue
        any_flip = True
        while any_flip and mesh.val(node) > target:
            any_flip = False; cur_v = mesh.val(node)
            edges = set()
            for ti in list(mesh.node2tets.get(node, ())):
                if ti not in mesh.tets: continue
                for n2 in mesh.tets[ti]:
                    if n2 != node: edges.add((min(node, n2), max(node, n2)))
            for e in sorted(edges, key=lambda e: len(mesh.edge2tets.get(e, ()))):
                affected = mesh.edge_flip(e, max_allowed=cur_v)
                if affected is not None:
                    total += 1; any_flip = True
                    for an in affected:
                        av = mesh.val(an)
                        if av > target: heapq.heappush(heap, (-av, an))
                    break
    return total


# ── I/O ──────────────────────────────────────────────────────────────

def load_msh(path):
    gmsh.initialize()
    gmsh.option.setNumber('General.Terminal', 0)
    gmsh.open(path)
    tags, nc, _ = gmsh.model.mesh.getNodes()
    coords = np.array(nc).reshape(-1, 3)
    t2i = {int(t): i for i, t in enumerate(tags)}
    ets, _, ens = gmsh.model.mesh.getElements(dim=3)
    tets = []
    for et, en in zip(ets, ens):
        if et == 4:
            for row in np.array(en, dtype=int).reshape(-1, 4):
                tets.append(tuple(t2i[int(n)] for n in row))
    gmsh.finalize()
    return coords, tets


def save_msh(path, coords, tets):
    with open(path, 'w') as f:
        f.write('$MeshFormat\n2.2 0 8\n$EndMeshFormat\n')
        nn = len(coords)
        f.write(f'$Nodes\n{nn}\n')
        for i in range(nn):
            f.write(f'{i+1} {coords[i,0]:.15g} {coords[i,1]:.15g} {coords[i,2]:.15g}\n')
        f.write('$EndNodes\n')
        ne = len(tets)
        f.write(f'$Elements\n{ne}\n')
        for i, t in enumerate(tets):
            f.write(f'{i+1} 4 2 1 1 {t[0]+1} {t[1]+1} {t[2]+1} {t[3]+1}\n')
        f.write('$EndElements\n')


def compute_edge_index(tets_arr):
    """tet connectivity → unique edge index (2, E) for GNN."""
    edges = set()
    for tet in tets_arr:
        for i in range(4):
            for j in range(i+1, 4):
                a, b = int(tet[i]), int(tet[j])
                edges.add((min(a,b), max(a,b)))
    edges = sorted(edges)
    if not edges:
        return np.zeros((2, 0), dtype=np.int64)
    ei = np.array(edges, dtype=np.int64).T  # (2, E)
    # undirected: add reverse
    ei = np.concatenate([ei, ei[[1,0]]], axis=1)
    return ei


def update_h5(h5_path, coords, tets_arr):
    """Add the optimized edge_index to the h5 under separate keys.
    The original node_coords, elements, edge_index are left untouched
    (preserves the FEM data)."""
    edge_index_opt = compute_edge_index(tets_arr)
    with h5py.File(h5_path, 'r+') as f:
        for key in f.keys():
            if not key.startswith('simulation_'): continue
            grp = f[key]
            if 'mesh' not in grp: continue
            mg = grp['mesh']

            # store the optimized connectivity under separate keys
            for dname in ('edge_index_optimized', 'elements_optimized'):
                if dname in mg:
                    del mg[dname]
            mg.create_dataset('edge_index_optimized', data=edge_index_opt)
            mg.create_dataset('elements_optimized', data=tets_arr.astype(np.int64))


# ── Main ─────────────────────────────────────────────────────────────

def process_sample(msh_path, val_target, gamma_min):
    """Single sample: optimize mesh, update .msh and .h5."""
    global GAMMA_MIN
    GAMMA_MIN = gamma_min

    base = os.path.splitext(msh_path)[0]
    h5_path = base + '.h5'
    sample_name = os.path.basename(base)

    coords, tets = load_msh(msh_path)
    mesh = TetMesh(coords, tets)
    vmax_before, gt30_before, ne_before = mesh.stats()

    if vmax_before <= val_target:
        print(f"  {sample_name}: val_max={vmax_before} <= {val_target}, skip", flush=True)
        return vmax_before, vmax_before, 0

    t0 = time.time()
    n_flips = optimize_mesh(mesh, val_target)
    dt = time.time() - t0

    vmax_after, gt30_after, ne_after = mesh.stats()

    # save optimized mesh (separate file; the original .msh is preserved)
    final_tets = list(mesh.tets.values())
    tets_arr = np.array(final_tets, dtype=np.int64)
    opt_msh_path = msh_path.replace('.msh', '_optimized.msh')
    save_msh(opt_msh_path, mesh.coords, final_tets)

    # update h5 if exists
    if os.path.exists(h5_path):
        update_h5(h5_path, mesh.coords, tets_arr)

    print(f"  {sample_name}: val_max {vmax_before}->{vmax_after}  "
          f">30: {gt30_before}->{gt30_after}  "
          f"flips:{n_flips}  {dt:.1f}s", flush=True)

    return vmax_before, vmax_after, n_flips


def _worker(args_tuple):
    """Wrapper for ProcessPoolExecutor."""
    msh_path, val_target, gamma_min = args_tuple
    return process_sample(msh_path, val_target, gamma_min)


def main():
    parser = argparse.ArgumentParser(description='Post-optimize meshes in db directory')
    parser.add_argument('--db_dir', required=True, help='Database directory')
    parser.add_argument('--val_target', type=int, default=30, help='Target max valence')
    parser.add_argument('--gamma_min', type=float, default=0.4, help='Min gamma quality')
    parser.add_argument('--n_workers', type=int, default=0,
                        help='Parallel workers (0=auto, 1=sequential)')
    args = parser.parse_args()

    msh_files = sorted(glob.glob(os.path.join(args.db_dir, 'sample_*.msh')))
    # exclude _optimized.msh
    msh_files = [f for f in msh_files if '_optimized' not in f]
    if not msh_files:
        print(f"No sample_*.msh files found in {args.db_dir}")
        return

    n_workers = args.n_workers if args.n_workers > 0 else min(os.cpu_count(), len(msh_files))

    print(f"Post-optimizing {len(msh_files)} meshes in {args.db_dir}")
    print(f"  val_target={args.val_target}, gamma_min={args.gamma_min}, "
          f"workers={n_workers}")
    print(flush=True)

    t_total = time.time()
    tasks = [(f, args.val_target, args.gamma_min) for f in msh_files]

    if n_workers == 1:
        results = [_worker(t) for t in tasks]
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            results = list(pool.map(_worker, tasks))

    dt_total = time.time() - t_total
    vmax_befores = [r[0] for r in results]
    vmax_afters  = [r[1] for r in results]
    total_flips  = sum(r[2] for r in results)

    print(f"\nDone: {len(msh_files)} samples, {dt_total:.1f}s total "
          f"({n_workers} workers)")
    print(f"  val_max: {max(vmax_befores)} -> {max(vmax_afters)}")
    print(f"  mean val_max: {np.mean(vmax_befores):.1f} -> {np.mean(vmax_afters):.1f}")
    print(f"  total flips: {total_flips}", flush=True)


if __name__ == '__main__':
    main()
