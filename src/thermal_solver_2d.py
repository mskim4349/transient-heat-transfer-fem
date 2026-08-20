"""
2D Transient Heat Diffusion Solver using DOLFINx.

Simple 2D transient heat-diffusion solver for generating surrogate training
and validation data. Nonlinear material properties (C-Mn steel) + Gaussian
heat source + combined film-coefficient h_film(T) BC.

PDE:  ρ·cp(T)·∂T/∂t = ∇·(k(T)·∇T) + Q(x,y)
BC:   k(T)·∂T/∂n + h_film(T)·(T - T∞) = 0   (combined convection + radiation, Ghafouri 2020)
IC:   T(x,y,0) = T_ambient

Unit system: mm-based (W/(mm·K), tonne/mm³, etc.)

Usage:
    solver = ThermalSolver2D(params)
    results = solver.solve()
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Dict, Tuple, List

try:
    from mpi4py import MPI
    import dolfinx
    from dolfinx import fem, mesh, io, default_scalar_type
    from dolfinx.fem.petsc import LinearProblem
    import ufl
    from petsc4py import PETSc
    HAS_FENICS = True
except ImportError:
    HAS_FENICS = False
    print("[WARNING] DOLFINx not available. Install fenics-dolfinx to use this solver.")


# ============================================================
# C-Mn Steel Material Properties (Piecewise Linear, 9-point)
# Safe for all temperatures: clamped, never goes negative
# ============================================================

# Density [tonne/mm³]
CMN_RHO = 7.850e-6

# Breakpoints: C-Mn Steel 9-point data (0~1450°C)
_CMN_T  = [0.0, 100.0, 300.0, 450.0, 550.0, 600.0, 720.0, 800.0, 1450.0]
# k in W/(mm·K) = W/(m·K) × 1e-3
_CMN_k  = [51.9e-3, 51.1e-3, 46.1e-3, 41.05e-3, 37.5e-3,
           35.6e-3, 30.64e-3, 26.0e-3, 29.45e-3]
# cp in J/(kg·K)
_CMN_cp = [450.0, 499.2, 565.5, 630.5, 705.5, 773.3, 1080.4, 931.0, 437.93]


def _pwl_interp_scalar(T: float, T_bp: list, V_bp: list) -> float:
    """Piecewise linear interpolation (scalar version for FEM solver).
    Clamps to endpoint values outside [T_bp[0], T_bp[-1]].
    """
    T = float(T)
    if T <= T_bp[0]:
        return V_bp[0]
    if T >= T_bp[-1]:
        return V_bp[-1]
    # bisect to find segment
    for i in range(len(T_bp) - 1):
        if T_bp[i] <= T < T_bp[i + 1]:
            frac = (T - T_bp[i]) / (T_bp[i + 1] - T_bp[i])
            return V_bp[i] + frac * (V_bp[i + 1] - V_bp[i])
    return V_bp[-1]


def get_k(T_celsius: float) -> float:
    """Thermal conductivity k(T) [W/(mm·K)] -- C-Mn piecewise linear, 9 points."""
    return _pwl_interp_scalar(T_celsius, _CMN_T, _CMN_k)


def get_cp(T_celsius: float) -> float:
    """Specific heat cp(T) [J/(kg·K)] -- C-Mn piecewise linear, 9 points."""
    return _pwl_interp_scalar(T_celsius, _CMN_T, _CMN_cp)


# ============================================================
# Previous polynomial/Gaussian versions (kept for reference)
# ============================================================
# def get_k(T_celsius: float) -> float:
#     """Thermal conductivity k(T) [W/(mm·K)] -- C-Mn quadratic fit.
#     k(T) = (52.21 - 1.334e-2*T - 2.393e-5*T²) × 1e-3  [W/(mm·K)]
#     Valid: 0~800°C, R² = 0.9989
#     """
#     T = float(T_celsius)
#     return (52.21 - 1.334e-2 * T - 2.393e-5 * T**2) * 1e-3
#
# def get_cp(T_celsius: float) -> float:
#     """Specific heat cp(T) [J/(kg·K)] -- C-Mn cubic + Gaussian.
#     cp(T) = 455.23 + 0.3005*T + 4.193e-4*T² - 4.377e-7*T³
#             + 354.12 * exp(-(T-720.65)²/10264.58)
#     Gaussian peak at ~720°C = A1 phase transformation.
#     Valid: 0~1450°C, R² = 0.9992
#     """
#     T = float(T_celsius)
#     cp_poly = 455.23 + 0.3005 * T + 4.193e-4 * T**2 - 4.377e-7 * T**3
#     cp_gauss = 354.12 * np.exp(-((T - 720.65)**2) / 10264.5792)
#     return cp_poly + cp_gauss


def get_h_film_ufl(T):
    """Combined convection + radiation film coefficient h_film(T) [W/(mm²·K)].

    Ghafouri et al. (2020), Eq. 6 -- piecewise linear in T [°C]:
      h(T) = 0.0668 * T           [W/(m²·K)]   for T ≤ 500°C
      h(T) = 0.231 * T - 82.1     [W/(m²·K)]   for T > 500°C

    Converts to mm units (×1e-6).
    """
    s = 1e-6  # W/(m²·K) → W/(mm²·K)
    h_low = 0.0668 * s * T
    h_high = (0.231 * T - 82.1) * s
    h_expr = ufl.conditional(ufl.le(T, 500.0), h_low, h_high)
    h_expr = ufl.conditional(ufl.lt(T, 0.0), 0.0, h_expr)
    return h_expr


@dataclass
class SimulationParams:
    """2D Heat diffusion simulation parameters."""
    # Domain
    Lx: float = 100.0          # mm
    Ly: float = 100.0          # mm
    nx: int = 40               # mesh divisions in x
    ny: int = 40               # mesh divisions in y

    # Heat source (Gaussian, optionally moving)
    x0: float = 50.0           # start x [mm]
    y0: float = 50.0           # start y [mm]
    P: float = 2000.0          # power [W]
    sigma: float = 5.0         # Gaussian sigma [mm]
    torch_speed: float = 0.0   # heat source speed [mm/s] (0 = stationary)
    torch_angle: float = 0.0   # moving direction [degrees] (0 = +x direction)

    # Multi-line heat source (waypoints override torch_speed/torch_angle)
    # 6D waypoints: [[t, x, y, vx, vy, active], ...]
    waypoints: list = None     # None = use torch_speed/torch_angle mode
    n_lines: int = 1           # number of parallel heating lines
    line_spacing: float = 0.0  # perpendicular spacing between lines [mm]
    line_angle: float = 0.0    # heating direction [degrees]
    cooling_time: float = 50.0 # cooling after all lines complete [s]

    # Domain shape
    corner_points: list = None   # [[x1,y1],[x2,y2],[x3,y3],[x4,y4]] CCW ordered (None = rectangle)
    holes: list = None           # list of holes: [[[hx1,hy1],[hx2,hy2],...], ...] each CCW ordered

    # Multi-source heat (simultaneous heating)
    # List of waypoint lists for additional heat sources. Each has same 6D format.
    # If provided, _build_heat_source sums Gaussians from all sources.
    extra_waypoints: list = None  # [waypoints_source2, waypoints_source3, ...]

    # Unstructured mesh control (gmsh)
    mesh_size: float = 0.0       # characteristic element size [mm] (0 = auto from nx/ny)
    mesh_seed: int = 0           # gmsh random seed (0 = default, >0 = different mesh each sample)

    # Boundary conditions
    T_ambient: float = 25.0    # ambient temperature [°C]
    # h_film(T) = combined convection + radiation (Ghafouri 2020, Eq.6)
    # No separate h_conv / emissivity needed

    # Adaptive time stepping (ABAQUS-style)
    dt_save: float = 0.1        # mandatory time interval for data saving [s]
    dt_initial: float = 0.05    # initial timestep [s]
    dt_min: float = 1e-4        # minimum timestep [s]
    dt_max_weld: float = 0.1    # max dt during welding phase [s]
    dt_max_cool: float = 0.1    # max dt during cooling phase [s]
    t_heat_off: float = -1.0    # time to turn off heat source (-1 = always on)

    # ABAQUS-style adaptive control (iteration-based)
    I_opt: int = 4              # optimal Newton iterations (increase dt if <=)
    I_max: int = 10             # max Newton iterations (decrease dt if >= 0.8*)
    cutback_factor: float = 0.25   # dt reduction on convergence failure
    increase_factor: float = 1.5   # max dt increase factor on easy convergence
    decrease_factor: float = 0.75  # dt reduction on hard convergence
    max_cutbacks: int = 5          # max consecutive cutbacks before abort

    # Solver (Newton)
    max_newton_iter: int = 25    # max Newton iterations per timestep
    newton_tol: float = 2e-10    # relative correction tolerance (max|dT|/max|T|)


def order_points_ccw(points):
    """Order 4 points counterclockwise around their centroid."""
    pts = np.array(points)
    cx, cy = np.mean(pts[:, 0]), np.mean(pts[:, 1])
    angles = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)
    order = np.argsort(angles)
    return pts[order].tolist()


def is_convex_quad(pts):
    """Check if a CCW-ordered quadrilateral is strictly convex.

    Uses cross product of consecutive edge vectors.
    All cross products must have the same sign (positive for CCW).
    Also rejects degenerate quads (near-zero area or near-collinear vertices).
    """
    pts = np.array(pts)
    n = len(pts)
    if n != 4:
        return False

    cross_products = []
    for i in range(n):
        p0 = pts[i]
        p1 = pts[(i + 1) % n]
        p2 = pts[(i + 2) % n]
        e1 = p1 - p0
        e2 = p2 - p1
        cross = e1[0] * e2[1] - e1[1] * e2[0]
        cross_products.append(cross)

    # All cross products must be positive (CCW convex) and non-degenerate
    min_cross = min(cross_products)
    if min_cross < 1e-6:
        return False

    # Reject very thin quads: min angle < ~10 degrees
    for i in range(n):
        p0 = pts[i]
        p1 = pts[(i + 1) % n]
        p2 = pts[(i + 2) % n]
        e1 = p1 - p0
        e2 = p2 - p1
        len1 = np.linalg.norm(e1)
        len2 = np.linalg.norm(e2)
        if len1 < 1e-6 or len2 < 1e-6:
            return False
        sin_angle = abs(e1[0] * e2[1] - e1[1] * e2[0]) / (len1 * len2)
        if sin_angle < 0.17:  # ~10 degrees
            return False

    return True


def quad_area(pts):
    """Area of polygon using shoelace formula."""
    n = len(pts)
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += pts[i][0] * pts[j][1]
        area -= pts[j][0] * pts[i][1]
    return abs(area) / 2.0


class ThermalSolver2D:
    """2D transient heat diffusion solver with nonlinear material properties."""

    def __init__(self, params: SimulationParams):
        if not HAS_FENICS:
            raise RuntimeError("DOLFINx is required. Install fenics-dolfinx.")

        self.params = params
        self.comm = MPI.COMM_WORLD
        self.rank = self.comm.Get_rank()
        self.n_procs = self.comm.Get_size()

        # Create 2D mesh
        # Use gmsh for unstructured triangular mesh when:
        #   - corner_points is set (arbitrary quadrilateral), OR
        #   - mesh_seed > 0 (random unstructured mesh on rectangle)
        if params.corner_points is not None or params.mesh_seed > 0:
            if params.corner_points is None:
                # Default to Lx x Ly rectangle
                params.corner_points = [
                    [0.0, 0.0], [params.Lx, 0.0],
                    [params.Lx, params.Ly], [0.0, params.Ly],
                ]
            self.domain = self._create_quad_mesh()
        else:
            self.domain = mesh.create_rectangle(
                self.comm,
                [np.array([0.0, 0.0]), np.array([params.Lx, params.Ly])],
                [params.nx, params.ny],
                cell_type=mesh.CellType.triangle,
            )
        self.tdim = self.domain.topology.dim  # = 2
        self.fdim = self.tdim - 1  # = 1 (boundary facets = edges)

        # Function spaces
        self.V = fem.functionspace(self.domain, ("Lagrange", 1))
        self.V_dg = fem.functionspace(self.domain, ("DG", 0))

        # Temperature fields
        self.T_n = fem.Function(self.V, name="T_n")  # previous timestep
        self.T_n.x.array[:] = params.T_ambient

        # DG-0 material property fields
        self.k_field = fem.Function(self.V_dg, name="k")
        self.cp_field = fem.Function(self.V_dg, name="cp")

        # Initialize material properties at ambient
        k_amb = get_k(params.T_ambient)
        cp_amb = get_cp(params.T_ambient)
        self.k_field.x.array[:] = k_amb
        self.cp_field.x.array[:] = cp_amb

        # Build cell-to-dof mapping for property updates
        self._build_cell_dof_map()

        # Boundary facets (all exterior edges)
        self.domain.topology.create_connectivity(self.fdim, self.tdim)
        boundary_facets = mesh.exterior_facet_indices(self.domain.topology)
        self.ds = ufl.Measure("ds", domain=self.domain,
                              subdomain_data=mesh.meshtags(
                                  self.domain, self.fdim,
                                  boundary_facets,
                                  np.full(len(boundary_facets), 1, dtype=np.int32)))

        if self.rank == 0:
            n_nodes = self.domain.geometry.x.shape[0]
            n_cells = self.domain.topology.index_map(self.tdim).size_local
            print(f"[ThermalSolver2D] Mesh: {n_nodes} nodes, {n_cells} cells")
            if params.corner_points is not None:
                pts = params.corner_points
                print(f"[ThermalSolver2D] Quad: ({pts[0][0]:.0f},{pts[0][1]:.0f})-"
                      f"({pts[1][0]:.0f},{pts[1][1]:.0f})-"
                      f"({pts[2][0]:.0f},{pts[2][1]:.0f})-"
                      f"({pts[3][0]:.0f},{pts[3][1]:.0f})")
            else:
                print(f"[ThermalSolver2D] Domain: {params.Lx} x {params.Ly} mm")
            if params.waypoints is not None:
                n_wps = len(params.waypoints)
                print(f"[ThermalSolver2D] Heat source: P={params.P:.1f}W, σ={params.sigma:.1f}mm, "
                      f"multi-line ({params.n_lines} lines), {n_wps} waypoints")
            elif params.torch_speed > 0:
                print(f"[ThermalSolver2D] Heat source: P={params.P:.1f}W, σ={params.sigma:.1f}mm, "
                      f"start=({params.x0:.1f}, {params.y0:.1f}), "
                      f"speed={params.torch_speed:.1f}mm/s, angle={params.torch_angle:.1f}°")
            else:
                print(f"[ThermalSolver2D] Heat source: P={params.P:.1f}W, σ={params.sigma:.1f}mm "
                      f"at ({params.x0:.1f}, {params.y0:.1f}) [stationary]")

    def _build_cell_dof_map(self):
        """Build cell-to-dof mapping for material property update."""
        num_cells = self.domain.topology.index_map(self.tdim).size_local
        self.cell_dofs = []
        dofmap = self.V.dofmap
        for c in range(num_cells):
            self.cell_dofs.append(dofmap.cell_dofs(c))

    def _create_quad_mesh(self):
        """Create unstructured triangular mesh using gmsh.

        Supports arbitrary convex polygon (4-6 vertices) or rectangle domain.
        Uses mesh_seed for random mesh variation (different topology each sample).
        Uses mesh_size for element size control (0 = auto from nx/ny).
        """
        import gmsh

        p = self.params
        pts = np.array(p.corner_points)
        n_pts = len(pts)

        # Mesh size: explicit or auto from nx/ny
        if p.mesh_size > 0:
            mesh_size = p.mesh_size
        else:
            side_lengths = [np.linalg.norm(pts[(i+1) % n_pts] - pts[i]) for i in range(n_pts)]
            char_length = np.mean(side_lengths)
            mesh_size = char_length / max(p.nx, p.ny)

        gmsh.initialize()
        gmsh.option.setNumber("General.Terminal", 0)

        # Only rank 0 creates the gmsh model; model_to_mesh distributes to all ranks
        if self.rank == 0:
            gmsh.model.add("polygon_domain")

            # MeshAdapt algorithm for irregular triangle topology
            gmsh.option.setNumber("Mesh.Algorithm", 1)

            # Random seed for mesh variation -- same geometry & size, different topology
            if p.mesh_seed > 0:
                gmsh.option.setNumber("Mesh.RandomSeed", p.mesh_seed)

            # Add corner points (outer boundary)
            gp = []
            for x, y in pts:
                gp.append(gmsh.model.geo.addPoint(float(x), float(y), 0.0, mesh_size))

            # Add boundary lines (N-gon outer)
            lines = []
            for i in range(n_pts):
                lines.append(gmsh.model.geo.addLine(gp[i], gp[(i + 1) % n_pts]))

            # Outer curve loop
            outer_cl = gmsh.model.geo.addCurveLoop(lines)
            surface_loops = [outer_cl]

            # Add holes if present
            all_boundary_lines = list(lines)
            if p.holes is not None:
                for hole_pts in p.holes:
                    hole_arr = np.array(hole_pts)
                    n_hole = len(hole_arr)
                    hole_gp = []
                    for x, y in hole_arr:
                        hole_gp.append(gmsh.model.geo.addPoint(
                            float(x), float(y), 0.0, mesh_size))
                    hole_lines = []
                    for i in range(n_hole):
                        hole_lines.append(gmsh.model.geo.addLine(
                            hole_gp[i], hole_gp[(i + 1) % n_hole]))
                    hole_cl = gmsh.model.geo.addCurveLoop(hole_lines)
                    surface_loops.append(hole_cl)
                    all_boundary_lines.extend(hole_lines)

            # Create surface (outer - holes)
            s = gmsh.model.geo.addPlaneSurface(surface_loops)

            gmsh.model.geo.synchronize()

            # Physical groups (required for dolfinx import)
            gmsh.model.addPhysicalGroup(2, [s], 1, "Domain")
            gmsh.model.addPhysicalGroup(1, all_boundary_lines, 2, "Boundary")

            # Generate 2D triangular mesh
            gmsh.model.mesh.generate(2)

        # Import to dolfinx
        try:
            from dolfinx.io import gmshio
            domain, cell_tags, facet_tags = gmshio.model_to_mesh(
                gmsh.model, self.comm, 0, gdim=2)
        except (ImportError, TypeError):
            try:
                from dolfinx.io.gmsh import model_to_mesh
                result = model_to_mesh(gmsh.model, self.comm, 0, gdim=2)
                if hasattr(result, 'mesh'):
                    domain = result.mesh
                else:
                    domain = result[0]
            except Exception:
                from dolfinx.io import gmshio as gmshio_alt
                domain, _, _ = gmshio_alt.model_to_mesh(
                    gmsh.model, self.comm, 0, gdim=2)

        gmsh.finalize()
        return domain

    def _update_material_properties(self, T_field: fem.Function):
        """Update k(T) and cp(T) from current temperature field."""
        T_arr = T_field.x.array[:]
        num_cells = len(self.cell_dofs)
        for c in range(num_cells):
            dofs = self.cell_dofs[c]
            T_cell = float(np.mean(T_arr[dofs]))
            self.k_field.x.array[c] = get_k(T_cell)
            self.cp_field.x.array[c] = get_cp(T_cell)

    def _heat_source_position(self, t: float):
        """Compute heat source center at time t.

        Uses waypoints if available, otherwise falls back to
        torch_speed/torch_angle linear motion.
        """
        p = self.params
        if p.waypoints is not None:
            return self._get_position_from_waypoints(t)

        angle_rad = np.radians(p.torch_angle)
        vx = p.torch_speed * np.cos(angle_rad)
        vy = p.torch_speed * np.sin(angle_rad)
        return p.x0 + vx * t, p.y0 + vy * t

    def _get_position_from_waypoints(self, t: float):
        """Interpolate heat source position from 6D waypoints.

        Waypoints: [[t, x, y, vx, vy, active], ...]
        Returns (x, y) at time t via linear interpolation.
        """
        wps = self.params.waypoints
        times = [wp[0] for wp in wps]

        if t <= times[0]:
            return wps[0][1], wps[0][2]
        if t >= times[-1]:
            return wps[-1][1], wps[-1][2]

        for i in range(len(times) - 1):
            if times[i] <= t <= times[i + 1]:
                dt_seg = times[i + 1] - times[i]
                alpha = (t - times[i]) / dt_seg if dt_seg > 0 else 0.0
                x = (1 - alpha) * wps[i][1] + alpha * wps[i + 1][1]
                y = (1 - alpha) * wps[i][2] + alpha * wps[i + 1][2]
                return x, y

        return wps[-1][1], wps[-1][2]

    def _get_active_at_time(self, t: float) -> float:
        """Get active flag at time t for multi-line heat source.

        Linearly interpolates between consecutive waypoint active values
        to provide smooth ramp-up/ramp-down at each line transition.
        """
        wps = self.params.waypoints
        if wps is None:
            return 1.0

        times = [wp[0] for wp in wps]
        actives = [wp[5] for wp in wps]

        if t <= times[0]:
            return actives[0]
        if t >= times[-1]:
            return actives[-1]

        for i in range(len(times) - 1):
            if times[i] <= t <= times[i + 1]:
                dt_seg = times[i + 1] - times[i]
                alpha = (t - times[i]) / dt_seg if dt_seg > 0 else 0.0
                return (1 - alpha) * actives[i] + alpha * actives[i + 1]

        return actives[-1]

    def _interpolate_waypoints(self, wps, t):
        """Interpolate position and active flag from a waypoint list at time t.

        Returns: (x, y, active)
        """
        times = [wp[0] for wp in wps]
        if t <= times[0]:
            return wps[0][1], wps[0][2], wps[0][5]
        if t >= times[-1]:
            return wps[-1][1], wps[-1][2], wps[-1][5]
        for i in range(len(times) - 1):
            if times[i] <= t <= times[i + 1]:
                dt_seg = times[i + 1] - times[i]
                alpha = (t - times[i]) / dt_seg if dt_seg > 0 else 0.0
                x = (1 - alpha) * wps[i][1] + alpha * wps[i + 1][1]
                y = (1 - alpha) * wps[i][2] + alpha * wps[i + 1][2]
                a = (1 - alpha) * wps[i][5] + alpha * wps[i + 1][5]
                return x, y, a
        return wps[-1][1], wps[-1][2], wps[-1][5]

    def _build_heat_source(self, t: float) -> fem.Function:
        """Build Gaussian heat source field Q(x,y) at time t.

        Supports three modes:
        1. Legacy: single torch with torch_speed/torch_angle (t_heat_off controls)
        2. Waypoint: single source with 6D waypoints and active flag
        3. Multi-source: primary waypoints + extra_waypoints (sum of Gaussians)
        """
        p = self.params
        Q_field = fem.Function(self.V, name="Q")
        coords = self.V.tabulate_dof_coordinates()[:, :2]  # [N, 2]
        n_dofs = len(coords)
        Q_vals = np.zeros(n_dofs)
        coeff = p.P / (2.0 * np.pi * p.sigma ** 2)
        inv_2sig2 = 1.0 / (2.0 * p.sigma ** 2)

        if p.waypoints is not None:
            # --- Primary source ---
            active = self._get_active_at_time(t)
            if active > 0:
                xc, yc = self._heat_source_position(t)
                r2 = (coords[:, 0] - xc) ** 2 + (coords[:, 1] - yc) ** 2
                Q_vals += active * coeff * np.exp(-r2 * inv_2sig2)

            # --- Extra sources (simultaneous heating) ---
            if p.extra_waypoints is not None:
                for extra_wps in p.extra_waypoints:
                    xc_e, yc_e, active_e = self._interpolate_waypoints(extra_wps, t)
                    if active_e > 0:
                        r2_e = (coords[:, 0] - xc_e) ** 2 + (coords[:, 1] - yc_e) ** 2
                        Q_vals += active_e * coeff * np.exp(-r2_e * inv_2sig2)
        else:
            # Legacy mode: single torch
            if p.t_heat_off > 0 and t > p.t_heat_off:
                Q_field.x.array[:n_dofs] = 0.0
                return Q_field
            xc, yc = self._heat_source_position(t)
            r2 = (coords[:, 0] - xc) ** 2 + (coords[:, 1] - yc) ** 2
            Q_vals = coeff * np.exp(-r2 * inv_2sig2)

        Q_field.x.array[:n_dofs] = Q_vals
        return Q_field

    def _setup_solver(self):
        """Setup reusable UFL forms, compiled forms, matrix, and KSP for time stepping.

        Called once before the time loop. Creates persistent solver objects
        to avoid MPI communicator leaks from repeated KSP creation.
        """
        p = self.params
        v = ufl.TestFunction(self.V)
        dx = ufl.Measure("dx", domain=self.domain)
        ds = self.ds

        # Persistent constants (updated each step)
        self._dt_c = fem.Constant(self.domain, default_scalar_type(1.0))
        T_amb_c = fem.Constant(self.domain, default_scalar_type(p.T_ambient))
        rho_c = fem.Constant(self.domain, default_scalar_type(CMN_RHO))

        # Persistent Q field (updated each step)
        self._Q_field = fem.Function(self.V, name="Q_step")

        # Solution function (Newton unknown, reused each step)
        self._T_sol = fem.Function(self.V, name="T_sol")

        # Build nonlinear residual F(T_sol) = 0
        T_sol = self._T_sol
        F = rho_c * self.cp_field * (T_sol - self.T_n) / self._dt_c * v * dx
        F += self.k_field * ufl.dot(ufl.grad(T_sol), ufl.grad(v)) * dx
        F -= self._Q_field * v * dx
        h_film = get_h_film_ufl(T_sol)
        F += h_film * (T_sol - T_amb_c) * v * ds(1)

        # Jacobian: automatic differentiation
        dT_trial = ufl.TrialFunction(self.V)
        J_form = ufl.derivative(F, T_sol, dT_trial)

        # Newton correction
        self._delta_T = fem.Function(self.V, name="delta_T")

        # Compile forms once
        self._F_compiled = fem.form(F)
        self._J_compiled = fem.form(J_form)

        # Pre-create matrix with correct sparsity
        self._A = fem.petsc.create_matrix(self._J_compiled)
        self._A.setOption(PETSc.Mat.Option.NEW_NONZERO_ALLOCATION_ERR, False)

        # Create KSP solver ONCE for entire simulation
        self._ksp = PETSc.KSP().create(self.comm)
        if self.n_procs > 1:
            self._ksp.setType(PETSc.KSP.Type.GMRES)
            pc = self._ksp.getPC()
            pc.setType(PETSc.PC.Type.HYPRE)
            self._ksp.setTolerances(rtol=1e-10, atol=1e-12, max_it=1000)
        else:
            self._ksp.setType(PETSc.KSP.Type.PREONLY)
            pc = self._ksp.getPC()
            pc.setType(PETSc.PC.Type.LU)

    def _cleanup_solver(self):
        """Destroy persistent PETSc objects."""
        if hasattr(self, '_ksp') and self._ksp is not None:
            self._ksp.destroy()
            self._ksp = None
        if hasattr(self, '_A') and self._A is not None:
            self._A.destroy()
            self._A = None

    def _solve_one_step(self, dt_val: float, t_current: float) -> np.ndarray:
        """Solve one timestep with Newton iteration for nonlinear materials.

        Uses persistent solver objects created by _setup_solver() to avoid
        MPI communicator leaks.

        Returns:
            T_new: temperature array at new timestep
        """
        p = self.params

        # Update dt constant and heat source for this step
        self._dt_c.value = dt_val
        Q_new = self._build_heat_source(t_current + dt_val)
        self._Q_field.x.array[:] = Q_new.x.array[:]

        # Initial guess = T_n
        self._T_sol.x.array[:] = self.T_n.x.array[:]

        T_sol = self._T_sol
        delta_T = self._delta_T
        A = self._A
        ksp = self._ksp
        F_compiled = self._F_compiled
        J_compiled = self._J_compiled

        converged = False
        initial_res_norm = None
        for newton_i in range(p.max_newton_iter):
            # Update material properties k(T_sol), cp(T_sol)
            self._update_material_properties(T_sol)

            # Assemble RHS = -F
            b = fem.petsc.assemble_vector(F_compiled)
            b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
            b.scale(-1.0)

            # Assemble Jacobian matrix (reuse pre-created matrix)
            A.zeroEntries()
            fem.petsc.assemble_matrix(A, J_compiled)
            A.assemble()

            # Solve J·δT = -F
            ksp.setOperators(A)
            ksp.solve(b, delta_T.x.petsc_vec)
            delta_T.x.scatter_forward()
            b.destroy()

            # Update solution: T_sol += δT
            T_sol.x.array[:] += delta_T.x.array[:]

            # Convergence check -- dual criteria (ABAQUS-style)
            local_correction = float(np.max(np.abs(delta_T.x.array[:])))
            local_T_scale = float(np.max(np.abs(T_sol.x.array[:])))
            correction = self.comm.allreduce(local_correction, op=MPI.MAX)
            T_scale = max(self.comm.allreduce(local_T_scale, op=MPI.MAX), 1.0)
            rel_err = correction / T_scale
            correction_ok = (rel_err < p.newton_tol)

            # Residual criterion
            self._update_material_properties(T_sol)
            b_check = fem.petsc.assemble_vector(F_compiled)
            b_check.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
            res_norm = b_check.norm()
            b_check.destroy()

            if initial_res_norm is None:
                initial_res_norm = max(res_norm, 1e-20)

            rel_res = res_norm / initial_res_norm
            residual_ok = (res_norm < 1e-8) or (rel_res < 1e-9)

            if correction_ok and residual_ok:
                converged = True
                break

            if res_norm < 1e-12:
                converged = True
                break

        return T_sol.x.array.copy(), newton_i + 1, rel_err, res_norm, converged

    def _get_cell_connectivity(self) -> np.ndarray:
        """Get triangle cell connectivity [n_cells, 3] for XDMF/VTK output."""
        self.domain.topology.create_connectivity(self.tdim, 0)
        conn = self.domain.topology.connectivity(self.tdim, 0)
        num_cells = self.domain.topology.index_map(self.tdim).size_local
        cells = np.zeros((num_cells, 3), dtype=np.int64)
        for c in range(num_cells):
            cells[c, :] = conn.links(c)
        return cells

    def solve(self, save_xdmf: bool = False, xdmf_dir: str = None,
              sta_path: str = None) -> Dict:
        """Run full transient simulation with adaptive time stepping.

        ABAQUS-style adaptive dt based on Newton iteration count:
        - Easy convergence (n_iter <= I_opt): increase dt
        - Hard convergence (n_iter >= 0.8*I_max): decrease dt
        - Failed convergence: cutback dt*0.25 and retry

        Data is saved only at mandatory time points (every dt_save seconds).
        STA file logs every internal step for debugging.

        Args:
            save_xdmf: if True, write XDMF files for ParaView visualization
            xdmf_dir: directory for XDMF output (default: current directory)
            sta_path: if set, write STA (status) file for convergence history

        Returns:
            dict with simulation results
        """
        p = self.params
        coords = self.V.tabulate_dof_coordinates()[:, :2]  # [N, 2]
        n_nodes = coords.shape[0]

        # Compute simulation end time
        if p.waypoints is not None and len(p.waypoints) > 0:
            T_weld_end = p.waypoints[-1][0]
        elif p.t_heat_off > 0:
            T_weld_end = p.t_heat_off
        else:
            T_weld_end = 10.0  # default for stationary heat source
        T_sim_end = T_weld_end + p.cooling_time

        # Generate mandatory time points (evenly spaced at dt_save)
        n_mandatory_steps = int(np.ceil(T_sim_end / p.dt_save))
        mandatory_times = [i * p.dt_save for i in range(n_mandatory_steps + 1)]
        # Ensure final time is included
        if mandatory_times[-1] < T_sim_end - 1e-10:
            mandatory_times.append(T_sim_end)
        n_mandatory = len(mandatory_times)

        if self.rank == 0:
            print(f"[ThermalSolver2D] Adaptive time stepping:")
            print(f"  T_weld_end={T_weld_end:.1f}s, T_sim_end={T_sim_end:.1f}s")
            print(f"  dt_save={p.dt_save}s -> {n_mandatory} mandatory time points")
            print(f"  dt_initial={p.dt_initial}s, dt_max_weld={p.dt_max_weld}s, "
                  f"dt_max_cool={p.dt_max_cool}s")
            print(f"  I_opt={p.I_opt}, I_max={p.I_max}, "
                  f"cutback={p.cutback_factor}, max_cutbacks={p.max_cutbacks}")

        # Pre-allocate output arrays at mandatory time points only
        T_history = np.zeros((n_mandatory, n_nodes), dtype=np.float32)
        Q_history = np.zeros((n_mandatory, n_nodes), dtype=np.float32)
        times = np.array(mandatory_times, dtype=np.float64)

        # XDMF output
        xdmf_file = None
        if save_xdmf and self.rank == 0:
            from pathlib import Path
            xdmf_path = Path(xdmf_dir or ".") / "thermal_2d.xdmf"
            xdmf_path.parent.mkdir(parents=True, exist_ok=True)
            xdmf_file = io.XDMFFile(self.comm, str(xdmf_path), "w")
            xdmf_file.write_mesh(self.domain)
            print(f"[ThermalSolver2D] XDMF output: {xdmf_path}")

        # Initial condition (mandatory point 0)
        T_history[0, :] = self.T_n.x.array[:n_nodes].astype(np.float32)
        Q0 = self._build_heat_source(0.0)
        Q_history[0, :] = Q0.x.array[:n_nodes].astype(np.float32)

        if xdmf_file is not None:
            self.T_n.name = "Temperature"
            xdmf_file.write_function(self.T_n, 0.0)

        # STA file (logs every internal step)
        sta_file = None
        if sta_path is not None and self.rank == 0:
            import os
            os.makedirs(os.path.dirname(sta_path) or ".", exist_ok=True)
            sta_file = open(sta_path, 'w')
            sta_file.write("=" * 120 + "\n")
            sta_file.write("  2D TRANSIENT THERMAL ANALYSIS - STATUS FILE (ADAPTIVE TIME STEPPING)\n")
            sta_file.write("=" * 120 + "\n")
            Q_peak = p.P / (2.0 * np.pi * p.sigma**2)
            sta_file.write(f"  Material:    C-Mn Steel\n")
            sta_file.write(f"  BC model:    h_film(T) combined conv+rad (Ghafouri 2020)\n")
            sta_file.write(f"  Domain:      {'Quadrilateral' if p.corner_points else 'Rectangle'}\n")
            sta_file.write(f"  Heat source: P={p.P:.1f}W, sigma={p.sigma:.1f}mm, "
                           f"Q_peak={Q_peak:.2f} W/mm2")
            if p.waypoints:
                sta_file.write(f", {p.n_lines} lines\n")
            else:
                sta_file.write(f", speed={p.torch_speed:.1f}mm/s\n")
            # Per-line timing info from waypoints
            if p.waypoints and len(p.waypoints) >= 4:
                wps = p.waypoints
                line_idx = 0
                wp_i = 0
                while wp_i + 3 < len(wps):
                    t_start = wps[wp_i][0]
                    t_end = wps[wp_i + 3][0]
                    sta_file.write(f"  Line {line_idx+1}:     "
                                   f"t_start={t_start:.2f}s, t_end={t_end:.2f}s, "
                                   f"duration={t_end - t_start:.2f}s\n")
                    line_idx += 1
                    wp_i += 5  # 4 waypoints per line + 1 jump
                sta_file.write(f"  Welding end: T_weld_end={T_weld_end:.2f}s\n")
            sta_file.write(f"  Timing:      T_sim_end={T_sim_end:.2f}s "
                           f"(cooling={p.cooling_time:.1f}s)\n")
            sta_file.write(f"  Adaptive:    dt_save={p.dt_save}s, dt_init={p.dt_initial}s, "
                           f"dt_max_weld={p.dt_max_weld}s, dt_max_cool={p.dt_max_cool}s\n")
            sta_file.write(f"  Control:     I_opt={p.I_opt}, I_max={p.I_max}, "
                           f"cutback={p.cutback_factor}, increase={p.increase_factor}\n")
            sta_file.write(f"  Solver:      Newton (max_iter={p.max_newton_iter}, tol={p.newton_tol:.0e})\n")
            sta_file.write("=" * 120 + "\n")
            header = (f"{'STEP':>6s}  {'TIME(s)':>10s}  {'DT(s)':>10s}  "
                      f"{'N_ITER':>6s}  {'REL_ERR':>10s}  {'RES_NORM':>10s}  "
                      f"{'T_MAX(C)':>9s}  {'T_MIN(C)':>9s}  "
                      f"{'Q_MAX':>10s}  {'STEP_TIME(s)':>12s}  {'ELAPSED(s)':>10s}  "
                      f"{'STATUS':>10s}\n")
            sta_file.write(header)
            sta_file.write("-" * 120 + "\n")
            sta_file.flush()

        import time as _time
        t_wall_start = _time.time()

        # Setup persistent solver objects (KSP, matrix, forms -- created once)
        self._setup_solver()

        # Adaptive time loop state
        t = 0.0
        dt = p.dt_initial
        mandatory_idx = 1  # next mandatory point to save (0 = IC already saved)
        total_steps = 0
        total_cutbacks = 0
        consecutive_cutbacks = 0
        dt_history = []  # actual dt values between consecutive mandatory points
        T_n_backup = None  # for rollback on cutback

        while t < T_sim_end - 1e-12 and mandatory_idx < n_mandatory:
            # Determine stage-dependent dt_max
            is_welding = (t < T_weld_end - 1e-10)
            dt_max = p.dt_max_weld if is_welding else p.dt_max_cool

            # Apply bounds
            dt = min(dt, dt_max)
            dt = max(dt, p.dt_min)

            # Check mandatory time points -- stretch or clip to hit exactly
            next_mandatory = mandatory_times[mandatory_idx]
            time_to_mandatory = next_mandatory - t
            if time_to_mandatory <= dt + 1e-12:
                dt = time_to_mandatory
            elif time_to_mandatory <= 1.5 * dt:
                dt = time_to_mandatory

            # Don't overshoot simulation end
            if t + dt > T_sim_end + 1e-12:
                dt = T_sim_end - t

            # Safety: dt must be positive
            if dt < 1e-12:
                break

            # Save T_n for potential rollback
            T_n_backup = self.T_n.x.array.copy()

            t_step_start = _time.time()

            # Solve one timestep
            T_new, n_iter, rel_err, res_norm, converged = self._solve_one_step(dt, t)

            step_time = _time.time() - t_step_start
            elapsed = _time.time() - t_wall_start
            total_steps += 1

            if not converged:
                # Cutback: restore T_n and retry with smaller dt
                self.T_n.x.array[:] = T_n_backup
                consecutive_cutbacks += 1
                total_cutbacks += 1

                if consecutive_cutbacks > p.max_cutbacks:
                    if self.rank == 0:
                        print(f"[ERROR] Max cutbacks ({p.max_cutbacks}) reached at t={t:.4f}s!")
                    if sta_file is not None:
                        sta_file.write(
                            f"{total_steps:6d}  {t:10.4f}  {dt:10.6f}  "
                            f"{n_iter:6d}  {rel_err:10.3e}  {res_norm:10.3e}  "
                            f"{'---':>9s}  {'---':>9s}  "
                            f"{'---':>10s}  {step_time:12.2f}  {elapsed:10.1f}  "
                            f"{'ABORT':>10s}\n"
                        )
                        sta_file.flush()
                    break

                old_dt = dt
                dt = max(dt * p.cutback_factor, p.dt_min)

                if sta_file is not None:
                    sta_file.write(
                        f"{total_steps:6d}  {t:10.4f}  {old_dt:10.6f}  "
                        f"{n_iter:6d}  {rel_err:10.3e}  {res_norm:10.3e}  "
                        f"{'---':>9s}  {'---':>9s}  "
                        f"{'---':>10s}  {step_time:12.2f}  {elapsed:10.1f}  "
                        f"{'CUTBACK':>10s}\n"
                    )
                    sta_file.flush()

                if self.rank == 0:
                    print(f"  [CUTBACK] t={t:.4f}s, dt: {old_dt:.6f} -> {dt:.6f} "
                          f"(attempt {consecutive_cutbacks}/{p.max_cutbacks})")
                continue

            # Success -- advance time
            consecutive_cutbacks = 0
            t += dt

            # Update T_n for next step
            self.T_n.x.array[:] = T_new
            if self.n_procs > 1:
                self.T_n.x.scatter_forward()

            T_max_local = float(np.max(T_new[:n_nodes]))
            T_min_local = float(np.min(T_new[:n_nodes]))
            T_max = self.comm.allreduce(T_max_local, op=MPI.MAX)
            T_min = self.comm.allreduce(T_min_local, op=MPI.MIN)

            # Check if this is a mandatory time point
            is_mandatory = abs(t - mandatory_times[mandatory_idx]) < 1e-10
            status = "MANDATORY" if is_mandatory else "OK"

            if is_mandatory:
                T_history[mandatory_idx, :] = T_new[:n_nodes].astype(np.float32)
                Q_step = self._build_heat_source(t)
                Q_history[mandatory_idx, :] = Q_step.x.array[:n_nodes].astype(np.float32)
                Q_max = float(np.max(Q_step.x.array[:n_nodes]))

                # XDMF write at mandatory points only
                if xdmf_file is not None:
                    self.T_n.name = "Temperature"
                    xdmf_file.write_function(self.T_n, t)

                mandatory_idx += 1
            else:
                Q_max = 0.0  # not computed for non-mandatory steps

            # STA write every step
            if sta_file is not None:
                sta_file.write(
                    f"{total_steps:6d}  {t:10.4f}  {dt:10.6f}  "
                    f"{n_iter:6d}  {rel_err:10.3e}  {res_norm:10.3e}  "
                    f"{T_max:9.1f}  {T_min:9.1f}  "
                    f"{Q_max:10.3e}  {step_time:12.2f}  {elapsed:10.1f}  "
                    f"{status:>10s}\n"
                )
                if total_steps % 50 == 0:
                    sta_file.flush()

            # Console progress at mandatory points
            if is_mandatory and self.rank == 0:
                print(f"  Mandatory {mandatory_idx-1}/{n_mandatory-1}: t={t:.2f}s, "
                      f"T_max={T_max:.1f}°C, iter={n_iter}, dt={dt:.6f}s, "
                      f"steps={total_steps}, {elapsed:.0f}s")

            # Adjust dt based on Newton iteration count (ABAQUS-style)
            old_dt = dt
            if n_iter <= p.I_opt:
                # Easy convergence -- increase dt
                if n_iter > 0:
                    factor = min(p.increase_factor, p.I_opt / n_iter)
                else:
                    factor = p.increase_factor
                dt = min(dt * factor, dt_max)
            elif n_iter >= 0.8 * p.I_max:
                # Hard convergence -- decrease dt
                dt = max(dt * p.decrease_factor, p.dt_min)
            # else: maintain current dt

            # Stage transition: reset dt when entering cooling phase
            if is_welding and t >= T_weld_end - 1e-10:
                dt = min(p.dt_initial, p.dt_max_cool)
                if self.rank == 0:
                    print(f"  [STAGE] Entered cooling phase at t={t:.2f}s, "
                          f"dt reset to {dt:.6f}s")

        # Cleanup persistent solver objects (free MPI communicators)
        self._cleanup_solver()

        # Check if simulation was aborted
        aborted = (t < T_sim_end - 1e-10) and (consecutive_cutbacks > p.max_cutbacks)

        # Build dt_array: time differences between consecutive mandatory points
        n_saved = mandatory_idx  # how many mandatory points were actually saved
        dt_array = np.diff(times[:n_saved]).astype(np.float32)

        # Trim arrays to actual saved count
        T_history = T_history[:n_saved]
        Q_history = Q_history[:n_saved]
        times = times[:n_saved]

        # Compute gradients and Laplacian via FEM L2 projection
        if self.rank == 0:
            print(f"[ThermalSolver2D] Computing gradients and Laplacian "
                  f"({n_saved} mandatory frames, {total_steps} total steps)...")

        grad_x, grad_y, laplacian = self._compute_gradient_laplacian_fem(T_history)

        # Write all fields to XDMF (Grad, Lap, HeatSource)
        # NOTE: XDMF with MPI > 1 requires all ranks to participate
        if xdmf_file is not None:
            from dolfinx.fem import Function
            grad_x_fn = Function(self.V)
            grad_y_fn = Function(self.V)
            lap_fn = Function(self.V)
            q_fn = Function(self.V)
            grad_x_fn.name = "Grad_T_X_FEM"
            grad_y_fn.name = "Grad_T_Y_FEM"
            lap_fn.name = "Lapla_T_FEM"
            q_fn.name = "Heat_Source"
            for t_idx in range(n_saved):
                grad_x_fn.x.array[:n_nodes] = grad_x[t_idx]
                grad_y_fn.x.array[:n_nodes] = grad_y[t_idx]
                lap_fn.x.array[:n_nodes] = laplacian[t_idx]
                q_fn.x.array[:n_nodes] = Q_history[t_idx]
                xdmf_file.write_function(grad_x_fn, times[t_idx])
                xdmf_file.write_function(grad_y_fn, times[t_idx])
                xdmf_file.write_function(lap_fn, times[t_idx])
                xdmf_file.write_function(q_fn, times[t_idx])
            xdmf_file.close()

        # ---- MPI gather: collect distributed data to rank 0 ----
        if self.n_procs > 1:
            coords_global = self._gather_coords()
            T_history_global = self._gather_array2d(T_history)
            Q_history_global = self._gather_array2d(Q_history)
            grad_x_global = self._gather_array2d(grad_x)
            grad_y_global = self._gather_array2d(grad_y)
            laplacian_global = self._gather_array2d(laplacian)
            cells_global = self._gather_cells()
        else:
            coords_global = coords.astype(np.float64)
            T_history_global = T_history
            Q_history_global = Q_history
            grad_x_global = grad_x
            grad_y_global = grad_y
            laplacian_global = laplacian
            cells_global = self._get_cell_connectivity()

        if self.rank == 0:
            # Build edge index and boundary info from gathered global data
            if self.n_procs > 1:
                edge_index = self._build_edge_index_from_cells(cells_global)
                boundary_nodes, boundary_normals = self._compute_boundary_info_from_cells(
                    cells_global, coords_global)
            else:
                edge_index = self._build_edge_index()
                boundary_nodes, boundary_normals = self._compute_boundary_info()

            results = {
                'coords': coords_global.astype(np.float64),
                'temperature': T_history_global,
                'heat_source': Q_history_global,
                'grad_x': grad_x_global,
                'grad_y': grad_y_global,
                'laplacian': laplacian_global,
                'edge_index': edge_index,
                'cells': cells_global,
                'boundary_nodes': boundary_nodes,
                'boundary_normals': boundary_normals,
                'times': times,
                'dt_array': dt_array,
                'params': p,
                'aborted': aborted,
            }
        else:
            results = {
                'aborted': aborted,
                'times': times,
                'temperature': T_history,  # local only (for T_max check)
            }

        # STA footer
        if sta_file is not None:
            total_elapsed = _time.time() - t_wall_start
            sta_file.write("-" * 120 + "\n")
            sta_file.write(f"  ANALYSIS COMPLETE (ADAPTIVE)\n")
            sta_file.write(f"  Total internal steps:  {total_steps}\n")
            sta_file.write(f"  Total cutbacks:        {total_cutbacks}\n")
            sta_file.write(f"  Mandatory data frames: {n_saved}\n")
            sta_file.write(f"  Final time:            {times[-1]:.4f} s\n")
            final_T_max = float(np.max(results['temperature'][-1]))
            sta_file.write(f"  Final T_max:           {final_T_max:.1f} C\n")
            sta_file.write(f"  Wall time:             {total_elapsed:.1f} s\n")
            sta_file.write("=" * 120 + "\n")
            sta_file.close()

        if self.rank == 0:
            final_T_max = float(np.max(results['temperature'][-1]))
            print(f"[ThermalSolver2D] Done. {total_steps} steps, {total_cutbacks} cutbacks, "
                  f"{n_saved} data frames. Final T_max={final_T_max:.1f}°C")

        return results

    def _compute_gradient_laplacian_fem(self, T_history: np.ndarray) -> Tuple:
        """Compute FEM L2-projected gradient and Laplacian for all timesteps.

        Uses DOLFINx weak form projection:
            ∫ (∇T_proj)·v dx = ∫ ∇T·v dx  (for gradient)
            ∫ (Lap_proj)·v dx = -∫ ∇T·∇v dx  (for Laplacian, weak form)

        Returns:
            grad_x: [n_steps+1, N] float32
            grad_y: [n_steps+1, N] float32
            laplacian: [n_steps+1, N] float32
        """
        n_steps_total = T_history.shape[0]
        n_nodes = T_history.shape[1]

        grad_x = np.zeros_like(T_history)
        grad_y = np.zeros_like(T_history)
        laplacian = np.zeros_like(T_history)

        # Function for temperature field
        T_func = fem.Function(self.V, name="T_proj")

        # Gradient projection spaces
        v = ufl.TestFunction(self.V)
        T_trial = ufl.TrialFunction(self.V)
        dx = ufl.Measure("dx", domain=self.domain)

        # Mass matrix (same for all projections)
        a_mass = T_trial * v * dx

        # RHS forms (depend on T_func which is updated each step)
        L_gx = ufl.grad(T_func)[0] * v * dx
        L_gy = ufl.grad(T_func)[1] * v * dx
        L_lap = -ufl.dot(ufl.grad(T_func), ufl.grad(v)) * dx

        # Compile forms once
        a_compiled = fem.form(a_mass)
        L_gx_compiled = fem.form(L_gx)
        L_gy_compiled = fem.form(L_gy)
        L_lap_compiled = fem.form(L_lap)

        # Assemble mass matrix once (constant)
        M = fem.petsc.assemble_matrix(a_compiled)
        M.assemble()

        # Create single KSP solver and reuse (avoids MPI communicator leak)
        ksp = PETSc.KSP().create(self.comm)
        ksp.setType(PETSc.KSP.Type.CG)
        pc = ksp.getPC()
        pc.setType(PETSc.PC.Type.JACOBI)
        ksp.setTolerances(rtol=1e-10, atol=1e-12, max_it=1000)
        ksp.setOperators(M)

        # Solution vectors (reused)
        sol_vec = fem.Function(self.V)

        for t_idx in range(n_steps_total):
            T_func.x.array[:n_nodes] = T_history[t_idx, :]
            if self.n_procs > 1:
                T_func.x.scatter_forward()

            # Gradient x
            b_gx = fem.petsc.assemble_vector(L_gx_compiled)
            b_gx.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
            ksp.solve(b_gx, sol_vec.x.petsc_vec)
            sol_vec.x.scatter_forward()
            grad_x[t_idx, :] = sol_vec.x.array[:n_nodes].astype(np.float32)
            b_gx.destroy()

            # Gradient y
            b_gy = fem.petsc.assemble_vector(L_gy_compiled)
            b_gy.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
            ksp.solve(b_gy, sol_vec.x.petsc_vec)
            sol_vec.x.scatter_forward()
            grad_y[t_idx, :] = sol_vec.x.array[:n_nodes].astype(np.float32)
            b_gy.destroy()

            # Laplacian
            b_lap = fem.petsc.assemble_vector(L_lap_compiled)
            b_lap.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
            ksp.solve(b_lap, sol_vec.x.petsc_vec)
            sol_vec.x.scatter_forward()
            laplacian[t_idx, :] = sol_vec.x.array[:n_nodes].astype(np.float32)
            b_lap.destroy()

        # Cleanup
        ksp.destroy()
        M.destroy()

        return grad_x, grad_y, laplacian

    def _build_edge_index(self) -> np.ndarray:
        """Build bidirectional edge_index from triangle mesh connectivity.

        Returns:
            edge_index: [2, 2*n_unique_edges] int64 (COO format)
        """
        self.domain.topology.create_connectivity(self.tdim, 0)
        connectivity = self.domain.topology.connectivity(self.tdim, 0)
        num_cells = self.domain.topology.index_map(self.tdim).size_local

        edges_set = set()
        for c in range(num_cells):
            nodes = connectivity.links(c)
            # Triangle has 3 edges
            for i in range(len(nodes)):
                for j in range(i + 1, len(nodes)):
                    n_i, n_j = int(nodes[i]), int(nodes[j])
                    edges_set.add((min(n_i, n_j), max(n_i, n_j)))

        # Bidirectional
        src_list, dst_list = [], []
        for i, j in edges_set:
            src_list.extend([i, j])
            dst_list.extend([j, i])

        edge_index = np.array([src_list, dst_list], dtype=np.int64)

        if self.rank == 0:
            print(f"[ThermalSolver2D] Edge index: {len(edges_set)} unique edges, "
                  f"{edge_index.shape[1]} bidirectional")

        return edge_index

    def _compute_boundary_info(self) -> Tuple[np.ndarray, np.ndarray]:
        """Detect boundary nodes and compute outward normals from mesh topology.

        Works for any 2D domain shape (rectangle, quadrilateral, etc.).

        Returns:
            boundary_nodes: [B] int32
            boundary_normals: [B, 3] float32 (z=0 for 3D compatibility)
        """
        coords = self.V.tabulate_dof_coordinates()[:, :2]

        # Find boundary facets (edges in 2D) from mesh topology
        self.domain.topology.create_connectivity(self.fdim, 0)
        boundary_facets = mesh.exterior_facet_indices(self.domain.topology)
        conn_f2v = self.domain.topology.connectivity(self.fdim, 0)

        # Collect boundary node indices
        boundary_node_set = set()
        for f in boundary_facets:
            for n in conn_f2v.links(f):
                boundary_node_set.add(int(n))

        boundary_indices = np.array(sorted(boundary_node_set), dtype=np.int32)

        # Domain centroid for outward normal orientation
        centroid = np.mean(coords, axis=0)

        # Accumulate normals from boundary edges
        node_normal_accum = {int(n): np.zeros(2) for n in boundary_indices}

        for f in boundary_facets:
            nodes = conn_f2v.links(f)
            if len(nodes) >= 2:
                p0 = coords[nodes[0]]
                p1 = coords[nodes[1]]
                edge = p1 - p0
                # Normal: rotate edge 90°
                normal = np.array([edge[1], -edge[0]])
                norm_len = np.linalg.norm(normal)
                if norm_len < 1e-12:
                    continue
                normal /= norm_len

                # Ensure outward: should point away from centroid
                midpoint = 0.5 * (p0 + p1)
                if np.dot(normal, midpoint - centroid) < 0:
                    normal = -normal

                for n in nodes:
                    node_normal_accum[int(n)] += normal

        # Normalize accumulated normals
        normals_2d = np.zeros((len(boundary_indices), 2), dtype=np.float64)
        for i, idx in enumerate(boundary_indices):
            n = node_normal_accum[idx]
            norm_len = np.linalg.norm(n)
            if norm_len > 0:
                normals_2d[i] = n / norm_len

        # Pad to 3D for compatibility: [nx, ny, 0]
        normals_3d = np.zeros((len(boundary_indices), 3), dtype=np.float32)
        normals_3d[:, :2] = normals_2d.astype(np.float32)

        if self.rank == 0:
            print(f"[ThermalSolver2D] Boundary: {len(boundary_indices)} nodes")

        return boundary_indices, normals_3d

    # ================================================================
    # MPI gather utilities (for collecting distributed data to rank 0)
    # ================================================================

    def _get_l2g_map(self):
        """Build local-to-global DOF index mapping."""
        imap = self.V.dofmap.index_map
        local_size = imap.size_local
        local_range = imap.local_range
        ghosts = imap.ghosts

        n_local_all = local_size + len(ghosts)
        l2g = np.zeros(n_local_all, dtype=np.int64)
        l2g[:local_size] = np.arange(local_range[0], local_range[1])
        if len(ghosts) > 0:
            l2g[local_size:] = ghosts
        return l2g, local_size, imap.size_global, local_range

    def _gather_coords(self):
        """Gather DOF coordinates to rank 0 as global array [N_global, 2]."""
        coords = self.V.tabulate_dof_coordinates()[:, :2]
        _, local_size, global_size, local_range = self._get_l2g_map()

        owned_coords = coords[:local_size].copy()
        all_coords = self.comm.gather(owned_coords, root=0)
        all_ranges = self.comm.gather(local_range, root=0)

        if self.rank == 0:
            result = np.zeros((global_size, 2), dtype=coords.dtype)
            for c, (start, end) in zip(all_coords, all_ranges):
                result[start:end] = c
            return result
        return None

    def _gather_array2d(self, local_arr):
        """Gather [n_steps, n_local] -> [n_steps, n_global] on rank 0.

        Only owned DOFs are sent (ghosts excluded to avoid duplicates).
        """
        imap = self.V.dofmap.index_map
        local_size = imap.size_local
        global_size = imap.size_global
        local_range = imap.local_range

        owned = local_arr[:, :local_size].copy()
        all_data = self.comm.gather(owned, root=0)
        all_ranges = self.comm.gather(local_range, root=0)

        if self.rank == 0:
            n_steps = local_arr.shape[0]
            result = np.zeros((n_steps, global_size), dtype=local_arr.dtype)
            for data, (start, end) in zip(all_data, all_ranges):
                result[:, start:end] = data
            return result
        return None

    def _gather_cells(self):
        """Gather cell connectivity with global DOF indices to rank 0."""
        num_cells_local = self.domain.topology.index_map(self.tdim).size_local
        l2g, _, _, _ = self._get_l2g_map()

        local_cells = np.zeros((num_cells_local, 3), dtype=np.int64)
        dofmap = self.V.dofmap
        for c in range(num_cells_local):
            local_dofs = dofmap.cell_dofs(c)
            local_cells[c, :] = [l2g[d] for d in local_dofs]

        all_cells = self.comm.gather(local_cells, root=0)

        if self.rank == 0:
            return np.vstack(all_cells)
        return None

    def _build_edge_index_from_cells(self, cells):
        """Build bidirectional edge_index from global cell connectivity (rank 0 only)."""
        edges_set = set()
        for c in range(len(cells)):
            nodes = cells[c]
            for i in range(3):
                for j in range(i + 1, 3):
                    n_i, n_j = int(nodes[i]), int(nodes[j])
                    edges_set.add((min(n_i, n_j), max(n_i, n_j)))

        src_list, dst_list = [], []
        for i, j in edges_set:
            src_list.extend([i, j])
            dst_list.extend([j, i])

        edge_index = np.array([src_list, dst_list], dtype=np.int64)
        print(f"[ThermalSolver2D] Edge index: {len(edges_set)} unique edges, "
              f"{edge_index.shape[1]} bidirectional")
        return edge_index

    def _compute_boundary_info_from_cells(self, cells, coords):
        """Compute boundary nodes and normals from global cells/coords (rank 0 only).

        Boundary edges = edges shared by exactly 1 cell.
        """
        # Count edge occurrences
        edge_count = {}
        for c in range(len(cells)):
            nodes = cells[c]
            for i in range(3):
                for j in range(i + 1, 3):
                    e = (min(int(nodes[i]), int(nodes[j])),
                         max(int(nodes[i]), int(nodes[j])))
                    edge_count[e] = edge_count.get(e, 0) + 1

        boundary_edge_pairs = [e for e, count in edge_count.items() if count == 1]

        # Boundary nodes
        boundary_node_set = set()
        for n1, n2 in boundary_edge_pairs:
            boundary_node_set.add(n1)
            boundary_node_set.add(n2)
        boundary_indices = np.array(sorted(boundary_node_set), dtype=np.int32)

        # Compute outward normals
        centroid = np.mean(coords, axis=0)
        node_normal_accum = {int(n): np.zeros(2) for n in boundary_indices}

        for n1, n2 in boundary_edge_pairs:
            p0 = coords[n1]
            p1 = coords[n2]
            edge = p1 - p0
            normal = np.array([edge[1], -edge[0]])
            norm_len = np.linalg.norm(normal)
            if norm_len < 1e-12:
                continue
            normal /= norm_len

            midpoint = 0.5 * (p0 + p1)
            if np.dot(normal, midpoint - centroid) < 0:
                normal = -normal

            node_normal_accum[n1] += normal
            node_normal_accum[n2] += normal

        normals_2d = np.zeros((len(boundary_indices), 2), dtype=np.float64)
        for i, idx in enumerate(boundary_indices):
            n = node_normal_accum[idx]
            norm_len = np.linalg.norm(n)
            if norm_len > 0:
                normals_2d[i] = n / norm_len

        normals_3d = np.zeros((len(boundary_indices), 3), dtype=np.float32)
        normals_3d[:, :2] = normals_2d.astype(np.float32)

        print(f"[ThermalSolver2D] Boundary: {len(boundary_indices)} nodes")
        return boundary_indices, normals_3d


if __name__ == "__main__":
    # Quick test with adaptive time stepping
    params = SimulationParams(
        Lx=100.0, Ly=100.0, nx=30, ny=30,
        x0=50.0, y0=50.0, P=2000.0, sigma=5.0,
        T_ambient=25.0,
        cooling_time=10.0,
        dt_save=0.1, dt_initial=0.05,
        dt_max_weld=0.1, dt_max_cool=0.1,
    )
    solver = ThermalSolver2D(params)
    results = solver.solve()
    print(f"Temperature shape: {results['temperature'].shape}")
    print(f"Times: {results['times'][:5]}...{results['times'][-3:]}")
    print(f"dt_array shape: {results['dt_array'].shape}")
    print(f"T_max final: {np.max(results['temperature'][-1]):.1f}°C")
