"""
3D Transient Heat Diffusion Solver using DOLFINx.

3D transient heat-diffusion solver for generating surrogate training and
validation data. Nonlinear material properties (C-Mn steel) + 3D Gaussian
volumetric heat source + combined film-coefficient h_film(T) BC.

PDE:  ρ·cp(T)·∂T/∂t = ∇·(k(T)·∇T) + Q(x,y,z)
BC:   k(T)·∂T/∂n + h_film(T)·(T - T∞) = 0   (combined convection + radiation, Ghafouri 2020)
IC:   T(x,y,z,0) = T_ambient

Heat source is a VOLUMETRIC body source (Q * v * dx in weak form):
  Q(x,y,z) = Q_peak_vol * exp(-r_xy^2/(2*sigma^2)) * exp(-(z_max-z)^2/(2*sigma_z^2))
where sigma_z controls depth penetration (default 2*sigma).

Unit system: mm-based (W/(mm·K), tonne/mm³, etc.)

Usage:
    solver = ThermalSolver3D(params)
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
# C-Mn Steel Material Properties (Piecewise Linear, 9 points)
# ============================================================

# Density [tonne/mm³]
CMN_RHO = 7.850e-6

# k(T) breakpoints -- same as physics_material.py
_CMN_k_T = [0.0, 100.0, 300.0, 450.0, 550.0, 600.0, 720.0, 800.0, 1450.0]
_CMN_k_V = [51.9e-3, 51.1e-3, 46.1e-3, 41.05e-3, 37.5e-3,
            35.6e-3, 30.64e-3, 26.0e-3, 29.45e-3]

# cp(T) breakpoints -- same as physics_material.py
_CMN_cp_T = [0.0, 100.0, 300.0, 450.0, 550.0, 600.0, 720.0, 800.0, 1450.0]
_CMN_cp_V = [450.0, 499.2, 565.5, 630.5, 705.5, 773.3, 1080.4, 931.0, 437.93]


def get_k(T_celsius: float) -> float:
    """Thermal conductivity k(T) [W/(mm·K)] -- C-Mn piecewise linear, 9 points.

    Matches physics_material.py k_of_T() exactly.
    Clamped extrapolation outside [0, 1450] C.
    """
    return float(np.interp(float(T_celsius), _CMN_k_T, _CMN_k_V))


def get_cp(T_celsius: float) -> float:
    """Specific heat cp(T) [J/(kg·K)] -- C-Mn piecewise linear, 9 points.

    Matches physics_material.py cp_of_T() exactly.
    Clamped extrapolation outside [0, 1450] C.
    """
    return float(np.interp(float(T_celsius), _CMN_cp_T, _CMN_cp_V))


def get_h_film_ufl(T):
    """Combined convection + radiation film coefficient h_film(T) [W/(mm^2·K)].

    Ghafouri et al. (2020), Eq. 6 -- piecewise linear in T [C]:
      h(T) = 0.0668 * T           [W/(m^2·K)]   for T <= 500 C
      h(T) = 0.231 * T - 82.1     [W/(m^2·K)]   for T > 500 C

    Converts to mm units (x1e-6).
    """
    s = 1e-6  # W/(m^2·K) -> W/(mm^2·K)
    h_low = 0.0668 * s * T
    h_high = (0.231 * T - 82.1) * s
    h_expr = ufl.conditional(ufl.le(T, 500.0), h_low, h_high)
    h_expr = ufl.conditional(ufl.lt(T, 0.0), 0.0, h_expr)
    return h_expr


@dataclass
class SimulationParams3D:
    """3D Heat diffusion simulation parameters."""
    # Domain
    Lx: float = 100.0          # mm
    Ly: float = 100.0          # mm
    Lz: float = 20.0           # mm (thickness)
    nx: int = 40               # mesh divisions in x
    ny: int = 40               # mesh divisions in y
    nz: int = 8                # mesh divisions in z

    # Heat source (3D Gaussian, volumetric, optionally moving)
    x0: float = 50.0           # start x [mm]
    y0: float = 50.0           # start y [mm]
    P: float = 2000.0          # power [W]
    sigma: float = 5.0         # Gaussian sigma in xy-plane [mm]
    sigma_z: float = 0.0       # Gaussian sigma in z-depth [mm] (0 = auto: 2*sigma)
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
    extra_waypoints: list = None  # [waypoints_source2, waypoints_source3, ...]

    # Unstructured mesh control (gmsh)
    mesh_size: float = 0.0       # characteristic element size [mm] (0 = auto from nx/ny/nz)
    mesh_seed: int = 0           # gmsh random seed (0 = default, >0 = different mesh each sample)

    # Boundary conditions
    T_ambient: float = 25.0    # ambient temperature [C]
    # h_film(T) = combined convection + radiation (Ghafouri 2020, Eq.6)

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

    # Stiffened panel geometry (None = plain plate)
    stiffeners: dict = None    # {'n_long':2, 'h_web_long':50, 't_web_long':9,
                               #  'n_trans':2, 'h_web_trans':80, 't_web_trans':9}

    # Rotation (post-processing augmentation, stored as metadata)
    rotation_y: int = 0               # Y-axis rotation in degrees (0 or 90)

    # Double curvature (parabolic deflection)
    use_curvature: bool = False
    curvature_radius_x: float = None   # mm (positive=concave up, negative=concave down)
    curvature_radius_y: float = None   # mm (positive=concave up, negative=concave down)

    # Solver (Newton)
    max_newton_iter: int = 25    # max Newton iterations per timestep
    newton_tol: float = 2e-10    # relative correction tolerance (max|dT|/max|T|)


class ThermalSolver3D:
    """3D transient heat diffusion solver with nonlinear material properties.

    PDE:  rho*cp(T)*dT/dt = div(k(T)*grad(T)) + Q(x,y,z)
    BC:   k(T)*dT/dn + h_film(T)*(T - T_amb) = 0  on ALL exterior surfaces
    IC:   T(x,y,z,0) = T_ambient

    Heat source Q is a VOLUMETRIC body source entering the PDE directly.
    """

    def __init__(self, params: SimulationParams3D, msh_path: str = None):
        if not HAS_FENICS:
            raise RuntimeError("DOLFINx is required. Install fenics-dolfinx.")

        self.params = params
        self.comm = MPI.COMM_WORLD
        self.rank = self.comm.Get_rank()
        self.n_procs = self.comm.Get_size()

        # Auto sigma_z: default to 2*sigma
        if params.sigma_z <= 0:
            params.sigma_z = 2.0 * params.sigma

        # z_top function: flat plate default (overridden by curvature)
        self.z_top_func = None

        # Create 3D mesh
        if params.stiffeners is not None:
            self.domain = self._create_gmsh_stiffened_mesh(msh_path=msh_path)
        elif params.mesh_seed > 0:
            self.domain = self._create_gmsh_box_mesh(msh_path=msh_path)
        else:
            self.domain = mesh.create_box(
                self.comm,
                [np.array([0.0, 0.0, 0.0]),
                 np.array([params.Lx, params.Ly, params.Lz])],
                [params.nx, params.ny, params.nz],
                cell_type=mesh.CellType.tetrahedron,
            )

        # Apply curvature deformation
        if params.use_curvature and params.curvature_radius_x is not None \
                and params.curvature_radius_y is not None:
            if params.stiffeners is None and params.mesh_seed <= 0:
                # Non-gmsh path: deform dolfinx domain directly
                self._apply_curvature_deformation()
            else:
                # gmsh path: nodes already deformed via setNode, just set z_top_func
                self._setup_z_top_func()

        self.tdim = self.domain.topology.dim  # = 3
        self.fdim = self.tdim - 1  # = 2 (boundary facets = triangular faces)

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

        # Boundary facets (all exterior triangular faces)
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
            print(f"[ThermalSolver3D] Mesh: {n_nodes} nodes, {n_cells} cells (tetrahedra)")
            print(f"[ThermalSolver3D] Domain: {params.Lx} x {params.Ly} x {params.Lz} mm")
            print(f"[ThermalSolver3D] Divisions: {params.nx} x {params.ny} x {params.nz}")
            if params.waypoints is not None:
                n_wps = len(params.waypoints)
                print(f"[ThermalSolver3D] Heat source: P={params.P:.1f}W, "
                      f"sigma={params.sigma:.1f}mm, sigma_z={params.sigma_z:.1f}mm, "
                      f"multi-line ({params.n_lines} lines), {n_wps} waypoints")
            elif params.torch_speed > 0:
                print(f"[ThermalSolver3D] Heat source: P={params.P:.1f}W, "
                      f"sigma={params.sigma:.1f}mm, sigma_z={params.sigma_z:.1f}mm, "
                      f"start=({params.x0:.1f}, {params.y0:.1f}), "
                      f"speed={params.torch_speed:.1f}mm/s, angle={params.torch_angle:.1f}")
            else:
                print(f"[ThermalSolver3D] Heat source: P={params.P:.1f}W, "
                      f"sigma={params.sigma:.1f}mm, sigma_z={params.sigma_z:.1f}mm "
                      f"at ({params.x0:.1f}, {params.y0:.1f}) [stationary]")

    def _build_cell_dof_map(self):
        """Build cell-to-dof mapping for material property update."""
        num_cells = self.domain.topology.index_map(self.tdim).size_local
        self.cell_dofs = []
        dofmap = self.V.dofmap
        for c in range(num_cells):
            self.cell_dofs.append(dofmap.cell_dofs(c))

    def _create_gmsh_box_mesh(self, msh_path: str = None):
        """Create unstructured tetrahedral mesh using gmsh OCC kernel.

        OCC Box -> MeshAdapt (2D) + Delaunay (3D) + Netgen optimize.
        For polygons with holes, falls back to OCC wire/surface extrude.
        Uses mesh_seed for random mesh variation (different topology each sample).
        Uses mesh_size for element size control (0 = auto from nx/ny/nz).
        If msh_path is given, saves .msh file before importing to dolfinx.
        """
        import gmsh

        p = self.params

        # Determine corner points (same as 2D)
        if p.corner_points is not None:
            pts = np.array(p.corner_points)
        else:
            pts = np.array([[0.0, 0.0], [p.Lx, 0.0], [p.Lx, p.Ly], [0.0, p.Ly]])
        n_pts = len(pts)

        # Mesh size: explicit or auto from nx/ny/nz
        if p.mesh_size > 0:
            mesh_size = p.mesh_size
        else:
            side_lengths = [np.linalg.norm(pts[(i+1) % n_pts] - pts[i]) for i in range(n_pts)]
            char_length = np.mean(side_lengths)
            mesh_size = char_length / max(p.nx, p.ny, p.nz)

        gmsh.initialize()
        gmsh.option.setNumber("General.Terminal", 0)

        # Only rank 0 creates the gmsh model; model_to_mesh distributes to all ranks
        if self.rank == 0:
            gmsh.model.add("box_domain_3d")

            # MeshAdapt (2D surface) + Delaunay (3D volume) + Netgen optimize
            gmsh.option.setNumber("Mesh.Algorithm", 1)      # MeshAdapt
            gmsh.option.setNumber("Mesh.Algorithm3D", 1)     # Delaunay
            gmsh.option.setNumber("Mesh.OptimizeNetgen", 1)

            # Random seed for mesh variation
            if p.mesh_seed > 0:
                gmsh.option.setNumber("Mesh.RandomSeed", p.mesh_seed)

            occ = gmsh.model.occ
            has_holes = (p.holes is not None and len(p.holes) > 0)

            if n_pts == 4 and not has_holes:
                # Simple rectangle: OCC addBox
                occ.addBox(float(pts[0, 0]), float(pts[0, 1]), 0.0,
                           float(pts[2, 0] - pts[0, 0]),
                           float(pts[2, 1] - pts[0, 1]),
                           float(p.Lz))
            else:
                # General polygon (with optional holes): OCC wire + extrude
                outer_pts = []
                for x, y in pts:
                    outer_pts.append(occ.addPoint(float(x), float(y), 0.0))
                outer_lines = []
                for i in range(n_pts):
                    outer_lines.append(occ.addLine(outer_pts[i],
                                                   outer_pts[(i + 1) % n_pts]))
                outer_wire = occ.addWire(outer_lines)
                surface_wires = [outer_wire]

                if has_holes:
                    for hole_pts in p.holes:
                        hole_arr = np.array(hole_pts)
                        n_hole = len(hole_arr)
                        hgp = [occ.addPoint(float(x), float(y), 0.0)
                               for x, y in hole_arr]
                        hlines = [occ.addLine(hgp[i], hgp[(i + 1) % n_hole])
                                  for i in range(n_hole)]
                        surface_wires.append(occ.addWire(hlines))

                surf = occ.addPlaneSurface(surface_wires)
                occ.extrude([(2, surf)], 0, 0, float(p.Lz))

            occ.synchronize()

            # Set mesh size on all geometry points
            gmsh.model.mesh.setSize(gmsh.model.getEntities(0), mesh_size)

            # Physical groups (required for dolfinx import)
            volumes = gmsh.model.getEntities(3)
            gmsh.model.addPhysicalGroup(3, [v[1] for v in volumes], 1, "Volume")
            surfaces = gmsh.model.getEntities(2)
            gmsh.model.addPhysicalGroup(2, [s[1] for s in surfaces], 2, "Boundary")

            # Generate 3D tetrahedral mesh + Netgen quality optimization
            gmsh.model.mesh.generate(3)
            gmsh.model.mesh.optimize("Netgen")
            gmsh.model.mesh.optimize("Netgen")

            # Apply curvature deformation to gmsh nodes BEFORE saving .msh
            if p.use_curvature and p.curvature_radius_x is not None \
                    and p.curvature_radius_y is not None:
                R_x = p.curvature_radius_x
                R_y = p.curvature_radius_y
                T = p.Lz
                cx = p.Lx / 2.0
                cy = p.Ly / 2.0

                node_tags, coords_flat, _ = gmsh.model.mesh.getNodes()
                crds = np.array(coords_flat).reshape(-1, 3)

                z_ratio = crds[:, 2] / T
                dz = (crds[:, 0] - cx)**2 / (2.0 * R_x) + \
                     (crds[:, 1] - cy)**2 / (2.0 * R_y)
                dzdx = (crds[:, 0] - cx) / R_x
                dzdy = (crds[:, 1] - cy) / R_y
                n_mag = np.sqrt(dzdx**2 + dzdy**2 + 1.0)
                nx_n = -dzdx / n_mag
                ny_n = -dzdy / n_mag
                nz_n = 1.0 / n_mag

                new_x = crds[:, 0] + z_ratio * T * nx_n
                new_y = crds[:, 1] + z_ratio * T * ny_n
                new_z = dz + z_ratio * T * nz_n

                for idx, tag in enumerate(node_tags):
                    gmsh.model.mesh.setNode(
                        int(tag), [new_x[idx], new_y[idx], new_z[idx]], [])

                max_sag = float(np.max(np.abs(dz)))
                print(f"  [gmsh curvature] R_x={R_x:.1f}, R_y={R_y:.1f}, "
                      f"max_sag={max_sag:.2f}mm")

            # Save .msh file if requested (after curvature deformation)
            if msh_path:
                gmsh.write(msh_path)

        # Remove surface (dim=2) physical groups to prevent
        # "Duplicate mesh entity detected" in model_to_mesh.
        # Boundary facets are created via exterior_facet_indices in __init__.
        if self.rank == 0:
            pg2 = gmsh.model.getPhysicalGroups(2)
            if pg2:
                gmsh.model.removePhysicalGroups(pg2)

        # Import to dolfinx
        try:
            from dolfinx.io.gmsh import model_to_mesh
        except ImportError:
            from dolfinx.io import gmshio
            model_to_mesh = gmshio.model_to_mesh

        result = model_to_mesh(gmsh.model, self.comm, 0, gdim=3)
        if hasattr(result, 'mesh'):
            domain = result.mesh
        elif isinstance(result, tuple):
            domain = result[0]
        else:
            domain = result

        gmsh.finalize()
        return domain

    def _apply_curvature_deformation(self):
        """Apply double curvature deformation to mesh nodes.

        Parabolic deflection with normal-direction edge treatment:
          dz(x,y) = (x - cx)^2 / (2*R_x) + (y - cy)^2 / (2*R_y)

        Nodes are offset along the surface normal so that:
          - Bottom surface (z_ratio=0) sits on the curved base
          - Top surface (z_ratio=1) is offset by thickness T along the normal
          - Edges are tilted (not vertical), maintaining uniform thickness

        Sign convention: R > 0 = concave up (bowl), R < 0 = concave down (dome).
        """
        p = self.params
        R_x = p.curvature_radius_x
        R_y = p.curvature_radius_y
        T = p.Lz
        cx = p.Lx / 2.0
        cy = p.Ly / 2.0

        coords = self.domain.geometry.x  # [N, 3] mutable array

        z_ratio = coords[:, 2] / T  # 0=bottom, 1=top

        # Bottom surface curvature
        dz = (coords[:, 0] - cx)**2 / (2.0 * R_x) + \
             (coords[:, 1] - cy)**2 / (2.0 * R_y)

        # Surface gradient
        dzdx = (coords[:, 0] - cx) / R_x
        dzdy = (coords[:, 1] - cy) / R_y

        # Outward surface normal: n = (-dz/dx, -dz/dy, 1) / |n|
        n_mag = np.sqrt(dzdx**2 + dzdy**2 + 1.0)
        nx = -dzdx / n_mag
        ny = -dzdy / n_mag
        nz = 1.0 / n_mag

        # Deform: base curvature + normal-direction thickness offset
        coords[:, 0] += z_ratio * T * nx
        coords[:, 1] += z_ratio * T * ny
        coords[:, 2] = dz + z_ratio * T * nz

        # Store z_top function for curved heat source positioning
        def z_top_func(x_arr, y_arr, _cx=cx, _cy=cy, _Rx=R_x, _Ry=R_y, _T=T):
            dz_val = (x_arr - _cx)**2 / (2.0 * _Rx) + (y_arr - _cy)**2 / (2.0 * _Ry)
            dzdx_val = (x_arr - _cx) / _Rx
            dzdy_val = (y_arr - _cy) / _Ry
            n_mag_val = np.sqrt(dzdx_val**2 + dzdy_val**2 + 1.0)
            return dz_val + _T / n_mag_val
        self.z_top_func = z_top_func

        max_sag = float(np.max(np.abs(dz)))
        if self.rank == 0:
            print(f"  [DoubleCurvature] R_x={R_x:.1f}mm, R_y={R_y:.1f}mm, "
                  f"max_sag={max_sag:.2f}mm, "
                  f"z_range=[{coords[:, 2].min():.4f}, {coords[:, 2].max():.4f}]")

    def _setup_z_top_func(self):
        """Set z_top_func for curved heat source positioning (without deforming nodes).

        Used when gmsh path already applied curvature via setNode.
        """
        p = self.params
        R_x = p.curvature_radius_x
        R_y = p.curvature_radius_y
        T = p.Lz
        cx = p.Lx / 2.0
        cy = p.Ly / 2.0

        def z_top_func(x_arr, y_arr, _cx=cx, _cy=cy, _Rx=R_x, _Ry=R_y, _T=T):
            dz_val = (x_arr - _cx)**2 / (2.0 * _Rx) + (y_arr - _cy)**2 / (2.0 * _Ry)
            dzdx_val = (x_arr - _cx) / _Rx
            dzdy_val = (y_arr - _cy) / _Ry
            n_mag_val = np.sqrt(dzdx_val**2 + dzdy_val**2 + 1.0)
            return dz_val + _T / n_mag_val
        self.z_top_func = z_top_func

    def _create_gmsh_stiffened_mesh(self, msh_path: str = None):
        """Create stiffened panel mesh using gmsh OCC kernel with Boolean fuse.

        Base plate (z=0 to Lz) + longitudinal stiffeners + transverse frames
        all below plate (z<0). OCC fuse merges into single continuous volume.
        """
        import gmsh

        p = self.params
        s = p.stiffeners
        if s is None:
            raise ValueError("stiffeners dict required for stiffened mesh")

        n_long = s.get('n_long', 0)
        h_web_long = s.get('h_web_long', 50.0)
        t_web_long = s.get('t_web_long', 9.0)
        n_trans = s.get('n_trans', 0)
        h_web_trans = s.get('h_web_trans', 80.0)
        t_web_trans = s.get('t_web_trans', 9.0)

        # Mesh size
        mesh_size = p.mesh_size if p.mesh_size > 0 else 5.0

        gmsh.initialize()
        gmsh.option.setNumber("General.Terminal", 0)

        if self.rank == 0:
            gmsh.model.add("stiffened_panel_3d")
            occ = gmsh.model.occ

            all_volumes = []

            # Base plate (z = 0 to Lz)
            plate = occ.addBox(0, 0, 0, p.Lx, p.Ly, p.Lz)
            all_volumes.append((3, plate))

            # Longitudinal stiffeners (below plate, along X)
            spacing_long = p.Ly / (n_long + 1) if n_long > 0 else 0
            for i in range(n_long):
                yc = spacing_long * (i + 1)
                y0 = yc - t_web_long / 2
                vol = occ.addBox(0, y0, -h_web_long, p.Lx, t_web_long, h_web_long)
                all_volumes.append((3, vol))

            # Transverse frames (below plate, along Y)
            spacing_trans = p.Lx / (n_trans + 1) if n_trans > 0 else 0
            for j in range(n_trans):
                xc = spacing_trans * (j + 1)
                x0 = xc - t_web_trans / 2
                vol = occ.addBox(x0, 0, -h_web_trans, t_web_trans, p.Ly, h_web_trans)
                all_volumes.append((3, vol))

            # Boolean fuse
            if len(all_volumes) > 1:
                fused, _ = occ.fuse([all_volumes[0]], all_volumes[1:])
            else:
                fused = all_volumes

            occ.synchronize()

            # Physical groups
            volumes = gmsh.model.getEntities(3)
            gmsh.model.addPhysicalGroup(3, [v[1] for v in volumes], 1, "Volume")
            surfaces = gmsh.model.getEntities(2)
            gmsh.model.addPhysicalGroup(2, [s_ent[1] for s_ent in surfaces], 2, "Boundary")

            # Mesh settings
            gmsh.option.setNumber("Mesh.CharacteristicLengthMin", mesh_size * 0.5)
            gmsh.option.setNumber("Mesh.CharacteristicLengthMax", mesh_size)
            gmsh.option.setNumber("Mesh.Algorithm3D", 1)  # Delaunay
            if p.mesh_seed > 0:
                gmsh.option.setNumber("Mesh.RandomSeed", p.mesh_seed)

            gmsh.model.mesh.generate(3)

            if msh_path:
                gmsh.write(msh_path)

        # Remove surface physical groups to prevent "Duplicate mesh entity detected"
        if self.rank == 0:
            pg2 = gmsh.model.getPhysicalGroups(2)
            if pg2:
                gmsh.model.removePhysicalGroups(pg2)

        # Import to dolfinx
        try:
            from dolfinx.io.gmsh import model_to_mesh
        except ImportError:
            from dolfinx.io import gmshio
            model_to_mesh = gmshio.model_to_mesh

        result = model_to_mesh(gmsh.model, self.comm, 0, gdim=3)
        if hasattr(result, 'mesh'):
            domain = result.mesh
        elif isinstance(result, tuple):
            domain = result[0]
        else:
            domain = result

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
        """Compute heat source center (x,y) at time t.

        Uses waypoints if available, otherwise falls back to
        torch_speed/torch_angle linear motion.
        Heat source is always applied at z=Lz (top surface) with depth decay.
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
        """Build 3D Gaussian volumetric heat source field Q(x,y,z) at time t.

        Q(x,y,z) = Q_peak_vol * exp(-r_xy^2/(2*sigma^2)) * exp(-(z_max - z)^2/(2*sigma_z^2))

        where:
          Q_peak_vol = P / ((2*pi*sigma^2) * (sqrt(2*pi)*sigma_z))  [W/mm^3]
          r_xy^2 = (x - xc)^2 + (y - yc)^2
          z_max = Lz (heat applied from top surface, decays into depth)

        This is a VOLUMETRIC body source entering the PDE via Q*v*dx.

        Supports three modes:
        1. Legacy: single torch with torch_speed/torch_angle (t_heat_off controls)
        2. Waypoint: single source with 6D waypoints and active flag
        3. Multi-source: primary waypoints + extra_waypoints (sum of Gaussians)
        """
        p = self.params
        Q_field = fem.Function(self.V, name="Q")
        coords = self.V.tabulate_dof_coordinates()[:, :3]  # [N, 3]
        n_dofs = len(coords)
        Q_vals = np.zeros(n_dofs)

        # Volumetric peak: normalize so that triple integral of Q = P
        # int Q dV = Q_peak_vol * (2*pi*sigma^2) * (sqrt(2*pi)*sigma_z) = P
        # => Q_peak_vol = P / ((2*pi*sigma^2) * (sqrt(2*pi)*sigma_z))
        coeff = p.P / (2.0 * np.pi * p.sigma**2 * np.sqrt(2.0 * np.pi) * p.sigma_z)
        inv_2sig2_xy = 1.0 / (2.0 * p.sigma**2)
        inv_2sig2_z = 1.0 / (2.0 * p.sigma_z**2)

        # z_top: curved surface function or flat Lz
        z_top_func = self.z_top_func  # None for flat plates

        def _compute_gaussian_3d(xc, yc, coords_local):
            """Compute 3D Gaussian volumetric heat source values."""
            r_xy2 = (coords_local[:, 0] - xc)**2 + (coords_local[:, 1] - yc)**2
            if z_top_func is not None:
                z_top = z_top_func(coords_local[:, 0], coords_local[:, 1])
            else:
                z_top = p.Lz
            dz2 = (z_top - coords_local[:, 2])**2
            return coeff * np.exp(-r_xy2 * inv_2sig2_xy) * np.exp(-dz2 * inv_2sig2_z)

        if p.waypoints is not None:
            # --- Primary source ---
            active = self._get_active_at_time(t)
            if active > 0:
                xc, yc = self._heat_source_position(t)
                Q_vals += active * _compute_gaussian_3d(xc, yc, coords)

            # --- Extra sources (simultaneous heating) ---
            if p.extra_waypoints is not None:
                for extra_wps in p.extra_waypoints:
                    xc_e, yc_e, active_e = self._interpolate_waypoints(extra_wps, t)
                    if active_e > 0:
                        Q_vals += active_e * _compute_gaussian_3d(xc_e, yc_e, coords)
        else:
            # Legacy mode: single torch
            if p.t_heat_off > 0 and t > p.t_heat_off:
                Q_field.x.array[:n_dofs] = 0.0
                return Q_field
            xc, yc = self._heat_source_position(t)
            Q_vals = _compute_gaussian_3d(xc, yc, coords)

        Q_field.x.array[:n_dofs] = Q_vals
        return Q_field

    def _setup_solver(self):
        """Setup reusable UFL forms, compiled forms, matrix, and KSP for time stepping.

        Called once before the time loop. Creates persistent solver objects
        to avoid MPI communicator leaks from repeated KSP creation.

        Weak form (volumetric heat source Q * v * dx):
          F = rho*cp*(T-T_n)/dt * v * dx
            + k*dot(grad(T), grad(v)) * dx
            - Q * v * dx                          <-- VOLUMETRIC body source
            + h_film*(T - T_amb) * v * ds          <-- convection+radiation on ALL surfaces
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
            n_iter: number of Newton iterations
            rel_err: relative correction error
            res_norm: residual norm
            converged: True if converged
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

            # Solve J*dT = -F
            ksp.setOperators(A)
            ksp.solve(b, delta_T.x.petsc_vec)
            delta_T.x.scatter_forward()
            b.destroy()

            # Update solution: T_sol += dT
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

            if res_norm < 1e-10:
                converged = True
                break

        return T_sol.x.array.copy(), newton_i + 1, rel_err, res_norm, converged

    def _get_cell_connectivity(self) -> np.ndarray:
        """Get tetrahedral cell connectivity [n_cells, 4] for output."""
        self.domain.topology.create_connectivity(self.tdim, 0)
        conn = self.domain.topology.connectivity(self.tdim, 0)
        num_cells = self.domain.topology.index_map(self.tdim).size_local
        cells = np.zeros((num_cells, 4), dtype=np.int64)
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
        coords = self.V.tabulate_dof_coordinates()[:, :3]  # [N, 3]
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
            print(f"[ThermalSolver3D] Adaptive time stepping:")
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
            xdmf_path = Path(xdmf_dir or ".") / "thermal_3d.xdmf"
            xdmf_path.parent.mkdir(parents=True, exist_ok=True)
            xdmf_file = io.XDMFFile(self.comm, str(xdmf_path), "w")
            xdmf_file.write_mesh(self.domain)
            print(f"[ThermalSolver3D] XDMF output: {xdmf_path}")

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
            sta_file.write("  3D TRANSIENT THERMAL ANALYSIS - STATUS FILE (ADAPTIVE TIME STEPPING)\n")
            sta_file.write("=" * 120 + "\n")
            # Volumetric peak
            Q_peak = p.P / (2.0 * np.pi * p.sigma**2 * np.sqrt(2.0 * np.pi) * p.sigma_z)
            sta_file.write(f"  Material:    C-Mn Steel\n")
            sta_file.write(f"  BC model:    h_film(T) combined conv+rad on ALL surfaces (Ghafouri 2020)\n")
            sta_file.write(f"  Domain:      Box {p.Lx} x {p.Ly} x {p.Lz} mm\n")
            sta_file.write(f"  Mesh:        {p.nx} x {p.ny} x {p.nz} tetrahedra\n")
            sta_file.write(f"  Heat source: P={p.P:.1f}W, sigma={p.sigma:.1f}mm, "
                           f"sigma_z={p.sigma_z:.1f}mm, "
                           f"Q_peak_vol={Q_peak:.4f} W/mm3")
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
                      f"T_max={T_max:.1f}C, iter={n_iter}, dt={dt:.6f}s, "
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
            print(f"[ThermalSolver3D] Computing gradients and Laplacian "
                  f"({n_saved} mandatory frames, {total_steps} total steps)...")

        grad_x, grad_y, grad_z, laplacian = self._compute_gradient_laplacian_fem(T_history)

        # Write all fields to XDMF (Grad, Lap, HeatSource)
        if xdmf_file is not None:
            from dolfinx.fem import Function
            grad_x_fn = Function(self.V)
            grad_y_fn = Function(self.V)
            grad_z_fn = Function(self.V)
            lap_fn = Function(self.V)
            q_fn = Function(self.V)
            grad_x_fn.name = "Grad_T_X_FEM"
            grad_y_fn.name = "Grad_T_Y_FEM"
            grad_z_fn.name = "Grad_T_Z_FEM"
            lap_fn.name = "Lapla_T_FEM"
            q_fn.name = "Heat_Source"
            for t_idx in range(n_saved):
                grad_x_fn.x.array[:n_nodes] = grad_x[t_idx]
                grad_y_fn.x.array[:n_nodes] = grad_y[t_idx]
                grad_z_fn.x.array[:n_nodes] = grad_z[t_idx]
                lap_fn.x.array[:n_nodes] = laplacian[t_idx]
                q_fn.x.array[:n_nodes] = Q_history[t_idx]
                xdmf_file.write_function(grad_x_fn, times[t_idx])
                xdmf_file.write_function(grad_y_fn, times[t_idx])
                xdmf_file.write_function(grad_z_fn, times[t_idx])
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
            grad_z_global = self._gather_array2d(grad_z)
            laplacian_global = self._gather_array2d(laplacian)
            cells_global = self._gather_cells()
        else:
            coords_global = coords.astype(np.float64)
            T_history_global = T_history
            Q_history_global = Q_history
            grad_x_global = grad_x
            grad_y_global = grad_y
            grad_z_global = grad_z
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
                'grad_z': grad_z_global,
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
            print(f"[ThermalSolver3D] Done. {total_steps} steps, {total_cutbacks} cutbacks, "
                  f"{n_saved} data frames. Final T_max={final_T_max:.1f}C")

        return results

    def _compute_gradient_laplacian_fem(self, T_history: np.ndarray) -> Tuple:
        """Compute FEM L2-projected gradient and Laplacian for all timesteps.

        Uses DOLFINx weak form projection:
            integral (grad_T_proj)*v dx = integral grad(T)*v dx  (for gradient)
            integral (Lap_proj)*v dx = -integral grad(T)*grad(v) dx  (for Laplacian, weak form)

        Returns:
            grad_x: [n_steps, N] float32
            grad_y: [n_steps, N] float32
            grad_z: [n_steps, N] float32
            laplacian: [n_steps, N] float32
        """
        n_steps_total = T_history.shape[0]
        n_nodes = T_history.shape[1]

        grad_x = np.zeros_like(T_history)
        grad_y = np.zeros_like(T_history)
        grad_z = np.zeros_like(T_history)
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
        L_gz = ufl.grad(T_func)[2] * v * dx
        L_lap = -ufl.dot(ufl.grad(T_func), ufl.grad(v)) * dx

        # Compile forms once
        a_compiled = fem.form(a_mass)
        L_gx_compiled = fem.form(L_gx)
        L_gy_compiled = fem.form(L_gy)
        L_gz_compiled = fem.form(L_gz)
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

            # Gradient z
            b_gz = fem.petsc.assemble_vector(L_gz_compiled)
            b_gz.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
            ksp.solve(b_gz, sol_vec.x.petsc_vec)
            sol_vec.x.scatter_forward()
            grad_z[t_idx, :] = sol_vec.x.array[:n_nodes].astype(np.float32)
            b_gz.destroy()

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

        return grad_x, grad_y, grad_z, laplacian

    def _build_edge_index(self) -> np.ndarray:
        """Build bidirectional edge_index from tetrahedral mesh connectivity.

        Each tetrahedron has 6 edges (4 choose 2).

        Returns:
            edge_index: [2, 2*n_unique_edges] int64 (COO format)
        """
        self.domain.topology.create_connectivity(self.tdim, 0)
        connectivity = self.domain.topology.connectivity(self.tdim, 0)
        num_cells = self.domain.topology.index_map(self.tdim).size_local

        edges_set = set()
        for c in range(num_cells):
            nodes = connectivity.links(c)
            # Tetrahedron has 6 edges (all pairs of 4 nodes)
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
            print(f"[ThermalSolver3D] Edge index: {len(edges_set)} unique edges, "
                  f"{edge_index.shape[1]} bidirectional")

        return edge_index

    def _compute_boundary_info(self) -> Tuple[np.ndarray, np.ndarray]:
        """Detect boundary nodes and compute outward normals from mesh topology.

        Works for 3D box domain. Boundary facets are triangular faces on the
        exterior of the tetrahedral mesh.

        Returns:
            boundary_nodes: [B] int32
            boundary_normals: [B, 3] float32
        """
        coords = self.V.tabulate_dof_coordinates()[:, :3]

        # Find boundary facets (triangular faces in 3D) from mesh topology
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

        # Accumulate normals from boundary triangular faces
        node_normal_accum = {int(n): np.zeros(3) for n in boundary_indices}

        for f in boundary_facets:
            nodes = conn_f2v.links(f)
            if len(nodes) >= 3:
                p0 = coords[nodes[0]]
                p1 = coords[nodes[1]]
                p2 = coords[nodes[2]]
                # Triangle normal: cross product of two edges
                e1 = p1 - p0
                e2 = p2 - p0
                normal = np.cross(e1, e2)
                norm_len = np.linalg.norm(normal)
                if norm_len < 1e-12:
                    continue
                normal /= norm_len

                # Ensure outward: should point away from centroid
                midpoint = (p0 + p1 + p2) / 3.0
                if np.dot(normal, midpoint - centroid) < 0:
                    normal = -normal

                for n in nodes:
                    node_normal_accum[int(n)] += normal

        # Normalize accumulated normals
        normals_3d = np.zeros((len(boundary_indices), 3), dtype=np.float32)
        for i, idx in enumerate(boundary_indices):
            n = node_normal_accum[idx]
            norm_len = np.linalg.norm(n)
            if norm_len > 0:
                normals_3d[i] = (n / norm_len).astype(np.float32)

        if self.rank == 0:
            print(f"[ThermalSolver3D] Boundary: {len(boundary_indices)} nodes")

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
        """Gather DOF coordinates to rank 0 as global array [N_global, 3]."""
        coords = self.V.tabulate_dof_coordinates()[:, :3]
        _, local_size, global_size, local_range = self._get_l2g_map()

        owned_coords = coords[:local_size].copy()
        all_coords = self.comm.gather(owned_coords, root=0)
        all_ranges = self.comm.gather(local_range, root=0)

        if self.rank == 0:
            result = np.zeros((global_size, 3), dtype=coords.dtype)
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

        local_cells = np.zeros((num_cells_local, 4), dtype=np.int64)
        dofmap = self.V.dofmap
        for c in range(num_cells_local):
            local_dofs = dofmap.cell_dofs(c)
            local_cells[c, :] = [l2g[d] for d in local_dofs]

        all_cells = self.comm.gather(local_cells, root=0)

        if self.rank == 0:
            return np.vstack(all_cells)
        return None

    def _build_edge_index_from_cells(self, cells):
        """Build bidirectional edge_index from global cell connectivity (rank 0 only).

        Each tetrahedron has 6 edges.
        """
        edges_set = set()
        for c in range(len(cells)):
            nodes = cells[c]
            for i in range(4):
                for j in range(i + 1, 4):
                    n_i, n_j = int(nodes[i]), int(nodes[j])
                    edges_set.add((min(n_i, n_j), max(n_i, n_j)))

        src_list, dst_list = [], []
        for i, j in edges_set:
            src_list.extend([i, j])
            dst_list.extend([j, i])

        edge_index = np.array([src_list, dst_list], dtype=np.int64)
        print(f"[ThermalSolver3D] Edge index: {len(edges_set)} unique edges, "
              f"{edge_index.shape[1]} bidirectional")
        return edge_index

    def _compute_boundary_info_from_cells(self, cells, coords):
        """Compute boundary nodes and normals from global cells/coords (rank 0 only).

        Boundary faces = triangular faces shared by exactly 1 tetrahedron.
        Each tet has 4 triangular faces.
        """
        # Count face occurrences
        face_count = {}
        for c in range(len(cells)):
            nodes = cells[c]
            # 4 faces of a tetrahedron: each is a combination of 3 out of 4 nodes
            faces = [
                tuple(sorted([int(nodes[0]), int(nodes[1]), int(nodes[2])])),
                tuple(sorted([int(nodes[0]), int(nodes[1]), int(nodes[3])])),
                tuple(sorted([int(nodes[0]), int(nodes[2]), int(nodes[3])])),
                tuple(sorted([int(nodes[1]), int(nodes[2]), int(nodes[3])])),
            ]
            for face in faces:
                face_count[face] = face_count.get(face, 0) + 1

        boundary_faces = [f for f, count in face_count.items() if count == 1]

        # Boundary nodes
        boundary_node_set = set()
        for n1, n2, n3 in boundary_faces:
            boundary_node_set.add(n1)
            boundary_node_set.add(n2)
            boundary_node_set.add(n3)
        boundary_indices = np.array(sorted(boundary_node_set), dtype=np.int32)

        # Compute outward normals
        centroid = np.mean(coords, axis=0)
        node_normal_accum = {int(n): np.zeros(3) for n in boundary_indices}

        for n1, n2, n3 in boundary_faces:
            p0 = coords[n1]
            p1 = coords[n2]
            p2 = coords[n3]
            e1 = p1 - p0
            e2 = p2 - p0
            normal = np.cross(e1, e2)
            norm_len = np.linalg.norm(normal)
            if norm_len < 1e-12:
                continue
            normal /= norm_len

            midpoint = (p0 + p1 + p2) / 3.0
            if np.dot(normal, midpoint - centroid) < 0:
                normal = -normal

            node_normal_accum[n1] += normal
            node_normal_accum[n2] += normal
            node_normal_accum[n3] += normal

        normals_3d = np.zeros((len(boundary_indices), 3), dtype=np.float32)
        for i, idx in enumerate(boundary_indices):
            n = node_normal_accum[idx]
            norm_len = np.linalg.norm(n)
            if norm_len > 0:
                normals_3d[i] = (n / norm_len).astype(np.float32)

        print(f"[ThermalSolver3D] Boundary: {len(boundary_indices)} nodes, "
              f"{len(boundary_faces)} faces")
        return boundary_indices, normals_3d


if __name__ == "__main__":
    # Quick test with adaptive time stepping
    params = SimulationParams3D(
        Lx=100.0, Ly=100.0, Lz=20.0,
        nx=30, ny=30, nz=6,
        x0=50.0, y0=50.0, P=2000.0, sigma=5.0,
        T_ambient=25.0,
        cooling_time=10.0,
        dt_save=0.1, dt_initial=0.05,
        dt_max_weld=0.1, dt_max_cool=0.1,
    )
    solver = ThermalSolver3D(params)
    results = solver.solve()
    print(f"Temperature shape: {results['temperature'].shape}")
    print(f"Coords shape: {results['coords'].shape}")
    print(f"Cells shape: {results['cells'].shape}")
    print(f"Times: {results['times'][:5]}...{results['times'][-3:]}")
    print(f"dt_array shape: {results['dt_array'].shape}")
    print(f"T_max final: {np.max(results['temperature'][-1]):.1f}C")
    print(f"grad_x shape: {results['grad_x'].shape}")
    print(f"grad_y shape: {results['grad_y'].shape}")
    print(f"grad_z shape: {results['grad_z'].shape}")
    print(f"laplacian shape: {results['laplacian'].shape}")
    print(f"Edge index shape: {results['edge_index'].shape}")
    print(f"Boundary nodes: {len(results['boundary_nodes'])}")
    print(f"Boundary normals shape: {results['boundary_normals'].shape}")
