import os
import numpy as np
from tqdm import tqdm

import ufl
from mpi4py import MPI
from petsc4py import PETSc

from dolfinx import fem
from dolfinx import mesh as dmesh
from dolfinx.io import gmshio, XDMFFile
import dolfinx.fem.petsc as fem_petsc


# -----------------------------
# Electrode tagging (same as  4/6, proven working)
# -----------------------------
def tag_electrodes_full_lateral(
    msh_file="mesh/leg_3d.msh",
    rx=0.06, ry=0.04, height=0.25,
    n_elec=16,
):
    domain, _, _ = gmshio.read_from_msh(msh_file, MPI.COMM_WORLD, gdim=3)
    fdim = domain.topology.dim - 1

    bfacets = dmesh.locate_entities_boundary(
        domain, fdim, lambda x: np.full(x.shape[1], True, dtype=bool)
    )
    mids = dmesh.compute_midpoints(domain, fdim, bfacets)

    z = mids[:, 2]
    lateral = (z > 0.01) & (z < (height - 0.01))

    theta = np.arctan2(mids[:, 1] / ry, mids[:, 0] / rx)
    theta = np.mod(theta, 2*np.pi)
    theta = np.mod(theta + (np.pi / n_elec), 2*np.pi)

    sector = 2*np.pi / n_elec
    k = np.floor(theta / sector).astype(np.int32)
    elec_id = 10 + (k + 1)  # 11..26

    tagged_facets = bfacets[lateral]
    tagged_values = elec_id[lateral]
    ft = dmesh.meshtags(domain, fdim, tagged_facets, tagged_values)

    if domain.comm.rank == 0:
        uniq = set(np.unique(tagged_values).tolist())
        missing = sorted(list(set(range(11, 27)) - uniq))
        print("Electrodes OK, missing tags:", missing)

    return domain, ft


def pick_reference_dof(V, height=0.25):
    dofs = fem.locate_dofs_geometrical(V, lambda x: np.isclose(x[2], 0.0))
    if dofs.size == 0:
        dofs = fem.locate_dofs_geometrical(V, lambda x: np.isclose(x[2], height))
    return dofs[:1]


# -----------------------------
# Forward solve (Neumann electrodes, same as  4)
# -----------------------------
def forward_solve_u(domain, facet_tags, stim_index, sigma_coeff, n_elec=16, I0=1.0):
    ds = ufl.Measure("ds", domain=domain, subdomain_data=facet_tags)
    dx = ufl.Measure("dx", domain=domain)

    V = fem.functionspace(domain, ("Lagrange", 1))
    u = ufl.TrialFunction(V)
    v = ufl.TestFunction(V)

    one = fem.Constant(domain, PETSc.ScalarType(1.0))
    areas = np.zeros(n_elec, dtype=np.float64)
    for k in range(n_elec):
        areas[k] = fem.assemble_scalar(fem.form(one * ds(11 + k)))

    I = np.zeros(n_elec, dtype=np.float64)
    I[stim_index] = I0
    I[(stim_index + 1) % n_elec] = -I0

    L = PETSc.ScalarType(0.0) * v * dx
    for k in range(n_elec):
        gk = PETSc.ScalarType(I[k] / areas[k]) if areas[k] > 0 else PETSc.ScalarType(0.0)
        L += gk * v * ds(11 + k)

    a = sigma_coeff * ufl.inner(ufl.grad(u), ufl.grad(v)) * dx

    ref = pick_reference_dof(V)
    bc = fem.dirichletbc(PETSc.ScalarType(0.0), ref, V)

    problem = fem_petsc.LinearProblem(
        a, L, bcs=[bc],
        petsc_options={"ksp_type": "gmres", "pc_type": "ilu"}
    )
    uh = problem.solve()
    return V, uh


def electrode_voltages_from_u(domain, facet_tags, uh, n_elec=16):
    ds = ufl.Measure("ds", domain=domain, subdomain_data=facet_tags)
    one = fem.Constant(domain, PETSc.ScalarType(1.0))

    areas = np.zeros(n_elec, dtype=np.float64)
    U = np.zeros(n_elec, dtype=np.float64)
    for k in range(n_elec):
        eid = 11 + k
        areas[k] = fem.assemble_scalar(fem.form(one * ds(eid)))
        U[k] = fem.assemble_scalar(fem.form(uh * one * ds(eid))) / areas[k]

    U = U - np.mean(U)
    return U


# -----------------------------
# Measurement vector packing (optionally exclude drive electrodes)
# -----------------------------
def flatten_V(Vmat, exclude_drive=True):
    """
    Vmat: (16,16)
    Returns y vector and a boolean mask over entries.
    """
    n = Vmat.shape[0]
    mask = np.ones((n, n), dtype=bool)
    if exclude_drive:
        for p in range(n):
            mask[p, p] = False
            mask[p, (p + 1) % n] = False
    y = Vmat[mask]
    return y, mask


# -----------------------------
# Region (superpixel) definition on cells
# -----------------------------
def build_regions(domain, rx=0.06, ry=0.04, height=0.25,
                  n_theta=16, n_z=8, n_r=2):
    """
    Assign each cell to a region id based on:
      theta bin, z bin, radial bin
    Returns:
      region_id_per_cell (local)
      n_regions
    """
    tdim = domain.topology.dim
    imap = domain.topology.index_map(tdim)
    n_local = imap.size_local
    cells = np.arange(n_local, dtype=np.int32)

    mids = dmesh.compute_midpoints(domain, tdim, cells)

    # ellipse-normalized coordinates
    ax = mids[:, 0] / rx
    ay = mids[:, 1] / ry
    rr = np.sqrt(ax*ax + ay*ay)  # 0..~1
    theta = np.mod(np.arctan2(ay, ax), 2*np.pi)

    # bins
    theta_bin = np.floor(theta / (2*np.pi / n_theta)).astype(int)
    theta_bin = np.clip(theta_bin, 0, n_theta - 1)

    z = mids[:, 2]
    z_bin = np.floor(z / (height / n_z)).astype(int)
    z_bin = np.clip(z_bin, 0, n_z - 1)

    r_bin = np.floor(rr / (1.0 / n_r)).astype(int)
    r_bin = np.clip(r_bin, 0, n_r - 1)

    region_id = (z_bin * (n_theta * n_r)) + (theta_bin * n_r) + r_bin
    n_regions = n_z * n_theta * n_r

    return region_id.astype(np.int32), n_regions


# -----------------------------
# Jacobian by finite-difference on regions
# -----------------------------
def build_J_regions(domain, facet_tags, region_id, n_regions,
                    Vbase, mask, sigma0=1.0, eps=0.02, n_elec=16):
    """
    Build J (m x n_regions) where m = number of kept measurements.
    Perturb conductivity in all cells belonging to one region at a time.
    """
    comm = domain.comm
    assert comm.size == 1, "Run this script in SERIAL for  7 (comm.size must be 1)."

    # baseline measurement vector
    y0 = Vbase[mask]

    # DG0 sigma field
    Q = fem.functionspace(domain, ("DG", 0))
    sigma = fem.Function(Q)
    sigma.x.array[:] = sigma0

    # local cells list per region
    cell_lists = []
    for rid in range(n_regions):
        cell_lists.append(np.where(region_id == rid)[0])

    J = np.zeros((y0.size, n_regions), dtype=np.float64)

    print(f"Building region-Jacobian: m={y0.size}, n_regions={n_regions}, eps={eps}")

    for rid in tqdm(range(n_regions)):
        cells = cell_lists[rid]
        if cells.size == 0:
            continue

        # perturb region
        sigma.x.array[cells] += eps

        # compute voltages for all patterns
        Vp = np.zeros((n_elec, n_elec), dtype=np.float64)
        for p in range(n_elec):
            _, uh = forward_solve_u(domain, facet_tags, p, sigma, n_elec=n_elec)
            Vp[p, :] = electrode_voltages_from_u(domain, facet_tags, uh, n_elec=n_elec)

        yp = Vp[mask]
        J[:, rid] = (yp - y0) / eps

        # restore
        sigma.x.array[cells] -= eps

    return y0, J


def tikhonov(J, dV_vec, lam=1e-2):
    JTJ = J.T @ J
    rhs = J.T @ dV_vec
    A = JTJ + (lam**2) * np.eye(JTJ.shape[0])
    x = np.linalg.solve(A, rhs)
    return x


def main():
    os.makedirs("data", exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    # Load  4 data (baseline + deltaV)
    Vbase = np.load("data/voltages_w1.npy")   # (16,16), sigma=1.0
    dV = np.load("data/deltaV.npy")           # (16,16)
    dV_vec, mask = flatten_V(dV, exclude_drive=True)

    # Load mesh + electrode tags
    domain, facet_tags = tag_electrodes_full_lateral()

    # Build regions
    region_id, n_regions = build_regions(domain, n_theta=16, n_z=8, n_r=2)  # 256 regions

    # Build region Jacobian
    y0, J = build_J_regions(domain, facet_tags, region_id, n_regions, Vbase, mask,
                            sigma0=1.0, eps=0.02, n_elec=16)

    np.save("data/J_regions.npy", J)
    print("Saved: data/J_regions.npy", J.shape)

    # Reconstruct
    dsigma_regions = tikhonov(J, dV_vec, lam=1e-2)
    np.save("data/dsigma_regions.npy", dsigma_regions)
    print("Saved: data/dsigma_regions.npy", dsigma_regions.shape)

    # Map region values back to cells -> DG0 field
    Q = fem.functionspace(domain, ("DG", 0))
    dsigma = fem.Function(Q)
    dsigma.name = "dsigma_regions"
    dsigma.x.array[:] = dsigma_regions[region_id]

    # Export for ParaView
    with XDMFFile(domain.comm, "data/dsigma_regions_field.xdmf", "w") as xdmf:
        xdmf.write_mesh(domain)
        xdmf.write_function(dsigma)

    print("Saved: data/dsigma_regions_field.xdmf")

    # Optional quick images via PyVista
    try:
        import pyvista as pv
        from dolfinx import plot as dplot

        tdim = domain.topology.dim
        try:
            topology, cell_types, geometry = dplot.vtk_mesh(domain, tdim)
        except Exception:
            topology, cell_types, geometry = dplot.create_vtk_mesh(domain, tdim)

        grid = pv.UnstructuredGrid(topology, cell_types, geometry)
        grid.cell_data["dsigma"] = dsigma.x.array.copy()

        # 3D view
        p3 = pv.Plotter(off_screen=True)
        p3.add_mesh(grid, scalars="dsigma", show_edges=False)
        p3.show(screenshot="figures/recon_regions_3d.png")
        print("Saved: figures/recon_regions_3d.png")

        # Slice at mid-height
        zmid = 0.25 / 2.0
        sl = grid.slice(normal="z", origin=(0, 0, zmid))
        p2 = pv.Plotter(off_screen=True)
        p2.add_mesh(sl, scalars="dsigma", show_edges=False)
        p2.show(screenshot="figures/recon_regions_slice.png")
        print("Saved: figures/recon_regions_slice.png")

    except Exception as e:
        print("PyVista visualization skipped:", e)
        print("You can visualize using ParaView: data/dsigma_regions_field.xdmf")


if __name__ == "__main__":
    main()
