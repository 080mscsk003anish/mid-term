import os
import numpy as np
from tqdm import tqdm

import ufl
from mpi4py import MPI
from petsc4py import PETSc

from dolfinx import fem
from dolfinx import mesh as dmesh
from dolfinx.io import gmshio
import dolfinx.fem.petsc as fem_petsc


# -----------------------------
# Electrode tagging (same as  4)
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
    k = np.floor(theta / sector).astype(np.int32)  # 0..15
    elec_id = 10 + (k + 1)  # 11..26

    tagged_facets = bfacets[lateral]
    tagged_values = elec_id[lateral]
    ft = dmesh.meshtags(domain, fdim, tagged_facets, tagged_values)

    if domain.comm.rank == 0:
        uniq = set(np.unique(tagged_values).tolist())
        missing = sorted(list(set(range(11, 27)) - uniq))
        print("Electrodes OK, missing tags:", missing)

    return domain, ft


def pick_reference_dof(V):
    dofs = fem.locate_dofs_geometrical(V, lambda x: np.isclose(x[2], 0.0))
    if dofs.size == 0:
        dofs = fem.locate_dofs_geometrical(V, lambda x: np.isclose(x[2], 0.25))
    return dofs[:1]


# -----------------------------
# Forward solve (same Neumann model)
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
# Build Jacobian by perturbing DG0 conductivity per cell (finite difference)
# -----------------------------
def build_jacobian_fd(domain, facet_tags, sigma0=1.0, eps=0.02, n_elec=16, max_cells=200):
    """
    Finite-difference Jacobian:
      J[:, c] = (V_pert - V_base)/eps  for one cell perturbation.

    To keep  5 fast, we use only the first `max_cells` local cells.
    This is enough to demonstrate reconstruction pipeline.
    """
    comm = domain.comm
    tdim = domain.topology.dim
    Q = fem.functionspace(domain, ("DG", 0))
    sigma = fem.Function(Q)
    sigma.x.array[:] = sigma0

    # Baseline voltages for all patterns
    Vbase = np.zeros((n_elec, n_elec), dtype=np.float64)
    for p in range(n_elec):
        _, uh = forward_solve_u(domain, facet_tags, p, sigma, n_elec=n_elec)
        if comm.rank == 0:
            Vbase[p, :] = electrode_voltages_from_u(domain, facet_tags, uh, n_elec=n_elec)

    # Flatten measurement vector (stack patterns)
    y0 = Vbase.reshape(-1)  # length = n_elec*n_elec

    # Local cells
    imap = domain.topology.index_map(tdim)
    n_local = imap.size_local
    n_use = min(n_local, max_cells)
    cells = np.arange(n_use, dtype=np.int32)

    # Jacobian local columns
    J_local = np.zeros((y0.size, n_use), dtype=np.float64)

    if comm.rank == 0:
        print(f"Building Jacobian by FD on {n_use} cells (demo-sized).")

    for j, c in enumerate(tqdm(cells, disable=(comm.rank != 0))):
        # Perturb only this local cell's DG0 value
        old = sigma.x.array[c]
        sigma.x.array[c] = old + eps

        Vp = np.zeros((n_elec, n_elec), dtype=np.float64)
        for p in range(n_elec):
            _, uh = forward_solve_u(domain, facet_tags, p, sigma, n_elec=n_elec)
            if comm.rank == 0:
                Vp[p, :] = electrode_voltages_from_u(domain, facet_tags, uh, n_elec=n_elec)

        yp = Vp.reshape(-1)
        if comm.rank == 0:
            J_local[:, j] = (yp - y0) / eps

        # restore
        sigma.x.array[c] = old

    # Only rank 0 returns full J_local for demo
    return y0, J_local


def tikhonov_reconstruct(J, dV_vec, lam=1e-2):
    """
    Solve (J^T J + lam^2 I) x = J^T dV
    """
    JTJ = J.T @ J
    rhs = J.T @ dV_vec
    n = JTJ.shape[0]
    A = JTJ + (lam**2) * np.eye(n)
    x = np.linalg.solve(A, rhs)
    return x


def main():
    os.makedirs("data", exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    # Load FD difference from  4
    dV = np.load("data/deltaV.npy")  # (16,16)
    dV_vec = dV.reshape(-1)

    domain, facet_tags = tag_electrodes_full_lateral()

    # Build Jacobian (demo-sized)
    y0, J = build_jacobian_fd(domain, facet_tags, sigma0=1.0, eps=0.02, n_elec=16, max_cells=200)

    if domain.comm.rank == 0:
        np.save("data/J.npy", J)
        print("Saved: data/J.npy", J.shape)

        # Reconstruct dsigma on used cells
        dsigma = tikhonov_reconstruct(J, dV_vec, lam=1e-2)
        np.save("data/dsigma_hat.npy", dsigma)
        print("Saved: data/dsigma_hat.npy", dsigma.shape)

        # Plot reconstructed values (just as bar plot demo)
        import matplotlib.pyplot as plt
        plt.figure()
        plt.plot(dsigma, marker=".")
        plt.xlabel("Cell index (subset)")
        plt.ylabel("Reconstructed Δσ")
        plt.title(" 5: Linear reconstruction (subset of cells)")
        plt.grid(True)
        plt.savefig("figures/reconstruction_cells.png", dpi=200)
        print("Saved: figures/reconstruction_cells.png")

        print("\n 5 demo reconstruction completed.")
        print("Next: extend Jacobian to all cells + map to 3D visualization.")

if __name__ == "__main__":
    main()
