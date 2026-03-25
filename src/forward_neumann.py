import numpy as np
import ufl
from mpi4py import MPI
from petsc4py import PETSc

from dolfinx import fem
from dolfinx import mesh as dmesh
from dolfinx.io import gmshio
import dolfinx.fem.petsc as fem_petsc


def tag_electrodes_full_lateral(
    msh_file="mesh/leg_3d.msh",
    rx=0.06,
    ry=0.04,
    height=0.25,
    n_elec=16,
):
    """Tag ALL lateral boundary facets into 16 electrode sectors -> tags 11..26."""
    domain, _, _ = gmshio.read_from_msh(msh_file, MPI.COMM_WORLD, gdim=3)
    fdim = domain.topology.dim - 1

    bfacets = dmesh.locate_entities_boundary(
        domain, fdim, lambda x: np.full(x.shape[1], True, dtype=bool)
    )
    mids = dmesh.compute_midpoints(domain, fdim, bfacets)

    # Lateral only (exclude caps)
    z = mids[:, 2]
    lateral = (z > 0.01) & (z < (height - 0.01))

    # Ellipse-normalized angle + phase shift (robust)
    theta = np.arctan2(mids[:, 1] / ry, mids[:, 0] / rx)
    theta = np.mod(theta, 2 * np.pi)
    theta = np.mod(theta + (np.pi / n_elec), 2 * np.pi)

    sector = 2 * np.pi / n_elec
    k = np.floor(theta / sector).astype(np.int32)  # 0..15
    elec_id = 10 + (k + 1)  # 11..26

    tagged_facets = bfacets[lateral]
    tagged_values = elec_id[lateral]

    ft = dmesh.meshtags(domain, fdim, tagged_facets, tagged_values)

    if domain.comm.rank == 0:
        uniq, cnt = np.unique(tagged_values, return_counts=True)
        print("Electrode facet counts (should be 11..26):")
        for u, c in zip(uniq, cnt):
            print(f"  tag {u}: {c} facets")
        missing = sorted(list(set(range(11, 27)) - set(uniq.tolist())))
        if missing:
            print("WARNING missing tags:", missing)

    return domain, ft


def pick_reference_dof(V):
    """Pick one boundary dof and fix it to 0 (gauge fixing for Neumann problem)."""
    dofs = fem.locate_dofs_geometrical(V, lambda x: np.isclose(x[2], 0.0))
    if dofs.size == 0:
        dofs = fem.locate_dofs_geometrical(V, lambda x: np.isclose(x[2], 0.25))
    # Pick first one on rank 0; broadcast index
    ref = dofs[:1]
    return ref


def solve_forward_neumann(domain, facet_tags, stim_index, n_elec=16, sigma_value=1.0, I0=1.0):
    """
    Solve ∇·(σ∇u)=0 with Neumann flux on electrode facets:
      +I/Area on electrode stim_index
      -I/Area on electrode stim_index+1
    Other boundaries: zero flux.
    Gauge: fix one dof to 0 (reference potential).
    Return electrode potentials as average u over each electrode.
    """
    ds = ufl.Measure("ds", domain=domain, subdomain_data=facet_tags)
    dx = ufl.Measure("dx", domain=domain)

    V = fem.functionspace(domain, ("Lagrange", 1))
    u = ufl.TrialFunction(V)
    v = ufl.TestFunction(V)

    sigma = fem.Constant(domain, PETSc.ScalarType(sigma_value))

    # Electrode areas
    one = fem.Constant(domain, PETSc.ScalarType(1.0))
    areas = np.zeros(n_elec, dtype=np.float64)
    for k in range(n_elec):
        eid = 11 + k
        areas[k] = fem.assemble_scalar(fem.form(one * ds(eid)))

    # Current pattern
    I = np.zeros(n_elec, dtype=np.float64)
    I[stim_index] = I0
    I[(stim_index + 1) % n_elec] = -I0
    assert abs(I.sum()) < 1e-12

    # Neumann flux g on electrodes: g = I_k / Area_k
    L = PETSc.ScalarType(0.0) * v * dx
    for k in range(n_elec):
        eid = 11 + k
        gk = PETSc.ScalarType(I[k] / areas[k]) if areas[k] > 0 else PETSc.ScalarType(0.0)
        L += gk * v * ds(eid)

    a = sigma * ufl.inner(ufl.grad(u), ufl.grad(v)) * dx

    # Gauge fixing by pinning one dof
    ref_dof = pick_reference_dof(V)
    bc = fem.dirichletbc(PETSc.ScalarType(0.0), ref_dof, V)

    # problem = fem_petsc.LinearProblem(
    #     fem.form(a), fem.form(L), bcs=[bc],
    #     petsc_options={"ksp_type": "gmres", "pc_type": "ilu"}
    # )
    problem = fem_petsc.LinearProblem(
        a, L, bcs=[bc],
        petsc_options={"ksp_type": "gmres", "pc_type": "ilu"}
    )
    uh = problem.solve()

    # Electrode voltages = average u over each electrode
    U = np.zeros(n_elec, dtype=np.float64)
    for k in range(n_elec):
        eid = 11 + k
        num = fem.assemble_scalar(fem.form(uh * one * ds(eid)))
        U[k] = num / areas[k]

    # Remove mean (relative voltages)
    U = U - np.mean(U)
    return U


def main():
    import os
    os.makedirs("data", exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    msh_file = "mesh/leg_3d.msh"
    rx, ry, height = 0.06, 0.04, 0.25
    n_elec = 16

    domain, facet_tags = tag_electrodes_full_lateral(
        msh_file=msh_file, rx=rx, ry=ry, height=height, n_elec=n_elec
    )

    voltages = np.zeros((n_elec, n_elec), dtype=np.float64)
    for p in range(n_elec):
        U = solve_forward_neumann(domain, facet_tags, stim_index=p, n_elec=n_elec, sigma_value=1.0, I0=1.0)
        if domain.comm.rank == 0:
            voltages[p, :] = U
            print(f"Pattern {p}: done")

    if domain.comm.rank == 0:
        np.save("data/voltages_adjacent.npy", voltages)
        print("Saved: data/voltages_adjacent.npy", voltages.shape)

        import matplotlib.pyplot as plt
        plt.figure()
        plt.plot(np.arange(1, n_elec + 1), voltages[0, :], marker="o")
        plt.xlabel("Electrode index")
        plt.ylabel("Relative voltage")
        plt.title("3D Forward EIT (Neumann electrodes), pattern 0")
        plt.grid(True)
        plt.savefig("figures/voltages_pattern0.png", dpi=200)
        print("Saved: figures/voltages_pattern0.png")


if __name__ == "__main__":
    main()
