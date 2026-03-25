import numpy as np
import math

from mpi4py import MPI
from petsc4py import PETSc

import ufl
from dolfinx import mesh as dmesh
from dolfinx import fem
from dolfinx.io import gmshio
import basix.ufl


# -----------------------------
# Electrode tagging (geometry-based, robust)
# -----------------------------
def tag_electrodes_from_geometry(
    msh_file="mesh/leg_3d.msh",
    rx=0.06,
    ry=0.04,
    height=0.25,
    n_elec=16,
    z_center=None,
    elec_h=0.04
):
    """
    Loads a 3D mesh and builds facet tags for electrodes (11..26) based on:
      - boundary facet midpoint height near z_center
      - boundary facet midpoint angle sector (ellipse-normalized)
    """
    if z_center is None:
        z_center = height / 2.0

    domain, cell_tags, facet_tags_from_msh = gmshio.read_from_msh(
        msh_file, MPI.COMM_WORLD, gdim=3
    )

    fdim = domain.topology.dim - 1

    # All boundary facets
    boundary_facets = dmesh.locate_entities_boundary(
        domain, fdim, lambda x: np.full(x.shape[1], True, dtype=bool)
    )

    mids = dmesh.compute_midpoints(domain, fdim, boundary_facets)  # (N,3)

    # Electrode ring window in z
    in_ring = np.abs(mids[:, 2] - z_center) <= (elec_h / 2.0)

    # ellipse-normalized angle theta in [0, 2pi)
    ax = mids[:, 0] / rx
    ay = mids[:, 1] / ry
    theta = np.arctan2(ay, ax)
    theta = np.mod(theta, 2 * np.pi)

    sector = 2 * np.pi / n_elec
    k = np.floor(theta / sector).astype(np.int32)  # 0..15
    elec_id = 10 + (k + 1)  # 11..26

    tagged_facets = boundary_facets[in_ring]
    tagged_values = elec_id[in_ring]

    ft = dmesh.meshtags(domain, fdim, tagged_facets, tagged_values)

    if domain.comm.rank == 0:
        uniq, cnt = np.unique(tagged_values, return_counts=True)
        print("Electrode facet counts (should include 11..26):")
        for u, c in zip(uniq, cnt):
            print(f"  tag {u}: {c} facets")

    return domain, ft


# -----------------------------
# CEM Forward solve
# -----------------------------
def solve_cem_forward(
    domain,
    facet_tags,
    n_elec=16,
    sigma_value=1.0,
    z_contact=0.01,
    I0=1.0,
    stim_index=0,
    petsc_options=None
):
    """
    Solve the 3D forward EIT problem with the Complete Electrode Model (CEM).

    Unknowns:
      u(x) in volume (CG1)
      U_k electrode potentials (Real^n_elec, global dofs)

    Weak form:
      ∫ σ ∇u·∇v dx + Σ_k (1/z) ∫_{e_k} (u-U_k)(v-V_k) ds = Σ_k I_k V_k
    Gauge fixing via penalty on sum(U_k)=0.
    """
    if petsc_options is None:
        # petsc_options = {"ksp _type": "preonly", "pc_type": "lu"}
        petsc_options = {"ksp_type": "gmres", "pc_type": "ilu"}


    # Measures
    ds = ufl.Measure("ds", domain=domain, subdomain_data=facet_tags)
    dx = ufl.Measure("dx", domain=domain)

    # Function spaces: u in CG1, U in Real^n
    cell = domain.ufl_cell()
    # V_el = ufl.FiniteElement("CG", cell, 1)
    # R_el = ufl.VectorElement("R", cell, 0, dim=n_elec)  # global dofs
    # W = fem.FunctionSpace(domain, ufl.MixedElement([V_el, R_el]))
    # V_el = ufl.finiteelement.FiniteElement("Lagrange", cell, 1)
    # R_el = ufl.finiteelement.FiniteElement("Real", cell, 0)  # scalar Real
    # W = fem.FunctionSpace(domain, ufl.MixedElement([V_el, ufl.VectorElement(R_el, dim=n_elec)]))


    # (u, U) = ufl.TrialFunctions(W)
    # (v, Vt) = ufl.TestFunctions(W)
    # V = fem.functionspace(domain, ("Lagrange", 1))
    # R = fem.functionspace(domain, ("R", 0, (n_elec,)))   # Real vector (global)
    # W = V * R

    # (u, U) = ufl.TrialFunctions(W)
    # (v, Vt) = ufl.TestFunctions(W)
    # Measures
    ds = ufl.Measure("ds", domain=domain, subdomain_data=facet_tags)
    dx = ufl.Measure("dx", domain=domain)

# ---- Function spaces (UFL-compatible with dolfinx 0.9 / UFL 2024)
    cell = domain.ufl_cell()

# Volume potential u(x): Lagrange P1 (Basix element)
    el_u = basix.ufl.element("Lagrange", cell.cellname(), 1)

# Electrode potentials U: Real vector (global dofs, NOT basix)
    el_U = ufl.VectorElement("Real", cell, 0, dim=n_elec)

# Mixed space
    W = fem.FunctionSpace(domain, ufl.MixedElement([el_u, el_U]))

    (u, U) = ufl.TrialFunctions(W)
    (v, Vt) = ufl.TestFunctions(W)

    sigma = fem.Constant(domain, PETSc.ScalarType(sigma_value))
    z = PETSc.ScalarType(z_contact)

    # Current pattern: adjacent stimulation
    I = np.zeros(n_elec, dtype=np.float64)
    I[stim_index] = I0
    I[(stim_index + 1) % n_elec] = -I0
    # Ensure sum(I)=0
    assert abs(I.sum()) < 1e-12

    # Build bilinear form
    a = sigma * ufl.inner(ufl.grad(u), ufl.grad(v)) * dx

    # Electrode coupling terms
    for k in range(n_elec):
        eid = 10 + (k + 1)  # 11..26
        a += (1.0 / z) * (u - U[k]) * (v - Vt[k]) * ds(eid)

    # Gauge fix: enforce sum(U)=0 weakly (penalty)
    alpha = PETSc.ScalarType(1e6)
    a += alpha * ufl.sum(U) * ufl.sum(Vt)

    # Linear form: Σ I_k * V_k
    L = PETSc.ScalarType(0.0) * v * dx  # dummy to anchor type
    for k in range(n_elec):
        L += PETSc.ScalarType(I[k]) * Vt[k]

    # Solve
    problem = fem.petsc.LinearProblem(a, L, bcs=[], petsc_options=petsc_options)
    w = problem.solve()

    # Extract electrode potentials U_k from solution
    # U_fun = w.sub(1).collapse()
    # U_vals = U_fun.x.array.copy()
    u_sol, U_sol = w.split()
    U_vals = U_sol.x.array.copy()

    # Make potentials gauge-consistent: remove mean
    U_vals = U_vals - np.mean(U_vals)

    return U_vals


def main():
    # ---- Mesh and electrode parameters (match  2)
    msh_file = "mesh/leg_3d.msh"
    rx, ry, height = 0.06, 0.04, 0.25
    n_elec = 16
    z_center = height / 2.0
    elec_h = 0.04

    # ---- Tag electrodes
    domain, facet_tags = tag_electrodes_from_geometry(
        msh_file=msh_file,
        rx=rx, ry=ry, height=height,
        n_elec=n_elec,
        z_center=z_center,
        elec_h=elec_h
    )

    # ---- Solve for all adjacent stimulation patterns
    voltages = np.zeros((n_elec, n_elec), dtype=np.float64)

    # If LU fails on your machine, change pc_type to "ilu"
    petsc_options = {"ksp_type": "preonly", "pc_type": "lu"}

    for p in range(n_elec):
        U = solve_cem_forward(
            domain, facet_tags,
            n_elec=n_elec,
            sigma_value=1.0,
            z_contact=0.01,
            I0=1.0,
            stim_index=p,
            petsc_options=petsc_options
        )
        voltages[p, :] = U
        if domain.comm.rank == 0:
            print(f"Pattern {p}: done")

    if domain.comm.rank == 0:
        np.save("data/voltages_adjacent.npy", voltages)
        print("Saved: data/voltages_adjacent.npy  shape=", voltages.shape)

        # Quick plot for pattern 0
        import matplotlib.pyplot as plt
        plt.figure()
        plt.plot(np.arange(1, n_elec + 1), voltages[0, :], marker="o")
        plt.xlabel("Electrode index")
        plt.ylabel("Electrode voltage (relative)")
        plt.title("Adjacent stimulation pattern 0")
        plt.grid(True)
        plt.savefig("figures/voltages_pattern0.png", dpi=200)
        print("Saved: figures/voltages_pattern0.png")


if __name__ == "__main__":
    main()
