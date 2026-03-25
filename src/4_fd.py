import os
import numpy as np
import ufl
from mpi4py import MPI
from petsc4py import PETSc

from dolfinx import fem
from dolfinx import mesh as dmesh
from dolfinx.io import gmshio
import dolfinx.fem.petsc as fem_petsc


# -----------------------------
# Electrode tagging (same as  3, working)
# -----------------------------
def tag_electrodes_full_lateral(
    msh_file="mesh/leg_3d.msh",
    rx=0.06,
    ry=0.04,
    height=0.25,
    n_elec=16,
):
    domain, _, _ = gmshio.read_from_msh(msh_file, MPI.COMM_WORLD, gdim=3)
    fdim = domain.topology.dim - 1

    bfacets = dmesh.locate_entities_boundary(
        domain, fdim, lambda x: np.full(x.shape[1], True, dtype=bool)
    )
    mids = dmesh.compute_midpoints(domain, fdim, bfacets)

    # Lateral only (exclude top/bottom caps)
    z = mids[:, 2]
    lateral = (z > 0.01) & (z < (height - 0.01))

    # Ellipse-normalized angle + phase shift (robust, gave tags 11..26 for you)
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
    dofs = fem.locate_dofs_geometrical(V, lambda x: np.isclose(x[2], 0.0))
    if dofs.size == 0:
        dofs = fem.locate_dofs_geometrical(V, lambda x: np.isclose(x[2], 0.25))
    return dofs[:1]


# -----------------------------
# Conductivity fields for FD-EIT
# -----------------------------
def make_sigma_uniform(domain, sigma_value: float):
    return fem.Constant(domain, PETSc.ScalarType(sigma_value))


def make_sigma_with_anomaly(domain, sigma_bg: float, sigma_anom: float,
                            x0=0.015, y0=0.0, z0=0.12, r=0.015, hz=0.06):
    """
    Creates a DG0 conductivity field: background + cylindrical anomaly.
    """
    tdim = domain.topology.dim
    Q = fem.functionspace(domain, ("DG", 0))
    sigma = fem.Function(Q)
    sigma.name = "sigma"

    # Local cell indices
    imap = domain.topology.index_map(tdim)
    n_local = imap.size_local
    cells = np.arange(n_local, dtype=np.int32)

    mids = dmesh.compute_midpoints(domain, tdim, cells)  # (n_local, 3)

    dx = mids[:, 0] - x0
    dy = mids[:, 1] - y0
    dz = np.abs(mids[:, 2] - z0)

    inside = (dx*dx + dy*dy <= r*r) & (dz <= hz/2)

    vals = np.full(n_local, sigma_bg, dtype=np.float64)
    vals[inside] = sigma_anom

    sigma.x.array[:] = vals
    return sigma


# -----------------------------
# Forward solve (Neumann stimulation)
# -----------------------------
def solve_forward_neumann(domain, facet_tags, stim_index,
                          sigma_coeff,  # Constant or Function
                          n_elec=16, I0=1.0):
    ds = ufl.Measure("ds", domain=domain, subdomain_data=facet_tags)
    dx = ufl.Measure("dx", domain=domain)

    V = fem.functionspace(domain, ("Lagrange", 1))
    u = ufl.TrialFunction(V)
    v = ufl.TestFunction(V)

    # Electrode areas
    one = fem.Constant(domain, PETSc.ScalarType(1.0))
    areas = np.zeros(n_elec, dtype=np.float64)
    for k in range(n_elec):
        eid = 11 + k
        areas[k] = fem.assemble_scalar(fem.form(one * ds(eid)))

    # Current pattern: adjacent
    I = np.zeros(n_elec, dtype=np.float64)
    I[stim_index] = I0
    I[(stim_index + 1) % n_elec] = -I0

    # RHS Neumann flux: gk = Ik/Area_k
    L = PETSc.ScalarType(0.0) * v * dx
    for k in range(n_elec):
        eid = 11 + k
        gk = PETSc.ScalarType(I[k] / areas[k]) if areas[k] > 0 else PETSc.ScalarType(0.0)
        L += gk * v * ds(eid)

    # PDE
    a = sigma_coeff * ufl.inner(ufl.grad(u), ufl.grad(v)) * dx

    # Gauge fix (pin one dof)
    ref = pick_reference_dof(V)
    bc = fem.dirichletbc(PETSc.ScalarType(0.0), ref, V)

    problem = fem_petsc.LinearProblem(
        a, L, bcs=[bc],
        petsc_options={"ksp_type": "gmres", "pc_type": "ilu"}
    )
    uh = problem.solve()

    # Electrode voltages = average potential on each electrode
    U = np.zeros(n_elec, dtype=np.float64)
    for k in range(n_elec):
        eid = 11 + k
        num = fem.assemble_scalar(fem.form(uh * one * ds(eid)))
        U[k] = num / areas[k]

    U = U - np.mean(U)
    return U


def run_all_patterns(domain, facet_tags, sigma_coeff, n_elec=16):
    Vmat = np.zeros((n_elec, n_elec), dtype=np.float64)
    for p in range(n_elec):
        U = solve_forward_neumann(domain, facet_tags, stim_index=p,
                                  sigma_coeff=sigma_coeff, n_elec=n_elec, I0=1.0)
        if domain.comm.rank == 0:
            Vmat[p, :] = U
            print(f"Pattern {p}: done")
    return Vmat


def main():
    os.makedirs("data", exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    # Geometry parameters (match your mesh)
    msh_file = "mesh/leg_3d.msh"
    rx, ry, height = 0.06, 0.04, 0.25
    n_elec = 16

    domain, facet_tags = tag_electrodes_full_lateral(
        msh_file=msh_file, rx=rx, ry=ry, height=height, n_elec=n_elec
    )

    # -------------------------
    # FD-EIT Option 1 (FAST): uniform sigma change
    # -------------------------
    sigma_w1 = make_sigma_uniform(domain, 1.0)
    sigma_w2 = make_sigma_uniform(domain, 1.2)

    V1 = run_all_patterns(domain, facet_tags, sigma_w1, n_elec=n_elec)
    V2 = run_all_patterns(domain, facet_tags, sigma_w2, n_elec=n_elec)

    if domain.comm.rank == 0:
        dV = V2 - V1
        np.save("data/voltages_w1.npy", V1)
        np.save("data/voltages_w2.npy", V2)
        np.save("data/deltaV.npy", dV)
        print("Saved: data/voltages_w1.npy, data/voltages_w2.npy, data/deltaV.npy")

        import matplotlib.pyplot as plt

        # deltaV plot (pattern 0)
        plt.figure()
        plt.plot(np.arange(1, n_elec + 1), dV[0, :], marker="o")
        plt.xlabel("Electrode index")
        plt.ylabel("ΔV (relative)")
        plt.title("FD-EIT: ΔV for pattern 0 (uniform σ change)")
        plt.grid(True)
        plt.savefig("figures/deltaV_pattern0.png", dpi=200)
        print("Saved: figures/deltaV_pattern0.png")

        # heatmap (optional)
        plt.figure()
        plt.imshow(dV, aspect="auto")
        plt.colorbar(label="ΔV")
        plt.xlabel("Measured electrode")
        plt.ylabel("Stimulation pattern")
        plt.title("FD-EIT ΔV matrix (16×16)")
        plt.savefig("figures/deltaV_heatmap.png", dpi=200)
        print("Saved: figures/deltaV_heatmap.png")

    # -------------------------
    # FD-EIT Option 2 (MORE IMPRESSIVE): anomaly with frequency-dependent contrast
    # Uncomment to run (takes extra time)
    # -------------------------
    """
    sigmaA_w1 = make_sigma_with_anomaly(domain, sigma_bg=1.0, sigma_anom=0.6)
    sigmaA_w2 = make_sigma_with_anomaly(domain, sigma_bg=1.0, sigma_anom=0.9)

    V1a = run_all_patterns(domain, facet_tags, sigmaA_w1, n_elec=n_elec)
    V2a = run_all_patterns(domain, facet_tags, sigmaA_w2, n_elec=n_elec)

    if domain.comm.rank == 0:
        dVa = V2a - V1a
        np.save("data/voltages_w1_anom.npy", V1a)
        np.save("data/voltages_w2_anom.npy", V2a)
        np.save("data/deltaV_anom.npy", dVa)

        import matplotlib.pyplot as plt
        plt.figure()
        plt.plot(np.arange(1, n_elec + 1), dVa[0, :], marker="o")
        plt.xlabel("Electrode index")
        plt.ylabel("ΔV (relative)")
        plt.title("FD-EIT: ΔV for pattern 0 (anomaly, freq-dependent)")
        plt.grid(True)
        plt.savefig("figures/deltaV_anom_pattern0.png", dpi=200)
    """
    

if __name__ == "__main__":
    main()
