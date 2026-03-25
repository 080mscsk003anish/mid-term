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
    """
    Robust electrode tagging:
    - take ALL lateral boundary facets (exclude top/bottom caps)
    - assign each facet to one of 16 electrodes by ellipse-normalized angle sector
    - tags are 11..26
    """
    domain, cell_tags, facet_tags_from_msh = gmshio.read_from_msh(
        msh_file, MPI.COMM_WORLD, gdim=3
    )
    fdim = domain.topology.dim - 1

    # All boundary facets
    bfacets = dmesh.locate_entities_boundary(
        domain, fdim, lambda x: np.full(x.shape[1], True, dtype=bool)
    )
    mids = dmesh.compute_midpoints(domain, fdim, bfacets)  # (N,3)

    # Lateral: exclude caps
    z = mids[:, 2]
    lateral = (z > 0.01) & (z < (height - 0.01))

    # Angle sector (ellipse-normalized)
    # ax = mids[:, 0] / rx
    # ay = mids[:, 1] / ry
    # theta = np.arctan2(ay, ax)
    # theta = np.arctan2(mids[:, 1], mids[:, 0])

    # theta = np.mod(theta, 2 * np.pi)
    theta = np.arctan2(mids[:, 1] / ry, mids[:, 0] / rx)
    theta = np.mod(theta, 2 * np.pi)

    # Phase shift so sector boundaries don't land on dominant mesh directions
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


def assemble_cem_system(domain, facet_tags, n_elec=16, sigma_value=1.0, z_contact=0.01, alpha=1e6):
    """
    Build augmented linear system for CEM:
      unknowns = [u_dofs, U_1..U_n]
      size = n_u + n_elec

    Top-left: A = ∫σ∇u·∇v dx + Σ (1/z) ∫_{e_k} u v ds
    Top-right: columns k: -(1/z) ∫_{e_k} v ds
    Bottom-left: rows k:  -(1/z) ∫_{e_k} u ds
    Bottom-right: diag:   (1/z) * area(e_k)
    Gauge penalty: add alpha * 1*1^T on electrode block
    """
    comm = domain.comm
    ds = ufl.Measure("ds", domain=domain, subdomain_data=facet_tags)
    dx = ufl.Measure("dx", domain=domain)

    V = fem.functionspace(domain, ("Lagrange", 1))
    u = ufl.TrialFunction(V)
    v = ufl.TestFunction(V)

    sigma = fem.Constant(domain, PETSc.ScalarType(sigma_value))
    z = PETSc.ScalarType(z_contact)

    # Assemble A (u-u block)
    a_form = sigma * ufl.inner(ufl.grad(u), ufl.grad(v)) * dx
    for k in range(n_elec):
        eid = 11 + k
        a_form += (1.0 / z) * u * v * ds(eid)

    # Auu = fem.petsc.assemble_matrix(fem.form(a_form))
    Auu = fem_petsc.assemble_matrix(fem.form(a_form))

    Auu.assemble()

    # Assemble b_k vectors and areas
    bk_list = []
    area_list = []
    one = fem.Constant(domain, PETSc.ScalarType(1.0))

    for k in range(n_elec):
        eid = 11 + k

        # b_k = ∫_{e_k} v ds   (vector in u-space)
        lk = v * ds(eid)
        # bk = fem.petsc.assemble_vector(fem.form(lk))
        bk = fem_petsc.assemble_vector(fem.form(lk))

        bk.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        bk_list.append(bk)

        # area_k = ∫_{e_k} 1 ds
        ak = fem.assemble_scalar(fem.form(one * ds(eid)))
        area_list.append(ak)

    # Build augmented PETSc matrix
    # n_u = V.dofmap.index_map.size_global * V.dofmap.index_map_bs
    # n_tot = n_u + n_elec

    # M = PETSc.Mat().createAIJ([n_tot, n_tot], comm=comm)
    # M.setUp()

    # # Insert Auu into top-left
    # # (serial-friendly; ok for your case)
    # Auu_mat = Auu
    # Auu_mat.assemble()
    # # Copy values by axpy into a new matrix block:
    # # easiest: use Mat.getValuesCSR in serial
    # ai, aj, av = Auu_mat.getValuesCSR()
    # M.setValuesCSR(ai, aj, av)

    # # Insert coupling blocks
    # for k in range(n_elec):
    #     bk = bk_list[k]
    #     # top-right: -(1/z)*bk
    #     # bottom-left: -(1/z)*bk^T
    #     # bottom-right diag: (1/z)*area_k
    #     col = n_u + k

    #     # bk is PETSc Vec in u-space
    #     idx = np.arange(n_u, dtype=np.int32)
    #     vals = bk.getArray(readonly=True)

    #     # top-right
    #     M.setValues(idx, [col], (-1.0 / z) * vals)

    #     # bottom-left
    #     M.setValues([col], idx, (-1.0 / z) * vals)

    #     # bottom-right diagonal
    #     M.setValue(col, col, (1.0 / z) * area_list[k])

    # # Gauge penalty on electrode block: alpha * 1*1^T
    # for i in range(n_elec):
    #     for j in range(n_elec):
    #         M.setValue(n_u + i, n_u + j, PETSc.ScalarType(alpha), addv=True)

    # M.assemble()
    # return V, M, n_u

  # Global sizes
    n_u = V.dofmap.index_map.size_global * V.dofmap.index_map_bs

# Build B (n_u x n_elec): columns = -(1/z) * b_k
    B = PETSc.Mat().createAIJ([n_u, n_elec], comm=comm)
    B.setUp()

    r0, r1 = Auu.getOwnershipRange()
    rows_local = np.arange(r0, r1, dtype=np.int32)

    for k in range(n_elec):
        bk = bk_list[k]  # distributed vec
        vals_local = bk.getArray(readonly=True)  # local rows only
        col = k
        B.setValues(rows_local, [col], (-1.0 / z) * vals_local)

    B.assemble()

# C = B^T
    C = B.transpose()

# Build D (n_elec x n_elec): diag((1/z)*area) + alpha*1*1^T
    # D = PETSc.Mat().createAIJ([n_elec, n_elec], comm=comm)
    # D.setUp()

    # if comm.rank == 0:
    #     for k in range(n_elec):
    #         D.setValue(k, k, (1.0 / z) * area_list[k])
    #     for i in range(n_elec):
    #         for j in range(n_elec):
    #             D.setValue(i, j, PETSc.ScalarType(alpha), addv=True)

    # D.assemble()
    # Build D (n_elec x n_elec): alpha everywhere + diag((1/z)*area)
    D = PETSc.Mat().createAIJ([n_elec, n_elec], comm=comm)
    D.setUp()

    if comm.rank == 0:
        for i in range(n_elec):
            for j in range(n_elec):
                val = PETSc.ScalarType(alpha)
                if i == j:
                    val = PETSc.ScalarType(alpha + (1.0 / z) * area_list[i])
                D.setValue(i, j, val)  # INSERT only

    D.assemble()


# Nest matrix
    Mnest = PETSc.Mat().createNest([[Auu, B],
                                [C,   D]], comm=comm)
    Mnest.assemble()

# Convert to AIJ for simpler KSP/PC
    M = Mnest.convert("aij")

    return V, M, n_u


def solve_forward_one_pattern(domain, V, M, n_u, stim_index, n_elec=16, I0=1.0):
    """
    Solve M x = b for one adjacent stimulation pattern.
    Returns electrode potentials U (length n_elec), mean-removed.
    """
    comm = domain.comm

    # RHS vector
    b = PETSc.Vec().createMPI(n_u + n_elec, comm=comm)
    b.set(0.0)

    I = np.zeros(n_elec, dtype=np.float64)
    I[stim_index] = I0
    I[(stim_index + 1) % n_elec] = -I0

    # Put currents into electrode part of RHS
    if comm.rank == 0:
        for k in range(n_elec):
            b.setValue(n_u + k, I[k])
    b.assemble()

    # Solve
    x = b.duplicate()

    ksp = PETSc.KSP().create(comm)
    ksp.setOperators(M)
    ksp.setType("gmres")
    pc = ksp.getPC()
    pc.setType("ilu")
    ksp.setTolerances(rtol=1e-10, atol=1e-12, max_it=500)
    ksp.setFromOptions()
    ksp.solve(b, x)

    # Extract electrode potentials
    U = np.zeros(n_elec, dtype=np.float64)
    if comm.rank == 0:
        x_arr = x.getArray(readonly=True)
        U = x_arr[n_u:n_u + n_elec].copy()
        U = U - np.mean(U)
    return U


def main():
    msh_file = "mesh/leg_3d.msh"
    rx, ry, height = 0.06, 0.04, 0.25
    n_elec = 16

    domain, facet_tags = tag_electrodes_full_lateral(
        msh_file=msh_file, rx=rx, ry=ry, height=height, n_elec=n_elec
    )

    V, M, n_u = assemble_cem_system(
        domain, facet_tags, n_elec=n_elec, sigma_value=1.0, z_contact=0.01, alpha=1e6
    )

    voltages = np.zeros((n_elec, n_elec), dtype=np.float64)

    for p in range(n_elec):
        U = solve_forward_one_pattern(domain, V, M, n_u, stim_index=p, n_elec=n_elec, I0=1.0)
        if domain.comm.rank == 0:
            voltages[p, :] = U
            print(f"Pattern {p}: done")

    if domain.comm.rank == 0:
        import os
        os.makedirs("data", exist_ok=True)
        os.makedirs("figures", exist_ok=True)

        np.save("data/voltages_adjacent.npy", voltages)
        print("Saved: data/voltages_adjacent.npy  shape=", voltages.shape)

        import matplotlib.pyplot as plt
        plt.figure()
        plt.plot(np.arange(1, n_elec + 1), voltages[0, :], marker="o")
        plt.xlabel("Electrode index")
        plt.ylabel("Electrode voltage (relative)")
        plt.title("Adjacent stimulation pattern 0 (CEM, 3D)")
        plt.grid(True)
        plt.savefig("figures/voltages_pattern0.png", dpi=200)
        print("Saved: figures/voltages_pattern0.png")


if __name__ == "__main__":
    main()
