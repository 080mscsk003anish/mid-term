import os
import numpy as np

from mpi4py import MPI
from dolfinx.io import gmshio, XDMFFile
from dolfinx import fem, mesh as dmesh


def main():
    os.makedirs("data", exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    comm = MPI.COMM_WORLD
    if comm.size != 1 and comm.rank == 0:
        print("Note: This visualization script is simplest in serial (python ...).")

    # --- Load mesh
    domain, _, _ = gmshio.read_from_msh("mesh/leg_3d.msh", comm, gdim=3)

    # --- Load reconstruction values (from  5)
    dsigma_hat = np.load("data/dsigma_hat.npy")
    n_use = dsigma_hat.shape[0]

    # --- Create DG0 field on cells (piecewise constant per cell)
    Q = fem.functionspace(domain, ("DG", 0))
    dsigma = fem.Function(Q)
    dsigma.name = "dsigma_recon"
    dsigma.x.array[:] = 0.0  # default 0 everywhere

    #  5 used: first n_use LOCAL cells on this rank
    tdim = domain.topology.dim
    imap = domain.topology.index_map(tdim)
    n_local_cells = imap.size_local

    n_assign = min(n_use, n_local_cells)
    dsigma.x.array[:n_assign] = dsigma_hat[:n_assign]

    if comm.rank == 0:
        print(f"Mapped dsigma_hat ({n_use}) into DG0 field on first {n_assign} cells.")

    # --- Export to XDMF for ParaView
    with XDMFFile(comm, "data/dsigma_field.xdmf", "w") as xdmf:
        xdmf.write_mesh(domain)
        xdmf.write_function(dsigma)

    if comm.rank == 0:
        print("Saved: data/dsigma_field.xdmf (open in ParaView)")

    # --- Make quick images using PyVista (optional but very useful)
    if comm.rank == 0:
        try:
            import pyvista as pv
            from dolfinx import plot as dplot
        except Exception as e:
            print("PyVista/dolfinx.plot not available:", e)
            print("You can still visualize using ParaView with data/dsigma_field.xdmf")
            return

        # Convert dolfinx mesh to VTK
        try:
            # dolfinx 0.9 usually supports vtk_mesh
            topology, cell_types, geometry = dplot.vtk_mesh(domain, tdim)
        except Exception:
            # fallback name in some installs
            topology, cell_types, geometry = dplot.create_vtk_mesh(domain, tdim)

        grid = pv.UnstructuredGrid(topology, cell_types, geometry)

        # Attach cell data (dsigma DG0 lives on cells)
        grid.cell_data["dsigma"] = dsigma.x.array.copy()

        # 3D view
        p3 = pv.Plotter(off_screen=True)
        p3.add_mesh(grid, scalars="dsigma", opacity=1.0, show_edges=False)
        p3.add_axes()
        p3.show(screenshot="figures/recon_3d.png")
        print("Saved: figures/recon_3d.png")

        # Slice at mid-height (z ~ 0.125)
        zmid = 0.25 / 2.0
        slice_grid = grid.slice(normal="z", origin=(0, 0, zmid))

        p2 = pv.Plotter(off_screen=True)
        p2.add_mesh(slice_grid, scalars="dsigma", show_edges=False)
        p2.add_axes()
        p2.show(screenshot="figures/recon_slice.png")
        print("Saved: figures/recon_slice.png")


if __name__ == "__main__":
    main()
