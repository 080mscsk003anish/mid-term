import numpy as np
import math
from dolfinx.io import gmshio
from dolfinx import mesh as dmesh
from mpi4py import MPI

def tag_electrodes_from_geometry(
    msh_file="mesh/leg_3d.msh",
    rx=0.06,
    ry=0.04,
    height=0.25,
    n_elec=16,
    z_center=None,
    elec_h=0.04  # electrode height along z
):
    if z_center is None:
        z_center = height / 2.0

    # Read mesh from .msh
    domain, cell_tags, facet_tags = gmshio.read_from_msh(msh_file, MPI.COMM_WORLD, gdim=3)

    fdim = domain.topology.dim - 1

    # Boundary facets
    boundary_facets = dmesh.locate_entities_boundary(
        domain, fdim, lambda x: np.full(x.shape[1], True, dtype=bool)
    )

    # Midpoints for boundary facets
    mids = dmesh.compute_midpoints(domain, fdim, boundary_facets)

    # Compute ellipse-normalized angle theta in [0, 2pi)
    ax = mids[:, 0] / rx
    ay = mids[:, 1] / ry
    theta = np.arctan2(ay, ax)
    theta = np.mod(theta, 2 * np.pi)

    # Electrode ring window in z
    z = mids[:, 2]
    in_ring = np.abs(z - z_center) <= (elec_h / 2.0)

    # Assign each facet in ring to nearest electrode index by sector
    # sector width = 2pi/n_elec
    sector = 2 * np.pi / n_elec
    k = np.floor(theta / sector).astype(np.int32)  # 0..n_elec-1
    elec_id = 10 + (k + 1)  # 11..26

    # Build tags only for ring facets; others = 0
    tagged_facets = boundary_facets[in_ring]
    tagged_values = elec_id[in_ring]

    ft = dmesh.meshtags(domain, fdim, tagged_facets, tagged_values)

    # Print counts per electrode (quick sanity)
    if domain.comm.rank == 0:
        unique, counts = np.unique(tagged_values, return_counts=True)
        print("Electrode facet counts:")
        for u, c in zip(unique, counts):
            print(f"  tag {u}: {c} facets")

    return domain, ft

if __name__ == "__main__":
    domain, ft = tag_electrodes_from_geometry()
    if domain.comm.rank == 0:
        print("Done: electrode facets tagged in dolfinx (11..26).")
