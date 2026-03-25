import meshio
import pyvista as pv
import numpy as np
import os

os.makedirs("figures", exist_ok=True)

m = meshio.read("mesh/leg_3d.msh")
tets = m.cells_dict.get("tetra", None)
if tets is None:
    raise RuntimeError("No tetra cells found in msh.")

nc = tets.shape[0]
cells = np.hstack([np.full((nc, 1), 4), tets]).ravel()
celltypes = np.full(nc, pv.CellType.TETRA, dtype=np.uint8)

grid = pv.UnstructuredGrid(cells, celltypes, m.points)
surf = grid.extract_surface()

p = pv.Plotter(off_screen=True)
p.add_mesh(surf, show_edges=True, opacity=0.8)
p.show(screenshot="figures/mesh_leg.png")
print("Saved figures/mesh_leg.png")
