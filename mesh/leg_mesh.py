import gmsh
import os

def build_leg_mesh(
    out_msh="mesh/leg_3d.msh",
    rx=0.06,
    ry=0.04,
    height=0.25,
    mesh_size=0.01
):
    gmsh.initialize()
    gmsh.model.add("leg3d")

    # Ellipse -> surface -> extrude
    ellipse = gmsh.model.occ.addEllipse(0, 0, 0, rx, ry)
    wire = gmsh.model.occ.addWire([ellipse])
    face = gmsh.model.occ.addPlaneSurface([wire])
    out = gmsh.model.occ.extrude([(2, face)], 0, 0, height)

    vol = None
    for dim, tag in out:
        if dim == 3:
            vol = tag
            break
    if vol is None:
        gmsh.finalize()
        raise RuntimeError("Failed to create volume")

    gmsh.model.occ.synchronize()

    # Physical tag for volume
    gmsh.model.addPhysicalGroup(3, [vol], 1)
    gmsh.model.setPhysicalName(3, 1, "LegVolume")

    gmsh.option.setNumber("Mesh.CharacteristicLengthMin", mesh_size)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", mesh_size)

    gmsh.model.mesh.generate(3)
    gmsh.write(out_msh)
    gmsh.finalize()
    return out_msh

if __name__ == "__main__":
    os.makedirs("mesh", exist_ok=True)
    out = build_leg_mesh()
    print("Saved:", out)
