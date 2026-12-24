"""CAD-native, illustrative multi-layer TPS blunt nose.

Generates two STEP assemblies, a GLB cutaway, and rendered views.
The geometry is a hemispherical nose plus a 50-mm long cylindrical skirt.
All six layers are true disjoint solids, with the specified thickness
measured along the surface normal (radially for the spherical portion).
The outside-to-inside layers share their thicknesses with the thermal response;
a normal slice reproduces the 1D TPS stack, including the 0.3048-mm RCG coating.

Requirements: project environment plus cadquery (pip install cadquery)
Run from the repository root: python -m workflows.thermal.nose_geometry
"""
import argparse
from math import sqrt
from pathlib import Path

from workflows.thermal.plot_stack import LAYERS as STACK_LAYERS
from cvae_tps.plotting import plt, save_figure
from matplotlib.colors import to_rgb

from cvae_tps.paths import output_directory
OUTER_RADIUS_MM = 250.0  # illustrative nose radius, not from NASA report
SKIRT_LENGTH_MM = 50.0
CUTAWAY_SWEEP_DEG = 270.0  # remove a 90 degree wedge to reveal layers

LAYERS = [
    (f"{name}_{thickness:g}mm".replace(".", "p"), float(thickness), color)
    for name, (_, thickness, color) in zip([
        "RCG_coating", "LI-900_silica", "RTV_front", "Nomex_felt",
        "RTV_rear", "Ti-6Al-4V_backing",
    ], STACK_LAYERS, strict=True)
]
assert sum(t for _, t, _ in LAYERS) < OUTER_RADIUS_MM


def nose_shell(radius_outer, radius_inner, sweep_degrees):
    import cadquery as cq

    """True spherical shell with cylindrical skirt, constructed by revolving
    a *closed exact circular-arc* meridian about the longitudinal z axis.
    """
    r, s, L = radius_outer, radius_inner, SKIRT_LENGTH_MM
    path = (
        cq.Workplane("XZ")
        .moveTo(r, -L)
        .lineTo(r, 0)
        .threePointArc((r / sqrt(2), r / sqrt(2)), (0, r))
        .lineTo(0, s)
        .threePointArc((s / sqrt(2), s / sqrt(2)), (s, 0))
        .lineTo(s, -L)
        .close()
    )
    shape = path.revolve(sweep_degrees, (0, 0), (0, 1)).val()
    assert shape.isValid() and len(shape.Solids()) == 1
    return shape


def build(sweep, name, output):
    import cadquery as cq

    assy = cq.Assembly(name=name)
    ext = OUTER_RADIUS_MM
    for label, thickness, color in LAYERS:
        inside = ext - thickness
        solid = nose_shell(ext, inside, sweep)
        assy.add(solid, name=label, color=cq.Color(*to_rgb(color)))
        ext = inside
    assy.save(str(output / f"{name}.step"), exportType="STEP")
    return assy


def plot_cutaway(assembly):
    """Plot exposed CAD faces at true scale, using the 1D stack palette."""
    import numpy as np
    from matplotlib.patches import Patch
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    triangles, colors = [], []
    for index, (part, (_, _, color)) in enumerate(zip(assembly.children, LAYERS, strict=True)):
        for face in part.obj.Faces():
            normal = np.array(face.normalAt().toTuple())
            center = np.array(face.Center().toTuple())
            planar = face.geomType() == "PLANE"
            outward = np.dot(normal, center) > 0
            # Internal interfaces are shared; draw only exposed skin and cut faces.
            if not planar and not ((index == 0 and outward) or
                                   (index == len(LAYERS) - 1 and not outward)):
                continue
            vertices, indices = face.tessellate(0.02, 0.04)
            points = np.array([v.toTuple() for v in vertices])
            mesh = points[np.array(indices)]
            normals = np.cross(mesh[:, 1] - mesh[:, 0], mesh[:, 2] - mesh[:, 0])
            lengths = np.linalg.norm(normals, axis=1)
            valid = lengths > 1e-12
            mesh, normals = mesh[valid], normals[valid] / lengths[valid, None]
            triangles.extend(mesh)
            rgb = np.tile(to_rgb(color), (len(mesh), 1))
            if not planar:
                light = np.array([1., -1., 2.]) / sqrt(6)
                rgb *= (0.65 + 0.35 * np.abs(normals @ light))[:, None]
            colors.extend(rgb)

    fig = plt.figure(figsize=(10, 7), layout="none")
    ax = fig.add_subplot(projection="3d")
    ax.add_collection3d(Poly3DCollection(triangles, facecolors=colors, edgecolors="none",
                                       antialiased=False))
    radius = OUTER_RADIUS_MM
    ax.set(xlim=(-radius, radius), ylim=(-radius, radius), zlim=(-SKIRT_LENGTH_MM, radius))
    ax.set_box_aspect((2 * radius, 2 * radius, radius + SKIRT_LENGTH_MM), zoom=1.25)
    ax.view_init(elev=25, azim=-60)
    ax.set_axis_off()
    ax.set_title(r"TPS nose - $90^\circ$ cutaway", pad=0)
    handles = [Patch(facecolor=color, label=f"{label}: {thickness:g} mm")
               for label, thickness, color in STACK_LAYERS]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False)
    fig.subplots_adjust(bottom=0.16, top=0.93)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = output_directory(args.output, "thermal/nose_geometry")
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    build(360, "TPS_nose_full", output)
    cut = build(CUTAWAY_SWEEP_DEG, "TPS_nose_90deg_wedge_cutaway", output)
    try:
        cut.save(str(output / "TPS_nose_90deg_wedge_cutaway.glb"), exportType="GLTF")
        print("GLB preview exported")
    except Exception as exc:
        print("GLB preview export unavailable:", exc)
    figure = plot_cutaway(cut)
    for path in save_figure(figure, figures / "nose_geometry"):
        print(path)
    figure.savefig(figures / "nose_geometry.png", dpi=300)
    plt.close(figure)
    print("Generated STEP assemblies with", len(LAYERS), "separate colored layer solids.")
    print("Thicknesses [mm]:", [t for _,t,_ in LAYERS], "total",sum(t for _,t,_ in LAYERS))
    print("Spherical nose outer / inner radii [mm]:", OUTER_RADIUS_MM,
          OUTER_RADIUS_MM - sum(t for _,t,_ in LAYERS))


if __name__ == "__main__":
    main()
