# Externally sourced 3D models

Used as the rendered target objects in the MuJoCo frontend scenes (the synthetic
feature pipeline keeps using the box approximations for feature sampling).

| file | source | author | license | notes |
|---|---|---|---|---|
| `mazda_rx7.obj` | https://poly.pizza/m/SnIoWlh7S2 (https://static.poly.pizza/69f2fddf-f111-4baf-93be-24ba26111602.glb) | IvOfficial | CC-BY 4.0 | "Mazda RX-7"; converted from GLB, scaled to 4.3 m length, axes remapped (x forward, z up), wheels at z=0, box-projected UVs (0.7 /m) for the procedural texture |
| `sail_ship.obj` | https://poly.pizza/m/cIzO4MBPqI (https://static.poly.pizza/941391c3-04a0-43fe-9f7a-c8e7d3b3a77d.glb) | Quaternius | CC0 | "Sail Ship"; converted from GLB, scaled to 4.5 m length, axes remapped (x forward, z up), waterline at z=0, box-projected UVs (0.25 /m) |

Conversion: trimesh (merge scene geometries to world coordinates), axis remap
(glTF y-up -> MuJoCo z-up, +x forward), box-projected texture coordinates, OBJ
export (script logic documented here; `tools/convert_glb_model.py`).
The OBJ meshes carry no material; MuJoCo applies the procedural aperiodic
gradient texture (`data/_tex/box_tex.png` / `boat_tex.png`) via the UVs so the
FAST/KLT frontend has trackable corners on the model surfaces.
