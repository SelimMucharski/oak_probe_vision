import trimesh, numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

m = trimesh.load(ROOT / "assets/erc_probe.glb", force="mesh")
m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
print(f"Wierzcholki: {len(m.vertices)}, trojkaty: {len(m.faces)}")
print(f"Zamknieta bryla (watertight): {m.is_watertight}")
print(f"Wymiary (X, Y, Z): {np.round(m.extents, 3)}")
print(f"Min: {np.round(m.bounds[0], 3)}")
print(f"Max: {np.round(m.bounds[1], 3)}")
print(f"Srodek prostopadloscianu: {np.round(m.bounds.mean(axis=0), 3)}")
