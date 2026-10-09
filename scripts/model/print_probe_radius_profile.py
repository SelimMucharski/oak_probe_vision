import trimesh, numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

m = trimesh.load(ROOT / "assets/probe.stl")
v = m.vertices
z = np.round(v[:, 2] * 1000, 2)
r = np.hypot(v[:, 0], v[:, 1]) * 1000

print("   z [mm]   promien [mm]   liczba wierzcholkow")
for zz in np.unique(z):
    sel = z == zz
    print(f"{zz:9.2f}   {r[sel].min():6.2f} - {r[sel].max():6.2f}   {sel.sum():5d}")
