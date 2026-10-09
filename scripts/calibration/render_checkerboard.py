import blenderproc as bproc
import bpy, bmesh, json
import numpy as np
from mathutils import Matrix
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

bproc.init()

W, H = 1280, 800
fx, cx, cy = 904.936, 625.816, 398.922
SQX, SQY = 0.170 / 7, 0.218 / 9

K = np.array([[fx, 0, cx], [0, fx, cy], [0, 0, 1]])
bproc.camera.set_intrinsics_from_K_matrix(K, W, H)
cam2world = bproc.math.change_source_coordinate_frame_of_transformation_matrix(
    np.eye(4), ["X", "-Y", "-Z"])
bproc.camera.add_camera_pose(cam2world)

d = json.load(open(ROOT / "data/calibration/checkerboard_pose.json"))
R, t = np.array(d["R_cv"]), np.array(d["t_cv"])

i_tl = -1 if R[0, 0] > 0 else 5
j_tl = -1 if R[1, 1] > 0 else 8
black = (i_tl + j_tl) % 2

def mat(name, c):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (c, c, c, 1)
    b.inputs["Roughness"].default_value = 0.9
    return m

mesh = bpy.data.meshes.new("Checkerboard")
obj = bpy.data.objects.new("Checkerboard", mesh)
bpy.context.scene.collection.objects.link(obj)
mesh.materials.append(mat("white", 0.8))
mesh.materials.append(mat("black", 0.02))

bm = bmesh.new()
for i in range(-1, 6):
    for j in range(-1, 9):
        x0, y0, x1, y1 = i * SQX, j * SQY, (i + 1) * SQX, (j + 1) * SQY
        v = [bm.verts.new(p) for p in
             [(x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0)]]
        bm.faces.new(v).material_index = 1 if (i + j) % 2 == black else 0
bm.to_mesh(mesh)
bm.free()

T = np.eye(4)
T[:3, :3], T[:3, 3] = R, t
obj.matrix_world = Matrix(T.tolist())

bproc.renderer.set_world_background([1, 1, 1], strength=1)
bproc.renderer.set_max_amount_of_samples(64)
data = bproc.renderer.render()
bproc.writer.write_hdf5(str(ROOT / "data/renders/checkerboard"), data)
