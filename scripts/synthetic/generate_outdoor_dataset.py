import blenderproc as bproc
import argparse
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import outdoor_scene as osc

parser = argparse.ArgumentParser()
parser.add_argument("--scenes", type=int, default=2)
parser.add_argument("--views", type=int, default=4, help="Ujec na scene")
parser.add_argument("--out", default="/mnt/dane/synth_data/outdoor_test")
parser.add_argument("--assets", default=str(ROOT / "data/polyhaven"),
                    help="Katalog z download_polyhaven_assets.py (manifest.json)")
parser.add_argument("--gripper", default=str(ROOT / "data/calibration/gripper_pose.json"))
parser.add_argument("--device", choices=["auto", "gpu", "cpu"], default="auto",
                    help="auto = GPU jesli dostepne, inaczej CPU")
parser.add_argument("--samples", type=int, default=64, help="Maks. liczba probek Cycles")
parser.add_argument("--preview", action="store_true",
                    help="Szybki test: maly obszar i gestosc rozsiewu, 16 probek")
parser.add_argument("--seed", type=int, default=None)
args = parser.parse_args()

rng = np.random.default_rng(args.seed)
np.random.seed(int(rng.integers(2 ** 31)))
PREVIEW = args.preview
DENS = 0.3 if PREVIEW else 1.0
PATCH = 1.4 if PREVIEW else 3.0
W, H = 1280, 800
K = np.array([[904.936, 0, 625.816], [0, 904.936, 398.922], [0, 0, 1]])
K_INV = np.linalg.inv(K)
CV2BL = np.diag([1.0, -1.0, -1.0, 1.0])

bproc.init()
bproc.renderer.set_output_format(view_transform="Standard")

bproc.renderer.set_render_devices(use_only_cpu=(args.device == "cpu"))
if bpy.context.scene.cycles.device == "GPU":
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for d in prefs.devices:
        d.use = d.use and d.type != "CPU"
    print("Render na GPU:", [d.name for d in prefs.devices if d.use])
elif args.device == "gpu":
    raise SystemExit("Nie znaleziono GPU (OPTIX/CUDA/HIP) - uzyj --device cpu albo auto")
else:
    print("Render na CPU")

bproc.camera.set_intrinsics_from_K_matrix(K, W, H, clip_start=0.01, clip_end=50)
bproc.renderer.enable_depth_output(activate_antialiasing=False)
bproc.renderer.set_max_amount_of_samples(16 if PREVIEW else args.samples)
bproc.renderer.set_noise_threshold(0.03)
bproc.renderer.set_light_bounces(diffuse_bounces=3, glossy_bounces=2, transmission_bounces=4,
                                 transparent_max_bounces=16, volume_bounces=0, max_bounces=8)
bpy.context.view_layer.pass_alpha_threshold = 0.5

ASSETS = Path(args.assets)
manifest = json.loads((ASSETS / "manifest.json").read_text()) if (ASSETS / "manifest.json").exists() \
    else {"hdris": {}, "textures": {}, "models": {}}
if not manifest["hdris"]:
    print("UWAGA: brak assetow Poly Haven (", ASSETS, ") - proste niebo i materialy zastepcze")


def tex_entries(group):
    return manifest["textures"].get(group, [])


probe = bproc.loader.load_obj(str(ROOT / "assets/erc_probe.glb"))[0]
probe.set_name("probe")
probe.set_cp("category_id", 1)
probe.set_cp("bop_dataset_name", "probe")
probe.set_shading_mode("auto", angle_value=30)


def make_probe_material():
    mat = bpy.data.materials.new("probe_mat")
    nodes, links = osc.nodes_of(mat)
    bsdf = nodes["Principled BSDF"]
    tc, sep = nodes.new("ShaderNodeTexCoord"), nodes.new("ShaderNodeSeparateXYZ")
    links.new(tc.outputs["Object"], sep.inputs["Vector"])

    body = nodes.new("ShaderNodeRGB"); body.name = "body"
    tip = nodes.new("ShaderNodeRGB"); tip.name = "tip"
    face = nodes.new("ShaderNodeRGB"); face.name = "face"

    mr = nodes.new("ShaderNodeMapRange"); mr.name = "tip_range"
    mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = -0.19, -0.15
    links.new(sep.outputs["Z"], mr.inputs["Value"])
    mix_tip = nodes.new("ShaderNodeMixRGB")
    links.new(mr.outputs["Result"], mix_tip.inputs["Fac"])
    links.new(tip.outputs["Color"], mix_tip.inputs["Color1"])
    links.new(body.outputs["Color"], mix_tip.inputs["Color2"])

    nz = nodes.new("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value = 300
    dirt = nodes.new("ShaderNodeMixRGB"); dirt.name = "dirt"; dirt.blend_type = "MULTIPLY"
    links.new(mix_tip.outputs["Color"], dirt.inputs["Color1"])
    links.new(nz.outputs["Fac"], dirt.inputs["Color2"])

    nsep = nodes.new("ShaderNodeSeparateXYZ")
    links.new(tc.outputs["Normal"], nsep.inputs["Vector"])
    is_up = nodes.new("ShaderNodeMath"); is_up.operation = "GREATER_THAN"
    is_up.inputs[1].default_value = 0.9
    links.new(nsep.outputs["Z"], is_up.inputs[0])
    is_top = nodes.new("ShaderNodeMath"); is_top.operation = "GREATER_THAN"
    is_top.inputs[1].default_value = -0.002
    links.new(sep.outputs["Z"], is_top.inputs[0])
    face_m = nodes.new("ShaderNodeMath"); face_m.operation = "MULTIPLY"
    links.new(is_up.outputs["Value"], face_m.inputs[0])
    links.new(is_top.outputs["Value"], face_m.inputs[1])
    wave = nodes.new("ShaderNodeTexWave"); wave.name = "infill"
    wave.inputs["Scale"].default_value = 2200
    links.new(tc.outputs["Object"], wave.inputs["Vector"])
    face_col = nodes.new("ShaderNodeMixRGB"); face_col.blend_type = "MULTIPLY"
    face_col.inputs["Fac"].default_value = 0.15
    links.new(face.outputs["Color"], face_col.inputs["Color1"])
    links.new(wave.outputs["Color"], face_col.inputs["Color2"])
    col = nodes.new("ShaderNodeMixRGB")
    links.new(face_m.outputs["Value"], col.inputs["Fac"])
    links.new(dirt.outputs["Color"], col.inputs["Color1"])
    links.new(face_col.outputs["Color"], col.inputs["Color2"])
    links.new(col.outputs["Color"], bsdf.inputs["Base Color"])

    mul = nodes.new("ShaderNodeMath"); mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = 2 * np.pi / 0.0002
    links.new(sep.outputs["Z"], mul.inputs[0])
    sin = nodes.new("ShaderNodeMath"); sin.operation = "SINE"
    links.new(mul.outputs["Value"], sin.inputs[0])
    h = nodes.new("ShaderNodeMath")
    links.new(sin.outputs["Value"], h.inputs[0])
    links.new(wave.outputs["Fac"], h.inputs[1])
    bump = nodes.new("ShaderNodeBump"); bump.name = "layers"
    bump.inputs["Distance"].default_value = 0.00004
    links.new(h.outputs["Value"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


probe.replace_materials(bproc.types.Material(make_probe_material()))


def randomize_probe_material():
    nt = probe.get_materials()[0].blender_obj.node_tree
    n = nt.nodes
    hue = rng.uniform(40, 80) / 360
    sat = rng.uniform(0.12, 0.45)
    val = rng.uniform(0.10, 0.32)
    import colorsys
    body = np.array(colorsys.hsv_to_rgb(hue, sat, val))
    if rng.random() < 0.25:
        body = body * 0.6 + np.array([0.30, 0.22, 0.08]) * 0.4
    n["body"].outputs[0].default_value = (*body, 1)
    g = rng.uniform(0.12, 0.3)
    tipc = body * 0.4 + g * 0.6 if rng.random() < 0.7 else body
    n["tip"].outputs[0].default_value = (*tipc, 1)
    f = rng.uniform(0.45, 0.8)
    n["face"].outputs[0].default_value = (f, f * rng.uniform(0.9, 0.97), f * rng.uniform(0.75, 0.9), 1)
    n["dirt"].inputs["Fac"].default_value = rng.uniform(0.0, 0.45)
    n["layers"].inputs["Strength"].default_value = rng.uniform(0.1, 0.6)
    n["infill"].bands_direction = str(rng.choice(["X", "Y"]))
    b = n["Principled BSDF"]
    b.inputs["Roughness"].default_value = rng.uniform(0.45, 0.85)
    b.inputs["Metallic"].default_value = rng.uniform(0.0, 0.15)


grip = json.loads(Path(args.gripper).read_text())
R_CG, t_CG = np.array(grip["R_cam_G"]), np.array(grip["t_cam_G"])
T_CG = np.eye(4); T_CG[:3, :3], T_CG[:3, 3] = R_CG, t_CG
S_RANGE = np.array(grip["opening_range"]["s_m"])
PHI_RANGE = np.array(grip["opening_range"]["phi_rad"])
BASELINE = grip["baseline_m"]

finger_objs = [bproc.loader.load_obj(str(ROOT / "assets/gripper_claw.stl"))[0] for _ in range(2)]
co = np.array([v.co for v in finger_objs[0].blender_obj.data.vertices])
Y_MIN, Y_MAX, Z_BASE = co[:, 1].min(), co[:, 1].max(), co[:, 2].min()


def finger_stl_to_F():
    A = np.eye(4)
    if grip.get("finger_mirror", False):
        A[:3, :3] = [[0, 1, 0], [-1, 0, 0], [0, 0, 1]]
        A[:3, 3] = [-Y_MAX, 0, -Z_BASE]
    else:
        A[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        A[:3, 3] = [Y_MIN, 0, -Z_BASE]
    return A


A_F = finger_stl_to_F()


def rot_y4(a):
    M = np.eye(4); c, s = math.cos(a), math.sin(a)
    M[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    return M


def trans4(x, y=0.0, z=0.0):
    M = np.eye(4); M[:3, 3] = [x, y, z]
    return M


RZ180 = np.diag([-1.0, -1.0, 1.0, 1.0])


def finger_G_mats(s, phi):
    return [trans4(-s) @ rot_y4(phi) @ A_F, trans4(s) @ rot_y4(-phi) @ RZ180 @ A_F]


finger_mat = bpy.data.materials.new("finger")
fn, fl = osc.nodes_of(finger_mat)
fb = fn["Principled BSDF"]
fnz = fn.new("ShaderNodeTexNoise"); fnz.inputs["Scale"].default_value = 150
fmix = fn.new("ShaderNodeMixRGB"); fmix.name = "dust"
fmix.inputs["Color1"].default_value = (0.02, 0.022, 0.03, 1)
fmix.inputs["Color2"].default_value = (0.25, 0.25, 0.26, 1)
fr = fn.new("ShaderNodeMapRange"); fr.inputs["From Min"].default_value = 0.55
fl.new(fnz.outputs["Fac"], fr.inputs["Value"])
fm = fn.new("ShaderNodeMath"); fm.operation = "MULTIPLY"; fm.name = "dust_amount"
fl.new(fr.outputs["Result"], fm.inputs[0])
fl.new(fm.outputs["Value"], fmix.inputs["Fac"])
fl.new(fmix.outputs["Color"], fb.inputs["Base Color"])
fsep = fn.new("ShaderNodeSeparateXYZ"); ftc = fn.new("ShaderNodeTexCoord")
fl.new(ftc.outputs["Object"], fsep.inputs["Vector"])
fmul = fn.new("ShaderNodeMath"); fmul.operation = "MULTIPLY"
fmul.inputs[1].default_value = 2 * np.pi / 0.0002
fl.new(fsep.outputs["Z"], fmul.inputs[0])
fsin = fn.new("ShaderNodeMath"); fsin.operation = "SINE"
fl.new(fmul.outputs["Value"], fsin.inputs[0])
fbump = fn.new("ShaderNodeBump"); fbump.inputs["Distance"].default_value = 0.00004
fbump.inputs["Strength"].default_value = 0.4
fl.new(fsin.outputs["Value"], fbump.inputs["Height"])
fl.new(fbump.outputs["Normal"], fb.inputs["Normal"])
for f in finger_objs:
    f.set_name("gripper_finger")
    f.replace_materials(bproc.types.Material(finger_mat))
    f.set_shading_mode("flat")

G_INV = np.linalg.inv(T_CG)
mount_objs, MOUNT_G = [], []
z_mount = max(t_CG[2], 0.03)
for px in ((60, 860), (1220, 860)):
    ray = K_INV @ np.array([px[0], px[1], 1.0])
    M_cam = np.eye(4)
    M_cam[:3, 3] = ray / ray[2] * z_mount
    MOUNT_G.append(G_INV @ M_cam)
    half = np.array([160, 110]) / K[0, 0] * z_mount
    m = bproc.object.create_primitive("CUBE", scale=[half[0], half[1], 0.6 * half[1]])
    bev = m.blender_obj.modifiers.new("bevel", "BEVEL")
    bev.width, bev.segments = 0.4 * half[1], 4
    m.set_shading_mode("smooth")
    m.set_name("gripper_mount")
    mount_objs.append(m)
mount_mat = bproc.material.create("gripper_mount")
mount_mat.set_principled_shader_value("Base Color", [0.85, 0.85, 0.83, 1])
mount_mat.set_principled_shader_value("Roughness", 0.4)
mount_mat.set_principled_shader_value("Emission Color", [1, 1, 1, 1])
for m in mount_objs:
    m.replace_materials(mount_mat)

arm = bproc.object.create_primitive("CUBE", scale=[0.035, 0.035, 0.25])
arm.set_name("robot_arm_shadow")
arm.blender_obj.visible_camera = False
ARM_CAM = np.eye(4); ARM_CAM[:3, 3] = [0.0, -0.06, -0.28]

RIG_OBJS = finger_objs + mount_objs + [arm]


def set_keyframed_pose(obj, M, frame):
    bo = obj.blender_obj
    bo.matrix_world = Matrix(M.tolist())
    bo.keyframe_insert("location", frame=frame)
    bo.keyframe_insert("rotation_euler", frame=frame)


col_blades = osc.new_collection("src_blades")
for i in range(8):
    osc.grass_blade(f"blade_{i}", rng, col_blades)
blade_mat = osc.grass_material()
for o in col_blades.objects:
    o.data.materials.append(blade_mat)

col_leaves = osc.new_collection("src_leaves")
for i in range(10):
    osc.leaf(f"leaf_{i}", rng, col_leaves)
leaf_mat = osc.leaf_material()
for o in col_leaves.objects:
    o.data.materials.append(leaf_mat)

col_bark = osc.new_collection("src_bark")
for i in range(8):
    osc.bark_chunk(f"bark_{i}", rng, col_bark)
bark_entry = tex_entries("bark")[0] if tex_entries("bark") else None
bark_mat = osc.bark_chunk_material(bark_entry, ASSETS)
for o in col_bark.objects:
    o.data.materials.append(bark_mat)

col_pebbles = osc.new_collection("src_pebbles")
for i in range(10):
    osc.pebble(f"pebble_{i}", rng, col_pebbles)
peb_mat = osc.pebble_material()
for o in col_pebbles.objects:
    o.data.materials.append(peb_mat)

col_sticks = osc.new_collection("src_sticks")
for i in range(6):
    osc.stick(f"stick_{i}", rng, col_sticks)
stick_mat = osc.simple_material("stick", (0.16, 0.10, 0.06), 0.8, noise=0.4, noise_scale=80)
for o in col_sticks.objects:
    o.data.materials.append(stick_mat)


def model_collection(group):
    col = osc.new_collection(f"src_{group}")
    paths = [ASSETS / p for p in manifest["models"].get(group, [])]
    osc.import_models(paths, col)
    return col if len(col.objects) else None


col_ph_grass = model_collection("grass")
col_weeds = model_collection("weeds")
col_branches = model_collection("branches")
col_stones = model_collection("stones")

ng = osc.scatter_node_group()
LAYERS = {}
for name, col in [("blades", col_blades), ("ph_grass", col_ph_grass), ("weeds", col_weeds),
                  ("leaves", col_leaves), ("bark", col_bark), ("pebbles", col_pebbles),
                  ("sticks", col_sticks), ("branches", col_branches), ("stones", col_stones)]:
    if col is not None:
        LAYERS[name] = osc.ScatterLayer(f"scatter_{name}", ng, col, PATCH)

ground = bproc.object.create_primitive("PLANE", scale=[4, 4, 1])
ground.set_name("ground")
_mat_cache = {}


def ground_material(group):
    entries = tex_entries(group)
    if not entries:
        fallback = {"lawn": (0.05, 0.10, 0.03), "soil": (0.12, 0.08, 0.05), "gravel": (0.3, 0.3, 0.3)}
        return osc.simple_material(f"ground_{group}", fallback.get(group, (0.25, 0.23, 0.2)),
                                   0.85, noise=0.5, noise_scale=30)
    e = entries[rng.integers(len(entries))]
    tile = rng.uniform(1.0, 2.5)
    key = e["id"]
    if key not in _mat_cache:
        if len(_mat_cache) >= 6:
            old = _mat_cache.pop(next(iter(_mat_cache)))
            bpy.data.materials.remove(old)
            for img in list(bpy.data.images):
                if img.users == 0:
                    bpy.data.images.remove(img)
        _mat_cache[key] = osc.pbr_material(f"ground_{key}", e, ASSETS, scale=8.0 / tile)
    mat = _mat_cache[key]
    mat.node_tree.nodes["Mapping"].inputs["Scale"].default_value = (8.0 / tile,) * 3
    v = rng.uniform(0.75, 1.15) * (0.7 if rng.random() < 0.2 else 1.0)
    mat.node_tree.nodes[mat["value_node"]].inputs["Value"].default_value = v
    return mat


GROUND_TYPES = ["lawn", "tall_grass", "mulch", "soil", "gravel", "granite", "herringbone",
                "concrete", "special"]
GROUND_P = [0.28, 0.12, 0.12, 0.12, 0.12, 0.08, 0.08, 0.03, 0.05]


def configure_ground(kind):
    layer_cfg = {k: dict(Density=0.0) for k in LAYERS}
    tex_group = {"lawn": "lawn", "tall_grass": "lawn", "mulch": "mulch", "soil": "soil",
                 "gravel": "gravel", "granite": "granite", "herringbone": "herringbone",
                 "concrete": "concrete"}.get(kind, "soil")
    if kind == "lawn":
        layer_cfg["blades"] = dict(Density=rng.uniform(15000, 35000), Scale_Min=0.5, Scale_Max=1.2, Tilt=0.45)
        layer_cfg["weeds"] = dict(Density=rng.uniform(0, 1.5), Scale_Min=0.08, Scale_Max=0.2, Tilt=0.1)
    elif kind == "tall_grass":
        layer_cfg["blades"] = dict(Density=rng.uniform(6000, 15000), Scale_Min=1.2, Scale_Max=3.0, Tilt=0.6)
        layer_cfg["ph_grass"] = dict(Density=rng.uniform(8, 30), Scale_Min=0.15, Scale_Max=0.4, Tilt=0.15)
        layer_cfg["weeds"] = dict(Density=rng.uniform(2, 10), Scale_Min=0.12, Scale_Max=0.35, Tilt=0.15)
    elif kind == "mulch":
        layer_cfg["bark"] = dict(Density=rng.uniform(250, 600), Scale_Min=0.02, Scale_Max=0.08,
                                 Tilt=0.35, Z_Jitter=0.012)
        layer_cfg["blades"] = dict(Density=rng.uniform(0, 1500), Scale_Min=0.6, Scale_Max=1.5, Tilt=1.2)
    elif kind == "soil":
        layer_cfg["pebbles"] = dict(Density=rng.uniform(50, 400), Scale_Min=0.004, Scale_Max=0.025, Tilt=3.14)
        layer_cfg["sticks"] = dict(Density=rng.uniform(3, 15), Scale_Min=0.6, Scale_Max=1.3, Tilt=0.08)
    elif kind == "gravel":
        layer_cfg["pebbles"] = dict(Density=rng.uniform(3000, 7000), Scale_Min=0.004, Scale_Max=0.015,
                                    Tilt=3.14, Z_Jitter=0.004)
        layer_cfg["weeds"] = dict(Density=rng.uniform(0, 2), Scale_Min=0.06, Scale_Max=0.18, Tilt=0.1)
    elif kind in ("granite", "herringbone", "concrete"):
        layer_cfg["blades"] = dict(Density=rng.uniform(0, 600), Scale_Min=0.4, Scale_Max=0.9, Tilt=0.5)
    if kind not in ("special",):
        if rng.random() < 0.75:
            layer_cfg["leaves"] = dict(Density=rng.uniform(60, 600), Scale_Min=0.03, Scale_Max=0.12,
                                       Tilt=0.35, Z_Offset=0.001, Z_Jitter=0.008)
        if rng.random() < 0.5:
            layer_cfg["sticks"] = dict(Density=rng.uniform(1, 8), Scale_Min=0.6, Scale_Max=1.4, Tilt=0.08)
        if rng.random() < 0.3:
            layer_cfg["branches"] = dict(Density=rng.uniform(0.2, 1.5), Scale_Min=0.15, Scale_Max=0.5, Tilt=0.2)
        if rng.random() < 0.4:
            layer_cfg["stones"] = dict(Density=rng.uniform(0.5, 4), Scale_Min=0.03, Scale_Max=0.2, Tilt=0.5)
    ground.replace_materials(bproc.types.Material(ground_material(tex_group)))
    seed = int(rng.integers(1_000_000))
    for k, layer in LAYERS.items():
        cfg = dict(Center=(0.0, 0.0, 0.0), Radius_Full=PATCH * 0.3, Radius_Zero=PATCH * 0.5,
                   Seed=seed + hash(k) % 1000, Z_Offset=0.0, Z_Jitter=0.0)
        cfg.update(layer_cfg.get(k, {}))
        cfg["Density"] = cfg["Density"] * DENS
        layer.set(**cfg)
        layer.place((0.0, 0.0))
    return tex_group


world = bpy.context.scene.world
world.use_nodes = True
wn, wl = world.node_tree.nodes, world.node_tree.links
w_bg = wn["Background"]
w_env = wn.new("ShaderNodeTexEnvironment")
w_map, w_tc = wn.new("ShaderNodeMapping"), wn.new("ShaderNodeTexCoord")
wl.new(w_tc.outputs["Generated"], w_map.inputs["Vector"])
wl.new(w_map.outputs["Vector"], w_env.inputs["Vector"])
sun = bproc.types.Light(light_type="SUN", name="sun")
lamp = bproc.types.Light(light_type="POINT", name="street_lamp")


def hdri_level(img):
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(h, w, 4)[h // 2:, ::4]
    lum = px[..., 0] * 0.2126 + px[..., 1] * 0.7152 + px[..., 2] * 0.0722
    elev = (np.arange(lum.shape[0]) + 0.5) / lum.shape[0] * (np.pi / 2)
    wgt = (np.sin(elev) * np.cos(elev))[:, None]
    return float((lum * wgt).sum() / (wgt.sum() * lum.shape[1]) + 1e-6)


def set_lighting(mood):
    sun.set_energy(0.0)
    lamp.set_energy(0.0)
    group = {"overcast": "overcast", "evening": "evening", "sunny": "sunny",
             "night": "night", "indoor": "indoor"}[mood]
    hdris = manifest["hdris"].get(group) or manifest["hdris"].get("overcast")
    target = {"overcast": (0.7, 1.4), "evening": (0.4, 1.0), "sunny": (0.3, 0.6),
              "night": (0.02, 0.1), "indoor": (0.5, 1.2)}[mood]
    if hdris:
        old = w_env.image
        w_env.image = bpy.data.images.load(str(ASSETS / hdris[rng.integers(len(hdris))]))
        if old is not None and old.users == 0:
            bpy.data.images.remove(old)
        wl.new(w_env.outputs["Color"], w_bg.inputs["Color"])
        w_map.inputs["Rotation"].default_value = (0, 0, rng.uniform(0, 2 * np.pi))
        w_bg.inputs["Strength"].default_value = rng.uniform(*target) / hdri_level(w_env.image)
    else:
        for lk in list(w_bg.inputs["Color"].links):
            wl.remove(lk)
        w_bg.inputs["Color"].default_value = (0.55, 0.62, 0.75, 1)
        w_bg.inputs["Strength"].default_value = rng.uniform(*target)
    if mood == "sunny" or (mood == "evening" and rng.random() < 0.5) or (not hdris and mood != "night"):
        elev = np.radians(rng.uniform(25, 65) if mood != "evening" else rng.uniform(8, 25))
        az = rng.uniform(0, 2 * np.pi)
        sun.set_rotation_euler([np.pi / 2 - elev, 0, az])
        sun.set_energy(rng.uniform(2.5, 6.0) if mood != "evening" else rng.uniform(1.0, 3.0))
        sun.set_color([1.0, 0.85, 0.65] if mood == "evening" else [1.0, 0.97, 0.92])
        sun.blender_obj.data.angle = np.radians(rng.uniform(0.5, 2.0))
    if mood == "night" and rng.random() < 0.7:
        lamp.set_location([rng.uniform(-3, 3), rng.uniform(-3, 3), rng.uniform(3, 5)])
        lamp.set_energy(rng.uniform(400, 2000))
        lamp.set_color([1.0, rng.uniform(0.6, 0.8), rng.uniform(0.3, 0.5)])


def rot_from_axis(a_up, roll):
    z = a_up / np.linalg.norm(a_up)
    x0 = np.cross([0, 0, 1], z) if abs(z[2]) < 0.99 else np.array([1.0, 0, 0])
    x0 /= np.linalg.norm(x0)
    y0 = np.cross(z, x0)
    x = math.cos(roll) * x0 + math.sin(roll) * y0
    return np.column_stack([x, np.cross(z, x), z])


def place_probe(can_embed=True):
    M = np.eye(4)
    if can_embed and rng.random() < 0.5:
        state = "embedded"
        tilt, az = np.radians(rng.uniform(0, 15)), rng.uniform(0, 2 * np.pi)
        up = np.array([math.sin(tilt) * math.cos(az), math.sin(tilt) * math.sin(az), math.cos(tilt)])
        M[:3, :3] = rot_from_axis(up, rng.uniform(0, 2 * np.pi))
        M[:3, 3] = [0, 0, rng.uniform(0.05, 0.12)]
    else:
        state = "lying"
        az = rng.uniform(0, 2 * np.pi)
        sink = rng.uniform(0, 0.006)
        beta = math.asin((0.015 - sink - 0.001) / 0.2)
        to_tip = np.array([math.cos(beta) * math.cos(az), math.cos(beta) * math.sin(az), -math.sin(beta)])
        M[:3, :3] = rot_from_axis(-to_tip, rng.uniform(0, 2 * np.pi))
        head = -to_tip * 0.1
        M[:3, 3] = [head[0], head[1], 0.015 - sink]
    probe.set_local2world_mat(M)
    axis = np.array([M[:3, :3] @ [0, 0, z] + M[:3, 3] for z in np.linspace(0, -0.2, 11)])
    return state, M, axis


def random_ground_point(rmin, rmax):
    r, a = rng.uniform(rmin, rmax), rng.uniform(0, 2 * np.pi)
    return np.array([r * math.cos(a), r * math.sin(a)])


def add_scene_extras(kind, sub, state, probe_M):
    temp = []

    def mat(name, color, rough=0.6, metal=0.0):
        m = bproc.material.create(name)
        m.set_principled_shader_value("Base Color", [*color, 1])
        m.set_principled_shader_value("Roughness", rough)
        m.set_principled_shader_value("Metallic", metal)
        return m

    if state == "embedded" and rng.random() < 0.4 and kind not in ("granite", "herringbone", "concrete"):
        mound = bproc.object.create_primitive("SPHERE", scale=[rng.uniform(0.03, 0.06)] * 2 + [0.012])
        mound.set_location([*probe_M[:2, 3], 0.0])
        mound.replace_materials(mat("soil_mound", (0.12, 0.08, 0.05), 0.9))
        temp.append(mound)

    if kind == "special":
        if sub in ("curb", "beam"):
            L = rng.uniform(0.8, 1.6)
            box = bproc.object.create_primitive("CUBE", scale=[L / 2, 0.07, 0.06])
            p = random_ground_point(0.12, 0.5)
            box.set_location([p[0], p[1], 0.06 if sub == "curb" else 0.05])
            box.set_rotation_euler([0, 0, rng.uniform(0, np.pi)])
            entries = tex_entries("concrete" if sub == "curb" else "wood")
            box.replace_materials(bproc.types.Material(
                osc.pbr_material(sub, entries[rng.integers(len(entries))], ASSETS, scale=3, box=True))
                if entries else mat(sub, (0.5, 0.5, 0.48)))
            temp.append(box)
        elif sub == "manhole":
            disc = bproc.object.create_primitive("CYLINDER", scale=[0.3, 0.3, 0.004])
            p = random_ground_point(0.1, 0.4)
            disc.set_location([p[0], p[1], 0.004])
            entries = tex_entries("metal")
            disc.replace_materials(bproc.types.Material(
                osc.pbr_material("manhole", entries[0], ASSETS, scale=4, box=True))
                if entries else mat("manhole", (0.15, 0.14, 0.13), 0.5, 0.8))
            temp.append(disc)
        else:
            entries = tex_entries("indoor")
            if entries:
                ground.replace_materials(bproc.types.Material(
                    osc.pbr_material("indoor", entries[rng.integers(len(entries))], ASSETS, scale=6)))
            for _ in range(rng.integers(4, 10)):
                shape = rng.choice(["CUBE", "CYLINDER", "SPHERE"])
                s = rng.uniform(0.01, 0.06, 3)
                o = bproc.object.create_primitive(shape, scale=s)
                p = random_ground_point(0.08, 0.5)
                o.set_location([p[0], p[1], s[2]])
                o.set_rotation_euler([0, 0, rng.uniform(0, np.pi)])
                o.replace_materials(mat("clutter", rng.uniform(0, 1, 3) ** 2, rng.uniform(0.2, 0.8)))
                temp.append(o)
        return temp

    if rng.random() < 0.10:
        base = random_ground_point(0.35, 0.7)
        side = np.array([-base[1], base[0]]) / np.linalg.norm(base) * 0.12
        pants = mat("pants", (0.02, 0.02, 0.025) if rng.random() < 0.7 else (0.05, 0.06, 0.1), 0.8)
        shoe_m = mat("shoes", (0.03, 0.04, 0.12), 0.6)
        yaw = math.atan2(-base[1], -base[0]) + rng.uniform(-0.6, 0.6)
        for sgn in (-1, 1):
            p = base + sgn * side
            leg = bproc.object.create_primitive("CYLINDER", scale=[0.055, 0.055, 0.45])
            leg.set_location([p[0], p[1], 0.5])
            leg.replace_materials(pants)
            shoe = bproc.object.create_primitive("CUBE", scale=[0.14, 0.05, 0.04])
            shoe.set_location([p[0] + 0.06 * math.cos(yaw), p[1] + 0.06 * math.sin(yaw), 0.04])
            shoe.set_rotation_euler([0, 0, yaw])
            bev = shoe.blender_obj.modifiers.new("bevel", "BEVEL"); bev.width, bev.segments = 0.02, 3
            shoe.replace_materials(shoe_m)
            temp += [leg, shoe]

    if rng.random() < 0.05:
        size = 0.06
        c = random_ground_point(0.1, 0.35)
        yaw = rng.uniform(0, 2 * np.pi)
        faces = [((0, 0, 1), (0, 0, 0)), ((0, 0, -1), (np.pi, 0, 0)), ((1, 0, 0), (0, np.pi / 2, 0)),
                 ((-1, 0, 0), (0, -np.pi / 2, 0)), ((0, 1, 0), (-np.pi / 2, 0, 0)), ((0, -1, 0), (np.pi / 2, 0, 0))]
        R_yaw = Matrix.Rotation(yaw, 4, "Z")
        for i, (n, e) in enumerate(faces):
            pl = bproc.object.create_primitive("PLANE", scale=[size / 2] * 3)
            local = Matrix.Translation((np.array(n) * size / 2).tolist()) @ \
                Matrix.LocRotScale(None, __import__("mathutils").Euler(e), None)
            pl.blender_obj.matrix_world = Matrix.Translation((c[0], c[1], size / 2)) @ R_yaw @ local
            m = bproc.material.create(f"tag_{i}")
            tex = m.new_node("ShaderNodeTexImage")
            tex.image = bpy.data.images.load(str(ROOT / f"assets/textures/apriltag/tag36h11_{i}.png"),
                                             check_existing=True)
            m.link(tex.outputs["Color"], m.get_the_one_node_with_type("BsdfPrincipled").inputs["Base Color"])
            pl.replace_materials(m)
            temp.append(pl)

    for _ in range(rng.integers(0, 3) if rng.random() < 0.6 else 0):
        r = rng.uniform(0.004, 0.016)
        L = rng.uniform(0.1, 0.4)
        o = bproc.object.create_primitive("CYLINDER", scale=[r, r, L / 2])
        p = random_ground_point(0.06, 0.5)
        o.set_location([p[0], p[1], r])
        o.set_rotation_euler([np.pi / 2, 0, rng.uniform(0, np.pi)])
        kind_neg = rng.choice(["wood", "pvc", "metal", "olive"])
        col = {"wood": (0.2, 0.12, 0.06), "pvc": rng.choice([(0.8, 0.8, 0.78), (0.6, 0.25, 0.08)]),
               "metal": (0.5, 0.5, 0.5), "olive": (0.2, 0.19, 0.11)}[kind_neg]
        o.replace_materials(mat("negative", col, 0.5 if kind_neg != "metal" else 0.3,
                                0.9 if kind_neg == "metal" else 0.0))
        temp.append(o)

    if rng.random() < 0.3:
        src = list(col_leaves.objects)[rng.integers(len(col_leaves.objects))]
        lf = src.copy(); bpy.context.scene.collection.objects.link(lf)
        s = rng.uniform(0.05, 0.1)
        z_top = probe_M[2, 3] + (0.004 if state == "embedded" else 0.018)
        p = probe_M[:3, 3] + (probe_M[:3, :3] @ [0, 0, -rng.uniform(0.0, 0.15)] if state == "lying" else 0)
        lf.matrix_world = Matrix.LocRotScale((p[0], p[1], z_top), Matrix.Rotation(rng.uniform(0, 6.3), 3, "Z"),
                                             (s, s, s))
        temp.append(bproc.types.MeshObject(lf))
    return temp


FINGER_PTS = np.array([v.co for v in finger_objs[0].blender_obj.data.vertices])[::7]
FINGER_PTS_H = np.c_[FINGER_PTS, np.ones(len(FINGER_PTS))]


def convex_hull(pts):
    pts = sorted(map(tuple, pts))
    def half(seq):
        h = []
        for p in seq:
            while len(h) >= 2 and ((h[-1][0] - h[-2][0]) * (p[1] - h[-2][1])
                                   - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0])) <= 0:
                h.pop()
            h.append(p)
        return h[:-1]
    return np.array(half(pts) + half(pts[::-1]))


def inside_hull(pts, hull):
    a, b = hull, np.roll(hull, -1, axis=0)
    cr = (b[:, 0] - a[:, 0])[None] * (pts[:, 1, None] - a[:, 1]) - \
         (b[:, 1] - a[:, 1])[None] * (pts[:, 0, None] - a[:, 0])
    return np.all(cr >= 0, axis=1)


def probe_visible_fraction(T_cam, finger_world_pts, axis_pts):
    inv = np.linalg.inv(T_cam)
    def project(pw):
        pc = (inv[:3, :3] @ pw.T).T + inv[:3, 3]
        ok = pc[:, 2] > 0.01
        uv = (K @ (pc / np.maximum(pc[:, 2:3], 1e-6)).T).T[:, :2]
        return uv, ok
    uv, ok = project(axis_pts)
    vis = ok & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    vis &= ~(((uv[:, 0] < 220) | (uv[:, 0] > 1060)) & (uv[:, 1] > 730))
    for fp in finger_world_pts:
        fuv, fok = project(fp)
        if fok.sum() >= 3:
            vis &= ~inside_hull(uv, convex_hull(fuv[fok]))
    return vis.mean()


def sample_rig(axis_pts, state):
    if rng.random() < 0.78:
        u, v = np.clip(rng.normal(640, 70), 470, 810), rng.uniform(140, 470)
        min_vis = 0.5
    else:
        u, v = rng.uniform(0, W), rng.uniform(0, H)
        min_vis = 0.2
    r = rng.random()
    d = rng.uniform(0.12, 0.2) if r < 0.15 else rng.uniform(0.2, 0.6) if r < 0.88 else rng.uniform(0.6, 1.2)
    tilt = np.radians(rng.uniform(0, 20) if rng.random() < 0.5 else rng.uniform(20, 50))
    az, roll = rng.uniform(0, 2 * np.pi), rng.uniform(0, 2 * np.pi)
    f = np.array([math.sin(tilt) * math.cos(az), math.sin(tilt) * math.sin(az), -math.cos(tilt)])
    x0 = np.cross(f, [0, 0, 1]); x0 /= np.linalg.norm(x0)
    y0 = np.cross(f, x0)
    x = math.cos(roll) * x0 + math.sin(roll) * y0
    R = np.column_stack([x, np.cross(f, x), f])
    target = axis_pts[0] if state == "embedded" and rng.random() < 0.6 else \
        axis_pts[rng.integers(len(axis_pts) // 2 if state == "embedded" else len(axis_pts))]
    ray = R @ (K_INV @ [u, v, 1.0]); ray /= np.linalg.norm(ray)
    C = target - d * ray
    T = np.eye(4); T[:3, :3], T[:3, 3] = R, C
    if C[2] < 0.06:
        return None

    s, phi = rng.uniform(*S_RANGE) * rng.uniform(0.9, 1.15), rng.uniform(*PHI_RANGE)
    T_G = T @ T_CG
    finger_world = []
    for Mf in finger_G_mats(s, phi):
        pts_w = (T_G @ Mf @ FINGER_PTS_H.T).T[:, :3]
        finger_world.append(pts_w)
        if pts_w[:, 2].min() < 0.004:
            return None
        inv = np.linalg.inv(T_G @ Mf)
        ax = (inv @ np.c_[axis_pts, np.ones(len(axis_pts))].T).T[:, :3]
        lo, hi = FINGER_PTS.min(0) - 0.016, FINGER_PTS.max(0) + 0.016
        if np.any(np.all((ax > lo) & (ax < hi), axis=1)):
            return None
    cam_right = rng.random() < 0.5
    T_cam = T @ trans4(BASELINE) if cam_right else T
    if probe_visible_fraction(T_cam, finger_world, axis_pts) < min_vis:
        return None
    return T, s, phi, cam_right


def add_view(frame, T, s, phi, cam_right):
    T_cam = T @ trans4(BASELINE) if cam_right else T
    bproc.camera.add_camera_pose(T_cam @ CV2BL, frame=frame)
    T_G = T @ T_CG
    for obj, Mf in zip(finger_objs, finger_G_mats(s, phi)):
        set_keyframed_pose(obj, T_G @ Mf, frame)
    for obj, M_G in zip(mount_objs, MOUNT_G):
        set_keyframed_pose(obj, T_G @ M_G, frame)
    set_keyframed_pose(arm, T @ ARM_CAM, frame)


def randomize_rig_materials():
    finger_mat.node_tree.nodes["dust_amount"].inputs[1].default_value = rng.uniform(0.0, 0.5)
    fb.inputs["Roughness"].default_value = rng.uniform(0.55, 0.85)
    tint = rng.uniform(0.015, 0.04)
    finger_mat.node_tree.nodes["dust"].inputs["Color1"].default_value = (tint, tint * 1.05, tint * 1.4, 1)
    mount_mat.set_principled_shader_value("Emission Strength", rng.uniform(0.0, 3.0))


MOODS, MOOD_P = ["overcast", "evening", "sunny", "night"], [0.45, 0.15, 0.30, 0.10]
for scene in range(args.scenes):
    bproc.utility.reset_keyframes()
    kind = GROUND_TYPES[rng.choice(len(GROUND_TYPES), p=GROUND_P)]
    sub = rng.choice(["curb", "beam", "manhole", "indoor"]) if kind == "special" else None
    configure_ground(kind)
    randomize_probe_material()
    randomize_rig_materials()
    state, probe_M, axis_pts = place_probe(can_embed=kind in ("lawn", "tall_grass", "mulch", "soil", "gravel")
                                           or sub in ("curb", "beam"))
    temp = add_scene_extras(kind, sub, state, probe_M)
    mood = "indoor" if sub == "indoor" else MOODS[rng.choice(len(MOODS), p=MOOD_P)]
    set_lighting(mood)
    print(f"[scena {scene}] podloze={kind}{'/' + sub if sub else ''} sonda={state} swiatlo={mood}")

    n, tries = 0, 0
    while n < args.views and tries < 5000:
        tries += 1
        rig = sample_rig(axis_pts, state)
        if rig is not None:
            add_view(n, *rig)
            n += 1
    if n == 0:
        print("  brak poprawnych ujec - pomijam scene")
        for o in temp:
            o.delete()
        continue

    data = bproc.renderer.render()
    bproc.writer.write_bop(args.out, target_objects=[probe], dataset="probe",
                           depths=data["depth"], colors=data["colors"],
                           color_file_format="JPEG", depth_scale=0.1,
                           append_to_existing_output=True, calc_mask_info_coco=True)
    for o in temp:
        o.delete()
    for img in list(bpy.data.images):
        if img.users == 0:
            bpy.data.images.remove(img)
