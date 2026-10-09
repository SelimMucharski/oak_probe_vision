import blenderproc as bproc
import numpy as np

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser()
parser.add_argument("--scenes", type=int, default=2)
parser.add_argument("--out", default="/mnt/dane/synth_data/kolek_test")
parser.add_argument("--views", type=int, default=10)
parser.add_argument("--device", choices=["auto", "gpu", "cpu"], default="auto",
                    help="auto = GPU jesli dostepne, inaczej CPU")
parser.add_argument("--samples", type=int, default=32,
                    help="Maks. liczba probek Cycles (mniej = szybciej, np. 8 do testow na CPU)")
args = parser.parse_args()

N_SCENES = args.scenes
VIEWS = args.views
OUT = args.out
CC = "/mnt/dane/synth_data/cc_textures"

bproc.init()
bproc.renderer.set_output_format(view_transform="Standard")

import bpy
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

K = np.array([[904.936, 0, 625.816], [0, 904.936, 398.922], [0, 0, 1]])
bproc.camera.set_intrinsics_from_K_matrix(K, 1280, 800, clip_start=0.01, clip_end=10)

probe = bproc.loader.load_obj(str(ROOT / "assets/erc_probe.glb"))[0]
probe.set_name("kolek")
probe.set_cp("category_id", 1)
probe.set_cp("bop_dataset_name", "kolek")
probe.set_shading_mode("auto", angle_value=30)

mat = bproc.material.create("probe_mat")
nodes, links = mat.blender_obj.node_tree.nodes, mat.blender_obj.node_tree.links
bsdf = nodes["Principled BSDF"]
bsdf.inputs["Metallic"].default_value = 1.0
tc, sep = nodes.new("ShaderNodeTexCoord"), nodes.new("ShaderNodeSeparateXYZ")
links.new(tc.outputs["Object"], sep.inputs["Vector"])
mr = nodes.new("ShaderNodeMapRange")
mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = -0.2, 0.0
links.new(sep.outputs["Z"], mr.inputs["Value"])
ramp = nodes.new("ShaderNodeValToRGB")
links.new(mr.outputs["Result"], ramp.inputs["Fac"])
noise = nodes.new("ShaderNodeTexNoise")
links.new(tc.outputs["Object"], noise.inputs["Vector"])
mix = nodes.new("ShaderNodeMixRGB")
mix.blend_type = "MULTIPLY"
links.new(ramp.outputs["Color"], mix.inputs["Color1"])
links.new(noise.outputs["Fac"], mix.inputs["Color2"])
links.new(mix.outputs["Color"], bsdf.inputs["Base Color"])
mul, sin = nodes.new("ShaderNodeMath"), nodes.new("ShaderNodeMath")
mul.operation, sin.operation = "MULTIPLY", "SINE"
mul.inputs[1].default_value = 2 * np.pi / 0.0002
links.new(sep.outputs["Z"], mul.inputs[0])
links.new(mul.outputs["Value"], sin.inputs[0])
bump = nodes.new("ShaderNodeBump")
bump.inputs["Distance"].default_value = 0.00005
links.new(sin.outputs["Value"], bump.inputs["Height"])
links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
probe.replace_materials(mat)

def randomize_probe_material():
    nt = probe.get_materials()[0].blender_obj.node_tree
    b = nt.nodes["Principled BSDF"]
    r = next(n for n in nt.nodes if n.type == "VALTORGB")
    bp = next(n for n in nt.nodes if n.type == "BUMP")
    nz = next(n for n in nt.nodes if n.type == "TEX_NOISE")
    mx = next(n for n in nt.nodes if n.type == "MIX_RGB")

    t = np.random.uniform(0, 1)
    olive = np.array([0.22, 0.21, 0.16])
    brass = np.array([0.46, 0.33, 0.11])
    col = ((1 - t) * olive + t * brass) * np.random.uniform(0.3, 1.1)
    w = np.random.uniform(-0.1, 0.3)
    col = col * np.array([1 + w, 1.0, 1 - 0.5 * w]) + np.random.uniform(-0.02, 0.02, 3)
    b.inputs["Metallic"].default_value = np.random.uniform(0.0, 0.3) + 0.5 * t
    b.inputs["Roughness"].default_value = np.random.uniform(0.6, 0.85) - 0.3 * t

    gray = np.random.uniform(0.12, 0.30)
    r.color_ramp.elements[0].color = (gray, gray, gray * 0.9, 1)
    r.color_ramp.elements[1].color = (*np.clip(col, 0, 1), 1)
    r.color_ramp.elements[1].position = np.random.uniform(0.15, 0.45)

    bp.inputs["Strength"].default_value = np.random.uniform(0.1, 1.0)
    nz.inputs["Scale"].default_value = np.random.uniform(100, 600)
    mx.inputs["Fac"].default_value = np.random.uniform(0.0, 0.4)
    print(f"DIAG material: t={t:.2f} kolor={np.round(col, 3)} "
        f"metal={b.inputs['Metallic'].default_value:.2f} "
        f"rough={b.inputs['Roughness'].default_value:.2f}")

distractors = bproc.loader.load_bop_objs(bop_dataset_path="/home/smuchars/bop/ycbv",
                                         object_model_unit="mm")
for o in distractors:
    o.set_shading_mode("auto")
    o.hide(True)

room = [bproc.object.create_primitive("PLANE", scale=[2, 2, 1]),
        bproc.object.create_primitive("PLANE", scale=[2, 2, 1], location=[0, -2, 2], rotation=[-1.5708, 0, 0]),
        bproc.object.create_primitive("PLANE", scale=[2, 2, 1], location=[0, 2, 2], rotation=[1.5708, 0, 0]),
        bproc.object.create_primitive("PLANE", scale=[2, 2, 1], location=[2, 0, 2], rotation=[0, -1.5708, 0]),
        bproc.object.create_primitive("PLANE", scale=[2, 2, 1], location=[-2, 0, 2], rotation=[0, 1.5708, 0])]
for p in room:
    p.enable_rigidbody(False, collision_shape="BOX", friction=100.0,
                       linear_damping=0.99, angular_damping=0.99)

light_plane = bproc.object.create_primitive("PLANE", scale=[3, 3, 1], location=[0, 0, 10])
light_mat = bproc.material.create("light_material")
light_point = bproc.types.Light()
light_point.set_energy(200)

cc_textures = bproc.loader.load_ccmaterials(CC)

rods = []
for i in range(6):
    p = bproc.object.create_primitive("CYLINDER" if i < 4 else "CONE")
    p.set_shading_mode("auto", angle_value=30)
    p.replace_materials(bproc.material.create(f"rod_mat_{i}"))
    p.hide(True)
    rods.append(p)

def randomize_rod(p):
    r = np.random.uniform(0.003, 0.02)
    length = np.random.uniform(0.05, 0.25)
    p.set_scale([r, r, length / 2])
    m = p.get_materials()[0]
    if np.random.rand() < 0.5:
        col = np.array([0.46, 0.33, 0.11]) * np.random.uniform(0.5, 1.5)
    else:
        col = np.random.uniform(0, 1, 3) ** 2.2
    m.set_principled_shader_value("Base Color", [*np.clip(col, 0, 1), 1])
    m.set_principled_shader_value("Metallic", np.random.uniform(0, 1))
    m.set_principled_shader_value("Roughness", np.random.uniform(0.1, 0.8))

def sample_pose(obj):
    obj.set_location(np.random.uniform([-0.2, -0.2, 0.05], [0.2, 0.2, 0.3]))
    obj.set_rotation_euler(bproc.sampler.uniformSO3())

bproc.renderer.enable_depth_output(activate_antialiasing=False)
bproc.renderer.set_max_amount_of_samples(args.samples)
bproc.renderer.set_noise_threshold(0.05)
bproc.renderer.set_light_bounces(diffuse_bounces=2, glossy_bounces=3,
                                 transmission_bounces=0, transparent_max_bounces=4,
                                 volume_bounces=0, max_bounces=4)

for scene in range(N_SCENES):
    bproc.utility.reset_keyframes()

    chosen = list(np.random.choice(distractors, size=6, replace=False))
    rods_now = list(np.random.choice(rods, size=np.random.randint(0, 5), replace=False))
    for p in rods_now:
        randomize_rod(p)
    active = [probe] + chosen + rods_now

    for o in active:
        o.hide(False)
        o.enable_rigidbody(True, mass=0.1, friction=100.0,
                           linear_damping=0.99, angular_damping=0.99)

    randomize_probe_material()
    tex = np.random.choice(cc_textures)
    for p in room:
        p.replace_materials(tex)
    light_mat.make_emissive(emission_strength=np.random.uniform(1.5, 6),
                            emission_color=np.random.uniform([0.5, 0.5, 0.5, 1], [1, 1, 1, 1]))
    light_plane.replace_materials(light_mat)
    if np.random.rand() < 0.5:
        light_point.set_color([1.0, np.random.uniform(0.75, 0.95), np.random.uniform(0.5, 0.8)])
    else:
        light_point.set_color(np.random.uniform([0.5, 0.5, 0.5], [1, 1, 1]))
    light_point.set_energy(np.random.uniform(50, 300))
    light_point.set_location(bproc.sampler.shell(center=[0, 0, 0], radius_min=1, radius_max=1.5,
                                                 elevation_min=5, elevation_max=89))

    bproc.object.sample_poses(active, sample_pose_func=sample_pose, max_tries=1000)
    bproc.object.simulate_physics_and_fix_final_poses(
        min_simulation_time=3, max_simulation_time=10, check_object_interval=1,
        substeps_per_frame=20, solver_iters=25)

    bvh = bproc.object.create_bvh_tree_multi_objects(active)
    probe_poi = bproc.object.compute_poi([probe])
    n = 0
    while n < VIEWS:
        loc = bproc.sampler.shell(center=probe_poi, radius_min=0.3, radius_max=0.7,
                                  elevation_min=15, elevation_max=85)
        poi = probe_poi + np.random.uniform(-0.05, 0.05, 3)
        rot = bproc.camera.rotation_from_forward_vec(poi - loc,
                                                     inplane_rot=np.random.uniform(-0.8, 0.8))
        cam2world = bproc.math.build_transformation_mat(loc, rot)
        if bproc.camera.perform_obstacle_in_view_check(cam2world, {"min": 0.2}, bvh):
            bproc.camera.add_camera_pose(cam2world, frame=n)
            n += 1

    data = bproc.renderer.render()
    bproc.writer.write_bop(OUT, target_objects=[probe], dataset="kolek",
                           depths=data["depth"], colors=data["colors"],
                           color_file_format="JPEG", depth_scale=0.1,
                           append_to_existing_output=True,
                           calc_mask_info_coco=True)

    for o in active:
        o.disable_rigidbody()
        o.hide(True)
