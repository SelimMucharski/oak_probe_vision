import blenderproc as bproc
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

bproc.init()

W, H = 1280, 800
K = np.array([[904.936, 0, 625.816], [0, 904.936, 398.922], [0, 0, 1]])
bproc.camera.set_intrinsics_from_K_matrix(K, W, H, clip_start=0.01, clip_end=5)

probe = bproc.loader.load_obj(str(ROOT / "assets/erc_probe.glb"))[0]
probe.set_name("probe")
probe.set_cp("category_id", 1)
probe.set_cp("bop_dataset_name", "probe")
probe.set_shading_mode("auto", angle_value=30)

mat = bproc.material.create("probe_mat")
nt = mat.blender_obj.node_tree
nodes, links = nt.nodes, nt.links
bsdf = nodes["Principled BSDF"]
bsdf.inputs["Metallic"].default_value = 1.0
bsdf.inputs["Roughness"].default_value = 0.35

tc = nodes.new("ShaderNodeTexCoord")
sep = nodes.new("ShaderNodeSeparateXYZ")
links.new(tc.outputs["Object"], sep.inputs["Vector"])

mr = nodes.new("ShaderNodeMapRange")
mr.inputs["From Min"].default_value = -0.2
mr.inputs["From Max"].default_value = 0.0
links.new(sep.outputs["Z"], mr.inputs["Value"])
ramp = nodes.new("ShaderNodeValToRGB")
ramp.color_ramp.elements[0].position = 0.0
ramp.color_ramp.elements[0].color = (0.35, 0.35, 0.33, 1)
ramp.color_ramp.elements[1].position = 0.3
ramp.color_ramp.elements[1].color = (0.55, 0.45, 0.22, 1)
links.new(mr.outputs["Result"], ramp.inputs["Fac"])
links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])

mul = nodes.new("ShaderNodeMath")
mul.operation = "MULTIPLY"
mul.inputs[1].default_value = 2 * np.pi / 0.0002
links.new(sep.outputs["Z"], mul.inputs[0])
sin = nodes.new("ShaderNodeMath")
sin.operation = "SINE"
links.new(mul.outputs["Value"], sin.inputs[0])
bump = nodes.new("ShaderNodeBump")
bump.inputs["Strength"].default_value = 0.3
bump.inputs["Distance"].default_value = 0.00005
links.new(sin.outputs["Value"], bump.inputs["Height"])
links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
probe.replace_materials(mat)

probe.enable_rigidbody(True, mass=0.05, friction=100.0,
                       linear_damping=0.99, angular_damping=0.99)

plane = bproc.object.create_primitive("PLANE", scale=[0.5, 0.5, 1])
gmat = bproc.material.create("ground")
gmat.set_principled_shader_value("Base Color", [0.4, 0.4, 0.4, 1])
plane.replace_materials(gmat)
plane.enable_rigidbody(False, collision_shape="BOX", friction=100.0)

probe.set_location(np.random.uniform([-0.05, -0.05, 0.1], [0.05, 0.05, 0.2]))
probe.set_rotation_euler(bproc.sampler.uniformSO3())
bproc.object.simulate_physics_and_fix_final_poses(
    min_simulation_time=3, max_simulation_time=10, check_object_interval=1)

light = bproc.types.Light()
light.set_type("POINT")
light.set_location(bproc.sampler.shell(center=[0, 0, 0], radius_min=1.0, radius_max=1.5,
                                       elevation_min=40, elevation_max=89))
light.set_energy(300)
bproc.renderer.set_world_background([1, 1, 1], strength=0.3)

poi = bproc.object.compute_poi([probe])
for _ in range(5):
    loc = bproc.sampler.shell(center=poi, radius_min=0.25, radius_max=0.5,
                              elevation_min=25, elevation_max=80)
    rot = bproc.camera.rotation_from_forward_vec(poi - loc,
                                                 inplane_rot=np.random.uniform(-0.5, 0.5))
    bproc.camera.add_camera_pose(bproc.math.build_transformation_mat(loc, rot))

bproc.renderer.enable_depth_output(activate_antialiasing=False)
bproc.renderer.set_max_amount_of_samples(64)
data = bproc.renderer.render()

bproc.writer.write_bop(str(ROOT / "data/renders/probe_bop"),
                       target_objects=[probe], dataset="probe",
                       depths=data["depth"], colors=data["colors"],
                       depth_scale=0.1, append_to_existing_output=False,
                       calc_mask_info_coco=True)
