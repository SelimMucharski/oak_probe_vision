import blenderproc as bproc
import numpy as np, os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

bproc.init()

W, H = 1280, 800
K = np.array([[904.936, 0, 625.816],
              [0, 904.936, 398.922],
              [0, 0, 1]])
bproc.camera.set_intrinsics_from_K_matrix(K, W, H, clip_start=0.01, clip_end=5)

objs = bproc.loader.load_bop_objs(
    bop_dataset_path="/home/smuchars/bop/ycbv",
    obj_ids=[2, 5, 10, 14, 21],
    object_model_unit="mm")
for obj in objs:
    obj.enable_rigidbody(True, mass=1.0, friction=100.0,
                         linear_damping=0.99, angular_damping=0.99)
    obj.set_shading_mode("auto")

plane = bproc.object.create_primitive("PLANE", scale=[0.5, 0.5, 1])
mat = bproc.material.create("ground")
mat.set_principled_shader_value("Base Color", [0.4, 0.4, 0.4, 1])
plane.replace_materials(mat)
plane.enable_rigidbody(False, collision_shape="BOX", friction=100.0)

def sample_pose(obj):
    obj.set_location(np.random.uniform([-0.15, -0.15, 0.05], [0.15, 0.15, 0.25]))
    obj.set_rotation_euler(bproc.sampler.uniformSO3())

bproc.object.sample_poses(objs, sample_pose_func=sample_pose, max_tries=1000)
bproc.object.simulate_physics_and_fix_final_poses(
    min_simulation_time=3, max_simulation_time=10, check_object_interval=1)

light = bproc.types.Light()
light.set_type("POINT")
light.set_location(bproc.sampler.shell(center=[0, 0, 0], radius_min=1.0, radius_max=1.5,
                                       elevation_min=40, elevation_max=89))
light.set_energy(300)
bproc.renderer.set_world_background([1, 1, 1], strength=0.3)

poi = bproc.object.compute_poi(objs)
for _ in range(5):
    loc = bproc.sampler.shell(center=[0, 0, 0], radius_min=0.35, radius_max=0.6,
                              elevation_min=35, elevation_max=75)
    rot = bproc.camera.rotation_from_forward_vec(poi - loc,
                                                 inplane_rot=np.random.uniform(-0.5, 0.5))
    bproc.camera.add_camera_pose(bproc.math.build_transformation_mat(loc, rot))

bproc.renderer.enable_depth_output(activate_antialiasing=False)
bproc.renderer.set_max_amount_of_samples(64)
data = bproc.renderer.render()

bproc.writer.write_bop(str(ROOT / "data/renders/ycbv_bop"),
                       target_objects=objs,
                       dataset="ycbv",
                       depths=data["depth"],
                       colors=data["colors"],
                       depth_scale=0.1,
                       append_to_existing_output=False,
                       calc_mask_info_coco=True)
