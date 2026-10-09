# oak_probe_vision

Tools for the Luxonis OAK-D SR stereo camera: capture, stereo calibration, synthetic
dataset generation (BlenderProc, BOP / YOLO pose) for probe detection, and camera pose
tracking relative to an AprilTag box.

## Setup

```bash
pip install -r requirements.txt
```

Scripts resolve paths relative to the project root, so they can be run from any directory.
BlenderProc scripts: `blenderproc run scripts/<...>.py`.

Render device: `generate_probe_dataset.py --device auto` (default) uses the GPU if one is found
(OPTIX/CUDA/HIP, GPU only) and falls back to the CPU otherwise; `--device gpu` fails without a GPU.
Quick test on a CPU-only machine:
`blenderproc run scripts/synthetic/generate_probe_dataset.py --device cpu --scenes 1 --views 2 --samples 8 --out /tmp/probe_test`.
Extra arguments to `generate_probe_dataset_batches.sh` are passed to the generator.

Large and generated data are not tracked in git (see `.gitignore`): recordings, real images,
renders, `results/`, calibration images and `data/calibration/rectification_maps.npz`.
Regenerate the maps with `python scripts/calibration/compute_rectification_maps.py`
(camera connected).

## Layout

```
scripts/
  camera/        OAK-D SR device tools
    remote_capture_server.py        phone-controlled photo/video capture (web UI, port 8080) -> data/oak_recordings/
    capture_stereo_photos.py        simple stereo snapshot tool (s = save) -> ~/zdjecia_oak
    depth_preview.py                live depth preview
    auto_exposure_monitor.py        shows auto exposure / ISO / white balance
  calibration/   stereo rectification and matching the Blender camera to the real one
    compute_rectification_maps.py   reads device calibration -> data/calibration/rectification_maps.npz
    capture_rectified_overlay.py    live rectified view with Blender overlay, saves raw/rectified pair
    verify_stereo_rectification.py  checks rectification quality on the checkerboard pair
    estimate_checkerboard_pose.py   solvePnP -> data/calibration/checkerboard_pose.json
    render_checkerboard.py          (BlenderProc) renders the checkerboard -> data/renders/checkerboard/
    hdf5_to_png.py                  render .hdf5 -> results/calibration/checkerboard_render_left.png
    compare_checkerboard_corners.py real vs rendered corner offsets
    rectify_images.py               rectify raw left_*/right_* photos (needed before evaluation)
    fit_gripper_pose.py             fit gripper finger pose to annotated real photos
                                    -> data/calibration/gripper_pose.json
  synthetic/     synthetic dataset generation (BlenderProc)
    generate_outdoor_dataset.py     outdoor generator: gripper camera, 3D ground, all pick-up phases
                                    (search, align, grasp, pull-out, lift, carry), elongated
                                    false positives, probe-free scenes (spec: docs/outdoor_dataset_spec.md),
                                    --preview for CPU tests
    outdoor_scene.py                its helpers: procedural grass/leaves/bark/pebbles/sticks, scattering
    download_polyhaven_assets.py    CC0 HDRIs, ground textures, 3D plants/stones -> data/polyhaven/
    generate_probe_dataset.py       previous indoor-room generator (dataset name `kolek`),
                                    --device auto|gpu|cpu, --samples N
    generate_probe_dataset_batches.sh runs the generator in 16 batches
    render_probe_sample.py          small probe sample -> data/renders/probe_bop/
    render_ycbv_sample.py           small YCB-V sample -> data/renders/ycbv_bop/
    isp_simulation.py               OAK-D ISP simulation (exposure, white balance, haze, noise,
                                    denoise, sharpening)
    compare_real_vs_synthetic_colors.py  real vs synthetic colour statistics [--isp]
  dataset/       dataset conversion and visual checks
    bop_to_yolo_pose.py             BOP -> YOLO pose (4 keypoints; below-ground -> v=0; --isp)
    annotate_real_probe_masks.py    SAM-assisted masks for real images
    visualize_*.py                  overlays -> results/
  model/         probe mesh inspection (assets/erc_probe.glb)
  tracking/
    box_tag_tracker.py              camera pose relative to AprilTag box (calib / track / play)

assets/          erc_probe.glb - probe model (used by all BlenderProc scripts),
                 probe.blend (+ .blend1 Blender backup) - test scene with the probe,
                 gripper_claw.stl / gripper_claw.step, box_with_tags.xacro
data/
  calibration/   oak_calibration(.eeprom).json, rectification_maps.npz, checkerboard_pose.json, images/,
                 gripper_annotations.json + gripper_pose.json (gripper fingers vs left camera)
  polyhaven/     downloaded assets (not in git)
  oak_recordings/<date>/photos|videos   recordings (+ *_pose.csv/npz tracking results)
  real_probe_images/                    real left/right test images
  renders/       BlenderProc outputs (checkerboard, probe_bop, ycbv_bop)
results/         generated visualizations and logs
docs/            outdoor_dataset_spec.md
```

## Outdoor dataset pipeline

```bash
python scripts/synthetic/download_polyhaven_assets.py            # once, ~1.2 GB -> data/polyhaven
blenderproc run scripts/synthetic/generate_outdoor_dataset.py \
    --scenes 50 --views 4 --out /mnt/dane/synth_data/outdoor_v1   # GPU (PC)
python scripts/dataset/bop_to_yolo_pose.py --src /mnt/dane/synth_data/outdoor_v1/probe/train_pbr \
    --dst /mnt/dane/synth_data/yolo_outdoor_v1 --name probe --views 4 --isp
```

Scene types (`--scene-type`, random by default): `ground` 55% - probe on the ground, views
from all approach phases (search 0.45-1.2 m, align 0.12-0.45 m, grasp: fingers around the
head of an embedded probe or along a lying one, just before and while closing);
`held` 35% - probe in the gripper (pull-out with the tip still in the ground, lift, carry);
`decoy` 10% - no probe, the camera aims at elongated false positives (stakes, pipes, rebar,
bottles, markers, screwdrivers, handles...), which also appear in the other scenes.

Quick CPU test (laptop): add `--preview --device cpu --scenes 1 --views 2` (~1-3 min per view).
Real test photos must be rectified first: `python scripts/calibration/rectify_images.py <dir>`.
The gripper pose comes from `fit_gripper_pose.py` (finger outlines traced on 2 rectified
stereo pairs in `gripper_annotations.json`; flat finger edge on the inside, mean IoU 0.885);
refit after changing the gripper. Probe visibility masks (`mask_visib`, `visib_fract`) are
recomputed from the Cycles segmentation pass, because bop_toolkit's depth test fails for
the very close probe in the grasp / lift phases.

Note: the dataset/object name `kolek` is kept in BOP/YOLO data (`/mnt/dane/synth_data/...`)
for compatibility with already generated datasets. External paths (`/mnt/dane`, `~/bop/ycbv`,
`~/zdjecia_oak`) are unchanged.

## Probe model frame

`erc_probe.glb` (as imported into Blender / BlenderProc, glTF Y-up -> Z-up) uses this frame:
rotation axis along **Z**, origin `(0,0,0)` at the centre of the flat face of the Ø30 mm part,
**+Z pointing out of the object**, so the body lies in z = -200...0 mm
(Ø30 part 0...-50, Ø20 rod -50...-160, cone -160...-200, tip at z = -200).
Keypoints used for YOLO pose: z = -200, -160, -50, 0 mm.
