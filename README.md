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
  synthetic/     synthetic dataset generation (BlenderProc)
    generate_probe_dataset.py       main generator (BOP format, to /mnt/dane/synth_data)
    generate_probe_dataset_batches.sh runs the generator in 16 batches
    render_probe_sample.py          small probe sample -> data/renders/probe_bop/
    render_ycbv_sample.py           small YCB-V sample -> data/renders/ycbv_bop/
    isp_simulation.py               OAK-D ISP simulation (noise, sharpening, exposure)
    compare_real_vs_synthetic_colors.py  real vs synthetic colour statistics [--isp]
  dataset/       dataset conversion and visual checks
    bop_to_yolo_pose.py             BOP -> YOLO pose (4 keypoints)
    annotate_real_probe_masks.py    SAM-assisted masks for real images
    visualize_*.py                  overlays -> results/
  model/         probe mesh inspection (assets/probe.stl)
  tracking/
    box_tag_tracker.py              camera pose relative to AprilTag box (calib / track / play)

assets/          probe.stl / probe.step / erc_probe.glb (textured) - probe model,
                 probe.blend (+ .blend1 Blender backup) - test scene with the probe,
                 gripper_claw.stl / gripper_claw.step, box_with_tags.xacro
data/
  calibration/   oak_calibration(.eeprom).json, rectification_maps.npz, checkerboard_pose.json, images/
  oak_recordings/<date>/photos|videos   recordings (+ *_pose.csv/npz tracking results)
  real_probe_images/                    real left/right test images
  renders/       BlenderProc outputs (checkerboard, probe_bop, ycbv_bop)
results/         generated visualizations and logs
```

Note: the dataset/object name `kolek` is kept in BOP/YOLO data (`/mnt/dane/synth_data/...`)
for compatibility with already generated datasets. External paths (`/mnt/dane`, `~/bop/ycbv`,
`~/zdjecia_oak`) are unchanged.

## Probe model frame

All probe models (`probe.stl`, `probe.step`, `erc_probe.glb` as imported into Blender) share one frame:
rotation axis along **Z**, origin `(0,0,0)` at the centre of the flat face of the Ø30 mm part,
**+Z pointing out of the object**, so the body lies in z = -200...0 mm
(Ø30 part 0...-50, Ø20 rod -50...-160, cone -160...-200, tip at z = -200).
Keypoints used for YOLO pose: z = -200, -160, -50, 0 mm.
