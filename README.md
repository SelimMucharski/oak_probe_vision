<div align="center">

# OAK Probe Vision

**Camera tools and synthetic data pipeline for probe detection from a gripper-mounted stereo camera**

Luxonis OAK-D SR · DepthAI · BlenderProc · OpenCV · YOLO pose

</div>

---

The repository gathers everything needed to train a probe detector for a camera mounted on a
robot arm, right next to the gripper: tools for the **Luxonis OAK-D SR** stereo camera (capture,
calibration, rectification), a **synthetic dataset generator** in BlenderProc that reproduces the
real camera, its gripper and outdoor ground, and the conversion of the renders to **YOLO pose**
labels with keypoints on the probe axis.

The real camera sees the probe from 0.12 to 1.2 m, almost always looking down, with the two
gripper fingers always in the same place in the frame. The generator matches the rendered camera
to the real one (intrinsics, stereo baseline, gripper pose fitted to photos), renders every phase
of a pick-up and passes the images through a simulation of the OAK-D image processing, so that the
synthetic data looks like what the detector will see on the robot.

## Contents

- [Highlights](#highlights)
- [Pipeline](#pipeline)
- [Scripts](#scripts)
- [Repository layout](#repository-layout)
- [Installation](#installation)
- [Usage](#usage)
- [Outdoor dataset](#outdoor-dataset)
- [Data not in git](#data-not-in-git)

## Highlights

- **Camera matched to the real one**: the 1280 × 800 rectified OAK-D SR camera, its intrinsics and
  the 19.91 mm stereo baseline, verified by rendering a checkerboard and comparing its corners
  with a real photo.
- **Gripper in every frame**: the Fin Ray finger model, with its pose relative to the left camera
  fitted to annotated real photos.
- **All pick-up phases**: search (0.45–1.2 m), alignment (0.12–0.45 m), grasp, pull-out with the
  tip still in the ground, lift and carry.
- **Procedural outdoor ground**: grass, leaves, bark, pebbles and sticks scattered in 3D on CC0
  Poly Haven textures, HDRIs and plant and stone models.
- **Hard negatives**: elongated false positives (stakes, PVC pipes, rebar, bottles, markers,
  screwdrivers, tool handles) near the probe and in about 10% of scenes with no probe at all.
- **OAK-D ISP simulation**: auto exposure, white balance, haze from the gripper mount, sensor
  noise, denoising and sharpening, applied when converting to YOLO.
- **YOLO pose labels** with 4 keypoints on the probe axis; keypoints below the ground get
  visibility 0.
- **Camera pose tracking** relative to a box with AprilTags, for recording real sequences with
  ground-truth camera motion.

## Pipeline

```mermaid
flowchart LR
    CAM[OAK-D SR] -- calibration --> CAL[rectification maps<br/>intrinsics]
    CAM -- photos, videos --> REAL[real images]
    REAL -- annotated fingers --> GP[gripper pose]
    CAL --> GEN
    GP --> GEN
    PH[Poly Haven assets] --> GEN[outdoor generator<br/>BlenderProc]
    GEN -- BOP --> CONV[BOP to YOLO pose<br/>+ ISP simulation]
    CONV --> DS((YOLO pose<br/>dataset))
    REAL -- colour statistics --> CMP[real vs synthetic<br/>comparison]
    CONV --> CMP
```

## Scripts

| Folder | Contents |
|--------|----------|
| [`scripts/camera`](scripts/camera) | OAK-D SR tools: phone-controlled capture server, stereo snapshots, depth preview, auto exposure monitor |
| [`scripts/calibration`](scripts/calibration) | Rectification maps, checkerboard render vs photo, image rectification, gripper pose fitting |
| [`scripts/synthetic`](scripts/synthetic) | Outdoor and indoor dataset generators, Poly Haven downloader, ISP simulation, colour comparison |
| [`scripts/dataset`](scripts/dataset) | BOP to YOLO pose conversion, SAM-assisted masks for real images, label visualizations |
| [`scripts/model`](scripts/model) | Probe mesh inspection |
| [`scripts/tracking`](scripts/tracking) | Camera pose relative to the AprilTag box |

<details>
<summary><b>All scripts</b></summary>

| Script | Description |
|--------|-------------|
| `camera/remote_capture_server.py` | Photo and video capture controlled from a phone (web UI, port 8080) → `data/oak_recordings/` |
| `camera/capture_stereo_photos.py` | Simple stereo snapshot tool (`s` saves) → `~/zdjecia_oak` |
| `camera/depth_preview.py` | Live depth preview |
| `camera/auto_exposure_monitor.py` | Shows auto exposure, ISO and white balance |
| `calibration/compute_rectification_maps.py` | Reads the device calibration → `data/calibration/rectification_maps.npz` |
| `calibration/capture_rectified_overlay.py` | Live rectified view with a Blender overlay, saves a raw/rectified pair |
| `calibration/verify_stereo_rectification.py` | Checks rectification quality on the checkerboard pair |
| `calibration/estimate_checkerboard_pose.py` | solvePnP → `data/calibration/checkerboard_pose.json` |
| `calibration/render_checkerboard.py` | (BlenderProc) renders the checkerboard → `data/renders/checkerboard/` |
| `calibration/hdf5_to_png.py` | Render `.hdf5` → `results/calibration/checkerboard_render_left.png` |
| `calibration/compare_checkerboard_corners.py` | Real vs rendered corner offsets |
| `calibration/rectify_images.py` | Rectifies raw `left_*`/`right_*` photos (needed before evaluation) |
| `calibration/fit_gripper_pose.py` | Fits the gripper finger pose to annotated real photos → `data/calibration/gripper_pose.json` |
| `synthetic/generate_outdoor_dataset.py` | Outdoor generator: gripper camera, 3D ground, all pick-up phases, false positives |
| `synthetic/outdoor_scene.py` | Its helpers: procedural grass, leaves, bark, pebbles, sticks and scattering |
| `synthetic/download_polyhaven_assets.py` | CC0 HDRIs, ground textures and 3D plants and stones → `data/polyhaven/` |
| `synthetic/generate_probe_dataset.py` | Previous indoor-room generator (dataset name `kolek`) |
| `synthetic/generate_probe_dataset_batches.sh` | Runs the indoor generator in 16 batches |
| `synthetic/render_probe_sample.py` | Small probe sample → `data/renders/probe_bop/` |
| `synthetic/render_ycbv_sample.py` | Small YCB-V sample → `data/renders/ycbv_bop/` |
| `synthetic/isp_simulation.py` | OAK-D ISP simulation (exposure, white balance, haze, noise, denoising, sharpening) |
| `synthetic/compare_real_vs_synthetic_colors.py` | Real vs synthetic colour statistics (`--isp`) |
| `dataset/bop_to_yolo_pose.py` | BOP → YOLO pose (4 keypoints; below ground → v = 0; `--isp`) |
| `dataset/annotate_real_probe_masks.py` | SAM-assisted masks for real images |
| `dataset/visualize_*.py` | Label, keypoint and mask overlays → `results/` |
| `model/inspect_probe_mesh.py`, `model/print_probe_radius_profile.py` | Probe mesh inspection (`assets/erc_probe.glb`) |
| `tracking/box_tag_tracker.py` | Camera pose relative to the AprilTag box (`calib` / `track` / `play`) |

</details>

## Repository layout

```
assets/          erc_probe.glb - probe model (used by all BlenderProc scripts),
                 gripper_claw.stl / gripper_claw.step, box_with_tags.xacro
data/
  calibration/   oak_calibration(.eeprom).json, rectification_maps.npz, checkerboard_pose.json, images/,
                 gripper_annotations.json + gripper_pose.json (gripper fingers vs left camera)
  polyhaven/     downloaded assets
  oak_recordings/<date>/photos|videos   recordings (+ *_pose.csv/npz tracking results)
  real_probe_images/                    real left/right test images
  renders/       BlenderProc outputs (checkerboard, probe_bop, ycbv_bop)
docs/            outdoor_dataset_spec.md - specification of the outdoor dataset
results/         generated visualizations and logs
scripts/         see Scripts above
```

## Installation

Requirements: Python 3, a Luxonis OAK-D SR for the camera tools, an NVIDIA/AMD GPU recommended for
rendering.

```bash
git clone git@github.com:SelimMucharski/oak_probe_vision.git
cd oak_probe_vision
pip install -r requirements.txt
```

Scripts resolve paths relative to the project root, so they can be run from any directory.
BlenderProc scripts run in BlenderProc's own Blender Python environment:
`blenderproc run scripts/<...>.py`.

## Usage

**Capture** photos and videos controlled from a phone (open `http://<host>:8080`):

```bash
python scripts/camera/remote_capture_server.py --camera both
```

**Rectification maps** (camera connected), then rectify raw photos:

```bash
python scripts/calibration/compute_rectification_maps.py
python scripts/calibration/rectify_images.py data/real_probe_images
```

**Camera pose tracking** relative to the AprilTag box:

```bash
python scripts/tracking/box_tag_tracker.py calib
python scripts/tracking/box_tag_tracker.py track <video.mp4> \
    --calib data/calibration/oak_calibration.json --tag-size <metres>
python scripts/tracking/box_tag_tracker.py play <result.npz>
```

**Real vs synthetic colours**, with and without the ISP simulation:

```bash
python scripts/synthetic/compare_real_vs_synthetic_colors.py --real <real_dir> --syn <synthetic_dir> --isp
```

## Outdoor dataset

```bash
python scripts/synthetic/download_polyhaven_assets.py            # once, ~1.2 GB -> data/polyhaven
blenderproc run scripts/synthetic/generate_outdoor_dataset.py \
    --scenes 50 --views 4 --out /mnt/dane/synth_data/outdoor_v1   # GPU
python scripts/dataset/bop_to_yolo_pose.py --src /mnt/dane/synth_data/outdoor_v1/probe/train_pbr \
    --dst /mnt/dane/synth_data/yolo_outdoor_v1 --name probe --views 4 --isp
```

Scene types (`--scene-type`, random by default):

| Type | Share | Content |
|------|:-----:|---------|
| `ground` | 55% | Probe on the ground, views from all approach phases: search 0.45–1.2 m, align 0.12–0.45 m, grasp (fingers around the head of an embedded probe or along a lying one, just before and while closing) |
| `held` | 35% | Probe in the gripper: pull-out with the tip still in the ground, lift, carry |
| `decoy` | 10% | No probe; the camera aims at elongated false positives, which also appear in the other scenes |

Main generator arguments:

| Argument | Values | Default |
|----------|--------|---------|
| `--scenes` | number of scenes | `2` |
| `--views` | views per scene | `4` |
| `--scene-type` | `random`, `ground`, `held`, `decoy` | `random` |
| `--device` | `auto` (GPU via OPTIX/CUDA/HIP, else CPU), `gpu`, `cpu` | `auto` |
| `--samples` | max. Cycles samples | `64` |
| `--preview` | quick test: small area, sparse scattering, 16 samples | off |
| `--min-visib` | views where less of the probe is visible are rejected and retried (`0` disables) | `0.15` |
| `--visib-retries` | rounds of replacement views before accepting a scene with fewer views | `2` |
| `--seed` | random seed | random |

Quick CPU test on a laptop (~1–3 min per view):

```bash
blenderproc run scripts/synthetic/generate_outdoor_dataset.py --preview --device cpu --scenes 1 --views 2
```

The full specification of the dataset (camera, gripper, probe states, ground, distractors,
lighting) is in [`docs/outdoor_dataset_spec.md`](docs/outdoor_dataset_spec.md).

<details>
<summary><b>Previous indoor generator</b></summary>

`generate_probe_dataset.py` renders the probe in an indoor room (dataset name `kolek`).
`--device auto|gpu|cpu` works as in the outdoor generator, and `--samples N` sets the Cycles
samples. `generate_probe_dataset_batches.sh` runs it in 16 batches and passes extra arguments to
the generator. Quick CPU test:

```bash
blenderproc run scripts/synthetic/generate_probe_dataset.py --device cpu --scenes 1 --views 2 \
    --samples 8 --out /tmp/probe_test
```

</details>

## Data not in git

Large and generated data are kept locally (see [`.gitignore`](.gitignore)): recordings, real
images, renders, Poly Haven assets, `results/`, calibration images and
`data/calibration/rectification_maps.npz`. Regenerate the maps with
`python scripts/calibration/compute_rectification_maps.py` (camera connected).
