# RGB-D SLAM (Intel RealSense D435)

Feature + depth visual odometry for a wearable, IMU-less RealSense D435 rig. Two interchangeable pipelines, run from a recorded `.bag` or a live camera, both exporting a top-down trail.

## Setup

```
pip install -r requirements.txt
```

Both pipelines default to replaying `2026-04-23_15-58-17.bag` (one level up, next to this folder). Set `BAG_PATH = None` at the top of the script to use a connected D435 instead.

## `slam.py` — dual-track fusion

- **Track A** — ORB feature matching on RGB → PnP RANSAC
- **Track B** — Lucas-Kanade optical flow on depth edges → PnP RANSAC
- **Fused** by inlier-weighted average, with drift guards (dead zone, rotation cap) and a Gaussian-smoothed trail.

Frame-to-frame only — no keyframes, no map, no bundle adjustment.

```
python slam.py
```

## `slam_ba.py` — keyframe SLAM + local bundle adjustment

- ORB features matched against the active **keyframe's** map points (3D, from depth backprojection) → `solvePnPRansac` gives absolute pose each frame, so error doesn't chain frame-to-frame.
- New keyframe spawned when inliers drop or motion exceeds a threshold; its unmatched keypoints (with valid depth) become new map points.
- On every new keyframe, `scipy.optimize.least_squares` (Huber loss) jointly refines the last 5 keyframe poses and their observed map points by reprojection error.
- Preview overlays PnP inliers (green), new map points (cyan), and the live reprojection of the local map (yellow).

```
python slam_ba.py
```

Also exports `slam_map.npz` (keyframe positions + point cloud) on quit.

### Controls (both scripts)

| Key | Action |
|-----|--------|
| Q | Quit (also saves `trail.npy`) |
| T | Save `trail.npy` without quitting |
| S | Save screenshot |
| R | Reset pose, trail |

## Preview the trail

```
python trail_preview.py
```

Plots `trail.npy` (start/end markers + path) and saves `trail_preview.png`.

---

## `floor_rejection.py`

Standalone depth-only floor/obstacle segmentation (window-delta method, no IMU, no RANSAC) — used to tune the obstacle mask in isolation before feeding it back into a SLAM pipeline.

```
python floor_rejection.py
```

| Key | Action |
|-----|--------|
| Q | Quit |
| S | Save screenshot |
| D | Toggle depth overlay |
| `[` / `]` | Decrease / increase minimum blob area (±50 px) |
