"""
RGB-D SLAM Lite — feature extraction + depth + local bundle adjustment
Intel RealSense D435, no IMU, head/handheld mount

Inspired by lightweight keyframe-based RGB-D SLAM pipelines (e.g. pySLAM-D /
ORB-SLAM's tracking+local-mapping split), reimplemented here as a compact,
dependency-light pipeline (opencv + numpy + scipy only, no g2o/GTSAM/ROS):

  Frontend (tracking)
    ORB features on the current frame are matched against the ACTIVE
    KEYFRAME's map points (3D world points, created via depth backprojection
    when a keyframe is spawned). solvePnPRansac on those 3D-2D pairs gives
    the camera's world pose directly — no frame-to-frame chaining, so error
    doesn't compound between keyframes.

  Keyframes
    A new keyframe is spawned when the PnP inlier count drops (weak track)
    or accumulated motion since the last keyframe exceeds a threshold.
    Its unmatched keypoints with valid depth become new map points; matched
    keypoints extend the observation list of existing map points.

  Backend (local bundle adjustment)
    On every new keyframe, scipy.optimize.least_squares jointly refines the
    poses of the last BA_WINDOW keyframes (oldest one held fixed as gauge
    anchor) and the 3D positions of the map points they observe, minimizing
    reprojection error (Huber loss for outlier robustness).

  Preview
    LEFT  = RGB with PnP inliers (green), fresh map points from the latest
            keyframe (cyan), and the live reprojection of the local map
            (yellow) — a direct visual check on how well the BA-refined map
            explains the current frame.
    RIGHT = smoothed top-down trail; keyframe positions marked magenta.

Replays BAG_PATH by default; set BAG_PATH = None for a live D435.

Controls: Q=quit(+save trail & map)  T=save trail  R=reset  S=screenshot
"""

import os
import time
import math
import cv2
import numpy as np
import pyrealsense2 as rs
from scipy.optimize import least_squares

# ─────────────────────────────────────────────────────
# CAMERA
# ─────────────────────────────────────────────────────
DEPTH_WIDTH  = 640
DEPTH_HEIGHT = 480
FPS          = 30

# Set to a .bag path to replay a recording instead of a live camera.
# None → live D435 stream.
BAG_PATH = os.path.join(os.path.dirname(__file__), "..", "2026-04-23_15-58-17.bag")

# ─────────────────────────────────────────────────────
# EXPORTS
# ─────────────────────────────────────────────────────
TRAIL_NPY_PATH = "trail.npy"
MAP_NPZ_PATH   = "slam_map.npz"

# ─────────────────────────────────────────────────────
# ORB / matching
# ─────────────────────────────────────────────────────
NUM_ORB    = 1500
RATIO_TEST = 0.75
MIN_PNP    = 12
MAX_D      = 4.0
MIN_D      = 0.20

# ─────────────────────────────────────────────────────
# KEYFRAME DECISION
# ─────────────────────────────────────────────────────
KF_MIN_INLIERS  = 70     # spawn a keyframe if tracked inliers drop below this
KF_TRANS_THRESH = 0.15   # metres
KF_ROT_THRESH   = 8.0    # degrees
MAX_LOST        = 15     # frames of failed tracking before forced recovery

# ─────────────────────────────────────────────────────
# LOCAL BUNDLE ADJUSTMENT
# ─────────────────────────────────────────────────────
BA_WINDOW    = 5     # keyframes in the sliding optimisation window
BA_MAX_PTS   = 300   # cap on map points optimised per BA call (subsampled)
BA_MAX_NFEV  = 40    # keeps each BA call fast enough to run inline

# ─────────────────────────────────────────────────────
# TRAIL
# ─────────────────────────────────────────────────────
TRAIL_MIN  = 0.025
SMOOTH_WIN = 9


# ─────────────────────────────────────────────────────
# DEPTH HELPERS
# ─────────────────────────────────────────────────────
def backproject(u, v, depth_m, fx, fy, cx, cy):
    """Pixel (u,v) → 3-D point in camera frame. None if depth invalid."""
    u, v = int(round(u)), int(round(v))
    if not (0 <= u < depth_m.shape[1] and 0 <= v < depth_m.shape[0]):
        return None
    z = float(depth_m[v, u])
    if z < MIN_D or z > MAX_D:
        return None
    return np.array([(u - cx) * z / fx, (v - cy) * z / fy, z], dtype=np.float64)


# ─────────────────────────────────────────────────────
# KEYFRAME
# ─────────────────────────────────────────────────────
class Keyframe:
    def __init__(self, kf_id, R_wc, t_wc, kp, desc, point_ids):
        self.id        = kf_id
        self.R_wc      = R_wc            # 3x3, camera->world rotation
        self.t_wc      = t_wc            # (3,) camera centre in world
        self.kp        = kp
        self.desc      = desc
        self.point_ids = point_ids       # len(kp), map-point id or -1


# ─────────────────────────────────────────────────────
# LOCAL BUNDLE ADJUSTMENT
# ─────────────────────────────────────────────────────
def run_local_ba(keyframes, map_points, K,
                  window=BA_WINDOW, max_pts=BA_MAX_PTS, max_nfev=BA_MAX_NFEV):
    """Refine poses of keyframes[-window:] (oldest held fixed) and the map
    points they observe, minimising reprojection error. Returns
    (cost_before, cost_after, n_points_optimised)."""
    kf_window = keyframes[-window:]
    if len(kf_window) < 2:
        return 0.0, 0.0, 0

    anchor = kf_window[0]
    opt_kfs = kf_window[1:]

    pid_set = set()
    for kf in kf_window:
        for pid in kf.point_ids:
            if pid != -1:
                pid_set.add(pid)
    if not pid_set:
        return 0.0, 0.0, 0
    pid_list = list(pid_set)
    if len(pid_list) > max_pts:
        idx = np.random.choice(len(pid_list), max_pts, replace=False)
        pid_list = [pid_list[i] for i in idx]
    pid_index = {pid: i for i, pid in enumerate(pid_list)}

    kf_obs = {}
    for kf in kf_window:
        obs = [(pid_index[pid], kp.pt)
               for pid, kp in zip(kf.point_ids, kf.kp)
               if pid != -1 and pid in pid_index]
        if obs:
            kf_obs[kf.id] = obs

    n_residual_terms = sum(len(v) for v in kf_obs.values())
    if not opt_kfs or n_residual_terms < 10:
        return 0.0, 0.0, 0

    def to_cw(kf):
        R_cw = kf.R_wc.T
        t_cw = -R_cw @ kf.t_wc
        rvec, _ = cv2.Rodrigues(R_cw)
        return rvec.ravel(), t_cw

    opt_kf_ids = [kf.id for kf in opt_kfs]
    x0_parts = []
    for kf in opt_kfs:
        rvec, tvec = to_cw(kf)
        x0_parts.append(rvec)
        x0_parts.append(tvec)
    pts0 = np.array([map_points[pid] for pid in pid_list], dtype=np.float64)
    x0 = np.concatenate(x0_parts + [pts0.ravel()])

    anchor_rvec, anchor_tvec = to_cw(anchor)

    def unpack(x):
        poses = {anchor.id: (anchor_rvec, anchor_tvec)}
        idx = 0
        for kf_id in opt_kf_ids:
            poses[kf_id] = (x[idx:idx + 3], x[idx + 3:idx + 6])
            idx += 6
        pts = x[idx:].reshape(-1, 3)
        return poses, pts

    def residuals(x):
        poses, pts = unpack(x)
        out = []
        for kf_id, obs in kf_obs.items():
            rvec, tvec = poses[kf_id]
            local_idx = np.array([o[0] for o in obs])
            uv = np.array([o[1] for o in obs], dtype=np.float64)
            proj, _ = cv2.projectPoints(pts[local_idx], rvec, tvec, K, None)
            out.append((proj.reshape(-1, 2) - uv).ravel())
        return np.concatenate(out)

    cost0 = 0.5 * float(np.sum(residuals(x0) ** 2))
    result = least_squares(residuals, x0, loss='huber', f_scale=2.0,
                            max_nfev=max_nfev, method='trf')
    cost1 = 0.5 * float(np.sum(result.fun ** 2))

    poses, pts = unpack(result.x)
    for kf in opt_kfs:
        rvec, tvec = poses[kf.id]
        R_cw, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64))
        kf.R_wc = R_cw.T
        kf.t_wc = -R_cw.T @ np.asarray(tvec, dtype=np.float64)
    for i, pid in enumerate(pid_list):
        map_points[pid] = pts[i]

    return cost0, cost1, len(pid_list)


# ─────────────────────────────────────────────────────
# SLAM SYSTEM (tracking + local mapping)
# ─────────────────────────────────────────────────────
class RGBDSlamLite:
    def __init__(self, K):
        self.K          = K
        self.keyframes  = []
        self.map_points = {}
        self._next_pid  = 0
        self.active_kf  = None
        self.lost_count = 0
        self.orb        = cv2.ORB_create(NUM_ORB, scaleFactor=1.2, nlevels=8,
                                          edgeThreshold=15, fastThreshold=10)
        self.matcher    = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.last_ba    = (0.0, 0.0, 0, 0.0)   # cost0, cost1, n_pts, ms

    def _new_pid(self):
        pid = self._next_pid
        self._next_pid += 1
        return pid

    def _spawn_keyframe(self, R_wc, t_wc, depth_m, kp, desc, matched=None):
        n = len(kp)
        point_ids = [-1] * n
        if matched:
            for kp_idx, pid in matched.items():
                point_ids[kp_idx] = pid

        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        new_px = []
        for i, kpt in enumerate(kp):
            if point_ids[i] != -1:
                continue
            cam_pt = backproject(kpt.pt[0], kpt.pt[1], depth_m, fx, fy, cx, cy)
            if cam_pt is None:
                continue
            world_pt = R_wc @ cam_pt + t_wc
            pid = self._new_pid()
            self.map_points[pid] = world_pt
            point_ids[i] = pid
            new_px.append(kpt.pt)

        kf = Keyframe(len(self.keyframes), R_wc, t_wc, kp, desc, point_ids)
        self.keyframes.append(kf)
        self.active_kf = kf
        self.lost_count = 0
        return kf, new_px

    def _maybe_recover(self, depth_m, kp, desc):
        if (self.active_kf is not None and self.lost_count > MAX_LOST
                and desc is not None and len(kp) >= MIN_PNP):
            self._spawn_keyframe(self.active_kf.R_wc, self.active_kf.t_wc,
                                  depth_m, kp, desc)

    def track(self, gray, depth_m):
        """Returns a dict describing this frame's tracking result for
        drawing/trail purposes."""
        result = dict(R_wc=None, t_wc=None, n_inliers=0, is_new_kf=False,
                       inlier_px=[], new_px=[], reproj_px=[], ba_ms=0.0)

        kp, desc = self.orb.detectAndCompute(gray, None)
        if desc is None or len(kp) < MIN_PNP:
            self.lost_count += 1
            self._maybe_recover(depth_m, kp, desc)
            return result

        if self.active_kf is None:
            R_wc, t_wc = np.eye(3), np.zeros(3)
            _, new_px = self._spawn_keyframe(R_wc, t_wc, depth_m, kp, desc)
            result.update(R_wc=R_wc, t_wc=t_wc, is_new_kf=True, new_px=new_px)
            return result

        ak = self.active_kf
        try:
            raw = self.matcher.knnMatch(ak.desc, desc, k=2)
        except cv2.error:
            raw = []
        good = [m for pair in raw if len(pair) == 2
                for m, n in [pair] if m.distance < RATIO_TEST * n.distance]

        obj_pts, img_pts, cand = [], [], []
        for m in good:
            pid = ak.point_ids[m.queryIdx]
            if pid == -1:
                continue
            obj_pts.append(self.map_points[pid])
            img_pts.append(kp[m.trainIdx].pt)
            cand.append((m.trainIdx, pid))

        if len(obj_pts) < MIN_PNP:
            self.lost_count += 1
            self._maybe_recover(depth_m, kp, desc)
            return result

        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            np.array(obj_pts, dtype=np.float64),
            np.array(img_pts, dtype=np.float64),
            self.K, None, iterationsCount=150,
            reprojectionError=4.0, confidence=0.99,
            flags=cv2.SOLVEPNP_ITERATIVE)

        if not ok or inliers is None or len(inliers) < MIN_PNP // 2:
            self.lost_count += 1
            self._maybe_recover(depth_m, kp, desc)
            return result

        self.lost_count = 0
        R_cw, _ = cv2.Rodrigues(rvec)
        t_cw = tvec.ravel()
        R_wc = R_cw.T
        t_wc = -R_cw.T @ t_cw

        inlier_set = set(int(i) for i in inliers.ravel())
        matched, inlier_px = {}, []
        for i, (kp_idx, pid) in enumerate(cand):
            if i in inlier_set:
                matched[kp_idx] = pid
                inlier_px.append(kp[kp_idx].pt)
        n_in = len(inlier_px)

        R_rel = ak.R_wc.T @ R_wc
        angle = math.degrees(math.acos(
            max(-1.0, min(1.0, (np.trace(R_rel) - 1.0) / 2.0))))
        trans = float(np.linalg.norm(t_wc - ak.t_wc))
        need_kf = (n_in < KF_MIN_INLIERS or trans > KF_TRANS_THRESH
                   or angle > KF_ROT_THRESH)

        result.update(R_wc=R_wc, t_wc=t_wc, n_inliers=n_in, inlier_px=inlier_px)

        if need_kf:
            kf, new_px = self._spawn_keyframe(R_wc, t_wc, depth_m, kp, desc, matched)
            result['is_new_kf'] = True
            result['new_px']    = new_px

            t0 = time.time()
            c0, c1, npts = run_local_ba(self.keyframes, self.map_points, self.K)
            ba_ms = (time.time() - t0) * 1000.0
            self.last_ba = (c0, c1, npts, ba_ms)
            result['ba_ms'] = ba_ms
            # BA may have refined the just-spawned keyframe's own pose
            result['R_wc'] = self.active_kf.R_wc
            result['t_wc'] = self.active_kf.t_wc

        # live reprojection of the local map, for the preview overlay
        window_pids = set()
        for kfw in self.keyframes[-BA_WINDOW:]:
            for pid in kfw.point_ids:
                if pid != -1:
                    window_pids.add(pid)
        if window_pids:
            pts = np.array([self.map_points[pid] for pid in window_pids], dtype=np.float64)
            R_cw2 = result['R_wc'].T
            t_cw2 = -R_cw2 @ result['t_wc']
            rvec2, _ = cv2.Rodrigues(R_cw2)
            proj, _ = cv2.projectPoints(pts, rvec2, t_cw2, self.K, None)
            result['reproj_px'] = proj.reshape(-1, 2).tolist()

        return result


# ─────────────────────────────────────────────────────
# TRAIL SMOOTHING
# ─────────────────────────────────────────────────────
def _gauss_w(n):
    s = n / 3.0
    w = np.exp(-0.5 * ((np.arange(n) - (n - 1)) / s) ** 2)
    return w / w.sum()


def smooth_trail(raw, win=SMOOTH_WIN):
    if len(raw) < 2:
        return list(raw)
    arr = np.array(raw, dtype=np.float64)
    out = np.empty_like(arr)
    for i in range(len(arr)):
        lo  = max(0, i - win + 1)
        seg = arr[lo: i + 1]
        w   = _gauss_w(len(seg))
        out[i] = (seg * w[:, None]).sum(axis=0)
    return [tuple(p) for p in out]


# ─────────────────────────────────────────────────────
# DRAWING
# ─────────────────────────────────────────────────────
def draw_camera(color_img, r, n_kf, n_pts):
    out = color_img.copy()

    for u, v in r['reproj_px']:
        cv2.circle(out, (int(u), int(v)), 2, (0, 220, 255), -1)   # yellow: local map

    for u, v in r['inlier_px']:
        cv2.circle(out, (int(u), int(v)), 3, (0, 255, 0), -1)     # green: PnP inliers

    for u, v in r['new_px']:
        cv2.circle(out, (int(u), int(v)), 3, (255, 200, 0), 1)    # cyan ring: new map pts

    tag = "KEYFRAME" if r['is_new_kf'] else ""
    cv2.putText(out, f"inliers={r['n_inliers']}  kfs={n_kf}  pts={n_pts}  {tag}",
                (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    if r['ba_ms'] > 0:
        cv2.putText(out, f"BA {r['ba_ms']:.0f}ms",
                    (8, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 220, 220), 1)
    cv2.putText(out, "green=inlier  yellow=map reproj  cyan=new pt",
                (8, out.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (180, 180, 100), 1)
    return out


CANVAS = 520
PAD    = 44

def draw_trail_canvas(smooth, current_xz, kf_xz, raw_len):
    img = np.zeros((CANVAS, CANVAS, 3), dtype=np.uint8)

    all_pts = smooth + [current_xz]
    xs = [p[0] for p in all_pts]
    zs = [p[1] for p in all_pts]

    span_x = max(max(xs) - min(xs), 1.0)
    span_z = max(max(zs) - min(zs), 1.0)
    usable = CANVAS - 2 * PAD
    scale  = max(30.0, min(usable / span_x, usable / span_z))

    cx_w = (max(xs) + min(xs)) / 2.0
    cz_w = (max(zs) + min(zs)) / 2.0

    def px(x, z):
        c = int(CANVAS / 2 + (x - cx_w) * scale)
        r = int(CANVAS / 2 + (z - cz_w) * scale)
        return (max(0, min(CANVAS - 1, c)), max(0, min(CANVAS - 1, r)))

    for gi in range(-20, 21):
        xg = round(cx_w) + gi
        zg = round(cz_w) + gi
        cv2.line(img, px(xg, cz_w - span_z - 1), px(xg, cz_w + span_z + 1), (38, 38, 38), 1)
        cv2.line(img, px(cx_w - span_x - 1, zg), px(cx_w + span_x + 1, zg), (38, 38, 38), 1)

    if smooth:
        sp = px(smooth[0][0], smooth[0][1])
        cv2.circle(img, sp, 8, (80, 80, 220), 2)
        cv2.putText(img, "start", (sp[0] + 6, sp[1] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.30, (80, 80, 220), 1)

    if len(smooth) >= 2:
        n = len(smooth)
        for i in range(n - 1):
            b = int(80 + 175 * i / max(n - 2, 1))
            cv2.line(img, px(smooth[i][0], smooth[i][1]),
                          px(smooth[i + 1][0], smooth[i + 1][1]), (b, b, b), 2)

    for x, z in kf_xz:
        p = px(x, z)
        cv2.drawMarker(img, p, (255, 0, 255), cv2.MARKER_SQUARE, 8, 1)

    cp = px(current_xz[0], current_xz[1])
    cv2.circle(img, cp, 8, (0, 255, 255), -1)
    cv2.circle(img, cp, 8, (255, 255, 255), 1)

    cv2.putText(img, "Top-down trail (X-Z)  magenta=keyframe",
                (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (160, 160, 160), 1)
    cv2.putText(img, f"scale={scale:.0f}px/m  pts={raw_len}",
                (5, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (100, 200, 100), 1)
    cv2.putText(img, f"X={current_xz[0]:.2f}m  Z={current_xz[1]:.2f}m",
                (5, CANVAS - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 220, 220), 1)
    return img


def save_trail(trail):
    arr = np.array(trail, dtype=np.float32)
    np.save(TRAIL_NPY_PATH, arr)
    print(f"Saved {TRAIL_NPY_PATH}  ({len(trail)} points)")


def save_map(slam):
    kf_pos = np.array([kf.t_wc for kf in slam.keyframes], dtype=np.float32)
    pts = np.array(list(slam.map_points.values()), dtype=np.float32) \
        if slam.map_points else np.zeros((0, 3), dtype=np.float32)
    np.savez(MAP_NPZ_PATH, kf_positions=kf_pos, points=pts)
    print(f"Saved {MAP_NPZ_PATH}  (kfs={len(kf_pos)}, points={len(pts)})")


# ─────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────
def main():
    pipeline = rs.pipeline()
    cfg      = rs.config()

    if BAG_PATH:
        cfg.enable_device_from_file(BAG_PATH, repeat_playback=False)
        print(f"Replaying bag: {BAG_PATH}")
    else:
        cfg.enable_stream(rs.stream.depth, DEPTH_WIDTH, DEPTH_HEIGHT, rs.format.z16,  FPS)
        cfg.enable_stream(rs.stream.color, DEPTH_WIDTH, DEPTH_HEIGHT, rs.format.bgr8, FPS)

    profile = pipeline.start(cfg)
    if BAG_PATH:
        profile.get_device().as_playback().set_real_time(True)

    intr = profile.get_stream(rs.stream.depth).as_video_stream_profile().get_intrinsics()
    K = np.array([[intr.fx, 0, intr.ppx],
                  [0, intr.fy, intr.ppy],
                  [0, 0, 1]], dtype=np.float64)
    print(f"Intrinsics: fx={intr.fx:.1f}  fy={intr.fy:.1f}  cx={intr.ppx:.1f}  cy={intr.ppy:.1f}")

    align      = rs.align(rs.stream.color)
    spatial    = rs.spatial_filter()
    temporal   = rs.temporal_filter()
    hole_fill  = rs.hole_filling_filter()
    depth2disp = rs.disparity_transform(True)
    disp2depth = rs.disparity_transform(False)

    slam = RGBDSlamLite(K)
    raw_trail = []
    screenshot_n = 0
    last_result = dict(inlier_px=[], new_px=[], reproj_px=[], n_inliers=0,
                        is_new_kf=False, ba_ms=0.0)

    print("SLAM Lite (feature+depth+local BA)  |  Q=quit(+save)  T=save trail  R=reset  S=screenshot")

    try:
        while True:
            try:
                frames = pipeline.wait_for_frames()
            except RuntimeError:
                print("End of bag reached." if BAG_PATH else "Camera stream ended.")
                break

            aligned = align.process(frames)
            depth_f = aligned.get_depth_frame()
            color_f = aligned.get_color_frame()
            if not depth_f or not color_f:
                continue

            depth_f = depth2disp.process(depth_f)
            depth_f = spatial.process(depth_f)
            depth_f = temporal.process(depth_f)
            depth_f = disp2depth.process(depth_f)
            depth_f = hole_fill.process(depth_f)

            depth_raw = np.asanyarray(depth_f.get_data())
            depth_m   = depth_raw.astype(np.float32) * 0.001
            color_img = np.asanyarray(color_f.get_data())

            if depth_m.shape[:2] != (DEPTH_HEIGHT, DEPTH_WIDTH):
                depth_m = cv2.resize(depth_m, (DEPTH_WIDTH, DEPTH_HEIGHT),
                                     interpolation=cv2.INTER_NEAREST)
            if color_img.shape[:2] != (DEPTH_HEIGHT, DEPTH_WIDTH):
                color_img = cv2.resize(color_img, (DEPTH_WIDTH, DEPTH_HEIGHT),
                                       interpolation=cv2.INTER_LINEAR)

            gray = cv2.cvtColor(color_img, cv2.COLOR_BGR2GRAY)

            r = slam.track(gray, depth_m)
            if r['R_wc'] is not None:
                last_result = r
                xz = (float(r['t_wc'][0]), float(r['t_wc'][2]))
                if not raw_trail:
                    raw_trail.append(xz)
                elif math.hypot(xz[0] - raw_trail[-1][0], xz[1] - raw_trail[-1][1]) >= TRAIL_MIN:
                    raw_trail.append(xz)
                    if len(raw_trail) > 4000:
                        raw_trail.pop(0)
            else:
                xz = raw_trail[-1] if raw_trail else (0.0, 0.0)

            smt = smooth_trail(raw_trail)
            kf_xz = [(float(kf.t_wc[0]), float(kf.t_wc[2])) for kf in slam.keyframes]

            cam_view   = draw_camera(color_img, last_result, len(slam.keyframes), len(slam.map_points))
            trail_view = draw_trail_canvas(smt, xz, kf_xz, len(raw_trail))
            trail_view = cv2.resize(trail_view, (DEPTH_HEIGHT, DEPTH_HEIGHT))

            display = np.hstack([cam_view, trail_view])
            cv2.imshow("SLAM Lite  |  Camera  |  Trail", display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                slam = RGBDSlamLite(K)
                raw_trail.clear()
                last_result = dict(inlier_px=[], new_px=[], reproj_px=[], n_inliers=0,
                                    is_new_kf=False, ba_ms=0.0)
                print("Reset")
            elif key == ord('s'):
                fname = f"slam_ba_{screenshot_n:03d}.png"
                cv2.imwrite(fname, display)
                print(f"Saved {fname}")
                screenshot_n += 1
            elif key == ord('t'):
                save_trail(raw_trail)

    finally:
        save_trail(raw_trail)
        save_map(slam)
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
