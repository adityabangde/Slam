"""
RGB-D Trail Tracker v3
Intel RealSense D435 — no IMU, head/handheld mount

Two-track odometry pipeline:
  Track A — ORB descriptor matching on RGB → PnP RANSAC → T_rgb
  Track B — Lucas-Kanade optical flow on depth edges → PnP RANSAC → T_depth
  Final   — weighted average of T_rgb and T_depth
             (weight = inlier count, so the better one dominates)

Why depth features help:
  RGB-only ORB fails in low-light, plain walls, or fast motion. The depth
  image has strong edges wherever object boundaries are, independent of
  lighting or colour texture. Tracking those edges with optical flow gives
  a second motion estimate that is fused with the RGB-ORB PnP estimate.

Drift guards:
  - Dead zone  (< 2 cm AND < 1.5 deg → hold pose)
  - Rotation guard  (> 18 deg → cap translation at 3 cm)
  - Smoothed display trail (Gaussian window = 9)

Trail (world x, z positions) is saved to trail.npy on quit — preview it
with trail_preview.py.

By default replays the recorded 2026-04-23_15-58-17.bag (BAG_PATH below)
instead of a live camera — set BAG_PATH = None to use a connected D435.

Display:
  LEFT  = RGB with optical-flow depth tracks (cyan) + ORB matches (green)
  RIGHT = smoothed top-down trail (auto-scaled, 1 m grid)

Controls:
  Q → quit (also saves trail.npy)   T → save trail.npy without quitting
  R → reset   S → screenshot
"""

import os
import cv2
import numpy as np
import pyrealsense2 as rs
import math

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
# TRAIL EXPORT
# ─────────────────────────────────────────────────────
TRAIL_NPY_PATH = "trail.npy"

# ─────────────────────────────────────────────────────
# ORB (Track A)
# ─────────────────────────────────────────────────────
NUM_ORB      = 2000
RATIO_TEST   = 0.70
MIN_PNP      = 10
MAX_D        = 4.0
MIN_D        = 0.20

orb     = cv2.ORB_create(NUM_ORB, scaleFactor=1.2, nlevels=8,
                          edgeThreshold=15, fastThreshold=10)
matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

prev_gray  = None
prev_kp    = None
prev_desc  = None
prev_depth = None           # shared by both tracks

# ─────────────────────────────────────────────────────
# OPTICAL FLOW on depth edges (Track B)
# ─────────────────────────────────────────────────────
MAX_FLOW_PTS  = 300         # corners to track on depth edge image
LK_PARAMS = dict(winSize=(15, 15), maxLevel=3,
                 criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                           20, 0.01))
FEATURE_PARAMS = dict(maxCorners=MAX_FLOW_PTS, qualityLevel=0.01,
                      minDistance=8, blockSize=5)

prev_depth_gray = None      # normalised depth image for LK
prev_flow_pts   = None      # (N,1,2) float32 tracked corners

# ─────────────────────────────────────────────────────
# DRIFT GUARDS
# ─────────────────────────────────────────────────────
DEAD_T      = 0.020         # 2 cm
DEAD_R      = 1.5           # degrees
ROT_GUARD   = 18.0          # degrees — above this, cap translation
ROT_CAP     = 0.030         # 3 cm cap

SMOOTH_WIN  = 9

# ─────────────────────────────────────────────────────
# DEPTH IMAGE HELPERS
# ─────────────────────────────────────────────────────
def depth_to_gray(depth_m):
    """Normalise depth to uint8 for optical flow / feature detection."""
    valid = depth_m > 0
    if not np.any(valid):
        return np.zeros((DEPTH_HEIGHT, DEPTH_WIDTH), dtype=np.uint8)
    d = np.clip(depth_m, 0, MAX_D)
    norm = (d / MAX_D * 255).astype(np.uint8)
    norm[~valid] = 0
    return norm


def depth_edge_image(depth_gray):
    """Canny edges on the depth image — where objects start/end."""
    blur = cv2.GaussianBlur(depth_gray, (5, 5), 0)
    return cv2.Canny(blur, 20, 60)


def backproject(u, v, depth_m, fx, fy, cx, cy):
    """Pixel (u,v) → 3-D point in camera frame. Returns None if invalid."""
    u, v = int(round(u)), int(round(v))
    if not (0 <= u < DEPTH_WIDTH and 0 <= v < DEPTH_HEIGHT):
        return None
    z = float(depth_m[v, u])
    if z < MIN_D or z > MAX_D:
        return None
    return np.array([(u - cx) * z / fx,
                     (v - cy) * z / fy,
                     z], dtype=np.float64)


# ─────────────────────────────────────────────────────
# SHARED: build 3-D point array from keypoints + depth
# ─────────────────────────────────────────────────────
def kps_to_3d(kps, depth_m, fx, fy, cx, cy):
    pts3d = np.zeros((len(kps), 3), dtype=np.float64)
    valid = np.zeros(len(kps), dtype=bool)
    for i, kp in enumerate(kps):
        pt = backproject(kp.pt[0], kp.pt[1], depth_m, fx, fy, cx, cy)
        if pt is not None:
            pts3d[i] = pt
            valid[i] = True
    return pts3d, valid


# ─────────────────────────────────────────────────────
# SHARED: run PnP RANSAC, apply drift guards
# Returns 4×4 T or None
# ─────────────────────────────────────────────────────
def run_pnp(obj_pts, img_pts, K):
    if len(obj_pts) < MIN_PNP:
        return None, 0

    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        np.array(obj_pts, dtype=np.float64),
        np.array(img_pts, dtype=np.float64),
        K, None,
        iterationsCount=150,
        reprojectionError=4.0,
        confidence=0.99,
        flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not ok or inliers is None or len(inliers) < MIN_PNP // 2:
        return None, 0

    R, _ = cv2.Rodrigues(rvec)
    t    = tvec.ravel()

    angle = math.degrees(math.acos(
        max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0))))
    t_norm = np.linalg.norm(t)

    # Dead zone
    if t_norm < DEAD_T and angle < DEAD_R:
        return None, 0

    # Rotation guard — heading update fine, cap spurious lateral translation
    if angle > ROT_GUARD and t_norm > ROT_CAP:
        t = t / t_norm * ROT_CAP

    # Global sanity
    if t_norm > 1.0 or angle > 45.0:
        return None, 0

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3,  3] = t
    return T, len(inliers)


# ─────────────────────────────────────────────────────
# TRACK A — ORB on RGB
# ─────────────────────────────────────────────────────
def track_orb(gray, depth_m, fx, fy, cx, cy, K):
    global prev_gray, prev_kp, prev_desc, prev_depth

    kp, desc = orb.detectAndCompute(gray, None)

    if prev_desc is None or desc is None or len(kp) < MIN_PNP:
        prev_gray, prev_kp, prev_desc, prev_depth = gray, kp, desc, depth_m
        return None, 0, []

    try:
        raw = matcher.knnMatch(prev_desc, desc, k=2)
    except cv2.error:
        prev_gray, prev_kp, prev_desc, prev_depth = gray, kp, desc, depth_m
        return None, 0, []

    good = [m for pair in raw if len(pair) == 2
            for m, n in [pair] if m.distance < RATIO_TEST * n.distance]

    prev_3d, prev_valid = kps_to_3d(prev_kp, prev_depth, fx, fy, cx, cy)

    obj_pts, img_pts, draw_pairs = [], [], []
    for m in good:
        if not prev_valid[m.queryIdx]:
            continue
        obj_pts.append(prev_3d[m.queryIdx])
        img_pts.append(kp[m.trainIdx].pt)
        draw_pairs.append((prev_kp[m.queryIdx].pt, kp[m.trainIdx].pt))

    prev_gray, prev_kp, prev_desc, prev_depth = gray, kp, desc, depth_m

    T, n_in = run_pnp(obj_pts, img_pts, K)
    return T, n_in, draw_pairs


# ─────────────────────────────────────────────────────
# TRACK B — LK optical flow on depth edge image
# ─────────────────────────────────────────────────────
def track_depth_flow(depth_m, fx, fy, cx, cy, K):
    global prev_depth_gray, prev_flow_pts, prev_depth

    d_gray = depth_to_gray(depth_m)
    edges  = depth_edge_image(d_gray)

    # Detect new corners on depth edges if we have few/none
    if prev_flow_pts is None or len(prev_flow_pts) < 20:
        # Detect on edges — mask to edge pixels so Shi-Tomasi finds corners there
        pts = cv2.goodFeaturesToTrack(d_gray, mask=edges, **FEATURE_PARAMS)
        prev_depth_gray = d_gray
        prev_flow_pts   = pts
        # prev_depth is shared and already set by Track A
        return None, 0, []

    if prev_depth_gray is None:
        prev_depth_gray = d_gray
        return None, 0, []

    # Track with LK
    curr_pts, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_depth_gray, d_gray, prev_flow_pts, None, **LK_PARAMS)

    if curr_pts is None or status is None:
        prev_depth_gray = d_gray
        prev_flow_pts   = None
        return None, 0, []

    good_prev = prev_flow_pts[status.ravel() == 1]
    good_curr = curr_pts[status.ravel() == 1]

    # Build PnP pairs: 3D from prev depth, 2D in curr frame
    # prev_depth is the depth from the PREVIOUS frame (updated by Track A)
    obj_pts, img_pts, flow_draw = [], [], []
    for (pu, pv), (cu, cv_) in zip(good_prev.reshape(-1, 2),
                                    good_curr.reshape(-1, 2)):
        pt3d = backproject(pu, pv, prev_depth, fx, fy, cx, cy)
        if pt3d is None:
            continue
        obj_pts.append(pt3d)
        img_pts.append((float(cu), float(cv_)))
        flow_draw.append(((float(pu), float(pv)), (float(cu), float(cv_))))

    # Refresh corners periodically (keep tracking live points + new ones)
    new_pts = cv2.goodFeaturesToTrack(d_gray, mask=edges, **FEATURE_PARAMS)
    if new_pts is not None and len(good_curr) < MAX_FLOW_PTS // 2:
        combined = np.vstack([good_curr.reshape(-1, 1, 2), new_pts])
        prev_flow_pts = combined[:MAX_FLOW_PTS]
    else:
        prev_flow_pts = good_curr.reshape(-1, 1, 2)

    prev_depth_gray = d_gray

    T, n_in = run_pnp(obj_pts, img_pts, K)
    return T, n_in, flow_draw


# ─────────────────────────────────────────────────────
# FUSE two SE3 estimates by inlier-weighted average
# ─────────────────────────────────────────────────────
def fuse_transforms(T_a, n_a, T_b, n_b):
    """
    Weighted average of two 4×4 SE3 transforms.
    Weight = inlier count. Falls back to whichever one worked.
    """
    if T_a is None and T_b is None:
        return None
    if T_a is None:
        return T_b
    if T_b is None:
        return T_a

    total = n_a + n_b
    if total == 0:
        return T_a

    w_a = n_a / total
    w_b = n_b / total

    # Translation: direct weighted average
    t = w_a * T_a[:3, 3] + w_b * T_b[:3, 3]

    # Rotation: weighted average via SLERP-like approach
    # (for small angles this is fine; full SLERP needs quaternions)
    R_avg = w_a * T_a[:3, :3] + w_b * T_b[:3, :3]
    # Re-orthogonalise via SVD
    U, _, Vt = np.linalg.svd(R_avg)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3,  3] = t
    return T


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
# DRAW CAMERA VIEW
# ─────────────────────────────────────────────────────
def draw_camera(color_img, orb_pairs, flow_pairs, n_orb, n_flow, angle_deg, t_cm):
    out = color_img.copy()

    # ORB matches — green lines
    for pt1, pt2 in orb_pairs[:50]:
        cv2.line(out, (int(pt1[0]), int(pt1[1])),
                      (int(pt2[0]), int(pt2[1])), (0, 200, 0), 1)
        cv2.circle(out, (int(pt2[0]), int(pt2[1])), 2, (0, 255, 100), -1)

    # Depth flow tracks — cyan lines
    for pt1, pt2 in flow_pairs[:80]:
        cv2.line(out, (int(pt1[0]), int(pt1[1])),
                      (int(pt2[0]), int(pt2[1])), (255, 200, 0), 1)
        cv2.circle(out, (int(pt2[0]), int(pt2[1])), 2, (0, 220, 255), -1)

    cv2.putText(out, f"ORB in={n_orb}  DepthFlow in={n_flow}",
                (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1)
    cv2.putText(out, f"rot={angle_deg:.1f}deg  t={t_cm:.1f}cm",
                (8, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 220, 220), 1)
    cv2.putText(out, "green=ORB  cyan=depth-flow",
                (8, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (180, 180, 100), 1)
    return out


# ─────────────────────────────────────────────────────
# DRAW TRAIL CANVAS
# ─────────────────────────────────────────────────────
CANVAS = 520
PAD    = 44

def draw_trail_canvas(smooth, current_xz, raw_len):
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
        return (max(0, min(CANVAS - 1, c)),
                max(0, min(CANVAS - 1, r)))

    # 1 m grid
    for gi in range(-20, 21):
        xg = round(cx_w) + gi
        zg = round(cz_w) + gi
        cv2.line(img, px(xg, cz_w - span_z - 1), px(xg, cz_w + span_z + 1),
                 (38, 38, 38), 1)
        cv2.line(img, px(cx_w - span_x - 1, zg), px(cx_w + span_x + 1, zg),
                 (38, 38, 38), 1)

    # Start marker
    if smooth:
        sp = px(smooth[0][0], smooth[0][1])
        cv2.circle(img, sp, 8, (80, 80, 220), 2)
        cv2.putText(img, "start", (sp[0] + 6, sp[1] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.30, (80, 80, 220), 1)

    # Trail — gradient colour dim→bright
    if len(smooth) >= 2:
        n = len(smooth)
        for i in range(n - 1):
            b = int(80 + 175 * i / max(n - 2, 1))
            cv2.line(img, px(smooth[i][0], smooth[i][1]),
                          px(smooth[i+1][0], smooth[i+1][1]),
                          (b, b, b), 2)

    # Current position
    cp = px(current_xz[0], current_xz[1])
    cv2.circle(img, cp, 8, (0, 255, 255), -1)
    cv2.circle(img, cp, 8, (255, 255, 255), 1)

    cv2.putText(img, "Top-down trail (X-Z)  smoothed",
                (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160, 160, 160), 1)
    cv2.putText(img, f"scale={scale:.0f}px/m  pts={raw_len}",
                (5, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (100, 200, 100), 1)
    cv2.putText(img, f"X={current_xz[0]:.2f}m  Z={current_xz[1]:.2f}m",
                (5, CANVAS - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 220, 220), 1)
    return img


def save_trail(trail):
    """Save trail as an (N, 2) array of world (x, z) metres to TRAIL_NPY_PATH."""
    arr = np.array(trail, dtype=np.float32)
    np.save(TRAIL_NPY_PATH, arr)
    print(f"Saved {TRAIL_NPY_PATH}  ({len(trail)} points)")


# ─────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────
def main():
    global prev_depth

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
    fx, fy = intr.fx, intr.fy
    cx, cy = intr.ppx, intr.ppy
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    print(f"Intrinsics: fx={fx:.1f}  fy={fy:.1f}  cx={cx:.1f}  cy={cy:.1f}")

    align      = rs.align(rs.stream.color)
    spatial    = rs.spatial_filter()
    temporal   = rs.temporal_filter()
    hole_fill  = rs.hole_filling_filter()
    depth2disp = rs.disparity_transform(True)
    disp2depth = rs.disparity_transform(False)

    pose_mat  = np.eye(4, dtype=np.float64)
    raw_trail = []
    TRAIL_MIN = 0.025

    last_angle = 0.0
    last_t_cm  = 0.0
    last_orb_pairs  = []
    last_flow_pairs = []
    last_n_orb  = 0
    last_n_flow = 0
    screenshot_n = 0

    print("Trail Tracker v3  |  Q=quit(+save trail)  T=save trail  R=reset  S=screenshot")
    print("green=ORB features   cyan=depth-edge flow")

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

            # Depth pre-processing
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

            # ── Track A: ORB on RGB ───────────────────────────────────────────
            T_orb, n_orb, orb_pairs = track_orb(gray, depth_m, fx, fy, cx, cy, K)

            # ── Track B: LK on depth edges ────────────────────────────────────
            # NOTE: prev_depth used here is the one saved by track_orb above
            T_flow, n_flow, flow_pairs = track_depth_flow(depth_m, fx, fy, cx, cy, K)

            # ── Fuse ─────────────────────────────────────────────────────────
            T_fused = fuse_transforms(T_orb, n_orb, T_flow, n_flow)

            if T_fused is not None:
                R_f = T_fused[:3, :3]
                t_f = T_fused[:3,  3]
                angle = math.degrees(math.acos(
                    max(-1.0, min(1.0, (np.trace(R_f) - 1.0) / 2.0))))
                last_angle     = angle
                last_t_cm      = np.linalg.norm(t_f) * 100
                last_orb_pairs  = orb_pairs
                last_flow_pairs = flow_pairs
                last_n_orb     = n_orb
                last_n_flow    = n_flow
                pose_mat = T_fused @ pose_mat
            elif orb_pairs:
                last_orb_pairs = orb_pairs
            if flow_pairs:
                last_flow_pairs = flow_pairs

            # World position
            world_pos = -(pose_mat[:3, :3].T @ pose_mat[:3, 3])
            xz = (float(world_pos[0]), float(world_pos[2]))

            if not raw_trail:
                raw_trail.append(xz)
            elif math.hypot(xz[0] - raw_trail[-1][0],
                            xz[1] - raw_trail[-1][1]) >= TRAIL_MIN:
                raw_trail.append(xz)
                if len(raw_trail) > 4000:
                    raw_trail.pop(0)

            smt = smooth_trail(raw_trail)

            # ── Draw ─────────────────────────────────────────────────────────
            cam_view   = draw_camera(color_img, last_orb_pairs, last_flow_pairs,
                                     last_n_orb, last_n_flow, last_angle, last_t_cm)
            trail_view = draw_trail_canvas(smt, xz, len(raw_trail))
            trail_view = cv2.resize(trail_view, (DEPTH_HEIGHT, DEPTH_HEIGHT))

            display = np.hstack([cam_view, trail_view])
            cv2.imshow("Trail Tracker v3  |  Camera  |  Trail", display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                pose_mat  = np.eye(4, dtype=np.float64)
                raw_trail.clear()
                last_orb_pairs  = []
                last_flow_pairs = []
                print("Reset")
            elif key == ord('s'):
                fname = f"trail_v3_{screenshot_n:03d}.png"
                cv2.imwrite(fname, display)
                print(f"Saved {fname}")
                screenshot_n += 1
            elif key == ord('t'):
                save_trail(raw_trail)

    finally:
        save_trail(raw_trail)
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
