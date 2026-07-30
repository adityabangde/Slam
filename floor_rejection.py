"""
Floor Rejection — Window Delta (V6)
Intel RealSense D435

Single panel. No comparison, no RANSAC, no IMU — same simple depth-only
method used inside slam.py's floor rejection step.

Algorithm:
  1. Slide WINDOW_SIZE-tall windows down each column, average depth per window
  2. delta = avg(window above) - avg(window below)
     Floor: depth increases going up  → delta > eps → ignore
     Wall:  depth stays flat going up → delta <= eps → obstacle
     eps scales with depth (further = noisier, needs more tolerance)
  3. Morphological opening kills small isolated noise blobs
  4. Connected-component area filter drops any surviving small blobs
  5. Combine with a close-range proximity mask, dilate for safety margin

Controls:
  Q → quit   S → screenshot   D → depth overlay
  [ / ] → decrease/increase MIN_BLOB_AREA by 50px
"""

import cv2
import numpy as np
import pyrealsense2 as rs

# ─────────────────────────────────────────────
# CAMERA CONFIG
# ─────────────────────────────────────────────
DEPTH_WIDTH  = 640
DEPTH_HEIGHT = 480
FPS          = 30

# ─────────────────────────────────────────────
# WINDOW DELTA PARAMS
# ─────────────────────────────────────────────
WINDOW_SIZE        = 8
STEP_SIZE          = 2
MAX_DISTANCE       = 4.0
DELTA_K            = 0.002
DELTA_MIN          = 0.005
DELTA_MAX          = 0.05
MIN_VALID_PX       = 4
OPEN_KERNEL_SIZE   = 9
MIN_BLOB_AREA      = 300    # tune with [ / ]
DILATION_SIZE      = 15
PROXIMITY_DISTANCE = 1.0

_open_kernel = np.ones((OPEN_KERNEL_SIZE, OPEN_KERNEL_SIZE), np.uint8)


# ─────────────────────────────────────────────
# CLASSIFY
# ─────────────────────────────────────────────
def classify_window_delta(depth_data):
    h, w = depth_data.shape
    mask         = np.zeros((h, w), dtype=np.uint8)
    invalid_mask = (depth_data > MAX_DISTANCE) | (depth_data == 0)

    x_coords      = np.arange(0, w, STEP_SIZE)
    window_starts = np.arange(h - WINDOW_SIZE, -1, -WINDOW_SIZE)

    if len(x_coords) == 0 or len(window_starts) < 2:
        return mask

    depth_subset     = depth_data[:, x_coords]
    invalid_subset   = invalid_mask[:, x_coords]
    entirely_invalid = np.all(invalid_subset, axis=0)

    num_windows = len(window_starts)
    num_cols    = len(x_coords)

    win_avg = np.full((num_windows, num_cols), np.nan, dtype=np.float32)

    for i, ws in enumerate(window_starts):
        we = ws + WINDOW_SIZE
        wd = depth_subset[ws:we, :]
        wi = invalid_subset[ws:we, :]

        valid_count = (~wi).sum(axis=0)
        depth_sum   = np.where(~wi, wd, 0).sum(axis=0)

        has_enough  = valid_count >= MIN_VALID_PX
        win_avg[i, has_enough] = depth_sum[has_enough] / valid_count[has_enough]

    for i in range(num_windows - 1):
        ws_below = window_starts[i]
        we_below = ws_below + WINDOW_SIZE

        avg_below = win_avg[i, :]
        avg_above = win_avg[i + 1, :]

        both_valid = ~np.isnan(avg_below) & ~np.isnan(avg_above) & ~entirely_invalid
        if not np.any(both_valid):
            continue

        mean_depth  = (avg_below + avg_above) / 2.0
        eps         = np.clip(DELTA_K * mean_depth ** 2, DELTA_MIN, DELTA_MAX)
        delta       = avg_above - avg_below
        is_obstacle = both_valid & (delta <= eps)

        for x in x_coords[is_obstacle]:
            mask[ws_below:we_below, x] = 255
            if x + 1 < w:
                mask[ws_below:we_below, x + 1] = 255

    return mask


# ─────────────────────────────────────────────
# POST-PROCESSING
# ─────────────────────────────────────────────
def morph_open(mask):
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, _open_kernel)

def area_filter(mask):
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    clean = np.zeros_like(mask)
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] >= MIN_BLOB_AREA:
            clean[labels == lbl] = 255
    return clean

def proximity_mask(depth_data):
    m = np.zeros(depth_data.shape, dtype=np.uint8)
    m[(depth_data > 0) & (depth_data < PROXIMITY_DISTANCE)] = 255
    return m

def combine(vertical, prox):
    combined = cv2.bitwise_or(vertical, prox)
    kernel   = np.ones((DILATION_SIZE, DILATION_SIZE), np.uint8)
    return cv2.dilate(combined, kernel, iterations=1)


# ─────────────────────────────────────────────
# DISPLAY
# ─────────────────────────────────────────────
def overlay(color_frame, mask, alpha=0.4):
    out = color_frame.copy()
    out[mask == 255] = (0, 255, 0)
    return cv2.addWeighted(out, alpha, color_frame, 1 - alpha, 0)

def draw_hud(frame, mask, timing_ms):
    cov = 100.0 * np.count_nonzero(mask) / mask.size
    cv2.putText(frame, "Window-delta floor rejection (V6)",
                (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, f"Cover: {cov:.1f}%   Time: {timing_ms:.1f}ms",
                (8, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    cv2.putText(frame, f"blob_area>={MIN_BLOB_AREA}px   window={WINDOW_SIZE}   step={STEP_SIZE}",
                (8, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

def colorize(d):
    norm = np.clip(d / MAX_DISTANCE, 0, 1)
    return cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    global MIN_BLOB_AREA

    pipeline = rs.pipeline()
    config   = rs.config()
    config.enable_stream(rs.stream.depth, DEPTH_WIDTH, DEPTH_HEIGHT, rs.format.z16,  FPS)
    config.enable_stream(rs.stream.color, DEPTH_WIDTH, DEPTH_HEIGHT, rs.format.bgr8, FPS)
    pipeline.start(config)

    align      = rs.align(rs.stream.color)
    decimation = rs.decimation_filter()
    spatial    = rs.spatial_filter()
    temporal   = rs.temporal_filter()
    hole_fill  = rs.hole_filling_filter()
    depth2disp = rs.disparity_transform(True)
    disp2depth = rs.disparity_transform(False)

    show_depth       = False
    screenshot_count = 0

    print("Floor Rejection — Window Delta (V6)  |  Q=quit  S=screenshot  D=depth overlay")
    print(f"  MIN_BLOB_AREA={MIN_BLOB_AREA}px   [ = -50px   ] = +50px")

    try:
        while True:
            frames      = pipeline.wait_for_frames()
            aligned     = align.process(frames)
            depth_frame = aligned.get_depth_frame()
            color_frame = aligned.get_color_frame()
            if not depth_frame or not color_frame:
                continue

            depth_frame = depth2disp.process(depth_frame)
            depth_frame = decimation.process(depth_frame)
            depth_frame = spatial.process(depth_frame)
            depth_frame = temporal.process(depth_frame)
            depth_frame = disp2depth.process(depth_frame)
            depth_frame = hole_fill.process(depth_frame)

            depth_raw = np.asanyarray(depth_frame.get_data())
            depth_m   = depth_raw.astype(np.float32) * 0.001
            color_img = np.asanyarray(color_frame.get_data())

            if depth_m.shape[:2] != (DEPTH_HEIGHT, DEPTH_WIDTH):
                depth_m = cv2.resize(depth_m, (DEPTH_WIDTH, DEPTH_HEIGHT),
                                     interpolation=cv2.INTER_NEAREST)

            prox = proximity_mask(depth_m)

            t0    = cv2.getTickCount()
            raw   = classify_window_delta(depth_m)
            clean = area_filter(morph_open(raw))
            final = combine(clean, prox)
            t_ms  = (cv2.getTickCount() - t0) / cv2.getTickFrequency() * 1000

            base    = colorize(depth_m) if show_depth else color_img
            display = overlay(base, final)
            draw_hud(display, final, t_ms)

            cv2.imshow("Floor Rejection — Window Delta (V6)", display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('d'):
                show_depth = not show_depth
                print(f"Depth overlay: {'ON' if show_depth else 'OFF'}")
            elif key == ord('s'):
                fname = f"screenshot_{screenshot_count:03d}.png"
                cv2.imwrite(fname, display)
                print(f"Saved {fname}")
                screenshot_count += 1
            elif key == ord(']'):
                MIN_BLOB_AREA = min(MIN_BLOB_AREA + 50, 2000)
                print(f"MIN_BLOB_AREA = {MIN_BLOB_AREA}px")
            elif key == ord('['):
                MIN_BLOB_AREA = max(MIN_BLOB_AREA - 50, 0)
                print(f"MIN_BLOB_AREA = {MIN_BLOB_AREA}px")

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
