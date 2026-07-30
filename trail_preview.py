"""
Trail Preview

Loads the trail.npy trajectory saved by slam.py (an (N, 2) array of world
x, y positions in metres) and plots it as a static image — start point,
end point, and path — so you can see how the trail was built without
re-running the live SLAM session.

Usage:
  python trail_preview.py [path/to/trail.npy]

Defaults to trail.npy in the current directory. Saves trail_preview.png
next to the input file and opens it in a matplotlib window.
"""

import sys
import numpy as np
import matplotlib.pyplot as plt

DEFAULT_PATH = "trail.npy"


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PATH
    trail = np.load(path)

    if trail.ndim != 2 or trail.shape[1] != 2 or len(trail) == 0:
        print(f"'{path}' does not look like an (N, 2) trail array — shape={trail.shape}")
        return

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(trail[:, 0], trail[:, 1], '-', color='tab:orange', linewidth=1.5, label="trail")
    ax.plot(trail[0, 0], trail[0, 1], 'o', color='tab:green', markersize=8, label="start")
    ax.plot(trail[-1, 0], trail[-1, 1], 'o', color='tab:red', markersize=8, label="end")

    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(f"Trail preview — {len(trail)} points")
    ax.set_aspect('equal')
    ax.grid(True, linewidth=0.3)
    ax.legend()

    out_path = "trail_preview.png"
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"Saved {out_path}")

    plt.show()


if __name__ == "__main__":
    main()
