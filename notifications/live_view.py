r"""Live floor-plan view: where the radar sees you and which zone you're in. For the demo video.

Run from the notifications folder, with radar_logger.py running (LiDAR env has the modules):
    python live_view.py
Close the window to stop. Reads the radar database only; changes nothing.

The room outline comes from room.csv in this folder (optional), in the same floor-grid
coordinates as marks.csv (metres from your grid origin):
    kind,label,points
    wall,,0.0 -0.8|4.1 -0.8|4.1 2.2|0.0 2.2          <- room outline, corners in order
    radar,radar,0.62 1.76                             <- measured radar position
    door,door,4.1 1.2|4.1 2.0                         <- a gap drawn in the wall + label
    window,window,0.8 2.2|2.2 2.2                     <- drawn as a light blue line
    furniture,wardrobe,3.4 1.6|4.1 1.6|4.1 2.2|3.4 2.2
"""
import os
import sqlite3
import time
from collections import deque

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Polygon

from mira import RADAR_DB, ZONES, Radar   # same calibration and zones as MIRA

REFRESH_S = 0.1
TRAIL_S = 5          # how much of your path to draw
MEDIAN_S = 1.0       # target position = median of the detections in the last second
EASE = 0.25          # each refresh the dot moves this share of the way to the target (glides, no jumps)
DEADBAND_M = 0.06    # ignore target changes smaller than this (radar noise is ~10 cm)
HOLD_S = 3           # keep showing the last position this long when the radar briefly drops you
ZONE_S = 3           # current zone = most common zone over the last 3 s
ROOM_FILE = "room.csv"
ZONE_COLORS = {"desk": "#257de0", "prayer": "#00b894", "kitchen": "#f47230", "mirror": "#ee7fac",
               "bed": "#f2a600", "room": "#9aa0a6"}


def pts(s):
    return np.array([[float(v) for v in p.split()] for p in s.split("|")])


def main():
    P, polys_zone = Radar._calibration()
    zones = pd.read_csv(ZONES)
    sensor = np.array([0, 0, 1]) @ P              # the radar itself, on the floor plan

    fig, ax = plt.subplots(figsize=(12, 6.2))
    fig.subplots_adjust(left=0.03, right=0.97, top=0.88, bottom=0.04)
    extent = [sensor[None, :]]

    # room outline, doors, windows, furniture
    if os.path.exists(ROOM_FILE):
        room = pd.read_csv(ROOM_FILE).fillna("")
        for _, r in room.iterrows():
            p = pts(r.points)
            extent.append(p)
            if r.kind == "wall":
                ax.add_patch(Polygon(p, closed=True, fc="#fbfaf7", ec="#333333", lw=3, zorder=0))
            elif r.kind == "door":
                ax.plot(*p.T, color="white", lw=5, zorder=1, solid_capstyle="butt")
                ax.plot(*p.T, color="#333333", lw=1, ls=":", zorder=1)
                ax.text(*p.mean(axis=0), r.label or "door", fontsize=8, color="#666666", ha="center", va="center")
            elif r.kind == "window":
                ax.plot(*p.T, color="#8ecae6", lw=5, zorder=1, solid_capstyle="butt")
            elif r.kind == "radar":
                sensor = p[0]                     # measured position beats the calibration estimate
            elif r.kind == "furniture":
                ax.add_patch(Polygon(p, closed=True, fc="#e9e6df", ec="#bdb8ad", lw=1, zorder=0.5))
                ax.text(*p.mean(axis=0), r.label, fontsize=8, color="#888888", ha="center", va="center")

    patches = {}
    for _, z in zones.iterrows():
        p = pts(z.corners)
        extent.append(p)
        c = ZONE_COLORS.get(z.zone, "#9aa0a6")
        patches[z.zone] = ax.add_patch(Polygon(p, closed=True, fc=c, ec=c, alpha=0.12, lw=1.5, zorder=2))
        ax.text(*p.mean(axis=0), z.zone, ha="center", va="center", fontsize=10, color=c,
                fontweight="bold", zorder=3)
    ax.plot(*sensor, marker="^", color="#333333", ms=12, zorder=5)
    ax.annotate("radar", sensor, xytext=(7, -12), textcoords="offset points", fontsize=9)
    allp = np.vstack(extent)
    lo, hi = allp.min(axis=0) - 0.2, allp.max(axis=0) + 0.2
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])
    ax.set_aspect("equal")
    ax.axis("off")
    trail, = ax.plot([], [], color="#257de0", lw=2, alpha=0.35, zorder=6)
    dot = ax.scatter([], [], s=320, color="#257de0", edgecolor="white", lw=2.5, zorder=7)
    head = fig.text(0.04, 0.93, "", fontsize=18, fontweight="bold")
    sub = fig.text(0.97, 0.93, "", fontsize=12, ha="right", color="#666666")

    db = sqlite3.connect(f"file:{RADAR_DB}?mode=ro", uri=True)
    last_rowid = max(0, (db.execute("SELECT MAX(rowid) FROM radar").fetchone()[0] or 0) - 100)
    seen = deque(maxlen=int(TRAIL_S * 12))       # (time, x, y) of detections only
    path = deque(maxlen=int(TRAIL_S / REFRESH_S))   # smoothed dot positions, for the trail
    pos, target = None, None
    current, since = None, time.time()

    plt.show(block=False)
    while plt.fignum_exists(fig.number):
        for rowid, t, x, y in db.execute("SELECT rowid, pc_time, x1, y1 FROM radar WHERE rowid > ? ORDER BY rowid",
                                         (last_rowid,)).fetchall():
            last_rowid = rowid
            if x is not None:
                xy = np.array([x, y, 1000.0]) / 1000 @ P
                seen.append((t, xy[0], xy[1]))
        now = time.time()
        recent = [s for s in seen if now - s[0] <= TRAIL_S]
        if recent and now - recent[-1][0] <= HOLD_S:
            last = [s for s in recent if recent[-1][0] - s[0] <= MEDIAN_S]
            new = np.array([np.median([s[1] for s in last]), np.median([s[2] for s in last])])
            if target is None or np.hypot(*(new - target)) > DEADBAND_M:
                target = new
            pos = target.copy() if pos is None else pos + EASE * (target - pos)
            path.append(pos.copy())
            trail.set_data([q[0] for q in path], [q[1] for q in path])
            dot.set_offsets([pos])
            dot.set_alpha(1.0 if now - recent[-1][0] < 1.5 else 0.5)   # fades while held
            zs = [next((n for n, path in polys_zone if path.contains_point((s[1], s[2]))), "room")
                  for s in recent if now - s[0] <= ZONE_S]
            zone = max(set(zs), key=zs.count) if zs else current
        else:
            trail.set_data([], []); dot.set_offsets(np.empty((0, 2)))
            pos, target = None, None
            path.clear()
            zone = None
        if zone != current:
            current, since = zone, now
        for name, patch in patches.items():
            patch.set_alpha(0.45 if name == zone else 0.12)
        head.set_text(f"In: {zone}" if zone else "No one in view")
        head.set_color(ZONE_COLORS.get(zone, "#333333"))
        sub.set_text(time.strftime("%H:%M:%S"))
        fig.canvas.draw_idle()
        plt.pause(REFRESH_S)
    db.close()


if __name__ == "__main__":
    main()