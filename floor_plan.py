r"""Floor plan for the report: room, furniture, zones, sensors and the radar's field of view.

Run from the main folder:
    python floor_plan.py
Reads notifications\room.csv (walls, doors, windows, furniture, sensors) and the E1 session's
zones_home.csv. Saves overview\floor_plan.png and overview\floor_plan.pdf (vector, for the report).
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Polygon
from matplotlib.path import Path

ROOM = r"notifications\room.csv"
ZONES = "zones_home.csv"     # zones for daily use (E1 used its own copy in the session folder)
OUT = "overview"
RADAR_FOV_DEG = 120      # LD2450: +/-60 degrees azimuth
RADAR_RANGE_M = 6.0      # LD2450 maximum detection range
ZONE_COLORS = {"desk": "#257de0", "prayer": "#00b894", "kitchen": "#f47230", "mirror": "#ee7fac",
               "bed": "#f2a600"}


def pts(s):
    return np.array([[float(v) for v in p.split()] for p in s.split("|")])


def visible(origin, a0, a1, rmax, walls):
    """What a sensor can actually see: cast a ray every 0.5 degrees until it hits a wall,
    so corners of the room hide what is behind them (furniture is lower than the sensors)."""
    room = Path(walls)
    o = origin + 0.0                               # start just inside, sensors sit on a wall
    out = [o]
    for a in np.arange(a0, a1 + 0.01, 0.5):
        d = np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
        r, last = 0.03, None
        while r <= rmax:
            q = o + d * r
            if room.contains_point(q, radius=-0.005):
                last = q
            elif last is not None:
                break
            r += 0.01
        out.append(last if last is not None else o)
    return np.array(out)


def main():
    os.makedirs(OUT, exist_ok=True)
    room = pd.read_csv(ROOM).fillna("")
    zones = pd.read_csv(ZONES)
    wall = pts(room[room.kind == "wall"].points.iloc[0])
    lo, hi = wall.min(axis=0), wall.max(axis=0)

    fig, ax = plt.subplots(figsize=(10, 5.2))
    room_patch = Polygon(wall, closed=True, fc="#fbfaf7", ec="none", zorder=0)
    ax.add_patch(room_patch)

    # radar field of view, clipped to the room
    for _, r in room[room.kind.isin(["radar", "lidar"])].iterrows():
        p = pts(r.points)[0]
        if r.kind == "radar":
            view = room[room.kind == "radar_view"]           # optional: the part worth shading
            area = pts(view.points.iloc[0]) if len(view) else wall
            v = visible(p, 270 - RADAR_FOV_DEG / 2, 270 + RADAR_FOV_DEG / 2, RADAR_RANGE_M, area)
            ax.add_patch(Polygon(v, closed=True, fc="#f47230", alpha=0.08, ec="none", zorder=1))
    for _, z in zones.iterrows():
        p = pts(z.corners)
        c = ZONE_COLORS.get(z.zone, "#9aa0a6")
        zp = ax.add_patch(Polygon(p, closed=True, fc=c, ec=c, alpha=0.22, lw=1.5, zorder=2))
        zp.set_clip_path(room_patch)                  # zones drawn in grid coordinates may poke past a wall
        ax.text(*p.mean(axis=0), z.zone, ha="center", va="center", fontsize=10, color=c, fontweight="bold", zorder=4)

    for _, r in room[room.kind.isin(["door", "window", "furniture"])].iterrows():
        p = pts(r.points)
        if r.kind == "door":
            ax.plot(*p.T, color="#fbfaf7", lw=6, zorder=6, solid_capstyle="butt")
            vertical = p[0][0] == p[1][0]
            ax.annotate(r.label or "door", p.mean(axis=0), xytext=(-8, 0) if vertical else (0, 8),
                        textcoords="offset points", fontsize=8, color="#666666", zorder=7,
                        ha="right" if vertical else "center", va="center" if vertical else "bottom",
                        rotation=0)
        elif r.kind == "window":
            ax.plot(*p.T, color="#8ecae6", lw=6, zorder=6, solid_capstyle="butt")
            ax.annotate(r.label, p.mean(axis=0), xytext=(8, 0), textcoords="offset points", fontsize=8,
                        color="#5a9bb8", va="center", rotation=90)
        else:
            ax.add_patch(Polygon(p, closed=True, fc="#e9e6df", ec="#bdb8ad", lw=1, zorder=1.5))
            ax.text(*p.mean(axis=0), r.label, fontsize=7.5, color="#888888", ha="center", va="center", zorder=4)

    ax.add_patch(Polygon(wall, closed=True, fc="none", ec="#222222", lw=3, zorder=5))
    for _, r in room[room.kind.isin(["radar", "lidar"])].iterrows():
        p = pts(r.points)[0]
        ax.plot(*p, marker="s", color="#f47230" if r.kind == "radar" else "#257de0", ms=10, mec="white",
                mew=1.5, zorder=8)
        ax.annotate(f"{r.label or r.kind} (1.35 m up)" if r.kind == "radar" else (r.label or r.kind), p,
                    xytext=(0, 10) if r.kind == "radar" else (-8, 10), textcoords="offset points",
                    ha="center" if r.kind == "radar" else "right", fontsize=8.5, zorder=8,
                    color="#f47230" if r.kind == "radar" else "#257de0")

    # overall dimensions
    def dim(a, b, text, off):
        a, b = np.array(a), np.array(b)
        ax.annotate("", b + off, a + off, arrowprops=dict(arrowstyle="<->", color="#555555", lw=0.8))
        mid = (a + b) / 2 + off
        ax.text(*mid, text, ha="center", va="center", fontsize=8, color="#555555",
                bbox=dict(fc="white", ec="none", pad=1), rotation=90 if a[0] == b[0] else 0)
    dim((lo[0], lo[1]), (hi[0], lo[1]), f"{hi[0] - lo[0]:.2f} m", np.array([0, -0.28]))
    dim((hi[0], lo[1]), (hi[0], hi[1]), f"{hi[1] - lo[1]:.2f} m", np.array([0.3, 0]))

    ax.set_xlim(lo[0] - 0.3, hi[0] + 0.6)
    ax.set_ylim(lo[1] - 0.5, hi[1] + 0.35)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "floor_plan.png"), dpi=250)
    fig.savefig(os.path.join(OUT, "floor_plan.pdf"))
    print(f"Saved {OUT}/floor_plan.png and .pdf")


if __name__ == "__main__":
    main()