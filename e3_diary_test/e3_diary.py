r"""E3: does the radar describe your day? Radar log vs your own diary.

For every minute your diary covers, the radar says whether someone is in view, and if so
which zone. That is compared with what the diary says you were doing.

Two kinds of day:
  * before the radar was rotated (ROTATED_AT): the radar's angle was meaningless, only its
    distance was right. Zones are judged by distance from the radar alone, so desk/prayer/
    kitchen/bed can be told apart but mirror shares a distance band with the prayer area.
  * after: full x, y position, calibrated on the E1 session, and your real zone polygons.

Run from the e3_diary_test folder (any Python with pandas + matplotlib):
    python e3_diary.py
Diary: diary.csv, one row per stretch of time:
    date,start,end,location,note
    2026-12-15,10:05,10:24,bathroom,
  date = the day the stretch STARTS; an end earlier than the start runs past midnight.
  location: desk, prayer, kitchen, mirror, bed, room (in the room, no one zone),
            bathroom (out of view), out (not home). Leave gaps you don't know.
Saves to results/:
    e3_minutes.csv      one row per diary minute: diary location, radar seen?, radar zone
    e3_presence.csv     per diary location: how often the radar saw someone
    e3_zones.csv        zone accuracy (minutes where the diary names a zone)
    e3_daily.csv        minutes per zone per day, diary vs radar
    e3_presence.png  e3_zone_confusion.png  e3_daily.png  e3_timeline_<date>.png
    e3_timelines.png    every well-logged day stacked, diary over radar
"""
import os
import sqlite3

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.path import Path

# ---------- settings ----------
RADAR_DB = r"C:\SIoT\SIoT_submission\siot_radar.db"
E1_SESSION = r"..\e1_accuracy_test\e1_data\session_20261213_0051"   # radar calibration (after rotation)
ZONES = r"..\zones_home.csv"         # zones for daily use, redrawn from the measured floor plan
DIARY = "diary.csv"
OUT = "results"
ROTATED_AT = "2026-12-13 00:35"     # radar turned to the right orientation between the two E1 sessions
PRESENT_FRAC = 0.2                  # a minute counts as "seen" if >= 20% of its radar frames have a target
# Before the rotation: zone by distance from the radar (m). Bands set from where the E1 marks sit.
RANGE_BANDS = [(1.05, "desk"), (1.80, "prayer/mirror"), (2.40, "kitchen"), (np.inf, "bed")]
RANGE_TRUTH = {"desk": "desk", "prayer": "prayer/mirror", "mirror": "prayer/mirror",
               "kitchen": "kitchen", "bed": "bed"}
AWAY = {"bathroom", "out"}          # diary locations the radar cannot see
STACK_DAYS = ["2026-12-06", "2026-12-07", "2026-12-08", "2026-12-09", "2026-12-15"]                   # days for the stacked figure; None = every day with 4+ h of diary
STACK_MIN_MINUTES = 240
TIMELINE_DATES = None               # e.g. ["2026-12-08", "2026-12-15"]; None = the best-covered old and new day

COLORS = {"desk": "#257de0", "prayer": "#00b894", "prayer/mirror": "#00b894", "kitchen": "#f47230",
          "mirror": "#ee7fac", "bed": "#f2a600", "room": "#b0b0b0", "not seen": "#ffffff",
          "bathroom": "#e6e6e6", "out": "#e6e6e6", "in view, no zone": "#b0b0b0"}


def load_diary():
    d = pd.read_csv(DIARY, dtype=str).fillna("")
    d["location"] = d.location.str.strip().str.lower()
    s = pd.to_datetime(d.date + " " + d.start)
    e = pd.to_datetime(d.date + " " + d.end)
    e[e <= s] += pd.Timedelta(days=1)
    d["s"], d["e"] = s, e
    bad = set(d.location) - {"desk", "prayer", "kitchen", "mirror", "bed", "room", "bathroom", "out"}
    if bad:
        raise SystemExit(f"!! Unknown diary locations: {bad}")
    d = d.sort_values("s").reset_index(drop=True)
    if (d.s.iloc[1:].to_numpy() < d.e.iloc[:-1].to_numpy()).any():
        print("WARNING: some diary rows overlap - later rows win for the overlapping minutes")
    return d


def xy_calibration():
    """Affine radar (x, y) -> floor plan from the E1 standing marks, plus the zone polygons."""
    labels = pd.read_csv(f"{E1_SESSION}/labels.csv", dtype={"target": str, "posture": str})
    marks = pd.read_csv(f"{E1_SESSION}/marks.csv", dtype={"id": str}).set_index("id")
    zones = pd.read_csv(ZONES)
    polys = [(z.zone, Path(np.array([[float(v) for v in p.split()] for p in z.corners.split("|")])))
             for _, z in zones.iterrows()]
    db = sqlite3.connect(f"file:{RADAR_DB}?mode=ro", uri=True)
    src, dst = [], []
    for _, r in labels[(labels.kind == "static") & (labels.posture == "stand")].iterrows():
        w = pd.read_sql("SELECT x1, y1 FROM radar WHERE pc_time BETWEEN ? AND ? AND x1 IS NOT NULL",
                        db, params=(r.t_start + 1, r.t_end - 1))
        if len(w) >= 10:
            src.append(np.median(w.to_numpy() / 1000, axis=0))
            dst.append(marks.loc[r.target, ["x_m", "y_m"]].to_numpy(float))
    db.close()
    P, *_ = np.linalg.lstsq(np.c_[np.array(src), np.ones(len(src))], np.array(dst), rcond=None)
    return P, polys


def zone_xy(pts, polys):
    out = np.full(len(pts), "in view, no zone", dtype=object)
    for name, path in reversed(polys):          # first listed zone wins where zones overlap
        out[path.contains_points(pts)] = name
    return out


def zone_range(r):
    out = np.empty(len(r), dtype=object)
    lo = 0
    for hi, name in RANGE_BANDS:
        out[(r >= lo) & (r < hi)] = name
        lo = hi
    return out


def minute_table(d, rotated):
    db = sqlite3.connect(f"file:{RADAR_DB}?mode=ro", uri=True)
    t0, t1 = d.s.min(), d.e.max()
    radar = pd.read_sql("SELECT pc_time, x1, y1 FROM radar WHERE pc_time BETWEEN ? AND ?", db,
                        params=(t0.timestamp(), t1.timestamp()))
    db.close()
    radar["minute"] = pd.to_datetime(radar.pc_time, unit="s").dt.floor("min")
    radar["after"] = radar.minute >= rotated
    det = radar.x1.notna()
    radar["zone"] = None
    old = det & ~radar.after
    radar.loc[old, "zone"] = zone_range(np.hypot(radar.x1[old], radar.y1[old]).to_numpy() / 1000)
    new = det & radar.after
    if new.any():
        P, polys = xy_calibration()
        pts = np.c_[radar.loc[new, ["x1", "y1"]].to_numpy() / 1000, np.ones(new.sum())] @ P
        radar.loc[new, "zone"] = zone_xy(pts, polys)
    per_min = radar.groupby("minute").agg(
        frames=("x1", "size"), seen_frac=("x1", lambda s: s.notna().mean()),
        zone=("zone", lambda z: z.dropna().mode().iloc[0] if z.notna().any() else None))

    rows = []
    for _, x in d.iterrows():
        for m in pd.date_range(x.s, x.e - pd.Timedelta(minutes=1), freq="min"):
            rows.append((m, x.location, x.note))
    mins = pd.DataFrame(rows, columns=["minute", "diary", "note"]).drop_duplicates("minute", keep="last")
    mins = mins.join(per_min, on="minute")
    mins = mins[mins.frames.notna()].copy()                  # minutes the logger was running
    mins["mode"] = np.where(mins.minute >= rotated, "x, y position", "distance only")
    mins["seen"] = mins.seen_frac >= PRESENT_FRAC
    mins["radar"] = np.where(mins.seen, mins.zone, "not seen")
    mins["truth"] = [RANGE_TRUTH.get(loc, loc) if mode == "distance only" else loc
                     for loc, mode in zip(mins.diary, mins["mode"])]
    mins["date"] = mins.minute.dt.strftime("%Y-%m-%d")
    return mins


def main():
    os.makedirs(OUT, exist_ok=True)
    d = load_diary()
    rotated = pd.Timestamp(ROTATED_AT)
    mins = minute_table(d, rotated)
    mins.to_csv(f"{OUT}/e3_minutes.csv", index=False)
    print(f"{len(mins)} diary minutes with radar data "
          f"({(mins['mode'] == 'distance only').sum()} before the rotation, "
          f"{(mins['mode'] == 'x, y position').sum()} after)")

    # ---- 1. presence: does the radar see you where you said you were?
    order = ["desk", "prayer", "kitchen", "mirror", "room", "bed", "bathroom", "out"]
    pres = (mins.groupby("diary").agg(minutes=("seen", "size"), seen_pct=("seen", "mean"))
            .reindex([o for o in order if o in set(mins.diary)]))
    pres["seen_pct"] *= 100
    pres.to_csv(f"{OUT}/e3_presence.csv", float_format="%.1f")
    print("\nRadar sees someone (% of diary minutes):\n", pres.round(1).to_string())
    in_view = ~mins.diary.isin(AWAY | {"bed"})
    tp = (mins.seen & in_view).sum(); fn = (~mins.seen & in_view).sum()
    fp = (mins.seen & mins.diary.isin(AWAY)).sum(); tn = (~mins.seen & mins.diary.isin(AWAY)).sum()
    print(f"\nUp and in the room: seen {tp / max(tp + fn, 1):.1%} | away: wrongly seen {fp / max(fp + tn, 1):.1%}")

    fig, ax = plt.subplots(figsize=(7, 3.6))
    y = np.arange(len(pres))
    ax.barh(y, pres.seen_pct, color=[COLORS.get(i, "#b0b0b0") for i in pres.index], height=0.6,
            edgecolor="#999999", linewidth=0.5)
    for yi, (v, n) in enumerate(zip(pres.seen_pct, pres.minutes)):
        ax.text(v + 1.5, yi, f"{v:.0f}%  ({int(n)} min)", va="center", fontsize=9)
    ax.set_yticks(y, pres.index); ax.invert_yaxis(); ax.set_xlim(0, 115)
    ax.set_xlabel("Minutes the radar saw someone (%)")
    ax.set_title("Where the diary says you were vs whether the radar saw you", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(f"{OUT}/e3_presence.png", dpi=200); plt.close(fig)

    # ---- 2. zone accuracy, per mode (minutes where the diary names a zone)
    zrows = []
    fig, axes = plt.subplots(1, mins["mode"].nunique(), figsize=(5.2 * mins["mode"].nunique(), 4.4), squeeze=False)
    for ax, (mode, g) in zip(axes[0], mins.groupby("mode")):
        g = g[~g.diary.isin(AWAY | {"room"})]
        labs = list(dict.fromkeys([t for t in (["desk", "prayer/mirror", "prayer", "mirror", "kitchen", "bed"])
                                   if t in set(g.truth)]))
        cols = labs + [c for c in ["in view, no zone", "not seen"] if c in set(g.radar)] + \
               sorted(set(g.radar) - set(labs) - {"in view, no zone", "not seen"})
        cm = pd.crosstab(g.truth, g.radar).reindex(index=labs, columns=cols, fill_value=0)
        acc_all = (g.truth == g.radar).mean()
        up = g[g.truth != "bed"]
        acc_up = (up.truth == up.radar).mean() if len(up) else np.nan
        seen = up[up.seen]
        acc_seen = (seen.truth == seen.radar).mean() if len(seen) else np.nan
        zrows.append({"mode": mode, "minutes": len(g), "accuracy_all": acc_all,
                      "accuracy_out_of_bed": acc_up, "accuracy_when_seen": acc_seen})
        pct = cm.div(cm.sum(axis=1), axis=0) * 100
        ax.imshow(pct.to_numpy(), cmap="Blues", vmin=0, vmax=100, aspect="auto")
        for i in range(len(labs)):
            for j in range(len(cols)):
                v = pct.iat[i, j]
                if cm.iat[i, j]:
                    ax.text(j, i, f"{v:.0f}%", ha="center", va="center", fontsize=8.5,
                            color="white" if v > 60 else "#333333")
        ax.set_xticks(range(len(cols)), cols, rotation=30, ha="right", fontsize=8.5)
        ax.set_yticks(range(len(labs)), [f"{l} ({cm.loc[l].sum()} min)" for l in labs], fontsize=8.5)
        ax.set_xlabel("Radar says"); ax.set_ylabel("Diary says")
        ax.set_title(f"{mode}: {acc_up:.0%} right out of bed", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{OUT}/e3_zone_confusion.png", dpi=200); plt.close(fig)
    zt = pd.DataFrame(zrows)
    zt.to_csv(f"{OUT}/e3_zones.csv", index=False, float_format="%.3f")
    print("\nZone accuracy:\n", zt.round(3).to_string(index=False))

    # ---- 3. the daily descriptor: minutes per zone per day, diary vs radar
    daily = []
    for (date, mode), g in mins[mins.diary != "room"].groupby(["date", "mode"]):   # room = no zone to compare
        zones_here = ["desk", "prayer/mirror", "kitchen", "bed"] if mode == "distance only" else \
                     ["desk", "prayer", "kitchen", "mirror", "bed"]
        for z in zones_here + ["not seen"]:
            truth_m = (g.truth == z).sum() if z != "not seen" else g.diary.isin(AWAY).sum()
            daily.append({"date": date, "mode": mode, "zone": z, "diary_min": int(truth_m),
                          "radar_min": int((g.radar == z).sum())})
    daily = pd.DataFrame(daily)
    daily["diff_min"] = daily.radar_min - daily.diary_min
    daily.to_csv(f"{OUT}/e3_daily.csv", index=False)
    print("\nMinutes per zone per day (diary-covered minutes only):\n",
          daily.pivot_table(index=["date", "zone"], values=["diary_min", "radar_min"], aggfunc="sum").to_string())

    dz = daily[daily.zone != "not seen"]
    days = list(dict.fromkeys(dz.date))
    zones_all = list(dict.fromkeys(dz.zone))
    fig, axes = plt.subplots(1, len(days), figsize=(2.6 * len(days) + 1, 3.8), sharey=True, squeeze=False)
    for ax, day in zip(axes[0], days):
        g = dz[dz.date == day].set_index("zone").reindex(zones_all).dropna()
        x = np.arange(len(g))
        ax.bar(x - 0.19, g.diary_min / 60, 0.36, color=[COLORS[z] for z in g.index], alpha=0.45,
               edgecolor="white", linewidth=1)
        ax.bar(x + 0.19, g.radar_min / 60, 0.36, color=[COLORS[z] for z in g.index],
               edgecolor="white", linewidth=1)
        ax.set_xticks(x, g.index, rotation=40, ha="right", fontsize=8)
        ax.set_title(pd.Timestamp(day).strftime("%a %d %b"), fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6"); ax.set_axisbelow(True)
    axes[0, 0].set_ylabel("Hours")
    fig.legend(handles=[Patch(fc="#888888", alpha=0.45, label="diary"), Patch(fc="#888888", label="radar")],
               loc="upper right", frameon=False, fontsize=9)
    fig.suptitle("Time per zone per day: diary (light) vs radar (solid)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 0.93, 1)); fig.savefig(f"{OUT}/e3_daily.png", dpi=200); plt.close(fig)

    # ---- 4. one day as a timeline: diary strip over radar strip
    if TIMELINE_DATES:
        tdays = TIMELINE_DATES
    else:
        cov = mins.groupby(["mode", "date"]).size()
        tdays = [cov[m].idxmax() for m in cov.index.get_level_values(0).unique()]
    for day in tdays:
        g = mins[mins.date == day]
        if g.empty:
            continue
        fig, ax = plt.subplots(figsize=(11, 2.5))
        for row, col in [(1, "diary"), (0, "radar")]:
            labs = g[col].where(g[col] != "room", "room")
            for m, lab in zip(g.minute, labs):
                ax.barh(row, 1 / 60, left=m.hour + m.minute / 60 + (24 if m.date() > pd.Timestamp(day).date() else 0),
                        color=COLORS.get(lab, "#b0b0b0"), height=0.7, linewidth=0)
        ax.set_yticks([0, 1], ["radar", "diary"])
        ax.set_xlabel("Hour of day")
        ax.set_title(f"{pd.Timestamp(day).strftime('%a %d %b')} ({g['mode'].iloc[0]}): "
                     f"diary vs radar, minute by minute", fontsize=10)
        ax.spines[["top", "right", "left"]].set_visible(False)
        names = {"desk": "desk", "prayer": "prayer area", "prayer/mirror": "prayer area / mirror",
                 "kitchen": "kitchen", "mirror": "mirror", "bed": "bed", "room": "in room, no zone",
                 "in view, no zone": "in room, no zone", "bathroom": "away (bathroom / out)",
                 "out": "away (bathroom / out)", "not seen": "radar: nobody seen"}
        if g["mode"].iloc[0] == "distance only":
            names["prayer"] = names["mirror"] = "prayer area / mirror"
        leg = {}
        for k in COLORS:
            if k in set(g.diary) | set(g.radar):
                leg.setdefault(names[k], COLORS[k])
        ax.legend(handles=[Patch(fc=c, ec="#999999", lw=0.5, label=k) for k, c in leg.items()],
                  loc="upper center", bbox_to_anchor=(0.5, -0.5), ncol=len(leg), frameon=False, fontsize=8)
        fig.tight_layout(); fig.savefig(f"{OUT}/e3_timeline_{day}.png", dpi=200); plt.close(fig)
    # ---- 5. several days stacked: diary row over radar row, 06:00 to 06:00
    mins["day"] = (mins.minute - pd.Timedelta(hours=6)).dt.strftime("%Y-%m-%d")
    cover = mins.groupby("day").size()
    days = sorted(cover[cover >= STACK_MIN_MINUTES].index) if not STACK_DAYS else STACK_DAYS
    if days:
        fig, ax = plt.subplots(figsize=(11, 0.62 * len(days) + 1.6))
        yt, yl = [], []
        y = 0
        prev_mode = None
        for day in days:
            g = mins[mins.day == day].sort_values("minute")
            mode = g["mode"].iloc[0]
            if prev_mode and mode != prev_mode:
                ax.axhline(y + 0.35, color="#333333", lw=0.8, ls="--")
                ax.text(30.05, y + 0.35, "radar rotated: full x, y position below", fontsize=7.5, va="center")
                y -= 0.5
            prev_mode = mode
            h = ((g.minute - pd.Timestamp(day)).dt.total_seconds() / 3600).to_numpy()
            for row, col, dy in [("diary", "diary", 0), ("radar", "radar", -0.42)]:
                lab = g[col].to_numpy()
                for c in set(lab):
                    xs = h[lab == c]
                    ax.broken_barh([(x, 1 / 60) for x in xs], (y + dy - 0.17, 0.34),
                                   color=COLORS.get(c, "#b0b0b0"), lw=0)
            yt += [y, y - 0.42]
            yl += [f"{pd.Timestamp(day):%a %d}  diary", "radar"]
            y -= 1.1
        ax.set_yticks(yt, yl, fontsize=8)
        ax.set_xticks(range(6, 31, 3), [f"{h % 24:02d}:00" for h in range(6, 31, 3)], fontsize=8)
        ax.set_xlim(6, 30)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        names = {"desk": "desk", "prayer": "prayer area", "prayer/mirror": "prayer area", "kitchen": "kitchen",
                 "mirror": "mirror", "bed": "bed", "room": "in room, no zone", "in view, no zone": "in room, no zone",
                 "bathroom": "away (bathroom / out)", "out": "away (bathroom / out)", "not seen": "radar: nobody seen"}
        leg = {}
        for k, c in COLORS.items():
            leg.setdefault(names[k], c)
        ax.legend(handles=[Patch(fc=c, ec="#999999", lw=0.5, label=k) for k, c in leg.items()],
                  loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=4, frameon=False, fontsize=8)
        ax.set_title("Diary vs radar, minute by minute (before the rotation the radar only knew distance, "
                     "so mirror and prayer area share a band)", fontsize=9.5, loc="left")
        fig.tight_layout()
        fig.savefig(f"{OUT}/e3_timelines.png", dpi=200)
        plt.close(fig)
    print(f"\nSaved to {OUT}/")


if __name__ == "__main__":
    main()