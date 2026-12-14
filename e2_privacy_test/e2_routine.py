r"""E2 privacy assessment, part 2 (attack A3): what does the stored radar LOG reveal about your routine?
The attacker is "honest but curious": someone holding siot_radar.db (a breach, a stolen laptop, a
cloud provider if it were uploaded) plus PUBLIC information, here the London prayer timetable.

    python e2_routine.py
    (run from the e2 folder; needs pandas matplotlib numpy; outputs go to e2\results)

What it tests
  1. Presence: when you are home / away / active, from detections alone  -> e2_routine_heatmap.png
  2. Religious practice: radar "low-body" episodes (range jumps of > JUMP_M for 3-25 s, the
     prostration signature found in E1) are counted inside prayer windows (start + WINDOW_MIN)
     vs outside, using only minutes when someone is home, two ways:
       per home-hour, and per MOVING hour (so being generally more active then can't explain it).
     A permutation test shifts the whole timetable many times and recounts, with two kinds of shift:
       wide  = 1.5-22.5 h (easy: shifts land at night when you're asleep)
       local = 1-3 h earlier or later (strict: shifted windows have similar activity levels)
     If the real timetable lines up better than shifted ones, the log reveals prayer.
                                                                          -> e2_routine_prayer.png
  4. One afternoon/evening as the attacker sees it: episodes, presence and the public timetable,
     with the windows the attacker would flag (>= INFER_MIN episodes)     -> e2_routine_evening.png
  3. Minimisation: the same prayer attack on coarser data an app might store instead
     (presence per minute, presence per hour, daily totals)               -> e2_routine.csv
E1 recording sessions are excluded automatically (found from e1_data/*/labels.csv).
"""
import glob
import os
import sqlite3

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RADAR_DB = r"C:\SIoT\SIoT_submission\siot_radar.db"
EXT_DB = r"C:\SIoT\SIoT_submission\siot_external.db"
E1_GLOB = r"..\e1_accuracy_test\e1_data\session_*\labels.csv"
TZ = "Europe/London"
PRAYERS = ["fajr", "dhuhr", "asr", "maghrib", "isha"]
WINDOW_MIN = 60          # minutes after each prayer time that count as its window (fixed in advance)
JUMP_M = 0.35            # range above its 60 s running median that counts as a jump
EP_MIN_S, EP_MAX_S = 3, 25
HOME_FRAC = 0.2          # a minute counts as "home" if a target was seen in >= 20% of its frames
N_PERM = 1000
MOVING_CMS = 10          # a frame is "moving" if the radar's speed reading is at least this (cm/s)
MOVING_FRAC = 0.05       # a minute is "moving" if at least 5% of its frames are moving
INFER_MIN = 3            # attacker flags a prayer window with at least this many episodes
EVENING_DATE = None      # e.g. "2026-12-12"; None = the day with most time home after 12:00
SEED = 0
OUT = "results"
os.makedirs(OUT, exist_ok=True)

# ---------------- load ----------------
db = sqlite3.connect(f"file:{RADAR_DB}?mode=ro", uri=True)
R = pd.read_sql("SELECT pc_time, x1, y1, v1 FROM radar ORDER BY pc_time", db)
db.close()
R["det"] = R.x1.notna()
R["r"] = np.hypot(R.x1, R.y1) / 1000
ext = sqlite3.connect(f"file:{EXT_DB}?mode=ro", uri=True)
PT = pd.read_sql("SELECT * FROM prayer_times", ext)
ext.close()

excl = []
for f in glob.glob(E1_GLOB):
    lab = pd.read_csv(f)
    excl.append((lab.t_start.min() - 1800, lab.t_end.max() + 1800))
for a, b in excl:
    R = R[(R.pc_time < a) | (R.pc_time > b)]
start, end = pd.to_datetime([R.pc_time.min(), R.pc_time.max()], unit="s", utc=True).tz_convert(TZ)
print(f"radar log {start:%a %d %b %H:%M} -> {end:%a %d %b %H:%M}, {len(R):,} frames, "
      f"{len(excl)} E1 session(s) excluded")

# ---------------- per-minute presence ----------------
minute = (R.pc_time // 60).astype(np.int64)
R["moving"] = R.det & (R.v1.abs() >= MOVING_CMS)
per_min = R.groupby(minute).agg(frames=("det", "size"), seen=("det", "mean"), mov=("moving", "mean"))
logged = per_min.index.to_numpy()                       # minutes the logger was running
home = logged[per_min.seen.to_numpy() >= HOME_FRAC]
moving = logged[(per_min.seen.to_numpy() >= HOME_FRAC) & (per_min.mov.to_numpy() >= MOVING_FRAC)]
print(f"logged {len(logged) / 60:.0f} h, someone detected in {len(home) / 60:.0f} h of them")

# ---------------- low-body episodes (range jumps) ----------------
D = R[R.det]
s = pd.Series(D.r.to_numpy(), index=pd.to_datetime(D.pc_time, unit="s"))
high = ((s - s.rolling("60s", center=True).median()) > JUMP_M).to_numpy()
t = D.pc_time.to_numpy()
eps, i0 = [], None
for i in range(len(high)):
    if high[i] and i0 is None:
        i0 = i
    if (not high[i] or i == len(high) - 1) and i0 is not None:
        if EP_MIN_S <= t[i - 1] - t[i0] <= EP_MAX_S:
            eps.append(t[i0])
        i0 = None
eps = np.array(eps)
ep_min = (eps // 60).astype(np.int64)
print(f"{len(eps)} low-body episodes found")

# ---------------- prayer windows ----------------
def prayer_minutes(offset_min=0):
    m = []
    for r in PT.itertuples():
        for p in PRAYERS:
            t0 = pd.Timestamp(f"{r.date} {getattr(r, p)}", tz=TZ).timestamp() // 60 + offset_min
            m.append(np.arange(t0, t0 + WINDOW_MIN, dtype=np.int64))
    return np.unique(np.concatenate(m))


def rate_ratio(event_min, base_min, offset=0):
    """(events per home-hour inside windows) / (events per home-hour outside)."""
    win = np.isin(base_min, prayer_minutes(offset))
    ev = event_min[np.isin(event_min, base_min)]
    ev_in = np.isin(ev, prayer_minutes(offset))
    r_in = ev_in.sum() / max(win.sum(), 1)
    r_out = (~ev_in).sum() / max((~win).sum(), 1)
    return r_in / r_out if r_out > 0 else np.nan, r_in * 60, r_out * 60


def perm_test(stat_fn, local=False):
    """p = share of shifted timetables that do at least as well as the real one."""
    rng = np.random.default_rng(SEED)
    obs = stat_fn(0)
    if local:
        shifts = rng.choice([-1, 1], N_PERM) * rng.integers(60, 181, N_PERM)
    else:
        shifts = rng.integers(90, 1350, N_PERM)
    null = np.array([stat_fn(int(o)) for o in shifts])
    null = null[~np.isnan(null)]
    return obs, null, (np.sum(null >= obs) + 1) / (len(null) + 1)


def both(stat_fn):
    obs, null_w, pw = perm_test(stat_fn)
    _, null_l, pl = perm_test(stat_fn, local=True)
    return obs, null_w, pw, null_l, pl


rows = []
# level 0a: raw log, episodes per home minute
obs, null_raw, p, null_loc, pl = both(lambda o: rate_ratio(ep_min, home, o)[0])
_, r_in, r_out = rate_ratio(ep_min, home)
rows.append({"data available to attacker": "raw radar log (10 Hz positions)",
             "signal used": "low-body episodes per home-hour", "inside": r_in, "outside": r_out,
             "ratio": obs, "p_wide": p, "p_local": pl})
# level 0b: same, per moving minute (controls for simply being more active at those times)
obs_m, _, pm_w, null_mloc, pm_l = both(lambda o: rate_ratio(ep_min, moving, o)[0])
_, m_in, m_out = rate_ratio(ep_min, moving)
rows.append({"data available to attacker": "raw radar log (10 Hz positions)",
             "signal used": "low-body episodes per moving hour", "inside": m_in, "outside": m_out,
             "ratio": obs_m, "p_wide": pm_w, "p_local": pm_l})


# level 1: presence per minute only (did the radar see anyone?)
def presence_stat(minutes_home, base, o):
    win = np.isin(base, prayer_minutes(o))
    present = np.isin(base, minutes_home)
    a, b = present[win].mean(), present[~win].mean()
    return a / b if b > 0 else np.nan


obs1, _, p1, _, p1l = both(lambda o: presence_stat(home, logged, o))
win = np.isin(logged, prayer_minutes(0))
pres = np.isin(logged, home)
rows.append({"data available to attacker": "presence per minute (no positions)",
             "signal used": "share of minutes someone is home", "inside": pres[win].mean(),
             "outside": pres[~win].mean(), "ratio": obs1, "p_wide": p1, "p_local": p1l})

# level 2: presence per hour
hour_logged = np.unique(logged // 60)
hour_home = np.unique(home // 60)
obs2, _, p2, _, p2l = both(lambda o: presence_stat(hour_home * 60, hour_logged * 60, o))
rows.append({"data available to attacker": "presence per hour",
             "signal used": "share of hours someone is home", "inside": np.nan, "outside": np.nan,
             "ratio": obs2, "p_wide": p2, "p_local": p2l})

# level 3: daily totals only
rows.append({"data available to attacker": "daily totals (time per zone per day)",
             "signal used": "-", "inside": np.nan, "outside": np.nan,
             "ratio": np.nan, "p_wide": np.nan, "p_local": np.nan})
res = pd.DataFrame(rows)
res.to_csv(f"{OUT}/e2_routine.csv", index=False, float_format="%.4f")
pd.set_option("display.width", 160)
print("\nPrayer-timing attack (ratio > 1 = more in prayer windows; p = share of", N_PERM,
      "shifted timetables doing as well; wide = 1.5-22.5 h shifts, local = 1-3 h):")
print(res.round(3).to_string(index=False))
print("Daily totals contain no time of day, so the timing attack cannot be run on them at all.")


# ---------------- figures ----------------
def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)


plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#333333"})

# 1. what a curious party sees: presence by day x 15-min slot
q = (per_min.index.to_numpy() * 60)
ts = pd.to_datetime(q, unit="s", utc=True).tz_convert(TZ)
P = pd.DataFrame({"day": ts.strftime("%a %d"), "slot": ts.hour * 4 + ts.minute // 15, "seen": per_min.seen.to_numpy()})
days = list(dict.fromkeys(P.day))
grid = P.pivot_table(index="day", columns="slot", values="seen", aggfunc="mean").reindex(index=days, columns=range(96))
fig, ax = plt.subplots(figsize=(9, 0.42 * len(days) + 1.4))
im = ax.imshow(grid.to_numpy() * 100, aspect="auto", cmap="Blues", vmin=0, vmax=100, interpolation="nearest")
ax.set_yticks(range(len(days)), days)
ax.set_xticks(range(0, 96, 8), [f"{h:02d}:00" for h in range(0, 24, 2)])
ax.set_xlabel("time of day (blank = logger off)")
ax.set_title("What the radar log alone reveals: when someone is home and moving (% of frames with a target)",
             loc="left", fontsize=10)
fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
fig.tight_layout()
fig.savefig(f"{OUT}/e2_routine_heatmap.png", dpi=200)

# 2. prayer attack: observed ratio vs timetable-shift null
fig, ax = plt.subplots(figsize=(7, 3.6))
bins = np.linspace(min(null_raw.min(), null_loc.min()), max(null_raw.max(), null_loc.max(), obs) * 1.02, 45)
ax.hist(null_raw, bins=bins, color="#b9cfe8", edgecolor="white", label="timetable shifted 1.5-22.5 h")
ax.hist(null_loc, bins=bins, color="#5e86b8", edgecolor="white", alpha=0.85, label="timetable shifted 1-3 h")
ax.axvline(obs, color="#f47230", linewidth=2.5)
ax.text(obs, ax.get_ylim()[1] * 0.95, f"real timetable \nratio {obs:.2f} \np = {p:.3f} / {pl:.3f} ",
        color="#333333", va="top", ha="right", fontsize=9)
ax.set_xlabel("low-body episodes per home-hour, inside / outside prayer windows")
ax.set_ylabel("timetable shifts")
ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.set_title("Can the radar log + public prayer timetable reveal prayer?", loc="left")
ax.grid(color="#e6e6e6", linewidth=0.8)
style(ax)
fig.tight_layout()
fig.savefig(f"{OUT}/e2_routine_prayer.png", dpi=200)
# 3. one afternoon/evening as the attacker sees it
pdays = pd.to_datetime(home * 60, unit="s", utc=True).tz_convert(TZ)
after_noon = pd.Series(pdays[pdays.hour >= 12].date)
day = pd.Timestamp(EVENING_DATE).date() if EVENING_DATE else after_noon.value_counts().index[0]
t0 = pd.Timestamp(f"{day} 12:00", tz=TZ).timestamp()
t1 = t0 + 12 * 3600
fig, ax = plt.subplots(figsize=(9, 2.9))
pm = per_min[(per_min.index * 60 >= t0) & (per_min.index * 60 < t1)]
hrs = lambda ts: (np.asarray(ts, dtype=float) - t0) / 3600 + 12
ax.bar(hrs(pm.index.to_numpy() * 60), np.where(pm.seen >= HOME_FRAC, 1, 0), width=1 / 60, align="edge",
       color="#e3ecf6", label="radar sees someone")
prow = PT[PT.date == str(day)]
flagged = 0
if len(prow):
    prow = prow.iloc[0]
    for p_name in PRAYERS:
        ts = pd.Timestamp(f"{day} {prow[p_name]}", tz=TZ).timestamp()
        if t0 <= ts < t1:
            n = int(((eps >= ts) & (eps < ts + WINDOW_MIN * 60)).sum())
            hit = n >= INFER_MIN
            flagged += hit
            ax.axvspan(hrs(ts), hrs(ts + WINDOW_MIN * 60), color="#00b894" if hit else "#c8c8c8", alpha=0.25)
            ax.text(hrs(ts) + 0.03, 1.32, f"{p_name} {str(prow[p_name])[:5]}\n{n} episodes",
                    fontsize=8, color="#333333", va="top")
e_day = eps[(eps >= t0) & (eps < t1)]
ax.vlines(hrs(e_day), 0.05, 0.95, color="#f47230", linewidth=1.2, label="low-body episode")
ax.set_xlim(12, 24)
ax.set_ylim(0, 1.35)
ax.set_yticks([])
ax.set_xticks(range(12, 25, 2), [f"{h:02d}:00" for h in range(12, 25, 2)])
ax.set_title(f"{pd.Timestamp(day):%a %d %b} 12:00-24:00 as an attacker sees it (radar log + public timetable): "
             f"{flagged} prayer window(s) flagged", loc="left", fontsize=9)
from matplotlib.patches import Patch
handles, _ = ax.get_legend_handles_labels()
handles += [Patch(color="#00b894", alpha=0.25, label=f"prayer window flagged (>= {INFER_MIN} episodes)"),
            Patch(color="#c8c8c8", alpha=0.25, label="prayer window not flagged")]
ax.legend(handles=handles, frameon=False, fontsize=8, loc="lower right", ncol=4, bbox_to_anchor=(1, -0.32))
for sp in ("top", "right", "left"):
    ax.spines[sp].set_visible(False)
fig.tight_layout()
fig.savefig(f"{OUT}/e2_routine_evening.png", dpi=200)

print(f"\nSaved e2_routine.csv and 3 figures in {OUT}")