r"""Component 1 overview: the whole logging period, every data stream, on one page.

Run from the main folder (any Python with pandas + matplotlib):
    python week_overview.py
Saves to overview/:
    streams.csv            per data stream: sampling interval, rows, period covered, coverage, gaps
    week_actogram.png      radar presence per 10 min, one row per day, prayer times marked
    week_streams.png       the streams lined up in time: presence, temperature, rain, train disruption
    presence_autocorr.png  autocorrelation of hourly presence (does the routine repeat every 24 h?)
"""
import os
import sqlite3

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RADAR_DB = r"C:\SIoT\SIoT_submission\siot_radar.db"
EXT_DB = r"C:\SIoT\SIoT_submission\siot_external.db"
OUT = "overview"
START = "2026-12-06"        # first full day of radar logging
SEEN_FRAC = 0.2             # a minute counts as "seen" if >= 20% of frames have a target
ROTATED_AT = "2026-12-13 00:35"
BLUE, ORANGE, GREY, TEAL = "#257de0", "#f47230", "#9aa0a6", "#00b894"


def radar_minutes():
    """Read the radar table in chunks (it's large) and reduce to one row per minute."""
    db = sqlite3.connect(f"file:{RADAR_DB}?mode=ro", uri=True)
    t0 = pd.Timestamp(START).timestamp()
    parts = []
    for chunk in pd.read_sql("SELECT pc_time, esp_ms, x1 FROM radar WHERE pc_time >= ?", db,
                             params=(t0,), chunksize=2_000_000):
        chunk["minute"] = pd.to_datetime(chunk.pc_time, unit="s").dt.floor("min")
        parts.append(chunk.groupby("minute").agg(frames=("x1", "size"), det=("x1", lambda s: s.notna().sum())))
    db.close()
    m = pd.concat(parts).groupby(level=0).sum()
    m["seen"] = m.det / m.frames >= SEEN_FRAC
    return m


def ext(sql):
    db = sqlite3.connect(f"file:{EXT_DB}?mode=ro", uri=True)
    try:
        return pd.read_sql(sql, db)
    except Exception:
        return pd.DataFrame()
    finally:
        db.close()


def to_local(s):
    return pd.to_datetime(s, utc=True).dt.tz_convert("Europe/London").dt.tz_localize(None)


def main():
    os.makedirs(OUT, exist_ok=True)
    m = radar_minutes()
    full = pd.date_range(m.index.min().floor("D"), m.index.max().ceil("D"), freq="min", inclusive="left")
    logged = m.reindex(full)
    span = (full >= m.index.min()) & (full <= m.index.max())      # coverage counted from first to last frame
    weather = ext("SELECT * FROM weather")
    trains = ext("SELECT * FROM trains")
    prayers = ext("SELECT * FROM prayer_times")
    polls = ext("SELECT * FROM poll_log")
    for d in (weather, trains, polls):
        if len(d):
            d["t"] = to_local(d.polled_at)
    weather = weather[weather.t >= START] if len(weather) else weather
    trains = trains[trains.t >= START] if len(trains) else trains

    # ---- 1. stream table
    rows = []
    span_min = len(full)
    up = logged.frames.notna()[span]
    gaps = up.astype(int).diff().fillna(0)
    n_gaps = int((gaps == -1).sum())
    rows.append({"stream": "Radar (LD2450 via ESP32)", "interval": f"{1 / (m.frames.sum() / (len(m) * 60)):.2f} s "
                 f"({m.frames.sum() / (len(m) * 60):.1f} Hz)", "rows": int(m.frames.sum()),
                 "from": m.index.min(), "to": m.index.max(),
                 "coverage_%": round(100 * up.mean(), 1), "gaps_over_1_min": n_gaps})
    for name, d, label in [("weather", weather, "Weather (Open-Meteo, current)"),
                           ("trains", trains, "Trains (Rail Data Marketplace)")]:
        if len(d) == 0:
            continue
        polls_t = d.t.drop_duplicates().sort_values()
        step = polls_t.diff().median()
        exp = (polls_t.max() - polls_t.min()) / step + 1
        rows.append({"stream": label, "interval": f"{step.total_seconds() / 60:.0f} min", "rows": len(d),
                     "from": polls_t.min(), "to": polls_t.max(), "coverage_%": round(100 * len(polls_t) / exp, 1),
                     "gaps_over_1_min": int((polls_t.diff() > 2 * step).sum())})
    if len(prayers):
        rows.append({"stream": "Prayer times (London Prayer Times)", "interval": "1 day", "rows": len(prayers),
                     "from": prayers.date.min(), "to": prayers.date.max(), "coverage_%": None, "gaps_over_1_min": None})
    if len(polls):
        ok = polls.groupby("source").agg(polls=("ok", "size"), success_pct=("ok", "mean"), median_ms=("latency_ms", "median"))
        print("\nAPI polls:\n", (ok.assign(success_pct=ok.success_pct * 100)).round(1).to_string())
    st = pd.DataFrame(rows)
    st.to_csv(f"{OUT}/streams.csv", index=False)
    print("\nData streams:\n", st.to_string(index=False))

    # ---- 2. actogram: one row per day, presence per 10 minutes
    ten = logged.seen.astype(float).resample("10min").mean()           # NaN where nothing was logged
    days = sorted(set(ten.index.normalize()))
    grid = np.full((len(days), 144), np.nan)
    for i, d in enumerate(days):
        v = ten[(ten.index >= d) & (ten.index < d + pd.Timedelta(days=1))]
        grid[i, ((v.index - d).total_seconds() // 600).astype(int)] = v.to_numpy()
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(days) + 1.4))
    cmap = matplotlib.colormaps["Blues"].copy()
    cmap.set_bad("#f1f1f1")
    ax.imshow(np.ma.masked_invalid(grid), aspect="auto", cmap=cmap, vmin=0, vmax=1,
              extent=(0, 24, len(days) - 0.5, -0.5), interpolation="nearest")
    if len(prayers):
        p = prayers.set_index("date")
        for i, d in enumerate(days):
            key = d.strftime("%Y-%m-%d")
            if key in p.index:
                for k in ["fajr", "dhuhr", "asr", "maghrib", "isha"]:
                    hh, mm = map(int, p.loc[key, k][:5].split(":"))
                    ax.plot([hh + mm / 60] * 2, [i - 0.45, i + 0.45], color=ORANGE, lw=1.2)
    rot = pd.Timestamp(ROTATED_AT)
    ax.set_yticks(range(len(days)), [d.strftime("%a %d %b") for d in days], fontsize=8.5)
    ax.set_xticks(range(0, 25, 3), [f"{h:02d}:00" for h in range(0, 25, 3)], fontsize=8.5)
    ax.set_xlabel("Time of day")
    ax.set_title("Radar presence (share of each 10 min with someone seen); grey = not logging; "
                 "orange = prayer times", fontsize=9.5)
    ri = next((i for i, d in enumerate(days) if d >= rot.normalize()), None)
    if ri is not None:
        ax.axhline(ri - 0.5, color="#333333", lw=0.8, ls="--")
        ax.text(24.1, ri - 0.5, "radar\nrotated", fontsize=7, va="center")
    fig.tight_layout()
    fig.savefig(f"{OUT}/week_actogram.png", dpi=200)
    plt.close(fig)

    # ---- 3. streams lined up in time
    hourly = logged.seen.astype(float).resample("h").mean()
    fig, axes = plt.subplots(4, 1, figsize=(11, 7), sharex=True,
                             gridspec_kw={"height_ratios": [1.2, 1, 0.8, 0.8]})
    axes[0].fill_between(hourly.index, hourly.values * 100, step="post", color=BLUE, alpha=0.8, lw=0)
    axes[0].set_ylabel("Radar:\n% of hour\nseen", fontsize=8.5)
    axes[0].set_ylim(0, 100)
    nolog = logged.frames.isna().resample("h").mean() > 0.5
    for t in nolog[nolog].index:
        for ax in axes:
            ax.axvspan(t, t + pd.Timedelta(hours=1), color="#eeeeee", lw=0, zorder=0)
    if len(weather):
        w = weather.sort_values("t").set_index("t")[["temp_c", "apparent_c", "precip_mm"]]
        w = w.resample("5min").mean().reset_index()                      # gaps become NaN: no line across them
        axes[1].plot(w.t, w.temp_c, color=ORANGE, lw=1.2, label="temperature")
        axes[1].plot(w.t, w.apparent_c, color=ORANGE, lw=0.8, ls="--", alpha=0.7, label="feels like")
        axes[1].set_ylabel("Weather:\n\u00b0C", fontsize=8.5)
        axes[1].legend(fontsize=7.5, frameon=False, loc="upper right", ncol=2)
        rain = w.set_index("t").precip_mm.resample("h").max()
        axes[2].bar(rain.index, rain.values, width=1 / 24, align="edge", color=TEAL)
        axes[2].set_ylabel("Rain:\nmm", fontsize=8.5)
    if len(trains):
        tr = trains.copy()
        tr["bad"] = (tr.cancelled.astype(bool)) | (~tr.etd.isin(["On time"]))
        bad = tr.set_index("t").bad.resample("h").mean() * 100
        axes[3].bar(bad.index, bad.values, width=1 / 24, align="edge", color=GREY)
        axes[3].set_ylabel("Trains:\n% not on\ntime", fontsize=8.5)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    axes[-1].xaxis.set_major_locator(matplotlib.dates.DayLocator())
    axes[-1].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%a %d"))
    axes[0].set_title("All data streams over the logging period (grey bands = radar not logging)", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{OUT}/week_streams.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()