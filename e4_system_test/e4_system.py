r"""E4: how well does the whole system run? Reliability, link quality, delays, and the notifications.

Run from the e4_system_test folder (LiDAR env):
    python e4_system.py
Saves to e4_results/:
    e4_gaps.csv            every radar logging gap over 2 minutes
    e4_link.csv            USB vs Wi-Fi: frame rate, lost frames, delay jitter, rejected packets
    e4_apis.csv            each API: polls, success rate, response time
    e4_notifications.csv   every notification: rule, LLM time, send time, rating, what the diary says
    e4_summary.txt         the headline numbers
    e4_uptime.png          when each data stream was logging, with the cause of each long gap
    e4_delay.png           where the time goes between you doing something and the watch buzzing
"""
import os
import sqlite3
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = r"C:\SIoT\SIoT_submission"
RADAR_DB = os.path.join(ROOT, "siot_radar.db")
EXT_DB = os.path.join(ROOT, "siot_external.db")
NOTIFY_DB = os.path.join(ROOT, "siot_notify.db")
DIARY = os.path.join(ROOT, "e3_diary_test", "diary.csv")
WIFI_FROM = "2026-12-14 22:40"     # when the radar switched from USB to Wi-Fi
START = "2026-12-06 17:00"
OUT = "e4_results"
GAP_S = 120                        # a logging gap = no radar frame for this long
ROTATED_AT = "2026-12-13 00:35"
# what caused each long gap (start of gap -> label); add your own
CAUSES = {"2026-12-10 12": "laptop at uni", "2026-12-13 13": "away for the weekend",
          "2026-12-15 02": "logger\nstopped"}
MIRA_LOOP_S, MIRA_MINUTE_S = 30, 60   # MIRA checks every 30 s, on complete minutes
ORANGE, BLUE = "#f47230", "#257de0"


def q(db, sql, params=()):
    c = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        return pd.read_sql(sql, c, params=params)
    except Exception:
        return pd.DataFrame()
    finally:
        c.close()


def diary_at(d, t):
    hit = d[(d.s <= t) & (d.e > t)]
    return hit.location.iloc[-1] if len(hit) else "not logged"


def main():
    os.makedirs(OUT, exist_ok=True)
    lines = []
    wifi_from = pd.Timestamp(WIFI_FROM)

    # ---------- 1. radar logging gaps and uptime
    f = q(RADAR_DB, "SELECT pc_time, esp_ms FROM radar WHERE pc_time >= ?", (pd.Timestamp(START).timestamp(),))
    f["t"] = pd.to_datetime(f.pc_time, unit="s")
    dt = f.pc_time.diff()
    gi = dt[dt > GAP_S].index
    gaps = pd.DataFrame({"from": f.t[gi - 1].to_numpy(), "to": f.t[gi].to_numpy(),
                         "minutes": (dt[gi] / 60).round(1).to_numpy(),
                         "esp32_kept_running": (f.esp_ms[gi].to_numpy() - f.esp_ms[gi - 1].to_numpy()) > 0})
    gaps.to_csv(f"{OUT}/e4_gaps.csv", index=False)
    span = (f.t.max() - f.t.min()).total_seconds()
    up = 1 - gaps.minutes.sum() * 60 / span
    lines.append(f"Radar logging {f.t.min():%d %b %H:%M} to {f.t.max():%d %b %H:%M}: "
                 f"{up:.1%} uptime, {len(gaps)} gaps over {GAP_S // 60} min, longest {gaps.minutes.max() / 60:.1f} h")

    # ---------- 2. link quality: USB vs Wi-Fi
    rows = []
    for name, part, col in [("USB serial", f[f.t < wifi_from], ORANGE), ("Wi-Fi (UDP + HMAC)", f[f.t >= wifi_from], BLUE)]:
        if len(part) < 1000:
            continue
        d_esp = part.esp_ms.diff().to_numpy()[1:]
        ok = (d_esp > 0) & (d_esp < 5000)                         # same boot, not a logging gap
        step = np.median(d_esp[ok])
        lost = np.clip(np.round(d_esp[ok] / step) - 1, 0, None).sum()
        # delay jitter: laptop clock minus ESP32 clock; its spread above the minimum = extra delay
        off = (part.pc_time.to_numpy() * 1000 - part.esp_ms.to_numpy())
        seg = pd.Series(off).rolling(600, min_periods=50).min()
        extra = (pd.Series(off) - seg).dropna()
        extra = extra[(extra >= 0) & (extra < 5000)]
        rows.append({"link": name, "hours": round(len(part) / (1000 / step) / 3600, 1),
                     "frame_interval_ms": round(step, 1), "frame_rate_hz": round(1000 / step, 2),
                     "frames_lost_pct": round(100 * lost / (ok.sum() + lost), 2),
                     "delay_jitter_median_ms": round(float(extra.median()), 1),
                     "delay_jitter_p95_ms": round(float(extra.quantile(0.95)), 1)})
    link = pd.DataFrame(rows)
    ll = q(RADAR_DB, "SELECT * FROM link_log")
    if len(ll):
        tot = ll[ll["mode"] == "wifi"][["received", "bad_tag", "replayed", "malformed"]].sum()
        link.loc[link.link.str.startswith("Wi-Fi"), "packets_rejected_bad_tag"] = int(tot.bad_tag)
        link.loc[link.link.str.startswith("Wi-Fi"), "packets_rejected_replay"] = int(tot.replayed)
        link.loc[link.link.str.startswith("Wi-Fi"), "packets_malformed"] = int(tot.malformed)
    link.to_csv(f"{OUT}/e4_link.csv", index=False)
    for r in rows:
        lines.append(f"{r['link']}: {r['frame_rate_hz']} Hz, {r['frames_lost_pct']}% frames lost, "
                     f"delay jitter median {r['delay_jitter_median_ms']} ms (95th pct {r['delay_jitter_p95_ms']} ms)")

    # ---------- 3. APIs
    pl = q(EXT_DB, "SELECT * FROM poll_log")
    if len(pl):
        api = pl.groupby("source").agg(polls=("ok", "size"), success_pct=("ok", lambda s: round(100 * s.mean(), 1)),
                                       median_ms=("latency_ms", "median"),
                                       p95_ms=("latency_ms", lambda s: s.quantile(0.95))).round(0)
        api.to_csv(f"{OUT}/e4_apis.csv")
        for src, r in api.iterrows():
            lines.append(f"API {src}: {int(r.polls)} polls, {r.success_pct}% ok, median {r.median_ms:.0f} ms")

    # ---------- 4. notifications: delays, ratings, diary context
    n = q(NOTIFY_DB, "SELECT * FROM notifications WHERE mode = 'live' AND rule != 'test'")
    fb = q(NOTIFY_DB, "SELECT notif_id, value FROM feedback").drop_duplicates()
    d = pd.read_csv(DIARY, dtype=str).fillna("")
    d["s"] = pd.to_datetime(d.date + " " + d.start)
    d["e"] = pd.to_datetime(d.date + " " + d.end)
    d.loc[d.e <= d.s, "e"] += pd.Timedelta(days=1)
    if len(n):
        n["t"] = pd.to_datetime(n.sent_at)
        rating = fb[fb.value.isin(["up", "down"])].groupby("notif_id").value.last()
        n["rating"] = n.id.map(rating).fillna("")
        n["diary_now"] = [diary_at(d, t) for t in n.t]
        n["diary_last_hour"] = [", ".join(dict.fromkeys(d[(d.e > t - pd.Timedelta(hours=1)) & (d.s <= t)].location))
                                for t in n.t]
        n[["sent_at", "rule", "message", "used_llm", "llm_ms", "send_ms", "ok", "rating", "diary_now",
           "diary_last_hour"]].to_csv(f"{OUT}/e4_notifications.csv", index=False)
        rated = n[n.rating != ""]
        lines.append(f"Notifications: {len(n)} sent, {n.ok.mean():.0%} delivered to ntfy; "
                     f"LLM wording used {n.used_llm.mean():.0%}, LLM time median {n.llm_ms.median() / 1000:.1f} s "
                     f"(max {n.llm_ms.max() / 1000:.1f} s); ntfy send median {n.send_ms.median():.0f} ms")
        lines.append("(prayers and forecast are cached: they only call the API once a day / hour, so their times are ~0 ms)")
        lines.append(f"Ratings: {len(rated)} rated, {(rated.rating == 'up').sum()} useful, "
                     f"{(rated.rating == 'down').sum()} not useful")

    # ---------- 5. figure: uptime strip
    t0, t1 = f.t.min().floor("h"), f.t.max().ceil("h")
    fig, ax = plt.subplots(figsize=(11, 2.6))
    streams = [("Radar", f.t)]
    w = q(EXT_DB, "SELECT polled_at FROM weather"); tr = q(EXT_DB, "SELECT DISTINCT polled_at FROM trains")
    for name, d_ in [("Weather API", w), ("Trains API", tr)]:
        if len(d_):
            streams.append((name, pd.to_datetime(d_.polled_at, utc=True).dt.tz_convert("Europe/London").dt.tz_localize(None)))
    for i, (name, ts) in enumerate(streams):
        ts = ts.sort_values()
        ts = ts[(ts >= t0) & (ts <= t1)]
        lim = pd.Timedelta(seconds=GAP_S if name == "Radar" else 900)
        brk = np.flatnonzero(ts.diff().to_numpy()[1:] > lim.to_timedelta64())
        starts = np.r_[0, brk + 1]; ends = np.r_[brk, len(ts) - 1]
        spans = [(matplotlib.dates.date2num(ts.iloc[a]),
                  matplotlib.dates.date2num(ts.iloc[b]) - matplotlib.dates.date2num(ts.iloc[a])) for a, b in zip(starts, ends)]
        ax.broken_barh(spans, (len(streams) - 1 - i - 0.35, 0.7), color=[ORANGE, "#00b894", "#9aa0a6"][i])
    for _, g in gaps[gaps.minutes > 180].iterrows():
        label = next((v for k, v in CAUSES.items() if str(g["from"]).startswith(k)), "")
        mid = g["from"] + (g["to"] - g["from"]) / 2
        narrow = g.minutes < 15 * 60
        others_on = len(streams) > 1 and ((streams[1][1] > g["from"]) & (streams[1][1] < g["to"])).sum() > 10
        if others_on:                                   # only the radar stopped: label its own row
            ax.text(matplotlib.dates.date2num(mid), len(streams) - 1, label, ha="center", va="center",
                    fontsize=7.5, color="#555555")
        else:
            ax.text(matplotlib.dates.date2num(mid), (len(streams) - 1) / 2, label, ha="center", va="center",
                    fontsize=8, color="#555555", rotation=90 if narrow else 0)
    for t, label in [(pd.Timestamp(ROTATED_AT), "radar rotated"), (wifi_from, "USB → Wi-Fi")]:
        ax.axvline(matplotlib.dates.date2num(t), color="#333333", lw=0.8, ls="--")
        ax.text(matplotlib.dates.date2num(t), len(streams) - 0.45, label, fontsize=7.5, ha="center", va="bottom",
                color="#333333", bbox=dict(fc="white", ec="none", pad=1))
    ax.set_yticks(range(len(streams)), [s_[0] for s_ in streams][::-1])
    ax.set_ylim(-0.5, len(streams) - 0.1)
    ax.xaxis.set_major_locator(matplotlib.dates.DayLocator())
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%a %d"))
    ax.set_xlim(matplotlib.dates.date2num(t0), matplotlib.dates.date2num(t1))
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title(f"When each stream was logging (radar uptime {up:.0%}); every long gap was the laptop, not the sensor",
                 fontsize=10, loc="left")
    fig.tight_layout(); fig.savefig(f"{OUT}/e4_uptime.png", dpi=200); plt.close(fig)

    # ---------- 6. figure: where the delay goes (you do something -> watch buzzes)
    wifi = link[link.link.str.startswith("Wi-Fi")]
    frame_s = (wifi.frame_interval_ms.iloc[0] if len(wifi) else 89) / 1000
    stages = [("radar frame", frame_s),
              ("Wi-Fi", (wifi.delay_jitter_median_ms.iloc[0] if len(wifi) else 2) / 1000 + 0.005),
              ("logger saves (every 10 frames)", 10 * frame_s / 2),
              ("MIRA: wait for the minute to finish", MIRA_MINUTE_S / 2),
              ("MIRA: next check (every 30 s)", MIRA_LOOP_S / 2),
              ("LLM writes the message", n.llm_ms.median() / 1000 if len(n) else 14),
              ("ntfy to phone", n.send_ms.median() / 1000 if len(n) else 0.7)]
    cols = ["#f47230", "#f8a66f", "#9aa0a6", "#257de0", "#7fb2ee", "#7a4ee3", "#00b894"]
    total = sum(v for _, v in stages)
    fig, ax = plt.subplots(figsize=(11, 2.3))
    left = 0
    for (name, v), c in zip(stages, cols):
        ax.barh(0, v, left=left, color=c, height=0.5, edgecolor="white", lw=0.8)
        if v / total > 0.08:
            ax.text(left + v / 2, 0, f"{name}\n{v:.0f} s", ha="center", va="center", fontsize=8.5, color="white")
        left += v
    small = [f"{name} {v * 1000:.0f} ms" if v < 1 else f"{name} {v:.1f} s" for name, v in stages if v / total <= 0.08]
    ax.text(0, -0.42, "Too small to see: " + " · ".join(small), fontsize=8, va="top", color="#555555")
    ax.set_xlim(0, total * 1.02); ax.set_ylim(-0.6, 0.35)
    ax.set_yticks([]); ax.set_xlabel("Seconds (typical)")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_title(f"From a change in the room to the watch buzzing: about {total:.0f} s typical "
                 f"(up to {MIRA_MINUTE_S + MIRA_LOOP_S + (n.llm_ms.max() / 1000 if len(n) else 30):.0f} s)",
                 fontsize=10, loc="left")
    fig.tight_layout(); fig.savefig(f"{OUT}/e4_delay.png", dpi=200); plt.close(fig)
    lines.append(f"Typical delay from a change in the room to the watch: {total:.0f} s "
                 f"(MIRA's minute-by-minute processing {MIRA_MINUTE_S / 2 + MIRA_LOOP_S / 2:.0f} s, LLM "
                 f"{stages[5][1]:.0f} s, everything else {total - stages[3][1] - stages[4][1] - stages[5][1]:.1f} s)")

    open(f"{OUT}/e4_summary.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nGaps:\n{gaps.to_string(index=False)}\n\nLink:\n{link.to_string(index=False)}")
    print(f"\nSaved to {OUT}/")


if __name__ == "__main__":
    main()