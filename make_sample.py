"""Export small samples of the logged data to sample_data/ for the public repo."""
import os, sqlite3, pandas as pd
ROOT = r"C:\SIoT\SIoT_submission"
OUT = os.path.join(ROOT, "sample_data"); os.makedirs(OUT, exist_ok=True)
START = pd.Timestamp("2026-12-15 15:00")          # one hour at the desk; change if you prefer
END = START + pd.Timedelta(hours=1)
r = sqlite3.connect(os.path.join(ROOT, "siot_radar.db"))
pd.read_sql("SELECT * FROM radar WHERE pc_time >= ? AND pc_time < ?", r,
            params=(START.timestamp(), END.timestamp())).to_csv(os.path.join(OUT, "radar_sample_1h.csv"), index=False)
e = sqlite3.connect(os.path.join(ROOT, "siot_external.db"))
pd.read_sql("SELECT * FROM weather ORDER BY polled_at DESC LIMIT 288", e).to_csv(os.path.join(OUT, "weather_sample_1day.csv"), index=False)
pd.read_sql("SELECT * FROM poll_log ORDER BY polled_at DESC LIMIT 300", e).to_csv(os.path.join(OUT, "poll_log_sample.csv"), index=False)
print("written to", OUT)