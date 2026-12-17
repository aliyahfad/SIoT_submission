# SIoT_submission
# MIRA: Camera-Free Room Assistant (DESE71003 Sensing & IoT)

Code and sample data for the coursework report *MIRA: Measuring the Accuracy–Privacy Trade-off of Camera-Free Sensing for a Home Assistant*.

An HLK-LD2450 mmWave radar on an ESP32 tracks position in a room and sends HMAC-signed frames over Wi-Fi to a laptop. **MIRA** turns those positions, together with weather, train and prayer-time data, into short notifications on a phone and watch. An Intel RealSense L515 LiDAR was used only in the experiments, as a comparison sensor.

- **Report:** submitted PDF (see the cover page for the video link)
- **Video:** [link on the cover page]

## Repository layout

```
radar/                    ESP32 firmware (PlatformIO, Arduino framework)
  src/main.cpp            reads LD2450 frames on UART2, signs them (HMAC-SHA256), sends UDP
  include/secrets_example.h   copy to secrets.h and fill in (gitignored)
logger.py                 external data logger: weather (Open-Meteo), trains (Rail Data Marketplace), prayer times
radar_logger_wifi.py      radar logger: receives UDP frames, checks tag and replay, saves to SQLite
radar_logger.py           earlier USB-serial version, used before 14 Dec
notifications/
  mira.py                 the assistant: zones, rules, holds, local LLM wording, ntfy push, replay mode
  live_view.py            live floor-plan view of the radar position
  demo_notify.py          sends a single notification on cue (used for filming)
  room.csv                floor plan geometry
zones_home.csv            zone polygons used by MIRA and E3
e1_accuracy_test/         E1: session recorder, camera labelling, analysis, filter tests
e2_privacy_test/          E2: activity-inference attack, prayer-schedule attack, sensor snapshot
e3_diary_test/            E3: radar against the self-kept diary
e4_system_test/           E4: uptime, USB vs Wi-Fi link, delay, notification evaluation
floor_plan.py, week_overview.py   report figures (floor plan, data streams)
sample_data/              small extracts of the logged data (the full databases are not published)
```

Each experiment folder has a `results/` folder with the CSVs and figures used in the report.

## Requirements

- Python 3.11
- `pip install -r requirements.txt`
- LiDAR scripts only (E1 recording, E2 snapshot): Intel RealSense SDK 2.54.2 and `pyrealsense2==2.54.2`. These were run in a separate virtual environment (`lidar-env`, not included).
- MIRA's message wording: [Ollama](https://ollama.com) running locally with `ollama pull llama3.2:3b`. If Ollama isn't running, MIRA sends fixed fallback text instead.
- Firmware: VS Code with PlatformIO, ESP32 dev board.

## Setup

1. **Secrets.** Nothing secret is in this repo.
   - `radar/include/secrets.h` (copy `secrets_example.h`): `WIFI_SSID`, `WIFI_PASS`, `LAPTOP_IP`, `UDP_PORT` (5005) and `HMAC_KEY`.
   - `.env` in the repo root: `RADAR_HMAC_KEY` (same key as the ESP32), `NTFY_TOPIC` and `NTFY_CMD_TOPIC`.
   - Environment variables: `RDM_API_KEY` (Rail Data Marketplace) and `PRAYER_API_KEY` (London Prayer Times).
2. **Wiring.** LD2450 5V to ESP32 5V, GND to GND, LD2450 TX to GPIO16, LD2450 RX to GPIO17 (UART2, 256000 baud). See Appendix A of the report.
3. **Flash the ESP32** from `radar/` with PlatformIO (Upload).
4. **Paths.** The scripts expect the repo at `C:\SIoT\SIoT_submission` (set as `ROOT` / `DB_PATH` near the top of each script). Change these if you clone elsewhere.

## Running the system

Run each in its own terminal from the repo root:

```bash
python logger.py                       # external APIs every 5 min -> siot_external.db
python radar_logger_wifi.py            # radar frames over Wi-Fi -> siot_radar.db  (add "serial" for USB)
python notifications/mira.py           # live notifications
python notifications/live_view.py      # optional: live floor-plan view
```

MIRA options:

```bash
python notifications/mira.py --dry            # print notifications instead of sending
python notifications/mira.py --replay 2026-12-15   # replay a logged day through the rules
python notifications/mira.py --test           # send one test notification
```

## Reproducing the experiments

| Experiment | Command | Output |
|---|---|---|
| E1 record (LiDAR env) | `lidar-env\Scripts\python e1_accuracy_test\e1_session.py` | `e1_data/session_*/` |
| E1 label camera ground truth | `python e1_accuracy_test\e1_label.py <session folder>` | labels in the session folder |
| E1 analysis | `python e1_accuracy_test\e1_analysis.py <session folder>` | errors, zone accuracy, delay |
| E1 filters | `python e1_accuracy_test\e1_filters.py <session folder>` | median / Kalman comparison |
| E2 Test 1 | `python e2_privacy_test\e2_privacy.py <session folder>` | `results/e2_attacks.csv`, confusion matrices |
| E2 Test 2 | `python e2_privacy_test\e2_routine.py` | `results/e2_routine.csv`, permutation plot |
| E2 snapshot (LiDAR env) | `e2_snapshot.py`, then `e2_snapshot.py --plot <snapshot folder>` | sensor comparison figure |
| E3 | `python e3_diary_test\e3_diary.py` | `results/` timelines, zones, presence |
| E4 | `python e4_system_test\e4_system.py` | `e4_results/` uptime, link, delay, notifications |

E1 used session `session_20261213_0051` (after the radar was remounted). E2–E4 need the full databases, which are not published; `sample_data/` shows their format.

## Data and privacy

- The full radar and API databases stay on the laptop. Only small samples are published.
- Camera (RGB) frames were used only to label E1 ground truth and were deleted afterwards. RGB images, depth backgrounds and `.npy`/`.npz` files are gitignored.
- No keys, passwords or notification topics are in the code; see Setup.
- Diary not published for privacy

## AI use

Generative AI (Claude) was used to help with code, analysis and report drafting; see the AI usage statement in the report.