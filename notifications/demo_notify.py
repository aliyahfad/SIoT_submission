r"""Send a MIRA notification on cue, for filming re-enacted scenes. Not part of MIRA itself:
nothing is logged, and the buttons do nothing, so your real evaluation data stays clean.

Run from the notifications folder:
    python demo_notify.py desk 10       desk-break message in 10 seconds
    python demo_notify.py ready 10      "Heading out?" with a train 14 min from now
    python demo_notify.py missed 10     "Missed it" for that same train
Train times are worked out from the clock, so the scene is consistent on screen.
"""
import sys
import time
from datetime import datetime, timedelta

import requests

from mira import CMD_TOPIC, TOPIC   # same topics as MIRA, read from .env


def round5(t):
    return t + timedelta(minutes=(5 - t.minute % 5) % 5, seconds=-t.second, microseconds=-t.microsecond)


def main():
    kind = sys.argv[1] if len(sys.argv) > 1 else "desk"
    delay = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    now = datetime.now()

    msgs = {
        "desk": ("Desk check", "hourglass",
                 "75 minutes at the desk. The chair has started to take your shape."),
        "ready": ("Heading out?", "steam_locomotive",
                  f"Next train 10:32, on time, in 16 min. "
                  "Rain chance 70%. Take the umbrella - unless you'd like to be drenched."),
        "missed": ("Missed it", "snail",
                   f"The 10:32 has left without you. The 10:45 is still believing in you."),
    }
    title, tags, msg = msgs[kind]
    for s in range(delay, 0, -1):
        print(f"\rSending '{title}' in {s} s ", end="", flush=True)
        time.sleep(1)
    # buttons look real; taps send "demo", which MIRA ignores
    actions = f"http, Useful, https://ntfy.sh/{CMD_TOPIC}, method=POST, body=demo, clear=true; " \
              f"http, Not useful, https://ntfy.sh/{CMD_TOPIC}, method=POST, body=demo, clear=true"
    if kind == "desk":
        actions = f"http, Snooze 30m, https://ntfy.sh/{CMD_TOPIC}, method=POST, body=demo, clear=true; " + actions
    requests.post(f"https://ntfy.sh/{TOPIC}", data=msg.encode("utf-8"), timeout=10,
                  headers={"Title": title, "Tags": tags, "Priority": "high" if kind != "desk" else "default",
                           "Actions": actions})
    print(f"\rSent: {title}: {msg}")


if __name__ == "__main__":
    main()