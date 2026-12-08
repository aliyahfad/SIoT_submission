import requests
from datetime import datetime

TOPIC = "mira_siot_7g5k09ba"
PERSONA = ("You are MIRA, a dry, understated home assistant with a deadpan and sarcastic wit. "
           "Write ONE notification of at most 2 short sentences. "
           "Use only the facts given. Never invent numbers, times or events.")

def phrase(event, facts, fallback):
    facts = {**facts, "current_time": datetime.now().strftime("%H:%M"),
             "day": datetime.now().strftime("%A")}
    prompt = f"{PERSONA}\nEvent: {event}\nFacts: {facts}\nNotification:"
    try:
        r = requests.post("http://localhost:11434/api/generate",
                          json={"model": "llama3.2:3b", "prompt": prompt, "stream": False},
                          timeout=30)
        return r.json()["response"].strip().strip('"')
    except Exception:
        return fallback           # model not running / too slow -> plain message

    

def notify(message, title="MIRA", priority="default", tags=""):
    requests.post(f"https://ntfy.sh/{TOPIC}", data=message.encode("utf-8"),
                  headers={"Title": title, "Priority": priority, "Tags": tags}, timeout=10)


#BEHAVIOUR NUDGES
def desk_too_long(minutes):
    msg = phrase("user has been at the desk a long time",
                 {"minutes_at_desk": minutes},
                 fallback=f"You've been at the desk for {minutes} minutes. Even I take breaks, and I don't have legs.")
    notify(msg, title="Desk check", tags="hourglass")
