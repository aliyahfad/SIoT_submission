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
        return fallback           

    

def notify(message, title="MIRA", priority="default", tags=""):
    requests.post(f"https://ntfy.sh/{TOPIC}", data=message.encode("utf-8"),
                  headers={"Title": title, "Priority": priority, "Tags": tags}, timeout=10)

#DAILY ROUTINE
def morning_brief(temp, rain_chance, next_train, train_status, dhuhr):
    msg = phrase("user has just woken up and is ready to start the day; give a short morning brief",
                 {"current_temperature": temp,
                  "chance_of_rain_percent": rain_chance
                  "dhuhr_time": dhuhr},
                 fallback=f"Rise and shine sleepyhead! It's {temp}C, {rain_chance}% chance of rain. Today dhuhr is at {dhuhr}.")
    notify(msg, title="Good Morning!", tags="sunrise")

def getting_ready(next_train, minutes_until, train_status, rain_status):
    msg = phrase("user is getting ready to leave soon",
                 {"next_train_to_blackfriars": next_train,
                  "time_till_next_train": minutes_until
                  "train_status": train_status,
	       "current_rain_status": rain_status}
                 fallback=f"Let's get going now, places to be and people to see! The next train is at {next_train} ({train_status}) in {minutes_until} minutes! Weather currently is {rain_status}")
    notify(msg, title="Let's gooo!", priority="high", tags="shout")

def welcome_home():
    ...

#BEHAVIOUR NUDGES
def desk_too_long(minutes):
    msg = phrase("user has been at the desk a long time",
                 {"minutes_at_desk": minutes},
                 fallback=f"You've been at the desk for {minutes} minutes. Even I take breaks, and I don't have legs.")
    notify(msg, title="Desk check", tags="hourglass")

def lie_in():
    ...


def late_night():
    ...
           
#EXTERNAL ALERTS