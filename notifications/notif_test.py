import requests

TOPIC = "mira_siot_7g5k09ba"

def notify(message, title="MIRA", priority="default", tags=""):
    requests.post(f"https://ntfy.sh/{TOPIC}", data=message.encode("utf-8"),
                  headers={"Title": title, "Priority": priority, "Tags": tags}, timeout=10)

if __name__ == "__main__":
    notify("Systems online. Try not to look so surprised.", tags="robot")