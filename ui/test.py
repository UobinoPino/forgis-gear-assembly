import json, requests
for line in requests.get("http://127.0.0.1:8000/events", stream=True).iter_lines(chunk_size=1):  # chunk_size=1: each message at once
    if line.startswith(b"data: "):
        msg = json.loads(line[6:])
        if msg.get("command") == "start":  # signals pass through here too: they have no "command"
            print(msg["plate"]["u"], msg["plate"]["v"], msg["tcp_pose"])
