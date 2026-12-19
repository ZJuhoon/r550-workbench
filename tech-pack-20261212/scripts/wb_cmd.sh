#!/bin/bash
# wb_cmd.sh <action> -- send one command to the running workbench and print its ack.
action="$1"
python3 - "$action" <<'PY'
import json
import sys
import time
import uuid

action = sys.argv[1]
cid = f"cli-{uuid.uuid4().hex[:8]}"
with open("/tmp/r550_workbench_command.json", "w", encoding="utf-8") as fh:
    json.dump({"id": cid, "action": action, "text": ""}, fh)
deadline = time.time() + 20
while time.time() < deadline:
    time.sleep(0.3)
    try:
        with open("/tmp/r550_workbench_command_ack.json", encoding="utf-8") as fh:
            ack = json.load(fh)
    except (OSError, json.JSONDecodeError):
        continue
    if ack.get("id") == cid:
        print(json.dumps(ack, ensure_ascii=False)[:1200])
        break
else:
    print("no ack for", cid)
PY
