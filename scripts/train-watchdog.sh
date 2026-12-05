#!/bin/bash
# On-instance status check. Alert only: this trainer cannot resume mid-epoch.
# Do not install the systemd timer until SSH works and this file is on the instance.
set -euo pipefail
root="${QLO_ROOT:-/home/ubuntu/qasper-pilot}"
status_dir="$root/outputs/c"
mkdir -p "$status_dir"
pid_file="$status_dir/qlora-train.pid"
log="$status_dir/qlora-train.log"
manifest="$status_dir/qlora-train/manifest.json"
alive=false
pid=""
if [ -f "$pid_file" ]; then
  pid="$(cat "$pid_file")"
  if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
    alive=true
  fi
fi
age=999999
if [ -f "$log" ]; then
  now="$(date +%s)"
  mtime="$(date -r "$log" +%s 2>/dev/null || stat -c %Y "$log")"
  age="$((now - mtime))"
fi
gpu="null"
if command -v nvidia-smi >/dev/null 2>&1; then
  util="$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -n 1 | tr -d ' ')"
  case "$util" in
    ''|*[!0-9]*) gpu="null" ;;
    *) gpu="$util" ;;
  esac
fi
rows="null"
if [ -f "$manifest" ]; then
  rows="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("rows"))' "$manifest")"
fi
decision="$(python3 "$(cd "$(dirname "$0")" && pwd)/train_watch_decide.py" <<JSON
{"process_alive": $alive, "log_age_sec": $age, "gpu_util": $gpu, "manifest_rows": $rows}
JSON
)"
printf '%s\n' "$decision" > "$status_dir/watch-status.json"
printf '%s %s\n' "$(date -u +%FT%TZ)" "$decision" >> "$status_dir/watch-status.log"
state="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["state"])' "$decision")"
echo "$state"
case "$state" in
  healthy|slow|completed) exit 0 ;;
  *) exit 1 ;;
esac
