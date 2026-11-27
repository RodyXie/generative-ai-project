#!/bin/bash
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
scripts="$root/scripts"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
export FAKE_AWS_DIR="$tmp"
export PATH="$tmp:$PATH"
export EC2_CLIENT_IP="203.0.113.8"
export AWS_GPU_KEY="$tmp/key"
printf 'not-a-real-key\n' > "$AWS_GPU_KEY"
cp "$scripts/tests/fake-aws" "$tmp/aws"
cp "$scripts/tests/fake-ssh" "$tmp/ssh"
chmod +x "$tmp/aws" "$tmp/ssh"

one_instance() {
  local state="$1" ip="$2"
  cat > "$tmp/instances.json" <<JSON
{"Reservations":[{"Instances":[{
  "InstanceId":"i-test",
  "State":{"Name":"$state"},
  "PublicIpAddress":"$ip",
  "PrivateIpAddress":"10.0.0.5",
  "PublicDnsName":"ec2-203-0-113-9.compute-1.amazonaws.com",
  "InstanceType":"g5.xlarge",
  "Placement":{"AvailabilityZone":"us-east-1a"},
  "VpcId":"vpc-test",
  "SubnetId":"subnet-test",
  "SecurityGroups":[{"GroupId":"sg-test"}],
  "IamInstanceProfile":null
}]}]}
JSON
}

cat > "$tmp/sg.json" <<'JSON'
{"SecurityGroups":[{"GroupId":"sg-test","IpPermissions":[{"IpProtocol":"tcp","FromPort":22,"ToPort":22,"IpRanges":[{"CidrIp":"203.0.113.8/32"}]}]}]}
JSON

one_instance running 203.0.113.50
out="$("$scripts/ec2-connect.sh" echo remote)"
printf '%s\n' "$out" | grep -q ssh-ok
grep -q 'ubuntu@203.0.113.50' "$tmp/ssh-args"
if grep -q '3.89.120.142' "$tmp/ssh-args"; then exit 1; fi
echo "pass connect uses api address"

rm -f "$tmp/ssh-args"
one_instance stopped 203.0.113.50
set +e
"$scripts/ec2-connect.sh" echo remote >"$tmp/stopped.out" 2>"$tmp/stopped.err"
code=$?
set -e
[ "$code" = 3 ]
[ ! -f "$tmp/ssh-args" ] || ! grep -q ubuntu@ "$tmp/ssh-args"
echo "pass stopped does not ssh"

rm -f "$tmp/ssh-args"
cat > "$tmp/sg.json" <<'JSON'
{"SecurityGroups":[{"GroupId":"sg-test","IpPermissions":[]}]}
JSON
one_instance running 203.0.113.50
set +e
"$scripts/ec2-connect.sh" echo remote >"$tmp/sg.out" 2>"$tmp/sg.err"
code=$?
set -e
[ "$code" = 2 ]
grep -q '203.0.113.8/32' "$tmp/sg.err"
if grep -q '0.0.0.0/0' "$tmp/sg.err"; then exit 1; fi
[ ! -f "$tmp/ssh-args" ]
echo "pass missing rule is reported and not applied"

cat > "$tmp/instances.json" <<'JSON'
{"Reservations":[{"Instances":[{"InstanceId":"i-1","State":{"Name":"running"},"SecurityGroups":[]},{"InstanceId":"i-2","State":{"Name":"running"},"SecurityGroups":[]}]}]}
JSON
set +e
"$scripts/ec2-diagnose.sh" >"$tmp/many.out" 2>"$tmp/many.err"
code=$?
set -e
[ "$code" = 4 ]
echo "pass duplicate names fail"

python3 - <<'PY'
import json, subprocess, sys
from pathlib import Path
script = Path("scripts/train_watch_decide.py")
cases = [
    ({"process_alive": True, "log_age_sec": 30, "gpu_util": 90, "manifest_rows": None}, "healthy"),
    ({"process_alive": True, "log_age_sec": 300, "gpu_util": 10, "manifest_rows": None}, "slow"),
    ({"process_alive": True, "log_age_sec": 1200, "gpu_util": 0, "manifest_rows": None}, "stalled"),
    ({"process_alive": False, "log_age_sec": 10, "gpu_util": 0, "manifest_rows": 4450}, "completed"),
    ({"process_alive": False, "log_age_sec": 10, "gpu_util": 0, "manifest_rows": None}, "exited"),
]
for payload, state in cases:
    result = subprocess.run([sys.executable, str(script)], input=json.dumps(payload), text=True, capture_output=True, check=True)
    got = json.loads(result.stdout)
    assert got["state"] == state, got
    assert got["restart"] is False
print("pass watchdog never restarts")
PY

work="$tmp/manifest-work"
mkdir -p "$work/adapter"
python3 - <<PY
import json
from pathlib import Path
root = Path("$work")
manifest = {
  "rows": 10,
  "prompt_sha256": "f2df78c04d878e9be7f319766a29f312a44845ddce9d1cf75a8aab5980ea4d17",
  "contexts": ["full4k", "gold"],
}
(root / "manifest.json").write_text(json.dumps(manifest))
(root / "adapter" / "adapter_config.json").write_text("{}")
(root / "adapter" / "adapter_model.safetensors").write_bytes(b"x" * 2048)
PY
set +e
python3 "$scripts/validate_qlora_manifest.py" "$work/manifest.json" "$work/adapter" >"$tmp/bad.out" 2>"$tmp/bad.err"
code=$?
set -e
[ "$code" = 1 ]
python3 - <<PY
import json
from pathlib import Path
path = Path("$work/manifest.json")
data = json.loads(path.read_text())
data["rows"] = 4450
path.write_text(json.dumps(data))
PY
python3 "$scripts/validate_qlora_manifest.py" "$work/manifest.json" "$work/adapter" >/dev/null
rm "$work/adapter/adapter_model.safetensors"
set +e
python3 "$scripts/validate_qlora_manifest.py" "$work/manifest.json" "$work/adapter" >"$tmp/noweight.out"
code=$?
set -e
[ "$code" = 1 ]
echo "pass manifest gate"
echo "all connection and watchdog tests passed"
