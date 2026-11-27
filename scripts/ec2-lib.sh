# Shared lookup for the qasper GPU instance. Source this file; do not execute it.
: "${AWS_GPU_REGION:=us-east-1}"
: "${AWS_GPU_NAME:=qasper-lanf-pilot}"
: "${AWS_GPU_USER:=ubuntu}"
: "${AWS_GPU_KEY:=$HOME/.ssh/aws-gpu}"

ec2_die() {
  printf '%s\n' "$1" >&2
  exit "${2:-1}"
}

ec2_require_tools() {
  command -v aws >/dev/null 2>&1 || ec2_die "aws CLI is not installed. Install it, then run: aws configure" 127
  command -v python3 >/dev/null 2>&1 || ec2_die "python3 is required to read AWS JSON." 127
  aws sts get-caller-identity --output text >/dev/null 2>&1 \
    || ec2_die "aws CLI has no usable credentials. Run: aws configure   (or aws sso login). No instance API call can succeed until this works." 127
}

ec2_client_ip() {
  if [ -n "${EC2_CLIENT_IP:-}" ]; then
    printf '%s' "$EC2_CLIENT_IP"
    return
  fi
  curl -fsS --max-time 8 https://checkip.amazonaws.com | tr -d '[:space:]'
}

ec2_parse() {
  python3 "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/ec2_parse.py" "$@"
}

ec2_lookup() {
  local raw count
  raw="$(aws ec2 describe-instances --region "$AWS_GPU_REGION" \
    --filters "Name=tag:Name,Values=${AWS_GPU_NAME}" \
              "Name=instance-state-name,Values=pending,running,stopping,stopped" \
    --output json)" || return 1
  count="$(printf '%s' "$raw" | ec2_parse instances | head -n 1)"
  if [ "$count" != 1 ]; then
    ec2_die "Expected exactly one EC2 instance named ${AWS_GPU_NAME} in ${AWS_GPU_REGION}; found ${count}. No change was made." 4
  fi
  printf '%s' "$raw" | ec2_parse instances | tail -n 1
}
