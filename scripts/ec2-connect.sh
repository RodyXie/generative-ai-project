#!/bin/bash
# Connect to the current public IPv4 of qasper-lanf-pilot.
# One SSH attempt. Does not start, stop, reboot, or edit security groups.
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/ec2-lib.sh"
ec2_require_tools
[ -f "$AWS_GPU_KEY" ] || ec2_die "SSH private key is missing at $AWS_GPU_KEY" 1

line="$(ec2_lookup)"
IFS=$'\t' read -r instance_id state public_ip _rest <<<"$line"
if [ "$state" != running ]; then
  ec2_die "Instance $instance_id ($AWS_GPU_NAME) is $state. This command does not start it. A stopped g5.xlarge is not billed for GPU time; starting it is." 3
fi
if [ "$public_ip" = "-" ]; then
  ec2_die "Instance $instance_id is running but has no public IPv4. No SSH attempt was made." 5
fi

client="$(ec2_client_ip)"
sgs="$(printf '%s' "$line" | awk -F'\t' '{print $10}')"
allowed=no
first_sg="${sgs%%,*}"
if [ "$sgs" != "-" ]; then
  IFS=',' read -ra groups <<<"$sgs"
  for group in "${groups[@]}"; do
    verdict="$(aws ec2 describe-security-groups --region "$AWS_GPU_REGION" --group-ids "$group" --output json | ec2_parse sg-allows "$client")"
    [ "$(printf '%s' "$verdict" | cut -f1)" = yes ] && allowed=yes
  done
fi
if [ "$allowed" != yes ]; then
  printf '%s\n' "TCP 22 is not allowed from ${client}/32 on the security groups of $instance_id." \
    "No SSH attempt was made, and no rule was changed." \
    "Approve this command to allow only this address:" \
    "aws ec2 authorize-security-group-ingress --region $AWS_GPU_REGION --group-id $first_sg --protocol tcp --port 22 --cidr ${client}/32" >&2
  exit 2
fi

echo "connecting instance=$instance_id public_ipv4=$public_ip client=$client" >&2
exec ssh -i "$AWS_GPU_KEY" \
  -o IdentitiesOnly=yes \
  -o ConnectTimeout=8 \
  -o ConnectionAttempts=1 \
  -o StrictHostKeyChecking=accept-new \
  "${AWS_GPU_USER}@${public_ip}" "$@"
