#!/bin/bash
# Read-only EC2 and security-group diagnosis. Does not start, stop, reboot, or edit rules.
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/ec2-lib.sh"
ec2_require_tools

line="$(ec2_lookup)"
IFS=$'\t' read -r instance_id state public_ip private_ip public_dns instance_type az vpc subnet sgs profile <<<"$line"
echo "region=$AWS_GPU_REGION"
echo "name=$AWS_GPU_NAME"
echo "instance_id=$instance_id"
echo "state=$state"
echo "public_ipv4=$public_ip"
echo "private_ipv4=$private_ip"
echo "public_dns=$public_dns"
echo "instance_type=$instance_type"
echo "availability_zone=$az"
echo "vpc=$vpc"
echo "subnet=$subnet"
echo "security_groups=$sgs"
echo "iam_instance_profile=$profile"

status="$(aws ec2 describe-instance-status --region "$AWS_GPU_REGION" --instance-ids "$instance_id" --include-all-instances --output json | ec2_parse status)"
IFS=$'\t' read -r system_status instance_status <<<"$status"
echo "system_status=$system_status"
echo "instance_status=$instance_status"

client="$(ec2_client_ip)"
echo "client_public_ipv4=$client"
allowed=no
world=no
first_sg="${sgs%%,*}"
if [ "$sgs" != "-" ]; then
  IFS=',' read -ra groups <<<"$sgs"
  for group in "${groups[@]}"; do
    verdict="$(aws ec2 describe-security-groups --region "$AWS_GPU_REGION" --group-ids "$group" --output json | ec2_parse sg-allows "$client")"
    echo "security_group=$group tcp22_from_client=$(printf '%s' "$verdict" | cut -f1) world_ssh=$(printf '%s' "$verdict" | cut -f2)"
    [ "$(printf '%s' "$verdict" | cut -f1)" = yes ] && allowed=yes
    [ "$(printf '%s' "$verdict" | cut -f2)" = yes ] && world=yes
  done
fi
echo "tcp22_allowed_for_this_client=$allowed"

if [ "$subnet" != "-" ]; then
  route="$(aws ec2 describe-route-tables --region "$AWS_GPU_REGION" --filters "Name=association.subnet-id,Values=$subnet" --output json | ec2_parse route)"
  if [ "$route" != yes ] && [ "$vpc" != "-" ]; then
    route="$(aws ec2 describe-route-tables --region "$AWS_GPU_REGION" --filters "Name=vpc-id,Values=$vpc" "Name=association.main,Values=true" --output json | ec2_parse route)"
  fi
  nacl="$(aws ec2 describe-network-acls --region "$AWS_GPU_REGION" --filters "Name=association.subnet-id,Values=$subnet" --output json | ec2_parse nacl)"
  echo "subnet_default_route_igw=$route"
  echo "nacl_inbound_22=$(printf '%s' "$nacl" | cut -f1)"
  echo "nacl_outbound_ephemeral_or_all=$(printf '%s' "$nacl" | cut -f2)"
fi

ssm="$(aws ssm describe-instance-information --region "$AWS_GPU_REGION" --filters "Key=InstanceIds,Values=$instance_id" --query 'length(InstanceInformationList)' --output text 2>/dev/null || echo error)"
echo "ssm_managed_nodes=$ssm"

if [ "$state" = stopped ]; then
  echo "result=stopped. Starting it would begin g5.xlarge charges. This script does not start it."
  exit 3
fi
if [ "$allowed" != yes ]; then
  echo "result=tcp 22 is not allowed from ${client}/32."
  echo "proposed_command=aws ec2 authorize-security-group-ingress --region $AWS_GPU_REGION --group-id $first_sg --protocol tcp --port 22 --cidr ${client}/32"
  echo "This script does not change the security group. Approve that command before it is run. Port 22 will not be opened to 0.0.0.0/0."
  exit 2
fi
if [ "$public_ip" = "-" ]; then
  echo "result=running but no public IPv4. Direct SSH has no address. SSM was not changed."
  exit 5
fi
echo "result=api says the instance is running and this client is allowed to open tcp 22. That does not prove sshd is answering."
exit 0
