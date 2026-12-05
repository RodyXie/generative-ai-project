"""Read EC2 JSON on stdin and print the fields the shell scripts need."""
import json
import sys


def ip_int(ip):
    parts = [int(part) for part in ip.split(".")]
    return (parts[0] << 24) + (parts[1] << 16) + (parts[2] << 8) + parts[3]


def cidr_has(cidr, ip):
    if not cidr or "/" not in cidr:
        return False
    net, bits = cidr.split("/", 1)
    bits = int(bits)
    if bits == 0:
        return True
    shift = 32 - bits
    return (ip_int(ip) >> shift) == (ip_int(net) >> shift)


def nacl_covers_22(entry):
    proto = str(entry.get("Protocol"))
    if proto in ("-1", "all"):
        return True
    if proto != "6":
        return False
    port = entry.get("PortRange") or {}
    return int(port.get("From", -1)) <= 22 <= int(port.get("To", -1))


def main():
    mode = sys.argv[1]
    data = json.load(sys.stdin)
    if mode == "instances":
        rows = []
        for reservation in data.get("Reservations", []):
            rows.extend(reservation.get("Instances", []))
        print(len(rows))
        for row in rows:
            groups = ",".join(group["GroupId"] for group in row.get("SecurityGroups", []))
            profile = (row.get("IamInstanceProfile") or {}).get("Arn") or "-"
            print("\t".join([
                row.get("InstanceId") or "-",
                (row.get("State") or {}).get("Name") or "-",
                row.get("PublicIpAddress") or "-",
                row.get("PrivateIpAddress") or "-",
                row.get("PublicDnsName") or "-",
                row.get("InstanceType") or "-",
                (row.get("Placement") or {}).get("AvailabilityZone") or "-",
                row.get("VpcId") or "-",
                row.get("SubnetId") or "-",
                groups or "-",
                profile,
            ]))
    elif mode == "status":
        checks = data.get("InstanceStatuses") or []
        if not checks:
            print("-\t-")
        else:
            item = checks[0]
            print(f"{item.get('SystemStatus', {}).get('Status', '-')}\t{item.get('InstanceStatus', {}).get('Status', '-')}")
    elif mode == "sg-allows":
        client = sys.argv[2]
        allowed = False
        world = False
        for group in data.get("SecurityGroups", []):
            for perm in group.get("IpPermissions", []):
                proto = perm.get("IpProtocol")
                if proto not in ("tcp", "-1"):
                    continue
                if proto == "tcp":
                    start = perm.get("FromPort", -1)
                    end = perm.get("ToPort", -1)
                    if not (start <= 22 <= end):
                        continue
                for rng in perm.get("IpRanges", []):
                    cidr = rng.get("CidrIp", "")
                    if cidr == "0.0.0.0/0":
                        world = True
                    if cidr_has(cidr, client):
                        allowed = True
        print(("yes" if allowed else "no") + "\t" + ("yes" if world else "no"))
    elif mode == "route":
        igw = any(
            route.get("DestinationCidrBlock") == "0.0.0.0/0" and str(route.get("GatewayId", "")).startswith("igw-")
            for table in data.get("RouteTables", [])
            for route in table.get("Routes", [])
        )
        print("yes" if igw else "no")
    elif mode == "nacl":
        inbound = False
        outbound = False
        for acl in data.get("NetworkAcls", []):
            for entry in acl.get("Entries", []):
                if not nacl_covers_22(entry):
                    continue
                if entry.get("Egress"):
                    outbound = outbound or entry.get("RuleAction") == "allow"
                else:
                    inbound = inbound or entry.get("RuleAction") == "allow"
        print(("yes" if inbound else "no") + "\t" + ("yes" if outbound else "no"))
    else:
        raise SystemExit(f"unknown mode {mode}")


if __name__ == "__main__":
    main()
