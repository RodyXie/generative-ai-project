"""Decide what a training watchdog may do. It never requests a restart.

The current trainer saves the adapter only after the whole epoch, so a dead
process has no safe resume point.
"""
import json
import sys


def decide(process_alive, log_age_sec, gpu_util, manifest_rows):
    if process_alive:
        if gpu_util is not None and gpu_util >= 50 and log_age_sec <= 180:
            state = "healthy"
        elif log_age_sec <= 600:
            state = "slow"
        else:
            state = "stalled"
        return {"state": state, "restart": False}
    if manifest_rows == 4450:
        return {"state": "completed", "restart": False}
    return {"state": "exited", "restart": False}


def main():
    payload = json.load(sys.stdin)
    print(json.dumps(decide(
        bool(payload["process_alive"]),
        int(payload["log_age_sec"]),
        payload.get("gpu_util"),
        payload.get("manifest_rows"),
    )))


if __name__ == "__main__":
    main()
