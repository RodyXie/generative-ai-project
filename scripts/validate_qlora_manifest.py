"""Check a finished QLoRA manifest before any development smoke test.

The trainer writes one summary object, not 4450 per-example records.
Completion is rows == 4450 plus the adapter files saved after that epoch.
"""
import json
import sys
from pathlib import Path

EXPECTED_ROWS = 4450
PROMPT_SHA256 = "f2df78c04d878e9be7f319766a29f312a44845ddce9d1cf75a8aab5980ea4d17"


def validate(manifest_path, adapter_dir):
    path = Path(manifest_path)
    adapter = Path(adapter_dir)
    errors = []
    if not path.is_file():
        return [f"manifest missing: {path}"]
    try:
        manifest = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        return [f"manifest is not JSON: {exc}"]
    if not isinstance(manifest, dict):
        return ["manifest must be one JSON object"]
    if manifest.get("rows") != EXPECTED_ROWS:
        errors.append(f"rows is {manifest.get('rows')}, expected {EXPECTED_ROWS}")
    if manifest.get("prompt_sha256") != PROMPT_SHA256:
        errors.append("prompt_sha256 does not match c-draft-v1")
    if manifest.get("contexts") != ["full4k", "gold"]:
        errors.append("contexts are not full4k and gold")
    if not (adapter / "adapter_config.json").is_file():
        errors.append("adapter_config.json is missing")
    weights = adapter / "adapter_model.safetensors"
    if not weights.is_file() or weights.stat().st_size < 1024:
        errors.append("adapter weights are missing or empty")
    return errors


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: validate_qlora_manifest.py MANIFEST ADAPTER_DIR")
    errors = validate(sys.argv[1], sys.argv[2])
    if errors:
        print("\n".join(errors))
        raise SystemExit(1)
    print("manifest ok")


if __name__ == "__main__":
    main()
