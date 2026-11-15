#!/usr/bin/env bash
# One-time environment setup on an AWS Deep Learning AMI (GPU, PyTorch, Ubuntu 22.04).
# Run from ~/project after uploading code/ and data/:   bash code/aws_setup.sh
set -euo pipefail

echo "== GPU =="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# The Deep Learning AMI ships PyTorch with CUDA in a ready-made environment.
if [ -f /opt/pytorch/bin/activate ]; then
  source /opt/pytorch/bin/activate
else
  echo "!! /opt/pytorch not found. Check the login banner for this AMI's activate command." >&2
  exit 1
fi

echo "== Installing packages (torch is already provided by the AMI) =="
pip install -q "transformers>=4.46,<5" accelerate rank_bm25 numpy

python - <<'EOF'
import torch, transformers
ok = torch.cuda.is_available()
print(f"torch {torch.__version__} | transformers {transformers.__version__}")
print(f"CUDA available: {ok} | GPU: {torch.cuda.get_device_name(0) if ok else '-'}")
EOF

echo "== Data check =="
ls -lh data/processed 2>/dev/null || echo "data/processed missing: run python code/data_prep.py first"
echo "Done. Next time just run: source /opt/pytorch/bin/activate && cd ~/project"
