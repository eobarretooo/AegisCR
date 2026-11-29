"""Export a policy checkpoint (bc_policy.pt / ppo_policy.pt) to the ONNX file the live agent loads.
  python scripts/export_policy.py --pt runs/ppo_v1/ppo_policy.pt --out runs/ppo_v1/ppo_policy.onnx
The sample input comes from one shard of the IL dataset; prints the SHA-256 of the exported file.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default="runs/il_aegis_v1")
    args = ap.parse_args()

    import torch

    from aegiscr.decision.onnx_policy import export_onnx
    from aegiscr.decision.policy_net import EntityAttentionPolicy, to_tensors
    from aegiscr.training.bc_trainer import make_batch
    from aegiscr.training.il_dataset import load_files, shard_files

    model = EntityAttentionPolicy()
    model.load_state_dict(torch.load(args.pt, map_location="cpu"))
    batch, _ = make_batch(load_files(shard_files(args.data)[:1]), [0])
    path = export_onnx(model.eval(), args.out, to_tensors(batch))
    print("onnx", path, hashlib.sha256(Path(path).read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
