"""Stage 1 behavioural cloning: build IL_Replay rows (CPU, local) and/or train EntityAttentionPolicy on them (GPU).
  python scripts/train_bc.py build --out runs/il_aegis_v1 --matches 2000
  python scripts/train_bc.py train --data runs/il_aegis_v1 --out runs/bc_v1 --device cuda --epochs 6
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", required=True)
    b.add_argument("--matches", type=int, default=2000)
    b.add_argument("--start", type=int, default=0)
    b.add_argument("--decision-ms", type=int, default=250)
    b.add_argument("--data-dir", default=None)
    b.add_argument("--wait-keep", type=float, default=0.25)
    b.add_argument("--workers", type=int, default=1)
    b.add_argument("--worker", type=int, default=0)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--device", default="cpu")
    t.add_argument("--epochs", type=int, default=6)
    t.add_argument("--batch-size", type=int, default=256)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--max-steps", type=int, default=None)
    t.add_argument("--export-onnx", action="store_true")
    t.add_argument("--stream", action="store_true", help="read shards in blocks (data larger than RAM; subfolders included)")
    args = ap.parse_args()

    if args.cmd == "build":
        from aegiscr.training.il_dataset import DEFAULT_DATA_DIR, build

        print(build(args.out, args.matches, data_dir=args.data_dir or DEFAULT_DATA_DIR, decision_ms=args.decision_ms,
                    wait_keep=args.wait_keep, start=args.start, workers=args.workers, worker=args.worker))
        return

    from aegiscr.training.bc_trainer import BCConfig, train, train_streaming
    from aegiscr.training.il_dataset import load, load_files, shard_files

    cfg = BCConfig(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, max_steps=args.max_steps, device=args.device)
    if args.stream:
        model, history = train_streaming(args.data, args.out, cfg)
        data = load_files(shard_files(args.data)[:1])  # one shard: the ONNX export only needs a sample input
    else:
        data = load(args.data)
        print(f"{len(data['action'])} rows, {int((data['action'] > 0).sum())} plays")
        model, history = train(data, args.out, cfg)
    print(json.dumps(history[-1], indent=1))
    if args.export_onnx:


        from aegiscr.decision.onnx_policy import export_onnx
        from aegiscr.decision.policy_net import to_tensors
        from aegiscr.training.bc_trainer import make_batch

        batch, _ = make_batch(data, [0])
        path = export_onnx(model.cpu().float(), Path(args.out) / "bc_policy.onnx", to_tensors(batch))
        import hashlib

        print("onnx", path, hashlib.sha256(path.read_bytes()).hexdigest())



if __name__ == "__main__":
    main()
