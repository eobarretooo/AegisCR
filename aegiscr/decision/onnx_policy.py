"""PyTorch -> ONNX export of EntityAttentionPolicy and a CPU runner for live inference.

The export writes ``<name>.onnx`` and ``<name>.json`` (schema version, card vocabulary in index order, input and
output names, parameter count); the runner refuses a model whose vocabulary or schema does not match this code.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence

import numpy as np

from aegiscr.decision.features import INPUT_NAMES, VOCAB_SIZE
from aegiscr.decision.policy_net import MASK_NAMES, OUTPUT_NAMES, parameter_count
from aegiscr.state.assembler import CARD_INDEX

POLICY_SCHEMA_VERSION = "policy-1.0.0"
ALL_INPUTS = INPUT_NAMES + MASK_NAMES


def vocabulary() -> list:
    return ["<pad>"] + [c.value for c, _ in sorted(CARD_INDEX.items(), key=lambda kv: kv[1])]


def export_onnx(model, path: str | Path, sample: Mapping[str, "object"], opset: int = 17) -> Path:
    """sample: torch tensors for every name in ALL_INPUTS, batch dimension first."""
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model = model.eval()
    args = tuple(sample[k] for k in ALL_INPUTS)

    class _Flat(torch.nn.Module):  # ONNX wants positional inputs and a tuple of outputs
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, *xs):
            out = self.m(**dict(zip(ALL_INPUTS, xs)))
            return tuple(out[k] for k in OUTPUT_NAMES)

    with torch.no_grad():
        torch.onnx.export(_Flat(model), args, str(path), input_names=list(ALL_INPUTS), output_names=list(OUTPUT_NAMES),
                          dynamic_axes={k: {0: "batch"} for k in ALL_INPUTS + OUTPUT_NAMES}, opset_version=opset, dynamo=False)
    meta = {"schema_version": POLICY_SCHEMA_VERSION, "vocab_size": int(model.card_embed.num_embeddings), "vocabulary": vocabulary(),
            "inputs": list(ALL_INPUTS), "outputs": list(OUTPUT_NAMES), "parameters": parameter_count(model), "opset": opset}
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return path


class OnnxPolicyRunner:
    def __init__(self, path: str | Path, providers: Optional[Sequence[str]] = None, threads: int = 4) -> None:
        import onnxruntime as ort

        path = Path(path)
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if meta["schema_version"] != POLICY_SCHEMA_VERSION:
            raise ValueError(f"policy schema {meta['schema_version']} != {POLICY_SCHEMA_VERSION}")
        if meta["vocab_size"] < VOCAB_SIZE or meta["vocabulary"][:VOCAB_SIZE] != vocabulary():
            raise ValueError("model card vocabulary does not match aegiscr's CARD_INDEX")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.meta = meta
        self.session = ort.InferenceSession(str(path), sess_options=opts, providers=list(providers or ["CPUExecutionProvider"]))

    def run(self, inputs: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
        feed = {}
        for k in ALL_INPUTS:
            v = np.asarray(inputs[k])
            feed[k] = v.astype(bool) if k in ("entity_mask",) + MASK_NAMES else (v.astype(np.int64) if v.dtype.kind in "iu" else v.astype(np.float32))
        return dict(zip(OUTPUT_NAMES, self.session.run(list(OUTPUT_NAMES), feed)))
