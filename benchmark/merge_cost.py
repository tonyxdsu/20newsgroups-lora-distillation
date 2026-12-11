"""What does merging a LoRA adapter into its frozen weights cost? It's done once, before any prediction.

    ~/venvs/cs423/bin/python -u merge_cost.py        (about 1 minute, 9 GB of GPU memory)

A merge replaces each wrapped layer's weight W by W + (alpha / r) B A, so the model is a plain network again and a
forward pass no longer runs A and B beside W. This script times that step on the GPU for:
  - LoRA RoBERTa-base (72 layers, 32-bit weights) and LoRA Qwen3-Embedding-4B (252 layers, bfloat16 weights), with
    the notebooks' own LoRALinear and the benchmark's merge_lora;
  - the QLoRA adapter of the 4B merged into the original bfloat16 weights with peft's merge_and_unload(). That's the
    merge that works for a QLoRA model (qlora_merge_check.py: merging into the 4-bit weights loses most of the adapter).
It also prints what has to be stored: the adapter's file against the merged model's weights.
The accuracy before and after each merge is in "Inference benchmark.ipynb" and qlora_merge_check.py, not here.
"""
import gc
import json
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
from peft import PeftModel
from transformers import AutoModel

HERE = Path(__file__).resolve().parent
CKPT = Path(os.environ.get("A2_CHECKPOINTS", Path.home() / "a2_checkpoints"))
device = "cuda"
results = []


## The LoRA notebooks' layer: a frozen nn.Linear plus (alpha / r) B A x
class LoRALinear(nn.Module):
    def __init__(self, base, r, alpha):               ## base: the pre-trained layer, whose weight W is (d_out, d_in)
        super().__init__()
        self.base = base
        self.A = nn.Linear(base.in_features, r, bias=False, device=base.weight.device)    ## A: (r, d_in)
        self.B = nn.Linear(r, base.out_features, bias=False, device=base.weight.device)   ## B: (d_out, r)
        self.scale = alpha / r


## The benchmark's merge: every LoRALinear becomes a plain nn.Linear whose weight is W + (alpha/r) B A
def merge_lora(model):
    merged = 0
    with torch.no_grad():
        for parent in list(model.modules()):
            for name, child in list(parent.named_children()):
                if isinstance(child, LoRALinear):
                    W = child.base.weight                                      ## (d_out, d_in)
                    delta = (child.B.weight @ child.A.weight) * child.scale    ## (d_out, r) @ (r, d_in) -> (d_out, d_in)
                    child.base.weight.copy_((W.float() + delta.float()).to(W.dtype))   ## add in 32-bit, store in W's precision
                    setattr(parent, name, child.base)
                    merged += 1
    return merged


## Times one merge. The GPU works asynchronously, so wait for it before reading the clock (as the benchmark does).
def timed(label, merge, adapter_file, model):
    torch.cuda.synchronize()
    start = time.perf_counter()
    layers = merge()
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    adapter_mb = adapter_file.stat().st_size / 1e6
    merged_gb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1e9   ## the body's weights, as stored
    results.append({"model": label, "layers": layers, "merge_seconds": round(seconds, 2),
                    "adapter_mb": round(adapter_mb), "merged_weights_gb": round(merged_gb, 2)})
    print(f"{label:52s} {layers:3d} layers merged in {seconds:5.2f} s | adapter file {adapter_mb:5.0f} MB | "
          f"merged weights {merged_gb:.2f} GB", flush=True)


## 1. LoRA RoBERTa-base: 6 matrices in each of the 12 layers, 32-bit
roberta = AutoModel.from_pretrained("roberta-base", add_pooling_layer=False).to(device)
for layer in roberta.encoder.layer:
    for module, name in [(layer.attention.self, "query"), (layer.attention.self, "key"), (layer.attention.self, "value"),
                         (layer.attention.output, "dense"), (layer.intermediate, "dense"), (layer.output, "dense")]:
        setattr(module, name, LoRALinear(getattr(module, name), 16, 32))
saved = {k.removeprefix("roberta."): v for k, v in torch.load(CKPT / "roberta-lora.pt").items() if k.startswith("roberta.")}
assert not roberta.load_state_dict(saved, strict=False).unexpected_keys       ## the trained A's and B's
timed("LoRA RoBERTa-base (32-bit)", lambda: merge_lora(roberta), CKPT / "roberta-lora.pt", roberta)
del roberta
gc.collect()
torch.cuda.empty_cache()

## 2. LoRA Qwen3-Embedding-4B: 7 matrices in each of the 36 layers, bfloat16
qwen = AutoModel.from_pretrained("Qwen/Qwen3-Embedding-4B", torch_dtype=torch.bfloat16).to(device)
for layer in qwen.layers:
    for module, names in [(layer.self_attn, ["q_proj", "k_proj", "v_proj", "o_proj"]),
                          (layer.mlp, ["gate_proj", "up_proj", "down_proj"])]:
        for name in names:
            setattr(module, name, LoRALinear(getattr(module, name), 16, 32))
file = CKPT / "qwen3-embedding-4b-lora.pt"
saved = {k.removeprefix("qwen."): v for k, v in torch.load(file).items() if k.startswith("qwen.")}
assert not qwen.load_state_dict(saved, strict=False).unexpected_keys
timed("LoRA Qwen3-Embedding-4B (bfloat16)", lambda: merge_lora(qwen), file, qwen)
del qwen
gc.collect()
torch.cuda.empty_cache()

## 3. The QLoRA adapter of the 4B, merged into the original bfloat16 weights by peft
folder = CKPT / "qwen4b_qlora_lr1e-4_seed423"
qwen = AutoModel.from_pretrained("Qwen/Qwen3-Embedding-4B", torch_dtype=torch.bfloat16).to(device)
peft_model = PeftModel.from_pretrained(qwen, folder)
box = {}
def merge_peft():
    box["model"] = peft_model.merge_and_unload()
    return 252
adapter = next(f for f in folder.iterdir() if f.name.startswith("adapter_model"))
timed("QLoRA Qwen3-Embedding-4B, into bfloat16 weights (peft)", merge_peft, adapter, qwen)

(HERE / "merge_cost.json").write_text(json.dumps(results, indent=1))
