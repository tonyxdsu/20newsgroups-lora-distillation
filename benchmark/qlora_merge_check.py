"""Why did merging the QLoRA adapter into its 4-bit model lose 14 points, and how can a QLoRA model be merged?

    ~/venvs/cs423/bin/python -u qlora_merge_check.py                 (the 4B run: about 20 minutes, 9 GB of GPU memory)
    ~/venvs/cs423/bin/python -u qlora_merge_check.py --model Qwen/Qwen3-Embedding-8B \
        --adapter qwen8b_qlora_lr1e-4_seed423 --no-16-bit --out qlora_merge_check_8b
                                                                     (the 8B run: about 10 minutes, 7 GB)

In "Inference benchmark.ipynb", peft's merge_and_unload() on the 4-bit model took the 4B from 78.07 to 64.38. A merge
there means: dequantize W, add LoRA's update dW = (alpha / r) B A, and quantize the sum to 4 bits again.

Part 1, every LoRA layer, no forward passes. For each of the 252 matrices:
  - how big dW is next to W, and next to the error that quantizing W makes in the first place;
  - how many of the weights' 4-bit codes change when W + dW is quantized again (a weight whose code doesn't change
    gets back exactly the value it had: its part of dW is gone);
  - how much the change that does survive looks like dW (cosine similarity);
  - the same for a merge into 16-bit weights, where the sum is rounded to bfloat16 instead.
Part 2, test accuracy of the trained QLoRA model (seed 423) in other forms, with the benchmark's batches:
  - the 4-bit model with LoRA left out, under the trained head: what's left if the adapter is deleted;
  - a 16-bit copy of the 4-bit weights with LoRA beside W: the same numbers as the 4-bit model, stored in bfloat16,
    so it should score what the 4-bit model scores;
  - that copy with LoRA merged into it: the merge that keeps the trained model, at the price of 16-bit memory;
  - the original bfloat16 weights with LoRA merged: what "merge into the full-precision model" gives, although the
    adapter was trained on top of the 4-bit weights.
Results: the printed table (qlora_merge_check.txt) and qlora_merge_check.json.
"""
import argparse
import gc
import json
import os
import time
from pathlib import Path

import bitsandbytes.functional as BF
import numpy as np
import torch
import torch.nn as nn
from peft import PeftModel
from safetensors import safe_open
from sklearn.datasets import fetch_20newsgroups
from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig

HERE = Path(__file__).resolve().parent
CKPT = Path(os.environ.get("A2_CHECKPOINTS", Path.home() / "a2_checkpoints"))
p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen3-Embedding-4B")
p.add_argument("--adapter", default="qwen4b_qlora_lr1e-4_seed423", help="a folder in ~/a2_checkpoints written by the QLoRA notebook")
p.add_argument("--layers-only", action="store_true", help="part 1 only")
p.add_argument("--no-16-bit", action="store_true",
               help="part 2 without the forms that hold the model in bfloat16, which the 8B is too big for on 16 GB")
p.add_argument("--posts", type=int, default=None, help="score only the first N test posts (a quick try)")
p.add_argument("--out", default="qlora_merge_check")
args = p.parse_args()
folder = CKPT / args.adapter
device = "cuda"
lora_settings = json.loads((folder / "adapter_config.json").read_text())   ## what peft saved next to the adapter
SCALE = lora_settings["lora_alpha"] / lora_settings["r"]                      ## alpha / r = 32 / 16
results = {"model": args.model, "adapter": args.adapter}


## Quantizes a matrix the way bitsandbytes' Linear4bit does when the model loads (NF4, blocks of 64, double
## quantization), and returns what the layer then multiplies by: the dequantized matrix, and the 4-bit codes.
def to_4bit_and_back(W):                                    ## W: (d_out, d_in), bfloat16
    packed, state = BF.quantize_4bit(W, blocksize=64, compress_statistics=True, quant_type="nf4")
    ## packed: (d_out * d_in / 2, 1) uint8, two codes per byte. Split each byte into its two 4-bit codes.
    codes = torch.stack([packed.flatten() >> 4, packed.flatten() & 15], dim=1).flatten()   ## (d_out * d_in,)
    return BF.dequantize_4bit(packed, state).float(), codes   ## (d_out, d_in) float32, and the codes


# ---- Part 1: every LoRA layer ----
## The adapter: 252 A's (r, d_in) and 252 B's (d_out, r). The base weights are read one matrix at a time from the
## model's files, so the whole model never has to be in memory.
with safe_open(folder / "adapter_model.safetensors", "pt") as f:
    lora = {k: f.get_tensor(k) for k in f.keys()}
snapshot = Path(args.model) if Path(args.model).exists() else None
if snapshot is None:   ## a Hugging Face name: find its files in the download cache, without going online
    from huggingface_hub import snapshot_download
    snapshot = Path(snapshot_download(args.model, allow_patterns=["*.safetensors"], local_files_only=True))
where = {}             ## weight name -> the file that holds it
for shard in sorted(snapshot.glob("*.safetensors")):
    with safe_open(shard, "pt") as f:
        where.update({k: shard for k in f.keys()})

rows = []
for a_name in sorted(k for k in lora if "lora_A" in k):     ## e.g. base_model.model.layers.0.self_attn.q_proj.lora_A.weight
    layer_name = a_name.removeprefix("base_model.model.").removesuffix(".lora_A.weight")   ## layers.0.self_attn.q_proj
    with safe_open(where[layer_name + ".weight"], "pt") as f:
        W = f.get_tensor(layer_name + ".weight").to(device)                  ## (d_out, d_in) bfloat16, as downloaded
    A = lora[a_name].to(device).float()                                        ## (16, d_in)
    B = lora[a_name.replace("lora_A", "lora_B")].to(device).float()            ## (d_out, 16)
    dW = (B @ A) * SCALE                                                       ## (d_out, d_in): LoRA's update
    Wq, codes = to_4bit_and_back(W)                                            ## what the frozen 4-bit layer multiplies by
    Wm, codes_merged = to_4bit_and_back((Wq + dW).to(torch.bfloat16))          ## peft's merge: add, quantize again
    survived = Wm - Wq                                                         ## the change the merge really made
    W16 = (Wq + dW).to(torch.bfloat16).float()                                 ## the same sum, rounded to bfloat16 instead
    rows.append({
        "matrix": layer_name.split(".")[-1],
        "update_vs_weight": (dW.norm() / Wq.norm()).item(),                    ## |dW| / |W|: how big the update is
        "quantization_error_vs_weight": ((W.float() - Wq).norm() / W.float().norm()).item(),
        "codes_unchanged": (codes == codes_merged).float().mean().item(),      ## share of weights that got their old value back
        "survived_vs_update": (survived.norm() / dW.norm()).item(),
        "cosine_survived_update": torch.nn.functional.cosine_similarity(survived.flatten(), dW.flatten(), dim=0).item(),
        "bf16_error_vs_update": ((W16 - Wq - dW).norm() / dW.norm()).item(),   ## what rounding to bfloat16 loses instead
        "cosine_bf16_update": torch.nn.functional.cosine_similarity((W16 - Wq).flatten(), dW.flatten(), dim=0).item(),
    })
    del W, A, B, dW, Wq, Wm, survived, W16, codes, codes_merged

keys = [k for k in rows[0] if k != "matrix"]
mean = {k: float(np.mean([r[k] for r in rows])) for k in keys}
print(f"{args.model}, adapter {args.adapter}: {len(rows)} LoRA layers\n")
print(f"{'matrix':10s} {'|dW| / |W|':>11s} {'4-bit error':>12s} {'codes that':>11s} {'|survived|':>11s} {'cosine of':>12s} {'bf16 error':>11s} {'cosine,':>9s}")
print(f"{'':10s} {'':>11s} {'/ |W|':>12s} {'stay':>11s} {'/ |dW|':>11s} {'survived, dW':>12s} {'/ |dW|':>11s} {'bf16':>9s}")
for matrix in ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "all"]:
    m = mean if matrix == "all" else {k: float(np.mean([r[k] for r in rows if r["matrix"] == matrix])) for k in keys}
    print(f"{matrix:10s} {m['update_vs_weight']:11.4f} {m['quantization_error_vs_weight']:12.4f} {m['codes_unchanged'] * 100:10.3f}% "
          f"{m['survived_vs_update']:11.2f} {m['cosine_survived_update']:12.3f} {m['bf16_error_vs_update']:11.3f} {m['cosine_bf16_update']:9.3f}")
print(f"\nLoRA's update is {mean['update_vs_weight'] * 100:.1f}% of the weights' size; quantizing the weights to 4 bits moved them by "
      f"{mean['quantization_error_vs_weight'] * 100:.1f}%. Quantizing W + dW again leaves "
      f"{mean['codes_unchanged'] * 100:.2f}% of the weights exactly where they were.")
results["layers"] = {"count": len(rows), "mean": mean,
                     "by_matrix": {m: {k: float(np.mean([r[k] for r in rows if r["matrix"] == m])) for k in keys}
                                   for m in sorted({r["matrix"] for r in rows})}}
(HERE / f"{args.out}.json").write_text(json.dumps(results, indent=1))
if args.layers_only:
    raise SystemExit

# ---- Part 2: test accuracy in other forms ----
INSTRUCTION = "Instruct: Classify the given Usenet newsgroup post by the newsgroup it was posted to\nQuery:"
test = fetch_20newsgroups(subset="test", remove=("headers", "footers", "quotes"))
keep = [i for i, doc in enumerate(test.data) if len(doc) > 0][:args.posts]
texts, y_test = [test.data[i] for i in keep], np.array(test.target)[keep]   ## 7,370 strings, (7370,)
tokenizer = AutoTokenizer.from_pretrained(args.model)
ids = tokenizer([INSTRUCTION + t for t in texts], truncation=True, max_length=512)["input_ids"]   ## 7,370 lists of token ids
lengths = np.array([len(s) for s in ids])
## The benchmark's batches: posts sorted by length, at most 8,192 tokens per batch with the padding
order, batches, i = np.argsort(lengths, kind="stable"), [], 0
while i < len(order):
    j = i + 1
    while j < len(order) and (j - i + 1) * lengths[order[j]] <= 8192:
        j += 1
    batches.append(order[i:j])
    i = j
## The predictions the QLoRA notebook saved for this run, to count how many each form changes
saved = HERE.parent / "sweeps" / "probs" / f"{args.adapter}_last_test.npy"
trained_pred = np.load(saved).argmax(axis=1)[:len(keep)] if saved.exists() else None   ## (7370,)


## The notebooks' model: a linear head on each post's last token
class QwenClassifier(nn.Module):
    def __init__(self, qwen):
        super().__init__()
        self.qwen = qwen
        self.head = nn.Linear(qwen.config.hidden_size, 20)   ## weight (20, D)

    def forward(self, input_ids, attention_mask):            ## both (N, T)
        hidden = self.qwen(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state   ## (N, T, D)
        last = attention_mask.sum(dim=1) - 1                  ## (N,): where each post's <|endoftext|> is
        return self.head(hidden[torch.arange(len(last), device=hidden.device), last])   ## (N, D) -> (N, 20)


## Scores one form of the model on the test posts and adds its row. qwen: the body, with or without LoRA.
def score(label, qwen):
    model = QwenClassifier(qwen)
    model.head.load_state_dict(torch.load(folder / "head.pt"))   ## the trained head, in every form
    model.head.to(device)
    model.eval()
    weights_gb = torch.cuda.memory_allocated() / 1e9
    pred = np.zeros(len(ids), dtype=int)
    start = time.perf_counter()
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for idx in batches:
            T = max(len(ids[k]) for k in idx)
            input_ids = torch.full((len(idx), T), tokenizer.pad_token_id)   ## (N, T), padded on the right
            mask = torch.zeros((len(idx), T), dtype=torch.long)
            for row, k in enumerate(idx):
                input_ids[row, :len(ids[k])] = torch.tensor(ids[k])
                mask[row, :len(ids[k])] = 1
            pred[idx] = model(input_ids.to(device), mask.to(device)).argmax(dim=1).cpu().numpy()   ## (N,)
    seconds = time.perf_counter() - start
    acc = float((pred == y_test).mean() * 100)
    changed = None if trained_pred is None else int((pred != trained_pred).sum())
    results.setdefault("forms", []).append({"form": label, "test_acc": round(acc, 2), "posts_per_second": round(len(ids) / seconds, 1),
                                            "weights_gb": round(weights_gb, 2), "predictions_changed": changed})
    print(f"{label:62s} acc {acc:.2f} | {len(ids) / seconds:5.1f} posts/s | weights {weights_gb:.2f} GB"
          + ("" if changed is None else f" | {changed} predictions differ from the trained model's"), flush=True)
    (HERE / f"{args.out}.json").write_text(json.dumps(results, indent=1))


def free():
    gc.collect()
    torch.cuda.empty_cache()


print()
quant_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                  bnb_4bit_compute_dtype=torch.bfloat16)

## 1. The 4-bit model with no LoRA at all, under the trained head
qwen = AutoModel.from_pretrained(args.model, quantization_config=quant_config, torch_dtype=torch.bfloat16, device_map={"": 0})
score("4-bit weights, LoRA left out", qwen)
del qwen
free()
if args.no_16_bit:
    raise SystemExit

## 2. A 16-bit copy of the 4-bit weights: every matrix that bitsandbytes would quantize is replaced by its dequantized
##    values, stored in bfloat16. Same numbers as the 4-bit model, four times the memory, no dequantizing per forward pass.
qwen = AutoModel.from_pretrained(args.model, torch_dtype=torch.bfloat16).to(device)
n_copied = 0
with torch.no_grad():
    for module in qwen.modules():
        if isinstance(module, nn.Linear):                       ## the 252 projection matrices: what load_in_4bit quantizes
            module.weight.copy_(to_4bit_and_back(module.weight)[0].to(torch.bfloat16))
            n_copied += 1
print(f"(replaced {n_copied} matrices by their dequantized 4-bit values)")
qwen = PeftModel.from_pretrained(qwen, folder)                  ## the trained A's and B's beside each matrix
score("16-bit copy of the 4-bit weights, LoRA beside W", qwen)
qwen = qwen.merge_and_unload()                                  ## W + (alpha/r) B A, rounded to bfloat16
score("16-bit copy of the 4-bit weights, LoRA merged", qwen)
del qwen
free()

## 3. The weights as downloaded, in bfloat16, with LoRA merged: the adapter never saw these exact weights in training
qwen = PeftModel.from_pretrained(AutoModel.from_pretrained(args.model, torch_dtype=torch.bfloat16).to(device), folder)
qwen = qwen.merge_and_unload()
score("original bfloat16 weights, LoRA merged", qwen)
