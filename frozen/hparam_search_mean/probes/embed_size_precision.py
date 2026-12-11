"""Frozen vectors for the size-vs-precision comparison: Qwen3-Embedding-4B in bfloat16 and in 4 bits, and
Qwen3-Embedding-8B in 4 bits (its bfloat16 weights don't fit on a 16 GB GPU). Each post is read as the LoRA and QLoRA
notebooks read it: instruction B and at most 512 tokens. Batching and pooling are embed_instruction_b.py's.

    ~/venvs/cs423/bin/python -u embed_size_precision.py 4B bf16
    ~/venvs/cs423/bin/python -u embed_size_precision.py 4B 4bit
    ~/venvs/cs423/bin/python -u embed_size_precision.py 8B 4bit

Writes qwen3_{4b,8b}_{bf16,4bit}_512_instrB_last_20ng.npz (0.2 to 0.3 GB each) and a .json with the time and memory
it took, to ~/a2_checkpoints/embeddings, or under $A2_CHECKPOINTS if that is set. lr_size_precision.py reads them."""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.datasets import fetch_20newsgroups
from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig

size, precision = sys.argv[1], sys.argv[2]
assert size in ("4B", "8B") and precision in ("bf16", "4bit")
MODEL = f"Qwen/Qwen3-Embedding-{size}"
OUT_DIR = Path(os.environ.get("A2_CHECKPOINTS", Path.home() / "a2_checkpoints")) / "embeddings"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT = OUT_DIR / f"qwen3_{size.lower()}_{precision}_512_instrB_last_20ng.npz"
INSTRUCTION = "Instruct: Classify the given Usenet newsgroup post by the newsgroup it was posted to\nQuery:"
MAX_LENGTH, TOKENS_PER_BATCH = 512, 8192

tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
start = time.time()
if precision == "4bit":   # the QLoRA notebook's settings
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=torch.bfloat16)
    qwen = AutoModel.from_pretrained(MODEL, quantization_config=quant, torch_dtype=torch.bfloat16, device_map={"": 0})
else:
    qwen = AutoModel.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to("cuda")
qwen.eval()
load_seconds = time.time() - start
weights_gb = torch.cuda.memory_allocated() / 1e9
print(f"{MODEL} in {precision}: loaded in {load_seconds:.0f} s, {weights_gb:.1f} GB", flush=True)


def embed(X):
    """(len(X), hidden size) float32: the last token's vector of each post. Posts go through sorted by length, in
    batches of at most TOKENS_PER_BATCH tokens (padding included), and come back in the original order."""
    texts = [INSTRUCTION + x for x in X]
    lengths = [len(ids) for ids in tok(texts, truncation=True, max_length=MAX_LENGTH)["input_ids"]]
    order, vecs, i = np.argsort(lengths, kind="stable"), np.empty((len(X), qwen.config.hidden_size), np.float32), 0
    while i < len(order):
        j = i + 1
        while j < len(order) and (j - i + 1) * lengths[order[j]] <= TOKENS_PER_BATCH:
            j += 1
        idx = order[i:j]
        batch = tok([texts[k] for k in idx], padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt").to("cuda")
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            vecs[idx] = qwen(**batch, use_cache=False).last_hidden_state[:, -1].float().cpu().numpy()
        i = j
    return vecs, int(sum(lengths))


out, info = {}, {"model": MODEL, "precision": precision, "load_seconds": round(load_seconds, 1),
                 "weights_gb": round(weights_gb, 2)}
for subset in ("train", "test"):
    s = fetch_20newsgroups(subset=subset, remove=("headers", "footers", "quotes"))
    start = time.time()
    out[f"X_{subset}"], tokens = embed([d for d in s.data if d])
    seconds = time.time() - start
    info[subset] = {"posts": len(out[f"X_{subset}"]), "tokens": tokens, "seconds": round(seconds, 1)}
    print(f"{subset}: {out[f'X_{subset}'].shape}, {seconds:.0f} s, {len(out[f'X_{subset}']) / seconds:.0f} posts per second",
          flush=True)
info["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
np.savez(OUT, **out)
OUT.with_suffix(".json").write_text(json.dumps(info, indent=1))
print(f"saved {OUT}; peak GPU memory {info['peak_gb']} GB")
