"""Does LoRA get a gradient after peft's prepare_model_for_kbit_training? A 20-second check on a tiny 4-bit Qwen3.

    ~/venvs/cs423/bin/python kbit_helper_check.py      (needs a GPU: bitsandbytes' 4-bit layers only run there)

Most QLoRA tutorials call the helper between loading the 4-bit model and get_peft_model. With this project's versions
(peft 0.22.0, transformers 4.53.2) and the helper's default arguments, no LoRA matrix gets a gradient, and nothing
fails: the head still trains, so the loss still falls. Why:
  - The helper turns gradient checkpointing on and leaves the implementation to transformers.
  - transformers 4.53 defaults to the older "reentrant" implementation. It runs each layer's forward pass without
    recording it, and replays it during the backward pass only if one of the layer's inputs requires a gradient.
  - Layer 1's input is the output of the frozen embedding table, which doesn't require one. So layer 1's output doesn't
    either, nor does any later layer's, and no gradient reaches any LoRA matrix.
  - The helper adds the fix (a hook that marks the embedding output as requiring a gradient) only when it's called
    with use_reentrant=True spelled out.
The QLoRA notebook skips the helper and asks for the newer implementation, use_reentrant=False, which has no such
condition. This script runs four setups on the same tiny model and prints, for each: how many B matrices got a gradient
at step 1, what the loss did over 30 steps on one batch, and the embedding table's precision afterwards.
"""
import tempfile
import warnings

import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoConfig, AutoModel, BitsAndBytesConfig

N_CLASSES, VOCAB = 20, 1000

## A tiny Qwen3 with random weights, written to a temporary folder: 2 layers, 64-d vectors, the real model's layout
## (4 query heads of 16, 2 key/value heads, a 128-d feed-forward layer). Nothing is downloaded.
folder = tempfile.mkdtemp()
config = AutoConfig.for_model("qwen3", hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                              num_key_value_heads=2, head_dim=16, vocab_size=VOCAB)
torch.manual_seed(0)
AutoModel.from_config(config).to(torch.bfloat16).save_pretrained(folder)

## The QLoRA notebook's 4-bit settings
quant_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                  bnb_4bit_compute_dtype=torch.bfloat16)


## The notebooks' model: a linear head on the last token's vector
class QwenClassifier(nn.Module):
    def __init__(self, qwen):
        super().__init__()
        self.qwen = qwen
        self.head = nn.Linear(qwen.config.hidden_size, N_CLASSES)   ## weight (20, 64)

    def forward(self, input_ids, attention_mask):   ## both (N, T)
        hidden = self.qwen(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state   ## (N, T, 64)
        return self.head(hidden[:, -1])              ## no padding in this check, so the last position: (N, 64) -> (N, 20)


def build(setup):
    torch.manual_seed(0)   ## the same random A's and head in every setup
    qwen = AutoModel.from_pretrained(folder, quantization_config=quant_config, torch_dtype=torch.bfloat16, device_map={"": 0})
    if setup == "helper, default arguments":
        qwen = prepare_model_for_kbit_training(qwen)
    elif setup == "helper, use_reentrant=True spelled out":
        qwen = prepare_model_for_kbit_training(qwen, activation_checkpointing_kwargs={"use_reentrant": True})
    elif setup == "helper, use_reentrant=False":
        qwen = prepare_model_for_kbit_training(qwen, activation_checkpointing_kwargs={"use_reentrant": False})
    else:   ## "no helper, use_reentrant=False": what the QLoRA notebook does
        qwen.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lora_config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = QwenClassifier(get_peft_model(qwen, lora_config))   ## 7 matrices x 2 layers = 14 LoRA layers
    model.head.to("cuda")
    return model


## One batch of random "posts", used for every step: 8 posts of 24 tokens, and a random class for each
torch.manual_seed(1)
input_ids = torch.randint(0, VOCAB, (8, 24), device="cuda")    ## (8, 24)
attention_mask = torch.ones_like(input_ids)                    ## (8, 24): no padding
labels = torch.randint(0, N_CLASSES, (8,), device="cuda")      ## (8,)


## How many of these tensors have a gradient with at least one nonzero number
def with_gradient(tensors):
    return sum(t.grad is not None and bool((t.grad != 0).any()) for t in tensors)


for setup in ["helper, default arguments", "helper, use_reentrant=True spelled out", "helper, use_reentrant=False",
              "no helper, use_reentrant=False (the QLoRA notebook)"]:
    model = build(setup)
    model.train()   ## gradient checkpointing is only active in training mode
    B = [p for name, p in model.named_parameters() if "lora_B" in name]   ## 14 tensors
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    losses, messages = [], set()
    for step in range(30):
        optimizer.zero_grad()
        with warnings.catch_warnings(record=True) as caught:   ## collect warnings instead of printing them
            warnings.simplefilter("always")
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = nn.functional.cross_entropy(model(input_ids, attention_mask).float(), labels)
            loss.backward()
        messages |= {str(w.message) for w in caught if "requires_grad" in str(w.message)}
        if step == 0:
            b_at_step_1, head_at_step_1 = with_gradient(B), with_gradient([model.head.weight])
        optimizer.step()
        losses.append(loss.item())
    moved = sum(bool((p != 0).any()) for p in B)   ## B starts at zero, so a B that's still all zeros never trained
    print(f"{setup}\n"
          f"  step 1: {b_at_step_1} of {len(B)} B matrices have a gradient; the head has one: {bool(head_at_step_1)}\n"
          f"  loss over 30 steps: {losses[0]:.3f} -> {losses[-1]:.3f}; B matrices that changed: {moved} of {len(B)}\n"
          f"  embedding table: {model.qwen.get_input_embeddings().weight.dtype}; PyTorch's warning: {sorted(messages) or 'none'}\n")
    del model, optimizer
    torch.cuda.empty_cache()
