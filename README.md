<h1 align="center">How far can one 16 GB GPU go on 20 Newsgroups?</h1>

<p align="center">LoRA and QLoRA on Qwen3-Embedding (4B and 8B), distillation into RoBERTa, and an inference benchmark, all on one consumer GPU.</p>

<p align="center">
  <img alt="PyTorch 2.14" src="https://img.shields.io/badge/PyTorch-2.14-EE4C2C?style=flat-square&logo=pytorch&logoColor=white">
  <img alt="Transformers 4.53" src="https://img.shields.io/badge/Transformers-4.53-1f6feb?style=flat-square&logo=huggingface&logoColor=white">
  <img alt="PEFT: LoRA and QLoRA" src="https://img.shields.io/badge/PEFT-LoRA_%C2%B7_QLoRA-8250df?style=flat-square">
  <img alt="GPU: RTX 5070 Ti, 16 GB" src="https://img.shields.io/badge/GPU-RTX_5070_Ti_%C2%B7_16_GB-76B900?style=flat-square&logo=nvidia&logoColor=white">
  <img alt="Test accuracy: 64.8% to 80.2%" src="https://img.shields.io/badge/test_accuracy-64.8%25_%E2%86%92_80.2%25-2ea44f?style=flat-square">
</p>

<p align="center">
  <a href="#the-task">The task</a> ·
  <a href="#the-journey">The journey</a> ·
  <a href="#what-each-option-costs">Costs</a> ·
  <a href="#compared-with-published-results">Published results</a> ·
  <a href="#how-i-kept-the-numbers-honest">Method</a> ·
  <a href="#caveats">Caveats</a> ·
  <a href="#files">Files</a>
</p>

An extension of Assignment 2 in UBC's CPSC 423 (Natural Language Processing); the assignment's own code isn't included. The assignment classifies baseball vs. hockey posts, where even bag-of-words reaches about 90%. So I moved to all 20 classes with the metadata removed, and pushed accuracy as far as I could under one rule: everything had to run on one consumer GPU (RTX 5070 Ti, 16 GB).

**Result: 64.75% → 80.18%,** from the assignment's frozen RoBERTa + logistic regression (LR) to an ensemble of 3 Qwen3-Embedding-8B models, fine-tuned in 4 bits with QLoRA. The best published result I found on the same posts is 77.75%.

- **The encoder mattered most.** Swapping it gained 10 points. Tuning the classifier on top gained about 1.
- **Fine-tuning helped RoBERTa a lot, and Qwen much less.** A full fine-tune gained RoBERTa 4.8 points. LoRA, the only option for Qwen on this GPU, gained 0.7 over its frozen model, and its ensemble beat the best frozen ensemble by 0.76 ($p = 0.018$).
- **A less accurate teacher taught better.** Distilling into RoBERTa gained nothing from a 78.68% teacher that had memorized its training posts, and 1.64 points from a 77.72% teacher that hadn't.
- **Twice the model bought about a point.** Qwen3-Embedding-8B fits only with its weights stored in 4 bits. On 3-seed means it scored 1.12 above Qwen3-Embedding-4B in 4 bits and 0.75 above it in 16 bits, at 2 to 3 times the 16-bit model's cost per prediction. Its ensemble is my best result, but there's no clear winner: [which model I'd use](#what-each-prediction-costs) depends on the constraints and on what matters most.

![Test accuracy of every model, from the assignment's models at about 64% to QLoRA Qwen3-Embedding-8B at 80.18%](figures/all_results.png)

*Every result, roughly in the order I tried things; group numbers match the steps below. Circle: one run, or the mean of its seeds (3 for trained models, 10 for frozen MLPs). Diamond: their ensemble. ≈: a published number [converted to my test posts](#compared-with-published-results).*

## The task

20 Newsgroups with `remove=('headers', 'footers', 'quotes')`, as [scikit-learn recommends](https://scikit-learn.org/stable/datasets/real_world.html#the-20-newsgroups-text-dataset), since the metadata gives the class away. The standard split is by date. Without empty posts: 11,096 train, 7,370 test (1 point = 74 posts).

## The journey

"Frozen" means the encoder's weights stay fixed and only a classifier on top trains.

**1. Baseline: about 64.** The assignment's four models land within a point of each other, from Naive Bayes (64.08) to frozen RoBERTa + LR (64.75).

**2. Tune frozen RoBERTa: 68.33.** The assignment's spaCy pipeline shows RoBERTa only the first 128 tokens of each post. Reading 512 gained 1.7 points ($p = 2 \times 10^{-8}$), more than any LR tuning (at most 0.4, not significant). A tuned MLP reached 68.33. The representation was a bottleneck, not just the classifier.

**3. Swap the encoder: 77.39.** Frozen Qwen3-Embedding-4B + LR scored 10 points above frozen RoBERTa + LR, with no encoder weight trained. I picked it for its [MTEB leaderboard](https://huggingface.co/spaces/mteb/leaderboard) rank and because it fits in 16 GB. Newer alone didn't help: [ModernBERT](https://arxiv.org/abs/2412.13663) peaked at 66.28, below the older RoBERTa. [RoBERTa](https://arxiv.org/abs/1907.11692) was pre-trained to fill in masked words, so nothing asked its `<s>` to summarize a post. [Qwen3-Embedding](https://arxiv.org/abs/2506.05176) is an LLM trained further on over 150M text pairs to make its last token that summary. On the assignment's own task, Qwen + LR scores 95.24, vs. 91.25 for the assignment's model.

**4. Tune Qwen's input: 78.97.** Reading 2,048 tokens instead of 512 barely helped, because the errors are in short posts: in CV, 41% of posts up to 64 tokens were wrong, vs. about 10% of those over 512. A better instruction ("Classify the given Usenet newsgroup post by the newsgroup it was posted to"), with [thread-grouped tuning](#how-i-kept-the-numbers-honest), gained 0.85 on an MLP ensemble ($p = 0.004$).

**5. Fine-tune RoBERTa: 73.13.** Training all 125M weights gained about 5 points over frozen, but stayed 5 below frozen Qwen. A better starting representation beat fine-tuning a weaker one.

**6. LoRA: 78.67, ensemble 79.73.** A full fine-tune of Qwen's 4 billion weights would need about 68 GB: 16 bytes per weight (32-bit weight, gradient, AdamW's two averages), plus activations. LoRA ([Hu et al. 2022](https://arxiv.org/abs/2106.09685)) freezes them and trains small low-rank matrices beside them: rank 16 on all 7 projection matrices of all 36 layers, 0.8% of the weights, 9.6 GB peak.
- **It helped, by under a point.** On average a run scores 0.67 above frozen + LR, and the ensemble leads the frozen ensemble by 0.76 ($p = 0.018$).
- **LoRA wasn't the limit, at least on RoBERTa,** where a full fine-tune fits. LoRA tied it (73.29 vs. 73.13) training 2.6% of the weights, and its ensemble was better (75.07 vs. 73.93, $p = 0.0004$), since its seeds disagree more.
- **Tuning moved nothing.** Qwen's learning rate and RoBERTa's rank each moved the 3-seed mean by under 1 point, while the seed alone moved a run by up to 1.2. Ensembling 3 seeds gained more: 1.1 to 1.8 points.

**7. Distill Qwen into RoBERTa: 74.77, ensemble 75.29.** Can a model with 1/32 of the weights inherit Qwen's edge? Distillation ([Hinton et al. 2015](https://arxiv.org/abs/1503.02531)) trains a student on the teacher's full probability distribution, whose small probabilities say what a post resembles: a Mac hardware post is more like PC hardware than hockey.
- **LoRA Qwen as the teacher: no effect** at any temperature I tried ($T = 2$: 73.15, $T = 4$: 73.44, vs. 73.13 plain). It had memorized the posts it was labeling (98.2% right), so at $T \le 2$ its soft labels were nearly the hard ones. At $T = 4$ they were softer, but spread evenly over the wrong classes, so they said little about what a post resembles.
- **Frozen Qwen + LR as the teacher: +1.64** (ensembles: $p = 10^{-5}$). Each post's label came from an LR fitted on the other 9 folds. This teacher is a point *less* accurate, which fits [Cho & Hariharan 2019](https://arxiv.org/abs/1910.01348)'s "more accurate teachers often don't make good teachers", though the two also differ in calibration and input length.
- **Controls.** [Label smoothing](https://arxiv.org/abs/1512.00567) at the teacher's average softness gained nothing (−0.04), so the gain is the teacher's information, not softer targets. The same LR on its own training posts did about as well (+1.52): it's regularized enough to get only 88% of them right. A more accurate frozen Qwen + MLP teacher taught no better (+1.19, $p = 0.23$).

**8. Twice the model, in 4 bits (QLoRA): 79.42, ensemble 80.18.** Qwen3-Embedding-8B's weights take 15 GB in bfloat16, so step 6's LoRA doesn't fit. QLoRA ([Dettmers et al. 2023](https://arxiv.org/abs/2305.14314)) stores the frozen weights in 4 bits each and trains the same LoRA on top: 7.2 GB peak, less than the 4B needed in 16 bits. Size and precision change together, so the control is the 4B in 4 bits.
- **My prediction, written first: a wall,** within 1 point of the 4B. Qwen's own MTEB classification scores go up 4.1 from the 0.6B to the 4B, then 0.6 to the 8B.
- **Against step 6's 4B, it held: +0.75** on the 3-seed means (79.42 vs. 78.67). The gain is consistent, since every 8B run beat every 4B run, but it's under the 1 point I'd said would count. The ensembles are 0.45 apart ($p = 0.16$).
- **At equal precision, it didn't: +1.12.** The 4B in 4 bits scored 78.30, so the size is worth 1.12 (0.68 to 1.55 by seed; ensembles 1.08, $p = 0.0008$), just over my bar. The 4 bits cost the 4B 0.37 (ensembles 0.63, $p = 0.018$). So the 0.75 splits into +1.12 for the size and −0.37 for the 4 bits. With LR on frozen vectors, where no training recipe is involved, the size gains 0.60 and 4 bits cost nothing (78.02 vs. 78.03).
- **Blending both sizes: 80.62.** Averaging the 4B's and the 8B's ensembles gains another 0.44 ($p = 0.036$), for six models' cost. The 8B repeats 82% of the 4B ensemble's errors, so there's little left for a blend to fix.

## What each option costs

| Option | Weights trained | Peak GPU memory | Time | Test: mean / ensemble |
|---|---|---|---|---|
| Frozen Qwen3-Embedding-4B + LR | classifier only | 9.3 GB | one encoding pass (18 min at 512 tokens), then seconds | 78.00 |
| LoRA Qwen3-Embedding-4B | 33M of 4,022M | 9.6 GB* | 49 min per run | 78.67 / 79.73 |
| Full fine-tune of Qwen3-Embedding-4B | all 4,022M | about 68 GB* (estimated) | doesn't fit, not run | |
| Fine-tuned RoBERTa-base | all 125M | 5.2 GB | 7 min per run | 73.13 / 73.93 |
| LoRA RoBERTa-base | 3.3M of 125M | 5.1 GB | 8 min per run | 73.29 / 75.07 |
| Distilled RoBERTa-base | all 125M | 5.2 GB | 8 min per run, plus the teacher | 74.77 / 75.29 |
| QLoRA Qwen3-Embedding-4B, 4-bit | 33M of 4,022M | 4.2 GB* | 58 min per run | 78.30 / 79.10 |
| QLoRA Qwen3-Embedding-8B, 4-bit | 44M of 7,567M | 7.2 GB* | 90 min per run | 79.42 / 80.18 |

\* With gradient checkpointing, which reruns each layer's forward pass during backpropagation instead of storing its activations. LoRA Qwen doesn't fit on the target GPU without it, and it adds training time.

### What each prediction costs

Training is paid for once, a prediction every time. [The benchmark](benchmark/Inference%20benchmark.ipynb) times each trained model on the 7,370 test posts, in batches of up to 8,192 tokens and one post at a time, and re-checks its accuracy as timed.

**First, a one-time step: merging the adapter.** LoRA trains two small matrices, $A$ and $B$, beside each frozen matrix $W$. Merging adds their product into $W$ once, $W \leftarrow W + \frac{\alpha}{r}BA$, so the model is a plain network again and a prediction no longer runs $A$ and $B$.

| | LoRA beside $W$ | Merged into $W$ |
|---|---|---|
| LoRA RoBERTa-base | 1.0 ms per post in batches, 12 ms one at a time | 0.7 ms, 5 ms |
| LoRA Qwen3-Embedding-4B, bfloat16 | 31 ms, 50 ms | 26 ms, 34 ms |

The merge takes under half a second and changes under 1% of the predictions, but a merged 4B is a full 8 GB copy of the weights, where its adapter is a 132 MB file ([`merge_cost.py`](benchmark/merge_cost.py)).

**A QLoRA adapter can't be merged.** Added to a 4-bit $W$, the sum has to be rounded to 4 bits again, which is 16 levels. LoRA's update is about 1% of the weights' size, far smaller than the gap between two levels, so 99.6% of the weights round back to where they were, and the 4B falls from 78.07 to 64.38 ([measured](benchmark/qlora_merge_check.py)). So the 4-bit models run $A$ and $B$ beside $W$ at every prediction, which costs 14 to 18% of their batch speed.

**Then, every prediction.** Each model in its fastest form that keeps its accuracy: merged, except the two 4-bit models.

![For each trained model: test accuracy, milliseconds per post in batches and one at a time, and GPU memory for the weights](figures/prediction_cost.png)

*Accuracy is the mean of 3 seeds. Both times are per post, on one scale. Speeds are linear scale, plain PyTorch on the same GPU, so read the ratios, not the absolute speeds.*

- **RoBERTa is 38 times faster than the 4B in batches, but only 6 times faster for one post,** where its 5 ms is nearly all overhead.
- **4 bits save memory, and cost time mostly for single posts.** The 4-bit 4B takes about a third of the memory and loses 0.37 points. Two things slow it. Dequantizing $W$ at every prediction costs 1% in batches and 59% for one post, since it's the same work for 1 token as for 8,192. Running $A$ and $B$ beside $W$ costs the rest.
- **The 8B costs 2 to 3 times what the 4B does:** twice as long in batches, and 3.2 times as long for one post. An ensemble of three 4Bs scores 0.3 above one 8B (79.73 vs. 79.42) and takes about as long for one post (103 vs. 108 ms), but three merged copies are 24 GB. Sharing one copy of the weights, which fits in 16 GB, it takes 151 ms.

**What I'd use:** there's no clear winner. Every option trades something away, so the choice depends on the constraints and on what matters most:
- **Training time: frozen Qwen3-Embedding-4B + LR** (78.00). It needs one encoding pass and then seconds, where a LoRA run takes 49 minutes to gain under a point.
- **Accuracy: the 8B in 4 bits** (79.42). That's 0.75 points above the 4B in bfloat16, for 2 to 3 times the time per prediction. Its 3-seed ensemble (80.18) costs 3 times that again.
- **GPU memory: also the 8B in 4 bits.** It takes 5.3 GB to run and 7.2 GB to train, less than the 4B in bfloat16 (8.1 and 9.6 GB), and it's more accurate. Below that, the 4B in 4 bits (3.0 and 4.2 GB, 78.30).
- **Latency or throughput: the distilled RoBERTa** (74.77). It's 6 to 38 times faster than the 4B, for about 4 points. In between is LoRA Qwen3-Embedding-4B in bfloat16, merged (78.67): a third of the 8B's time for one post, for 0.75 points less.

## Compared with published results

Only results on the same task: all 20 classes, headers, footers and quotes removed, standard split. I found two papers. Both keep the 162 empty test posts, which can't be predicted much better than chance, so I converted their numbers to my 7,370 posts: exactly where per-post predictions are published, otherwise estimated (≈). Moreo et al.'s micro-F1 equals accuracy on single-label data.

| Source | Model | As reported | On my posts |
|---|---|---|---|
| [Sada et al. 2026](https://arxiv.org/abs/2609.13185) | LoRA Qwen3-8B chat model (4-bit, attention only, 256 tokens) | 76.3 | 77.75 |
| | Kimi-K2 (1T weights), zero-shot, first 500 posts | 76.4 | 77.33 (494 posts) |
| | Complement Naive Bayes, TF-IDF bigrams | 71.2 | ≈72.7 |
| [Moreo et al. 2021](https://doi.org/10.1007/s10618-020-00735-3) | CNN on GloVe + word-class embeddings | 71.7 | ≈73.2 |
| | Fine-tuned BERT-base | 69.5 | ≈70.9 |
| **This project** | QLoRA Qwen3-Embedding-8B (4-bit): mean of 3 / ensemble | | **79.42 / 80.18** |
| | LoRA Qwen3-Embedding-4B: mean of 3 / ensemble | | 78.67 / 79.73 |
| | Distilled RoBERTa-base: mean of 3 / ensemble | | 74.77 / 75.29 |

- **Sada et al.'s LoRA, post by post:** it's the closest setup to step 8, a LoRA on a 4-bit 8B Qwen3. Each of my 8B runs leads by 1.5 to 1.8 ($p < 0.0001$), and the three ensembled lead by 2.4 ($p = 5 \times 10^{-12}$). But their paper asks whether Naive Bayes should be retired, so that run is an untuned reference point. It also fine-tunes the Qwen3-8B chat model, not Qwen3-Embedding.
- **Kimi-K2 may be just as good, with no training:** my ensemble scores 80.36 on its 494 posts ($p = 0.12$), too few to separate them.
- **A tuned bag-of-words is level with a fine-tuned RoBERTa** (≈72.7 vs. 73.13), so the assignment's Naive Bayes undersells classical models.

**Results that beat mine keep the metadata:** fine-tuned RoBERTa-base on full posts, 86.8 ([Scherp et al. 2026](https://arxiv.org/abs/2204.03954)); fully fine-tuned Llama-3-70B on full posts, 91.9 on 8 A100s ([Zhao et al. 2025](https://arxiv.org/abs/2412.08587), preprint); bag-of-words + SVM with only the headers removed, 80.1 ([Arras et al. 2017](https://arxiv.org/abs/1612.07843)).

**I tested this.** With [the same fine-tuning recipe](fine-tuned/Fine-tuned%20Roberta%20Full%20Posts.ipynb) on full posts, RoBERTa-base scores 86.20 on my 7,370 test posts, vs. 73.13 stripped. On all 7,532 posts it scores 86.10, within a point of Scherp et al.'s 86.8, so nearly all of the gap is the data, not the fine-tuning. The 162 posts that are empty once stripped hold only metadata, yet score 81.48, against about 5% by chance: the metadata leaks the class.

## How I kept the numbers honest

- **Test came last.** Settings were chosen by CV or on a dev set. For the trained models, the decision rule was written down first: under 1 point on the 3-seed mean counts as no effect.
- **Random CV folds leak threads.** 65% of dev posts had a thread-mate in training, vs. 32% of test posts. That inflated CV by about 3 points (81.5 random, 78.8 grouped, 77.7 test), so I grouped folds by thread.
- **A $p = 0.0001$ win that wasn't real.** One LoRA run at lr 2e-4 scored 79.88, 1.19 points above the same seed at 1e-4. Two more seeds gained 0.35 and 0.01, so the setting barely helps. McNemar's test asks whether two trained models differ on these posts, not whether a setting helps across seeds.
- **Results picked using test aren't headlines.** I ran those extra seeds because 2e-4 had done well on test, so the graph's 80.56 is labeled "picked using test" and isn't my headline result.
- **The same seed, a different model.** The benchmark needed saved weights, so I repeated four runs with their seeds unchanged. Their test accuracy moved by 0.1 to 0.6 points, and the two LoRA Qwen runs agree on only 91.5% of the test posts: GPU training isn't deterministic unless it's forced to be. That's why a single run's lead of under a point doesn't count here.

## Caveats

- **Qwen may have seen this dataset.** It isn't in Qwen3-Embedding's documented training data, but that list ends in "etc." and the data isn't public. If it trained on these labels, frozen Qwen vs. RoBERTa isn't like-for-like.
- **No full fine-tune of Qwen,** so I can't say whether LoRA fell short there or fine-tuning of any kind adds little.
- **The 8B never ran in bfloat16,** which doesn't fit, so what 4 bits cost it is inferred from the 4B.

## Files

- `frozen/` (steps 2 to 4): one notebook per encoder, the classifier searches (`hparam_search/`, `hparam_search_mean/`) and one-off checks such as the significance tests and step 8's frozen size-against-precision check (`hparam_search_mean/probes/`). The embedding caches (up to 189 MB each) aren't committed; the notebooks write them.
- `fine-tuned/`, `lora/`, `distilled/` (steps 5 to 8): one notebook per experiment, plus the distillation teachers' logits. LoRA is about 15 lines of plain PyTorch in the LoRA notebooks. The QLoRA notebook uses `peft` and `bitsandbytes`, checks that `peft`'s LoRA computes what those 15 lines do, and quantizes one block of weights by hand.
- `benchmark/`: the inference benchmark and its results, `merge_cost.py`, which times the merge itself, and `qlora_merge_check.py`, which shows why the QLoRA adapter can't be merged into 4-bit weights.
- `sweeps/`: the multi-seed runs. `sweep.py` (RoBERTa fine-tune) and `sweep_qwen_lora.py` are scripts; the other runs come from the notebooks, which `run_notebook.py` runs with other settings (a seed, or the 4B in place of the 8B). `sweep.jsonl` and `sweep_logs/` hold the run history and `probs/` each run's predictions; model weights aren't committed. `summarize.py` scores them, e.g. `python sweeps/summarize.py --final qwen_lora_lr1e-4 --select last`, and `compare.py` compares two sets of runs post by post.
- `figures/`: the graphs above and the scripts that draw them (`make_all_results.py`, `make_prediction_cost.py`). `piazza_results.png` (from `make_piazza_results.py`) is a shorter version for a class post.
- `fine-tuning-results.md`: every number, protocol and decision rule for steps 5 to 8 (long).
