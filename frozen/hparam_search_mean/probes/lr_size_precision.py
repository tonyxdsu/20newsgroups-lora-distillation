"""Does a bigger frozen model help, and what do 4 bits cost? LR on the frozen vectors that embed_size_precision.py
wrote: Qwen3-Embedding-4B in bfloat16, the 4B in 4 bits, and the 8B in 4 bits, all at 512 tokens with instruction B.

    ~/venvs/cs423/bin/python -u lr_size_precision.py      (CPU only; about 10 minutes per feature set)

For each feature set, as lr_search.py --group-by-thread does: C and input scaling are chosen by 5-fold CV on train,
with folds that keep each thread in one fold; the best is refit on all of train and scored on test once. The C grid
stops at 0.1 (lr_search.py's goes to 1000): the best C for Qwen's vectors has always been 0.01 or less.
Then:
  - 4B bfloat16 vs. 4B 4-bit: what quantization costs, with no training recipe involved.
  - 4B 4-bit vs. 8B 4-bit: what the size gains.
  - How far apart the bfloat16 and 4-bit vectors of the same post are (cosine similarity).
  - A learning curve: test accuracy when the LR is fitted on 1/8, 1/4, 1/2 and all of the training posts.
Results: size_precision.json and the printed table (size_precision.txt)."""
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn import metrics
from sklearn.model_selection import StratifiedGroupKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))   # lr_search.py and search_mean.py are one folder up
from lr_search import cv_grid, fit, labels
from search_mean import thread_subjects

EMB = Path(os.environ.get("A2_CHECKPOINTS", Path.home() / "a2_checkpoints")) / "embeddings"
SETS = {"4B bf16": "qwen3_4b_bf16", "4B 4-bit": "qwen3_4b_4bit", "8B 4-bit": "qwen3_8b_4bit"}
COARSE = [10 ** e for e in np.arange(-4, -0.99, 0.5)]   # 1e-4 ... 1e-1 in half-decade steps

y_train, y_test = labels(None)
groups = np.unique(thread_subjects(), return_inverse=True)[1]
folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=423).split(np.zeros(len(y_train)), y_train, groups))
rng = np.random.default_rng(423)
order = rng.permutation(len(y_train))   # the learning curve's subsets are nested: the first 1/8, 1/4, 1/2 of this order

results, preds, vectors = {}, {}, {}
for name, stem in SETS.items():
    path = EMB / f"{stem}_512_instrB_last_20ng.npz"
    if not path.exists():
        print(f"{name}: {path} isn't there yet, skipped")
        continue
    saved = np.load(path)
    X_train, X_test = saved["X_train"], saved["X_test"]
    vectors[name] = X_test
    grid = cv_grid(X_train, y_train, folds, [(st, C) for st in (False, True) for C in COARSE])
    (st, C0), _ = max(grid.items(), key=lambda kv: kv[1][0])
    grid.update(cv_grid(X_train, y_train, folds, [(st, C0 * 10 ** d) for d in (-0.25, 0.25)]))
    (st, C), (cv, accs, its) = max(grid.items(), key=lambda kv: kv[1][0])

    def test_pred(rows):   # fit on these training rows with the chosen settings; predict the test posts
        scaler, clf = fit(X_train[rows], y_train[rows], C, st)
        return clf.predict(scaler.transform(X_test) if scaler else X_test)

    preds[name] = test_pred(np.arange(len(y_train)))
    curve = {frac: round(float((test_pred(order[:int(len(order) * frac)]) == y_test).mean() * 100), 2)
             for frac in (0.125, 0.25, 0.5)}
    acc = float((preds[name] == y_test).mean() * 100)
    curve[1.0] = round(acc, 2)
    results[name] = {"dim": int(X_train.shape[1]), "standardize": bool(st), "C": float(C), "cv_acc": round(cv, 2),
                     "cv_fold_accs": [round(a, 2) for a in accs], "test_acc": round(acc, 2),
                     "test_macro_f1": round(float(metrics.f1_score(y_test, preds[name], average="macro") * 100), 2),
                     "learning_curve": curve,
                     "grid": [{"standardize": bool(g[0]), "C": float(g[1]), "cv_acc": round(v[0], 2)} for g, v in sorted(grid.items())]}
    cost = json.loads(path.with_suffix(".json").read_text()) if path.with_suffix(".json").exists() else {}
    results[name]["embedding_cost"] = cost
    print(f"{name:9s} {X_train.shape[1]}-d  best {'std' if st else 'raw'} C={C:.3g}: grouped CV {cv:.2f}, test {acc:.2f} "
          f"(macro-F1 {results[name]['test_macro_f1']:.2f}) | fitted on 1/8, 1/4, 1/2, all of train: "
          + " ".join(f"{curve[f]:.2f}" for f in (0.125, 0.25, 0.5, 1.0)), flush=True)

print()
pairs = {}
for a, b in (("4B bf16", "4B 4-bit"), ("4B 4-bit", "8B 4-bit"), ("4B bf16", "8B 4-bit")):
    if a in preds and b in preds:
        ra, rb = preds[a] == y_test, preds[b] == y_test
        only_a, only_b = int((ra & ~rb).sum()), int((~ra & rb).sum())
        p = binomtest(only_a, only_a + only_b).pvalue if only_a + only_b else 1.0
        both_wrong = int((~ra & ~rb).sum())
        pairs[f"{a} vs {b}"] = {"diff": round(float((rb.mean() - ra.mean()) * 100), 2), "only_first": only_a,
                                "only_second": only_b, "p": float(p), "both_wrong": both_wrong,
                                "first_wrong": int((~ra).sum()), "second_wrong": int((~rb).sum())}
        print(f"{b} - {a}: {(rb.mean() - ra.mean()) * 100:+.2f} points. Right only in {a}: {only_a} posts, only in {b}: "
              f"{only_b}. McNemar p = {p:.3g}. Of {a}'s {int((~ra).sum())} errors, {b} repeats {both_wrong} "
              f"({both_wrong / (~ra).sum() * 100:.0f}%).")
if "4B bf16" in vectors and "4B 4-bit" in vectors:
    u, v = vectors["4B bf16"], vectors["4B 4-bit"]
    cos = (u * v).sum(1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1))
    pairs["cosine 4B bf16 vs 4-bit"] = {"mean": float(cos.mean()), "min": float(cos.min()),
                                        "p5": float(np.percentile(cos, 5))}
    print(f"The same test post's 4B vector in bfloat16 and in 4 bits: cosine similarity {cos.mean():.4f} on average, "
          f"{np.percentile(cos, 5):.4f} at the 5th percentile, {cos.min():.4f} at worst.")

(HERE / "size_precision.json").write_text(json.dumps({"results": results, "comparisons": pairs}, indent=1))
