"""Compare two sets of runs on test, post by post, from the probabilities saved in probs/.

    ~/venvs/cs423/bin/python compare.py qwen_lora_lr1e-4:last qwen8b_qlora_lr1e-4:last
    ~/venvs/cs423/bin/python compare.py qwen_lora_lr1e-4:last kd_frozen_lr_oof_T1_a0.5:acc

Each argument is NAME:RULE, a run name from sweep.jsonl and the epoch rule its files were saved under (acc, last or
loss). Every seed found in probs/ is used. Prints, for A (the first) and B (the second):
  - each seed's test accuracy, the mean of the seeds, and their ensemble (the mean of their probabilities);
  - B - A on the seed means, with the project's decision rule: under 1 point counts as no effect;
  - McNemar's test between the two ensembles. It says whether these two trained ensembles differ on these posts, not
    whether B's setting helps across seeds: the seed means answer that;
  - how many of A's errors B repeats, and the "oracle" accuracy if a perfect chooser picked the right one of the two;
  - a blend of the two ensembles, w * A + (1 - w) * B, with w chosen on dev and then scored on test once;
  - accuracy by post length (in words).
Only use this once the setups are fixed: it reads test.
"""
import re
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.datasets import fetch_20newsgroups
from sklearn.model_selection import StratifiedGroupKFold

HERE = Path(__file__).resolve().parent


def load_runs(arg, split):
    """{seed: (number of posts, 20) probabilities} for every seed of NAME:RULE found in probs/."""
    name, rule = arg.split(":") if ":" in arg else (arg, "last")
    files = sorted((HERE / "probs").glob(f"{name}_seed*_{rule}_{split}.npy"))
    return {int(re.search(r"_seed(\d+)_", f.name).group(1)): np.load(f) for f in files}


def labels():
    """(y_dev, y_test, test texts): the notebooks' thread-grouped dev split and non-empty test posts."""
    def load(subset, **kw):
        s = fetch_20newsgroups(subset=subset, **kw)
        keep = [i for i, d in enumerate(s.data) if len(d) > 0]
        return [s.data[i] for i in keep], np.array(s.target)[keep], [s.filenames[i] for i in keep]

    X_train, y_train, files_train = load("train", remove=("headers", "footers", "quotes"))
    X_test, y_test, _ = load("test", remove=("headers", "footers", "quotes"))
    with_headers = fetch_20newsgroups(subset="train")
    subject_of = {f: re.search(r"^Subject:(.*)$", doc, re.M).group(1)
                  for f, doc in zip(with_headers.filenames, with_headers.data)}
    threads = [re.sub(r"^(re:\s*)+", "", subject_of[f].strip(), flags=re.IGNORECASE).lower() for f in files_train]
    thread_ids = np.unique(threads, return_inverse=True)[1]
    splitter = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=423)
    _, dev_idx = next(splitter.split(X_train, y_train, groups=thread_ids))
    return y_train[dev_idx], y_test, X_test


def accuracy(probs, y):
    return (probs.argmax(axis=1) == y).mean() * 100


if __name__ == "__main__":
    a_arg, b_arg = sys.argv[1], sys.argv[2]
    y_dev, y_test, X_test = labels()
    ens_test, ens_dev, means = {}, {}, {}
    for arg in (a_arg, b_arg):
        test, dev = load_runs(arg, "test"), load_runs(arg, "dev")
        assert test, f"no files in probs/ for {arg}"
        accs = {seed: accuracy(p, y_test) for seed, p in test.items()}
        ens_test[arg], ens_dev[arg] = np.mean(list(test.values()), axis=0), np.mean(list(dev.values()), axis=0)
        means[arg] = float(np.mean(list(accs.values())))
        spread = f" (std {np.std(list(accs.values()), ddof=1):.2f})" if len(accs) > 1 else ""
        print(f"{arg}: " + ", ".join(f"seed {s} {a:.2f}" for s, a in accs.items())
              + f" | mean of {len(accs)}: {means[arg]:.2f}{spread} | ensemble: {accuracy(ens_test[arg], y_test):.2f}"
              + f" | dev ensemble: {accuracy(ens_dev[arg], y_dev):.2f}")

    A, B = ens_test[a_arg], ens_test[b_arg]
    diff = means[b_arg] - means[a_arg]
    print(f"\nB - A on the seed means: {diff:+.2f} points ({diff * len(y_test) / 100:+.0f} posts). "
          + ("Under 1 point: no effect, by the decision rule." if abs(diff) < 1 else "1 point or more."))

    right_a, right_b = A.argmax(axis=1) == y_test, B.argmax(axis=1) == y_test
    only_a, only_b = int((right_a & ~right_b).sum()), int((~right_a & right_b).sum())
    p = binomtest(only_a, only_a + only_b).pvalue if only_a + only_b else 1.0
    print(f"Ensembles: A {right_a.mean() * 100:.2f}, B {right_b.mean() * 100:.2f}. Right only in A: {only_a} posts, "
          f"only in B: {only_b}. McNemar p = {p:.3g}")
    wrong_a, both_wrong = int((~right_a).sum()), int((~right_a & ~right_b).sum())
    print(f"Of the {wrong_a} posts A's ensemble gets wrong, B's also gets {both_wrong} wrong ({both_wrong / wrong_a * 100:.0f}%), "
          f"and gives the same wrong class on {int(((A.argmax(1) == B.argmax(1)) & ~right_a).sum())}. "
          f"Oracle (either one right): {(right_a | right_b).mean() * 100:.2f}")

    weights = np.round(np.arange(0, 1.001, 0.05), 2)
    dev_scores = [accuracy(w * ens_dev[a_arg] + (1 - w) * ens_dev[b_arg], y_dev) for w in weights]
    w = weights[int(np.argmax(dev_scores))]
    blend = w * A + (1 - w) * B
    right_blend = blend.argmax(axis=1) == y_test
    better = max((a_arg, right_a), (b_arg, right_b), key=lambda t: t[1].mean())
    only_blend, only_best = int((right_blend & ~better[1]).sum()), int((~right_blend & better[1]).sum())
    p = binomtest(only_blend, only_blend + only_best).pvalue if only_blend + only_best else 1.0
    print(f"Blend w * A + (1 - w) * B, w chosen on dev: w = {w:.2f} (dev {max(dev_scores):.2f}). Test: {right_blend.mean() * 100:.2f}; "
          f"with equal weights: {accuracy(0.5 * A + 0.5 * B, y_test):.2f}. Against the better ensemble alone ({better[0]}): "
          f"right only in the blend {only_blend}, only in it {only_best}, McNemar p = {p:.3g}")

    words = np.array([len(x.split()) for x in X_test])
    print("\nAccuracy of the two ensembles by post length:")
    print(f"  {'words':>12s} {'posts':>6s} {'A':>7s} {'B':>7s}")
    for lo, hi in [(0, 25), (26, 100), (101, 400), (401, 10**9)]:
        m = (words >= lo) & (words <= hi)
        label = f"{lo}-{hi}" if hi < 10**9 else f"over {lo - 1}"
        print(f"  {label:>12s} {m.sum():6d} {right_a[m].mean() * 100:7.2f} {right_b[m].mean() * 100:7.2f}")
