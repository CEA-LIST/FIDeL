"""AUROC and best F1 from saved scores, computed without scikit-learn.

Frame i of episode e is compared with label i of episode e."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

PAPER = {"real_pi": (86.72, 78.29), "botfails": (70.50, 62.90)}
TOL = 3.0


def auroc_f1(labels, scores):
    order = np.argsort(-scores, kind="stable")
    y, s = labels[order], scores[order]
    last = np.r_[s[1:] != s[:-1], True]  # ties share one threshold
    tp, fp = np.cumsum(y)[last], np.cumsum(1 - y)[last]
    f1 = (2 * tp / (tp + fp + y.sum())).max()
    tpr, fpr = np.r_[0, tp / y.sum()], np.r_[0, fp / (1 - y).sum()]
    area = float((np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2).sum())
    return 100 * area, 100 * float(f1)


def aligned(scores, encoder, labels_dir):
    out_y, out_s = [], []
    for path in sorted(Path(labels_dir).glob("episode_*_labels.csv")):
        y = np.loadtxt(path, delimiter=",", dtype=int).ravel()
        s = scores[f"test_{encoder}"][scores["test_episode"] == int(path.stem.split("_")[1])]
        n = min(len(y), len(s))
        if n == 0:
            raise ValueError(f"no scores for {path}")
        out_y.append(y[:n])
        out_s.append(s[:n])
    return np.concatenate(out_y), np.concatenate(out_s)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scores", required=True, help="folder with <task>.npz")
    ap.add_argument("--labels", required=True)
    args = ap.parse_args()
    files = sorted(Path(args.scores).glob("*.npz"))
    passed, complete = False, False
    for enc in ("resnet18", "dinoV2"):
        rows = {}
        for f in files:
            with np.load(f) as z:
                if f"test_{enc}" in z:
                    rows[f.stem] = auroc_f1(*aligned(z, enc, Path(args.labels) / f"{f.stem}_anomaly"))
        if not rows:
            continue
        for task, (a, f1) in rows.items():
            print(f"{enc:9s} {task:40s} AUROC {a:6.2f}  F1@Opt {f1:6.2f}")
        groups = {"real_pi": [v for k, v in rows.items() if k == "soldering_2"],
                  "botfails": [v for k, v in rows.items() if k != "soldering_2"]}
        ok = {}
        for g, vals in groups.items():
            if not vals:
                continue
            got = np.mean(vals, axis=0)
            full = g == "real_pi" or len(vals) == 10
            ok[g] = bool(full and np.all(np.abs(got - PAPER[g]) <= TOL))
            print(f"{enc:9s} MEAN {g} ({len(vals)} task(s)): AUROC {got[0]:.2f} (paper {PAPER[g][0]}), "
                  f"F1@Opt {got[1]:.2f} (paper {PAPER[g][1]}) -> {'within' if ok[g] else 'NOT within'} {TOL}")
        print(json.dumps({enc: ok}))
        passed |= len(ok) == 2 and all(ok.values())
        complete |= len(ok) == 2 and len(rows) == 11
    if not complete:
        print("not all 11 tasks were scored: the verdict needs soldering_2 and the 10 BotFails tasks")
    print(f"[demo] RESULT: {'PASS' if passed else 'FAIL' if complete else 'INCOMPLETE'}")
    return 0 if passed or not complete else 1


if __name__ == "__main__":
    sys.exit(main())
