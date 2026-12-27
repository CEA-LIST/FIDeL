"""soldering_2 with distance_type=optimal_transport, computed by the authors' compute_ot_distance.

DINOv2 features. The memory (mean and standard deviation per frame index and patch) comes from a
random half of the expert episodes, as the paper describes; every N-th test frame is scored.
For comparison, the same exact solver (ot.emd2) is also used with the cost of eq. (1) of the paper,
in which each feature dimension is divided by its standard deviation; this second loop is ours.
On a CPU with 3 cores: about 1 hour for the features and 2 hours for the distances.
Partial results are kept in the output folder, so a stopped run continues with the same command.

    docker run --rm -v "$PWD/work:/work" fidel python /opt/FIDeL/docker/ot_check.py --data /work/data --out /work/ot
"""
import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import ot
import torch

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "src")]
from anomaly_detection.Representation import Memory  # noqa: E402
from fast_eval import build_encoder, encode, video_batches, videos  # noqa: E402
from score_table import auroc_f1  # noqa: E402

EPS = 1e-5  # epsilon of Memory.compute_distance
CHUNK = 10  # frames per file of partial scores


def build_memory(net, root, camera, half, device):
    files = videos(root, camera)
    if half:
        keep = np.random.default_rng(2).permutation(len(files))[: len(files) // 2]
        files = [files[i] for i in sorted(keep)]
    total, square, count = torch.zeros(0, 256, 768), torch.zeros(0, 256, 768), torch.zeros(0)
    start_time = time.time()
    for number, path in enumerate(files, 1):
        start = 0
        for frames in video_batches(path, 32):
            feats = encode("dinoV2", net, frames.to(device)).half().float().cpu()
            end = start + len(feats)
            if end > len(count):
                more = end - len(count)
                total = torch.cat([total, total.new_zeros(more, 256, 768)])
                square = torch.cat([square, square.new_zeros(more, 256, 768)])
                count = torch.cat([count, count.new_zeros(more)])
            total[start:end] += feats
            square[start:end] += feats**2
            count[start:end] += 1
            start = end
        print(f"memory: {number}/{len(files)} episodes, {time.time() - start_time:.0f} s", flush=True)
    mean = total / count[:, None, None]
    return mean, (square / count[:, None, None] - mean**2).clamp_min(0).sqrt()


def make_scorer(mean, std):
    cfg = SimpleNamespace(anomaly_detection=SimpleNamespace(distance_type="optimal_transport"))
    memory = Memory(1, 1, 1, 1, cfg)
    memory.memory_avg, memory.memory_std = mean, std
    weight = 1 / (std**2 + EPS)
    uniform = ot.unif(256)

    def score(query):
        authors, frame, patches = memory.compute_distance(query)  # -> compute_ot_distance
        assert patches.shape == (256, 1)
        scaled = []
        for mu, w in zip(mean, weight):
            cost = (query**2) @ w.T - 2 * query @ (mu * w).T + (mu**2 * w).sum(1)
            scaled.append(ot.emd2(uniform, uniform, cost.clamp_min(0).sqrt().numpy()))
        euclidean = torch.cdist(query, mean.reshape(-1, 768)).view(256, -1, 256).amin(2).sum(0).min()
        return float(authors), int(frame), float(min(scaled)), float(euclidean)

    return score


def work(features, parts, worker, workers):
    """Score every workers-th chunk. The processes share only files, and finished chunks are kept."""
    torch.set_num_threads(1)
    data = torch.load(features, weights_only=False, mmap=True)
    score = make_scorer(data["mean"], data["std"])
    for number in range(worker, -(-len(data["queries"]) // CHUNK), workers):
        path = parts / f"{number:04d}.npy"
        if not path.exists():
            rows = [score(query) for query in data["queries"][number * CHUNK : (number + 1) * CHUNK]]
            np.save(path.with_suffix(".tmp.npy"), rows)
            path.with_suffix(".tmp.npy").rename(path)
            print(f"chunk {number} done", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="/work/data")
    ap.add_argument("--labels", default="/opt/FIDeL/Labels/soldering_2_anomaly")
    ap.add_argument("--out", default="/work/ot", help="folder for the features and the scores")
    ap.add_argument("--every", type=int, default=8)
    ap.add_argument("--all-episodes", action="store_true", help="memory from all expert episodes")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = "all" if args.all_episodes else "half"
    features = out / f"features_{name}_{args.every}.pt"
    if not features.exists():
        with torch.no_grad():
            net = build_encoder("dinoV2", args.device)
            mean, std = build_memory(net, f"{args.data}/soldering_2_expert", "logitech_1", not args.all_episodes, args.device)
            queries, labels = [], []
            for path in videos(f"{args.data}/soldering_2_anomaly", "logitech_1"):
                y = np.loadtxt(Path(args.labels) / f"{path.stem}_labels.csv", delimiter=",", dtype=int).ravel()
                start = 0
                for frames in video_batches(path, 32):
                    index = [i for i in range(len(frames)) if (start + i) % args.every == 0 and start + i < len(y)]
                    if index:
                        queries.append(encode("dinoV2", net, frames[index].to(args.device)).cpu())
                        labels += [y[start + i] for i in index]
                    start += len(frames)
        torch.save({"mean": mean, "std": std, "queries": torch.cat(queries), "labels": np.array(labels)}, features)
    data = torch.load(features, weights_only=False, mmap=True)
    labels = data["labels"]
    print(f"{len(labels)} test frames, memory of {len(data['mean'])} frames ({name})", flush=True)
    parts = out / f"parts_{name}_{args.every}"
    parts.mkdir(exist_ok=True)
    context = mp.get_context("spawn")
    processes = [context.Process(target=work, args=(features, parts, i, args.workers)) for i in range(args.workers)]
    for process in processes:
        process.start()
    for process in processes:
        process.join()
    if any(process.exitcode for process in processes):
        sys.exit("a worker stopped with an error; run the same command again to continue")
    rows = np.concatenate([np.load(path) for path in sorted(parts.glob("[0-9][0-9][0-9][0-9].npy"))])
    assert len(rows) == len(labels)
    np.savez(out / f"scores_{name}_{args.every}.npz", labels=labels, authors_ot=rows[:, 0], frame=rows[:, 1],
             scaled_ot=rows[:, 2], euclidean=rows[:, 3])
    print("soldering_2, DINOv2, AUROC / best F1 (Table I: 86.72 / 78.29)")
    for column, text in ((0, "authors' compute_ot_distance"), (2, "optimal transport, scaled cost of eq. (1)"),
                         (3, "euclidean (released default)")):
        print("  %-45s %.2f / %.2f" % ((text,) + auroc_f1(labels, rows[:, column])))


if __name__ == "__main__":
    main()
