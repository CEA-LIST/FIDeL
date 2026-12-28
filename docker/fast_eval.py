"""FIDeL "Representation" scores for one task, batched.

Same quantities as src/store_memory_data.py + src/eval.py with
distance_type=euclidean: the memory is the mean over the expert episodes of the
frozen-encoder features at each frame index; the score of a frame is the minimum over
memory frames t of  sum_q min_k ||query_q - memory[t, k]||.  The authors' code loops
over t in Python; here all t are computed in one matrix product.
With --check N the authors' own Memory.compute_distance is run on N frames and compared.

No network is trained: both encoders are frozen, pretrained models.
"""
import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np
import torch
from torchvision import models
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF
from transformers import AutoModel

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def build_encoder(name, device):
    if name == "resnet18":
        net = models.resnet18(weights="DEFAULT")
        net.fc = torch.nn.Identity()
    else:
        net = AutoModel.from_pretrained("facebook/dinov2-base")
    return net.eval().to(device)


def encode(name, net, frames):
    """frames: uint8 (B, 3, H, W) on the device -> (B, P, F) float32."""
    if name == "resnet18":
        x = TF.resize(frames.float() / 255.0, 256, antialias=True)
    else:
        x = TF.resize(frames, 256, interpolation=InterpolationMode.BICUBIC, antialias=True)
        x = x.float() / 255.0
    x = TF.normalize(TF.center_crop(x, 224), MEAN, STD)
    if name == "resnet18":
        return net(x)[:, None, :]
    return net(pixel_values=x).last_hidden_state[:, 1:, :]


def video_batches(path, size):
    with av.open(str(path)) as container:
        container.streams.video[0].thread_type = "AUTO"
        batch = []
        for frame in container.decode(video=0):
            batch.append(frame.to_ndarray(format="rgb24"))
            if len(batch) == size:
                yield torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2)
                batch = []
        if batch:
            yield torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2)


def videos(root, camera):
    files = sorted(Path(root).glob(f"videos/chunk-*/observation.images.{camera}/episode_*.mp4"))
    if not files:
        raise FileNotFoundError(f"no videos of camera {camera} in {root}")
    return files


def build_memory(root, camera, names, nets, device, batch):
    total = {n: None for n in names}
    count = torch.zeros(0, device=device, dtype=torch.float64)
    for path in videos(root, camera):
        start = 0
        for frames in video_batches(path, batch):
            frames = frames.to(device)
            end = start + len(frames)
            if end > len(count):
                count = torch.cat([count, count.new_zeros(end - len(count))])
            count[start:end] += 1
            for n in names:
                feats = encode(n, nets[n], frames).half().float()  # stored as float16 upstream
                if total[n] is None:
                    total[n] = feats.new_zeros((0, *feats.shape[1:]))
                if end > len(total[n]):
                    grow = total[n].new_zeros((end - len(total[n]), *feats.shape[1:]))
                    total[n] = torch.cat([total[n], grow])
                total[n][start:end] += feats
            start = end
    return {n: (total[n] / count[:, None, None]).float() for n in names}, len(count)


class Scorer:
    def __init__(self, memory):
        self.shape = memory.shape
        self.keys = memory.reshape(-1, memory.shape[-1])
        self.sq = (self.keys**2).sum(1)

    def __call__(self, feats, per_patch=False):
        t, p, _ = self.shape
        scores, index, patches = [], [], []
        for query in feats:
            d2 = (query**2).sum(1)[:, None] + self.sq[None] - 2.0 * query @ self.keys.T
            dist = d2.view(len(query), t, p).amin(2).clamp_min_(0).sqrt_()
            best, arg = dist.sum(0).min(0)
            scores.append(best)
            index.append(arg)
            if per_patch:
                patches.append(dist[:, arg])
        out = torch.stack(scores), torch.stack(index)
        return (*out, torch.stack(patches)) if per_patch else out


def authors_score(memory, query):
    from anomaly_detection.Representation import Memory

    cfg = SimpleNamespace(anomaly_detection=SimpleNamespace(distance_type="euclidean"))
    ref = Memory(1, 1, 1, 1, cfg)
    ref.memory_avg, ref.memory_std = memory, None
    return float(ref.compute_distance(query)[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--expert", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--camera", default="logitech_1")
    ap.add_argument("--encoders", nargs="+", default=["resnet18", "dinoV2"])
    ap.add_argument("--out", required=True, help="output .npz")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--check", type=int, default=3, help="frames compared with the authors' loop")
    ap.add_argument("--expert-scores", action="store_true", help="also score the expert episodes")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    start_time = time.time()
    nets = {n: build_encoder(n, args.device) for n in args.encoders}
    result, worst = {}, 0.0
    with torch.no_grad():
        memory, horizon = build_memory(args.expert, args.camera, args.encoders, nets, args.device, args.batch)
        print(f"memory: {horizon} frames, {time.time() - start_time:.0f} s", flush=True)
        torch.cuda.empty_cache()
        scorers = {n: Scorer(memory[n]) for n in args.encoders}
        splits = [("test", args.test)] + ([("expert", args.expert)] if args.expert_scores else [])
        for split, root in splits:
            episode, frame = [], []
            score = {n: [] for n in args.encoders}
            for path in videos(root, args.camera):
                number, start = int(path.stem.split("_")[1]), 0
                for frames in video_batches(path, args.batch):
                    frames = frames.to(args.device)
                    for n in args.encoders:
                        feats = encode(n, nets[n], frames)
                        values, _ = scorers[n](feats)
                        if split == "test" and number == 0 and start < args.check * args.batch:
                            ref = authors_score(memory[n], feats[0])
                            worst = max(worst, abs(ref - float(values[0])) / ref)
                        score[n].append(values.cpu().numpy())
                    episode += [number] * len(frames)
                    frame += range(start, start + len(frames))
                    start += len(frames)
                print(f"{split} {path.stem}: {start} frames, {time.time() - start_time:.0f} s", flush=True)
            result[f"{split}_episode"], result[f"{split}_frame"] = np.array(episode), np.array(frame)
            for n in args.encoders:
                result[f"{split}_{n}"] = np.concatenate(score[n])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **result)
    print(json.dumps({"largest relative difference to the authors' loop": worst}))
    return 0 if worst < 1e-3 else 1


if __name__ == "__main__":
    sys.exit(main())
