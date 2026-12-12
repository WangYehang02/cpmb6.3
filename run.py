"""Train or replay a single graph/seed and save label-free fused scores."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np

import edge
import predict
from predict import GRAPHS, ROOT, SEEDS
from sources.ziqia.data import save_arrays


def digest(path):
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=GRAPHS)
    p.add_argument("seed", type=int, choices=SEEDS)
    p.add_argument(
        "--mode",
        choices=["cached", "weights", "train"],
        default="cached",
        help="Use the paired CPU readouts, rerun frozen CUDA inference, or train from scratch",
    )
    p.add_argument("--out", type=Path, default=ROOT / "runs", help="New run root")
    args = p.parse_args()
    g, s = args.dataset, args.seed
    key = f"{g}_s{s}"
    out = args.out.resolve() / args.mode / key
    out.mkdir(parents=True, exist_ok=False)
    if args.mode == "weights":
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(ROOT / "infer.py"),
                g,
                str(s),
                "--out",
                str(out),
            ],
            check=True,
        )
    else:
        src = ROOT / "refit"
        if args.mode == "train":
            src = out / "features"
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(ROOT / "train.py"),
                    g,
                    str(s),
                    "--out",
                    str(src),
                ],
                check=True,
            )
        with patch.object(predict, "sha256", digest), patch.object(
            edge, "sha256", digest
        ):
            predict.predict(g, s, src, out, ROOT / "inputs", ROOT / "edges")
    with np.load(out / (key + ".npz"), allow_pickle=False) as z:
        full = z["full"]
    save_arrays(out / "fusion.npz", score=full, dataset=g, seed=s)
    print(
        json.dumps(
            dict(
                dataset=g,
                seed=s,
                mode=args.mode,
                nodes=len(full),
                path=str(out / "fusion.npz"),
                minimum=float(full.min()),
                maximum=float(full.max()),
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
