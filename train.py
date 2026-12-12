"""Fit the two shared networks from scratch and export all paired readouts.

Run once per (dataset,seed) in a new process. Never loads labels.
"""
import argparse
import json
from pathlib import Path
import sys

from extract import collect, replay, ROOT, GRAPHS, SEEDS, save_arrays, sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=GRAPHS)
    p.add_argument("seed", type=int, choices=SEEDS)
    p.add_argument("--inputs", type=Path, default=ROOT/"inputs")
    p.add_argument("--geometry-dir", type=Path, default=ROOT/"geometry")
    p.add_argument("--out", type=Path, default=ROOT/"refit")
    p.add_argument("--work", type=Path, help="new checkpoint directory")
    args = p.parse_args()
    key = f"{args.dataset}_s{args.seed}"
    work = args.work or args.out/"work"/key
    detector = ROOT/"sources"/"detector"
    sys.path[:0] = list(map(str, (detector, detector/"method", detector/"followup")))
    import run as release
    import train_hidden_free as hidden

    original = hidden.score_hidden
    exported = {}
    def read_pair(runtime, target, mean, scale):
        result = original(runtime, target, mean, scale)
        model, graph = runtime["model"], runtime["graph"]
        _, h, _ = model._build_z(graph.x, graph.edge_index)
        generated = replay.sample(runtime, model.dm, target)
        latent = generated.double() * scale + mean
        center = target.double().mean(dim=0, keepdim=True) * scale + mean
        exported.update(collect(runtime, h, latent, center))
        return result

    hidden.score_hidden = read_pair
    release.file_sha256 = sha256
    sys.argv = ["run.py", args.dataset, str(args.seed), "--inputs", str(args.inputs),
                "--output", str(work), "--wall-seconds", "7200"]
    if (args.geometry_dir/f"{args.dataset}.npz").exists():
        sys.argv.extend(["--geometry-dir", str(args.geometry_dir)])
    release.main()
    receipt = json.loads((work/"receipt.json").read_text())
    if receipt["labels_read"] or not exported or receipt["new_flow_fits"] != 1 or receipt["new_ae_fits"] != 1:
        raise RuntimeError("Unexpected training result")
    dest = args.out/f"{key}.npz"
    save_arrays(dest, **exported)
    receipt.update(sha256=sha256(dest), train_script=sha256(Path(__file__)),
                   export_script=sha256(ROOT/"extract.py"))
    dest.with_suffix(".json").write_text(json.dumps(receipt, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
