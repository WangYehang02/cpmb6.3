"""Evaluate matched stream substitutions including the identical residual correction."""

import json
from pathlib import Path
import numpy as np
from evaluate import (
    GRAPHS,
    SEEDS,
    ROOT,
    RESULTS,
    load_labels,
    sha256,
    write,
    metrics,
    summarize,
    NAME,
)
from fusion import Fusion
from edge import load_edge
from sources.ziqia.data import save_arrays


def main():
    grid = [(g, s, f"{g}_s{s}") for g in GRAPHS for s in SEEDS]
    for g, s, key in grid:
        src = ROOT / "matched" / (key + ".npz")
        r = json.loads(src.with_suffix(".json").read_bytes())
        w = ROOT / "weights" / key
        assert r["dataset"] == g and r["seed"] == s and not r["labels_read"]
        assert sha256(src) == r["sha256"] and r["matched"] == sha256(
            ROOT / "matched.py"
        )
        assert r["checkpoint_sha256"] == sha256(w / "flow.pt") and r[
            "ae_checkpoint_sha256"
        ] == sha256(w / "ae.pt")
        with np.load(src) as f:
            a = dict(f)
        edge = load_edge(
            g,
            json.loads(str(a["info"]))["reference_type"] == "angular",
            ROOT / "inputs",
            ROOT / "edges",
        )
        values = {}
        for arm, base, corrected in [
            ("full", "flow", "shift"),
            ("center", "centroid", "center_corrected"),
            ("direct", "ae", "direct_corrected"),
        ]:
            b = a.copy()
            for suffix in ("", "_q"):
                b["flow" + suffix] = a[base + suffix]
                b["shift" + suffix] = a[corrected + suffix]
            values[arm] = Fusion(b, edge).score()[0]
        save_arrays(ROOT / "scores/matched" / (key + ".npz"), **values)
    rows = []
    drift = []
    for g, s, key in grid:
        y = load_labels(g, ROOT / "labels")
        with np.load(ROOT / "scores/matched" / (key + ".npz")) as z, np.load(
            ROOT / "scores/refit" / (key + ".npz")
        ) as saved:
            for arm, name in zip(
                ["full", "center", "direct"],
                [NAME, "质心加同一残差修正", "直接编码加同一残差修正"],
            ):
                rows.append(
                    dict(
                        run="matched",
                        dataset=g,
                        seed=s,
                        method=name,
                        protocol="fusion" if arm == "full" else "control",
                        **metrics(y, z[arm]),
                    )
                )
            orig = metrics(y, saved["full"])
            curr = metrics(y, z["full"])
            drift.append(
                dict(
                    dataset=g,
                    seed=s,
                    score_mae=abs(saved["full"] - z["full"]).mean(),
                    auroc_delta=curr["auroc"] - orig["auroc"],
                    ap_delta=curr["ap"] - orig["ap"],
                )
            )
    for name, values in zip(
        ["metrics", "drift", "macro", "paired", "per_graph", "per_seed_macro"],
        [rows, drift, *summarize(rows)],
    ):
        write(RESULTS / "matched" / (name + ".csv"), values)


if __name__ == "__main__":
    main()
