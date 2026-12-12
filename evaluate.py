"""Separate evaluation. Reads labels only after the specified score grid exists."""

from pathlib import Path
import argparse, csv, json
import numpy as np
from sources.ziqia.data import GRAPHS, SEEDS, sha256, load_labels
from predict import ARMS, ROOT

PROV = ROOT / "provenance"
RESULTS = ROOT / "results"
RUNS = ["refit", "replay"]
METRICS = ["auroc", "ap"]
NAME = ARMS["full"][0]
BOOT_SEED = 20261212


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def metrics(y, score):
    if score.shape != y.shape or not np.isfinite(score).all():
        raise ValueError("Bad score vector")
    mask = y >= 0
    x = score[mask]
    order = np.argsort(-x, kind="stable")
    cuts = np.r_[np.nonzero(np.diff(x[order]))[0], len(x) - 1]
    pos = np.cumsum(y[mask][order], dtype=np.int64)[cuts]
    neg = cuts + 1 - pos
    if not (pos[-1] > 0 and neg[-1] > 0):
        raise ValueError("Expected both classes")
    tpr = pos / pos[-1]
    fpr = neg / neg[-1]
    auc = np.sum(0.5 * (tpr + np.r_[0.0, tpr[:-1]]) * np.diff(fpr, prepend=0.0))
    ap = np.sum(np.diff(tpr, prepend=0.0) * (pos / (cuts + 1)))
    return dict(auroc=100 * auc, ap=100 * ap)


def collect(run, with_archives=False):
    directory = ROOT / "scores" / run
    grid = [(g, s, f"{g}_s{s}") for g in GRAPHS for s in SEEDS]
    receipts = {}
    for g, s, key in grid:
        meta = json.loads((directory / (key + ".json")).read_bytes())
        if (
            meta["dataset"],
            meta["seed"],
            meta["sha256"],
            meta["labels_read"],
            meta["input_sha256"],
        ) != (
            g,
            s,
            sha256(directory / (key + ".npz")),
            False,
            GRAPHS[g]["input_sha256"],
        ):
            raise ValueError(f"Unexpected receipt {key}")
        if any(sha256(ROOT / f) != v for f, v in meta["code"].items()):
            raise ValueError(f"Score version differs {key}")
        receipts[key] = meta
    rows, diagnostics = [], []
    for g, s, key in grid:
        labels = load_labels(g, ROOT / "labels")
        common = dict(run=run, dataset=g, seed=s)
        info = receipts[key]
        diagnostics.append(
            dict(**common, **info["geometry"], **info["details"]["full"])
        )
        with np.load(directory / (key + ".npz")) as file:
            if set(file.files) != set(ARMS):
                raise ValueError(key)
            for arm, (method, protocol) in ARMS.items():
                rows.append(
                    dict(
                        **common,
                        method=method,
                        protocol=protocol,
                        **metrics(labels, file[arm]),
                    )
                )
        if not with_archives:
            continue
        path = PROV / "ziqia" / (key + ".npz")
        if (
            sha256(path)
            != json.loads(path.with_suffix(".json").read_bytes())["score_sha256"]
        ):
            raise ValueError("Old AE archive changed")
        with np.load(path) as f:
            rows.append(
                dict(
                    **common,
                    method="自洽 AE 原表",
                    protocol="archive",
                    **metrics(labels, f["full"]),
                )
            )
    if not with_archives:
        return rows, diagnostics
    for r in read(PROV / "baselines/raw/residual_metrics.csv"):
        if r["method"] == "FMGAD-H":
            rows.append(
                dict(
                    run=run,
                    dataset=r["dataset"],
                    seed=int(r["seed"]),
                    method="FMGAD-H 原表",
                    protocol="archive",
                    auroc=float(r["auroc_pct"]),
                    ap=float(r["ap_pct"]),
                )
            )
    for r in read(PROV / "three_arm.csv"):
        rows.append(
            dict(
                run=run,
                dataset=r["graph"],
                seed=int(r["seed"]),
                method="高通残差重训原表",
                protocol="archive",
                auroc=float(r["full_auroc"]),
                ap=float(r["full_ap"]),
            )
        )
    for r in read(PROV / "baselines/baseline.csv"):
        group = {
            "unlabeled target graph": "target",
            "labeled-source transfer": "transfer",
        }[r["protocol"]]
        rows.append(
            dict(
                run=run,
                dataset=r["dataset"],
                seed=int(r["seed"]),
                method=r["method"],
                protocol=group,
                auroc=float(r["auroc"]),
                ap=float(r["ap"]),
            )
        )
    return rows, diagnostics


def summarize(data):
    by_method = {}
    groups = {}
    for r in data:
        name = r["method"]
        entry = (r["dataset"], r["seed"])
        if entry in by_method.setdefault(name, {}):
            raise ValueError("Duplicate pair")
        by_method[name][entry] = [r[k] for k in METRICS]
        groups[name] = r["protocol"]
    run = data[0]["run"]
    boot = np.random.default_rng(BOOT_SEED).integers(
        len(GRAPHS), size=(20000, len(GRAPHS))
    )
    paired, summary, graphs, per_seed = [], [], [], []

    def table(name):
        v = by_method[name]
        assert len(v) == len(GRAPHS) * len(SEEDS)
        return np.array([[v[g, s] for s in SEEDS] for g in GRAPHS])

    full = table(NAME)
    for name in by_method:
        a = table(name)
        gaps = full - a
        out = dict(run=run, method=name, protocol=groups[name])
        means = a.mean(axis=0)
        for i, g in enumerate(GRAPHS):
            gv = dict(**out, dataset=g)
            for k, m in enumerate(METRICS):
                gv[m] = float(a[i, :, k].mean())
                gv[m + "_sd"] = float(a[i, :, k].std(ddof=1))
                gv[m + "_delta"] = float(gaps[i, :, k].mean())
            graphs.append(gv)
        for j, s in enumerate(SEEDS):
            per_seed.append(dict(**out, seed=s, auroc=means[j, 0], ap=means[j, 1]))
        for k, m in enumerate(METRICS):
            out[m] = float(means[:, k].mean())
            out[m + "_sd"] = float(means[:, k].std(ddof=1))
            if name == NAME:
                continue
            d = gaps[:, :, k].mean(axis=1)
            lo, hi = np.quantile(d[boot].mean(axis=1), [0.025, 0.975])
            loo = (d.sum() - d) / (len(d) - 1)
            paired.append(
                dict(
                    run=run,
                    method=name,
                    metric=m,
                    delta=d.mean(),
                    low=lo,
                    high=hi,
                    wins=int((d > 1e-10).sum()),
                    ties=int((abs(d) <= 1e-10).sum()),
                    losses=int((d < -1e-10).sum()),
                    min_leave_one_graph_out=loo.min(),
                    max_leave_one_graph_out=loo.max(),
                    pair_wins=int((gaps[:, :, k] > 1e-10).sum()),
                    pair_ties=int((np.abs(gaps[:, :, k]) <= 1e-10).sum()),
                    pair_losses=int((gaps[:, :, k] < -1e-10).sum()),
                    positive_seed_macros=int(
                        (gaps[:, :, k].mean(axis=0) > 1e-10).sum()
                    ),
                )
            )
        summary.append(out)
        print(f'{run:8} {name:21} {out["auroc"]:.4f} {out["ap"]:.4f}', flush=True)
    return summary, paired, graphs, per_seed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", nargs="+", choices=RUNS, default=["refit"])
    p.add_argument("--with-archives", action="store_true",
                   help="Also evaluate the locally archived parent and external baseline records")
    p.add_argument("--output", type=Path, default=RESULTS)
    args = p.parse_args()
    tables = {
        t: []
        for t in [
            "metrics",
            "diagnostics",
            "macro",
            "paired",
            "per_graph",
            "per_seed_macro",
        ]
    }
    for run in args.runs:
        rows, diag = collect(run, with_archives=args.with_archives)
        for name, values in zip(tables, [rows, diag, *summarize(rows)]):
            tables[name].extend(values)
    for name, values in tables.items():
        write(args.output / (name + ".csv"), values)


if __name__ == "__main__":
    main()
