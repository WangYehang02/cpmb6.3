"""Independent checks of the score grid, input identity, weights and paired metrics."""

import csv, json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from sources.ziqia.data import sha256, load_labels, GRAPHS, SEEDS
from predict import ARMS, ROOT
from report_html import collect_data


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check():
    report = collect_data(ROOT)
    res = ROOT / "results"
    rows = read(res / "metrics.csv")
    index = {(r["run"], r["dataset"], int(r["seed"]), r["method"]): r for r in rows}
    assert len(rows) == len(index) == 2 * len(GRAPHS) * len(SEEDS) * (len(ARMS) + 13)
    assert len(report["graphs"]) == 15 and set(SEEDS) == {0, 1, 2, 3, 42}
    err = 0.0
    count = 0
    changed = []
    root = ROOT / "sources/detector"
    bundle = json.loads((root / "bundle_manifest.json").read_bytes())
    for k, v in bundle["files"].items():
        assert sha256(root / k) == v, k
    for g in GRAPHS:
        assert sha256(ROOT / "inputs" / (g + ".npz")) == GRAPHS[g]["input_sha256"]
        labels = load_labels(g, ROOT / "labels")
        mask = labels >= 0
        y = labels[mask]
        for s in SEEDS:
            key = f"{g}_s{s}"
            weights = ROOT / "weights" / key
            fit = json.loads((weights / "receipt.json").read_bytes())
            assert (
                fit["status"] == "complete"
                and not fit["labels_read"]
                and fit["new_ae_fits"] == fit["new_flow_fits"] == 1
            )
            assert fit["dataset"] == g and fit["seed"] == s
            assert fit["input_sha256"] == GRAPHS[g]["input_sha256"]
            assert fit["config_sha256"] == sha256(root / "configs" / (g + ".json"))
            assert fit["checkpoint_sha256"] == sha256(weights / "flow.pt")
            assert fit["ae_checkpoint_sha256"] == sha256(weights / "ae.pt")
            assert fit["ae_record_sha256"] == sha256(weights / "ae_record.json")
            top = json.loads((ROOT / "refit" / (key + ".json")).read_bytes())
            assert all(top[k] == v for k, v in fit.items())
            for run in ["refit", "replay"]:
                path = ROOT / "scores" / run / (key + ".npz")
                rec = json.loads(path.with_suffix(".json").read_bytes())
                assert rec["sha256"] == sha256(path) and not rec["labels_read"]
                assert all(sha256(ROOT / f) == v for f, v in rec["code"].items())
                source = (
                    ROOT / ("cache" if run == "replay" else "refit") / (key + ".npz")
                )
                assert sha256(source) == rec["features_sha256"]
                with np.load(path, allow_pickle=False) as pred:
                    assert set(pred.files) == set(ARMS)
                    checked = {}
                    for k, (name, _) in ARMS.items():
                        z = pred[k][mask]
                        signature = z.tobytes()
                        if signature not in checked:
                            checked[signature] = (
                                np.array(
                                    [roc_auc_score(y, z), average_precision_score(y, z)]
                                )
                                * 100
                            )
                        row = index[run, g, s, name]
                        obs = np.array([float(row["auroc"]), float(row["ap"])])
                        err = max(err, float(np.max(abs(checked[signature] - obs))))
                        count += 1
                    smoke = ROOT / "provenance" / ("smoke_" + key + ".npz")
                    if run == "refit" and smoke.is_file():
                        with np.load(smoke) as other:
                            z = other["full"][mask]
                            diff = abs(other["full"] - pred["full"])
                            row = index[run, g, s, ARMS["full"][0]]
                            changed.append(
                                dict(
                                    key=key,
                                    score_mae=float(np.mean(diff)),
                                    max_abs=float(np.max(diff)),
                                    delta_auroc=100 * roc_auc_score(y, z)
                                    - float(row["auroc"]),
                                    delta_ap=100 * average_precision_score(y, z)
                                    - float(row["ap"]),
                                )
                            )
        print("checked", g, flush=True)
    assert err < 1e-9
    checks = read(res / "matched/metrics.csv")
    lookup = {(row["dataset"], int(row["seed"]), row["method"]): row for row in checks}
    assert len(lookup) == len(checks) == 225
    paired_err = 0.0
    for g in GRAPHS:
        y = load_labels(g, ROOT / "labels")
        m = y >= 0
        for s in SEEDS:
            with np.load(ROOT / f"scores/matched/{g}_s{s}.npz") as data:
                for arm, method in [
                    ("full", "融合模型"),
                    ("center", "质心加同一残差修正"),
                    ("direct", "直接编码加同一残差修正"),
                ]:
                    z = data[arm][m]
                    v = lookup[g, s, method]
                    paired_err = max(
                        paired_err,
                        abs(roc_auc_score(y[m], z) * 100 - float(v["auroc"])),
                        abs(average_precision_score(y[m], z) * 100 - float(v["ap"])),
                    )
    assert paired_err < 1.0e-9
    audit = dict(
        metric_rows=len(rows),
        internal_vectors=count,
        max_abs_error_pct=err,
        matched_vectors=len(lookup),
        matched_error_pct=paired_err,
        graph_count=len(GRAPHS),
        seeds=SEEDS,
        fresh_weight_pairs=75,
        smoke=changed,
        files={
            f.relative_to(res).as_posix(): sha256(f) for f in sorted(res.rglob("*.csv"))
        },
    )
    (res / "verification.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit))


if __name__ == "__main__":
    check()
