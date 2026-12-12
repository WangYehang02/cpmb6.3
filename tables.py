"""Export human-readable baseline, ablation and matched-control tables from unrounded metrics."""

from evaluate import read, write, ROOT, RESULTS, NAME, GRAPHS, METRICS

DISPLAY = {
    r["dataset"]: r["display_name"]
    for r in read(ROOT / "sources/detector/configs/effective_parameters.csv")
}
GROUP = dict(
    fusion="完整模型",
    parent="同轮父模型",
    target="仅目标图",
    transfer="有标签源图迁移",
    archive="历史记录",
    ablation="消融",
    control="额外对照",
)
EN = dict(
    zip(
        [
            NAME,
            "自洽 AE",
            "FMGAD-H",
            "去 AE 直接读出",
            "去流生成路径",
            "固定等权融合",
            "去全部高通残差",
            "去解码前残差修正",
            "去潜空间残差能量",
            "去边残差聚合",
            "去极性翻转",
            "去参考分数加和",
            "去特征锚点",
            "去图平滑",
        ],
        [
            "Fusion",
            "Direct AE",
            "FMGAD-H",
            "No direct AE readout",
            "No generated path",
            "Equal mixing",
            "No high-pass terms",
            "No latent shift",
            "No latent energy",
            "No edge aggregation",
            "No polarity reversal",
            "No additive prior",
            "No feature anchor",
            "No graph smoothing",
        ],
    )
)


def pm(row, m, n=2):
    return f"{float(row[m]):.{n}f} ± {float(row[m+'_sd']):.{n}f}"


def signed(x):
    f = float(x)
    return f"{f:+.3f}" if abs(f) >= 0.0005 else ("0" if not f else f"{f:+.2g}")


def fmt_ci(r):
    return "[" + signed(r["low"]) + ", " + signed(r["high"]) + "]"


def md(lines, heads, rows):
    lines.extend(
        ["| " + " | ".join(heads) + " |", "|:---|" + "---:|" * (len(heads) - 1)]
    )
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    lines.append("")


def latex(rows, paired):
    def texpm(r, m):
        return "$" + pm(r, m, 3).replace("±", r"\pm") + "$"

    out = [
        r"% Requires booktabs. Reported values in percent, paired deltas in percentage points.",
        r"\begin{tabular}{lrr}",
        r"\toprule",
        r"Method & AUROC & AP \\",
        r"\midrule",
    ]
    for r in rows:
        if r["protocol"] not in ["fusion", "parent", "target", "transfer"]:
            continue
        name = r["method"]
        if name in ("TFGAD", "UNPrompt"):
            out.append(r"\midrule")
        out.append(
            " & ".join([EN.get(name, name), texpm(r, "auroc"), texpm(r, "ap")]) + r" \\"
        )
    out.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            "",
            r"\par\medskip",
            r"\begin{tabular}{lrrrr}",
            r"\toprule",
            r"Intervention & AUROC & $\Delta$ & AP & $\Delta$ \\",
            r"\midrule",
        ]
    )
    for r in rows:
        if r["protocol"] not in ["fusion", "ablation"]:
            continue
        name = r["method"]
        row = [EN[name]]
        for m in METRICS:
            row.extend(
                [
                    texpm(r, m),
                    (
                        "--"
                        if name == NAME
                        else "$" + signed(paired[name, m]["delta"]) + "$"
                    ),
                ]
            )
        out.append(" & ".join(row) + r" \\")
    out.extend([r"\bottomrule", r"\end{tabular}"])
    (RESULTS / "tables.tex").write_text("\n".join(out) + "\n", encoding="utf-8")


def main():
    def selected(f):
        return [r for r in read(RESULTS / (f + ".csv")) if r["run"] == "refit"]

    macro = selected("macro")
    pairs = {(r["method"], r["metric"]): r for r in selected("paired")}
    bygraph = {(r["method"], r["dataset"]): r for r in selected("per_graph")}
    labels = [
        r["method"]
        for r in macro
        if r["protocol"] in ("fusion", "parent", "target", "transfer")
    ]
    lines = [
        "# 图异常检测融合实验",
        "",
        "[离线交互表](index.html) · [逐种子分数](metrics.csv) · [配对统计](paired.csv) · [方法与复现](../README.md)",
        "",
        "主表采用新训练的 75 组共享权重。15 张图等权，种子为 0、1、2、3、42。数值为百分数的均值 ± 样本标准差。先按种子计算 15 图均值，再跨五个种子求宏平均及标准差。各项 Δ 均为完整模型减该行，单位为百分点。",
        "",
        "## 融合模型与 Baseline",
        "",
        "两种父模型和融合版共用同一批 AE，生成路径共用同一批 H-only 流。外部十种方法的 750 份归档逐节点分数按相同评估掩码重算，保留各自训练预算与监督设定。",
        "",
    ]
    base = []
    for r in macro:
        name = r["method"]
        if name not in labels:
            continue
        row = {"方法": name, "训练来源": GROUP[r["protocol"]]}
        for m in METRICS:
            row[m.upper()] = pm(r, m, 3)
            row["Δ " + m.upper()] = (
                "—" if name == NAME else signed(pairs[name, m]["delta"])
            )
        base.append(row)
    write(RESULTS / "Baseline.csv", base)
    md(lines, base[0].keys(), [r.values() for r in base])
    lines.extend(
        [
            "## 分图比较",
            "",
            "同一图的均值来自全部五个种子。全部方法的分图结果可查看 [AUROC](AUROC.csv) 和 [AP](AP.csv)。",
            "",
        ]
    )
    rows = []
    for g in GRAPHS:
        rows.append(
            [DISPLAY[g]] + [pm(bygraph[n, g], m) for m in METRICS for n in labels[:3]]
        )
    md(lines, ["数据集", "融合 AUROC", "AE", "H-only", "融合 AP", "AE", "H-only"], rows)
    for m in METRICS:
        write(
            RESULTS / (m.upper() + ".csv"),
            [
                {"数据集": DISPLAY[g], **{n: pm(bygraph[n, g], m, 3) for n in labels}}
                for g in GRAPHS
            ]
            + [
                {
                    "数据集": "Macro",
                    **{
                        r["method"]: pm(r, m, 3) for r in macro if r["method"] in labels
                    },
                }
            ],
        )
    lines.extend(
        [
            "## 组件消融",
            "",
            "图级区间以每图五个种子的配对平均差为单位，按图有放回重抽样 20,000 次，取 2.5% 和 97.5% 分位数。胜平负按图计，差值绝对值不超过 1e-10 个百分点计平。区间没有做多重比较校正。",
            "",
        ]
    )
    ab = []
    for r in macro:
        if r["protocol"] != "ablation":
            continue
        row = {"移除或替换": r["method"]}
        for m in METRICS:
            v = pairs[r["method"], m]
            row[m.upper()] = pm(r, m, 3)
            row["Δ " + m.upper()] = signed(v["delta"])
            row[m.upper() + " 95% 区间"] = fmt_ci(v)
            row[m.upper() + " 胜/平/负"] = "/".join(
                v[k] for k in ["wins", "ties", "losses"]
            )
        ab.append(row)
    write(RESULTS / "消融实验.csv", ab)
    md(lines, ab[0].keys(), [r.values() for r in ab])
    controls = [row["移除或替换"] for row in ab]
    positive = [sum(float(pairs[n, m]["low"]) > 0 for n in controls) for m in METRICS]
    allfive = sum(
        all(int(pairs[n, m]["positive_seed_macros"]) == 5 for m in METRICS)
        for n in controls
    )
    lines.extend(
        [
            f"{len(ab)} 项干预中，有 {allfive} 项在每个种子的 15 图宏平均上都显示两项指标正向。AUROC 有 {positive[0]} 项的区间严格高于零，AP 有 {positive[1]} 项。部分图不触发相应路径，因而可能出现很多平局。",
            "",
            "## 生成路径的配对复核",
            "",
            "使用主表的 75 组权重重新推理。保持修正、极性、锚点及融合规则不变，仅改变生成端点的来源。此处差值基于同一进程内的完整模型。原表的“去流生成路径”是整个路径的效果，不能将其全归于流拟合。",
            "",
        ]
    )
    mp = {(r["method"], r["metric"]): r for r in read(RESULTS / "matched/paired.csv")}
    rows = []
    for r in read(RESULTS / "matched/macro.csv"):
        row = [r["method"]]
        for m in METRICS:
            v = mp.get((r["method"], m))
            row.extend(
                [pm(r, m, 3), signed(v["delta"]) + " " + fmt_ci(v) if v else "—"]
            )
        rows.append(row)
    md(lines, ["参考端点", "AUROC", "Δ 与 95% 区间", "AP", "Δ 与 95% 区间"], rows)
    lines.extend(
        [
            "## 历史结果和替代方案",
            "",
            "历史表和本轮新权重结果分开保存。历史 AE 的 AP 按归档分数补算。",
            "",
        ]
    )
    md(
        lines,
        ["方法", "类别", "AUROC", "AP"],
        [
            [r["method"], GROUP[r["protocol"]], pm(r, "auroc", 3), pm(r, "ap", 3)]
            for r in macro
            if r["protocol"] in ["control", "archive"]
        ],
    )
    lines.append(
        "本轮使用历史权重在同一批图上开发评分规则并比较候选。重新训练检验了可复现性，不能据此推断在全新数据集上的增益。三个 Amazon 版本分别计权，图之间可能相关。"
    )
    (RESULTS / "实验报告.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    latex(macro, pairs)


if __name__ == "__main__":
    main()
