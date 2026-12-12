"""Build results/index.html from the paired experiment CSV files. Python stdlib only."""

import csv
import json
import math
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PROTOCOLS = ("fusion", "parent", "target", "transfer", "archive", "ablation", "control")
RUNS = ("refit", "replay")
METRICS = ("auroc", "ap")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def collect_data(root):
    registry = json.loads((root / "sources/ziqia/datasets.json").read_bytes())
    seeds = registry["seeds"]
    names = {
        r["dataset"]: r["display_name"]
        for r in read_csv(root / "sources/detector/configs/effective_parameters.csv")
    }
    graphs = list(registry["graphs"])
    rows, paired = {}, {}
    index = {run: {} for run in RUNS}
    for row in read_csv(root / "results/metrics.csv"):
        run, method, graph, protocol, seed = (
            row["run"],
            row["method"],
            row["dataset"],
            row["protocol"],
            int(row["seed"]),
        )
        key = run, method, graph, seed
        if (
            run not in RUNS
            or graph not in graphs
            or seed not in seeds
            or key in rows
            or protocol not in PROTOCOLS
            or not method
            or index[run].setdefault(method, protocol) != protocol
        ):
            raise ValueError(f"Invalid or duplicate score {key}, {protocol}")
        rows[key] = {metric: float(row[metric]) for metric in METRICS}
        if not all(0 <= value <= 100.000000001 for value in rows[key].values()):
            raise ValueError(f"Invalid score {key}")
    for row in read_csv(root / "results/paired.csv"):
        run, method, metric = row["run"], row["method"], row["metric"].lower()
        key = run, method, metric
        if (
            key in paired
            or metric not in METRICS
            or method not in index[run]
            or index[run][method] == "fusion"
        ):
            raise ValueError(f"Invalid or duplicate contrast {key}")
        delta, low, high = (float(row[k]) for k in ("delta", "low", "high"))
        counts = [int(row[k]) for k in ("wins", "ties", "losses")]
        if (
            not all(math.isfinite(v) for v in (delta, low, high))
            or low > high
            or min(counts) < 0
            or sum(counts) != len(graphs)
        ):
            raise ValueError(f"Invalid paired data {key}")
        paired[key] = dict(delta=delta, low=low, high=high, counts=counts)

    def summary(values):
        return dict(
            avg=statistics.mean(values), sd=statistics.stdev(values), values=values
        )

    report = dict(seeds=seeds, graphs=[dict(id=g, name=names[g]) for g in graphs])
    for run, protocols in index.items():
        if list(protocols.values()).count("fusion") != 1:
            raise ValueError(f"{run} needs exactly one fusion method")
        report[run] = {}
        for metric in METRICS:
            series = []
            for method in sorted(
                protocols, key=lambda m: PROTOCOLS.index(protocols[m])
            ):
                points = [
                    summary([rows[run, method, g, s][metric] for s in seeds])
                    for g in graphs
                ]
                macro = summary(
                    [statistics.mean(v) for v in zip(*(p["values"] for p in points))]
                )
                item = dict(
                    name=method, group=protocols[method], points=[macro, *points]
                )
                if item["group"] != "fusion":
                    pair = paired[run, method, metric]
                    diff = series[0]["points"][0]["avg"] - macro["avg"]
                    if abs(pair["delta"] - diff) > 0.0001:
                        raise ValueError(
                            f"Contrast differs from grid {run} {method} {metric}"
                        )
                    item.update(pair)
                series.append(item)
            report[run][metric] = series
    supplement = root / "results/matched"
    if (supplement / "paired.csv").exists():
        report["matched"] = {}
        pair = {
            (r["method"], r["metric"]): r for r in read_csv(supplement / "paired.csv")
        }
        for metric in METRICS:
            entries = []
            for row in read_csv(supplement / "macro.csv"):
                item = dict(
                    name=row["method"],
                    group=row["protocol"],
                    points=[
                        dict(avg=float(row[metric]), sd=float(row[metric + "_sd"]))
                    ],
                )
                if item["group"] != "fusion":
                    c = pair[item["name"], metric]
                    item.update(
                        delta=float(c["delta"]),
                        low=float(c["low"]),
                        high=float(c["high"]),
                        counts=[int(c[k]) for k in ("wins", "ties", "losses")],
                    )
                entries.append(item)
            report["matched"][metric] = entries
    return report


def build(root=ROOT):
    data = json.dumps(
        collect_data(root), ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    target = root / "results/index.html"
    target.write_text(
        PAGE.replace("__DATA__", data.replace("<", "\\u003c")), encoding="utf-8"
    )
    return target


PAGE = r"""<!doctype html>
<html lang="zh-Hans">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>图异常检测 · 融合实验</title>
<style>
*{box-sizing:border-box}
:root{--ink:#182f41;--muted:#536b79;--edge:#dce5e9;--bg:#f2f5f7;--good:#08735d;--bad:#af4029;--navy:#102c41}
body{margin:0;font:14px/1.6 "Segoe UI","Microsoft YaHei",sans-serif;color:var(--ink);background:var(--bg);font-variant-numeric:tabular-nums}
.wrap{max-width:1540px;padding-inline:clamp(14px,4vw,60px);margin:auto}
h1,h2,p{margin:0}h1{font-size:clamp(24px,3vw,34px);letter-spacing:.02em;font-weight:650}
h2{font-size:20px;font-weight:650}
header{background:var(--navy);color:#fff}
header .wrap{padding-block:28px 30px;display:flex;align-items:end;justify-content:space-between;gap:16px;flex-wrap:wrap}
header p{color:#c6d8e3;margin-top:6px}
.tag{display:flex;align-items:center;gap:9px;color:#8edec5;letter-spacing:.15em;font:600 12px/1.6 "Segoe UI",sans-serif;margin-bottom:6px}
nav{display:flex;gap:6px 14px;flex-wrap:wrap;align-items:center}
nav a{color:#e2ebf2;text-underline-offset:5px}
nav a:hover{color:#91e4c8}
button,select{font:inherit;color:inherit;cursor:pointer}button{border:none;background:transparent}button:hover{color:#006a5c}
:focus-visible{outline:3px solid #d99216;outline-offset:-2px}
.filters{position:sticky;top:0;z-index:8;background:white;border-bottom:1px solid var(--edge);box-shadow:0 2px 6px #162f4310}
.filters .wrap,.flex{display:flex;flex-wrap:wrap;align-items:center;gap:10px 22px;justify-content:space-between}
.filters .wrap{padding-block:12px}
.switch{background:#eef2f4;padding:3px;border-radius:9px;display:inline-flex;gap:2px;max-width:100%}
.switch button{padding:6px 15px;border-radius:7px;color:#3b5463;font-weight:600}
.switch button[aria-pressed=true]{color:#fff;background:var(--navy)}
.switch button:hover:not([aria-pressed=true]){background:#dce8ed}
.subtle,small{color:var(--muted);font-size:13px}
.summary{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));background:white;border:1px solid var(--edge);border-radius:13px;margin:22px 0 12px;padding-block:20px}
.stat{padding-inline:clamp(14px,2vw,30px);overflow-wrap:anywhere}
.stat+.stat{border-left:1px solid var(--edge)}
.stat b{display:block;font:600 clamp(25px,2.5vw,34px)/1.3 "Segoe UI",sans-serif;margin:6px 0 4px}
.stat b small{font-size:16px;font-weight:500}
.positive{color:var(--good)}.negative{color:var(--bad)}.neutral{color:var(--muted)}
section{margin-block:22px;scroll-margin-top:88px;background:white;border:1px solid var(--edge);border-radius:13px;overflow:hidden}
.pad{padding:20px clamp(13px,2.2vw,28px)}
.head p{color:var(--muted);margin-top:5px}
.number{display:inline-block;color:#17756a;margin-right:12px;font:600 15px "Segoe UI",sans-serif}
.scroller{overflow:auto;border-top:1px solid var(--edge);max-height:75vh;scrollbar-color:#9eb2be #eff4f6}
table{border-spacing:0;width:100%;text-align:right;white-space:nowrap;font-size:14px}
th,td{padding:10px 14px;border-bottom:1px solid #e8edef}
th{font-weight:600}
thead th{position:sticky;top:0;z-index:3;color:#405966;background:#f2f6f8;vertical-align:bottom;font-size:13px}
thead th small{font-weight:400;display:block;font-size:12px}
tr>:first-child{position:sticky;left:0;text-align:left;z-index:2;background:white;border-right:1px solid var(--edge)}
thead tr>:first-child{z-index:4;background:#f2f6f8}
tbody tr:last-child>*{border-bottom:0}
tbody tr:hover>:is(th,td){box-shadow:inset 0 0 0 999px #6597b00c}
tbody tr:hover th{background:#f3f8fa}
tr.macro>:is(th,td){border-bottom:2px solid #bcced5;background:#f0f6f8;font-weight:600}
table .model{text-align:left;white-space:normal;overflow-wrap:anywhere;min-width:160px;width:25%;max-width:290px}
.model small{display:block;font-weight:400;font-size:12px}
.matrix thead th:not(:first-child){white-space:normal;min-width:150px;max-width:230px;overflow-wrap:anywhere;text-align:center}
.matrix tbody td{padding:0;text-align:center}
.cell{display:block;padding:10px;width:100%;color:inherit}
.cell:hover{outline:2px solid #3d8580;outline-offset:-2px}
.rank{display:inline-block;text-align:center;min-width:1.5em;font-size:12px;border-radius:4px;font-weight:700;padding:1px 4px;vertical-align:1px}
.matrix td.r1,.r1,tr.macro td.r1{background:#d9f2e9;color:#086450}
.matrix td.r2,.r2,tr.macro td.r2{background:#e3effd;color:#295591}
.matrix td.r3,.r3,tr.macro td.r3{background:#fff0d9;color:#885213}
.matrix td[class^=r] .cell{font-weight:650}
.legend{display:flex;flex-wrap:wrap;align-items:center;gap:8px;font-size:13px;color:var(--muted);margin-top:12px}
.matrix .sd{opacity:.83;font-size:.9em}
.matrix .fusion-col{border-bottom:3px solid #12846e}
.matrix .value{position:relative}
.chart{width:22%;min-width:150px}.rail{position:relative;height:20px;background:linear-gradient(to right,#e8eff4 0 1px,transparent 1px 100%);background-size:25%}
.rail:before{content:"";position:absolute;left:50%;height:100%;border-left:1px solid #7e98a6}
.interval{height:4px;top:8px;background:currentColor;opacity:.56;border-radius:4px;position:absolute}
.dot{width:10px;height:10px;border-radius:50%;background:currentColor;position:absolute;top:5px;margin-left:-5px;box-shadow:0 0 0 1px #fff}
.highlight th,.highlight td{background:#e9f6f2;color:var(--good)}
details{border-top:1px solid var(--edge)}
summary{padding:14px clamp(13px,2.2vw,28px);font-weight:600;color:#204d65;cursor:pointer}
summary:hover{background:#f4f7f9}
.notes{display:grid;grid-template-columns:1fr 1fr;gap:16px 38px;color:var(--muted);margin-top:14px}
.notes strong{display:block;margin-bottom:3px;color:var(--ink)}
footer{padding:0 0 36px;color:var(--muted);font-size:13px}
dialog{border:0;border-radius:13px;color:inherit;width:min(560px,96vw);padding:0;box-shadow:0 12px 64px #0c223c3a}
dialog::backdrop{background:#142b3c7d}
dialog .pad{overflow-wrap:anywhere}
dialog button{background:#ecf1f4;padding:5px 14px;border-radius:8px}
dialog .scroller{max-height:52vh}
dialog th,dialog td{padding:10px}
@media(max-width:870px){
 .summary{grid-template-columns:1fr 1fr;gap:20px 0}.stat:nth-child(3){border-left:none}
 .filters .subtle{display:none}.notes{grid-template-columns:1fr}
}
@media(max-width:620px){
 .filters .wrap{gap:6px;padding-block:8px}.switch button{font-size:13px;padding:6px 9px}
 .filters .switch button{padding:6px 7px}
 section{scroll-margin-top:110px}header .wrap{padding-block:18px}
 h2{font-size:18px}.stat b small{font-size:14px}.stat{padding-inline:11px}.stat b{font-size:22px}
 table{font-size:13px}th,td{padding:9px}.matrix thead th:not(:first-child){min-width:128px}
 table .model,table tr>:first-child{min-width:110px;max-width:120px;white-space:normal;overflow-wrap:anywhere}
 .cell{padding:10px 6px}.rank{font-size:11px}
 dialog table tr>:first-child{min-width:60px}
}
</style>
</head>
<body>
<header><div class="wrap">
 <div><div class="tag"><svg aria-hidden="true" width="24" height="22" viewBox="0 0 24 22" fill="currentColor"><path d="M4 6L18 3L12 18L4 6" stroke="currentColor" fill="none" stroke-width="1.5"/><circle cx="4" cy="6" r="3"/><circle cx="18" cy="3" r="3"/><circle cx="12" cy="18" r="3"/></svg> FMGAD &nbsp; / &nbsp; GRAPH ANOMALY DETECTION</div>
 <h1>图异常检测 · 融合实验</h1><p id="scope"></p></div>
 <nav><a href="#macro">总体对比</a><a href="#graphs">逐图结果</a><a href="#ablation">消融实验</a><a href="#notes">评估说明</a></nav>
</div></header>
<div class="filters"><div class="wrap">
 <div class="switch" aria-label="实验版本"><button data-run="refit">重新训练</button><button data-run="replay">归档权重回放</button></div>
 <span class="subtle" id="source"></span>
 <div class="switch" aria-label="评价指标"><button data-metric="auroc">AUROC</button><button data-metric="ap">AP</button></div>
</div></div>
<main class="wrap">
 <div class="summary" id="summary" aria-live="polite"></div>
 <p class="subtle" id="caution"></p>
 <section id="macro">
   <div class="head pad"><h2><span class="number">01</span>基线与父模型对比</h2>
   <p>按宏均值由高到低排列。Δ 为融合模型减去该行方法，正值表示融合模型更高。横线为配对 95% 区间，圆点标出均值差，中央竖线为零。</p></div>
   <div id="overview"></div><div id="history"></div>
 </section>
 <section id="graphs">
   <div class="head pad">
   <div class="flex"><h2><span class="number">02</span>逐图性能</h2>
    <div class="switch" aria-label="显示范围"><button data-view="baseline">主表</button><button data-view="all">全部方法</button></div>
   </div>
   <p id="tableNote"></p>
   <div class="legend"><b class="rank r1">第 1</b><b class="rank r2">第 2</b><b class="rank r3">第 3</b>
   本行按未舍入均值排名，同分并列。横向滚动查看各列，点击数值查看五个种子。</div>
   </div><div id="matrix"></div>
 </section>
 <section id="ablation">
   <div class="head pad"><h2><span class="number">03</span>核心组件消融</h2>
   <p>每行在完整模型中单独移除或替换一项。胜、平、负按各图五个种子的均值比较，顺序均以完整模型为准。</p></div>
   <div id="ablationStats"></div>
   <div class="head pad"><h2>逐图贡献</h2><p>完整模型减消融对照，单位为百分点。点击数值可核对逐种子差值和原始指标。</p></div>
   <div id="ablationGrid"></div>
   <details id="controlBlock"><summary>额外对照与替代方案</summary><div id="controls"></div></details>
   <div id="matchedBlock">
    <div class="head pad"><h2>流生成本身带来多少收益</h2>
    <p>在同一进程里重载 75 组新权重，保留相同的残差修正规则，分别用流生成、图质心和直接编码作为解码起点。Δ 相对本次复算的完整模型计算。GPU 归约顺序会造成细小数值差别。</p></div>
    <div id="matchedResults"></div>
   </div>
 </section>
 <section class="pad" id="notes"><h2><span class="number">04</span>评估说明</h2>
   <div class="notes">
   <p><strong>两次运行使用相同的图</strong>主表重新训练共享网络。回放组加载归档权重，曾用于比较全局评分规则。两组的图与种子相同。重训检验可复现性，无法替代独立新图验证。</p>
   <p><strong>外部方法沿用已有实验记录</strong>六种目标图方法和四种迁移方法来自既有基线实验。迁移方法使用带标签的外部源图，所获监督信息与目标图无监督方法不同。切换运行组不会重新训练这些基线。</p>
   <p><strong>AUROC 和 AP 均以百分数报告</strong>AUROC 衡量异常节点排在正常节点之前的能力，AP 为平均精确率。两者均越高越好。只评价已知标签节点，未知标签不计入指标。</p>
   <p><strong>每张图等权</strong>每格给出五个种子的均值与样本标准差。宏均值先对每个种子的全部图等权平均，再对五个种子的宏分数计算均值与样本标准差。</p>
   <p><strong>图级配对区间</strong>先对同一张图上的种子取均值，再按图配对重采样计算 95% bootstrap 区间。区间包含零表示平均增益方向仍有不确定性。区间描述现有实验，不能排除开发阶段选择方案的影响。</p>
   <p><strong>如何解读正向贡献</strong>平均差为正只说明该组比较的宏均值更高。逐图或逐种子的结果可能反向。极小的非零差以科学计数法显示，避免把微小差异误读为平局。</p>
   </div>
 </section>
 <footer>FMGAD · 离线实验报告　所有表格及种子明细均内嵌于本文件。</footer>
</main>
<dialog id="popup" aria-labelledby="popupTitle"><div class="pad">
 <div class="flex"><h2 id="popupTitle"></h2><button id="close" type="button">关闭</button></div>
 <p id="popupSubtitle" class="subtle"></p></div><div id="seedTable"></div>
</dialog>
<script>
"use strict";
const data = __DATA__;
const $ = id => document.getElementById(id);
const kind = {fusion:"融合模型",parent:"父模型",target:"目标图基线",transfer:"有标签源图迁移",
              archive:"历史记录",ablation:"核心消融",control:"额外对照"};
const runTitle = {refit:"重新训练",replay:"归档权重回放"};
const format = (x,n=2) => x.toFixed(n);
const sign = (x,n=3) => (x>0?"+":x<0?"−":"") + (x && +format(Math.abs(x),n)===0 ? Math.abs(x).toExponential(1) : format(Math.abs(x),n));
const tone = x => x>0?"positive":x<0?"negative":"neutral";
const value = p => `${format(p.avg)} <span class="sd">± ${format(p.sd)}</span>`;
const esc = str => str.replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll(`"`,"&quot;");
const state = {metric:"auroc",run:"refit",view:"baseline"};
const metric = () => state.metric.toUpperCase();
const datasets = [{name:"宏平均",id:"macro"},...data.graphs];
const series = () => data[state.run][state.metric];
const baseline = m => ["fusion","parent","target","transfer"].includes(m.group);
const rank = (items, item, graph) => 1 + items.filter(other=>other.points[graph].avg>item.points[graph].avg).length;
const descending = (a,b) => b.points[0].avg-a.points[0].avg;
const table = (head,body,caption,cls="") => `<div class="scroller" tabindex="0" role="region" aria-label="${caption}"><table class="${cls}" aria-label="${caption}"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`;
const shown = (id,yes) => $(id).hidden = !yes;
function summary(main,ablations){
  const full = main[0], f = full.points[0];
  const parent = main.filter(m=>m.group==="parent").sort(descending)[0];
  const external = main.filter(m=>["target","transfer"].includes(m.group)).sort(descending)[0];
  const stat = (text,v,desc,cls="") => `<div class="stat"><span class="subtle">${text}</span><b class="${cls}">${v}</b><small>${desc}</small></div>`;
  const gap = (m,title) => m ? stat(title,sign(m.delta)+` <small>百分点</small>`,esc(m.name),tone(m.delta)) : "";
  $("summary").innerHTML = stat("融合模型 · "+metric()+" (%)",`${format(f.avg,3)} <small>± ${format(f.sd,3)}</small>`,
                               `主表第 ${rank(main,full,0)} 名，共 ${main.length} 种方法`)
    + gap(parent,"相较最强父模型") + gap(external,"相较最强外部基线")
    + stat("宏均值为正的消融项",`${ablations.filter(m=>m.delta>0).length} <small>/ ${ablations.length}</small>`,
           `其中 ${ablations.filter(m=>m.low>0).length} 项的区间下限大于零`);
  $("source").textContent = state.run==="refit" ? "主实验 · 重新拟合共享网络" : "复核实验 · 加载归档模型重新推理";
  $("caution").textContent = `当前为${runTitle[state.run]}组。两组使用相同的开发图。外部结果沿用存档，其中四种迁移方法使用带标签的源图。`;
}
function contrasts(items,caption,ranked=false){
  const scale = Math.max(1e-9,...items.flatMap(m=>m.group==="fusion"?[]:[Math.abs(m.low),Math.abs(m.high),Math.abs(m.delta)]));
  const position = x => 50 + 46*x/scale;
  const head = `<th scope="col" class="model">方法</th><th scope="col">${metric()} (%)<small>宏均值 ± 样本标准差</small></th>
    <th scope="col">Δ<small>百分点</small></th><th scope="col" class="chart" style="text-align:center">差值与区间<small>± ${format(scale,2)} 个百分点</small></th>
    <th scope="col">95% 区间</th><th scope="col">胜 / 平 / 负<small>图数</small></th>`;
  const body = items.map(m=>{
    const full = m.group==="fusion", p=m.points[0];
    const k=ranked ? rank(items,m,0):0;
    const badge=ranked ? `<span class="rank ${k<4?"r"+k:""}">${k}</span> ` : "";
    const label=`<th scope="row" class="model">${badge}${esc(m.name)}${ranked?"<small>"+kind[m.group]+"</small>":""}</th>`;
    if(full) return `<tr class="highlight">${label}<td>${value(p)}</td><td>参照</td><td class="chart"><div class="rail"></div></td><td>—</td><td>—</td></tr>`;
    const cls=tone(m.delta);
    return `<tr>${label}<td>${value(p)}</td><td class="${cls}"><b>${sign(m.delta)}</b></td>
    <td class="chart ${cls}"><div class="rail" aria-hidden="true">
    <span class="interval" style="left:${position(m.low)}%;width:${position(m.high)-position(m.low)}%"></span>
    <span class="dot" style="left:${position(m.delta)}%"></span></div></td>
    <td>[${sign(m.low)}, ${sign(m.high)}]</td><td>${m.counts.join(" / ")}</td></tr>`;
  }).join("");
  return table(head,body,caption);
}
function matrix(items,difference=false){
  const all = series(), full=all[0];
  const head = `<th scope="col">数据集<small>${difference?"差值 · 百分点":metric()+" (%)"}</small></th>` + items.map(m=>
    `<th scope="col" class="${m.group==="fusion"?"fusion-col":""}">${esc(m.name)}<small>${kind[m.group]}</small></th>`).join("");
  const body = datasets.map((d,i)=>{
    const row = items.map(m=>{
      const p = m.points[i], k = difference ? 0:rank(items,m,i);
      const delta = full.points[i].avg - p.avg;
      const cls = difference ? tone(delta) : k<=3?"r"+k:"";
      const label = difference ? sign(delta) : value(p);
      return `<td class="${cls}"><button class="cell" data-id="${all.indexOf(m)}" data-graph="${i}" data-diff="${Number(difference)}"
        title="${esc(m.name)} · ${esc(d.name)}${difference?"":" · 第 "+k+" 名"} · 查看种子明细">${label}</button></td>`;
    }).join("");
    return `<tr class="${i===0?"macro":""}"><th scope="row" title="${esc(d.id)}">${esc(d.name)}</th>${row}</tr>`;
  }).join("");
  return table(head,body,difference?"逐图贡献":"逐图性能","matrix");
}
function showSeeds(id,graph,diff){
  const all = series(), item = all[id];
  const compare = diff || id!==0;
  $("popupTitle").textContent = item.name+" · "+datasets[graph].name;
  $("popupSubtitle").textContent = `${runTitle[state.run]} · ${metric()} (%)`+(compare?" · Δ 为完整模型减当前方法，单位为百分点":"");
  const head = "<th>种子</th><th>当前方法</th>"+(compare?"<th>完整模型</th><th>Δ</th>":"");
  const body = data.seeds.map((s,j)=>{
    const a = item.points[graph].values[j], f = all[0].points[graph].values[j];
    return `<tr><th scope="row">${s}</th><td>${format(a,5)}</td>`+ (compare?
      `<td>${format(f,5)}</td><td class="${tone(f-a)}">${sign(f-a,5)}</td>`:"")+"</tr>";
  }).join("");
  $("seedTable").innerHTML=table(head,body,"种子明细");
  $("popup").showModal();
}
function render(){
  for(const key of Object.keys(state)){
    document.querySelectorAll(`[data-${key}]`).forEach(btn=>btn.setAttribute("aria-pressed",String(btn.dataset[key]===state[key])));
  }
  const items = series(), main = items.filter(baseline);
  const group = k => items.filter(m=>m.group===k);
  const ablations = group("ablation"), extra=group("control"), archived=group("archive");
  summary(main,ablations);
  $("overview").innerHTML = contrasts([...main].sort(descending),"主表",true);
  $("history").innerHTML = archived.length?`<details><summary>历史记录 · 不计入主表排名</summary>${contrasts(archived,"历史记录")}</details>`:"";
  $("tableNote").textContent = state.view==="baseline" ? "主表比较融合模型、两个父模型与十种外部基线。每格为均值 ± 样本标准差。"
    : "当前将历史记录、核心消融与额外对照一并纳入排名。每格为均值 ± 样本标准差。";
  $("matrix").innerHTML = matrix(state.view==="baseline"?main:items);
  $("ablationStats").innerHTML=contrasts(ablations,"消融宏均值");
  $("ablationGrid").innerHTML=matrix(ablations,true);
  shown("controlBlock",extra.length>0);
  $("controls").innerHTML=extra.length?contrasts(extra,"额外对照")+matrix(extra,true):"";
  shown("matchedBlock",state.run==="refit" && !!data.matched);
  if(data.matched) $("matchedResults").innerHTML=contrasts(data.matched[state.metric],"流生成配对复核");
}
document.addEventListener("click",event=>{
  const btn=event.target.closest("button");
  if(!btn) return;
  for(const key of Object.keys(state)){
    if(btn.dataset[key]!==undefined){
      state[key]=btn.dataset[key];render();return;
    }
  }
  if(btn.dataset.id!==undefined) showSeeds(+btn.dataset.id,+btn.dataset.graph,+btn.dataset.diff);
});
$("close").addEventListener("click",()=>$("popup").close());
$("scope").textContent=`${data.graphs.length} 个数据集 · 训练种子 ${data.seeds.join("、")} · 每组 ${data.graphs.length*data.seeds.length} 个图与种子组合`;
render();
</script>
</body></html>
"""


if __name__ == "__main__":
    print(build())
