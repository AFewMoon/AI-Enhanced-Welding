"""生成 dHash 阈值校准的人工盲评包（HTML + 缩略图 + manifest）。

用法：
  python make_annotation.py --per-bin 40 --datasets hf-od riawelc
浏览器打开 annotation/index.html，点完导出 answers.csv 放到 annotation/ 下，
再运行 score_annotation.py。
"""
from __future__ import annotations

import argparse
import html
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import adapters  # noqa: E402
import core as K  # noqa: E402

ROOT = HERE.parents[2]
ANN = HERE.parent / "annotation"
BINS = [(0, 4), (5, 8), (9, 12), (13, 16), (17, 64)]


def sample_pairs(records, per_bin: int, seed: int = 0, max_draws: int = 4_000_000):
    n = len(records)
    hashes = np.array([int(r["dhash"]) for r in records], dtype=np.uint64)
    rng = np.random.default_rng(seed)
    out = {}
    for lo, hi in BINS:
        found: list[tuple[int, int]] = []
        seen = set()
        draws = 0
        batch = 200_000
        while len(found) < per_bin and draws < max_draws:
            i = rng.integers(0, n, size=batch)
            j = rng.integers(0, n, size=batch)
            keep = i < j
            i, j = i[keep], j[keep]
            d = np.bitwise_count(hashes[i] ^ hashes[j])
            sel = (d >= lo) & (d <= hi)
            for a, b, dd in zip(i[sel].tolist(), j[sel].tolist(), d[sel].tolist()):
                key = (a, b)
                if key in seen:
                    continue
                seen.add(key)
                found.append((a, b, int(dd)))
                if len(found) >= per_bin:
                    break
            draws += batch
        out[(lo, hi)] = {"draws": draws, "pairs": found}
    return out


def build(datasets: list[str], per_bin: int, seed: int = 20261226) -> None:
    pools = {}
    if "hf-od" in datasets:
        recs, _ = adapters.hf_od_records()
        pools["hf-od"] = recs
    if "riawelc" in datasets:
        recs, _ = adapters.riawelc_records()
        pools["riawelc"] = recs

    pairs_dir = ANN / "pairs"
    pairs_dir.mkdir(parents=True, exist_ok=True)
    # clean old thumbnails
    for f in pairs_dir.glob("*"):
        f.unlink()

    manifest = []
    ui_pairs = []
    pid = 0
    for ds, recs in pools.items():
        res = sample_pairs(recs, per_bin, seed=seed)
        for (lo, hi), info in res.items():
            got = info["pairs"]
            print(f"{ds} bin {lo}-{hi}: found {len(got)} (draws={info['draws']})")
            for a, b, dd in got:
                pid += 1
                tag = f"p{pid:04d}"
                pa = pairs_dir / f"{tag}_a.jpg"
                pb = pairs_dir / f"{tag}_b.jpg"
                for rec, dst in ((recs[a], pa), (recs[b], pb)):
                    with Image.open(K.lp(rec["path"])) as im:
                        im = im.convert("RGB")
                        im.thumbnail((320, 320), Image.BILINEAR)
                        im.save(dst, quality=82)
                manifest.append({"pair_id": tag, "dataset": ds, "dist": dd,
                                 "a_id": recs[a]["id"], "b_id": recs[b]["id"]})
                ui_pairs.append({"id": tag, "a": f"pairs/{tag}_a.jpg", "b": f"pairs/{tag}_b.jpg"})
    random.Random(seed).shuffle(ui_pairs)
    (ANN / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
    (ANN / "index.html").write_text(_html(ui_pairs), encoding="utf-8")
    print(f"wrote {len(manifest)} pairs -> {ANN}")


def _html(pairs: list[dict]) -> str:
    data = json.dumps(pairs, ensure_ascii=False)
    return HTML_TEMPLATE.replace("__PAIRS__", data)


HTML_TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>leakbench 人工盲评</title>
<style>
  body{font-family:system-ui,"Microsoft YaHei",sans-serif;background:#101418;color:#e8edf2;margin:0;padding:18px}
  h1{font-size:18px;margin:0 0 6px}
  .sub{color:#8fa0b3;font-size:13px;line-height:1.6;margin-bottom:10px}
  .bar{height:8px;background:#24303d;border-radius:4px;overflow:hidden;margin:8px 0}
  .bar>div{height:100%;background:#3fa9f5;width:0}
  .row{display:flex;gap:14px;align-items:flex-start;flex-wrap:wrap}
  .card{background:#18212b;border-radius:10px;padding:10px}
  .card img{width:320px;height:320px;object-fit:contain;background:#0b0f13;border-radius:6px;display:block}
  .cap{font-size:12px;color:#8fa0b3;margin-top:4px;text-align:center}
  .btns{display:flex;gap:10px;margin-top:14px;flex-wrap:wrap}
  button{font-size:15px;padding:10px 16px;border-radius:8px;border:0;cursor:pointer;background:#24303d;color:#e8edf2}
  button.y{background:#1f7a4c} button.n{background:#8a3b3b} button.q{background:#5b4b8a}
  button.out{background:#2b6cb0}
  button:disabled{opacity:.35;cursor:not-allowed}
  .status{font-size:13px;color:#9fb2c6;margin-top:6px}
  kbd{background:#2a3643;padding:1px 6px;border-radius:4px;font-size:12px}
  #done{display:none;background:#1f7a4c;padding:14px;border-radius:8px;margin-top:12px}
</style>
</head>
<body>
<h1>leakbench 人工盲评：两图是否同源？</h1>
<div class="sub">
  判断标准：两张图是否来自<b>同一张原图 / 同一条焊缝 / 同一次拍摄 / 同一张底片</b>（包括裁剪、平移、缩放、旋转、亮度/对比度变化、格式转换后的版本）→ “同源”；<br>
  仅外观相似但明显不是同一处（例如不同焊缝的相似气孔）→ “不同源”；拿不准 → “不确定”。共 <span id="total"></span> 对，答案自动存在浏览器本地。<br>
  快捷键：<kbd>1</kbd> 同源 · <kbd>0</kbd> 不同源 · <kbd>?</kbd> 不确定 · <kbd>←</kbd> 上一对
</div>
<div class="bar"><div id="prog"></div></div>
<div class="status" id="status"></div>
<div class="row" style="margin-top:12px">
  <div class="card"><img id="imgA" alt="A"><div class="cap">图 A</div></div>
  <div class="card"><img id="imgB" alt="B"><div class="cap">图 B</div></div>
</div>
<div class="btns">
  <button class="y" id="btnY">同源 (1)</button>
  <button class="n" id="btnN">不同源 (0)</button>
  <button class="q" id="btnQ">不确定 (?)</button>
  <button id="btnPrev">← 上一对</button>
  <button class="out" id="btnExport">导出 answers.csv</button>
</div>
<div id="done">已全部完成，请点“导出 answers.csv”，把文件保存到本目录（与 index.html 同级）。</div>
<script>
const PAIRS = __PAIRS__;
const KEY = "leakbench_annotation_v1";
let answers = JSON.parse(localStorage.getItem(KEY) || "{}");
let idx = 0;
const $ = id => document.getElementById(id);
$("total").textContent = PAIRS.length;
function firstUnanswered(from){
  for(let k=0;k<PAIRS.length;k++){ const i=(from+k)%PAIRS.length; if(!(PAIRS[i].id in answers)) return i; }
  return -1;
}
function render(){
  if(idx<0) idx = 0;
  const p = PAIRS[idx];
  $("imgA").src = p.a; $("imgB").src = p.b;
  const done = Object.keys(answers).length;
  $("prog").style.width = (100*done/PAIRS.length) + "%";
  $("status").textContent = `第 ${idx+1} / ${PAIRS.length} 对 · 已答 ${done} · 当前 ${p.id} · 本题答案：${answers[p.id] ?? "未答"}`;
  $("done").style.display = done===PAIRS.length ? "block" : "none";
}
function setAns(v){
  const p = PAIRS[idx];
  answers[p.id] = v;
  localStorage.setItem(KEY, JSON.stringify(answers));
  const nxt = firstUnanswered(idx+1);
  if(nxt>=0) idx = nxt; else if(idx+1<PAIRS.length) idx = idx+1;
  render();
}
$("btnY").onclick = ()=>setAns(1);
$("btnN").onclick = ()=>setAns(0);
$("btnQ").onclick = ()=>setAns("?");
$("btnPrev").onclick = ()=>{ idx=(idx-1+PAIRS.length)%PAIRS.length; render(); };
document.addEventListener("keydown", e=>{
  if(e.key==="1") setAns(1);
  else if(e.key==="0") setAns(0);
  else if(e.key==="?") setAns("?");
  else if(e.key==="ArrowLeft"){ idx=(idx-1+PAIRS.length)%PAIRS.length; render(); }
});
$("btnExport").onclick = ()=>{
  let lines = ["pair_id,answer"];
  for(const p of PAIRS){ lines.push(`${p.id},${answers[p.id] ?? ""}`); }
  const blob = new Blob([lines.join("\n")+"\n"], {type:"text/csv;charset=utf-8"});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = "answers.csv"; a.click();
};
idx = firstUnanswered(0); if(idx<0) idx = 0;
render();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=["hf-od", "riawelc"])
    ap.add_argument("--per-bin", type=int, default=40)
    args = ap.parse_args()
    build(args.datasets, args.per_bin)