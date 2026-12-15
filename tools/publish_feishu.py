#!/usr/bin/env python3
"""Publish docs/report.md (with figures + video) to a Feishu doc via lark-cli.

Uses the bot identity (`--as bot`); lark-cli auto-grants the current CLI user
full_access on bot-created documents. The document is built sequentially:
Markdown chunks are appended with `docs +update --command append`, and local
figures/video are inserted at the end with `docs +media-insert` so the
order matches the report. Progress is stored in `_lark_tmp/state.json`
so a failed run can be resumed.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = os.path.join(ROOT, "_lark_tmp")
STATE = os.path.join(TMP, "state.json")
TITLE = "VILTT 复现报告：视觉惯性定位与 3-D 刚体目标跟踪"

CAPTIONS = {
    "traj_3d_topdown.png": "图 4.1a 机器人与目标轨迹（GT 实线 vs 估计虚线，SE(3) 对齐）",
    "errors_over_time.png": "图 4.1b 误差随时间变化（相对位置误差、绝对位置误差、朝向误差）",
    "camera_view_features.png": "图 4.1c 合成左目相机观测（灰=静态特征，绿=目标特征，黄=代表点）",
    "mc_summary.png": "图 4.2a 蒙特卡洛 RMSE（均值±标准差；虚线为论文 Table I Model 2 参考值）",
    "mc_curves.png": "图 4.2b 各 seed 误差曲线（mean ±1σ）",
    "occlusion_experiment.png": "图 4.3 代表点遮挡实验（灰带为遮挡时段 [10,20] s）",
    "ablation.png": "图 4.4 消融实验：full / rep-only / VINS-only",
    "video_sample_frame.png": "图 4.5a 仿真视频关键帧（t = 10 s）",
    "camera_view_mujoco.png": "图 4.5b 机器人机载相机视角（MuJoCo 渲染）",
}

VIDEO = "results/video/viltts_sim.mp4"
IMG_RE = re.compile(r"^!\[[^\]]*\]\((\.\./results/figures/[^)]+)\)\s*$")


def lark(*args):
    env = dict(os.environ)
    env["LARKSUITE_CLI_NO_UPDATE_NOTIFIER"] = "1"
    env["LARKSUITE_CLI_NO_SKILLS_NOTIFIER"] = "1"
    r = subprocess.run(["lark-cli", *args], cwd=ROOT, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        print("CMD FAILED:", " ".join(args)[:400])
        print(r.stdout[-3000:])
        print(r.stderr[-3000:])
        sys.exit(1)
    try:
        out = json.loads(r.stdout)
    except Exception:
        out = {"raw": r.stdout}
    if isinstance(out, dict) and out.get("ok") is False:
        print("API ERROR:", json.dumps(out, ensure_ascii=False)[:3000])
        sys.exit(1)
    return out


def build_ops():
    text = open(os.path.join(ROOT, "docs/report.md"), encoding="utf-8").read()
    lines = text.splitlines()
    # drop the leading H1 (the doc title is passed via --title)
    if lines and lines[0].startswith("# "):
        lines = lines[1:]
    text = "\n".join(lines)
    # fix relative link to the paper PDF + escape a literal '<'
    text = text.replace(" ([论文 PDF](../papers/2019_icra_target.pdf))", "")
    text = text.replace("误差 < 1e-3", "误差 \\< 1e-3")

    ops = []  # list of {"kind": "md"/"image"/"video", ...}
    buf = []
    for ln in text.splitlines():
        m = IMG_RE.match(ln)
        if m:
            if buf:
                chunk = "\n".join(buf).strip()
                if chunk:
                    ops.append({"kind": "md", "content": chunk})
                buf = []
            path = os.path.normpath(os.path.join("docs", m.group(1)))
            ops.append({"kind": "image", "path": path, "caption": CAPTIONS.get(os.path.basename(path), "")})
        else:
            buf.append(ln)
    if buf:
        chunk = "\n".join(buf).strip()
        if chunk:
            ops.append({"kind": "md", "content": chunk})
    # insert the inline video right after the two 4.5 stills (camera_view_mujoco.png)
    pos = None
    for i, op in enumerate(ops):
        if op["kind"] == "image" and op["path"].endswith("camera_view_mujoco.png"):
            pos = i + 1
    assert pos is not None
    ops[pos:pos] = [
        {"kind": "md", "content": "**仿真视频**（`results/video/viltts_sim.mp4`，30 s，10 fps，1150×480，H.264，可点击播放）："},
        {"kind": "video", "path": VIDEO},
    ]
    return ops


def save_state(state):
    os.makedirs(TMP, exist_ok=True)
    with open(STATE, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--ident", default="bot", help="identity passed to lark-cli (bot/user)")
    args = ap.parse_args()

    os.makedirs(TMP, exist_ok=True)
    ops = build_ops()
    print(f"built {len(ops)} ops:")
    for i, op in enumerate(ops):
        if op["kind"] == "md":
            print(f"  [{i:02d}] md    {len(op['content'])} chars  {op['content'][:50]!r}")
        else:
            print(f"  [{i:02d}] {op['kind']:5s} {op['path']}  caption={op.get('caption','')!r}")
    if args.dry_run:
        return

    if os.path.exists(STATE):
        state = json.load(open(STATE, encoding="utf-8"))
        print("resuming from state:", state.get("doc_id"), "op", state.get("next_op"))
    else:
        state = {"next_op": 0, "doc_id": None, "url": None}

    # --- create doc with the first md chunk ---
    if state["doc_id"] is None:
        i = state["next_op"]
        assert ops[i]["kind"] == "md"
        part = os.path.join(TMP, "part_%02d.md" % i)
        with open(part, "w", encoding="utf-8") as f:
            f.write(ops[i]["content"])
        out = lark("docs", "+create", "--as", args.ident, "--doc-format", "markdown",
                   "--title", TITLE, "--content", "@_lark_tmp/part_%02d.md" % i)
        doc = out["data"]["document"]
        state["doc_id"] = doc["document_id"]
        state["url"] = doc.get("url")
        state["next_op"] = i + 1
        save_state(state)
        print("created doc:", state["doc_id"], state["url"])
        if "permission_grant" in out:
            print("permission_grant:", json.dumps(out["permission_grant"], ensure_ascii=False))
        elif "permission_grant" in doc:
            print("permission_grant:", json.dumps(doc["permission_grant"], ensure_ascii=False))
        print(json.dumps(out, ensure_ascii=False)[:800])

    # --- remaining ops ---
    while state["next_op"] < len(ops):
        i = state["next_op"]
        op = ops[i]
        if op["kind"] == "md":
            part = os.path.join(TMP, "part_%02d.md" % i)
            with open(part, "w", encoding="utf-8") as f:
                f.write(op["content"])
            lark("docs", "+update", "--as", args.ident, "--doc", state["doc_id"],
                 "--command", "append", "--doc-format", "markdown",
                 "--content", "@_lark_tmp/part_%02d.md" % i)
            print(f"[{i:02d}] appended md ({len(op['content'])} chars)")
        elif op["kind"] == "image":
            cmd = ["docs", "+media-insert", "--as", args.ident, "--doc", state["doc_id"],
                   "--file", op["path"], "--align", "center"]
            if op.get("caption"):
                cmd += ["--caption", op["caption"]]
            out = lark(*cmd)
            print(f"[{i:02d}] inserted image {op['path']} -> block",
                  (out.get("data") or {}).get("block_id"))
        elif op["kind"] == "video":
            out = lark("docs", "+media-insert", "--as", args.ident, "--doc", state["doc_id"],
                       "--file", op["path"], "--type", "file", "--file-view", "preview")
            print(f"[{i:02d}] inserted video {op['path']} -> block",
                  (out.get("data") or {}).get("block_id"))
        state["next_op"] = i + 1
        save_state(state)

    print("DONE:", state["url"])
    print("doc_id:", state["doc_id"])


if __name__ == "__main__":
    main()
