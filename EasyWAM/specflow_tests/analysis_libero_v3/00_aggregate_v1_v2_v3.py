#!/usr/bin/env python3
"""Aggregate LIBERO eval results, wandb training curves, and failure-video motion stats for v1 vs v2 vs v3 (3-expert)."""

from __future__ import annotations

import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path

ROOT = Path("/home/ylu/world-model/SpecFlow-WAM/EasyWAM")
OUT_DIR = ROOT / "specflow_tests/analysis_libero_v3"
OUT_DIR.mkdir(parents=True, exist_ok=True)

EVAL_DIRS = {
    "v1": ROOT / "evaluate_results/libero/libero_specflow_wam_mot_joint_wan22/20261210_073438",
    "v2_notext": ROOT / "evaluate_results/libero/libero_specflow_wam_gripin_textdrop_bridgeprop_mot_joint_wan22/20261212_084010",
    "v2_s1text": ROOT / "evaluate_results/libero/libero_specflow_wam_gripin_textdrop_bridgeprop_mot_joint_wan22_s1text/20261212_113036",
    "v3_3expert": ROOT / "evaluate_results/libero/libero_specflow_wam_3expert_mot_joint_wan22/20261214_044541",
}

WANDB_FILES = {
    "v1": ROOT / "runs/libero_specflow_wam_mot_joint_wan22/2026-12-08_18-18-06/wandb/offline-run-20261208_182116-9dm2mizz/run-9dm2mizz.wandb",
    "v2": ROOT / "runs/libero_specflow_wam_gripin_textdrop_bridgeprop_mot_joint_wan22/2026-12-11_10-12-44/wandb/offline-run-20261211_101606-oer3mq89/run-oer3mq89.wandb",
    "v3": ROOT / "runs/libero_specflow_wam_3expert_mot_joint_wan22/2026-12-13_02-41-27/wandb/offline-run-20261213_024508-tj2n9plw/run-tj2n9plw.wandb",
}

TRAIN_LOGS = {
    "v1": ROOT / "runs/libero_specflow_wam_mot_joint_wan22/2026-12-08_18-18-06/train.log",
    "v2": ROOT / "runs/libero_specflow_wam_gripin_textdrop_bridgeprop_mot_joint_wan22/2026-12-11_10-12-44/train.log",
    "v3": ROOT / "runs/libero_specflow_wam_3expert_mot_joint_wan22/2026-12-13_02-41-27/train.log",
}

SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]


def _read_varint(buf: bytes, i: int) -> tuple[int, int]:
    shift = 0
    val = 0
    while True:
        b = buf[i]
        i += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, i
        shift += 7


def _parse_pb(buf: bytes) -> list[tuple[int, int, object]]:
    i = 0
    n = len(buf)
    out = []
    while i < n:
        tag, i = _read_varint(buf, i)
        fn = tag >> 3
        wt = tag & 7
        if wt == 0:
            v, i = _read_varint(buf, i)
            out.append((fn, wt, v))
        elif wt == 1:
            out.append((fn, wt, buf[i : i + 8]))
            i += 8
        elif wt == 2:
            ln, i = _read_varint(buf, i)
            out.append((fn, wt, buf[i : i + ln]))
            i += ln
        elif wt == 5:
            out.append((fn, wt, buf[i : i + 4]))
            i += 4
        else:
            break
    return out


def parse_wandb_file(path: Path) -> dict[int, dict]:
    data = path.read_bytes()
    pos = 7
    block = 32768
    records: list[bytes] = []
    cur = bytearray()
    while pos < len(data):
        rem = block - (pos % block)
        if rem < 7:
            pos += rem
            continue
        if pos + 7 > len(data):
            break
        ln = int.from_bytes(data[pos + 4 : pos + 6], "little")
        rtype = data[pos + 6]
        pos += 7
        if rtype == 0 or pos + ln > len(data):
            break
        chunk = data[pos : pos + ln]
        pos += ln
        if rtype == 1:
            records.append(chunk)
        elif rtype == 2:
            cur = bytearray(chunk)
        elif rtype == 3:
            cur.extend(chunk)
        elif rtype == 4:
            cur.extend(chunk)
            records.append(bytes(cur))
            cur = bytearray()

    hist: dict[int, dict] = {}
    for rec in records:
        try:
            fields = _parse_pb(rec)
        except Exception:
            continue
        for fn, wt, val in fields:
            if fn == 2 and wt == 2:
                row = {}
                for hfn, hwt, hval in _parse_pb(val):  # type: ignore[arg-type]
                    if hfn == 1 and hwt == 2:
                        k = None
                        vj = None
                        for ifn, iwt, ival in _parse_pb(hval):  # type: ignore[arg-type]
                            if ifn == 2 and iwt == 2:
                                k = ival.decode("utf-8", "ignore")  # type: ignore[union-attr]
                            elif ifn == 16 and iwt == 2:
                                vj = ival.decode("utf-8", "ignore")  # type: ignore[union-attr]
                        if k and vj is not None:
                            try:
                                row[k] = json.loads(vj)
                            except Exception:
                                row[k] = vj
                step = row.get("_step")
                if step is not None:
                    hist.setdefault(int(step), {}).update(row)
    return hist


def parse_eval_log(path: Path) -> list[dict]:
    txt = path.read_text(errors="ignore")
    rows = []
    for b in txt.split("INFO"):
        if "action_l2=" in b:
            ms = re.search(r"step=(\d+)", b)
            ml = re.search(r"val_loss=([0-9.]+)", b)
            mp = re.search(r"infer_psnr=([0-9.]+)", b)
            mss = re.search(r"infer_ssim=([0-9.]+)", b)
            m2 = re.search(r"action_l2=([0-9.]+)", b)
            m1 = re.search(r"action_l1=([0-9.]+)", b)
            if ms and m2:
                rows.append({
                    "step": int(ms.group(1)),
                    "val_loss": float(ml.group(1)) if ml else 0.0,
                    "infer_psnr": float(mp.group(1)) if mp else 0.0,
                    "infer_ssim": float(mss.group(1)) if mss else 0.0,
                    "action_l1": float(m1.group(1)) if m1 else 0.0,
                    "action_l2": float(m2.group(1)),
                })
    return rows


def load_eval_tasks(base: Path) -> dict[str, dict[int, dict]]:
    out = {}
    for s in SUITES:
        out[s] = {}
        for p in sorted((base / s).glob("*_task*_results.json")):
            d = json.loads(p.read_text())
            out[s][int(d["task_id"])] = d
    return out


def analyze_video_motion(vp: Path) -> dict:
    cmd = [
        "ffmpeg", "-loglevel", "error", "-i", str(vp),
        "-vf", "select=not(mod(n\\,10)),scale=64:32", "-vsync", "0",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    raw = subprocess.check_output(cmd)
    stride = 32 * 64 * 3
    n = len(raw) // stride
    if n < 2:
        return {"file": vp.name, "frames": n * 10, "frozen_tail_frames": 0, "max_2nd_freeze_frames": 0, "mean_tail_diff": 0.0}
    mv = memoryview(raw)
    diffs = []
    for i in range(n - 1):
        a = mv[i * stride : (i + 1) * stride]
        b = mv[(i + 1) * stride : (i + 2) * stride]
        diffs.append(sum(abs(a[j] - b[j]) for j in range(0, stride, 8)) / (stride // 8))
    frozen_tail = 0
    for d in reversed(diffs):
        if d < 0.8:
            frozen_tail += 1
        else:
            break
    half = diffs[len(diffs) // 2 :]
    max_s = cur = 0
    for d in half:
        if d < 0.8:
            cur += 1
            if cur > max_s:
                max_s = cur
        else:
            cur = 0
    return {
        "file": vp.name,
        "frames": int(n * 10),
        "frozen_tail_frames": int(frozen_tail * 10),
        "max_2nd_freeze_frames": int(max_s * 10),
        "mean_tail_diff": float(sum(diffs[-10:]) / max(1, len(diffs[-10:]))),
    }


def main():
    # 1. Eval suites & per-task comparison
    eval_data = {k: load_eval_tasks(v) for k, v in EVAL_DIRS.items()}
    suite_summary = {}
    for k, ed in eval_data.items():
        suite_summary[k] = {}
        tot_s = tot_n = 0
        for s in SUITES:
            ss = sum(d["successes"] for d in ed[s].values())
            nn = sum(d["total_episodes"] for d in ed[s].values())
            suite_summary[k][s] = {"successes": ss, "total": nn, "rate": round(100.0 * ss / nn, 2)}
            tot_s += ss
            tot_n += nn
        suite_summary[k]["overall"] = {"successes": tot_s, "total": tot_n, "rate": round(100.0 * tot_s / tot_n, 2)}

    task_rows = []
    for s in SUITES:
        for tid in range(10):
            row = {
                "suite": s,
                "task_id": tid,
                "task_key": f"{s}_{tid}",
                "description": eval_data["v3_3expert"][s][tid]["task_description"],
            }
            for k in EVAL_DIRS:
                d = eval_data[k][s][tid]
                row[f"{k}_rate"] = round(100.0 * d["successes"] / d["total_episodes"], 2)
                row[f"{k}_fails"] = d["failure_episodes"]
            row["delta_v3_v1"] = round(row["v3_3expert_rate"] - row["v1_rate"], 2)
            row["delta_v3_v2"] = round(row["v3_3expert_rate"] - row["v2_notext_rate"], 2)
            task_rows.append(row)

    # 2. Wandb + train.log curves
    curves = {}
    for name, wp in WANDB_FILES.items():
        hist = parse_wandb_file(wp)
        train_pts = []
        for s in sorted(hist.keys()):
            r = hist[s]
            if "train/loss_action_avg" in r:
                train_pts.append({
                    "step": s,
                    "loss_avg": float(r["train/loss_avg"]),
                    "loss_action": float(r["train/loss_action_avg"]),
                    "loss_video": float(r["train/loss_video_avg"]),
                    "grad_norm": float(r.get("train/grad_norm", 0.0)),
                })
        eval_pts = parse_eval_log(TRAIN_LOGS[name])
        curves[name] = {"train": train_pts, "eval": eval_pts}

    # 3. Failure video motion audit for v3 (reuse v1/v2 from analysis_libero_v2)
    v2_agg = json.loads((ROOT / "specflow_tests/analysis_libero_v2/v1_vs_v2_aggregate.json").read_text())
    video_audit = dict(v2_agg.get("video_audit", {}))
    v3_audit = {}
    for s in SUITES:
        vids = sorted((EVAL_DIRS["v3_3expert"] / s).rglob("*.mp4"))
        v3_audit[s] = [analyze_video_motion(vp) for vp in vids]
    video_audit["v3_3expert"] = v3_audit

    out = {
        "suite_summary": suite_summary,
        "task_rows": task_rows,
        "curves": curves,
        "video_audit": video_audit,
    }
    out_path = OUT_DIR / "v1_v2_v3_aggregate.json"
    out_path.write_text(json.dumps(out, indent=2))
    print("Saved", out_path)

    # Print concise summary
    print("\n=== SUITE SUMMARY ===")
    for k, ss in suite_summary.items():
        print(f"{k:12s} | spatial={ss['libero_spatial']['rate']:6.2f} | object={ss['libero_object']['rate']:6.2f} | goal={ss['libero_goal']['rate']:6.2f} | L10={ss['libero_10']['rate']:6.2f} | overall={ss['overall']['rate']:6.2f}")

    print("\n=== GRAD_NORM > 1.0 (CLIPPING RATE) ===")
    for name in ("v1", "v2", "v3"):
        gn = [p["grad_norm"] for p in curves[name]["train"]]
        clipped = sum(1 for g in gn if g > 1.0)
        mean_gn = sum(gn) / len(gn)
        mean_10k = sum(p["grad_norm"] for p in curves[name]["train"] if p["step"] <= 14000) / max(1, sum(1 for p in curves[name]["train"] if p["step"] <= 14000))
        print(f"  {name}: clipped(>1.0) = {clipped}/{len(gn)} ({100*clipped/len(gn):.1f}%), overall_mean={mean_gn:.3f}, step<=14k_mean={mean_10k:.3f}")

    print("\n=== EVAL SUMMARY (last 8 checkpoints: step 13k..20k) ===")
    for name in ("v1", "v2", "v3"):
        ev = [p for p in curves[name]["eval"] if p["step"] >= 13000]
        print(
            f"  {name}: mean_val_loss={sum(p['val_loss'] for p in ev)/len(ev):.4f} | "
            f"mean_psnr={sum(p['infer_psnr'] for p in ev)/len(ev):.2f} | "
            f"mean_l1={sum(p['action_l1'] for p in ev)/len(ev):.4f} | "
            f"mean_l2={sum(p['action_l2'] for p in ev)/len(ev):.5f}"
        )

    print("\n=== LIBERO-10 TAIL FREEZE AUDIT (v1 vs v2 vs v3) ===")
    for k in ("v1", "v2_notext", "v3_3expert"):
        lst = video_audit.get(k, {}).get("libero_10", [])
        n = len(lst)
        t100 = sum(1 for x in lst if x.get("frozen_tail_frames", 0) >= 100)
        t200 = sum(1 for x in lst if x.get("frozen_tail_frames", 0) >= 200)
        print(f"  {k:12s}: n_fail={n:2d} | tail>=100f={t100:2d} ({100*t100/max(1,n):4.1f}%) | tail>=200f={t200:2d} ({100*t200/max(1,n):4.1f}%)")


if __name__ == "__main__":
    main()

