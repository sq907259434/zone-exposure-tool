# -*- coding: utf-8 -*-
"""
区域曝光 · 本地服务（标准库 HTTP，不需要 flask）

    python app.py            启动并自动打开浏览器
    python app.py --no-open  只启动

界面在 ui/index.html，前端每 0.5 秒拉一次 /api/state（含进度和日志），
所以跑长任务时不用手动刷新，也不会卡住窗口。
"""
from __future__ import annotations

import base64
import io
import json
import mimetypes
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import traceback
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image

import engine as E
import engine_b as EB

APP_DIR = os.path.dirname(os.path.abspath(__file__))
UI_DIR = os.path.join(APP_DIR, "ui")
OUT_DIR = os.path.join(APP_DIR, "输出")
CACHE_DIR = os.path.join(OUT_DIR, ".preview")
INBOX_DIR = os.path.join(OUT_DIR, ".inbox")

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(INBOX_DIR, exist_ok=True)
# 清掉上一轮的临时预览，避免越积越多
for _f in os.listdir(CACHE_DIR):
    try:
        os.remove(os.path.join(CACHE_DIR, _f))
    except Exception:
        pass

IMG_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp")

ST = {
    "photo": None,      # {"path","name","im","meta"}
    "ref": None,
    "mode": "reference",  # 固定追样片追色（亚当斯区域曝光模式已移除）
    "b_engine": True,   # 追样片默认走 B 引擎（语义 LUT 颜色迁移，engine_b.py）；需要 A 路线可手动取消
    "auto_grade": True,  # 自动追色：识别完成后自动接着追色并出成片（取消勾选=只识别，等用户点「应用调整」）
    "manual": {},       # 手动微调 {gi: {stops, da, db}}，叠加在自动结果之上
    "export_full": True,  # 导出原尺寸（True=原始分辨率；False=1600 预览尺寸）
    "strength": 1.0,
    "enabled": [True] * len(E.GROUPS),
    "targets": [g[3] for g in E.GROUPS],
    "zone": None,
    "seg": None,
    "result": None,
    "batch": None,
    "live": None,       # 实时预览小图缓存（520px 底图 + 掩膜 + style）
    "full_masks": None,  # B 引擎全尺寸掩膜缓存（同一客片反复调强度/微调时复用，免去重复引导上采样）
    "progress": {"busy": False, "pct": 0, "msg": "", "t0": 0.0},
    "log": [],
    "error": None,
    "rev": 0,
    "epoch": 0,         # 换图/换样片就 +1：旧任务到检查点发现 epoch 变了就自动放弃，不写回过期结果
}
LOCK = threading.RLock()
LIVE_LOCK = threading.Lock()
JOB = {"id": 0, "ev": None, "name": "", "kind": "", "lock": threading.Lock()}
_TL = threading.local()     # 每个任务线程自己的 jid / ev（旧任务让位后不再改进度条）


class Cancelled(Exception):
    """任务被新任务抢占 / 用户点了取消 / 换了图：安静退出，不算出错"""
LIVE_LONG = 520           # 实时预览长边（拖动滑块时立刻出效果，约 0.1~0.35s；松手后整图重出）


# ----------------------------------------------------------------------
# 小工具
# ----------------------------------------------------------------------
def _is_current():
    return getattr(_TL, "jid", None) == JOB["id"]


def log(msg):
    # 已被新任务接替的旧任务不再往日志里写（避免旧阶段消息盖住新任务）
    if getattr(_TL, "jid", None) is not None and not _is_current():
        return
    with LOCK:
        line = time.strftime("%H:%M:%S  ") + str(msg)
        ST["log"].append(line)
        if len(ST["log"]) > 500:
            del ST["log"][:100]


def prog(pct, msg=None, busy=True):
    if getattr(_TL, "jid", None) is not None and not _is_current():
        return
    with LOCK:
        p = ST["progress"]
        if not busy:
            p["pct"] = float(pct)
            p["msg"] = msg if msg is not None else p.get("msg", "")
        else:
            p["pct"] = float(pct)
            p["msg"] = msg or p.get("msg", "")
            if not p.get("t0"):
                p["t0"] = time.time()
    if msg:
        log(msg)


def cache_name(tag, ext="png"):
    with LOCK:
        ST["rev"] += 1
        r = ST["rev"]
    return "%s_%d.%s" % (tag, r, ext)


def cache_path(name):
    return os.path.join(CACHE_DIR, name)


def put_image(im, tag, quality=None):
    name = cache_name(tag, "jpg" if quality else "png")
    p = cache_path(name)
    if quality:
        im.save(p, quality=quality, subsampling=0)
    else:
        im.save(p)
    return name


def ck(ev=None, epoch=None):
    """取消 / 过期检查点：被新任务抢占、点了取消、或换了图 → 抛 Cancelled 安静退出。"""
    if ev is not None and ev.is_set():
        raise Cancelled()
    tev = getattr(_TL, "ev", None)
    if tev is not None and tev.is_set():
        raise Cancelled()
    if epoch is not None and epoch != ST.get("epoch"):
        raise Cancelled()


def cancel_current():
    with LOCK:
        ev = JOB.get("ev")
        if ev is not None and ST["progress"].get("busy"):
            ev.set()
            return True
    return False


def start_job(fn, name="任务", preempt=True, kind="job"):
    """后台任务调度：同一时间只跑一个重任务（GPU 只有一块，不能并发推理）。

    preempt=True  —— 若正忙：给旧任务发取消信号，新任务排到它后面（旧任务到下一个检查点
                     退出后才真正开跑），旧任务之后的进度/日志/写入自动作废。
    preempt=False —— 若正忙：不打断，排进队列（只保留最后一个）。
    返回 {"ok": True, "queued": bool, "replaced": bool}
    """
    with LOCK:
        busy = bool(ST["progress"].get("busy"))
        if busy and not preempt:
            ST["queued"] = (fn, name, kind)
            return {"ok": True, "queued": True, "replaced": False}
        replaced = False
        old = JOB.get("ev")
        if old is not None and busy:
            old.set()
            replaced = True
        JOB["id"] += 1
        jid = JOB["id"]
        ev = threading.Event()
        JOB["ev"] = ev
        JOB["name"] = name
        JOB["kind"] = kind
        ST["queued"] = None
        ST["error"] = None
        ST["progress"] = {"busy": True, "pct": 0, "msg": name, "t0": time.time()}

    def wrap():
        _TL.jid = jid
        _TL.ev = ev
        try:
            with JOB["lock"]:                     # 等旧任务到检查点退出后再真正开跑
                if not ev.is_set():
                    try:
                        fn(ev)
                    except Cancelled:
                        if _is_current():
                            log("已取消：%s" % name)
                    except Exception as e:
                        tb = traceback.format_exc(limit=3)
                        if _is_current():
                            log("出错了：%s" % e)
                            with LOCK:
                                ST["error"] = str(e)
                        print(tb)
        finally:
            nxt = None
            with LOCK:
                if JOB["id"] == jid:
                    ST["progress"] = {"busy": False, "pct": 100, "msg": "", "t0": 0.0}
                    q = ST.pop("queued", None)
                    if q is not None and not ev.is_set():
                        nxt = q
            if nxt is not None:
                start_job(nxt[0], nxt[1], preempt=False, kind=nxt[2])

    threading.Thread(target=wrap, daemon=True).start()
    return {"ok": True, "queued": False, "replaced": replaced}


# ----------------------------------------------------------------------
# 系统对话框（用 PowerShell 调原生对话框，不引入 tkinter）
# ----------------------------------------------------------------------
_PS_HEAD = "[Console]::OutputEncoding=[Text.Encoding]::UTF8;$ErrorActionPreference='Stop';"


def _ps(script):
    flags = 0x08000000  # CREATE_NO_WINDOW
    r = subprocess.run(["powershell", "-NoProfile", "-STA", "-Command", _PS_HEAD + script],
                       capture_output=True, text=True, encoding="utf-8", errors="replace",
                       creationflags=flags)
    return (r.stdout or "").strip()


def pick_file(title="选择图片"):
    filt = "图片文件|*.jpg;*.jpeg;*.png;*.tif;*.tiff;*.bmp;*.webp|所有文件|*.*"
    out = _ps("Add-Type -AssemblyName System.Windows.Forms;"
              "$d=New-Object System.Windows.Forms.OpenFileDialog;"
              "$d.Title='%s';$d.Filter='%s';"
              "if($d.ShowDialog() -eq 'OK'){[Console]::Out.Write($d.FileName)}" % (title, filt))
    return out or None


def pick_dir():
    out = _ps("Add-Type -AssemblyName System.Windows.Forms;"
              "$d=New-Object System.Windows.Forms.FolderBrowserDialog;"
              "$d.Description='选择要批量处理的照片文件夹';"
              "if($d.ShowDialog() -eq 'OK'){[Console]::Out.Write($d.SelectedPath)}")
    return out or None


def save_upload(name, data):
    """把浏览器拖进来的文件落到收件目录，返回路径"""
    base = os.path.basename(str(name)).replace("\\", "_").replace("/", "_")
    base = "".join(ch for ch in base if ch not in ':*?"<>|').strip() or ("drop.png")
    stem, ext = os.path.splitext(base)
    if ext.lower() not in IMG_EXT:
        ext = ".jpg"
    stamp = time.strftime("%H%M%S")
    path = os.path.join(INBOX_DIR, "%s_%s%s" % (stem, stamp, ext))
    with open(path, "wb") as f:
        f.write(data)
    return path


def shell_open(path):
    try:
        os.startfile(path)     # noqa: S606  (Windows)
    except Exception:
        subprocess.Popen(["explorer", path])


# ----------------------------------------------------------------------
# 载入图片
# ----------------------------------------------------------------------
def open_image(kind, path=None, dialog=True):
    if path is None and dialog:
        path = pick_file("选择客片" if kind == "photo" else "选择样片")
        if not path:
            return
    if not path or not os.path.isfile(path):
        raise RuntimeError("文件不存在：%s" % path)
    if not (getattr(_TL, "jid", None) is not None and _is_current()):
        cancel_current()                  # 换图=作废正在跑的任务（旧结果不再写回）
    log("读取%s：%s" % ("客片" if kind == "photo" else "样片", os.path.basename(path)))
    im, meta = E.load_image(path)
    for w in meta["warn"]:
        log("  注意：" + w)

    with LOCK:
        ST["epoch"] = int(ST.get("epoch", 0)) + 1
        ST[kind] = {"path": path, "name": os.path.basename(path),
                    "im": im, "meta": meta,
                    "w": im.size[0], "h": im.size[1],
                    "warn": meta["warn"]}
        if kind == "photo":
            # 换了客片：全部中间结果作废
            ST["zone"] = None
            ST["seg"] = None
            ST["result"] = None
            ST["batch"] = None
            ST["manual"] = {}
        else:
            # 只换了样片：客片的分割结果（masks/stats/overlay）仍然有效，保留；
            # 只清掉依赖样片的部分（样片统计、计划、成片、实时预览）
            ST["result"] = None
            if ST["seg"]:
                ST["seg"]["ref_stats"] = None
                ST["seg"]["plan"] = None
                ST["seg"]["style_b"] = None
                ST["seg"]["style_notes"] = []
                ST["seg"]["audit"] = None
        ST["live"] = None
        ST["full_masks"] = None
    # 预览图（长边 1600，够看且加载快）
    pv = E.preview_copy(im, 1600)
    with LOCK:
        ST[kind]["preview"] = put_image(pv, kind)
    log("  尺寸 %d × %d（%.1f 百万像素）" % (im.size[0], im.size[1], im.size[0] * im.size[1] / 1e6))


# ----------------------------------------------------------------------
# 三个步骤
# ----------------------------------------------------------------------
def do_step1(ev=None):
    epoch = ST.get("epoch")
    ph = ST["photo"]
    if not ph:
        raise RuntimeError("先选一张客片。")
    prog(10, "计算区域分布……")
    small = E.work_copy(ph["im"])
    Y, Z = E.zone_analysis(small)
    poster = E.zone_poster(Z)
    summ = E.zone_summary(Z)
    prog(70, "生成区域图…")
    with LOCK:
        if epoch != ST.get("epoch"):
            raise Cancelled()
        ST["zone"] = {
            "poster": put_image(poster, "zone"),
            "percents": summ["percents"],
            "median": summ["median"], "dark1": summ["dark1"],
            "bright99": summ["bright99"], "span": summ["span"],
            "roman": [E.roman(z) for z in range(11)],
        }
    log("区域分布：中灰 %.1f 区，最暗 1%% 在 %.1f 区，最亮 1%% 在 %.1f 区，影调跨度 %.1f 区"
        % (summ["median"], summ["dark1"], summ["bright99"], summ["span"]))
    dark = summ["percents"][0] + summ["percents"][1]
    bright = summ["percents"][9] + summ["percents"][10]
    if dark > 8:
        log("  提示：0~I 区占 %.0f%%，暗部大片死黑，层次可能丢失。" % dark)
    if bright > 5:
        log("  提示：IX~X 区占 %.0f%%，高光接近纯白，层次可能丢失。" % bright)
    prog(100, "区域分布完成")


def ensure_seg(ev=None):
    """只在需要时识别一次，步骤 2 / 3 共用同一份结果（旧版跑了两遍）

    被新任务抢占/取消时不半途丢掉识别成果：只要客片没换（ST["photo"] 还是同一张），
    识别结果照常写进 ST["seg"] 缓存，然后才退出——下一个任务直接复用，不用重跑几十秒。
    """
    if ST["seg"] is not None:
        return ST["seg"]
    ph = ST["photo"]
    if not ph:
        raise RuntimeError("先选一张客片。")
    if not E.seg_available():
        raise RuntimeError("AI 组件没装（torch / transformers）。点左下角「安装 AI 组件」，装完再点这一步。")
    ck(ev)
    prog(15, "AI 识别区域（语义分割 + 人物抠图 + 材质解析，首次加载模型要等十几秒）……")
    small = E.work_copy(ph["im"])
    gp = E.segment_groups(small, log)
    if ST["photo"] is not ph:
        raise Cancelled()
    prog(65, "整理选区（景物类补缝/填洞；人物材质保留抠图软 alpha）……")
    masks = E.complete_masks(gp)
    if ST["photo"] is not ph:
        raise Cancelled()
    Y = E.luminance(E.srgb_to_lin(E.to_float(small)))
    ab = E.image_ab(small)
    stats, skipped = E.region_stats(Y, masks, ab=ab)
    cover = float(sum(s["area"] for s in stats))
    log("选区覆盖画面 %.1f%%，未纳入 %.1f%%（不属于这 %d 类，保持原样不调）"
        % (cover * 100, max(0.0, 100 - cover * 100), len(E.GROUPS) - 1))

    prog(72, "生成识别叠加图……")
    overlay = E.mask_overlay(small, masks)
    with LOCK:
        if ST["photo"] is not ph:
            raise Cancelled()
        ST["seg"] = {"masks": masks, "stats": stats, "skipped": skipped, "cover": cover,
                     "overlay": put_image(overlay, "seg"),
                     "w": small.size[0], "h": small.size[1]}
    for s in stats:
        log("  %-5s 占画面 %4.1f%%，现在 %.1f 区（%.1f~%.1f）%s"
            % (s["name"], s["area"] * 100, s["zone"], s["lo"], s["hi"],
               " · 软选区" if s.get("soft") else ""))
    for k in skipped:
        log("  跳过「%s」：%s" % (k["name"], k["reason"]))
    if ev is not None and ev.is_set():
        raise Cancelled()          # 结果已缓存，但本任务已被接替：让出
    return ST["seg"]


def current_plan(ref_stats=None):
    seg = ST["seg"]
    with LOCK:
        plan = E.make_plan(seg["stats"], ref_stats,
                           ST["strength"], list(ST["enabled"]), list(ST["targets"]),
                           mode=ST["mode"])
        return E.merge_manual_into_plan(plan, ST.get("manual") or {})


def ensure_ref_seg(prog_pct=80, ev=None):
    """分析样片（分割 + 完整化 + 统计），结果缓存在 ST["ref"]，换样片才失效。

    旧版每次 do_step2 / do_batch 都重新跑一遍样片分割（切 B 开关、重出图都要重付一次推理）。
    """
    r = ST["ref"]
    if r is None:
        raise RuntimeError("追样片影调模式需要先载入样片。")
    if r.get("masks") is not None and r.get("stats") is not None:
        return r["masks"], r["stats"]
    ck(ev)
    prog(prog_pct, "分析样片……")
    rim = E.work_copy(r["im"])
    rgp = E.segment_groups(rim, log)
    if ST["ref"] is not r:
        raise Cancelled()
    rmasks = E.complete_masks(rgp)
    if ST["ref"] is not r:
        raise Cancelled()
    rY = E.luminance(E.srgb_to_lin(E.to_float(rim)))
    ref_stats, _ = E.region_stats(rY, rmasks, ab=E.image_ab(rim))
    with LOCK:
        if ST["ref"] is not r:
            raise Cancelled()
        r["masks"] = rmasks
        r["stats"] = ref_stats
    log("样片各区域（这就是目标）：")
    for s in sorted(ref_stats, key=lambda x: -x["area"]):
        why = E.ref_reject_reason(s, s["gi"])
        log("  样片 %-5s %.1f 区  a %+.3f b %+.3f%s" % (
            s["name"], s["zone"], s.get("a", 0), s.get("b", 0),
            ("  ← 不采信：" + why) if why else ""))
    if ev is not None and ev.is_set():
        raise Cancelled()          # 样片结果已缓存，本任务已被接替：让出
    return rmasks, ref_stats


def do_step2(ev=None):
    epoch = ST.get("epoch")
    if ST["mode"] == "reference" and not ST["ref"]:
        raise RuntimeError("追样片影调模式需要先载入样片。")
    seg = ensure_seg(ev)
    ck(ev, epoch)
    ref_stats = None
    rmasks = None
    rim = None
    if ST["mode"] == "reference":
        rmasks, ref_stats = ensure_ref_seg(80, ev)
        ck(ev, epoch)
        rim = E.work_copy(ST["ref"]["im"])
        with LOCK:
            if epoch != ST.get("epoch"):
                raise Cancelled()
            ST["ref"]["stats"] = ref_stats
    style_b = None
    if ST["mode"] == "reference" and ST.get("b_engine"):
        prog(88, "学习 B 风格模型（各材质亮度分位曲线 + 随亮度变化的色度曲线）……")
        gsmall = E.work_copy(ST["photo"]["im"])
        style_b = EB.build_style(gsmall, ST["seg"]["masks"], ST["seg"]["stats"],
                                 rim, rmasks, ref_stats, log=log)
        ck(ev, epoch)
        for line in style_b.get("notes", []):
            log("  " + line)
        log("B 引擎预演（工作尺寸）……")
        plan, _after_b = EB.preview_plan(gsmall, ST["seg"]["masks"], ST["seg"]["stats"],
                                         style_b, ST["strength"], log=None,
                                         manual=ST.get("manual") or {})
        log("B 引擎各材质调整量（预演，强度 %.0f%%）：" % (ST["strength"] * 100))
    else:
        plan = current_plan(ref_stats)
    with LOCK:
        if epoch != ST.get("epoch"):
            raise Cancelled()
        ST["seg"]["plan"] = plan
        ST["seg"]["ref_stats"] = ref_stats
        ST["seg"]["style_b"] = style_b
        ST["seg"]["style_notes"] = list((style_b or {}).get("notes", []))
    area = {s["gi"]: s["area"] for s in ST["seg"]["stats"]}
    for gi, p in sorted(plan.items(), key=lambda kv: -area.get(kv[0], 0)):
        if style_b:
            # B 引擎：target=样片落区；语义补全项没有样片目标（target 即预计落点）
            if p.get("semantic_fill"):
                warn = "（语义补全，无样片目标）"
            elif p.get("clipped"):
                warn = "（样片差 %+.2f 挡，曲线限幅后实调 %+.2f）" % (p["need"], p["stops"])
            elif p.get("display_limited"):
                warn = "（目标高于当前 sRGB 白点，实得值会受限）"
            else:
                warn = ""
            col = ("，色度 Δa %+.3f Δb %+.3f" % (p["da"], p["db"])) if ("da" in p) else ""
            log("  %-5s → 目标 %.1f 区，%+.2f 挡%s%s" % (E.GROUPS[gi][0], p["target"], p["stops"], warn, col))
            continue
        if abs(p["need"]) > E.MAX_STOPS:
            warn = "（需 %+.2f 挡，已限到 %+.2f）" % (p["need"], p["stops"])
        elif p.get("display_limited"):
            warn = "（目标高于当前 sRGB 白点，实得值会受限）"
        else:
            warn = ""
        col = ("，色度 Δa %+.3f Δb %+.3f" % (p["da"], p["db"])) if ("da" in p) else ""
        log("  %-5s → 目标 %.1f 区，%+.2f 挡%s%s" % (E.GROUPS[gi][0], p["target"], p["stops"], warn, col))
    if ST["mode"] == "reference" and ref_stats and not style_b:
        for s in ref_stats:
            gi = s["gi"]
            why = E.ref_reject_reason(s, gi)
            if why and gi not in plan and (ST["enabled"][gi] if gi < len(ST["enabled"]) else True):
                log("  %-5s 不采信样片目标（%s）→ 保持原样不调" % (s["name"], why))
    if ST["mode"] == "reference" and not plan:
        log("样片与客片没有可对应的共同区域；请检查识别结果或换一张样片。")
    prog(100, "分区报告完成")


def _prepare_live(ph, style_b):
    """为实时预览缓存小尺寸底图 + 对应掩膜（同一组客片/风格只算一次）。"""
    seg = ST["seg"]
    sig = (id(style_b), id(seg["masks"]))
    with LOCK:
        old = ST.get("live") or {}
        if old.get("sig") == sig and old.get("style") is style_b:
            return
        masks = seg.get("masks") or {}
    im = ph["im"]
    W, H = im.size
    k = min(1.0, LIVE_LONG / float(max(W, H)))
    lw, lh = max(32, int(round(W * k))), max(32, int(round(H * k)))
    small = im if (lw, lh) == (W, H) else im.resize((lw, lh), Image.LANCZOS)
    masks_small, mu8 = {}, {}
    for gi, m in masks.items():
        arr = np.asarray(m, np.float32)
        if arr.shape[:2] != (lh, lw):
            pil = Image.fromarray(np.ascontiguousarray(arr, dtype=np.float32), mode="F").resize((lw, lh), Image.BILINEAR)
            arr = np.asarray(pil, np.float32)
        arr = np.clip(arr, 0.0, 1.0).astype(np.float32)
        masks_small[gi] = arr
        mu8[gi] = np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8)
    mu8 = EB._sharpen_scene_masks(mu8)          # 与整图输出保持同一套场景边缘锐化口径
    with LOCK:
        ST["live"] = {"im": small, "masks": masks_small, "mu8": mu8, "style": style_b,
                      "sig": sig, "w": lw, "h": lh}


def do_step3(ev=None):
    epoch = ST.get("epoch")
    ph = ST["photo"]
    if not ph:
        raise RuntimeError("先选一张客片。")
    if ST["mode"] == "reference" and not ST["ref"]:
        raise RuntimeError("追样片影调模式需要先载入样片。")
    ensure_seg(ev)
    ck(ev, epoch)
    style_b = ST["seg"].get("style_b") if (ST["mode"] == "reference" and ST.get("b_engine")) else None
    if style_b:
        try:
            _prepare_live(ph, style_b)
        except Exception as e:
            log("  实时预览缓存没准备好（%s），拖动时仍走整图重出" % e)
        # B 引擎的目标区随「强度」变化，这里按当前强度重新预演一遍（工作尺寸，快）
        gsmall = E.work_copy(ph["im"])
        plan, _ = EB.preview_plan(gsmall, ST["seg"]["masks"], ST["seg"]["stats"],
                                  style_b, ST["strength"], log=None,
                                  manual=ST.get("manual") or {})
        with LOCK:
            if epoch != ST.get("epoch"):
                raise Cancelled()
            ST["seg"]["plan"] = plan
    else:
        plan = current_plan(ST["seg"].get("ref_stats"))
    if not plan:
        raise RuntimeError("没有可调整的区域：表格里的开关是不是全关了？")
    if style_b:
        prog(45, "B 引擎：按材质逐像素查表迁移（%d×%d，%.1f 百万像素）……" % (
            ph["im"].size[0], ph["im"].size[1], ph["im"].size[0] * ph["im"].size[1] / 1e6))
        # 全尺寸掩膜缓存：同一张客片 + 同一份风格反复调强度/微调时复用，免去每次重做引导上采样
        fm_key = (id(ST["seg"]["masks"]), id(style_b), ph["im"].size)
        with LOCK:
            fm = ST.get("full_masks")
        mu = fm["masks"] if (fm and fm.get("key") == fm_key) else None
        ck(ev, epoch)
        result, grow = EB.apply_style_to(ph["im"], ST["seg"]["masks"], style_b,
                                         ST["strength"], block=512, log=log, masks_u8=mu)
        ck(ev, epoch)
        if mu is None and grow and ph["im"].size[0] * ph["im"].size[1] <= 60_000_000:
            with LOCK:
                ST["full_masks"] = {"key": fm_key, "masks": grow}
        if ST.get("manual"):
            result = E.apply_manual_to(result, ST["seg"]["masks"], ST.get("manual"), log=log)
            log("  已叠加手动微调（亮度/冷暖/色调）")
        small0 = E.work_copy(ph["im"])
        zone0 = E.zone_of(E.luminance(E.srgb_to_lin(E.to_float(small0))))
        res_small = E.work_copy(result)
        rows = E.measure_after(res_small, ST["seg"]["masks"], plan,
                               zone_before=zone0, rgb_small=E.to_float(res_small))
    else:
        prog(45, "计算挡数场（%.1f 百万像素）……" % (ph["im"].size[0] * ph["im"].size[1] / 1e6))
        ck(ev, epoch)
        result, rows = E.apply_plan_to(ph["im"], ST["seg"]["masks"], plan, log, mode=ST["mode"])
    ck(ev, epoch)
    prog(85, "保存结果……")
    old_res = ST.get("result") or {}
    rerender = bool(old_res.get("stamp") and old_res.get("path"))
    stamp = old_res.get("stamp") if rerender else E.ts()
    base = os.path.splitext(ph["name"])[0]
    out_jpg = old_res.get("path") if rerender else os.path.join(OUT_DIR, "%s_调整后_%s.jpg" % (base, stamp))
    full_size = result.size
    exp_full = bool(ST.get("export_full", True))
    embed = result if exp_full else E.preview_copy(result, 1600)
    E.save_image(embed, out_jpg, ph["meta"], quality=95)
    log("  导出：%s（%d×%d%s%s）" % (os.path.basename(out_jpg), embed.size[0], embed.size[1],
                                  "，原尺寸" if exp_full else "，预览尺寸",
                                  "，覆盖上一版" if rerender else ""))

    pv = E.preview_copy(result, 1600)

    with LOCK:
        if epoch != ST.get("epoch"):
            raise Cancelled()
        ST["result"] = {
            "jpg": put_image(pv, "result", 95),
            "rows": rows, "path": out_jpg, "stamp": stamp,
            "w": embed.size[0], "h": embed.size[1], "full_w": full_size[0], "full_h": full_size[1],
            "is_full": exp_full,
            "plan": {str(k): v for k, v in plan.items()},
        }
    log("调整前后（目标 → 实得，误差）：")
    for r in rows:
        extra = ""
        if "span_before" in r:
            extra += "，反差跨度 %.2f→%.2f 区" % (r["span_before"], r["span_after"])
        if "clip" in r:
            extra += "，通道顶格 %.2f%%" % (r["clip"] * 100)
        log("  %-5s 目标 %.1f 区 → 实得 %.1f 区（%+.2f）%s"
            % (r["name"], r["target"], r["after"], r["err"], extra))
    log("已保存：%s" % out_jpg)
    prog(100, "调整完成")


def do_auto(ev=None):
    """载入后一条龙：识别 → 学习样片风格 → 直接出第一版成片，中间不用点任何按钮。

    · 只有客片：先把识别跑完（识别叠加图 / 分区表立刻可看），提示再拖样片即可追色；
    · 客片 + 样片：识别（客片缓存复用）→ 分析样片 → 学风格 → 出成片，一次做完；
    · 每一步都能被新任务抢占 / 取消（到检查点退出，不写回过期结果）。
    """
    if not ST["photo"]:
        log("样片已载入；再载入客片后会自动识别并追色。")
        return
    if not E.seg_available():
        log("AI 组件没装，先到这一步。装好后点「安装 AI 组件」或重拖一张图。")
        return
    if not ST["ref"]:
        try:
            ensure_seg(ev)
        except Cancelled:
            raise
        except Exception as e:
            log("自动识别没完成：%s（可点「重新识别」再试一次）" % e)
            return
        log("已识别。把样片拖到「样片」框，会自动完成追色并出成片。")
        return
    try:
        do_step2(ev)
        ck(ev)
        if not ST.get("auto_grade", True):
            log("已识别并学好样片风格（自动追色未勾选）：点「应用调整」出成片。")
            return
        do_step3(ev)
    except Cancelled:
        raise
    except Exception as e:
        log("自动追色没完成：%s（可点「重新出图」重试，或看日志）" % e)


# ----------------------------------------------------------------------
# 批量
# ----------------------------------------------------------------------
def do_check(ev=None):
    seg = ST["seg"]
    if not seg:
        raise RuntimeError("还没有识别结果，先点「分区识别」。")
    ck(ev)
    notes = []
    for k in ("style_notes",):
        notes.extend(seg.get(k) or [])
    plan = seg.get("plan") or {}
    for gi, p in plan.items():
        if p.get("auto_water"):
            notes.append("水面：按光学关系自动跟随天空")
        if p.get("dark_protect"):
            notes.append("暗部保护：%s 保持黑场" % E.GROUPS[int(gi)][0])
    audit = E.audit_segmentation(seg["masks"], seg["stats"], notes)
    with LOCK:
        seg["audit"] = audit
    log("选区检测：%s" % ("全部通过" if audit["ok"] else "发现需要留意的地方"))
    for it in audit["items"]:
        log("  %s %s：%s" % ("✓" if it["ok"] else "!", it["label"], it["detail"]))
    return audit


def do_batch(folder, reuse=False, ev=None):
    files = sorted(f for f in os.listdir(folder) if f.lower().endswith(IMG_EXT))
    if not files:
        raise RuntimeError("这个文件夹里没有图片。")
    stamp = E.ts()
    outdir = os.path.join(OUT_DIR, "批次_%s" % stamp)
    os.makedirs(outdir, exist_ok=True)
    with LOCK:
        ST["batch"] = {"folder": folder, "outdir": outdir, "total": len(files),
                       "done": 0, "errors": [], "stamp": stamp, "current": ""}
    log("批量开始：%d 张 → %s" % (len(files), outdir))
    mode = ST["mode"]
    use_b = bool(mode == "reference" and ST.get("b_engine"))
    if use_b:
        log("  批量与单张口径一致：每张都用 B 引擎按样片学习材质曲线。")
    ref_stats = None
    rim = None
    rmasks = None
    if mode == "reference":
        if not ST["ref"]:
            raise RuntimeError("追样片影调模式的批量处理需要先载入样片。")
        log("先分析样片，整批按同一份样片影调目标处理……")
        rmasks, ref_stats = ensure_ref_seg(ev=ev)
        if use_b:
            rim = E.work_copy(ST["ref"]["im"])
    fixed_plan = None
    for i, name in enumerate(files):
        ck(ev)
        src = os.path.join(folder, name)
        pct = 100.0 * i / len(files)
        with LOCK:
            ST["batch"]["current"] = name
        prog(pct, "（%d/%d）%s" % (i + 1, len(files), name))
        try:
            im, meta = E.load_image(src)
            if reuse and fixed_plan is not None:
                plan, gp = fixed_plan
            else:
                small = E.work_copy(im)
                gp = E.segment_groups(small, log)
                masks = E.complete_masks(gp)
                Y = E.luminance(E.srgb_to_lin(E.to_float(small)))
                stats, _ = E.region_stats(Y, masks, ab=E.image_ab(small))
                if use_b:
                    style_b = EB.build_style(small, masks, stats, rim, rmasks, ref_stats, log=None)
                    # 沿用界面强度 / 手动微调；批量不做工作尺寸预演（省一次全图映射）
                    with LOCK:
                        strength = float(ST["strength"]); manual = dict(ST.get("manual") or {})
                    result, _ = EB.apply_style_to(im, masks, style_b, strength, block=512, log=log)
                    if manual:
                        result = E.apply_manual_to(result, masks, manual, log=None)
                else:
                    # 每张按自己的统计算挡数，但沿用界面里的勾选 / 目标区 / 强度
                    with LOCK:
                        plan = E.make_plan(stats, ref_stats, ST["strength"],
                                           list(ST["enabled"]), list(ST["targets"]), mode=mode)
                    if reuse and fixed_plan is None:
                        fixed_plan = (plan, gp)
            if not use_b and not plan:
                raise RuntimeError("没有可调整区域")
            if not use_b:
                result, _ = E.apply_plan_to(im, gp, plan, log, mode=mode)
            dst = os.path.join(outdir, os.path.splitext(name)[0] + ".jpg")
            E.save_image(result, dst, meta, quality=95)
            with LOCK:
                ST["batch"]["done"] = i + 1
        except Exception as e:
            log("  跳过 %s：%s" % (name, e))
            with LOCK:
                ST["batch"]["errors"].append({"file": name, "error": str(e)})
    log("批量完成：成功 %d / %d，失败 %d" % (ST["batch"]["done"], len(files), len(ST["batch"]["errors"])))
    log("输出目录：%s" % outdir)
    prog(100, "批量完成")


# ----------------------------------------------------------------------
# 安装 AI 组件
# ----------------------------------------------------------------------
def _pip(args, tag):
    cmd = [sys.executable, "-m", "pip", "install"] + args
    log("%s：pip install %s" % (tag, " ".join(args)))
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace",
                            creationflags=0x08000000)
    for line in proc.stdout:
        line = line.rstrip()
        if line:
            log("  " + line)
    proc.wait()
    return proc.returncode


def do_install(ev=None):
    log("开始安装 AI 组件（约 300~600MB，第一次会久一点）……")
    base = ["torch", "transformers"]
    rc = _pip(base + ["-i", "https://pypi.tuna.tsinghua.edu.cn/simple"], "先试清华镜像")
    if rc != 0:
        log("镜像源没找到匹配的安装包（常见原因：Python 版本太新），改用官方源重试……")
        rc = _pip(base, "改用官方源")
    if rc == 0:
        log("安装完成。torch %s / transformers %s" % (_ver("torch"), _ver("transformers")))
    else:
        log("安装失败（返回码 %d）。多半是 Python 版本过新，torch 没有对应安装包："
            "装 Python 3.12 后重新双击 1_安装.bat。" % rc)
    prog(100, "")


def _ver(mod):
    try:
        m = __import__(mod)
        return getattr(m, "__version__", "?")
    except Exception:
        return "未安装"


# ----------------------------------------------------------------------
# 状态序列化
# ----------------------------------------------------------------------
def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return v if np.isfinite(v) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, Image.Image):
        return None
    return o


def _progress_json():
    p = ST["progress"]
    t0 = p.get("t0") or 0.0
    busy = bool(p.get("busy"))
    return {"busy": busy, "pct": p.get("pct", 0), "msg": p.get("msg", ""),
            "elapsed": (round(time.time() - t0, 1) if (busy and t0) else 0.0)}


def state_json():
    with LOCK:
        ph = ST["photo"]
        seg = ST["seg"]
        mode = ST["mode"]
        rows = {}
        if seg:
            ref_stats = seg.get("ref_stats")
            ref_map = {s["gi"]: s for s in (ref_stats or [])}
            for s in seg["stats"]:
                gi = s["gi"]
                p = (seg.get("plan") or {}).get(gi)
                if mode == "reference":
                    r = ref_map.get(gi)
                    why = E.ref_reject_reason(r, gi) if r else None
                    tg = p["target"] if p else (None if why else (r["zone"] if r else None))
                else:
                    why = None
                    tg = ST["targets"][gi] if ST["targets"][gi] is not None else E.GROUPS[gi][3]
                rows[gi] = dict(s, target=tg, ref_note=why,
                                need=(p["need"] if p else None),
                                stops=(p["stops"] if p else None),
                                pred=(p.get("pred") if p else None),
                                semantic_fill=bool(p.get("semantic_fill")) if p else False,
                                clipped=(p["clipped"] if p else False),
                                display_limited=(p.get("display_limited", False) if p else
                                                 (tg is not None and tg > E.MAX_DISPLAY_ZONE)),
                                available=(tg is not None),
                                enabled=bool(ST["enabled"][gi]))
        groups = []
        for gi, g in enumerate(E.GROUPS[:-1]):
            row = rows.get(gi)
            target = row["target"] if row is not None else ST["targets"][gi]
            groups.append({
                "gi": gi, "name": g[0], "color": "#%02x%02x%02x" % g[4],
                "target": target, "enabled": bool(ST["enabled"][gi]),
                "stat": row,
            })
        out = {
            "ok": True,
            "photo": ({k: ph[k] for k in ("path", "name", "w", "h", "preview", "warn")} if ph else None),
            "ref": ({k: ST["ref"][k] for k in ("path", "name", "w", "h", "preview")} if ST["ref"] else None),
            "mode": mode,
            "b_engine": bool(ST.get("b_engine")),
            "auto_grade": bool(ST.get("auto_grade", True)),
            "manual": ST.get("manual") or {},
            "export_full": bool(ST.get("export_full", True)),
            "max_display_zone": E.MAX_DISPLAY_ZONE,
            "strength": ST["strength"],
            "zone": ST["zone"],
            "seg": ({"overlay": seg["overlay"], "skipped": seg["skipped"],
                     "cover": seg.get("cover"), "has_ref": seg.get("ref_stats") is not None,
                     "audit": seg.get("audit")}
                    if seg else None),
            "result": ({"jpg": ST["result"]["jpg"],
                        "rows": ST["result"]["rows"], "path": ST["result"]["path"],
                        "w": ST["result"].get("w"),
                        "h": ST["result"].get("h"), "is_full": ST["result"].get("is_full", True)}
                       if ST["result"] else None),
            "batch": ST["batch"],
            "progress": _progress_json(),
            "job": {"kind": JOB.get("kind", ""), "name": JOB.get("name", ""),
                    "queued": bool(ST.get("queued"))},
            "log": ST["log"][-200:],
            "error": ST["error"],
            "groups": groups,
            "engine": {"ai": E.seg_available(),
                       "torch": _ver("torch"), "transformers": _ver("transformers"),
                       "python": sys.version.split()[0]},
            "outdir": OUT_DIR,
            "defaults": [g[3] for g in E.GROUPS[:-1]],
        }
    return _clean(out)


# ----------------------------------------------------------------------
# HTTP
# ----------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    server_version = "ZoneTool/2.0"

    def log_message(self, fmt, *args):
        pass

    # ---------- 回应 ----------
    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except Exception:
            pass

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, ensure_ascii=False))

    def _body(self):
        """只消费 JSON 请求体；二进制上传（/api/upload）留着给各自的分支读"""
        ctype = (self.headers.get("Content-Type") or "").lower()
        if "json" not in ctype:
            return {}
        n = int(self.headers.get("Content-Length") or 0)
        if not n:
            return {}
        try:
            return json.loads(self.rfile.read(n).decode("utf-8"))
        except Exception:
            return {}

    # ---------- 路由 ----------
    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        p = u.path
        try:
            if p in ("/", "/index.html"):
                return self._static(os.path.join(UI_DIR, "index.html"), "text/html; charset=utf-8")
            if p.startswith("/cache/"):
                name = os.path.basename(p[7:])
                return self._static(cache_path(name))
            if p == "/api/state":
                return self._json(state_json())
            if p == "/api/log":
                with LOCK:
                    return self._json({"ok": True, "log": ST["log"][-300:]})
            if p == "/api/result_download":
                with LOCK:
                    rp = (ST.get("result") or {}).get("path")
                if not rp or not os.path.isfile(rp):
                    return self._json({"ok": False, "error": "还没有成片，请先点「应用调整」"}, 404)
                with open(rp, "rb") as f:
                    data = f.read()
                fn = os.path.basename(rp)
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Content-Disposition", "attachment; filename*=UTF-8''" + urllib.parse.quote(fn))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                try:
                    self.wfile.write(data)
                except Exception:
                    pass
                return
            return self._json({"ok": False, "error": "未知地址"}, 404)
        except Exception as e:
            return self._json({"ok": False, "error": str(e)}, 500)

    def do_POST(self):
        p = urllib.parse.urlparse(self.path).path
        # 只接受本页面发起的请求：别的网页对 127.0.0.1 发的跨站 POST 会带外站 Origin / Sec-Fetch-Site
        origin = self.headers.get("Origin")
        site = (self.headers.get("Sec-Fetch-Site") or "").lower()
        if (origin and not origin.startswith(("http://127.0.0.1", "http://localhost"))) \
                or (site and site not in ("same-origin", "none")):
            return self._json({"ok": False, "error": "拒绝跨站请求"}, 403)
        d = self._body()
        try:
            if p == "/api/open":
                kind = d.get("kind", "photo")
                path = d.get("path")
                if path:
                    open_image(kind, path, dialog=False)
                    return self._json(start_job(do_auto, "自动识别与追色", preempt=True, kind="auto"))
                # 原生对话框会阻塞，放到任务线程里；选完自动识别+追色，前端靠轮询看进度
                def job(ev):
                    open_image(kind, None)
                    if ev.is_set():
                        return
                    do_auto(ev)
                return self._json(start_job(job, "等待选择文件…", preempt=True, kind="open"))

            if p == "/api/cancel":
                ok = cancel_current()
                if ok:
                    log("正在取消当前任务……（到下一个检查点停下）")
                return self._json({"ok": True, "cancelled": bool(ok)})

            if p == "/api/clear_ref":
                cancel_current()
                with LOCK:
                    ST["epoch"] = int(ST.get("epoch", 0)) + 1
                    ST["ref"] = None
                    if ST["seg"]:
                        ST["seg"]["ref_stats"] = None
                        ST["seg"]["plan"] = None
                        ST["seg"]["style_b"] = None
                    ST["result"] = None
                    ST["live"] = None
                    ST["full_masks"] = None
                return self._json({"ok": True})

            if p == "/api/set":
                with LOCK:
                    if d.get("mode") == "reference" and ST["mode"] != "reference":
                        ST["mode"] = "reference"
                        ST["result"] = None
                        if ST["seg"]:
                            ST["seg"]["ref_stats"] = None
                            ST["seg"]["plan"] = None
                    ST["mode"] = "reference"
                    if "b_engine" in d:
                        b = bool(d["b_engine"])
                        if b != ST.get("b_engine"):
                            ST["b_engine"] = b
                            ST["result"] = None
                            ST["live"] = None
                            ST["full_masks"] = None
                            if ST["seg"]:
                                ST["seg"]["plan"] = None
                                ST["seg"]["style_b"] = None
                    if "export_full" in d:
                        ST["export_full"] = bool(d["export_full"])
                    if "auto_grade" in d:
                        ST["auto_grade"] = bool(d["auto_grade"])
                    if "manual" in d:
                        man = ST.setdefault("manual", {})
                        for k, v in (d["manual"] or {}).items():
                            gi = int(k)
                            try:
                                stops = max(-E.MANUAL_MAX_STOPS, min(E.MANUAL_MAX_STOPS, float(v.get("stops", 0.0))))
                                da = max(-E.MANUAL_MAX_CHROMA, min(E.MANUAL_MAX_CHROMA, float(v.get("da", 0.0))))
                                db = max(-E.MANUAL_MAX_CHROMA, min(E.MANUAL_MAX_CHROMA, float(v.get("db", 0.0))))
                            except Exception:
                                continue
                            if abs(stops) < 1e-4 and abs(da) < 1e-4 and abs(db) < 1e-4:
                                man.pop(str(gi), None)
                            else:
                                man[str(gi)] = {"stops": stops, "da": da, "db": db}
                    if "strength" in d:
                        ST["strength"] = max(0.0, min(1.5, float(d["strength"])))
                    if "enabled" in d:
                        for k, v in d["enabled"].items():
                            ST["enabled"][int(k)] = bool(v)
                    if "targets" in d:
                        for k, v in d["targets"].items():
                            gi = int(k)
                            if v in (None, ""):
                                ST["targets"][gi] = E.GROUPS[gi][3]
                            else:
                                ST["targets"][gi] = max(0.0, min(10.0, float(v)))
                return self._json({"ok": True})

            if p == "/api/upload":
                q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
                name = (q.get("name") or ["drop.jpg"])[0]
                kind = (q.get("kind") or ["photo"])[0]
                n = int(self.headers.get("Content-Length") or 0)
                if n <= 0:
                    return self._json({"ok": False, "error": "空文件"}, 400)
                if n > 200 * 1024 * 1024:
                    return self._json({"ok": False, "error": "文件太大（>200MB）"}, 400)
                data = bytearray()
                while len(data) < n:
                    chunk = self.rfile.read(min(1 << 20, n - len(data)))
                    if not chunk:
                        break
                    data.extend(chunk)
                path = save_upload(name, bytes(data))
                log("拖入%s：%s（%.1f MB）" % ("客片" if kind == "photo" else "样片",
                                              os.path.basename(path), n / 1e6))
                open_image(kind, path, dialog=False)
                return self._json({"ok": True, "path": path})

            if p == "/api/auto":
                return self._json(start_job(do_auto, "自动识别与追色", preempt=True, kind="auto"))

            if p == "/api/step1":
                return self._json(start_job(do_step1, "区域分布", preempt=True, kind="step1"))
            if p == "/api/live":
                t0 = time.time()
                with LOCK:
                    live = ST.get("live")
                    st_val = d.get("strength", ST.get("strength", 1.0))
                    man = d.get("manual", ST.get("manual") or {})
                if not live:
                    # 还没有小图缓存（B 引擎尚未出过图）：整图重出即可；
                    # A 路线（关 B）本身没有实时预览，标 permanent 让前端停止再试
                    perm = not (ST["mode"] == "reference" and ST.get("b_engine"))
                    return self._json({"ok": False, "fallback": True, "permanent": bool(perm),
                                       "error": "还没有实时预览缓存"})
                try:
                    s_val = max(0.0, min(1.5, float(st_val)))
                except Exception:
                    s_val = 1.0
                man_s = {}
                for k, v in (man or {}).items():
                    try:
                        gi = int(k)
                        st_ = max(-E.MANUAL_MAX_STOPS, min(E.MANUAL_MAX_STOPS, float(v.get("stops", 0.0) or 0.0)))
                        da = max(-E.MANUAL_MAX_CHROMA, min(E.MANUAL_MAX_CHROMA, float(v.get("da", 0.0) or 0.0)))
                        db = max(-E.MANUAL_MAX_CHROMA, min(E.MANUAL_MAX_CHROMA, float(v.get("db", 0.0) or 0.0)))
                    except Exception:
                        continue
                    if abs(st_) < 1e-4 and abs(da) < 1e-4 and abs(db) < 1e-4:
                        continue
                    man_s[str(gi)] = {"stops": st_, "da": da, "db": db}
                try:
                    with LIVE_LOCK:
                        res, _ = EB.apply_style_to(live["im"], live["masks"], live["style"], s_val,
                                                   block=1024, log=None, masks_u8=dict(live["mu8"]))
                        if man_s:
                            res = E.apply_manual_to(res, live["masks"], man_s, log=None)
                        buf = io.BytesIO()
                        res.save(buf, format="JPEG", quality=88, subsampling=0)
                    data = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
                    return self._json({"ok": True, "data": data, "w": res.size[0], "h": res.size[1],
                                       "ms": int((time.time() - t0) * 1000)})
                except Exception as e:
                    # 瞬时失败（不是「不支持」）：不置 fallback，前端下次拖动仍可重试，松手照常整图重出
                    return self._json({"ok": False, "error": str(e)[:160]})


            if p == "/api/step2":
                return self._json(start_job(do_step2, "分区识别", preempt=True, kind="step2"))
            if p == "/api/step3":
                with LOCK:
                    busy = bool(ST["progress"].get("busy"))
                    kind = JOB.get("kind", "")
                if busy and kind == "auto":
                    # 自动链（识别→追色）已经在跑，跑完本来就会出成片 → 不重复排队，省一次全图重算
                    return self._json({"ok": True, "coalesced": True})
                # 正在重出图 / 别的任务在忙：排到队尾（只留最后一次，读的是最新强度/微调）
                return self._json(start_job(do_step3, "应用调整", preempt=not busy, kind="step3"))
            if p == "/api/check":
                return self._json(start_job(do_check, "选区检测", preempt=False, kind="check"))

            if p == "/api/batch":
                folder = d.get("folder")
                if ST["mode"] == "reference" and not ST["ref"]:
                    return self._json({"ok": False, "error": "追样片影调模式的批量处理需要先载入样片。"})
                if not folder:
                    def job(ev):
                        f = pick_dir()
                        if f and not ev.is_set():
                            do_batch(f, bool(d.get("reuse")), ev)
                    return self._json(start_job(job, "等待选择文件夹…", preempt=True, kind="batch"))
                return self._json(start_job(lambda ev: do_batch(folder, bool(d.get("reuse")), ev),
                                            "批量处理", preempt=True, kind="batch"))

            if p == "/api/install":
                return self._json(start_job(do_install, "安装 AI 组件", preempt=False, kind="install"))

            if p == "/api/open_output":
                shell_open(OUT_DIR)
                return self._json({"ok": True})
            if p == "/api/open_path":
                t = d.get("path") or OUT_DIR
                shell_open(t if os.path.exists(t) else OUT_DIR)
                return self._json({"ok": True})

            if p == "/api/reset":
                cancel_current()
                with LOCK:
                    ST["epoch"] = int(ST.get("epoch", 0)) + 1
                    ST.update({"photo": None, "ref": None, "zone": None, "seg": None,
                               "result": None, "batch": None, "error": None, "mode": "reference",
                               "manual": {}, "live": None, "full_masks": None})
                return self._json({"ok": True})

            return self._json({"ok": False, "error": "未知接口"}, 404)
        except Exception as e:
            log("接口出错：%s" % e)
            print(traceback.format_exc())
            return self._json({"ok": False, "error": str(e)}, 500)

    def _static(self, path, ctype=None):
        if not os.path.isfile(path):
            return self._json({"ok": False, "error": "文件不存在"}, 404)
        ctype = ctype or (mimetypes.guess_type(path)[0] or "application/octet-stream")
        with open(path, "rb") as f:
            data = f.read()
        self._send(200, data, ctype)


def find_port(start=8765, tries=30):
    for p in range(start, start + tries):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    raise RuntimeError("找不到可用端口")


def main():
    no_open = "--no-open" in sys.argv
    port = find_port()
    url = "http://127.0.0.1:%d/" % port
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    srv.daemon_threads = True
    print("=" * 52)
    print("  区域曝光工具 已启动")
    print("  地址：%s" % url)
    print("  关掉这个窗口就停止服务")
    print("=" * 52)
    log("服务已启动：%s" % url)
    log("AI 组件：torch %s / transformers %s" % (_ver("torch"), _ver("transformers")))
    if not no_open:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.shutdown()


if __name__ == "__main__":
    main()
