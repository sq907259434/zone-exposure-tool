# -*- coding: utf-8 -*-
"""
区域曝光工具 · 命令行入口（界面版请双击 2_运行.bat）

    python zone_tool.py step2 客片.jpg --ref 样片.jpg
    python zone_tool.py step3 客片.jpg --ref 样片.jpg [--strength 1.0]

计算全在 engine.py；界面在 ui/index.html + app.py。
"""
from __future__ import annotations

import os

from PIL import Image, ImageDraw, ImageFont

import engine as E

APP_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(APP_DIR, "输出")
os.makedirs(OUT_DIR, exist_ok=True)


def log(msg):
    print(msg, flush=True)


def _font(size):
    for name in ("msyh.ttc", "simhei.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            pass
    try:
        return ImageFont.load_default(size)
    except Exception:
        return ImageFont.load_default()


def _legend(width, percents):
    pal = E.zone_palette()
    h = 74
    im = Image.new("RGB", (width, h), (26, 28, 32))
    d = ImageDraw.Draw(im)
    f1, f2 = _font(17), _font(13)
    cw = width / 11.0
    for z in range(11):
        x0, x1 = int(z * cw), int((z + 1) * cw) - 3
        c = tuple(int(v) for v in pal[z])
        d.rectangle([x0, 4, x1, 36], fill=c)
        lum = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
        d.text((x0 + 6, 9), E.roman(z), fill=(16, 18, 22) if lum > 140 else (245, 248, 252), font=f1)
        d.text((x0 + 4, 44), "%.1f%%" % percents[z], fill=(200, 206, 214), font=f2)
    return im


def _stack(ims, gap=12, bg=(20, 20, 22)):
    h = max(i.height for i in ims)
    w = sum(i.width for i in ims) + gap * (len(ims) - 1)
    c = Image.new("RGB", (w, h), bg)
    x = 0
    for i in ims:
        c.paste(i, (x, 0))
        x += i.width + gap
    return c


def step1(photo):
    im, meta = E.load_image(photo)
    for w in meta["warn"]:
        log("注意：" + w)
    small = E.work_copy(im)
    _, Z = E.zone_analysis(small)
    summ = E.zone_summary(Z)
    poster = E.zone_poster(Z)
    H = 560
    a = small.resize((int(small.width * H / small.height), H), Image.LANCZOS)
    b = poster.resize((int(poster.width * H / poster.height), H), Image.LANCZOS)
    row = _stack([a, b])
    out = Image.new("RGB", (row.width, row.height + 74), (20, 20, 22))
    out.paste(row, (0, 0))
    out.paste(_legend(row.width, summ["percents"]), (0, row.height))
    name = os.path.splitext(os.path.basename(photo))[0]
    path = os.path.join(OUT_DIR, name + "_区域图.png")
    out.save(path)
    log("中灰 %.1f 区｜最暗 1%% %.1f 区｜最亮 1%% %.1f 区｜影调跨度 %.1f 区"
        % (summ["median"], summ["dark1"], summ["bright99"], summ["span"]))
    log("已保存：" + path)
    return path


def _seg_stats(img):
    small = E.work_copy(img)
    gp = E.segment_groups(small, log)
    masks = E.complete_masks(gp)
    Y = E.luminance(E.srgb_to_lin(E.to_float(small)))
    stats, skipped = E.region_stats(Y, masks, ab=E.image_ab(small))
    return small, masks, stats, skipped


def step2(photo, ref=None, strength=1.0, mode=None):
    mode = "reference"
    if not ref:
        raise SystemExit("追样片追色需要 --ref 样片.jpg")
    im, _ = E.load_image(photo)
    _, _, stats, skipped = _seg_stats(im)
    ref_stats = None
    if mode == "reference":
        rim, _ = E.load_image(ref)
        _, _, ref_stats, _ = _seg_stats(rim)
    plan = E.make_plan(stats, ref_stats, strength, None, None, mode=mode)
    log("%-6s %-7s %-8s %-8s %s" % ("区域", "占比", "现在", "目标", "建议"))
    for s in stats:
        p = plan.get(s["gi"])
        if not p:
            hint = "不调整"
            target = "   -   "
        else:
            if abs(p["need"]) > E.MAX_STOPS:
                hint = "%+.2f 挡（已限幅）" % p["stops"]
            elif p.get("display_limited"):
                hint = "%+.2f 挡（目标超 sRGB 白点）" % p["stops"]
            else:
                hint = "%+.2f 挡" % p["stops"]
            target = "%5.1f 区" % p["target"]
            if "da" in p:
                hint += "  色度 Δa %+.3f Δb %+.3f" % (p["da"], p["db"])
        log("%-6s %5.1f%%  %5.1f 区  %s  %s" % (
            s["name"], s["area"] * 100, s["zone"],
            target, hint))
    for k in skipped:
        log("跳过 %s：%s" % (k["name"], k["reason"]))
    return plan


def step3(photo, ref=None, strength=1.0, mode=None):
    mode = "reference"
    if not ref:
        raise SystemExit("追样片追色需要 --ref 样片.jpg")
    im, meta = E.load_image(photo)
    _, gp, stats, _ = _seg_stats(im)
    ref_stats = None
    if mode == "reference":
        rim, _ = E.load_image(ref)
        _, _, ref_stats, _ = _seg_stats(rim)
    plan = E.make_plan(stats, ref_stats, strength, None, None, mode=mode)
    if not plan:
        raise SystemExit("没有可调整的区域。")
    log("计算挡数场…")
    res, rows = E.apply_plan_to(im, gp, plan, log)
    name = os.path.splitext(os.path.basename(photo))[0]
    path = os.path.join(OUT_DIR, name + "_调整后.jpg")
    E.save_image(res, path, meta, quality=95)
    log("目标 → 实得：")
    for r in rows:
        extra = ""
        if "span_before" in r:
            extra += "  反差跨度 %.2f→%.2f 区" % (r["span_before"], r["span_after"])
        if "clip" in r:
            extra += "  通道顶格 %.2f%%" % (r["clip"] * 100)
        log("  %-6s %.1f → %.1f 区（%+.2f）%s" % (r["name"], r["target"], r["after"], r["err"], extra))
    log("已保存：" + path)
    return path


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["step1", "step2", "step3", "gui"])
    ap.add_argument("photo", nargs="?")
    ap.add_argument("--ref")
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--mode", choices=["reference"], default="reference",
                    help="追样片追色（需要 --ref）；亚当斯区域曝光模式已移除")
    a = ap.parse_args()
    if a.cmd == "gui":
        import app
        return app.main()
    if not a.photo:
        raise SystemExit("缺少照片路径。例：python zone_tool.py step3 客片.jpg --ref 样片.jpg")
    if a.cmd == "step1":
        step1(a.photo)
    elif a.cmd == "step2":
        step2(a.photo, a.ref, a.strength, a.mode)
    else:
        step3(a.photo, a.ref, a.strength, a.mode)


if __name__ == "__main__":
    main()
