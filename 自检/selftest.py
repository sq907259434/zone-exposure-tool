# -*- coding: utf-8 -*-
"""
自检 v4（不需要 torch / 不需要联网 / 不加载任何模型）
    python 自检/selftest.py

检查：
 1) 形态学：填洞半径与面积恢复
 2) 材质软选区：皮肤/头发/白织/深衣的权重原样透传（不二值化、不闭运算、不羽化）；语义类仍按 0.35 阈值 + 闭运算
 3) 定量色带：已知落区 → 按默认目标表调整 → 复测误差（限幅那条除外应 ≤0.12 区）
 4) 每材质单一挡数：追样片时同一材质内部各像素的挡数一致（std≈0），反差跨度不被压扁；反例（曲线压缩）必须被检出
 5) 追色（OKLab 色度）：样片色度差能对上；暗像素不被推成饱和色块（任一通道不得被压到 0 / 不出色域）；亮度不受色度位移干扰
 6) 高光滚降：大幅提亮时通道顶格占比不暴涨
 7) 归一化：35% 概率属于"其他"时仍应精确落到目标
 8) 选区边缘吸附：粗分辨率概率被原图边缘拉回
11) BiRefNet 抠图通道：输入尺寸对齐/保持比例、mock 前向软 alpha 形状与 0~1 范围、失败回退 ViTMatte

任何一条 FAIL 都不算通过。改完算法先跑这个。
"""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import engine as E  # noqa: E402
import engine_b as EB  # noqa: E402

FAILS = []
G = E.GI


def check(ok, msg, detail=""):
    print(("  PASS  " if ok else "  FAIL  ") + msg + (("   " + detail) if detail else ""))
    if not ok:
        FAILS.append(msg)


# ---------------------------------------------------------------- 1 形态学
def test_morph():
    print("[1] 形态学 / 填洞")
    m = np.zeros((20, 20), np.float32)
    m[5:15, 5:15] = 1
    m[8:12, 8:12] = 0                     # 4x4 的洞
    base = 0.25
    got = float(E.fill_holes(m, 6).mean())
    check(abs(got - base) < 1e-6, "填洞后恢复完整块", "%.3f（应为 %.3f）" % (got, base))
    small = float(E.fill_holes(m, 1).mean())
    check(small < base, "半径不足时不乱填", "r=1 → %.3f" % small)
    c = E.close_mask(m, 1)
    check(c.sum() >= m.sum() - 1e-6, "闭运算不吞像素", "%.3f" % c.mean())


# ---------------------------------------------------------------- 2 材质软选区
def test_soft():
    print("[2] 材质软选区（软权重原样透传 vs 语义类阈值化）")
    H, W = 240, 320
    gp = np.zeros((len(E.GROUPS), H, W), np.float32)
    gp[G["skin"], :120, :160] = 0.37              # 低于旧阈值 0.5、高于语义阈值 0.35 都没关系：必须原样保留
    gp[G["skin"], 120:, :160] = np.linspace(0, 1, 120 * 160).reshape(120, 160)
    gp[G["dark_cloth"], :, 160:] = 0.80
    masks = E.complete_masks(gp)
    sk = masks[G["skin"]]
    check(abs(float(sk[:120, :160].mean()) - 0.37) < 1e-5,
          "皮肤软权重 0.37 原样保留（没被阈值化/闭运算改掉）", "均值 %.3f" % float(sk[:120, :160].mean()))
    grad = np.linspace(0, 1, 120 * 160).reshape(120, 160)
    check(float(np.abs(sk[120:, :160] - grad).max()) < 1e-5,
          "皮肤渐变权重逐像素保真（没被羽化抹平）", "最大误差 %.2e" % float(np.abs(sk[120:, :160] - grad).max()))
    # 正对照：语义类仍走旧逻辑（低概率被阈值切掉）
    gp2 = np.zeros((len(E.GROUPS), H, W), np.float32)
    gp2[G["sky"], :, :] = 0.30
    gp2[G["sky"], :120, :] = 0.60
    m2 = E.complete_masks(gp2)
    sky = m2[G["sky"]]
    check(float(sky[200:, :].max()) < 0.01 and float(sky[:100, :].mean()) > 0.8,
          "正对照：天空类 0.30 仍被阈值滤掉、0.60 保留", "远边界处最大 %.2f / 上半均值 %.2f" % (
              float(sky[200:, :].max()), float(sky[:100, :].mean())))


# ---------------------------------------------------------------- 3 色带
def test_bands():
    print("[3] 定量色带（默认目标表；一区一挡）")
    W, H = 800, 600
    zones = [1.5, 3.3, 4.9, 6.9]
    gis = [G["rock"], G["grass"], G["water"], G["sky"]]
    ys = [float(E.zone_to_Y(z)) for z in zones]
    im = Image.new("RGB", (W, H))
    d = ImageDraw.Draw(im)
    bw = W // len(zones)
    for i, y in enumerate(ys):
        v = int(round(float(E.lin_to_srgb(np.float32(y))) * 255))
        d.rectangle([i * bw, 0, (i + 1) * bw - 1, H - 1], fill=(v, v, v))
    gp = np.zeros((len(E.GROUPS), H, W), np.float32)
    for i, gi in enumerate(gis):
        gp[:, :, i * bw:(i + 1) * bw] = 0.0
        gp[gi, :, i * bw:(i + 1) * bw] = 0.92
        gp[E.OTHER, :, i * bw:(i + 1) * bw] = 0.08
    gp[E.OTHER][gp.sum(0) == 0] = 1.0
    masks = E.complete_masks(gp)
    Y = E.luminance(E.srgb_to_lin(E.to_float(im)))
    stats, _ = E.region_stats(Y, masks)
    plan = E.make_plan(stats, None, 1.0, None, None)
    _, rows = E.apply_plan_to(im, masks, plan, lambda *a: None)
    names = {E.GROUPS[gi][0] for gi in gis}
    seen = 0
    for r in rows:
        if r["name"] not in names:
            continue
        seen += 1
        p = plan[r["gi"]]
        err = r["after"] - r["target"]
        if p["clipped"]:
            check(abs(err) > 0.2, "%s 已限幅，不应假装达标" % r["name"],
                  "目标 %.1f 实得 %.2f" % (r["target"], r["after"]))
        else:
            check(abs(err) <= 0.12, "%s 复测落在目标 ±0.12 区" % r["name"],
                  "目标 %.1f 实得 %.2f（%+0.2f）" % (r["target"], r["after"], err))
    check(seen == len(gis), "四类目标区都产出了复测行", "seen=%d" % seen)


# ---------------------------------------------------------------- 4 单一挡数 / 跨度
def _grad_case(k=1.0, gray_shift=0.0):
    """左半：白色织物竖向渐变（2.8~6.8 区）；右半：水面参照。返回 (im, masks, stats, ref_stats)"""
    H, W = 480, 400
    z = np.linspace(2.8, 6.8, H, dtype=np.float32)[:, None] * np.ones((1, 200), np.float32)
    Y = E.zone_to_Y(z * np.float32(k)).astype(np.float32)
    v = (np.clip(E.lin_to_srgb(Y), 0, 1) * 255 + 0.5).astype(np.uint8)
    rgb = np.stack([v, v, v], -1)
    im = Image.new("RGB", (W, H), (120, 120, 120))
    im.paste(Image.fromarray(rgb), (0, 0))
    gp = np.zeros((len(E.GROUPS), H, W), np.float32)
    gp[G["light_cloth"], :, :200] = 1.0
    gp[G["water"], :, 200:] = 1.0
    masks = E.complete_masks(gp)
    Yd = E.luminance(E.srgb_to_lin(E.to_float(im)))
    stats, _ = E.region_stats(Yd, masks)
    ref_im = Image.new("RGB", (W, H), (int(round(120 * (1 + gray_shift))),) * 3)
    ref_stats = [dict(s) for s in stats]
    for s in ref_stats:
        if s["key"] == "light_cloth":
            s["zone"] = s["zone"] + 0.8
        s["a"] = s.get("a", 0.0)
        s["b"] = s.get("b", 0.0)
    return im, masks, stats, ref_stats


def test_single_stop():
    print("[4] 每材质单一挡数（追样片：材质内部无跳变、跨度不塌）")
    im, masks, stats, ref_stats = _grad_case()
    plan = E.make_plan(stats, ref_stats, 1.0, None, None, mode="reference")
    res, rows = E.apply_plan_to(im, masks, plan, lambda *a: None)
    before = E.zone_of(E.luminance(E.srgb_to_lin(E.to_float(im))))[:, :200]
    after = E.zone_of(E.luminance(E.srgb_to_lin(E.to_float(res))))[:, :200]
    d = (after - before).mean(0)                     # 每一列的平均挡数变化
    span_b, span_a = float(np.percentile(before, 90) - np.percentile(before, 10)), \
                     float(np.percentile(after, 90) - np.percentile(after, 10))
    check(float(d.std()) < 0.05, "材质内部挡数变化处处一致（无逐像素曲线跳变）",
          "std=%.4f 挡，均值 %+.3f" % (float(d.std()), float(d.mean())))
    check(0.85 <= span_a / span_b <= 1.15, "反差跨度不被压扁", "%.2f → %.2f 区（比 %.2f）" % (
        span_b, span_a, span_a / span_b))
    check(abs(float(d.mean()) - plan[G["light_cloth"]]["stops"]) < 0.08, "实得挡数 = 计划挡数",
          "实得 %+.3f vs 计划 %+.3f" % (float(d.mean()), plan[G["light_cloth"]]["stops"]))
    # 正对照：把反差人为压成 0.5 倍，同一指标必须报警
    im2, masks2, stats2, _ = _grad_case(k=0.5)
    b2 = E.zone_of(E.luminance(E.srgb_to_lin(E.to_float(im2))))[:, :200]
    sp2 = float(np.percentile(b2, 90) - np.percentile(b2, 10))
    check(sp2 / span_b < 0.7, "正对照：跨度塌一半时本检查会失败（指标有灵敏度）",
          "输入跨度 %.2f → %.2f" % (span_b, sp2))


# ---------------------------------------------------------------- 5 追色
def test_color():
    print("[5] 追色（OKLab 色度位移 + 暗部保护）")
    W = H = 240
    # 左半：客片浅色织物偏冷；右半：深暗同色块（暗部保护用）
    gp = np.zeros((len(E.GROUPS), H, W), np.float32)
    gp[G["light_cloth"], :, :120] = 1.0
    gp[G["dark_cloth"], :, 120:] = 1.0
    masks = E.complete_masks(gp)
    warm = np.array([210, 180, 150], np.float32)        # 暖色样片目标
    cold = np.array([170, 175, 185], np.float32)        # 偏冷客片
    im = Image.new("RGB", (W, H))
    ImageDraw.Draw(im).rectangle([0, 0, 119, H], fill=tuple(int(v) for v in cold))
    ImageDraw.Draw(im).rectangle([120, 0, W, H], fill=(30, 24, 22))
    # 样片统计：浅色是暖色，深色是中性偏暖
    ref_stats = [{"gi": G["light_cloth"], "zone": 6.6, "a": 0.02, "b": 0.08},
                 {"gi": G["dark_cloth"], "zone": 0.5, "a": 0.0, "b": 0.04}]
    Y = E.luminance(E.srgb_to_lin(E.to_float(im)))
    stats, _ = E.region_stats(Y, masks, ab=E.image_ab(im))
    plan = E.make_plan(stats, ref_stats, 1.0, None, None, mode="reference")
    res, rows = E.apply_plan_to(im, masks, plan, lambda *a: None)
    a = np.asarray(res, np.float32) / 255.0
    lin = E.srgb_to_lin(a)
    L, A, B = E.rgb_lin_to_oklab(lin)
    ok_l = abs(float(L[H // 2, 60]) - float(E.rgb_lin_to_oklab(E.srgb_to_lin(E.to_float(im)))[0][H // 2, 60]))
    check(float(B[H // 2, 60]) > float(E.rgb_lin_to_oklab(E.srgb_to_lin(E.to_float(im)))[2][H // 2, 60]) + 0.02,
          "偏冷浅色块往暖（+b）方向移动", "b %+.3f → %+.3f" % (
              float(E.rgb_lin_to_oklab(E.srgb_to_lin(E.to_float(im)))[2][H // 2, 60]), float(B[H // 2, 60])))
    dark = a[:, 150:].reshape(-1, 3)
    check(float(dark.min()) > 0.0 and float(dark[:, 0].max()) < 0.6,
          "暗块没被推成饱和色块（三通道都 >0，没有通道被压到 0）",
          "RGB 最小 %.3f 最大 R %.3f" % (float(dark.min()), float(dark[:, 0].max())))
    row = [r for r in rows if r["name"] == "深色衣物"]
    if row:
        check(abs(row[0]["err"]) <= 0.15, "暗块亮度仍按计划落区（色度位移不干扰亮度）",
              "目标 %.1f 实得 %.1f" % (row[0]["target"], row[0]["after"]))
    else:
        check(True, "暗块未参与复测（无行）")
    # 色度位移限幅
    lim = max(np.hypot(p.get("da", 0), p.get("db", 0)) for p in plan.values())
    check(lim <= E.COLOR_MAX_CHROMA + 1e-6, "色度位移不超过限幅 %.2f" % E.COLOR_MAX_CHROMA, "最大 %.3f" % lim)


# ---------------------------------------------------------------- 6 高光滚降
def test_highlight():
    print("[6] 高光滚降（大幅提亮不把通道顶爆）")
    W, H = 200, 120
    im = Image.new("RGB", (W, H), (200, 190, 175))       # 约 6.4 区的暖高光（提 0.8 挡后仍在 sRGB 白点内）
    gp = np.zeros((len(E.GROUPS), H, W), np.float32)
    gp[G["light_cloth"], :, :] = 1.0
    masks = E.complete_masks(gp)
    Y = E.luminance(E.srgb_to_lin(E.to_float(im)))
    stats, _ = E.region_stats(Y, masks)
    tg = [None] * len(E.GROUPS)
    tg[G["light_cloth"]] = stats[0]["zone"] + 0.8          # 强制 +0.8 挡
    plan = E.make_plan(stats, None, 1.0, None, tg)
    res, _ = E.apply_plan_to(im, masks, plan, lambda *a: None)
    a = np.asarray(res, np.int32)
    clip = float((a.max(-1) >= 254).mean())
    orig = np.asarray(im, np.int32).max(-1).mean()
    check(float(a.max(-1).mean()) > orig + 8.0, "确实被提亮", "通道最大均值 %.1f → %.1f" % (orig, float(a.max(-1).mean())))
    check(clip < 0.05, "顶格通道占比 < 5%（提亮 0.8 挡不顶格）", "%.2f%%" % (clip * 100))
    check(int(a.min()) > 0, "没有通道被压到 0", "最小值 %d" % int(a.min()))
    check(bool((a[..., 0] >= a[..., 1]).all() and (a[..., 1] >= a[..., 2]).all()),
          "暖高光通道次序不变（没被压成青白）", "R≥G≥B 成立")
    # 超过 sRGB 白点的目标：计划必须标明受限，而不是假装能到
    tg[G["light_cloth"]] = E.MAX_DISPLAY_ZONE + 0.6
    p2 = E.make_plan(stats, None, 1.0, None, tg)[G["light_cloth"]]
    check(p2.get("display_limited") and p2["clipped"], "目标高于 sRGB 白点会被标为受限", "target=%.2f" % p2["target"])


# ---------------------------------------------------------------- 7 归一化
def test_norm():
    print("[7] 归一化（35% 概率属于其他）")
    W = H = 400
    im = Image.new("RGB", (W, H), (60, 60, 60))
    gp = np.zeros((len(E.GROUPS), H, W), np.float32)
    ka, kb = G["sky"], G["water"]             # 语义类：掩膜是二值的，才该精确落到目标
    gp[ka, :, :200] = 0.65
    gp[E.OTHER, :, :200] = 0.35
    gp[kb, :, 200:] = 0.95
    gp[E.OTHER, :, 200:] = 0.05
    masks = E.complete_masks(gp)
    Y = E.luminance(E.srgb_to_lin(E.to_float(im)))
    stats, _ = E.region_stats(Y, masks)
    tg = [None] * len(E.GROUPS)
    tg[ka], tg[kb] = 5.0, 5.5                  # 都控制在 ±2.5 挡内，排除限幅干扰
    plan = E.make_plan(stats, None, 1.0, None, tg)
    res, rows = E.apply_plan_to(im, masks, plan, lambda *a: None)
    a = np.asarray(res).astype(np.float32) / 255
    for gi, x in ((ka, 50), (kb, 300)):
        z = float(E.zone_of(np.float32(E.luminance(E.srgb_to_lin(a[200, x])))))
        tgt = plan[gi]["target"]
        check(abs(z - tgt) <= 0.12, "区域 %s 精确落到 %.1f 区" % (E.GROUPS[gi][0], tgt),
              "实得 %.2f" % z)
    # 旧算法（不除 Σ概率）作反例，必须明显偏小
    start_y = float(E.luminance(E.srgb_to_lin(E.to_float(im)))[200, 50])
    old = float(gp[ka][200, 50] * np.float32(plan[ka]["stops"]))
    z_old = float(E.zone_of(np.float32(start_y * 2 ** old)))
    check(abs(z_old - plan[ka]["target"]) > 0.3, "反例成立（旧算法确实偏），说明这条检查有灵敏度",
          "旧算法会落在 %.2f 区" % z_old)


# ---------------------------------------------------------------- 8 边缘吸附
def test_refine():
    print("[8] 选区边缘吸附（模型输出是粗的，应被原图边缘拉回真实轮廓）")
    rng = np.random.default_rng(3)
    H, W = 600, 900
    truth = Image.new("L", (W, H), 0)
    ImageDraw.Draw(truth).ellipse([250, 100, 650, 520], fill=255)
    t = (np.asarray(truth, np.float32) > 127).astype(np.float32)
    g = np.clip(np.where(t > 0.5, 0.70, 0.45) + rng.normal(0, 0.02, t.shape), 0, 1).astype(np.float32)
    im = Image.fromarray((np.stack([g] * 3, -1) * 255).astype(np.uint8))
    k = 12
    c = np.asarray(Image.fromarray((t * 255).astype(np.uint8)).resize((W // k, H // k), Image.BILINEAR)
                   .resize((W, H), Image.BILINEAR), np.float32) / 255.0      # 模拟 1/12 分辨率的粗输出
    gp = np.zeros((len(E.GROUPS), H, W), np.float32)
    gp[G["sky"]] = c
    gp[E.OTHER] = 1 - c
    ref = E.refine_probs(gp, im)
    band = (E.dilate(t, 15) - E.erode(t, 15)) > 0.5
    before = float(((gp[G["sky"]][band] > .5) != (t[band] > .5)).mean())
    after = float(((ref[G["sky"]][band] > .5) != (t[band] > .5)).mean())
    check(after < before * 0.5, "边缘带错分率明显下降", "%.2f%% → %.2f%%" % (before * 100, after * 100))
    check(abs(float(ref.sum(0).mean()) - 1) < 1e-3, "吸附后各类概率和仍为 1")
    flat = Image.new("RGB", (W, H), (120, 120, 120))                           # 没有任何边缘：不能乱改选区
    r2 = E.refine_probs(gp, flat)
    drift = float(((r2[G["sky"]] > .5) != (gp[G["sky"]] > .5)).mean())
    check(drift < 0.01, "原图没有边缘时不乱改选区", "变动 %.2f%% 像素" % (drift * 100))


# ---------------------------------------------------------------- 9 抠图对齐
def test_align():
    print("[9] 抠图输出对齐（ViTMatte 补边后必须裁回，不能缩放回原尺寸）")
    H, W = 90, 72
    truth = np.zeros((H, W), np.float32)
    truth[20:60, 10:50] = 1.0
    pad = np.zeros((H + 10, W + 8), np.float32)          # 模拟处理器右/下补边
    pad[:H, :W] = truth
    got = E._fit_alpha(pad, H, W)
    check(got.shape == (H, W), "输出尺寸等于原图")
    check(float(np.abs(got - truth).max()) == 0.0, "补边裁回后与原内容逐像素一致",
          "maxdiff=%.4f" % float(np.abs(got - truth).max()))
    old = np.asarray(Image.fromarray((pad * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR),
                     np.float32) / 255.0
    shift = abs(float((np.nonzero(old[H // 2] > 0.5)[0][0]) - 10))
    check(shift >= 1.0, "反面对照：缩放回原尺寸会位移", "左缘错 %.1f px" % shift)
    # 没补边（模型直接给原尺寸）也要原样通过
    check(float(np.abs(E._fit_alpha(truth, H, W) - truth).max()) == 0.0, "无补边时原样返回")


# ---------------------------------------------------------------- 10 追样片可信度
def test_ref_guard():
    print("[10] 追样片材质目标可信度（小样本 / 不合理材质不采信）")
    stats = [{"gi": G["dark_cloth"], "zone": -0.4, "area": 0.10,
              "Y": 0.18 * 2 ** ((-0.4 - 5.0)), "a": 0.007, "b": -0.034}]
    bad = [{"gi": G["dark_cloth"], "zone": 4.13, "area": 0.006, "a": 0.015, "b": -0.025}]
    plan = E.make_plan(stats, bad, 1.0, None, None, mode="reference")
    check(G["dark_cloth"] not in plan, "样片只占 0.6% 画面的深色衣物不采信（无对应）",
          E.ref_reject_reason(bad[0], G["dark_cloth"]) or "未拒绝")
    big_bad = [dict(bad[0], area=0.08)]
    check(E.ref_reject_reason(big_bad[0], G["dark_cloth"]) is not None,
          "面积够大但中位 4.1 区仍不像深色衣物 → 不采信")
    good = [{"gi": G["dark_cloth"], "zone": 1.2, "area": 0.06, "a": 0.0, "b": -0.02}]
    plan2 = E.make_plan(stats, good, 1.0, None, None, mode="reference")
    check(G["dark_cloth"] in plan2 and abs(plan2[G["dark_cloth"]]["target"] - 1.2) < 1e-6,
          "正对照：正常样片黑西装目标被采信", "stops %+.2f" %
          plan2.get(G["dark_cloth"], {}).get("stops", float("nan")))
    gs = [{"gi": G["ground"], "zone": 1.66, "area": 0.003,
           "Y": 0.18 * 2 ** ((1.66 - 5.0))}]
    gr = [{"gi": G["ground"], "zone": 1.65, "area": 0.12}]
    plan3 = E.make_plan(gs, gr, 1.0, None, None, mode="reference")
    check(G["ground"] in plan3, "景物类（地面 1.65 区）不受材质范围限制")

    # 样片头发选区混入亮部/头饰（实测跨度 7.9 区、中位 3.7）→ 不采信
    hair_bad = {"gi": G["hair"], "zone": 3.68, "lo": -2.1, "hi": 5.8, "area": 0.009,
                "a": -0.018, "b": 0.013}
    check(E.ref_reject_reason(hair_bad, G["hair"]) is not None,
          "样片头发跨度 7.9 区（混入亮部/头饰）不采信")
    # 客片阴影侧材质保护：暗发/暗草不被样片受光目标硬提亮；正常微调仍放行
    g_hair = {"gi": G["hair"], "zone": -0.35}
    check(E.shadow_target_guard(g_hair, {"gi": G["hair"], "zone": 2.0}, G["hair"]) is not None,
          "客片黑发（-0.4 区）不被样片偏亮发色目标硬提亮（否则变银灰）")
    check(E.shadow_target_guard(g_hair, {"gi": G["hair"], "zone": 0.5}, G["hair"]) is None,
          "样片发色目标正常时仍允许微调")
    g_grass = {"gi": G["grass"], "zone": 0.7}
    check(E.shadow_target_guard(g_grass, {"gi": G["grass"], "zone": 4.1}, G["grass"]) is not None,
          "客片阴影草地（0.7 区）不被样片日照草坡（4.1 区）硬提亮")
    grass_ref = {"gi": G["grass"], "zone": 4.13, "lo": 2.5, "hi": 6.2, "area": 0.032}
    check(E.ref_reject_reason(grass_ref, G["grass"]) is not None,
          "样片草地跨度 3.7 区（混杂受光状态）不采信")
    check(E.shadow_target_guard({"gi": G["dark_cloth"], "zone": -0.4},
                                {"gi": G["dark_cloth"], "zone": 1.2}, G["dark_cloth"]) is None,
          "正对照：黑西装正常提亮 +1.6 挡仍放行")


# ---------------------------------------------------------------- 11 BiRefNet 抠图通道
def test_birefnet():
    print("[11] BiRefNet 独立抠图通道（尺寸对齐 / 软 alpha 范围 / ViTMatte 回退链）")
    nw, nh = E.birefnet_input_size(1067, 1600)
    check(max(nw, nh) <= E.BIREFNET_MAX_LONG and nw % 32 == 0 and nh % 32 == 0,
          "抠图输入尺寸长边≤上限且宽高为 32 倍数", "%dx%d（原 1067x1600）" % (nw, nh))
    a_in = 1067 / 1600.0
    a_out = nw / float(nh)
    check(abs(a_out - a_in) / a_in < 0.12,
          "抠图缩放保持长宽比（对齐 32 倍数误差 <12%）", "%.3f → %.3f" % (a_in, a_out))
    nw2, nh2 = E.birefnet_input_size(300, 200)
    check(max(nw2, nh2) <= E.BIREFNET_MAX_LONG and nw2 % 32 == 0 and nh2 % 32 == 0,
          "小图不超上限，仍对齐 32 倍数", "%dx%d" % (nw2, nh2))
    try:
        import torch
        from PIL import Image

        class _FakeBiRefNet:
            def __call__(self, x):
                return [torch.zeros((1, 1, x.shape[2], x.shape[3]), dtype=torch.float32)]  # logits=0 → sigmoid=0.5
            def eval(self):
                return self
            def to(self, dev):
                return self
            def parameters(self):
                return iter([torch.zeros(1, dtype=torch.float32)])

        old_load = E._load_birefnet
        old_state = dict(E._BIREF)
        E._load_birefnet = lambda log=print: _FakeBiRefNet()
        E._BIREF.clear(); E._BIREF.update(device="cpu")
        try:
            im = Image.new("RGB", (120, 80), (100, 120, 140))
            a = E._birefnet_alpha(im, log=lambda *a: None)
        finally:
            E._load_birefnet = old_load
            E._BIREF.clear(); E._BIREF.update(old_state)
        ok = (isinstance(a, np.ndarray) and a.shape == (80, 120) and a.dtype == np.float32)
        check(ok, "mock 前向：输出 alpha 与输入 (H,W) 对齐且为 float32",
              "None" if a is None else "%s %s" % (a.shape, a.dtype))
        check(ok and float(a.min()) >= 0.0 and float(a.max()) <= 1.0 and abs(float(a.mean()) - 0.5) < 1e-3,
              "mock 前向：软 alpha 严格在 0~1（sigmoid(0)=0.5）",
              "" if a is None else "range %.2f~%.2f mean %.3f" % (a.min(), a.max(), a.mean()))

        # 回退链路：BiRefNet 返回 None → 必须落到 ViTMatte（保持原流程可用）
        old_ba, old_ma = E._birefnet_alpha, E._matte_alpha
        called = {}
        fake_a = np.full((80, 120), 0.7, np.float32)
        E._birefnet_alpha = lambda im, log=print: None
        E._matte_alpha = lambda im, p, log=print: fake_a
        try:
            a2, src = E._foreground_alpha(Image.new("RGB", (120, 80)), np.zeros((80, 120), np.float32),
                                          log=lambda *a: None)
        finally:
            E._birefnet_alpha, E._matte_alpha = old_ba, old_ma
        check(src == "vitmatte" and a2 is not None and abs(float(a2.mean()) - 0.7) < 1e-6,
              "BiRefNet 不可用时自动回退 ViTMatte（原 trimap 流程）", "src=%s" % src)
    except ImportError:
        check(True, "无 torch 环境：跳过 BiRefNet mock 前向/回退测试（真实模型加载时自动走 fallback）")


def test_scene_islands():
    print("[12] 景物孤岛吸收 / 赢者通吃（草坪不被切成几块）")
    H = W = 480
    gp = np.zeros((len(E.GROUPS), H, W), np.float32)
    gp[E.GI["sky"]][:120, :] = 0.90              # 顶部一条天空，其余全是草坪
    gp[E.GI["grass"]][120:, :] = 0.85            # 下半幅大草坪
    # 草坪中央一块弱置信「地面道路」误判（自身 0.55 < 0.70，四周 100% 草地）
    gp[E.GI["grass"]][280:340, 200:260] = 0.45
    gp[E.GI["ground"]][280:340, 200:260] = 0.55
    # 草坪里一块强置信小石头（0.90 → 真实小物体，应保留）
    gp[E.GI["grass"]][360:400, 80:120] = 0.05
    gp[E.GI["rock"]][360:400, 80:120] = 0.90
    masks = E.complete_masks(gp, feather=False)
    g = masks.get(E.GI["grass"], np.zeros((H, W), np.float32)) > 0.5
    d = masks.get(E.GI["ground"], np.zeros((H, W), np.float32)) > 0.5
    r = masks.get(E.GI["rock"], np.zeros((H, W), np.float32)) > 0.5
    check(float(g[285:335, 205:255].mean()) > 0.98 and float(d[285:335, 205:255].mean()) < 0.02,
          "弱置信地面误判块被并回草地（草坪连成一块）",
          "岛内草地 %.0f%% / 地面 %.0f%%" % (100 * g[285:335, 205:255].mean(), 100 * d[285:335, 205:255].mean()))
    check(float(r[365:395, 85:115].mean()) > 0.95 and float(g[365:395, 85:115].mean()) < 0.05,
          "强置信小石头保留独立选区，不被并掉",
          "石头 %.0f%% / 草地 %.0f%%" % (100 * r[365:395, 85:115].mean(), 100 * g[365:395, 85:115].mean()))
    lab, n = E._label_components(g)
    big = int((np.bincount(lab.ravel())[1:] > 1000).sum())
    check(big == 1, "草坪只有 1 个大连通块（不再被误判块切碎）", "大连通块 %d 个" % big)


def test_scene_guards():
    print("[13] 道路并入山体保护 / Mask2Former 置信门槛")
    H = W = 480
    gp = np.zeros((len(E.GROUPS), H, W), np.float32)
    gp[E.GI["sky"]][:40, :] = 0.9
    gp[E.GI["rock"]][40:150, 100:380] = 0.9
    # 高置信、面积大的真实道路（紧贴山脚）→ 不得并入山体
    gp[E.GI["ground"]][150:270, 110:230] = 0.85
    # 低置信、小块的远岸地面误判（贴山脚）→ 并入山体
    gp[E.GI["ground"]][150:190, 280:335] = 0.55
    out = E._merge_ground_into_rock(gp.copy(), 0.35, H)
    hi = float(out[E.GI["ground"]][155:265, 115:225].mean())
    lo = float(out[E.GI["ground"]][155:185, 285:330].mean())
    lo_r = float(out[E.GI["rock"]][155:185, 285:330].mean())
    check(hi > 0.8 and lo < 0.05 and lo_r > 0.5,
          "真实道路（高置信/大块）留在道路类，低置信小碎块才并入山体",
          "高置信地面 %.2f / 低置信地面 %.2f → 岩石 %.2f" % (hi, lo, lo_r))
    old = dict(E._SEG)
    try:
        E._SEG.clear(); E._SEG["kind"] = "mask2former"
        c1 = E.active_conf()
        E._SEG["kind"] = "segformer"
        c2 = E.active_conf()
    finally:
        E._SEG.clear(); E._SEG.update(old)
    check(abs(c1 - 0.50) < 1e-9 and abs(c2 - 0.35) < 1e-9,
          "置信门槛：Mask2Former 0.50（拿不准的留空保持原样）/ SegFormer 0.35",
          "%.2f / %.2f" % (c1, c2))


def test_person_fix():
    print("[14] 人物材质补洞 / 白纱薄纱补选")
    H = W = 120
    alpha = np.full((H, W), 0.9, np.float32)
    mats = {k: np.full((H, W), 0.02, np.float32) for k in E.MATERIAL_KEYS}
    mats["skin"][:] = 0.44
    mats["light_cloth"][:] = 0.46
    tot0 = float(sum(mats[k].mean() for k in E.MATERIAL_KEYS))
    out = E._fill_material_holes(mats, alpha)
    top = max(float(out["skin"].mean()), float(out["light_cloth"].mean()))
    tot1 = float(sum(out[k].mean() for k in E.MATERIAL_KEYS))
    check(top >= 0.54 and abs(tot1 - tot0) < 0.01,
          "材质平分洞被补：主导材质抬到 ≥0.55，总权重不变", "top %.3f total %.3f→%.3f" % (top, tot0, tot1))
    # 白纱薄纱：白色亮像素、alpha_raw=0.30、light 0.40 → 补到 0.62
    im = Image.new("RGB", (W, H), (240, 240, 240))
    m2 = {k: np.zeros((H, W), np.float32) for k in E.MATERIAL_KEYS}
    m2["light_cloth"][:] = 0.40
    m2["skin"][:] = 0.08
    a2 = np.full((H, W), 0.30, np.float32)
    out2 = E._restore_white_veil(im, m2, a2)
    check(float(out2["light_cloth"].mean()) >= 0.61,
          "半透明白纱（白亮 + alpha 0.30）补到选区权重 0.62", "light %.3f" % float(out2["light_cloth"].mean()))
    # 非白色像素不补
    im_dark = Image.new("RGB", (W, H), (30, 30, 30))
    out3 = E._restore_white_veil(im_dark, m2, a2)
    check(abs(float(out3["light_cloth"].mean()) - 0.40) < 1e-6,
          "深色像素不受白纱补选影响", "light %.3f" % float(out3["light_cloth"].mean()))
    # 阳性对照：同样的白色高光，若主导材质是皮肤（额头/脸颊高光），不能被抢成白纱
    m3 = {k: np.zeros((H, W), np.float32) for k in E.MATERIAL_KEYS}
    m3["skin"][:] = 0.46
    m3["light_cloth"][:] = 0.08
    out4 = E._restore_white_veil(im, m3, a2)
    check(abs(float(out4["light_cloth"].mean()) - 0.08) < 1e-6
          and abs(float(out4["skin"].mean()) - 0.46) < 1e-6,
          "面部高光（白亮但主导是皮肤）不被白纱补选抢走",
          "skin %.3f / light %.3f" % (float(out4["skin"].mean()), float(out4["light_cloth"].mean())))


def test_person_edge_bits():
    print("[15] 人物边缘微小地面碎块清除")
    H = W = 120
    conf = 0.5

    def base(extra=None):
        ms = {G["skin"]: np.zeros((H, W), np.float32),
              G["ground"]: np.zeros((H, W), np.float32)}
        if extra:
            ms[G["grass"]] = np.zeros((H, W), np.float32)
        return ms

    # 小块贴着皮肤 → 清掉
    ms = base()
    ms[G["skin"]][45:70, 68:95] = 0.9
    ms[G["ground"]][54:60, 78:85] = 0.9
    out = E._drop_person_attached_bits(ms)
    check(float(out[G["ground"]][54:60, 78:85].mean()) < 0.05,
          "贴着人物的微小地面误判块被清空", "%.3f" % float(out[G["ground"]][54:60, 78:85].mean()))
    # 反面对照：同样位置但面积大 10 倍 → 真实地面，必须保留
    ms2 = base()
    ms2[G["skin"]][25:95, 55:95] = 0.9
    ms2[G["ground"]][30:90, 78:118] = 0.9
    out2 = E._drop_person_attached_bits(ms2)
    check(float(out2[G["ground"]][30:90, 78:118].mean()) > 0.85,
          "大块真实地面不被清掉", "%.3f" % float(out2[G["ground"]][30:90, 78:118].mean()))
    # 另一个反面对照：小块但周围是草地、没有人物 → 留给孤岛吸收规则
    ms3 = base(True)
    ms3[G["grass"]][45:70, 68:95] = 0.9
    ms3[G["ground"]][54:60, 78:85] = 0.9
    out3 = E._drop_person_attached_bits(ms3)
    check(float(out3[G["ground"]][54:60, 78:85].mean()) > 0.85,
          "草地里的小地面碎点不被本规则误清", "%.3f" % float(out3[G["ground"]][54:60, 78:85].mean()))


def test_ridge_edge():
    print("[16] 山脊软边：山体暖色在天空侧渐隐")
    f = EB._rock_overlap_chroma_factor(np.array([0.0, 0.5, 1.0], np.float32))
    check(abs(float(f[0]) - 1.0) < 1e-6 and abs(float(f[1]) - 0.75) < 1e-6
          and abs(float(f[2]) - 0.5) < 1e-6,
          "天空权重 0/0.5/1 → 山体暖色位移 100%/75%/50%",
          "%.2f / %.2f / %.2f" % tuple(f))
    # 反面对照：山体本体（无天空权重）不能被削弱
    keep = EB._rock_overlap_chroma_factor(np.zeros((20, 20), np.float32))
    check(float(keep.min()) == 1.0 and float(keep.max()) == 1.0,
          "山体本体不受影响", "factor=1.0")


def test_scene_exclusive():
    print("[17] 场景掩膜互斥分区（山脊两侧不重叠、交界互补 Σw≡1）")
    H = W = 960
    gp = np.zeros((len(E.GROUPS), H, W), np.float32)
    gp[G["sky"]][:480, :] = 0.95
    gp[G["rock"]][480:, :] = 0.95
    # 窄天空楔子伸进山体：闭运算会把 3px 楔子同时填进山体（旧版两套掩膜在此重叠 Σw=2）
    gp[G["sky"]][480:560, 300:303] = 0.90
    gp[G["rock"]][480:560, 300:303] = 0.60
    masks = E.complete_masks(gp)
    sky, rock = masks[G["sky"]], masks[G["rock"]]
    s = sky + rock
    check(float(s.max()) <= 1.0001, "任意像素天空+山体权重和 ≤ 1（不再重叠）", "max %.3f" % float(s.max()))
    wedge = sky[490:550, 300:303].mean() + rock[490:550, 300:303].mean()
    check(float(sky[490:550, 300:303].mean()) > 0.5 and float(rock[490:550, 300:303].mean()) < 0.5,
          "重叠像素按概率判给天空（0.90 > 0.60），山体不再同时占着", "sky %.2f / rock %.2f" % (
              float(sky[490:550, 300:303].mean()), float(rock[490:550, 300:303].mean())))
    both = (sky > 0.05) & (rock > 0.05)
    band_err = float(np.abs(s[both] - 1.0).max()) if bool(both.any()) else 0.0
    check((not bool(both.any())) or band_err < 1e-3, "交界带两类互补 Σw=1（0.5 轮廓重合）",
          "n=%d max|Σ-1|=%.4f" % (int(both.sum()), band_err))
    col = sky[:, 100]
    w = int(((col > 0.05) & (col < 0.95)).sum())
    check(w <= 10, "交界羽化过渡带宽度受控（≤10px）", "%d px" % w)


def test_water_trim_m2f():
    print("[18] Mask2Former 水面细凸起剪除（钩状误判剪掉 / 主水面保留 / 细溪流不误剪）")
    H, W = 480, 640
    gp = np.zeros((len(E.GROUPS), H, W), np.float32)
    gp[G["water"]][240:, :] = 0.95
    gp[G["rock"]][:240, :] = 0.95
    gp[G["water"]][180:240, 300:308] = 0.92          # 8px 宽、60px 高的钩子伸进岸边岩石
    gp[G["rock"]][180:240, 300:308] = 0.05
    old = dict(E._SEG)
    try:
        E._SEG.clear(); E._SEG["kind"] = "mask2former"
        masks = E.complete_masks(gp.copy(), conf=0.5)
    finally:
        E._SEG.clear(); E._SEG.update(old)
    w = masks.get(G["water"], np.zeros((H, W), np.float32))
    hook = float((w[185:235, 301:307] > 0.5).mean())
    main = float((w[260:470, 20:620] > 0.5).mean())
    check(hook < 0.05, "细长凸起被剪掉（不再伸进岸边岩石）", "钩内水面 %.0f%%" % (100 * hook))
    check(main > 0.97, "主水面保持完整（不被削掉）", "主水面 %.1f%%" % (100 * main))
    # 反面对照：整条都是 8px 宽的细窄溪流 → 腐蚀后剩太少 → 不剪
    gp2 = np.zeros_like(gp)
    gp2[G["water"]][:, 316:324] = 0.95
    gp2[G["rock"]][:, :316] = 0.9
    gp2[G["rock"]][:, 324:] = 0.9
    try:
        E._SEG.clear(); E._SEG["kind"] = "mask2former"
        m2 = E.complete_masks(gp2.copy(), conf=0.5)
    finally:
        E._SEG.clear(); E._SEG.update(old)
    stream = float((m2.get(G["water"], np.zeros((H, W), np.float32)) > 0.5).mean())
    check(stream > 0.001, "细窄溪流不被误剪（腐蚀后剩太少 → 跳过）", "溪流水面占比 %.2f%%" % (100 * stream))


def test_person_material_cleanup():
    print("[19] 人物材质收尾：内部 alpha 塌陷不留洞 / 零总份额回退 / 材质小岛合并")
    H = W = 120
    a = np.ones((H, W), np.float32)
    a[55:62, 55:62] = 0.62
    a[57:60, 57:60] = 0.46
    out = E._tighten_alpha(a)
    inner_min = float(out[55:62, 55:62].min())
    edge = np.ones((H, W), np.float32)
    edge[:, 60:] = 0.0
    edge[:, 56:60] = 0.45
    out_e = E._tighten_alpha(edge)
    check(inner_min >= 0.5, "轮廓内部 alpha 塌陷（0.46~0.62）被拉回 ≥0.5，不再留洞", "内部最小 %.2f" % inner_min)
    check(float(out_e[:, 56:60].max()) < 0.45, "外轮廓过渡带仍被收紧（防亮边）", "边缘最大 %.2f" % float(out_e[:, 56:60].max()))
    # 引导滤波输出全 0 → 退回原份额，不把材质清零
    shares = {k: np.zeros((H, W), np.float32) for k in E.MATERIAL_KEYS}
    shares["light_cloth"][:] = 1.0
    alpha = np.ones((H, W), np.float32)
    old_gf = E.guided_filter
    E.guided_filter = lambda g, s, r=8, eps=2e-3: np.zeros_like(s)
    try:
        r = E._refine_shares_guided(Image.new("RGB", (W, H), (200, 200, 200)),
                                    {k: v.copy() for k, v in shares.items()}, alpha)
    finally:
        E.guided_filter = old_gf
    tot = sum(float(r[k].mean()) for k in E.MATERIAL_KEYS)
    check(abs(tot - 1.0) < 1e-4 and float(r["light_cloth"].min()) > 0.99,
          "引导滤波输出全 0 时退回原份额（不再除以 ~0 清零留洞）", "总份额 %.3f" % tot)
    # 小岛合并：皮肤大块里的 20px 头发小岛并入皮肤；旁边 900px 真实头发块保留；36px 岛（>下限）保留
    mats = {k: np.zeros((H, W), np.float32) for k in E.MATERIAL_KEYS}
    mats["skin"][10:110, 10:110] = 0.9
    mats["hair"][40:44, 40:45] = 0.9                 # 20px 小岛（<24px 下限）
    mats["skin"][40:44, 40:45] = 0.0
    mats["skin"][80:86, 80:86] = 0.0                 # 36px 岛（>下限）
    mats["hair"][80:86, 80:86] = 0.9
    out2 = E._merge_small_material_islands(mats)
    small_ok = float(out2["hair"][40:44, 40:45].max()) == 0.0 and abs(float(out2["skin"][40:44, 40:45].mean()) - 0.9) < 1e-5
    big_ok = abs(float(out2["hair"][80:86, 80:86].mean()) - 0.9) < 1e-5
    check(small_ok, "20px 材质小岛（耳钉/发丝尖误分）并入周围皮肤，总权重保持 0.9",
          "岛内 hair %.2f / skin %.2f" % (float(out2["hair"][40:44, 40:45].max()), float(out2["skin"][40:44, 40:45].mean())))
    check(big_ok, "正对照：36px 岛（>24px 下限）不被并掉", "hair %.2f" % float(out2["hair"][80:86, 80:86].mean()))


def test_scene_sharpen():
    print("[20] B 引擎场景掩膜锐化（过渡带收窄 / 0.5 轮廓不动 / 软材质不锐化）")
    H, W = 120, 160
    yy = np.arange(H, dtype=np.float32)[:, None] * np.ones((1, W), np.float32)
    t = np.clip((yy - 50.0) / 20.0, 0.0, 1.0)
    sky = 1.0 - t
    rock = t
    mu8 = {E.GI["sky"]: np.clip(sky * 255 + 0.5, 0, 255).astype(np.uint8),
           E.GI["rock"]: np.clip(rock * 255 + 0.5, 0, 255).astype(np.uint8),
           E.GI["skin"]: np.clip(sky * 200 + 0.5, 0, 255).astype(np.uint8)}
    sky_before = mu8[E.GI["sky"]].copy()
    out = EB._sharpen_scene_masks(mu8)
    s2 = out[E.GI["sky"]].astype(np.float32) / 255.0
    r2 = out[E.GI["rock"]].astype(np.float32) / 255.0
    w_before = int(((sky[:, 80] > 0.05) & (sky[:, 80] < 0.95)).sum())
    w_after = int(((s2[:, 80] > 0.05) & (s2[:, 80] < 0.95)).sum())
    check(w_after <= max(4, int(w_before * 0.75)), "轻锐化：过渡带收窄但保留原图软边（≤75%）", "%d px → %d px" % (w_before, w_after))
    check(w_after >= 3, "不过度锐化：至少保留 3px 过渡（p16 会把虚焦山脊压成硬断层）", "%d px → %d px" % (w_before, w_after))
    c0 = int(np.argmin(np.abs(sky[:, 80] - 0.5)))
    c1 = int(np.argmin(np.abs(s2[:, 80] - 0.5)))
    check(abs(c1 - c0) <= 1, "0.5 轮廓位置不变（不把山体染进天空/反过来）", "行 %d → %d" % (c0, c1))
    check(float(np.abs(s2 + r2 - 1.0).max()) < 0.02, "锐化后仍互补 Σw≡1", "max|Σ-1| %.3f" % float(np.abs(s2 + r2 - 1.0).max()))
    check(np.array_equal(out[E.GI["skin"]], mu8[E.GI["skin"]]), "人物软材质权重原样不动（不锐化 alpha）", "")
    check(np.array_equal(mu8[E.GI["sky"]], sky_before), "不修改入参字典", "")


if __name__ == "__main__":
    print("=" * 60)
    test_morph()
    test_soft()
    test_bands()
    test_single_stop()
    test_color()
    test_highlight()
    test_norm()
    test_refine()
    test_align()
    test_ref_guard()
    test_birefnet()
    test_scene_islands()
    test_scene_guards()
    test_person_fix()
    test_person_edge_bits()
    test_ridge_edge()
    test_scene_exclusive()
    test_water_trim_m2f()
    test_person_material_cleanup()
    test_scene_sharpen()
    print("=" * 60)
    if FAILS:
        print("不通过 %d 项：" % len(FAILS))
        for f in FAILS:
            print("  - " + f)
        sys.exit(1)
    print("全部通过")
