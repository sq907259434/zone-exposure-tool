# -*- coding: utf-8 -*-
"""引擎 B：语义 LUT 颜色迁移（像素蛋糕「颜色迁移」那一半的确定性复刻）

和 v4（每材质一个挡数 + 一个色度平移）的区别：
  1. 亮度：每材质一条**分位曲线**（客片材质 L 分位 → 样片同材质 L 分位），
     斜率限制在 [0.65, 1.45]（不会把反差压平/放大成灰或噪），中位锚定到样片中位，
     位移仍限制在 ±MAX_STOPS 挡内；曲线在亮/暗/中段可以有不同的弯曲（层次感）。
  2. 色度：随亮度变化的曲线：ab' = cref(L') + s·(ab − cguest(L))
     ——「高光暖、暗部冷/饱和」的分离调色能表达出来（水面反光渐变、山脊金边、天空粉云）。
  3. 样片缺该材质时的语义补全（从像素蛋糕实测反推的规则，写入 LIGHT_RULES）：
       · 水面：样片没有水 → 按「环境暖光反射」处理（提亮 + 暖色反光）；
       · 深色衣物/头发：样片目标不可信 → 去蓝偏 + 略压暗（黑要黑得干净）；
       · 地面/建筑/树/草：弱光色注入。
  4. 应用：全分辨率分块、逐像素查表（OKLab 里做，色域压缩），与分辨率无关 →
     4K / 8K 只是像素数多，耗时线性增长，不跑扩散模型，不需要 GPU。
"""
from __future__ import annotations

import math
import os
import time

import numpy as np
from PIL import Image, ImageFilter

import engine as E

MAX_CHROMA_B = 0.12        # 色度位移上限（OKLab 单位；v4 为 0.10）
SLOPE_MIN, SLOPE_MAX = 0.65, 1.45
STOP_LIMIT = 2.5           # 与 v4 的 MAX_STOPS 一致
L_MAX = 0.985
# 场景类掩膜边缘锐化指数：complete_masks 产出的场景掩膜是「互斥分区 + 羽化」（跨边界 Σw≡1），
# 在 B 引擎里把权重做 w^p/Σw^p 锐化，把工作尺寸羽化（约 6px）→ 全分辨率上 30~50px 的过渡带
# 收窄到 2~4px，轮廓仍落在 w=0.5（两类概率相等的真实分界）。人物软材质（alpha）不参与。
SCENE_EDGE_POWER = 2.0           # 轻锐化：只消掉互斥分区的套娃边，不把原图虚焦/大气透视的软边压成硬断层（实测 p2 过渡≈23px，p16≈3px）
# 场景交界（天空/山体/水面/草地）的「原色保留」：交界带两类权重都≥0.02 时，
# 追色结果按 overlap 混回原图，保住原图自身的虚焦/大气透视过渡。0.45 实测既消掉暗线，又不把追色抵消。
SCENE_EDGE_KEEP_ORIGINAL = 0.30
# 样片天空的「近山脊偏暖、远山脊偏蓝」大气渐变：作为通用风格项转移，强度 0.5（1.0 会出黄带）。
SCENE_SKY_ATMOSPHERE_GAIN = 0.5
# 天空/山脊交界带的成片羽化：按短边 0.3% 做高斯羽化，只作用在 sky∩rock 重叠带。
SCENE_RIDGE_FEATHER = 0.003

SCENE_HARD = {"rock", "ground", "building", "tree", "grass"}
SCENE_SHADOW_CAP = 0.04    # 场景硬材质暗部最多抬高 0.04 L（约 0.4 挡）
SCENE_HI_KNEE = 0.75       # 高光软肩起点
SCENE_HI_SLOPE = 0.42      # 超过 soft knee 后的压缩斜率
# 山体(岩石)单独用「曲线式」亮度映射：只钉黑场(P5)与亮部(P90)两个锚点，中间直线相连
# （斜率限幅 0.65~1.45），像手动拉曲线：保留原有明暗层次与局部反差，不按 7 分位
# 强行对齐（那会把暗部山脚抬成灰、把高光压成平台 → 又平又闷、边界像色彩断层）。
ROCK_TONE_Q = (5, 90)
ROCK_HI_KNEE = 0.88        # 只在极亮处轻收，防止顶到纯白
ROCK_HI_SLOPE = 0.55
ROCK_SNOW_L = 0.80         # 样片山体里 L ≥ 此值且
ROCK_SNOW_C = 0.055        # 彩度 < 此值 → 判为雪，不参与岩石曲线学习

# 样片缺材质时的语义规则（water 的数值来自像素蛋糕实测：ΔL≈+0.10, Δab≈(+0.040,+0.025)）
LIGHT_RULES = {
    "water":    {"dL": 0.105, "spread": 0.08, "mag": 0.047, "hi_knee": 0.74, "hi_slope": 0.45},  # 反光：提亮 + 沿环境光色偏
    "ground":   {"dL": 0.050, "spread": 0.05, "mag": 0.022},
    "building": {"dL": 0.020, "spread": 0.00, "mag": 0.018},
    "tree":     {"dL": 0.010, "spread": 0.00, "mag": 0.015},
    "grass":    {"dL": 0.015, "spread": 0.00, "mag": 0.015},
}
NEUTRAL_RULES = {          # 深色材质的「去色偏」：cf=保留原色度比例，dL=亮度微调
    "dark_cloth": {"cf": 0.25, "dL": -0.030},
    "hair":       {"cf": 0.40, "dL": -0.015},
}


# ----------------------------------------------------------------------
# 基础数学
# ----------------------------------------------------------------------
def _smoothstep(x, a, b):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _pl_eval(x, xp, yp):
    """分段线性求值（两端用边界斜率线性外推）。xp 必须严格递增。"""
    xp = np.asarray(xp, np.float32)
    yp = np.asarray(yp, np.float32)
    if len(xp) == 1:
        return np.full(np.shape(x), yp[0], np.float32)
    idx = np.clip(np.searchsorted(xp, x, side="right") - 1, 0, len(xp) - 2)
    x0, x1 = xp[idx], xp[idx + 1]
    y0, y1 = yp[idx], yp[idx + 1]
    slope = (y1 - y0) / np.maximum(x1 - x0, 1e-6)
    return (y0 + slope * (x - x0)).astype(np.float32)


def _iqr(v):
    if v.size == 0:
        return 0.0
    return float(np.percentile(v, 75) - np.percentile(v, 25))


def _build_l_curve(Lg, Lr, shadow_cap=None, hi_knee=None, hi_slope=0.5):
    """客片 L 分位 → 样片 L 分位；斜率限幅；中位锚定；返回 (kx, ky)。

    场景硬材质（山体/地面/建筑/树木/草地）额外做两件事（模仿「语义重打光」的分层）：
      · shadow_cap：中位以下最多抬这么多（暗部山体保持暗，不跟着样片整体变亮变平）；
      · hi_knee / hi_slope：高光软肩（雪脊/亮石不再被顶到 255 变成白边）。
    """
    ps = [5, 15, 30, 50, 70, 85, 95]
    gx = np.percentile(Lg, ps)
    ry = np.percentile(Lr, ps)
    xs, ys = [], []
    for x, y in zip(gx, ry):
        if not xs or x - xs[-1] >= 0.02:
            xs.append(float(x)); ys.append(float(y))
    if len(xs) < 2:
        m = float(np.median(Lg))
        d = float(np.median(Lr) - m)
        return np.array([max(0.0, m - 0.2), m, min(1.0, m + 0.2)]), np.array([m + d - 0.2, m + d, m + d + 0.2])
    xs = np.asarray(xs); ys = np.asarray(ys)
    mid = int(np.argmin(np.abs(xs - np.median(Lg))))
    out = ys.copy()
    out[mid] = ys[mid]
    for i in range(mid + 1, len(xs)):
        dx = xs[i] - xs[i - 1]
        sl = np.clip((ys[i] - ys[i - 1]) / dx, SLOPE_MIN, SLOPE_MAX)
        out[i] = out[i - 1] + sl * dx
    for i in range(mid - 1, -1, -1):
        dx = xs[i + 1] - xs[i]
        sl = np.clip((ys[i + 1] - ys[i]) / dx, SLOPE_MIN, SLOPE_MAX)
        out[i] = out[i + 1] - sl * dx
    if shadow_cap is not None:
        lim = xs + np.float32(shadow_cap)
        m = xs < xs[mid]
        out = np.where(m, np.minimum(out, lim), out)
        out = np.maximum.accumulate(out)
    if hi_knee is not None:
        over = np.maximum(out - hi_knee, 0.0)
        out = np.where(out > hi_knee, hi_knee + over * hi_slope, out)
    return xs.astype(np.float32), out.astype(np.float32)


def _build_tone_curve(Lg, Lr, qs=ROCK_TONE_Q):
    """锚点式亮度曲线（PCHIP 单调三次；两锚点时就是直线）。

    像手动拉曲线：只在黑场/亮部钉锚点，中间平滑连接，段斜率限幅，
    保留原来的明暗变化（暗部不会被按分位硬抬成灰色，高光也不会被压成平台）。
    返回 (xp, yp, mp)。
    """
    xq = np.percentile(Lg, qs); yq = np.percentile(Lr, qs)
    xs, ys = [], []
    for x, y in zip(xq, yq):
        if not xs or x - xs[-1] >= 0.04:
            xs.append(float(x)); ys.append(float(y))
    if len(xs) < 2:
        m = float(np.median(Lg)); d = float(np.median(Lr) - m)
        xs = [max(0.0, m - 0.25), min(1.0, m + 0.25)]; ys = [m + d - 0.25, m + d + 0.25]
    xs = np.asarray(xs, np.float64); ys = np.asarray(ys, np.float64)
    h = np.diff(xs); s = np.diff(ys) / np.maximum(h, 1e-6)
    # 段斜率限幅（与 _build_l_curve 一致的观感：不把反差压成灰/拉炸）
    s = np.clip(s, SLOPE_MIN, SLOPE_MAX)
    ys = np.concatenate([[ys[0]], ys[0] + np.cumsum(s * h)])
    mp = np.zeros_like(ys)
    mp[0], mp[-1] = s[0], s[-1]
    for i in range(1, len(xs) - 1):
        if s[i - 1] * s[i] > 0:
            w1 = 2 * h[i] + h[i - 1]; w2 = h[i] + 2 * h[i - 1]
            mp[i] = (w1 + w2) / (w1 / s[i - 1] + w2 / s[i])
    return xs.astype(np.float32), ys.astype(np.float32), mp.astype(np.float32)


def _tone_eval(x, xp, yp, mp):
    """PCHIP 曲线求值；两段外按端点斜率线性外推。"""
    xp = np.asarray(xp, np.float64); yp = np.asarray(yp, np.float64); mp = np.asarray(mp, np.float64)
    x64 = np.asarray(x, np.float64)
    idx = np.clip(np.searchsorted(xp, x64, side="right") - 1, 0, len(xp) - 2)
    h = xp[idx + 1] - xp[idx]
    t = np.clip((x64 - xp[idx]) / np.maximum(h, 1e-9), 0.0, 1.0)
    out = ((2 * t**3 - 3 * t**2 + 1) * yp[idx] + (t**3 - 2 * t**2 + t) * h * mp[idx]
           + (-2 * t**3 + 3 * t**2) * yp[idx + 1] + (t**3 - t**2) * h * mp[idx + 1])
    out = np.where(x64 < xp[0], yp[0] + mp[0] * (x64 - xp[0]), out)
    out = np.where(x64 > xp[-1], yp[-1] + mp[-1] * (x64 - xp[-1]), out)
    return out.astype(np.float32)


def _bin_medians(L, A, B, K, win=0.10, min_n=40):
    ba = np.full(len(K), np.nan); bb = np.full(len(K), np.nan)
    for i, k in enumerate(K):
        w = np.abs(L - k) < win
        if int(w.sum()) >= min_n:
            ba[i] = float(np.median(A[w])); bb[i] = float(np.median(B[w]))
    ok = np.isfinite(ba)
    if not ok.any():
        ba[:] = float(np.median(A)); bb[:] = float(np.median(B))
        return ba, bb
    if not ok.all():
        ki = K[ok]
        Ba, Bb = ba[ok], bb[ok]
        # 用最近的有效 knots 线性外推/插值
        ba = np.interp(K, ki, Ba)
        bb = np.interp(K, ki, Bb)
        # 外推（np.interp 会钳位成常数）→ 用边界段斜率线性外推
        if K[0] < ki[0]:
            s = (Ba[1] - Ba[0]) / max(ki[1] - ki[0], 1e-6) if len(ki) > 1 else 0.0
            m = K < ki[0]; ba[m] = Ba[0] + s * (K[m] - ki[0])
        if K[-1] > ki[-1]:
            s = (Ba[-1] - Ba[-2]) / max(ki[-1] - ki[-2], 1e-6) if len(ki) > 1 else 0.0
            m = K > ki[-1]; ba[m] = Ba[-1] + s * (K[m] - ki[-1])
    return ba, bb


def _build_chroma_curve(Lg, Ag, Bg, Lr, Ar, Br, scale_lo=0.75, scale_hi=1.35):
    allL = np.concatenate([Lg, Lr])
    kq = np.percentile(allL, [8, 25, 45, 65, 85, 96])
    K = []
    for k in kq:
        if not K or k - K[-1] >= 0.03:
            K.append(float(k))
    K = np.asarray(K, np.float32)
    cga, cgb = _bin_medians(Lg, Ag, Bg, K)
    cra, crb = _bin_medians(Lr, Ar, Br, K)
    qa_g, qb_g = _iqr(Ag), _iqr(Bg)
    qa_r, qb_r = _iqr(Ar), _iqr(Br)
    sa = float(np.clip(qa_r / qa_g, scale_lo, scale_hi)) if qa_g > 0.002 else 1.0
    sb = float(np.clip(qb_r / qb_g, scale_lo, scale_hi)) if qb_g > 0.002 else 1.0
    return K, cga, cgb, cra, crb, sa, sb


# ----------------------------------------------------------------------
# 学习：客片 + 样片 → style
# ----------------------------------------------------------------------
def _oklab_image(im):
    a = E.to_float(im)
    return E.rgb_lin_to_oklab(E.srgb_to_lin(a))


def _light_dir(rL, rA, rB, ref_masks):
    """样片「环境光色」：景物亮部（top 15%）色度的方向 → 单位向量 + 幅度参考。"""
    sel = np.zeros(rL.shape, bool)
    for key in ("rock", "sky", "grass", "ground", "tree", "building"):
        gi = E.GI[key]
        m = ref_masks.get(gi)
        if m is not None:
            sel |= m > 0.5
    n = int(sel.sum())
    if n < 500:
        sel = np.ones(rL.shape, bool)
        n = sel.size
    th = np.percentile(rL[sel], 85)
    top = sel & (rL >= th)
    ma = float(np.median(rA[top])); mb = float(np.median(rB[top]))
    norm = math.hypot(ma, mb)
    if norm < 1e-4:
        return 0.0, 0.0, (ma, mb)
    return ma / norm, mb / norm, (ma, mb)


def _build_sky_atmosphere(guest_masks, ref_small, ref_masks, log=None):
    """从样片学「天空离山脊越近越暖、越远越蓝」的大气渐变（通用规则，不绑死某张图）。

    delta = 样片近山脊天空中位 RGB − 整体天空中位 RGB；
    prox  = 客片每个工作尺寸像素到山脊的距离衰减（0~1，离山脊越近越大）。
    远离山脊 delta→0，靠山脊 delta 最大；只在 sky 权重内施加。
    """
    si, ri = E.GI.get("sky"), E.GI.get("rock")
    if si is None or ri is None or si not in ref_masks or ri not in ref_masks:
        return None
    sky = ref_masks[si] > 0.5
    rock = ref_masks[ri] > 0.5
    if int(sky.sum()) < 500 or int(rock.sum()) < 500:
        return None
    short_ref = min(sky.shape)
    near = E.dilate(rock.astype(np.float32), max(3, int(round(0.07 * short_ref)))) > 0.5
    sel_near = sky & near
    if int(sel_near.sum()) < 300:
        return None
    rgb = E.to_float(ref_small)
    glob = np.median(rgb[sky], axis=0)
    near_med = np.median(rgb[sel_near], axis=0)
    delta = np.clip(near_med - glob, -0.18, 0.18).astype(np.float32)
    if float(np.max(np.abs(delta))) < 0.015:
        return None

    # 客片距离图：工作尺寸上算一次，避免全分辨率多次大膨胀。
    grock = guest_masks.get(ri)
    if grock is None or int((grock > 0.5).sum()) < 500:
        return None
    H, W = grock.shape
    short = min(H, W)
    k = short / 1280.0
    radii = [0, 6, 15, 36, 80, 160]
    centers = [3, 10, 25, 58, 120, 320]
    dist = np.full((H, W), 640.0 * k, np.float32)
    rock01 = (grock > 0.5).astype(np.float32)
    for rr, c in zip(radii, centers):
        r = int(round(rr * k))
        cov = E.dilate(rock01, r) > 0.5 if r > 0 else rock01 > 0.5
        dist = np.where(cov & (dist > c * k), c * k, dist)
    prox = np.exp(-dist / max(1.0, 0.12 * short)).astype(np.float32)
    prox = E.gaussian_blur(prox, max(2.0, 0.008 * short))
    prox = np.clip(prox, 0.0, 1.0).astype(np.float32)
    if log:
        log("  样片天空大气渐变：近山脊 RGB 偏移 (%+.0f,%+.0f,%+.0f)/255" % tuple(np.round(delta * 255)))
    return {"delta": delta, "prox": prox}


def build_style(guest_small, guest_masks, guest_stats, ref_small, ref_masks, ref_stats, log=print):
    """在工作尺寸上学习一套 B 风格模型。

    guest_small / ref_small：工作尺寸图（≤WORK_SIZE）
    masks：complete_masks 的输出（dict gi → float mask）
    stats：region_stats 的输出（列表）
    """
    t0 = time.time()
    gL, gA, gB = _oklab_image(guest_small)
    rL, rA, rB = _oklab_image(ref_small)
    dir_a, dir_b, raw_light = _light_dir(rL, rA, rB, ref_masks)
    ref_px = rL.size
    ref_map = {s["gi"]: s for s in ref_stats}
    style = {"mats": {}, "light": {"dir_a": dir_a, "dir_b": dir_b, "raw_a": raw_light[0], "raw_b": raw_light[1]},
             "size": guest_small.size, "notes": []}
    atm = _build_sky_atmosphere(guest_masks, ref_small, ref_masks, log)
    if atm is not None:
        style["sky_atmosphere"] = atm
    notes = style["notes"]

    for s in guest_stats:
        gi = s["gi"]
        key = E.GROUPS[gi][1]
        m = guest_masks.get(gi)
        if m is None:
            continue
        gsel = m > 0.5
        ng = int(gsel.sum())
        if ng < max(120, 0.001 * gL.size):
            continue
        Ls, As, Bs = gL[gsel], gA[gsel], gB[gsel]
        rs = ref_map.get(gi)
        rsel = None
        if rs is not None and gi in ref_masks:
            rsel = ref_masks[gi] > 0.5
        trusted = False
        why = "样片没有这一类"
        is_person = key in E.SOFT_KEYS
        if rsel is not None:
            nr = int(rsel.sum())
            if is_person:
                # 人物材质（皮肤/头发/衣物）：面积 ≥0.1% 或 像素 ≥800 就采信（远景人像）
                area = float(rs.get("area", 0.0))
                px = int(rs.get("px", nr) or nr)
                if area < E.REF_SOFT_MIN_AREA and px < E.REF_SOFT_MIN_PX:
                    why = "样片里只占 %.2f%% 且仅 %d 像素（人物材质门槛 0.1%% 或 800px）" % (
                        area * 100, px)
                elif E.ref_reject_reason(rs, gi) is not None:
                    why = E.ref_reject_reason(rs, gi)
                elif E.shadow_target_guard(s, rs, gi) is not None:
                    why = E.shadow_target_guard(s, rs, gi)
                else:
                    trusted = True
            elif nr < max(300, 0.005 * ref_px):
                why = "样片里只占 %.2f%%（样本太少）" % (100.0 * nr / ref_px)
            elif rs.get("area", 0) < E.REF_SCENE_MIN_AREA:
                why = "样片里只占 %.1f%% 画面（<%.0f%%）" % (
                    100 * rs.get("area", 0), E.REF_SCENE_MIN_AREA * 100)
            elif E.ref_reject_reason(rs, gi) is not None:
                why = E.ref_reject_reason(rs, gi)
            elif E.shadow_target_guard(s, rs, gi) is not None:
                why = E.shadow_target_guard(s, rs, gi)
            else:
                trusted = True

        if trusted:
            Lr, Ar, Br = rL[rsel], rA[rsel], rB[rsel]
            hard = key in SCENE_HARD
            knee, slope = SCENE_HI_KNEE, SCENE_HI_SLOPE
            lm = None
            if key == "rock":
                # 样片山体的「雪」（高亮 + 低彩）不是岩石目标：排除后再学曲线。
                Cr = np.sqrt(Ar * Ar + Br * Br)
                snow = (Lr > ROCK_SNOW_L) & (Cr < ROCK_SNOW_C)
                n_snow = int(snow.sum())
                if n_snow >= 200 and n_snow < 0.45 * Lr.size:
                    keep = ~snow
                    Lr, Ar, Br = Lr[keep], Ar[keep], Br[keep]
                knee, slope = ROCK_HI_KNEE, ROCK_HI_SLOPE
                lx, ly, lm = _build_tone_curve(Ls, Lr)
            else:
                lx, ly = _build_l_curve(
                    Ls, Lr,
                    shadow_cap=SCENE_SHADOW_CAP if hard else None,
                    hi_knee=knee if hard else None,
                    hi_slope=slope)
            K, cga, cgb, cra, crb, sa, sb = _build_chroma_curve(
                Ls, As, Bs, Lr, Ar, Br,
                scale_lo=0.85 if hard else 0.75, scale_hi=1.20 if hard else 1.35)
            style["mats"][gi] = {
                "name": E.GROUPS[gi][0], "key": key, "mode": "match",
                "Lx": lx, "Ly": ly, "K": K,
                "cga": cga, "cgb": cgb, "cra": cra, "crb": crb, "sa": sa, "sb": sb,
                "Lmed": float(np.median(Ls)),
                "ref_zone": float(rs["zone"]),          # 样片该材质的落区（复测/表格的「目标」）
                "ref_area": float(rs.get("area", 0)), "src": "样片 %s（%.1f 区）" % (E.GROUPS[gi][0], rs["zone"]),
            }
            if lm is not None:
                style["mats"][gi]["Lm"] = lm
            if hard:
                upd = {"hi_knee": knee, "hi_slope": slope, "res_gain": 0.80}
                if key == "rock":
                    # 山体：暗部也按样片岩石的暗部去染（不再渐隐回原图蓝灰），
                    # 靠曲线本身从冷暗过渡到暖金，避免阴影边缘出现描边/色块。
                    upd["color_lock"] = True
                else:
                    upd["shadow_cap"] = SCENE_SHADOW_CAP
                    upd["shade_damp"] = True
                style["mats"][gi].update(upd)
            notes.append("%-5s 对样片 %-5s：亮度曲线中位 %+.2f 挡（限斜率 0.65~1.45），色度曲线 + 色散 ×%.2f/×%.2f"
                         % (E.GROUPS[gi][0], E.GROUPS[gi][0],
                            math.log2(max(1e-6, _pl_eval(np.array([float(np.median(Ls))]), lx, ly)[0] / float(np.median(Ls))) ** 3),
                            sa, sb))
            continue

        if key in NEUTRAL_RULES and key in E.SOFT_KEYS:
            r = NEUTRAL_RULES[key]
            style["mats"][gi] = {"name": E.GROUPS[gi][0], "key": key, "mode": "neutral",
                                 "cf": r["cf"], "dL": r["dL"], "src": "语义补全：去色偏（%s）" % why}
            notes.append("%-5s 样片不可信（%s）→ 去色偏 ×%.2f，亮度 %+0.3f" % (E.GROUPS[gi][0], why, r["cf"], r["dL"]))
        elif key in LIGHT_RULES:
            r = LIGHT_RULES[key]
            da = dir_a * r["mag"]; db = dir_b * r["mag"]
            it = {"name": E.GROUPS[gi][0], "key": key, "mode": "relight",
                  "dL": r["dL"], "spread": r["spread"], "dA": da, "dB": db,
                  "Lmed": float(np.median(Ls)),
                  "src": "语义补全：环境光反射（%s）" % why}
            if r.get("hi_knee") is not None:
                it["hi_knee"] = r["hi_knee"]; it["hi_slope"] = r.get("hi_slope", 0.5)
            style["mats"][gi] = it
            notes.append("%-5s 样片不可信（%s）→ 按环境光反射补全：亮度 %+0.2f、色度 (%+.3f,%+.3f)"
                         % (E.GROUPS[gi][0], why, r["dL"], da, db))
        else:
            style["mats"][gi] = {"name": E.GROUPS[gi][0], "key": key, "mode": "none", "src": "无对应"}
            notes.append("%-5s 无对应（%s）→ 保持原样" % (E.GROUPS[gi][0], why))

    style["build_s"] = time.time() - t0
    return style


# ----------------------------------------------------------------------
# 逐像素映射
# ----------------------------------------------------------------------
def _map_pixels(L, A, B, p, s):
    mode = p["mode"]
    if mode == "none" or s <= 1e-4:
        return L, A, B
    if mode == "neutral":
        cf = float(p["cf"]); dl = float(p["dL"])
        L2 = L + dl * s
        A2 = A * (1.0 + s * (cf - 1.0))
        B2 = B * (1.0 + s * (cf - 1.0))
        return np.clip(L2, 0.0, L_MAX), A2, B2

    if mode == "relight":
        dl = float(p["dL"]); g = float(p["spread"]); da = float(p["dA"]); db = float(p["dB"])
        Lm = float(p["Lmed"])
        L2 = Lm + (L - Lm) * (1.0 + g) + dl
        # 挡数限制（相对原亮度）
        L2 = np.minimum(np.maximum(L2, L * 2 ** (-STOP_LIMIT / 3.0)), L * 2 ** (STOP_LIMIT / 3.0))
        kn = p.get("hi_knee")
        if kn is not None:
            L2 = np.where(L2 > kn, kn + (L2 - kn) * float(p.get("hi_slope", 0.5)), L2)
        L2 = np.clip(L2, 0.0, L_MAX)
        L2 = L + s * (L2 - L)
        A2 = A + s * da
        B2 = B + s * db
        return L2, A2, B2

    # mode == "match"
    if p.get("Lm") is not None:
        Lmap = _tone_eval(L, p["Lx"], p["Ly"], p["Lm"])
    else:
        Lmap = _pl_eval(L, p["Lx"], p["Ly"])
    Lmap = np.minimum(np.maximum(Lmap, L * 2 ** (-STOP_LIMIT / 3.0)), L * 2 ** (STOP_LIMIT / 3.0))
    Lmed = p.get("Lmed")
    if Lmed is not None:
        cap = p.get("shadow_cap")
        if cap is not None:
            Lmap = np.where(L < Lmed, np.minimum(Lmap, L + np.float32(cap)), Lmap)
        kn = p.get("hi_knee")
        if kn is not None:
            Lmap = np.where(Lmap > kn, kn + (Lmap - kn) * np.float32(p.get("hi_slope", 0.5)), Lmap)
    Lmap = np.clip(Lmap, 0.0, L_MAX)
    K = p["K"]
    cga = _pl_eval(L, K, p["cga"]); cgb = _pl_eval(L, K, p["cgb"])
    cra = _pl_eval(Lmap, K, p["cra"]); crb = _pl_eval(Lmap, K, p["crb"])
    rg = float(p.get("res_gain", 1.0))
    A2 = cra + (p["sa"] * rg) * (A - cga)
    B2 = crb + (p["sb"] * rg) * (B - cgb)
    # 暗部色度位移渐入（避免把暗部噪点/色块放大成霓虹）
    # color_lock：山体整段按曲线映射到样片岩石的冷暗→暖金，暗部不折回原图色，
    # 过渡只服从亮度，所以不会在阴影边缘出现一圈突兀的色带。
    att = _smoothstep(L, 0.04, 0.16) if p.get("color_lock") else _smoothstep(L, 0.10, 0.40)
    if Lmed is not None and p.get("shade_damp"):
        # 山体暗部是「背光面」不是「金色石头」：越暗越保留原本的冷灰，亮点才染金
        att = att * _smoothstep(L, Lmed * 0.80, Lmed * 1.05)
    # 白色织物（婚纱/白衬衫）高光防染黄：样片若是日照金山这类暖调，白纱的亮部
    # 会被整片推黄（Δb 偏高、发闷发黄）。原图越亮越接近中性白，越衰减色度偏移，
    # 只保留提亮，让高光维持干净通透的白纱质感。
    if p.get("key") == "light_cloth":
        Ch = np.hypot(A, B)
        white_guard = 1.0 - 0.72 * _smoothstep(L, 0.62, 0.82) * (1.0 - _smoothstep(Ch, 0.025, 0.06))
        att = att * white_guard
    A2 = A + att * (A2 - A)
    B2 = B + att * (B2 - B)
    # 色度位移限幅
    da = A2 - A; db = B2 - B
    n = np.sqrt(da * da + db * db)
    k = np.where(n > MAX_CHROMA_B, MAX_CHROMA_B / np.maximum(n, 1e-6), 1.0).astype(np.float32)
    A2 = A + da * k; B2 = B + db * k
    # 强度：s<1 线性收向原图；s>1 沿同一方向外推（旧代码只在 s<1 时混合，match 材质 >100% 完全无效）
    if abs(s - 1.0) > 1e-6:
        Lmap = L + s * (Lmap - L)
        A2 = A + s * (A2 - A)
        B2 = B + s * (B2 - B)
    return Lmap.astype(np.float32), A2.astype(np.float32), B2.astype(np.float32)


def _to_rgb(L, A, B):
    """OKLab → 0..1 sRGB，越界像素按色度向中性收缩（保亮度、保色相）。"""
    L = np.clip(L, 0.0, L_MAX)
    rgb = E.oklab_to_rgb_lin(L, A, B)
    bad = (rgb.min(-1) < 0.0) | (rgb.max(-1) > 1.0)
    if bool(bad.any()):
        iy, ix = np.nonzero(bad)
        Ls, As, Bs = L[iy, ix], A[iy, ix], B[iy, ix]
        lo = np.zeros(Ls.shape, np.float32); hi = np.ones(Ls.shape, np.float32)
        for _ in range(9):
            mid = (lo + hi) * 0.5
            r = E.oklab_to_rgb_lin(Ls, As * mid, Bs * mid)
            ok = (r.min(-1) >= 0.0) & (r.max(-1) <= 1.0)
            lo = np.where(ok, mid, lo); hi = np.where(ok, hi, mid)
        rgb[iy, ix] = E.oklab_to_rgb_lin(Ls, As * lo, Bs * lo)
    return np.clip(rgb, 0.0, 1.0)


# ----------------------------------------------------------------------
# PyTorch CUDA 加速路径（OKLab 转换、曲线查表、色度限幅/色域压缩全部上 GPU）
# 没有 torch / 显卡 / 显存不足 / 任何异常 → 自动回退下方 NumPy CPU 分块路径。
# 可用环境变量 ZONE_B_GPU=0 强制关闭（用于 CPU/GPU 逐像素对照或排障）。
# ----------------------------------------------------------------------
_GPU_CACHE = {}
_K_LO = float(2 ** (-STOP_LIMIT / 3.0))
_K_HI = float(2 ** (STOP_LIMIT / 3.0))


def _cuda_torch():
    """可用的 CUDA torch 模块；不可用返回 None（走 CPU 路径）。"""
    if "T" in _GPU_CACHE:
        return _GPU_CACHE["T"]
    T = None
    if os.environ.get("ZONE_B_GPU", "1") != "0":
        try:
            import torch
            if torch.cuda.is_available():
                T = torch
        except Exception:
            T = None
    _GPU_CACHE["T"] = T
    return T


def _t_smoothstep(T, x, a, b):
    t = ((x - a) / (b - a)).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _t_srgb_to_lin(T, x):
    return T.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _t_lin_to_srgb(T, a):
    a = a.clamp(min=0.0)
    return T.where(a <= 0.0031308, a * 12.92, 1.055 * T.pow(a, 1.0 / 2.4) - 0.055)


def _t_rgb_lin_to_oklab(T, rgb):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    # 部分 torch 发行版没有 torch.cbrt；线性 sRGB 经矩阵后已 clamp≥0，直接用 1/3 次幂
    one_third = 1.0 / 3.0
    l = T.clamp(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b, min=0.0).pow(one_third)
    m = T.clamp(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b, min=0.0).pow(one_third)
    s = T.clamp(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b, min=0.0).pow(one_third)
    L = 0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s
    A = 1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s
    B = 0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s
    return L, A, B


def _t_oklab_to_rgb_lin(T, L, A, B):
    l = (L + 0.3963377774 * A + 0.2158037573 * B) ** 3
    m = (L - 0.1055613458 * A - 0.0638541728 * B) ** 3
    s = (L - 0.0894841775 * A - 1.2914855480 * B) ** 3
    r = 4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    b = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    return T.stack([r, g, b], dim=-1)


def _t_pl_eval(T, x, xp, yp):
    """分段线性求值（与 _pl_eval 相同的边界外推），xp/yp 为 GPU 1D 张量。"""
    n = xp.numel()
    if n == 1:
        return T.full_like(x, float(yp[0]))
    idx = (T.bucketize(x, xp, right=True) - 1).clamp(0, n - 2)
    x0, x1 = xp[idx], xp[idx + 1]
    y0, y1 = yp[idx], yp[idx + 1]
    slope = (y1 - y0) / T.clamp(x1 - x0, min=1e-6)
    return y0 + slope * (x - x0)


def _t_tone_eval(T, x, xp, yp, mp):
    """PCHIP 曲线求值（与 _tone_eval 相同），xp/yp/mp 为 GPU 1D 张量。"""
    idx = (T.bucketize(x, xp, right=True) - 1).clamp(0, xp.numel() - 2)
    h = xp[idx + 1] - xp[idx]
    t = ((x - xp[idx]) / T.clamp(h, min=1e-9)).clamp(0.0, 1.0)
    t2 = t * t
    t3 = t2 * t
    out = ((2 * t3 - 3 * t2 + 1) * yp[idx] + (t3 - 2 * t2 + t) * h * mp[idx]
           + (-2 * t3 + 3 * t2) * yp[idx + 1] + (t3 - t2) * h * mp[idx + 1])
    out = T.where(x < xp[0], yp[0] + mp[0] * (x - xp[0]), out)
    out = T.where(x > xp[-1], yp[-1] + mp[-1] * (x - xp[-1]), out)
    return out


def _t_gpu_params(T, p, dev):
    """把一份材质风格参数量化成 GPU 张量/标量（每个材质只做一次）。"""
    mode = p["mode"]
    d = {"mode": mode}
    if mode == "neutral":
        d.update(cf=float(p["cf"]), dL=float(p["dL"]))
    elif mode == "relight":
        d.update(dL=float(p["dL"]), spread=float(p["spread"]), dA=float(p["dA"]), dB=float(p["dB"]),
                 Lmed=float(p["Lmed"]),
                 hi_knee=(float(p["hi_knee"]) if p.get("hi_knee") is not None else None),
                 hi_slope=float(p.get("hi_slope", 0.5)))
    else:  # match
        as_t = lambda v: T.as_tensor(np.asarray(v, dtype=np.float32), device=dev)
        d["Lx"] = as_t(p["Lx"]); d["Ly"] = as_t(p["Ly"])
        d["Lm"] = as_t(p["Lm"]) if p.get("Lm") is not None else None
        for name in ("K", "cga", "cgb", "cra", "crb"):
            d[name] = as_t(p[name])
        d["sa"] = float(p["sa"]); d["sb"] = float(p["sb"])
        d["shadow_cap"] = float(p["shadow_cap"]) if p.get("shadow_cap") is not None else None
        d["hi_knee"] = float(p["hi_knee"]) if p.get("hi_knee") is not None else None
        d["hi_slope"] = float(p.get("hi_slope", 0.5))
        d["Lmed"] = float(p["Lmed"]) if p.get("Lmed") is not None else None
        d["res_gain"] = float(p.get("res_gain", 1.0))
        d["color_lock"] = bool(p.get("color_lock"))
        d["shade_damp"] = bool(p.get("shade_damp"))
        d["light_guard"] = (p.get("key") == "light_cloth")
    return d


def _t_map_pixels(T, L, A, B, pp, s):
    """_map_pixels 的 GPU 等价实现（逐分支一致，含 white_guard 防染黄）。"""
    mode = pp["mode"]
    if mode == "none" or s <= 1e-4:
        return L, A, B
    if mode == "neutral":
        cf = pp["cf"]; dl = pp["dL"]
        L2 = L + dl * s
        A2 = A * (1.0 + s * (cf - 1.0))
        B2 = B * (1.0 + s * (cf - 1.0))
        return L2.clamp(0.0, L_MAX), A2, B2
    if mode == "relight":
        dl = pp["dL"]; g = pp["spread"]; da = pp["dA"]; db = pp["dB"]
        Lm = pp["Lmed"]
        L2 = Lm + (L - Lm) * (1.0 + g) + dl
        L2 = T.minimum(T.maximum(L2, L * _K_LO), L * _K_HI)
        kn = pp["hi_knee"]
        if kn is not None:
            L2 = T.where(L2 > kn, kn + (L2 - kn) * pp["hi_slope"], L2)
        L2 = L2.clamp(0.0, L_MAX)
        L2 = L + s * (L2 - L)
        A2 = A + s * da
        B2 = B + s * db
        return L2, A2, B2
    # mode == "match"
    if pp["Lm"] is not None:
        Lmap = _t_tone_eval(T, L, pp["Lx"], pp["Ly"], pp["Lm"])
    else:
        Lmap = _t_pl_eval(T, L, pp["Lx"], pp["Ly"])
    Lmap = T.minimum(T.maximum(Lmap, L * _K_LO), L * _K_HI)
    Lmed = pp["Lmed"]
    if Lmed is not None:
        cap = pp["shadow_cap"]
        if cap is not None:
            Lmap = T.where(L < Lmed, T.minimum(Lmap, L + cap), Lmap)
        kn = pp["hi_knee"]
        if kn is not None:
            Lmap = T.where(Lmap > kn, kn + (Lmap - kn) * pp["hi_slope"], Lmap)
    Lmap = Lmap.clamp(0.0, L_MAX)
    K = pp["K"]
    cga = _t_pl_eval(T, L, K, pp["cga"])
    cgb = _t_pl_eval(T, L, K, pp["cgb"])
    cra = _t_pl_eval(T, Lmap, K, pp["cra"])
    crb = _t_pl_eval(T, Lmap, K, pp["crb"])
    rg = pp["res_gain"]
    A2 = cra + (pp["sa"] * rg) * (A - cga)
    B2 = crb + (pp["sb"] * rg) * (B - cgb)
    att = _t_smoothstep(T, L, 0.04, 0.16) if pp["color_lock"] else _t_smoothstep(T, L, 0.10, 0.40)
    if Lmed is not None and pp["shade_damp"]:
        att = att * _t_smoothstep(T, L, Lmed * 0.80, Lmed * 1.05)
    if pp["light_guard"]:
        Ch = T.sqrt(A * A + B * B)
        white_guard = 1.0 - 0.72 * _t_smoothstep(T, L, 0.62, 0.82) * (1.0 - _t_smoothstep(T, Ch, 0.025, 0.06))
        att = att * white_guard
    A2 = A + att * (A2 - A)
    B2 = B + att * (B2 - B)
    da = A2 - A; db = B2 - B
    n = T.sqrt(da * da + db * db)
    k = T.where(n > MAX_CHROMA_B, MAX_CHROMA_B / T.clamp(n, min=1e-6), T.ones_like(n))
    A2 = A + da * k
    B2 = B + db * k
    if abs(s - 1.0) > 1e-6:
        Lmap = L + s * (Lmap - L)
        A2 = A + s * (A2 - A)
        B2 = B + s * (B2 - B)
    return Lmap, A2, B2


def _t_to_rgb(T, L, A, B):
    """OKLab → 0..1 sRGB，越界像素按色度向中性收缩（与 _to_rgb 相同，9 步二分）。"""
    L = L.clamp(0.0, L_MAX)
    rgb = _t_oklab_to_rgb_lin(T, L, A, B)
    bad = (rgb.amin(dim=-1) < 0.0) | (rgb.amax(dim=-1) > 1.0)
    if bool(bad.any()):
        idx = bad.nonzero(as_tuple=False)
        iy, ix = idx[:, 0], idx[:, 1]
        Ls, As, Bs = L[iy, ix], A[iy, ix], B[iy, ix]
        lo = T.zeros_like(Ls); hi = T.ones_like(Ls)
        for _ in range(9):
            mid = (lo + hi) * 0.5
            r = _t_oklab_to_rgb_lin(T, Ls, As * mid, Bs * mid)
            ok = (r.amin(dim=-1) >= 0.0) & (r.amax(dim=-1) <= 1.0)
            lo = T.where(ok, mid, lo)
            hi = T.where(ok, hi, mid)
        rgb[iy, ix] = _t_oklab_to_rgb_lin(T, Ls, As * lo, Bs * lo)
    return rgb.clamp(0.0, 1.0)


def _apply_style_cuda(T, src, out, W, H, s, active, log=None, rock_gi=None, sky_mu=None):
    """GPU 分块管线：每块 2048×2048，OKLab 转换→逐材质查表→归一/合成→色域压缩→sRGB。"""
    dev = T.device("cuda")
    tile = int(os.environ.get("ZONE_B_GPU_TILE", "2048"))
    tile = max(256, tile)
    gpp = [(gi, p, _t_gpu_params(T, p, dev), mu) for gi, p, mu in active]
    sky_t = T.as_tensor(np.ascontiguousarray(sky_mu), device=dev).float() if sky_mu is not None else None
    for y0 in range(0, H, tile):
        y1 = min(H, y0 + tile)
        for x0 in range(0, W, tile):
            x1 = min(W, x0 + tile)
            sub = src[y0:y1, x0:x1]
            x = T.from_numpy(np.array(sub, dtype=np.uint8, copy=True)).to(dev, non_blocking=True).float()
            L, A, B = _t_rgb_lin_to_oklab(T, _t_srgb_to_lin(T, x / 255.0))
            h, w = L.shape
            Ln = T.zeros((h, w), dtype=T.float32, device=dev)
            An = T.zeros((h, w), dtype=T.float32, device=dev)
            Bn = T.zeros((h, w), dtype=T.float32, device=dev)
            cov = T.zeros((h, w), dtype=T.float32, device=dev)
            touched = False
            for gi, p, pp, mu in gpp:
                mu_t = mu[y0:y1, x0:x1]
                if mu_t.size == 0 or int(mu_t.max()) < 6:   # 等价 wk.max() < 0.02（5/255）
                    continue
                m = T.from_numpy(np.array(mu_t, dtype=np.uint8, copy=True)).to(dev, non_blocking=True).float()
                wk = m / 255.0
                sel = wk > 0.02
                if not bool(sel.any()):
                    continue
                L2, A2, B2 = _t_map_pixels(T, L[sel], A[sel], B[sel], pp, s)
                if gi == rock_gi and sky_t is not None:
                    # 山脊软边同时落在天空/山体里：山体的暖色位移减半，避免橙色光晕；
                    # 不动亮度、不收窄掩膜，所以不会出现硬边或白边。
                    # （必须在 GPU 上算：旧代码把 cuda 张量交给 numpy 版函数，必抛 TypeError → 整条 CUDA 路径回退 CPU）
                    sw = (sky_t[y0:y1, x0:x1][sel] / 255.0).clamp(0.0, 1.0)
                    f = 1.0 - 0.5 * sw
                    A2 = A[sel] + f * (A2 - A[sel])
                    B2 = B[sel] + f * (B2 - B[sel])
                ws = wk[sel]
                Ln[sel] = Ln[sel] + ws * L2
                An[sel] = An[sel] + ws * A2
                Bn[sel] = Bn[sel] + ws * B2
                cov[sel] = cov[sel] + ws
                touched = True
            if not touched:
                out[y0:y1, x0:x1] = sub
                continue
            cov_c = cov.clamp(0.0, 1.0)
            den = T.maximum(cov, T.ones_like(cov))
            rest = (1.0 - cov_c) / den
            L3 = Ln / den + rest * L
            A3 = An / den + rest * A
            B3 = Bn / den + rest * B
            rgb = _t_to_rgb(T, L3, A3, B3)
            srgb = _t_lin_to_srgb(T, rgb)
            u8 = (srgb * 255.0 + 0.5).clamp(0.0, 255.0).to(T.uint8)
            out[y0:y1, x0:x1] = u8.cpu().numpy()
            if log and os.environ.get("ZONE_B_GPU_VERBOSE") == "1":
                log("    CUDA 块 %d×%d @ (%d,%d) 完成" % (y1 - y0, x1 - x0, x0, y0))
    return out


# ----------------------------------------------------------------------
# 应用：全分辨率，分块
# ----------------------------------------------------------------------
def _guided_upsample_mask(m, W, H, guide_lstar, r=None, eps=1e-3):
    """Fast Guided Filter 上采样：在工作分辨率求线性系数 (a,b)，再用全分辨率原图亮度引导。

    相当于把低分辨率软掩膜"吸附"到原图的物理边缘（婚纱薄纱、发丝、山脊线、水岸线），
    输出 0..255 uint8，直接当 B 引擎的权重图；内存按 1 张掩膜计。
    """
    h, w = m.shape
    if r is None:
        # 缩小窗口，减少边缘被大范围平均造成的软边；高分辨率模型提供主体定位，
        # 原图 L* 只负责把已有轮廓贴回局部明暗边界。
        r = max(3, int(round(0.006 * min(h, w))))
    I_full = np.asarray(guide_lstar / 100.0, np.float32)
    I = np.asarray(Image.fromarray(np.ascontiguousarray(I_full, np.float32), mode="F")
                   .resize((w, h), Image.BILINEAR), np.float32)
    p = np.ascontiguousarray(m, np.float32)
    mI = E.box_filter(I, r); mp = E.box_filter(p, r)
    cIp = E.box_filter(I * p, r) - mI * mp
    vI = E.box_filter(I * I, r) - mI * mI
    a = cIp / (vI + eps)
    b = mp - a * mI
    ma = E.box_filter(a, r); mb = E.box_filter(b, r)
    A = np.asarray(Image.fromarray(np.ascontiguousarray(ma, np.float32), mode="F")
                   .resize((W, H), Image.BILINEAR), np.float32)
    B = np.asarray(Image.fromarray(np.ascontiguousarray(mb, np.float32), mode="F")
                   .resize((W, H), Image.BILINEAR), np.float32)
    out = np.empty((H, W), np.uint8)
    for y0 in range(0, H, 1024):
        y1 = min(H, y0 + 1024)
        v = A[y0:y1] * I_full[y0:y1] + B[y0:y1]
        out[y0:y1] = np.clip(v * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return out


def _upscale_mask(m, W, H, guide=None):
    """工作尺寸软权重 → 全分辨率 uint8（1/255 精度，省内存：8K 每类 50MB）。

    有原图亮度引导时用 Fast Guided Filter 吸附真实边缘；图太大/失败则退回双线性。
    """
    h, w = m.shape[:2]
    if (w, h) == (W, H):
        return np.clip(m * 255.0 + 0.5, 0, 255).astype(np.uint8)
    if guide is not None:
        try:
            return _guided_upsample_mask(m, W, H, guide)
        except Exception:
            pass
    mm = Image.fromarray(np.ascontiguousarray(m, dtype=np.float32), mode="F").resize((W, H), Image.BILINEAR)
    return np.clip(np.asarray(mm, dtype=np.float32) * 255.0 + 0.5, 0, 255).astype(np.uint8)


def _rock_overlap_chroma_factor(sky_w):
    """天空/山体软边重叠时，山体暖色位移最多减半：天空侧不染橙，山体本体不受影响。"""
    return (1.0 - 0.5 * np.clip(np.asarray(sky_w, np.float32), 0.0, 1.0)).astype(np.float32)


def _sharpen_scene_masks(mu8, power=None, strip=512):
    """场景类权重（0..255 uint8）互斥轻锐化：w' = w^p / Σw^p · clip(Σw, 0, 1)（分条带算，省内存）。

    complete_masks 的场景掩膜是互斥分区 + 羽化，跨边界 Σw≡1；轻锐化后：
      · 只收掉互斥分区残余的「两类颜色各占一半」混色带（旧版 p16 把过渡压到 2~4px，
        在虚焦/大气透视的山脊上变成一条硬断层；p2 保留约 20~25px 的原图软边，
        公共图实测无蓝灰/粉色晕带）；
      · 轮廓仍落在 w=0.5 处（两类权重相等 = 真实分界），不会把山体染进天空或反过来；
      · 人物软材质（alpha 软边）保持原样，不做锐化。
    返回新 dict（不修改入参）。
    """
    power = float(SCENE_EDGE_POWER if power is None else power)
    scene = [gi for gi in mu8 if E.GROUPS[gi][1] not in E.SOFT_KEYS]
    if not scene:
        return mu8
    out = dict(mu8)
    H, W = mu8[scene[0]].shape[:2]
    dst = {gi: np.empty((H, W), np.uint8) for gi in scene}
    for y0 in range(0, H, strip):
        y1 = min(H, y0 + strip)
        den = np.zeros((y1 - y0, W), np.float32)
        ssum = np.zeros((y1 - y0, W), np.float32)
        ws = {}
        for gi in scene:
            w = mu8[gi][y0:y1].astype(np.float32) / 255.0
            ws[gi] = w
            ssum += w
            den += w ** power
        cov = np.clip(ssum, 0.0, 1.0)
        for gi in scene:
            w = ws[gi]
            q = np.where(den > 1e-8, (w ** power) / np.maximum(den, 1e-8), 0.0) * cov
            dst[gi][y0:y1] = np.clip(q * 255.0 + 0.5, 0, 255).astype(np.uint8)
    out.update(dst)
    return out


def _blend_scene_edges_to_original(src, out, use, strength, block=512):
    """场景交界（天空/山体/水面/草地…）把追色结果按重叠权重混回原图色。

    只动两类场景权重都 >0.02 的过渡带：overlap = 2·min(w1,w2)，两类各 0.5 时 overlap=1，
    混回比例 = SCENE_EDGE_KEEP_ORIGINAL × overlap × min(strength,1)。远离边界 overlap=0，完全不动。
    人物软材质（alpha）不参与；CPU/CUDA 共用这套后处理，实时预览也走同一函数。
    """
    keep = float(SCENE_EDGE_KEEP_ORIGINAL) * min(1.0, max(0.0, float(strength)))
    if keep <= 1e-5 or not use:
        return
    scene = [m for gi, m in use.items()
             if isinstance(gi, int) and 0 <= gi < len(E.GROUPS) and E.GROUPS[gi][1] not in E.SOFT_KEYS]
    if len(scene) < 2:
        return
    H, W = out.shape[:2]
    for y0 in range(0, H, block):
        y1 = min(H, y0 + block)
        for x0 in range(0, W, block):
            x1 = min(W, x0 + block)
            top1 = np.zeros((y1 - y0, x1 - x0), np.float32)
            top2 = np.zeros_like(top1)
            for m in scene:
                w = m[y0:y1, x0:x1].astype(np.float32) / 255.0
                top2 = np.maximum(top2, np.minimum(top1, w))
                top1 = np.maximum(top1, w)
            ov = np.clip(2.0 * np.minimum(top1, top2), 0.0, 1.0)
            a = (keep * ov)[..., None]
            if float(a.max()) <= 1e-4:
                continue
            dst = out[y0:y1, x0:x1].astype(np.float32)
            srcb = src[y0:y1, x0:x1].astype(np.float32)
            out[y0:y1, x0:x1] = np.clip(dst * (1.0 - a) + srcb * a + 0.5, 0, 255).astype(np.uint8)


def _apply_sky_atmosphere(src, out, use, style, strength, block=512):
    """把样片「近山脊天空偏暖」的大气渐变按客片到山脊的距离施加到天空像素。

    只在 sky 权重内、按 exp(-dist/scale) 衰减；delta 来自样片学习，强度 0.5，
    不碰山体/人物。CPU/CUDA/live 共用这套后处理。
    """
    atm = style.get("sky_atmosphere")
    if not atm or strength <= 1e-4:
        return
    si = E.GI.get("sky")
    sky = use.get(si) if si is not None else None
    if sky is None:
        return
    H, W = out.shape[:2]
    prox_work = atm.get("prox")
    if prox_work is None or prox_work.shape[:2] == (0, 0):
        return
    if prox_work.shape[:2] != (H, W):
        img = Image.fromarray(np.ascontiguousarray(prox_work, np.float32), mode="F")
        prox = np.asarray(img.resize((W, H), Image.BILINEAR), np.float32)
    else:
        prox = prox_work
    delta = np.asarray(atm["delta"], np.float32) * 255.0 * float(SCENE_SKY_ATMOSPHERE_GAIN) * min(1.0, float(strength))
    for y0 in range(0, H, block):
        y1 = min(H, y0 + block)
        for x0 in range(0, W, block):
            x1 = min(W, x0 + block)
            a = (np.clip(sky[y0:y1, x0:x1].astype(np.float32) / 255.0, 0, 1)
                 * prox[y0:y1, x0:x1])[..., None]
            if float(a.max()) <= 1e-4:
                continue
            dst = out[y0:y1, x0:x1].astype(np.float32)
            out[y0:y1, x0:x1] = np.clip(dst + delta * a + 0.5, 0, 255).astype(np.uint8)


def _feather_sky_rock_edge(out, use, block=512):
    """天空/山脊交界带成片羽化：只对 sky 与 rock 权重重叠的像素做高斯混合。

    只动天空/山体交界（用户指出的山脊硬边），不碰人物软材质、水面、建筑等其他边缘。
    半径按短边 0.3% 自适应（45MP 约 16px，520px 实时预览约 1.6px），保持全尺寸与预览同口径。
    """
    si, ri = E.GI.get("sky"), E.GI.get("rock")
    if si is None or ri is None or si not in use or ri not in use:
        return
    H, W = out.shape[:2]
    sky = use[si]; rock = use[ri]
    if sky.shape[:2] != (H, W) or rock.shape[:2] != (H, W):
        return
    band = np.minimum(sky.astype(np.uint16), rock.astype(np.uint16))
    band = np.clip(band * 2, 0, 255).astype(np.uint8)
    if int(band.max()) < 4:
        return
    sigma = max(1.0, float(SCENE_RIDGE_FEATHER) * min(H, W))
    blur = np.asarray(Image.fromarray(out).filter(ImageFilter.GaussianBlur(radius=sigma)), np.uint8)
    for y0 in range(0, H, block):
        y1 = min(H, y0 + block)
        for x0 in range(0, W, block):
            x1 = min(W, x0 + block)
            b = band[y0:y1, x0:x1].astype(np.float32)[..., None] / 255.0
            if float(b.max()) <= 1e-4:
                continue
            dst = out[y0:y1, x0:x1].astype(np.float32)
            bl = blur[y0:y1, x0:x1].astype(np.float32)
            out[y0:y1, x0:x1] = np.clip(bl * b + dst * (1.0 - b) + 0.5, 0, 255).astype(np.uint8)


def apply_style_to(im, masks, style, strength=1.0, block=512, log=print, masks_u8=None):
    """把 B 风格模型应用到全尺寸原图 → PIL Image（与输入同尺寸）。

    masks_u8: 可选缓存（大图反复调强度时复用已放大的掩膜）
    """
    t0 = time.time()
    W, H = im.size
    if strength <= 1e-4:
        return im.copy(), (masks_u8 if masks_u8 is not None else {})
    src = np.asarray(im, dtype=np.uint8)
    out = np.empty_like(src)

    grow = masks_u8 if masks_u8 is not None else {}
    guide_full = None
    need_up = any(m.shape[:2] != (H, W) for m in masks.values()) if masks else False
    if need_up and W * H <= E.GUIDED_MAX_PIXELS:
        try:
            guide_full = E.luma_full(im)       # 全分辨率 L*，给引导滤波贴合真实边缘
        except Exception:
            guide_full = None
    for gi, p in style["mats"].items():
        if p["mode"] == "none" or gi in grow:
            continue
        m = masks.get(gi)
        if m is None:
            continue
        grow[gi] = _upscale_mask(m, W, H, guide_full)
    if guide_full is not None:
        del guide_full
    # 调用方传入的 masks_u8 已是全尺寸缓存/小图缓存（由本函数或 _prepare_live 锐化过），
    # 新上采样出来的掩膜在这里做一次场景边缘锐化。
    use = grow if masks_u8 is not None else _sharpen_scene_masks(grow)
    si, ri = E.GI.get("sky"), E.GI.get("rock")
    rock_gi = ri
    sky_mu = use.get(si) if si is not None else None
    active = [(gi, p, use[gi]) for gi, p in style["mats"].items() if p["mode"] != "none" and gi in use]
    t_mask = time.time() - t0
    if log:
        log("  B 引擎：放大 %d 张材质掩膜到 %d×%d（%.1fs）" % (len(grow), W, H, t_mask))

    s = float(strength)
    T = _cuda_torch()
    used_cuda = False
    if T is not None and active:
        try:
            t_map = time.time()
            _apply_style_cuda(T, src, out, W, H, s, active, log,
                              rock_gi=ri, sky_mu=sky_mu)
            used_cuda = True
            if log:
                log("  B 引擎：全图 %d×%d 映射完成（%.2fs，CUDA %s）" % (
                    W, H, time.time() - t0, T.cuda.get_device_name(0)))
        except Exception as e:
            out = np.empty_like(src)
            if log:
                log("  CUDA 加速不可用（%s：%s），自动回退 CPU 分块路径" % (type(e).__name__, e))
    for y0 in (range(0, H, block) if not used_cuda else []):
        y1 = min(H, y0 + block)
        for x0 in range(0, W, block):
            x1 = min(W, x0 + block)
            sub = src[y0:y1, x0:x1]
            lin = E.srgb_to_lin(sub.astype(np.float32) / 255.0)
            L, A, B = E.rgb_lin_to_oklab(lin)
            h, w = L.shape
            Ln = np.zeros((h, w), np.float32)
            An = np.zeros((h, w), np.float32)
            Bn = np.zeros((h, w), np.float32)
            cov = np.zeros((h, w), np.float32)
            touched = False
            for gi, p, mu in active:
                wk = mu[y0:y1, x0:x1].astype(np.float32) / 255.0
                if float(wk.max()) < 0.02:
                    continue
                sel = wk > 0.02
                if not sel.any():
                    continue
                L2, A2, B2 = _map_pixels(L[sel], A[sel], B[sel], p, s)
                if gi == rock_gi and sky_mu is not None:
                    f = _rock_overlap_chroma_factor(sky_mu[y0:y1, x0:x1][sel].astype(np.float32) / 255.0)
                    A2 = A[sel] + f * (A2 - A[sel])
                    B2 = B[sel] + f * (B2 - B[sel])
                ws = wk[sel]
                Ln[sel] += ws * L2; An[sel] += ws * A2; Bn[sel] += ws * B2
                cov[sel] += ws
                touched = True
            if not touched:
                out[y0:y1, x0:x1] = sub
                continue
            # 权重和 > 1（景物软掩膜在轮廓处会重叠，如山脊同时被 sky 和 rock 选中）时按权重归一，
            # 否则两个变换会相加 → 轮廓亮白边。
            cov_c = np.clip(cov, 0.0, 1.0)
            den = np.maximum(cov, 1.0)
            rest = (1.0 - cov_c) / den
            L3 = Ln / den + rest * L
            A3 = An / den + rest * A
            B3 = Bn / den + rest * B
            rgb = _to_rgb(L3, A3, B3)
            out[y0:y1, x0:x1] = np.clip(E.lin_to_srgb(rgb) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    # 场景交界回混原色：保住原图自身的虚焦/大气透视过渡，消掉「灰紫天空↔橙山」之间的暗线。
    # 与 CPU / CUDA / 实时预览同口径；只在两类场景权重都非零的重叠带生效，人物软材质不碰。
    _blend_scene_edges_to_original(src, out, use, s, block=block)
    _apply_sky_atmosphere(src, out, use, style, s, block=block)
    # 保留原图山脊的纹理。交界已在掩膜与原色回混阶段处理，
    # 对成片再做高斯模糊会把天空和山体的颜色跨边界扩散。
    if log:
        log("  B 引擎：全图 %d×%d 映射完成（%.1fs，含掩膜）" % (W, H, time.time() - t0))
    # 返回 use（已锐化）而不是 grow：调用方缓存它后再次出图才能保持同口径。
    return Image.fromarray(out), use


def preview_plan(guest_small, guest_masks, guest_stats, style, strength=1.0, log=None, manual=None):
    """在工作尺寸上预演一遍 → (plan, 预演后的统计)。给步骤②/③ 的表格与复测用。

    plan 口径（与 A 路线一致）：
      · target = **样片该材质的落区**（match 模式）；语义补全（neutral/relight）没有样片目标，
        此时 target 退回预计落点并标 semantic_fill=True；
      · need   = target − 客片当前落区（原始需求，用于判断是否超 ±2.5 挡）；
      · stops  = 预计落区 − 客片当前落区（B 引擎曲线实际会做的位移）；
      · pred   = 预演落区（工作尺寸），复测时和全尺寸实得对照。
    旧版 target=预演后落区 → 复测误差恒为 0（自证），已改。
    manual: 可选 {gi:{stops,da,db}} 手动微调层（在 B 引擎映射之后叠加）。"""
    res, _ = apply_style_to(guest_small, guest_masks, style, strength=strength, block=1024, log=log)
    if manual:
        res = E.apply_manual_to(res, guest_masks, manual, log=None)
    Y = E.luminance(E.srgb_to_lin(E.to_float(res)))
    after, _ = E.region_stats(Y, guest_masks, ab=E.image_ab(res))
    amap = {a["gi"]: a for a in after}
    gmap = {g["gi"]: g for g in guest_stats}
    plan = {}
    for gi, p in style["mats"].items():
        a = amap.get(gi); g = gmap.get(gi)
        if a is None or g is None or p["mode"] == "none":
            continue
        if gi not in guest_masks:
            continue
        pred = float(a["zone"]); gz = float(g["zone"])
        ref_zone = p.get("ref_zone")
        target = float(ref_zone) if ref_zone is not None else pred
        need = target - gz
        stops = pred - gz
        # 曲线限斜率/止挡后实际落点离目标还差很多时也算受限：表格和日志都要如实标出来，
        # 不能让「目标 5.1 区 → 实得 3.0 区」看起来像工具算错（B 引擎保层次，不强拉中位）。
        clipped = bool(ref_zone is not None and (abs(need) > E.MAX_STOPS or abs(pred - target) > 0.5))
        display_limited = bool(ref_zone is not None and target > E.MAX_DISPLAY_ZONE)
        plan[gi] = {
            "target": float(target), "need": float(need), "stops": float(stops),
            "pred": pred, "clipped": clipped, "display_limited": display_limited,
            "da": float(a.get("a", 0.0) - g.get("a", 0.0)), "db": float(a.get("b", 0.0) - g.get("b", 0.0)),
            "mode": p["mode"], "src": p.get("src", ""),
            "semantic_fill": ref_zone is None,
        }
    return plan, after
