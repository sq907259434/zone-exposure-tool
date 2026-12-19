# -*- coding: utf-8 -*-
"""engine_b 自检（合成数据，不加载任何模型，几秒跑完）"""
import os, sys
import numpy as np
from PIL import Image
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import engine as E
import engine_b as EB

ok_n, fail_n = 0, 0


def check(name, cond, detail=""):
    global ok_n, fail_n
    if cond:
        ok_n += 1
        print("  [PASS] %-34s %s" % (name, detail))
    else:
        fail_n += 1
        print("  [FAIL] %-34s %s" % (name, detail))


def oklab(im):
    a = np.asarray(im, np.float32) / 255.0
    return E.rgb_lin_to_oklab(E.srgb_to_lin(a))


rng = np.random.default_rng(7)
H = W = 128
# 合成渐变图：左亮暖、右暗冷
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
base = np.stack([0.25 + 0.55 * xx / W, 0.22 + 0.35 * xx / W, 0.30 - 0.10 * xx / W], -1)
base = np.clip(base + rng.normal(0, 0.01, base.shape), 0, 1).astype(np.float32)
im = Image.fromarray((base * 255 + 0.5).astype(np.uint8))
L, A, B = oklab(im)

mkA = np.zeros((H, W), np.float32); mkA[:, :W // 2] = 1.0
mkB = np.zeros((H, W), np.float32); mkB[:, W // 4:] = 0.8      # 与 A 在 x∈[W/4,W/2] 重叠 → Σw=1.8 > 1
masks = {E.GI["rock"]: mkA, E.GI["water"]: mkB}

lp = np.array([0.1, 0.35, 0.6, 0.9], np.float32)
st = {"mats": {
    E.GI["rock"]: {"mode": "match", "Lx": lp, "Ly": lp + 0.06, "K": lp,
                   "cga": np.zeros(4, np.float32), "cgb": np.zeros(4, np.float32),
                   "cra": np.full(4, 0.03, np.float32), "crb": np.full(4, 0.04, np.float32),
                   "sa": 1.0, "sb": 1.0},
    E.GI["water"]: {"mode": "relight", "dL": -0.05, "spread": 0.0, "dA": 0.0, "dB": 0.0, "Lmed": 0.4},
}, "light": {"dir_a": 0.8, "dir_b": 0.6}}

# 1) 强度 0 = 原图
out0, _ = EB.apply_style_to(im, masks, st, 0.0, block=64, log=None)
check("强度 0 输出=原图", np.array_equal(np.asarray(out0), np.asarray(im)),
      "maxdiff=%d" % int(np.abs(np.asarray(out0, np.int16) - np.asarray(im, np.int16)).max()))

# 2) 重叠掩膜（Σw>1）不越界：重叠区亮度必须 ≤ 两路变换中较亮者 + 容差（权重需归一）
out1, _ = EB.apply_style_to(im, masks, st, 1.0, block=64, log=None)
L1, _, _ = oklab(out1)
ov = (xx >= W // 4) & (xx < W // 2)
La = L.copy(); La[:, :W // 2] = L[:, :W // 2] + 0.06
Lb = L - 0.05
hi = np.maximum(La, Lb)
check("重叠权重归一（无叠加过曝）", float((L1[ov] - hi[ov]).max()) < 0.012,
      "超出量 max %.4f" % float((L1[ov] - hi[ov]).max()))

# 3) 输出无 NaN/越界、尺寸不变
a1 = np.asarray(out1)
check("输出范围/尺寸/无NaN", a1.shape == (H, W, 3) and a1.dtype == np.uint8 and np.isfinite(L1).all())

# 4) 色度位移限幅：极端目标色度也只动 ≤ MAX_CHROMA_B
st2 = {"mats": {E.GI["rock"]: {"mode": "match", "Lx": lp, "Ly": lp, "K": lp,
                               "cga": np.zeros(4, np.float32), "cgb": np.zeros(4, np.float32),
                               "cra": np.full(4, 0.9, np.float32), "crb": np.full(4, 0.9, np.float32),
                               "sa": 1.0, "sb": 1.0}}, "light": {}}
out2, _ = EB.apply_style_to(im, {E.GI["rock"]: np.ones((H, W), np.float32)}, st2, 1.0, block=64, log=None)
L2, A2, B2 = oklab(out2)
dC = np.sqrt((A2 - A) ** 2 + (B2 - B) ** 2)
m = L > 0.4   # 暗部本来就有平滑衰减
check("色度位移 ≤ MAX_CHROMA_B", float(dC[m].max()) <= EB.MAX_CHROMA_B + 0.012,
      "max %.4f (限 %.2f)" % (float(dC[m].max()), EB.MAX_CHROMA_B))

# 5) 分辨率无关：同图放大 4×（掩膜来自 1× 双线性放大）→ 缩回后与 1× 结果接近
big = im.resize((W * 4, H * 4), Image.BICUBIC)
mk_big = {k: np.asarray(Image.fromarray(v, mode="F").resize((W * 4, H * 4), Image.BILINEAR), np.float32) for k, v in masks.items()}
outb, _ = EB.apply_style_to(big, mk_big, st, 1.0, block=128, log=None)
small_back = np.asarray(outb.resize((W, H), Image.LANCZOS), np.float32) / 255.0
d = np.abs(small_back - np.asarray(out1, np.float32) / 255.0) * 255
check("分辨率无关（4× 放大→缩回一致）", float(np.median(d)) < 2.0 and float(np.percentile(d, 90)) < 8.0,
      "中位 %.2f / p90 %.2f (0-255)" % (float(np.median(d)), float(np.percentile(d, 90))))

# 6) 亮度限幅：极端 relight（dL=1.0）也不超过 ±MAX_STOPS
st3 = {"mats": {E.GI["water"]: {"mode": "relight", "dL": 1.0, "spread": 0.0, "dA": 0.0, "dB": 0.0, "Lmed": 0.4}}, "light": {}}
out3, _ = EB.apply_style_to(im, {E.GI["water"]: np.ones((H, W), np.float32)}, st3, 1.0, block=64, log=None)
L3, _, _ = oklab(out3)
Y0 = L ** 3; Y3 = L3 ** 3
ratio = np.log2(np.maximum(Y3, 1e-6) / np.maximum(Y0, 1e-6))
check("亮度位移 ≤ 2.5 挡", float(ratio.max()) <= EB.STOP_LIMIT + 0.08, "最大 +%.2f 挡" % float(ratio.max()))

# 7) 强度 >100% 外推：match 材质 150% 必须比 100% 位移更大（旧版 match 分支只在 s<1 时混合，>100% 完全无效）
o10, _ = EB.apply_style_to(im, masks, st, 1.0, block=64, log=None)
o15, _ = EB.apply_style_to(im, masks, st, 1.5, block=64, log=None)
d15 = np.abs(np.asarray(o15, np.int16) - np.asarray(o10, np.int16))
L15, _, _ = oklab(o15)
Y15 = L15 ** 3
ratio15 = np.log2(np.maximum(Y15, 1e-6) / np.maximum(Y0, 1e-6))
check("强度 150% 对 match 材质生效（沿同一方向外推）",
      int(d15.max()) > 3 and float(ratio15.max()) <= EB.STOP_LIMIT * 1.5 + 0.1,
      "maxdiff %d / 最大 +%.2f 挡（限 %.2f）" % (int(d15.max()), float(ratio15.max()), EB.STOP_LIMIT * 1.5))

# 8) preview_plan 复测口径：target = 样片落区（不再等于预演落点 → 复测不再自证误差 0）
st_p = {"mats": {
    E.GI["rock"]: {"mode": "match", "Lx": lp, "Ly": lp + 0.06, "K": lp, "ref_zone": 5.8,
                   "cga": np.zeros(4, np.float32), "cgb": np.zeros(4, np.float32),
                   "cra": np.full(4, 0.03, np.float32), "crb": np.full(4, 0.04, np.float32),
                   "sa": 1.0, "sb": 1.0, "Lmed": 0.4},
    E.GI["water"]: {"mode": "relight", "dL": -0.05, "spread": 0.0, "dA": 0.0, "dB": 0.0, "Lmed": 0.4},
}, "light": {}}
mk2 = {E.GI["rock"]: np.where(xx < W // 2, 1.0, 0.0).astype(np.float32),
       E.GI["water"]: np.where(xx >= W // 2, 1.0, 0.0).astype(np.float32)}
Yg = E.luminance(E.srgb_to_lin(np.asarray(im, np.float32) / 255.0))
gstats, _ = E.region_stats(Yg, mk2)
plan, _ = EB.preview_plan(im, mk2, gstats, st_p, 1.0, log=None)
pr = plan.get(E.GI["rock"]); pw = plan.get(E.GI["water"])
check("match 材质 target=样片落区(5.8) ≠ 预演落点（复测不再自证）",
      pr is not None and abs(pr["target"] - 5.8) < 1e-6 and abs(pr["pred"] - pr["target"]) > 0.01
      and abs(pr["stops"] - (pr["pred"] - gstats[[g["gi"] for g in gstats].index(E.GI["rock"])]["zone"])) < 1e-4,
      "target %.2f pred %.2f stops %+.2f" % (pr["target"], pr["pred"], pr["stops"]))
check("语义补全项标 semantic_fill、目标退回预计落点",
      pw is not None and bool(pw.get("semantic_fill")) and abs(pw["target"] - pw["pred"]) < 1e-6,
      "target %.2f pred %.2f" % (pw["target"], pw["pred"]))

# 9) 场景交界回混原色：两类权重各 0.5 的过渡带保留 ~45% 原图色；远离边界不动；人物软材质不参与
keep = float(EB.SCENE_EDGE_KEEP_ORIGINAL)
rng9 = np.random.default_rng(9)
src9 = rng9.integers(0, 256, (32, 32, 3), dtype=np.uint8)
styled9 = np.clip(src9.astype(np.int16) + 60, 0, 255).astype(np.uint8)
# 左半 = 纯天空（回混前）；右半 = 纯山体；中间两列 = 各 0.5 的交界带
sky9 = np.zeros((32, 32), np.uint8); rock9 = np.zeros((32, 32), np.uint8)
sky9[:, :15] = 255; sky9[:, 15:17] = 128
rock9[:, 15:17] = 128; rock9[:, 17:] = 255
skin9 = np.full((32, 32), 255, np.uint8)
use9 = {E.GI["sky"]: sky9, E.GI["rock"]: rock9, E.GI["skin"]: skin9}
o9 = styled9.copy()
EB._blend_scene_edges_to_original(src9, o9, use9, 1.0, block=16)
a9 = np.abs(o9.astype(np.int16) - src9.astype(np.int16)).mean(2)
b9 = np.abs(styled9.astype(np.int16) - src9.astype(np.int16)).mean(2)
check("场景交界按重叠权重回混原色（消暗线）",
      float(a9[:, 15:17].mean()) < float(b9[:, 15:17].mean()) * 0.75
      and float(a9[:, :12].mean()) > float(b9[:, :12].mean()) * 0.98,
      "边界带残差 %.1f→%.1f，内部 %.1f→%.1f" % (
          float(b9[:, 15:17].mean()), float(a9[:, 15:17].mean()),
          float(b9[:, :12].mean()), float(a9[:, :12].mean())))

# 10) 缓存掩膜口径：apply_style_to 第二次返回的是已锐化掩膜，复用后与首次出图一致
st10 = {"mats": {E.GI["rock"]: {"mode": "match", "Lx": lp, "Ly": lp + 0.06, "K": lp,
                                "cga": np.zeros(4, np.float32), "cgb": np.zeros(4, np.float32),
                                "cra": np.full(4, 0.02, np.float32), "crb": np.full(4, 0.03, np.float32),
                                "sa": 1.0, "sb": 1.0, "Lmed": 0.4},
                  E.GI["sky"]: {"mode": "match", "Lx": lp, "Ly": lp - 0.03, "K": lp,
                                "cga": np.zeros(4, np.float32), "cgb": np.zeros(4, np.float32),
                                "cra": np.full(4, -0.01, np.float32), "crb": np.full(4, -0.02, np.float32),
                                "sa": 1.0, "sb": 1.0, "Lmed": 0.5}}, "light": {}}
mk10 = {E.GI["rock"]: np.where(xx < W // 2, 1.0, 0.0).astype(np.float32),
        E.GI["sky"]: np.where(xx >= W // 2, 1.0, 0.0).astype(np.float32)}
o10a, cache10 = EB.apply_style_to(im, mk10, st10, 1.0, block=64, log=None)
o10b, _ = EB.apply_style_to(im, mk10, st10, 1.0, block=64, log=None, masks_u8=cache10)
d10 = np.abs(np.asarray(o10a, np.int16) - np.asarray(o10b, np.int16)).max()
check("缓存掩膜复用与首次出图逐像素一致", int(d10) == 0, "maxdiff %d" % int(d10))

# 11) 天空大气渐变：样片近山脊天空偏暖可学习；施加时只暖近山脊天空、远天空与山体不动
H11, W11 = 80, 100
ref11 = np.zeros((H11, W11, 3), np.float32)
ref11[:50, :, :] = [0.55, 0.68, 0.90]          # 远山脊天空偏蓝
ref11[40:50, :, :] = [0.75, 0.70, 0.72]        # 近山脊天空偏暖
ref11[50:, :, :] = [0.65, 0.45, 0.30]          # 山体
ref_im11 = Image.fromarray(np.clip(ref11 * 255 + 0.5, 0, 255).astype(np.uint8))
rm11 = {E.GI["sky"]: np.zeros((H11, W11), np.float32), E.GI["rock"]: np.zeros((H11, W11), np.float32)}
rm11[E.GI["sky"]][:50, :] = 1.0
rm11[E.GI["rock"]][50:, :] = 1.0
atm11 = EB._build_sky_atmosphere(rm11, ref_im11, rm11, log=None)
check("样片近山脊暖天空可学成大气渐变",
      atm11 is not None and float(atm11["delta"][0]) > 0.05 and float(atm11["delta"][2]) < 0.0,
      "delta RGB %s" % (np.round(atm11["delta"], 3).tolist() if atm11 else None))

sky11 = np.zeros((H11, W11), np.uint8); rock11 = np.zeros((H11, W11), np.uint8)
sky11[:50, :] = 255; rock11[50:, :] = 255
prox11 = np.zeros((H11, W11), np.float32); prox11[40:50, :] = 1.0   # 只在近山脊天空生效
style11 = {"mats": {}, "light": {}, "sky_atmosphere": {"delta": np.array([0.10, 0.0, -0.05], np.float32), "prox": prox11}}
src11 = np.full((H11, W11, 3), 100, np.uint8); out11 = src11.copy()
EB._apply_sky_atmosphere(src11, out11, {E.GI["sky"]: sky11, E.GI["rock"]: rock11}, style11, 1.0, block=16)
exp_r = 100 + 0.10 * 255 * EB.SCENE_SKY_ATMOSPHERE_GAIN
near_ok = abs(float(out11[45, 50, 0]) - exp_r) < 3.0 and abs(float(out11[45, 50, 2]) - (100 - 0.05 * 255 * EB.SCENE_SKY_ATMOSPHERE_GAIN)) < 3.0
far_ok = int(out11[10, 50, 0]) == 100 and int(out11[70, 50, 0]) == 100
check("大气渐变只暖近山脊天空，远天空/山体不动", near_ok and far_ok,
      "near %s far %d rock %d" % (tuple(out11[45, 50]), int(out11[10, 50, 0]), int(out11[70, 50, 0])))

# 12) 天空/山脊成片羽化：交界带相邻像素跳变减小，非交界带完全不动
H12, W12 = 48, 120
src12 = np.zeros((H12, W12, 3), np.uint8)
src12[:, :60] = [80, 140, 220]
src12[:, 60:] = [220, 120, 50]
# 30px 宽的软交界（sky 从 1→0，rock 从 0→1）
ramp = np.clip((75 - np.arange(W12)) / 30.0, 0.0, 1.0).astype(np.float32)
sky12 = np.tile((ramp * 255 + 0.5).astype(np.uint8)[None, :], (H12, 1))
rock12 = np.tile(((1 - ramp) * 255 + 0.5).astype(np.uint8)[None, :], (H12, 1))
out12 = src12.copy()
EB._feather_sky_rock_edge(out12, {E.GI["sky"]: sky12, E.GI["rock"]: rock12}, block=16)
d_before = float(np.abs(src12[:, 60].astype(np.int16) - src12[:, 59].astype(np.int16)).mean())
d_after = float(np.abs(out12[:, 60].astype(np.int16) - out12[:, 59].astype(np.int16)).mean())
far_ok = np.array_equal(out12[:, :20], src12[:, :20]) and np.array_equal(out12[:, 100:], src12[:, 100:])
check("天空/山脊交界羽化：跳变减小且非交界区不动", d_after < d_before * 0.8 and far_ok,
      "交界跳变 %.1f→%.1f" % (d_before, d_after))

print("\n自检结果：%d 通过 / %d 失败" % (ok_n, fail_n))
sys.exit(0 if fail_n == 0 else 1)
