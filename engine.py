# -*- coding: utf-8 -*-
"""
区域曝光引擎（Zone System Engine）· v4

计算层：只依赖 numpy + pillow；分区识别额外需要 torch + transformers。
不依赖 scipy、不依赖任何 GUI 库。

口径：
    显示域近似 Zone System：Zone V 锚定在线性 sRGB Y=18%，每升/降一区对应一挡。
    这是对已渲染 SDR 图片的实用映射，不等同于用测光表、底片和相纸校准的完整暗房流程。

v4 相对 v3 的三处改动（都带可证伪的自检）：
  1) 分组从 8 类扩到「材质级」：人物拆成 皮肤 / 头发 / 白色织物 / 深色衣物。
     人物 alpha 来自专用抠图模型（ViTMatte，alpha matte 直接当软权重，不再过 0.35 阈值）；
     材质来自人像解析模型（SegFormer-B2 clothes，ATR 18 类）。
  2) 追样片不再是逐像素分位曲线重映射：每种材质只有一个挡数（中位数对中位数），
     局部反差不再被曲线压扁，也不再出现阴影里的垂直跳变 / 椒盐噪声。
  3) 曝光算子重写：OKLab 色度匹配（追色，可关）→ 亮度域保色增益 → 亮度域高光滚降 → 色域压缩（不改色相）。
     v3 是逐通道线性乘 2^S 再逐通道 tanh 压肩，会把白纱压成青白、阴影压出偏色。
"""
from __future__ import annotations

import io
import math
import os
import time
import threading

import numpy as np
from PIL import Image, ImageOps

# 国内下载模型常连不上 huggingface.co，默认走镜像；能直连可删掉下一行
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

try:
    from PIL import ImageCms
except Exception:                                    # pragma: no cover
    ImageCms = None

WORK_SIZE = 1920        # 分析和预览的工作尺寸（长边）；提高人物/景物选区的空间细节
MAX_STOPS = 2.5         # 单区域最多调 ±2.5 挡
GUIDED_MAX_PIXELS = 40_000_000   # 超过这个像素数就跳过引导滤波，省内存
ZONE_V_Y = 0.18         # Zone V 的相对线性亮度锚点
MAX_DISPLAY_ZONE = 5.0 + math.log2(1.0 / ZONE_V_Y)  # 8bit sRGB 白点可表示的最高曝光区
ZONE_QUANTILES = (2, 5, 10, 20, 35, 50, 65, 80, 90, 95, 98)

# 高光软肩（只对正向提亮生效）：Y_t < 0.88 保留正常增益；接近白点上限时按 tanh
# 平滑滚降到渐近 0.89，避免 8-bit sRGB 通道顶格（中性白约 244/255，仍留高光余量）
HILITE_KNEE = 0.88
HILITE_CAP = 0.89

# 单通道高光软肩：蓝白婚纱的 B 通道、金色山体的 R 通道本来就接近上限，提亮后容易
# 单通道硬顶格（=255 成平台、褶皱层次丢失）。线性通道 >0.90 后 tanh 平滑压到 0.975
# （≈252/255），既留高光余量又不产生纯白平台。
CHANNEL_KNEE = 0.90
CHANNEL_CAP = 0.975
CHANNEL_SPAN = np.float32(CHANNEL_CAP - CHANNEL_KNEE)

# adams S 型反差保真映射：区域整体提亮时，低于区域中位数 Y_med 的褶皱暗部/背光面
# 只给 70% 提亮幅度（留在下面不追赶亮部），亮于中位数的正常提亮 → 反差扩张不压平
CONTRAST_SHADOW_KEEP = 0.70

# adams 微反差 Clarity（OKLab L 通道非锐化掩模，只作用于岩石山体/白色织物）
MICRO_KEYS = ("rock", "light_cloth")
MICRO_AMOUNT = 0.28
MICRO_SIGMA_MIN = 4
MICRO_SIGMA_FRAC = 0.004      # sigma = max(4, int(0.004 * max(H, W)))
MICRO_HI_GUARD = (0.85, 0.96) # L>0.85 起平滑衰减到 0，保护极高光不出白边

MODEL_NAMES = [
    "nvidia/segformer-b2-finetuned-ade-512-512",   # 更准
    "nvidia/segformer-b0-finetuned-ade-512-512",   # 备用，更小
]
APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(APP_DIR, "模型")        # 本地模型目录（clothes / vitmatte）

# 材质名（软权重，直接用 alpha；不再阈值化成硬掩膜）
MATERIAL_KEYS = ("skin", "hair", "light_cloth", "dark_cloth", "shoes")
SOFT_KEYS = set(MATERIAL_KEYS)

# 追色：参考模式匹配每种材质的 OKLab 色度中位数；限幅防夸张
COLOR_MATCH = True
COLOR_MAX_CHROMA = 0.10     # OKLab a/b 合成位移上限（0.10 ≈ 一个可感知色阶）

# 内部语义（ADE20K）→ 9 个内部类；人物类再交给材质模型拆开
SEM_KEYS = ["sky", "grass", "tree", "rock", "water", "building", "ground", "person", "other"]
SEM_PERSON = SEM_KEYS.index("person")
SEM_OTHER = SEM_KEYS.index("other")
SEM_KEYWORDS = {
    "sky": ("sky",),
    "grass": ("grass", "field", "plant", "flower", "bush"),
    "tree": ("tree", "palm"),
    "rock": ("rock", "stone", "mountain", "mount", "hill", "cliff", "land", "dirt track"),
    "water": ("water", "sea", "river", "lake", "waterfall", "pool", "fountain"),
    "building": ("building", "edifice", "house", "skyscraper", "wall", "hovel", "tower",
                 "bridge", "fence", "column", "arcade"),
    "ground": ("road", "route", "sidewalk", "pavement", "path", "floor", "flooring",
               "earth", "ground", "sand", "stairs", "step", "stairway", "runway", "dirt"),
    "person": ("person", "apparel", "clothes", "clothing", "garment", "dress", "gown",
               "skirt", "robe", "suit", "uniform", "jacket", "coat", "shirt", "sweater"),
}

# (中文名, 标识, AI 标签关键词, 默认目标区, 显示颜色)
# 前 4 个是人物材质（不靠 ADE 标签，靠人像解析模型）；其余是语义类
GROUPS = [
    ("皮肤",     "skin",        ("skin",), 6.0, (240, 170, 140)),
    ("头发",     "hair",        ("hair",), 1.2, (150, 110, 80)),
    ("白色织物", "light_cloth", ("light_cloth",), 6.45, (244, 238, 220)),
    ("深色衣物", "dark_cloth",  ("dark_cloth",), 0.5, (120, 110, 160)),
    ("天空",     "sky",         SEM_KEYWORDS["sky"], 6.2, (122, 172, 245)),
    ("草地植被", "grass",       SEM_KEYWORDS["grass"], 4.5, (118, 196, 118)),
    ("树木",     "tree",        SEM_KEYWORDS["tree"], 4.0, (74, 158, 108)),
    ("岩石山体", "rock",        SEM_KEYWORDS["rock"], 4.8, (176, 142, 106)),
    ("水面",     "water",       SEM_KEYWORDS["water"], 6.0, (96, 178, 214)),
    ("建筑",     "building",    SEM_KEYWORDS["building"], 5.5, (214, 198, 128)),
    ("地面道路", "ground",      SEM_KEYWORDS["ground"], 5.0, (186, 156, 210)),
    ("鞋子",     "shoes",       ("shoes",), 2.0, (96, 92, 136)),
    ("其他",     "other",       (), None, (120, 120, 120)),
]
OTHER = len(GROUPS) - 1
GI = {g[1]: i for i, g in enumerate(GROUPS)}          # key → 组号
# 内部语义类 → 组号（person 不直接成组，交给材质）
SEM2GROUP = {si: GI[k] for si, k in enumerate(SEM_KEYS) if k != "person"}


# ----------------------------------------------------------------------
# 一、色彩 / 明度 / 区域换算
# ----------------------------------------------------------------------
def srgb_to_lin(a):
    a = np.asarray(a, dtype=np.float32)
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4).astype(np.float32)


def lin_to_srgb(a):
    a = np.clip(np.asarray(a, dtype=np.float32), 0, None)
    return np.where(a <= 0.0031308, a * 12.92, 1.055 * np.power(a, 1 / 2.4) - 0.055).astype(np.float32)


def luminance(lin):
    return (0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]).astype(np.float32)


def lstar(Y):
    Y = np.clip(np.asarray(Y, dtype=np.float32), 1e-6, None)
    return np.where(Y > 0.008856, 116.0 * np.cbrt(Y) - 16.0, 903.3 * Y).astype(np.float32)


def lstar_to_Y(L):
    L = np.asarray(L, dtype=np.float64)
    return np.where(L > 8.0, ((L + 16.0) / 116.0) ** 3, L / 903.3)


def zone_of(Y):
    """线性 sRGB 亮度 → 挡数刻度的区域值；Zone V=18%，每区一挡。"""
    Y = np.maximum(np.asarray(Y, dtype=np.float32), 1e-6)
    return (5.0 + np.log2(Y / np.float32(ZONE_V_Y))).astype(np.float32)


def zone_to_Y(zone):
    """区域值 → 线性亮度。高于 SDR 白点的目标会在输出端受限并报告实得值。"""
    return ZONE_V_Y * np.exp2(np.asarray(zone, dtype=np.float64) - 5.0)


def stops_between(Y_from, zone_to):
    """从当前亮度调到 zone_to 区需要的挡数（+ 变亮）"""
    Y_to = float(zone_to_Y(zone_to))
    return math.log2(max(Y_to, 1e-6) / max(float(Y_from), 1e-6))


def rgb_lin_to_oklab(rgb):
    """线性 sRGB → OKLab（Björn Ottosson）。rgb[...,3] ≥ 0。返回 (L, a, b)。"""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    l = np.cbrt(np.maximum(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b, 0.0))
    m = np.cbrt(np.maximum(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b, 0.0))
    s = np.cbrt(np.maximum(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b, 0.0))
    L = 0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s
    A = 1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s
    B = 0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s
    return (L.astype(np.float32), A.astype(np.float32), B.astype(np.float32))


def oklab_to_rgb_lin(L, A, B):
    """OKLab → 线性 sRGB（可能略微越界，调用方负责压回 0..1）。"""
    l = (L + 0.3963377774 * A + 0.2158037573 * B) ** 3
    m = (L - 0.1055613458 * A - 0.0638541728 * B) ** 3
    s = (L - 0.0894841775 * A - 1.2914855480 * B) ** 3
    r = 4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    b = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    return np.stack([r, g, b], -1).astype(np.float32)


def image_ab(im, block=2048):
    """整图的 OKLab 色度 (a,b) 图（工作尺寸），给 region_stats 做追色统计"""
    w, h = im.size
    src = np.asarray(im, dtype=np.uint8)
    A = np.empty((h, w), np.float32)
    B = np.empty((h, w), np.float32)
    for y0 in range(0, h, block):
        y1 = min(h, y0 + block)
        lin = srgb_to_lin(src[y0:y1].astype(np.float32) / 255.0)
        _, a, b = rgb_lin_to_oklab(lin)
        A[y0:y1] = a
        B[y0:y1] = b
    return A, B


def to_float(im):
    return np.asarray(im, dtype=np.float32) / 255.0


ROMAN = ["0", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]


def roman(z):
    return ROMAN[int(max(0, min(10, round(z))))]


ZONE_STOPS = [(0, (18, 4, 44)), (2, (58, 24, 128)), (4, (34, 108, 190)), (5, (58, 178, 122)),
              (6, (188, 208, 62)), (8, (248, 190, 62)), (10, (255, 250, 238))]


def zone_palette():
    pal = []
    for z in range(11):
        for (z0, c0), (z1, c1) in zip(ZONE_STOPS[:-1], ZONE_STOPS[1:]):
            if z0 <= z <= z1:
                t = (z - z0) / (z1 - z0)
                pal.append(tuple(int(c0[i] + (c1[i] - c0[i]) * t) for i in range(3)))
                break
        else:
            pal.append((255, 255, 255))
    return np.array(pal, dtype=np.uint8)


# ----------------------------------------------------------------------
# 二、读图 / 存图（16bit、ICC、EXIF）
# ----------------------------------------------------------------------
def load_image(path):
    """读成 sRGB 8bit RGB。返回 (Image, meta)

    meta: {"warn": [...], "exif": bytes|None, "icc": bytes|None}
    """
    warn = []
    raw = Image.open(path)
    fmt = (raw.format or "").upper()
    exif = raw.info.get("exif")
    icc = raw.info.get("icc_profile")

    # 16 位 / 高位深：PIL 直接 convert("RGB") 会把 >255 的值全截成白，必须先还原
    bits = None
    try:
        bits = raw.tag_v2.get(258)          # BitsPerSample
        if isinstance(bits, tuple):
            bits = bits[0]
    except Exception:
        bits = None

    im = ImageOps.exif_transpose(raw)
    if im.mode in ("I;16", "I;16B", "I;16L", "I;16N", "I", "F"):
        a = np.asarray(im).astype(np.float32)
        mx = float(np.nanmax(a)) if a.size else 255.0
        scale = 65535.0 if mx > 255 and mx <= 65535 else (mx if mx > 255 else 255.0)
        a = np.clip(a / scale * 255.0, 0, 255)
        im = Image.fromarray(a.astype(np.uint8)).convert("RGB")
        warn.append("输入是 %d 位灰度/浮点图，已按位深还原成 8 位" % (16 if mx > 255 else 32))
    elif bits and bits > 8 and im.mode == "RGB":
        warn.append("输入是 %d 位 RGB TIFF，Pillow 只能读到 8 位精度（影调范围正确，暗部层次会略粗）；"
                    "要更高精度请先导出 8 位 TIFF" % bits)
    if im.mode != "RGB":
        im = im.convert("RGB")

    # 广色域照片：转成 sRGB 后，后续像素处理都按 sRGB 进行。
    # 输出时必须附上 sRGB 配置，不能再贴回输入的广色域 ICC。
    output_icc = None
    if icc and ImageCms is not None:
        try:
            src = ImageCms.ImageCmsProfile(io.BytesIO(icc))
            dst = ImageCms.createProfile("sRGB")
            im = ImageCms.profileToProfile(im, src, dst, outputMode="RGB")
            output_icc = ImageCms.ImageCmsProfile(dst).tobytes()
        except Exception:
            warn.append("ICC 色彩配置解析失败，已按 sRGB 处理（若原图是 AdobeRGB/ProPhoto，落区会偏）")
    elif icc and ImageCms is None:
        warn.append("无法读取 ICC 色彩配置，图片按 sRGB 处理；颜色和落区可能有偏差")
        output_icc = icc
    elif ImageCms is not None:
        try:
            output_icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        except Exception:
            output_icc = None
    return im, {"warn": warn, "exif": exif, "icc": output_icc, "source_icc": icc,
                "format": fmt, "bits": bits}


def save_image(im, path, meta=None, quality=95, keep_meta=True):
    """保存并尽量保留 EXIF / ICC（旧版把这两样都丢了）"""
    meta = meta or {}
    kw = {}
    if keep_meta:
        if meta.get("exif"):
            kw["exif"] = meta["exif"]
        icc = meta.get("icc")
        if icc:
            kw["icc_profile"] = icc
        else:
            # 输出一定是 sRGB，显式写一个 sRGB 配置，避免看图软件猜错
            try:
                kw["icc_profile"] = ImageCms.ImageCmsProfile(
                    ImageCms.createProfile("sRGB")).tobytes()
            except Exception:
                pass
    if path.lower().endswith((".jpg", ".jpeg")):
        im.save(path, quality=quality, subsampling=0, **kw)
    else:
        im.save(path, **kw)
    return path


def work_copy(im, size=WORK_SIZE):
    w, h = im.size
    s = max(w, h)
    if s > size:
        k = size / s
        im = im.resize((max(1, int(w * k)), max(1, int(h * k))), Image.LANCZOS)
    return im


def preview_copy(im, size=1600):
    return work_copy(im, size)


# ----------------------------------------------------------------------
# 三、区域分布图（步骤 1）
# ----------------------------------------------------------------------
def zone_analysis(im):
    Y = luminance(srgb_to_lin(to_float(im)))
    Z = zone_of(Y)
    return Y, Z


def zone_poster(Z):
    zi = np.clip(np.round(Z), 0, 10).astype(np.int32)
    return Image.fromarray(zone_palette()[zi])


def zone_percents(Z):
    zi = np.clip(np.round(Z), 0, 10).astype(np.int32)
    return [100.0 * float((zi == z).mean()) for z in range(11)]


def zone_summary(Z):
    p1, p50, p99 = (float(np.percentile(Z, q)) for q in (1, 50, 99))
    return {
        "median": p50, "dark1": p1, "bright99": p99, "span": p99 - p1,
        "percents": zone_percents(Z),
    }


# ----------------------------------------------------------------------
# 四、滤波器（自己实现，去掉 scipy 依赖）
# ----------------------------------------------------------------------
def _conv1d(a, k, axis):
    r = len(k) // 2
    pad = [(0, 0)] * a.ndim
    pad[axis] = (r, r)
    b = np.pad(a, pad, mode="reflect")
    out = np.zeros_like(a, dtype=np.float32)
    for i, ki in enumerate(k):
        sl = [slice(None)] * a.ndim
        sl[axis] = slice(i, i + a.shape[axis])
        out += np.float32(ki) * b[tuple(sl)]
    return out


def gaussian_blur(a, sigma):
    if sigma <= 0.3:
        return a.astype(np.float32)
    r = max(1, int(3 * sigma + 0.5))
    try:
        # scipy 的 C 实现（与下面 numpy 可分离卷积同一公式/截断 3σ，快 5~10 倍）
        from scipy.ndimage import gaussian_filter
        return gaussian_filter(a.astype(np.float32), sigma=float(sigma), truncate=3.0,
                               mode="mirror").astype(np.float32)
    except Exception:
        pass
    x = np.arange(-r, r + 1, dtype=np.float32)
    k = np.exp(-(x ** 2) / (2 * sigma * sigma))
    k /= k.sum()
    return _conv1d(_conv1d(a.astype(np.float32), k, 0), k, 1)


def box_filter(a, r):
    """O(N) 盒子滤波（积分图），用于引导滤波"""
    if r < 1:
        return a.astype(np.float32)
    a = a.astype(np.float32)
    p = np.pad(a, r, mode="reflect")
    cs = p.cumsum(0).cumsum(1)
    cs = np.pad(cs, ((1, 0), (1, 0)), mode="constant")
    h, w = a.shape
    d = 2 * r + 1
    out = (cs[d:d + h, d:d + w] - cs[0:h, d:d + w]
           - cs[d:d + h, 0:w] + cs[0:h, 0:w]) / (d * d)
    return out.astype(np.float32)


def guided_filter(guide, src, r=8, eps=2e-3):
    """引导滤波上采样：用原图的结构给挡数图找回硬边，避免天地交界出现光晕"""
    I = guide.astype(np.float32)
    p = src.astype(np.float32)
    mI, mp = box_filter(I, r), box_filter(p, r)
    cIp = box_filter(I * p, r) - mI * mp
    vI = box_filter(I * I, r) - mI * mI
    a = cIp / (vI + eps)
    b = mp - a * mI
    return box_filter(a, r) * I + box_filter(b, r)


def _smoothstep(x, a, b):
    t = np.clip((x - a) / float(b - a), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def _lifted_luminance(Y, s):
    """按正向提亮软肩规则预测单个亮度 Y 经过 s 挡后的线性亮度（make_plan 估算天空实际区用）。"""
    Y = float(Y)
    Yt = Y * (2.0 ** float(s))
    if float(s) > 0 and Yt > HILITE_KNEE:
        Yt = HILITE_KNEE + (HILITE_CAP - HILITE_KNEE) * math.tanh(
            (Yt - HILITE_KNEE) / (HILITE_CAP - HILITE_KNEE))
    return Yt


def _soft_channel_cap(rgb):
    """单通道高光软肩：线性通道 >0.90 后 tanh 平滑压到 ≤0.975（≈252/255），
    避免蓝白婚纱 B 通道 / 金色山体 R 通道硬顶格成平台。"""
    over = rgb > np.float32(CHANNEL_KNEE)
    if not bool(over.any()):
        return rgb
    knee = np.float32(CHANNEL_KNEE)
    span = CHANNEL_SPAN
    return np.where(over, knee + span * np.tanh((rgb - knee) / span), rgb).astype(np.float32)


# ----------------------------------------------------------------------
# 四·五、选区完整化（形态学：不依赖 scipy）
# ----------------------------------------------------------------------
def _box_count(m, r):
    return box_filter(m, r) * float((2 * r + 1) ** 2)


def dilate(m, r):
    return (_box_count(m, r) > 0.5).astype(np.float32)


def erode(m, r):
    return (_box_count(m, r) > (2 * r + 1) ** 2 - 0.5).astype(np.float32)


def close_mask(m, r):
    """闭运算：先把断开的两截连上，再收回原尺寸（填缝，不涨边）"""
    return erode(dilate(m, r), r)


def _prefix(b, axis):
    """排他前缀和：C[i] = sum(b[0..i-1])，长度 n+1"""
    z = np.zeros_like(np.take(b, [0], axis=axis))
    return np.concatenate([z, np.cumsum(b, axis=axis, dtype=np.float32)], axis=axis)


def _has_before(b, r, axis):
    """该像素往前 r 个以内有没有前景"""
    n = b.shape[axis]
    C = _prefix(b, axis)
    idx = np.arange(n)
    hi = np.take(C, idx, axis=axis)
    lo = np.take(C, np.maximum(0, idx - r), axis=axis)
    return (hi - lo) > 0


def _has_after(b, r, axis):
    return np.flip(_has_before(np.flip(b, axis), r, axis), axis)


def fill_holes(m, r=None, thr=0.5):
    """填洞/补凹口：上下左右 r 个像素内都有前景 → 这个背景像素被包住了，算作选区内。

    等价于用十字形结构元做一次闭运算，但只往里补、不往外涨，边界不会被吹胖。
    洞直径 ≤ 2r 都能补上（裙子中间被当成别的东西的碎块就补回来了）。
    """
    b = (m > thr).astype(np.float32)
    if r is None:
        r = max(2, int(0.02 * min(m.shape)))
    if r < 1 or b.sum() < 4:
        return b
    inside = (_has_before(b, r, 0) & _has_after(b, r, 0)
              & _has_before(b, r, 1) & _has_after(b, r, 1))
    return np.clip(b + inside.astype(np.float32), 0, 1)


GROUND_MERGE_TOUCH = 0.004   # 与岩石山体相距 ≤ 短边 0.4% 的「地面」块算山脚相连
GROUND_MERGE_MAX_Y = 0.55     # 只合并位于画面上半部（远景）的块，前景地面保留独立选区
GROUND_MERGE_MAX_AREA = 0.012 # 只并小碎块：面积 > 画面 1.2% 的地面不动（真实道路会被保留）
GROUND_MERGE_MAX_CONF = 0.78  # 自身平均置信度 ≥ 0.78 的是可信道路（如右上角那条公路），不并入山体

SCENE_ISLAND_MAX_AREA = 0.03   # 孤岛吸收：面积上限（占画面）——只并小碎块，大片不动
SCENE_ISLAND_MAX_CONF = 0.70   # 孤岛自身平均置信度 < 它才算「弱误判」（强置信小物体保留）
SCENE_ISLAND_MIN_SURR = 0.55    # 外圈环带里同一个别的景物类占比 ≥ 它才并
SCENE_ISLAND_RING = 3           # 环带宽度（像素，工作尺寸）
SCENE_ISLAND_PASSES = 2         # 最多迭代几轮（合并后可能暴露新的小碎块）
SCENE_TINY_ABSORB_AREA = 0.002  # 极小碎点（占画面 <0.2%）直接并进包围类，不看自身置信度（草地里的踏步石等）
SCENE_TINY_MIN_SURR = 0.70      # 极小碎点要求外圈包围占比更高（防误并）
PERSON_EDGE_BIT_AREA = 0.003    # 人物边缘附着的微小地面/建筑误判块：面积 <0.3% 画面才清
PERSON_EDGE_BIT_RING = 0.008    # 检查外圈宽度（短边比例）
PERSON_EDGE_BIT_PERSON = 0.25   # 外圈最大人物材质权重 ≥ 它才算「贴着人物」
PERSON_EDGE_BIT_FRAC = 0.25     # 且外圈至少这么多比例的像素贴着人物


def _label_components(mask):
    """4 连通标记（有 scipy 用 scipy.ndimage.label；无则 numpy 行程 + 并查集，O(行程数)）。

    旧回退是逐像素纯 Python BFS：工作尺寸 2.4MP 的草地/山体掩膜一次要 0.5~4s（地形纹理多的图
    连通块成千上万时更慢）。行程法只对「每行连续前景段」做并查集，快 10~30 倍，结果连通性一致。"""
    try:
        from scipy import ndimage
        lab, n = ndimage.label(mask)
        return lab.astype(np.int32), int(n)
    except Exception:
        pass
    m = np.asarray(mask, dtype=bool)
    H, W = m.shape
    if H == 0 or W == 0 or not bool(m.any()):
        return np.zeros((H, W), np.int32), 0
    pad = np.zeros((H, W + 2), np.int8)
    pad[:, 1:-1] = m
    d = np.diff(pad, axis=1)                       # 列 c: +1=行程起点，-1=行程终点（开区间）
    run_y, run_s = np.nonzero(d == 1)
    _, run_e = np.nonzero(d == -1)
    nrun = int(run_y.size)
    if nrun == 0:
        return np.zeros((H, W), np.int32), 0
    run_y = run_y.astype(np.int32)
    run_s = run_s.astype(np.int32)
    run_e = run_e.astype(np.int32)
    parent = list(range(nrun))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    row_ptr = np.searchsorted(run_y, np.arange(H + 1))
    for y in range(H - 1):
        i, i_end = int(row_ptr[y]), int(row_ptr[y + 1])
        j, j_end = int(row_ptr[y + 1]), int(row_ptr[y + 2])
        while i < i_end and j < j_end:
            if run_e[i] <= run_s[j]:
                i += 1
            elif run_e[j] <= run_s[i]:
                j += 1
            else:
                a, b = find(i), find(j)
                if a != b:
                    if a < b:
                        parent[b] = a
                    else:
                        parent[a] = b
                if run_e[i] < run_e[j]:
                    i += 1
                else:
                    j += 1
    roots = np.fromiter((find(i) for i in range(nrun)), np.int32, nrun)
    _, inv = np.unique(roots, return_inverse=True)
    run_lab = (inv + 1).astype(np.int32)
    lab = np.zeros((H, W), np.int32)
    for k in range(nrun):
        lab[run_y[k], run_s[k]:run_e[k]] = run_lab[k]
    return lab, int(inv.max()) + 1 if nrun else 0


def _comp_bboxes(comps, n):
    """每个连通块（1..n）的包围盒 (y0, y1, x0, x1)（含端点）。用于把逐块形态学裁到小块范围。"""
    H, W = comps.shape
    ys, xs = np.nonzero(comps)
    labs = comps[ys, xs]
    y0 = np.full(n + 1, H, np.int32); y1 = np.full(n + 1, -1, np.int32)
    x0 = np.full(n + 1, W, np.int32); x1 = np.full(n + 1, -1, np.int32)
    if ys.size:
        np.minimum.at(y0, labs, ys); np.maximum.at(y1, labs, ys)
        np.minimum.at(x0, labs, xs); np.maximum.at(x1, labs, xs)
    return y0, y1, x0, x1


def _merge_ground_into_rock(gp, conf=0.35, short=None):
    """远景山脚的「地面道路」并入岩石山体：山和地是一块，不再单独开一个选区。

    语义模型会把远岸/山脚土坡判成 ground，形成一条条细碎选区框（叠加图里紫色轮廓）。
    规则：ground 连通块只要与 rock 相接（间距 ≤0.4% 短边）且位于画面上半部（远景），
    就把它的概率并给岩石山体；前景地面（画面下半部或不相接的块）仍保留 ground 选区。
    """
    gg = [k for k, g in enumerate(GROUPS) if g[1] == "ground"]
    gr = [k for k, g in enumerate(GROUPS) if g[1] == "rock"]
    if not gg or not gr:
        return gp
    gi_g, gi_r = gg[0], gr[0]
    H, W = gp.shape[1:]
    short = min(H, W) if short is None else short
    bg = gp[gi_g] >= conf
    if int(bg.sum()) < 60:
        return gp
    br = gp[gi_r] >= conf
    if not br.any():
        return gp
    K = max(2, int(round(GROUND_MERGE_TOUCH * short)))
    touch = dilate(br.astype(np.float32), K) > 0.5
    lab, n = _label_components(bg)
    merge = np.zeros((H, W), bool)
    for ci in range(1, n + 1):
        comp = lab == ci
        area = int(comp.sum())
        if area < 60:
            continue
        if area > int(GROUND_MERGE_MAX_AREA * H * W):
            continue                       # 大片地面（真实道路）不并进山体
        if float(gp[gi_g][comp].mean()) >= GROUND_MERGE_MAX_CONF:
            continue                       # 高置信道路不并进山体（右上角那条公路要和左边主路同类）
        ys = np.nonzero(comp.any(1))[0]
        if float(np.median(ys)) > GROUND_MERGE_MAX_Y * H:
            continue                       # 前景地面不并
        if bool((comp & touch).any()):
            merge |= comp
    if not bool(merge.any()):
        return gp
    gp = gp.copy()
    gp[gi_r][merge] = np.clip(gp[gi_r][merge] + gp[gi_g][merge], 0.0, 1.0)
    gp[gi_g][merge] = 0.0
    return gp


WATER_TRIM_R = 0.028       # 水面「舌状误判」剪除：开运算半径 ≈ 短边 2.8%
WATER_CORE_CONF = 0.70     # 水面高置信核心（真实水体 prob≈1.0；误判岸边通常只有 0.4~0.6）
WATER_SUPPORT_FRAC = 0.006 # 只有离核心 ≤ 短边 0.6% 的低置信水面才保留
WATER_OPEN_R = 0.008       # Mask2Former 水面细凸起剪除：开运算半径 ≈ 短边 0.8%


def _trim_water_protrusions_m2f(gp, gi, conf, short, protect=None):
    """Mask2Former 水面掩膜：剪掉从主水面伸出去的细长凸起（岸边暗带/发丝旁的钩状误判）。

    半径 R 的开运算（腐蚀→膨胀）只抹掉比 2R 窄的细颈/凸起，主水面保留；再按连通块判定：
    腐蚀后仍保留 ≥60% 面积的块（宽水体）才剪，细窄溪流/小塘整体不动；人物遮挡补全的
    水面（protect）不剪。被剪像素按概率归给邻接景物类（通常是岩石/地面）。
    旧版对 Mask2Former 直接 return（担心方形结构元切湖岸直角），结果钩状凸起原样保留。
    """
    H, W = gp.shape[1:]
    b = gp[gi] >= conf
    if int(b.sum()) < 400:
        return gp
    R = max(3, int(round(WATER_OPEN_R * short)))
    opened = dilate(erode(b.astype(np.float32), R), R) > 0.5
    keep_mask = opened
    if protect is not None and protect.shape == b.shape:
        keep_mask = keep_mask | protect
    if not bool((b & ~keep_mask).any()):
        return gp
    lab, n = _label_components(b)
    rem = np.zeros((H, W), bool)
    for ci in range(1, n + 1):
        comp = lab == ci
        area = int(comp.sum())
        if area < 300:
            continue
        kept = int((keep_mask & comp).sum())
        if kept < 0.60 * area:
            continue                       # 主体被开运算吃掉太多 → 细窄溪流/小塘，不动
        cut = comp & ~keep_mask
        if bool(cut.any()):
            rem |= cut
    if not bool(rem.any()):
        return gp
    gp = gp.copy()
    # 只把水面的高概率清零，不把水面概率转给别的类：否则剪下来的凸起会变成高置信「小岛」，
    # 紧接着被 _absorb_scene_islands 当弱块并回包围它的水面（实测钩状凸起原样复活）。
    # 这些像素原本对邻接景物类的概率够门槛就归该类，不够就留空保持原样。
    gp[gi][rem] = 0.0
    return gp


def _trim_water_protrusions(gp, conf=0.35, short=None, protect=None):
    """剪掉从主水面伸到岸上的低置信「舌状/方块状」水面误判。

    必须在 _fill_water_behind_person 之后调用：被人物遮挡的合法水面已经补成高置信(1.0)，
    不会被这里当成低置信凸起剪掉；而语义模型把岸边误判成水面的块（prob 0.35~0.6、
    连成方块/舌状）会因离高置信核心太远 / 开运算抹除而并入邻接景物类（通常是岩石）。
    """
    wis = [k for k, g in enumerate(GROUPS) if g[1] == "water"]
    if not wis:
        return gp
    if _SEG.get("kind") in ("mask2former", "oneformer"):
        # Mask2Former / OneFormer 置信度干净、边界准：不用旧的 2.8% 大半径开运算（会在湖岸切出直角缺口），
        # 改用 0.8% 小半径开运算只剪细长凸起（岸边钩状误判），人物遮挡补全的水面仍保留。
        return _trim_water_protrusions_m2f(gp, wis[0], conf, min(gp.shape[1:]) if short is None else short, protect)
    gi = wis[0]
    H, W = gp.shape[1:]
    short = min(H, W) if short is None else short
    b = gp[gi] >= conf
    if int(b.sum()) < 200:
        return gp
    R = max(3, int(round(WATER_TRIM_R * short)))
    core = gp[gi] >= WATER_CORE_CONF
    if bool(core.any()):
        K = max(2, int(round(WATER_SUPPORT_FRAC * short)))
        support = dilate(core.astype(np.float32), K) > 0.5
        b_sup = b & support
    else:
        b_sup = b
    opened = dilate(erode(b_sup.astype(np.float32), R), R) > 0.5
    keep_mask = opened
    if protect is not None and protect.shape == b.shape:
        keep_mask = keep_mask | protect          # 人物遮挡处补出来的真实水面（常是窄条）不被剪
    if not bool((b & ~keep_mask).any()):
        return gp
    lab, n = _label_components(b)
    rem = np.zeros((H, W), bool)
    for ci in range(1, n + 1):
        comp = lab == ci
        area = int(comp.sum())
        if area < 200:
            continue
        if int((core & comp).sum()) == 0:
            continue                       # 整块都是弱概率的小水面，不敢剪
        kept = int((keep_mask & comp).sum())
        if kept < 0.60 * area:
            continue                       # 主体被剪掉太多 → 可能是细窄溪流/小塘，不动
        cut = comp & ~keep_mask
        if bool(cut.any()):
            rem |= cut
    if not bool(rem.any()):
        return gp
    best, best_score = None, -1.0
    for k, g in enumerate(GROUPS):
        if k == gi or g[1] in SOFT_KEYS:
            continue
        sc = float(gp[k][rem].sum())
        if sc > best_score:
            best_score, best = sc, k
    if best is None:
        return gp
    gp = gp.copy()
    gp[best][rem] = np.clip(gp[best][rem] + gp[gi][rem], 0.0, 1.0)
    gp[gi][rem] = 0.0
    return gp


WATER_GAP_BRIDGE = 0.55    # 行内水面缺口宽度上限（占画面宽）：超过就不当作人物遮挡
WATER_PERSON_KEEP = 0.10    # 人像软权重 < 它才算「纯背景」，补水面时人像选区优先不动


def _fill_water_behind_person(gp, conf=0.35, log=None):  # → (gp, fill)
    """补人物轮廓周围被语义模型漏掉的水面（矩形空洞）。

    语义模型在低分辨率下常把人物头部/身体紧邻的水面判成别的类（低置信、矩形块），
    结果人物四周出现一块「没按水面调」的色块（水面提亮+暖反光只在外面生效）。
    做法：逐行扫描水面掩膜；若一行里水面把人像夹在中间（缺口内含人像像素，
    且缺口宽度 ≤ 55% 画面宽），把缺口里**非人像**的像素（人像软权重 <0.10）
    补回水面概率，并把该处占位的其它景物概率清零。人像软 alpha 与材质权重不动。
    没有水面背景的行（如山前人物）或湖中小岛（缺口不含人像）都不会被误填。
    """
    wis = [k for k, g in enumerate(GROUPS) if g[1] == "water"]
    if not wis:
        return gp, None
    gi = wis[0]
    H, W = gp.shape[1:]
    b = gp[gi] >= conf
    if int(b.sum()) < 200:
        return gp, None
    psoft = np.zeros((H, W), np.float32)
    for k in SOFT_KEYS:
        if GI[k] < len(gp):
            psoft += np.clip(gp[GI[k]], 0.0, 1.0)
    max_gap = max(8, int(round(WATER_GAP_BRIDGE * W)))
    fill = np.zeros((H, W), bool)
    for y in range(H):
        xs = np.nonzero(b[y])[0]
        if xs.size < 2:
            continue
        gaps = np.nonzero(np.diff(xs) > 1)[0]
        for j in gaps:
            xa, xb = int(xs[j]), int(xs[j + 1])
            if xb - xa - 1 <= 0 or xb - xa - 1 > max_gap:
                continue
            sl = slice(xa + 1, xb)
            if float(psoft[y, sl].max()) < 0.30:
                continue                    # 缺口里没有人像 → 真实缺口/孤岛，不补
            fill[y, sl] = psoft[y, sl] < WATER_PERSON_KEEP
    if not bool(fill.any()):
        return gp, None
    gp = gp.copy()
    for k, g in enumerate(GROUPS):
        if k == gi or g[1] in SOFT_KEYS:
            continue
        gp[k][fill] = 0.0
    gp[gi][fill] = 1.0
    if log:
        log("  水面遮挡补全：%d 像素（人像周围漏检的水面）" % int(fill.sum()))
    return gp, fill


def _absorb_scene_islands(gp, conf=0.35, short=None):
    """把弱置信度的小碎块并进包围它的主要景物类（草坪里的阴影误判块、路面上的杂色块）。

    语义模型在低分辨率下会把大片草坪里的暗斑判成「地面道路」、把路面标线判成
    「岩石/草地」，在识别图上形成一个个套在大选区里的小框，草坪被切成好几块。规则：
      1. 只在景物类上做（人物材质软权重一根手指都不碰）；
      2. 每像素取概率最高的景物类（赢者通吃），低置信/其他类算未分配；
      3. 某连通块面积 < 画面 3%、自身平均置信度 < 0.70、且外圈环带 ≥55% 被同一个
         别的景物类包围 → 整块并进那个类（概率相加、自身清零）。
    强置信度的小物体（真实的小树、远岸草地）不会被并掉；但面积极小（<画面 0.2%）
    的碎点（草坪里的踏步石、路边小斑点，水面除外）只要外圈 ≥70% 被同一类包围，
    不看置信度直接并进去，保证「整片草坪就是一块」。
    """
    scene = [k for k, g in enumerate(GROUPS) if g[1] not in SOFT_KEYS and g[1] != "other"]
    any_scene = [k for k, g in enumerate(GROUPS) if g[1] not in SOFT_KEYS]
    other_k = GI.get("other", -1)
    if not scene:
        return gp
    H, W = gp.shape[1:]
    short = min(H, W) if short is None else short
    max_area = max(200, int(SCENE_ISLAND_MAX_AREA * H * W))
    tiny_area = max(40, int(SCENE_TINY_ABSORB_AREA * H * W))
    ring_r = max(2, int(round(SCENE_ISLAND_RING * short / 768.0)))
    gp = gp.copy()
    any_changed = False
    for _ in range(max(1, SCENE_ISLAND_PASSES)):
        arr = np.stack([gp[k] for k in any_scene])
        top = arr.argmax(0)
        topv = arr.max(0)
        lab = np.array(any_scene, dtype=np.int32)[top]
        lab = np.where((topv >= conf) & (lab != other_k), lab, -1)
        changed = False
        for gi in scene:
            m = lab == gi
            if not bool(m.any()):
                continue
            comps, n = _label_components(m)
            if n == 0:
                continue
            sizes = np.bincount(comps.ravel(), minlength=n + 1)
            y0s, y1s, x0s, x1s = _comp_bboxes(comps, n)
            pad = ring_r + 1
            for ci in range(1, n + 1):
                area = int(sizes[ci])
                if area < 12 or area > max_area:
                    continue
                cy0 = max(0, int(y0s[ci]) - pad); cy1 = min(H, int(y1s[ci]) + 1 + pad)
                cx0 = max(0, int(x0s[ci]) - pad); cx1 = min(W, int(x1s[ci]) + 1 + pad)
                sl = (slice(cy0, cy1), slice(cx0, cx1))
                comp = comps[sl] == ci
                gsub = gp[gi][sl]
                own_conf = float(gsub[comp].mean())
                is_tiny = area <= tiny_area and GROUPS[gi][1] != "water"
                if own_conf >= SCENE_ISLAND_MAX_CONF and not is_tiny:
                    continue                      # 自身够自信 → 真实小物体，不并
                lsub = lab[sl]
                ring = (dilate(comp.astype(np.float32), ring_r) > 0.5) & ~comp & (lsub >= 0)
                if not bool(ring.any()):
                    continue
                cnt = np.bincount(lsub[ring], minlength=len(GROUPS)).astype(np.float64)
                cnt[gi] = 0.0
                if other_k >= 0:
                    cnt[other_k] = 0.0
                dom = int(cnt.argmax())
                frac = float(cnt[dom] / max(1.0, float(ring.sum())))
                need = SCENE_TINY_MIN_SURR if is_tiny else SCENE_ISLAND_MIN_SURR
                if dom == gi or frac < need:
                    continue
                dsub = gp[dom][sl]
                dsub[comp] = np.clip(dsub[comp] + gsub[comp], 0.0, 1.0)
                gsub[comp] = 0.0
                changed = True
        if not changed:
            break
        any_changed = True
    return gp if any_changed else gp


def _drop_person_attached_bits(masks, short=None):
    """清掉人物边缘附着的极小地面/建筑碎块（真人像脚边那块"多余选区"）。

    语义模型常把婚纱/西装边缘几像素的褐色地面判成 ground/building，形成孤立小选区；
    这些像素本来就不参与调色，却会在识别图上多画一个框。规则只动 ground/building：
      面积 < 画面 0.3%，且外圈平均人物材质权重 ≥0.25、至少 25% 外圈像素贴着人物 → 清零。
    必须在 complete_masks 的形态学之后做：先清 gp 会被 close/fill 重新长回来。
    山体/水面/树木不碰，真实大块地面也不碰；不把像素塞给人物，直接留空保持原样。
    """
    keys = [k for k in ("ground", "building") if k in GI and GI[k] in masks]
    person = [masks[GI[k]] for k in SOFT_KEYS if k in GI and GI[k] in masks]
    if not keys or not person:
        return masks
    H, W = next(iter(masks.values())).shape
    short = min(H, W) if short is None else short
    max_area = max(40, int(PERSON_EDGE_BIT_AREA * H * W))
    ring_r = max(2, int(round(PERSON_EDGE_BIT_RING * short)))
    out = dict(masks)
    for key in keys:
        gi = GI[key]
        m = masks[gi]
        if float((m > 0.15).sum()) < 12:
            continue
        # 大块真实选区的羽化边缘不算碎块；小碎块即使峰值只有 0.49 也要清掉
        core_l, core_n = _label_components(m > 0.5)
        big_core = np.zeros((H, W), bool)
        if core_n:
            for ci in range(1, core_n + 1):
                c = core_l == ci
                if int(c.sum()) > max_area:
                    big_core |= c
        comps, n = _label_components(m > 0.15)
        for ci in range(1, n + 1):
            comp = comps == ci
            area = int(comp.sum())
            if area > max_area or (comp & big_core).any():
                continue
            ring = (dilate(comp.astype(np.float32), ring_r) > 0.5) & ~comp
            if not bool(ring.any()):
                continue
            pm = np.max(np.stack([p[ring] for p in person]), 0)
            if float(pm.mean()) >= PERSON_EDGE_BIT_PERSON \
                    and float((pm >= PERSON_EDGE_BIT_PERSON).mean()) >= PERSON_EDGE_BIT_FRAC:
                out[gi] = masks[gi].copy()
                out[gi][comp] = 0.0
    return out


def active_conf():
    """景物类的入选置信度门槛：Mask2Former 输出更锐利，用 0.50 把「拿不准」的区域
    （如被模型误认成 sand/ground 的实际水池池沿）直接留空、保持原样，不硬套错类；
    SegFormer 回退仍用 0.35。"""
    return 0.50 if _SEG.get("kind") in ("mask2former", "oneformer") else 0.35


def complete_masks(gp, conf=None, feather=True):
    """每类 → 完整选区（概率图 gp 为 (G,H,W)）。

    - 语义类（天空/山/水/…）：仍用低阈值 0.35 + 补缝 + 填洞 + 去孤点 + 羽化（v2 起就没问题）。
    - 材质类（皮肤/头发/白色织物/深色衣物）：**直接拿 gp 当软权重**。
      gp 在这里 = 抠图 alpha × 材质占比，本身已经抗锯齿；绝不能再二值化/闭运算/填洞，
      否则薄纱的半透明过渡会被抹平，发丝透明度也没了。
    """
    if conf is None:
        conf = active_conf()
    H, W = gp.shape[1:]
    short = min(H, W)
    # 景物类形态学收小（0.4%→0.25%）：避免闭运算吞掉细长山脊线、水岸线
    r = max(1, int(0.0025 * short))         # 补缝/闭运算半径 ≈ 短边 0.25%
    r2 = max(1, int(0.0015 * short))
    fill_r = max(2, int(0.006 * short), r)   # 填洞/补凹口半径收紧至短边 0.6%，保护细长湖岸线与山脊
    gp, _wprotect = _fill_water_behind_person(gp, conf)   # 补人像轮廓周围被语义模型漏掉的水面（矩形空洞）
    gp = _trim_water_protrusions(gp, conf, short, protect=_wprotect)   # 剪掉岸上的低置信水面误判块（先补后剪）
    gp = _merge_ground_into_rock(gp, conf, short)   # 远景山脚/远岸的地面并入岩石山体（山和地是一块）
    gp = _absorb_scene_islands(gp, conf, short)     # 弱置信小碎块并进包围它的景物类（草坪不再被切成几块）
    # 景物类赢者通吃：每像素只保留概率最高的景物类。以前各类独立按 0.35 阈值出掩膜，
    # 低置信的「幽灵概率」会在别的类里留下套娃小框（草坪里的地面/岩石碎块、路上的杂色块），
    # 叠加图就出现一堆碎选区。人物材质软权重不参与，保持半透明过渡。
    _scene_all = [k for k, g in enumerate(GROUPS) if g[1] not in SOFT_KEYS]
    _arr = np.stack([gp[k] for k in _scene_all])
    _topk = np.array(_scene_all, dtype=np.int32)[_arr.argmax(0)]
    for _k in _scene_all:
        gp[_k] = np.where(_topk == _k, gp[_k], 0.0).astype(np.float32)
    masks = {}
    raw_bin = {}
    for gi in range(len(GROUPS) - 1):
        key = GROUPS[gi][1]
        if key in SOFT_KEYS:
            m = np.clip(gp[gi], 0.0, 1.0).astype(np.float32)
            if float(m.sum()) < 16 or float(m.mean()) < 1e-4:
                continue
            masks[gi] = m
            continue
        m = (gp[gi] >= conf).astype(np.float32)
        if m.sum() < 16:
            continue
        m = close_mask(m, r)                 # 补断缝：裙子被拆成两截也能连上
        m = fill_holes(m, fill_r)            # 填洞/补凹口：整块内部不挖空
        m = m * (_box_count(m, r2) > 0.12 * (2 * r2 + 1) ** 2)   # 去远离主体的孤点
        if float(m.sum()) < 16:
            continue
        raw_bin[gi] = m
    # 场景类归属裁决（互斥分区）+ 统一羽化：
    # close/fill 会让相邻两类（山脊两侧的天空与山体、水岸两侧的水面与岩石）各自向对方多占几像素，
    # 旧版两类各自羽化 → 交界处两套权重重叠，B 引擎把两种映射结果加权平均，山脊出现一条蓝灰/粉色
    # 晕带（全分辨率下 30~50px）。这里先按原始概率把每个像素只判给一个类，再统一羽化：跨边界
    # Σw≡1、轮廓重合（w=0.5 就是两类概率相等的真实分界），后续全分辨率锐化不会产生双边/亮线。
    if raw_bin:
        gis = list(raw_bin.keys())
        best = np.full((H, W), -1, np.int32)
        best_p = np.full((H, W), -1.0, np.float32)
        for gi in gis:
            p = np.where(raw_bin[gi] > 0.5, gp[gi], -1.0).astype(np.float32)
            take = p > best_p
            best = np.where(take, gi, best)
            best_p = np.where(take, p, best_p)
        for gi in gis:
            own = (best == gi).astype(np.float32)
            if feather:
                own = np.clip(gaussian_blur(own, max(0.6, r * 0.7)), 0, 1)
            if own.mean() < 1e-4:
                continue
            masks[gi] = own.astype(np.float32)
    return _drop_person_attached_bits(masks, short)


def mask_owner(masks, thr=0.5):
    """每个像素归谁（重叠时给概率最高的那类），用来算"画面占比"不重复计"""
    ks = [k for k in masks if masks[k] is not None]
    if not ks:
        return {}
    st = np.stack([masks[k] for k in ks])
    top = st.max(0)
    idx = st.argmax(0)
    return {k: (idx == i) & (top > thr) for i, k in enumerate(ks)}


def mask_overlay(im, masks, fill=0.34):
    """识别叠加图：整块填色 + 描边，一眼看出选区有没有选全"""
    a = np.asarray(im, np.float32)
    H, W = a.shape[:2]
    acc = np.zeros((H, W, 3), np.float32)
    wsum = np.zeros((H, W), np.float32)
    for gi, m in masks.items():
        c = np.array(GROUPS[gi][4], np.float32)
        acc += m[..., None] * c
        wsum += m
    alpha = np.clip(wsum, 0, 1) * fill
    col = acc / np.maximum(wsum, 1e-3)[..., None]
    out = a * (1 - alpha[..., None]) + col * alpha[..., None]
    soft_ids = [gi for gi in masks if GROUPS[gi][1] in SOFT_KEYS]
    for gi, m in masks.items():
        if gi in soft_ids:
            continue
        b = (m > 0.5).astype(np.float32)
        edge = np.clip(b - erode(b, 1), 0, 1)
        out = np.where(edge[..., None] > 0.5, np.array(GROUPS[gi][4], np.float32) * 0.6 + 110, out)
    if soft_ids:
        # 人物：按「主导材质」画一张干净的分区图——外轮廓 + 材质交界各一条线，
        # 不再对每个软掩膜在 0.5 处的碎片/空洞各描一圈（薄纱、发丝细碎过渡会把叠加图搞花）。
        st = np.stack([masks[gi] for gi in soft_ids], 0).astype(np.float32)
        ssum = st.sum(0)
        lab = st.argmax(0).astype(np.int16) + 1          # 1..N 材质，0=非人物
        lab = np.where(ssum > 0.5, lab, 0)
        e = np.zeros((H, W), bool)
        dy = lab[1:, :] != lab[:-1, :]
        e[1:, :] |= dy; e[:-1, :] |= dy
        dx = lab[:, 1:] != lab[:, :-1]
        e[:, 1:] |= dx; e[:, :-1] |= dx
        e &= lab > 0
        if bool(e.any()):
            pal = np.zeros((len(soft_ids) + 1, 3), np.float32)
            for i, gi in enumerate(soft_ids):
                pal[i + 1] = np.array(GROUPS[gi][4], np.float32) * 0.55 + 118
            out = np.where(e[..., None], pal[np.clip(lab, 0, len(soft_ids))], out)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def _as_masks(x):
    """兼容：传进来的是概率图就现场完整化，是掩膜字典就直接用"""
    return x if isinstance(x, dict) else complete_masks(x)


# ----------------------------------------------------------------------
# 五、模型加载（语义分割 + 人像材质解析 + 人物抠图）
# ----------------------------------------------------------------------
_SEG = {}
_SEG_LOCK = threading.Lock()
_CLO = {}
_MAT = {}
_DEV = {"cuda": None}


def _torch_dev():
    try:
        import torch
        if _DEV["cuda"] is None:
            _DEV["cuda"] = bool(torch.cuda.is_available())
        return "cuda" if _DEV["cuda"] else "cpu"
    except Exception:
        return "cpu"


def _cpu_fallback():
    _DEV["cuda"] = False


def seg_available():
    try:
        import torch          # noqa: F401
        from transformers import SegformerImageProcessor  # noqa: F401
        return True
    except Exception:
        return False


def _seg_gmap(model):
    """ADE20K 150 类 → 内部 9 个语义组的映射表（SegFormer / Mask2Former 通用）"""
    gmap = np.full(len(model.config.id2label), SEM_OTHER, dtype=np.int64)
    for i, lab in model.config.id2label.items():
        syns = [s.strip().lower() for s in str(lab).split(",")]
        for si, key in enumerate(SEM_KEYS):
            if key == "other":
                continue
            if any(s in SEM_KEYWORDS[key] for s in syns):
                gmap[int(i)] = si
                break
    return gmap


def _load_seg(log=print):
    with _SEG_LOCK:
        if "model" in _SEG:
            return _SEG["proc"], _SEG["model"], _SEG["gmap"]
        try:
            import torch          # noqa: F401
        except ImportError as e:
            raise RuntimeError("AI 组件还没装（缺 %s）。点界面上的「一键安装 AI 组件」，"
                               "或双击 1_安装.bat。" % getattr(e, "name", "torch/transformers"))
        # ⓪ 首选：本地 OneFormer (Swin-L, ADE20K semantic) —— 2026-12-19 基准实测：
        #   景物探针准确率与 Mask2Former 持平（38/43），虚化/非景物背景误判 0/6 → 5/6，
        #   耗时 0.64s vs 1.25s，显存 1.87GB vs 3.35GB。ZONE_SEG_BACKEND=mask2former 可强制回旧模型。
        if SEG_BACKEND in ("", "auto", "oneformer"):
            op = _model_local(OF_DIR)
            if not op:
                # 新用户首次运行：本地没有就自动下载（hf-mirror 直链，约 840MB；失败回退备用模型）
                try:
                    log("首次使用：下载识别模型 OneFormer (Swin-L, ADE20K，约 840MB)……")
                    _download_hf_direct(ONEFORMER_HF, os.path.join(MODEL_DIR, OF_DIR), ONEFORMER_FILES, log)
                    op = _model_local(OF_DIR)
                except Exception as e:
                    log("  OneFormer 下载失败（%s：%s），改用备用识别模型" % (type(e).__name__, str(e)[:80]))
            if op:
                try:
                    from transformers import OneFormerProcessor, OneFormerForUniversalSegmentation
                    log("加载识别模型：OneFormer (Swin-L, ADE20K 语义分割，本地 %s)" % OF_DIR)
                    proc = OneFormerProcessor.from_pretrained(op)
                    model = OneFormerForUniversalSegmentation.from_pretrained(op)
                    model.eval().to(_torch_dev())
                    gmap = _seg_gmap(model)
                    _SEG.update(proc=proc, model=model, gmap=gmap, kind="oneformer")
                    return proc, model, gmap
                except Exception as e:
                    log("  OneFormer 没加载成功（%s：%s），回退 Mask2Former" % (type(e).__name__, str(e)[:80]))
        # ① 回退：本地 Mask2Former (Swin-B, ADE20K semantic)
        mp = None if SEG_BACKEND == "segformer" else _model_local(M2F_DIR)
        if mp:
            try:
                from transformers import Mask2FormerImageProcessor, Mask2FormerForUniversalSegmentation
                log("加载识别模型：Mask2Former (Swin-B, ADE20K 语义分割，本地 %s)" % M2F_DIR)
                proc = Mask2FormerImageProcessor.from_pretrained(mp)
                model = Mask2FormerForUniversalSegmentation.from_pretrained(mp)
                model.eval().to(_torch_dev())
                gmap = _seg_gmap(model)
                _SEG.update(proc=proc, model=model, gmap=gmap, kind="mask2former")
                return proc, model, gmap
            except Exception as e:
                log("  Mask2Former 没加载成功（%s：%s），回退 SegFormer" % (type(e).__name__, str(e)[:80]))
        # ② 回退：SegFormer (b2 → b0，可用 ZONE_SEG_MODEL 覆盖顺序)
        try:
            from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
        except ImportError as e:
            raise RuntimeError("AI 组件还没装（缺 %s）。" % getattr(e, "name", "transformers"))
        last = None
        names = list(MODEL_NAMES)
        extra = os.environ.get("ZONE_SEG_MODEL", "").strip()
        if extra:
            names = [x.strip() for x in extra.split(",") if x.strip()] + names
            log("  检测到 ZONE_SEG_MODEL：优先尝试 %s（失败会回退默认模型）" % extra)
        for name in names:
            try:
                log("加载识别模型：%s" % name)
                proc = SegformerImageProcessor.from_pretrained(name)
                model = SegformerForSemanticSegmentation.from_pretrained(name)
                model.eval().to(_torch_dev())
                break
            except Exception as e:
                last = e
                log("  这个模型没加载成功（%s），换备用的……" % type(e).__name__)
        else:
            raise RuntimeError("模型下载失败（多半是网络问题）：%s\n"
                               "可以先开代理，或设置环境变量 HF_ENDPOINT 换镜像。" % last)
        gmap = _seg_gmap(model)
        _SEG.update(proc=proc, model=model, gmap=gmap, kind="segformer")
        return proc, model, gmap


def _model_local(sub):
    p = os.path.join(MODEL_DIR, sub)
    if not os.path.isdir(p):
        return None
    names = set(os.listdir(p))
    has_cfg = "config.json" in names
    def _big(n):
        try:
            return os.path.isfile(os.path.join(p, n)) and os.path.getsize(os.path.join(p, n)) > 1_000_000
        except Exception:
            return False
    has_w = _big("model.safetensors") or _big("pytorch_model.bin")   # 过滤限流错误页等假文件
    if not (has_cfg and has_w):
        return None
    if str(sub).startswith("birefnet"):
        # BiRefNet 是 trust_remote_code 模型：本地目录还必须有 birefnet.py（架构代码）
        return p if "birefnet.py" in names else None
    return p if "preprocessor_config.json" in names else None


def _download_modelscope(repo, dest, log=print):
    """HuggingFace 拉不动时走 ModelScope（国内快）：按固定文件名直链下载"""
    import urllib.request
    os.makedirs(dest, exist_ok=True)
    for f in ("config.json", "preprocessor_config.json", "model.safetensors"):
        url = "https://www.modelscope.cn/models/%s/resolve/master/%s" % (repo, f)
        tmp = os.path.join(dest, f + ".part")
        log("  ModelScope 下载 %s/%s ……" % (repo, f))
        with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as w:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                w.write(chunk)
        os.replace(tmp, os.path.join(dest, f))


def _download_hf_direct(hf_name, dest, files, log=print):
    """从 HF 镜像直链下载到 dest（curl/urllib 流式，避开 snapshot_download 在镜像上的挂起）。"""
    import urllib.request
    os.makedirs(dest, exist_ok=True)
    endpoint = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
    for f in files:
        out = os.path.join(dest, f)
        if os.path.isfile(out) and os.path.getsize(out) > 0:
            continue
        url = "%s/%s/resolve/main/%s" % (endpoint, hf_name, f)
        tmp = out + ".part"
        log("  下载 %s/%s ……" % (hf_name, f))
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as w:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    w.write(chunk)
            sz = os.path.getsize(tmp)
            if f.endswith((".safetensors", "pytorch_model.bin")) and sz < 1_000_000:
                raise RuntimeError("权重文件异常（仅 %d 字节，可能被镜像限流）" % sz)
            if sz < 16:
                raise RuntimeError("文件异常（仅 %d 字节）" % sz)
        except Exception:
            try:
                os.remove(tmp)
            except Exception:
                pass
            raise
        os.replace(tmp, out)
    return dest


def _resolve_model(sub, hf_name, ms_repo, log=print):
    """本地 模型/ 目录优先；其次 HuggingFace；最后 ModelScope 下载到 模型/<sub>"""
    p = _model_local(sub)
    if p:
        return p
    if str(sub).startswith("birefnet"):
        # BiRefNet 是 trust_remote_code 仓库（无 preprocessor_config），直接下到 模型/<sub>
        # 方便复用本地缓存；下载失败由调用方换 lite 或回退 ViTMatte。
        d = os.path.join(MODEL_DIR, sub)
        _download_hf_direct(hf_name, d,
                            ("BiRefNet_config.py", "birefnet.py", "config.json", "model.safetensors"), log)
        return d
    pats = ["*.json", "model.safetensors", "pytorch_model.bin"]
    try:
        from huggingface_hub import snapshot_download
        return snapshot_download(hf_name, allow_patterns=pats)
    except Exception as e:
        log("  从 HuggingFace 下载 %s 失败（%s），改从 ModelScope 下载到 模型/%s ……" % (hf_name, type(e).__name__, sub))
        d = os.path.join(MODEL_DIR, sub)
        _download_modelscope(ms_repo, d, log)
        return d


def _load_clothes(log=print):
    with _SEG_LOCK:
        if "model" in _CLO:
            return _CLO["proc"], _CLO["model"], _CLO["sets"]
        try:
            from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
        except ImportError as e:
            raise RuntimeError("缺 transformers（%s）" % e)
        log("加载人像材质解析模型：segformer_b2_clothes")
        path = _resolve_model("clothes", "mattmdjaga/segformer_b2_clothes",
                              "shiertier/ComfyUI-segformer_b2_clothes", log)
        proc = SegformerImageProcessor.from_pretrained(path)
        model = SegformerForSemanticSegmentation.from_pretrained(path)
        model.eval().to(_torch_dev())
        sets = {"skin": [], "hair": [], "cloth": [], "shoes": [], "bg": []}
        for k, lab in model.config.id2label.items():
            i, l = int(k), str(lab).lower()
            if "background" in l:
                sets["bg"].append(i)
            elif "shoe" in l or "boot" in l:
                sets["shoes"].append(i)          # 鞋子独立成类（不混进衣物）
            elif any(w in l for w in ("face", "arm", "leg", "skin")):
                sets["skin"].append(i)
            elif "hair" in l:
                sets["hair"].append(i)
            else:
                sets["cloth"].append(i)          # 上衣/裙/裤/包/帽/围巾/腰带/墨镜/袜子
        _CLO.update(proc=proc, model=model, sets=sets)
        return proc, model, sets


def _load_matte(log=print):
    with _SEG_LOCK:
        if "model" in _MAT:
            return _MAT["proc"], _MAT["model"]
        try:
            from transformers import VitMatteImageProcessor, VitMatteForImageMatting
        except ImportError as e:
            raise RuntimeError("缺 transformers / VitMatte（%s）" % e)
        log("加载人物抠图模型：vitmatte-small-composition-1k（首次约 100MB）")
        path = _resolve_model("vitmatte", "hustvl/vitmatte-small-composition-1k",
                              "hustvl/vitmatte-small-composition-1k", log)
        proc = VitMatteImageProcessor.from_pretrained(path)
        model = VitMatteForImageMatting.from_pretrained(path)
        model.eval().to(_torch_dev())
        _MAT.update(proc=proc, model=model)
        return proc, model


SEG_SHORT_SIDE = int(os.environ.get("ZONE_SEG_SHORT", "1024"))   # SegFormer 回退路径：提高输入细节，改善物体轮廓
CLOTH_SHORT_SIDE = int(os.environ.get("ZONE_CLOTH_SHORT", "1280"))  # 提高人物材质解析分辨率，改善头发/衣料边界
SEG_MAX_LONG = int(os.environ.get("ZONE_SEG_MAX_LONG", "1792"))  # 长边上限，控制高分辨率推理内存
SEG_REFINE = True         # 用原图边缘把粗糙的选区概率"吸附"到真实轮廓上（只用于语义类）
# 语义分割首选 Mask2Former (Swin-B, ADE20K semantic)：对「同一片草地在阴影里被切成几块」
# 这类 stuff 一致性远好于 SegFormer-B2；模型放本地 模型/mask2former_ade 即自动启用，
# 没有/加载失败时回退原 SegFormer 流程。ZONE_SEG_BACKEND=segformer 可强制走旧模型。
M2F_DIR = "mask2former_ade"
OF_DIR = "oneformer_ade_large"      # OneFormer (Swin-L, ADE20K semantic)：存在即优先于 Mask2Former
ONEFORMER_HF = "shi-labs/oneformer_ade20k_swin_large"   # 本地没有时自动下载（MIT）
ONEFORMER_FILES = ("config.json", "preprocessor_config.json", "pytorch_model.bin",
                   "merges.txt", "vocab.json", "special_tokens_map.json", "tokenizer_config.json")
M2F_SHORT_SIDE = int(os.environ.get("ZONE_M2F_SHORT", "1280"))
M2F_MAX_LONG = int(os.environ.get("ZONE_M2F_MAX_LONG", "2048"))
M2F_TEMP = 10.0           # 分组前对 ADE 类得分做 softmax 的温度（10 ≈ 置信度分布自然）
SEG_BACKEND = os.environ.get("ZONE_SEG_BACKEND", "").strip().lower()
_IMNET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_IMNET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def _aspect_tensor(im, short=SEG_SHORT_SIDE, max_long=SEG_MAX_LONG):
    """保持原图长宽比缩到短边=short（旧做法压成 512×512 正方形，竖构图会被拉扁）"""
    import torch
    W, H = im.size
    k = short / float(min(W, H))
    nw, nh = W * k, H * k
    if max(nw, nh) > max_long:
        s = max_long / max(nw, nh)
        nw, nh = nw * s, nh * s
    nw = max(64, int(round(nw / 32.0)) * 32)
    nh = max(64, int(round(nh / 32.0)) * 32)
    a = np.asarray(im.resize((nw, nh), Image.BILINEAR), dtype=np.float32) / 255.0
    a = (a - _IMNET_MEAN) / _IMNET_STD
    return torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1)))[None]


def _m2f_target_size(W, H):
    """Mask2Former 输入尺寸：短边 M2F_SHORT_SIDE、长边不超 M2F_MAX_LONG，宽高对齐 32。
    （Mask2Former 支持任意 32 倍尺寸；保持长宽比竖构图不被压扁）"""
    k = M2F_SHORT_SIDE / float(min(W, H))
    nw, nh = W * k, H * k
    if max(nw, nh) > M2F_MAX_LONG:
        sc = M2F_MAX_LONG / max(nw, nh)
        nw, nh = nw * sc, nh * sc
    nw = max(64, int(round(nw / 32.0)) * 32)
    nh = max(64, int(round(nh / 32.0)) * 32)
    return int(nw), int(nh)


def _m2f_probs_keep_aspect(im, model, gmap):
    """Mask2Former 语义分割 → 内部 9 组概率 (1,9,h,w)（CPU 张量）。

    Mask2Former 输出 150 个 ADE 类各自独立的「类概率×掩膜」得分，不是归一化分布：
    先把**只映射到有效景物组**的类得分做像素级 softmax（温度 M2F_TEMP），再按组求和；
    「其他」类不参与竞争（否则上百个小类相加会把 other 顶成最高，挖出空洞）。
    左右翻转平均一次，边界更稳。
    """
    import torch
    proc = _SEG["proc"]
    W, H = im.size
    nw, nh = _m2f_target_size(W, H)
    inputs = proc(images=im, return_tensors="pt", size={"height": nh, "width": nw})
    valid = np.array([g != SEM_OTHER for g in gmap], dtype=bool)
    valid_t = torch.from_numpy(valid)
    gv = torch.from_numpy(np.asarray(gmap, dtype=np.int64)[valid])
    gp = None
    for attempt in range(2):
        dev = _torch_dev() if attempt == 0 else "cpu"
        try:
            with torch.no_grad():
                xd = {k: v.to(dev) for k, v in inputs.items()}
                def _sem(inp):
                    out = model(**inp)
                    mc = out.class_queries_logits.softmax(-1)[..., :-1]
                    mp = out.masks_queries_logits.sigmoid()
                    return torch.einsum("bqc,bqhw->bchw", mc, mp)
                sem = _sem(xd)
                xf = dict(xd)
                xf["pixel_values"] = torch.flip(xd["pixel_values"], dims=[3])
                sem = (sem + torch.flip(_sem(xf), dims=[3])) * 0.5
                sem = sem[0].float().cpu()
                sel = sem[valid_t]
                prob = torch.softmax(sel * float(M2F_TEMP), dim=0)
                g = torch.zeros(1, len(SEM_KEYS), prob.shape[1], prob.shape[2])
                for si in range(len(SEM_KEYS)):
                    m = gv == si
                    if bool(m.any()):
                        g[0, si] = prob[m].sum(0)
                gp = g
            break
        except RuntimeError:
            if attempt == 0 and _torch_dev() == "cuda":
                _cpu_fallback()
                model.to("cpu")
                continue
            raise
    return gp


def _of_probs_keep_aspect(im, model, gmap):
    """OneFormer 语义分割 → 内部 9 组概率 (1,9,h,w)（CPU 张量）。

    口径与 _m2f_probs_keep_aspect 完全一致：只在映射到有效景物组的类得分上做像素级 softmax
    （温度 M2F_TEMP），再按组求和；左右翻转平均一次。OneFormer 需要 task_inputs=["semantic"]，
    且 class_queries_logits 可能带/不带 null 类（150 或 151 列），两种都兼容。
    """
    import torch
    proc = _SEG["proc"]
    inputs = proc(images=im, task_inputs=["semantic"], return_tensors="pt")
    valid = np.array([g != SEM_OTHER for g in gmap], dtype=bool)
    valid_t = torch.from_numpy(valid)
    gv = torch.from_numpy(np.asarray(gmap, dtype=np.int64)[valid])
    nlab = int(getattr(model.config, "num_labels", len(gmap)))
    gp = None
    for attempt in range(2):
        dev = _torch_dev() if attempt == 0 else "cpu"
        try:
            with torch.no_grad():
                xd = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in inputs.items()}

                def _sem(inp):
                    out = model(**inp)
                    logits = out.class_queries_logits.float()
                    if logits.shape[-1] == nlab + 1:
                        mc = logits.softmax(-1)[..., :-1]
                    elif logits.shape[-1] == nlab:
                        mc = logits.softmax(-1)
                    else:
                        mc = logits.softmax(-1)[..., :nlab]
                    mp = out.masks_queries_logits.float().sigmoid()
                    return torch.einsum("bqc,bqhw->bchw", mc, mp)

                sem = _sem(xd)
                xf = dict(xd)
                xf["pixel_values"] = torch.flip(xd["pixel_values"], dims=[3])
                sem = (sem + torch.flip(_sem(xf), dims=[3])) * 0.5
                sem = sem[0].float().cpu()
                sel = sem[valid_t]
                prob = torch.softmax(sel * float(M2F_TEMP), dim=0)
                g = torch.zeros(1, len(SEM_KEYS), prob.shape[1], prob.shape[2])
                for si in range(len(SEM_KEYS)):
                    m = gv == si
                    if bool(m.any()):
                        g[0, si] = prob[m].sum(0)
                gp = g
            break
        except RuntimeError:
            if attempt == 0 and _torch_dev() == "cuda":
                _cpu_fallback()
                model.to("cpu")
                continue
            raise
    return gp


def _seg_probs_keep_aspect(im, model, gmap):
    """保持长宽比 + 左右翻转平均 → 分组概率 (1,G,h,w)（CPU 张量）"""
    kind = _SEG.get("kind")
    if kind == "oneformer":
        return _of_probs_keep_aspect(im, model, gmap)
    if kind == "mask2former":
        return _m2f_probs_keep_aspect(im, model, gmap)
    import torch
    x = _aspect_tensor(im, short=SEG_SHORT_SIDE, max_long=SEG_MAX_LONG)
    gp = None
    for attempt in range(2):
        dev = _torch_dev() if attempt == 0 else "cpu"
        try:
            with torch.no_grad():
                xd = x.to(dev)
                l1 = model(pixel_values=xd).logits.float().cpu()
                l2 = model(pixel_values=torch.flip(xd, dims=[3])).logits.float().cpu()
                probs = torch.softmax((l1 + torch.flip(l2, dims=[3])) / 2.0, dim=1)
            gp = torch.zeros(1, len(SEM_KEYS), probs.shape[2], probs.shape[3])
            gp.index_add_(1, torch.from_numpy(gmap), probs)
            break
        except RuntimeError:
            if attempt == 0 and _torch_dev() == "cuda":
                _cpu_fallback()
                model.to("cpu")
                continue
            raise
    return gp


def refine_probs(gp, im, r=None, eps=1e-3):
    """边缘吸附：模型只输出 1/4 分辨率，放大后选区边缘是糊的、台阶状的。
    用原图（灰度）当引导做引导滤波，让概率的边缘贴着照片里真实的明暗边界。
    处理后每个像素各类概率重新归一（和=1）。"""
    G, H, W = gp.shape
    g = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
    if r is None:
        r = max(3, int(0.006 * max(H, W)))
    out = np.empty_like(gp)
    for i in range(G):
        if float(gp[i].max()) < 0.05:
            out[i] = 0.0
            continue
        out[i] = np.clip(guided_filter(g, gp[i], r=r, eps=eps), 0.0, 1.0)
    s = out.sum(0, keepdims=True)
    return (out / np.maximum(s, 1e-6)).astype(np.float32)


def _seg_person_prob(im, log=print):
    """语义 9 类概率 (9,H,W) float32（未吸附）；person 行是粗的先验"""
    import torch
    proc, model, gmap = _load_seg(log)
    W, H = im.size
    gp = None
    try:
        gp = _seg_probs_keep_aspect(im, model, gmap)
    except Exception as e:           # 新路径出任何问题都退回旧做法，保证能用
        log("  保持比例识别没成功（%s），改用标准预处理" % type(e).__name__)
    if gp is None and _SEG.get("kind") in ("mask2former", "oneformer"):
        raise RuntimeError("语义分割（%s）没跑成" % _SEG.get("kind"))
    if gp is None:
        inputs = proc(images=im, return_tensors="pt")
        for attempt in range(2):
            dev = _torch_dev() if attempt == 0 else "cpu"
            try:
                with torch.no_grad():
                    logits = model(**{k: v.to(dev) for k, v in inputs.items()}).logits.float().cpu()
                    probs = torch.softmax(logits, dim=1)
                gp = torch.zeros(1, len(SEM_KEYS), probs.shape[2], probs.shape[3])
                gp.index_add_(1, torch.from_numpy(gmap), probs)
                break
            except RuntimeError:
                if attempt == 0 and _torch_dev() == "cuda":
                    _cpu_fallback()
                    model.to("cpu")
                    continue
                raise
    gp = torch.nn.functional.interpolate(gp, size=(H, W), mode="bilinear", align_corners=False)
    return gp[0].numpy().astype(np.float32)


def _fit_alpha(a, H, W):
    """把抠图输出对齐回 (H,W)。

    ViTMatte 处理器只在右/下补边到 32 的倍数（不缩放），raw alpha 是补边后的尺寸；
    直接 interpolate 回 (H,W) 会把整幅人物挤向左上（右缘最多差约一个补边宽度）。
    有补边就裁掉；只有真出现缩小的情况才退回插值。"""
    a = np.asarray(a, np.float32)
    ah, aw = a.shape[0], a.shape[1]
    if ah >= H and aw >= W:
        return np.clip(a[:H, :W], 0.0, 1.0).astype(np.float32)
    import torch
    import torch.nn.functional as F
    out = F.interpolate(torch.from_numpy(a)[None, None], size=(H, W),
                        mode="bilinear", align_corners=False)[0, 0].numpy()
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _matte_alpha(im, p_person, log=print):
    """ViTMatte：用语义概率造 trimap（向内收 R 像素作确定前景、向外扩 R 作确定背景，
    中间一条交给抠图模型），输出 (H,W) 的 alpha。发丝/薄纱的透明度就是 alpha。"""
    import torch
    import torch.nn.functional as F
    proc, model = _load_matte(log)
    H, W = p_person.shape
    short = min(H, W)
    R = max(4, int(round(0.006 * short)))
    fg = (p_person > 0.5).astype(np.float32)
    fg_seed = erode(fg, R) > 0.5
    bg_seed = dilate(fg, R) < 0.5
    if int(fg_seed.sum()) < 16:
        return None
    tri = np.full((H, W), 128, np.uint8)
    tri[bg_seed] = 0
    tri[fg_seed] = 255
    inp = proc(images=[im], trimaps=[Image.fromarray(tri, "L")], return_tensors="pt")
    x = inp["pixel_values"]
    a = None
    for attempt in range(2):
        dev = _torch_dev() if attempt == 0 else "cpu"
        try:
            with torch.no_grad():
                a = model(pixel_values=x.to(dev)).alphas[0, 0].float().cpu()
            break
        except RuntimeError:
            if attempt == 0 and _torch_dev() == "cuda":
                _cpu_fallback()
                model.to("cpu")
                continue
            raise
    # 处理器把图在右/下补边到 32 的倍数（不缩放），raw alpha 是补边后的尺寸。
    # 直接 interpolate 回 (H,W) 会把整幅人物挤向左上（最右差 ~22px）。
    return _fit_alpha(a.numpy(), H, W)


# ----------------------------------------------------------------------
# 五·一、BiRefNet-matting 独立前向抠图（首选；失败回退 BiRefNet_lite → ViTMatte）
#   · 直接出整图前景软 alpha，不再依赖语义 person 框造 trimap；
#   · 输入长边 ≤ BIREFNET_MAX_LONG（默认 1024）且宽高对齐 32 倍数，RTX 5060 8GB 稳定；
#   · 输出用双线性对齐回原图 (H, W)，0~1 浮点软 alpha，保留发丝/婚纱薄纱半透明过渡。
# ----------------------------------------------------------------------
BIREFNET_MODELS = (
    ("birefnet_matting", "ZhengPeng7/BiRefNet-matting"),
    ("birefnet_lite_matting", "ZhengPeng7/BiRefNet_lite-matting"),
)
BIREFNET_MAX_LONG = int(os.environ.get("ZONE_MATTE_LONG", "2048"))   # 抠图输入长边上限（工作图≤1920 时基本原生分辨率）
BIREFNET_MULT = 32           # BiRefNet 要求高宽为 32 的倍数
_BIREF = {}


def birefnet_input_size(W, H, max_long=None, mult=BIREFNET_MULT):
    """保持长宽比缩放，长边 ≤ max_long，宽高向上对齐到 mult 的倍数。"""
    max_long = int(max_long or BIREFNET_MAX_LONG)
    k = min(1.0, float(max_long) / float(max(W, H)))
    nw = int(round(W * k)); nh = int(round(H * k))
    nw = max(mult, (nw + mult - 1) // mult * mult)
    nh = max(mult, (nh + mult - 1) // mult * mult)
    return int(nw), int(nh)


def _birefnet_prep(im):
    """PIL 图 → BiRefNet 输入张量 (1,3,nh,nw)：缩放到工作分辨率、ImageNet 归一化。"""
    import torch
    W, H = im.size
    nw, nh = birefnet_input_size(W, H)
    resample = getattr(Image, "Resampling", Image).BICUBIC
    arr = np.asarray(im.convert("RGB").resize((nw, nh), resample), np.float32) / 255.0
    x = (arr - _IMNET_MEAN) / _IMNET_STD
    t = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))).unsqueeze(0).float()
    return t, (nw, nh)


def _load_birefnet(log=print):
    """加载独立抠图模型：BiRefNet-matting → BiRefNet_lite-matting；都失败返回 None。

    缓存于 _BIREF（成功/失败都记住，避免每次重复下载或反复报错）。
    """
    with _SEG_LOCK:
        if "model" in _BIREF:
            return _BIREF["model"]
        if _BIREF.get("failed"):
            return None
        try:
            import torch          # noqa: F401
            from transformers import AutoModelForImageSegmentation
        except Exception as e:
            log("  BiRefNet 不可用（%s），人物抠图回退 ViTMatte" % e)
            _BIREF["failed"] = True
            return None
        # 先只用本地已有模型（birefnet_matting > birefnet_lite_matting）；
        # 本地都没有时才按优先级走 _resolve_model 下载（避免先卡在 885MB 下载上）。
        cands = []
        for sub, hf in BIREFNET_MODELS:
            p = _model_local(sub)
            if p:
                cands.append((sub, hf, p))
        if not cands:
            for sub, hf in BIREFNET_MODELS:
                try:
                    cands.append((sub, hf, _resolve_model(sub, hf, hf, log)))
                except Exception as e:
                    log("  %s 下载失败（%s：%s），换下一个……" % (hf, type(e).__name__, str(e)[:100]))
        last = None
        for sub, hf, path in cands:
            try:
                log("加载人物抠图模型：%s（BiRefNet 独立前向，长边≤%d）" % (hf, BIREFNET_MAX_LONG))
                model = AutoModelForImageSegmentation.from_pretrained(path, trust_remote_code=True)
                model.eval()
                dev = _torch_dev()
                model.to(dev)
                _BIREF.update(model=model, name=hf, device=dev, path=path)
                return model
            except Exception as e:
                last = e
                log("  %s 加载失败（%s：%s），换下一个……" % (hf, type(e).__name__, str(e)[:100]))
                try:
                    import torch, gc
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
        _BIREF["failed"] = True
        log("  BiRefNet 均不可用（%s），人物抠图回退 ViTMatte" % (type(last).__name__ if last else "未知"))
        return None


def _birefnet_alpha(im, log=print):
    """BiRefNet 独立前向 → (H,W) 0~1 浮点软 alpha。不可用/失败返回 None（由调用方回退 ViTMatte）。"""
    model = _load_birefnet(log)
    if model is None:
        return None
    import torch
    import torch.nn.functional as F
    W, H = im.size
    x, (nw, nh) = _birefnet_prep(im)
    dev0 = _BIREF.get("device", _torch_dev())
    out = None
    for attempt in range(2):
        dev = dev0 if attempt == 0 else "cpu"
        try:
            with torch.no_grad():
                xd = x.to(dev)
                try:
                    mdt = next(model.parameters()).dtype   # 权重可能是 fp16（BiRefNet 常见）
                    if xd.dtype != mdt:
                        xd = xd.to(mdt)
                except Exception:
                    pass
                out = model(xd)
            break
        except RuntimeError as e:
            if attempt == 0 and dev == "cuda":
                # 显存不足/算子失败 → 该模型退回 CPU 推理（不动其他模型的 CUDA 设备状态）
                log("  BiRefNet CUDA 推理失败（%s），回退 CPU 推理" % str(e)[:80])
                _BIREF["device"] = "cpu"
                try:
                    model.to("cpu")
                    model.float()          # CPU 上 fp16 算子支持差，转 fp32 稳定
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                continue
            log("  BiRefNet 推理失败（%s：%s），回退 ViTMatte" % (type(e).__name__, str(e)[:80]))
            return None
        except Exception as e:
            log("  BiRefNet 推理异常（%s：%s），回退 ViTMatte" % (type(e).__name__, str(e)[:80]))
            return None
    try:
        # 输出解码：不同版本可能返回 list(多尺度) / tuple / dict / 张量
        if isinstance(out, dict):
            out = out.get("logits", out)
        if isinstance(out, (list, tuple)):
            out = out[-1]
        if not torch.is_tensor(out):
            log("  BiRefNet 输出格式不认识（%s），回退 ViTMatte" % type(out).__name__)
            return None
        out = out.float()
        if out.ndim == 4:
            out = out[0, 0] if out.shape[1] == 1 else out[0].mean(0)
        elif out.ndim == 3:
            out = out[0]
        a = torch.sigmoid(out)
        a = F.interpolate(a[None, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0]
        alpha = a.clamp(0.0, 1.0).cpu().numpy().astype(np.float32)
    except Exception as e:
        log("  BiRefNet 输出解码失败（%s：%s），回退 ViTMatte" % (type(e).__name__, str(e)[:80]))
        return None
    finally:
        # 释放中间张量/显存（输出已拷回 CPU）
        del x
        try:
            if dev0 == "cuda" or _BIREF.get("device") == "cuda":
                torch.cuda.empty_cache()
        except Exception:
            pass
    if alpha.shape != (H, W):
        alpha = _fit_alpha(alpha, H, W)
    return np.clip(alpha, 0.0, 1.0).astype(np.float32)


def _foreground_alpha(im, p_person, log=print):
    """前景软 alpha 统一入口：BiRefNet（独立前向）→ 失败回退 ViTMatte（原 trimap 流程）。"""
    try:
        a = _birefnet_alpha(im, log)
        if a is not None:
            return a, "birefnet"
    except Exception as e:
        log("  BiRefNet 抠图没跑成（%s：%s），回退 ViTMatte" % (type(e).__name__, str(e)[:100]))
    try:
        a = _matte_alpha(im, p_person, log)
        if a is not None:
            return a, "vitmatte"
    except Exception as e:
        log("  抠图模型没跑成（%s：%s），人物边缘回退为语义概率" % (type(e).__name__, e))
    return None, None


def _clothes_probs(im, log=print):
    """人像解析 18 类概率 (C,H,W)（短边 512，保持长宽比）"""
    import torch
    import torch.nn.functional as F
    proc, model, sets = _load_clothes(log)
    W, H = im.size
    x = _aspect_tensor(im, short=CLOTH_SHORT_SIDE)
    pr = None
    for attempt in range(2):
        dev = _torch_dev() if attempt == 0 else "cpu"
        try:
            with torch.no_grad():
                logits = model(pixel_values=x.to(dev)).logits.float().cpu()
                pr = torch.softmax(logits, dim=1)
            break
        except RuntimeError:
            if attempt == 0 and _torch_dev() == "cuda":
                _cpu_fallback()
                model.to("cpu")
                continue
            raise
    pr = F.interpolate(pr, size=(H, W), mode="bilinear", align_corners=False)[0].numpy()
    return pr, sets


CLOTH_LIGHT_ZONE = 4.5    # 深浅织物分界：zone 4.5 ≈ 反射率 12.7%（在它上方算白色/浅色织物）


def _parse_shares(im, zone, log=print):
    """人像解析 → 五种材质（皮肤/头发/白色织物/深色衣物/鞋子）的占比（每像素和为 1，不含背景）。

    深浅织物怎么分：先看每个衣物类别的整体亮度；只有当一个类别横跨分界线两端
    （p10 < 4.5 < p90，比如"上衣"里既有白衬衣又有黑西装）才在该类别内部逐像素软分，
    否则整类归浅或归深。这样"婚纱的暗边/薄纱"不会被误判成深色衣物。
    """
    pr, sets = _clothes_probs(im, log)
    C = pr.shape[0]
    T = CLOTH_LIGHT_ZONE
    out = {k: np.zeros_like(pr[0]) for k in MATERIAL_KEYS}
    cloth = set(sets["cloth"])
    shoes = set(sets.get("shoes", ()))
    for i in range(C):
        if i in sets["bg"]:
            continue
        if i in sets["skin"]:
            out["skin"] += pr[i]
        elif i in sets["hair"]:
            out["hair"] += pr[i]
        elif i in shoes:
            out["shoes"] += pr[i]          # 鞋子单独一类：不参与深浅织物划分
        elif i in cloth:
            sel = pr[i] > 0.5
            if int(sel.sum()) < 50:
                out["dark_cloth"] += pr[i]       # 面积太小（墨镜/腰带…）按深色处理
                continue
            zt = zone[sel]
            p10, p90 = np.percentile(zt, [10, 90])
            if p10 < T < p90:
                g = _smoothstep(zone, T - 0.4, T + 0.4)
                out["light_cloth"] += pr[i] * g
                out["dark_cloth"] += pr[i] * (1 - g)
            elif float(np.median(zt)) >= T:
                out["light_cloth"] += pr[i]
            else:
                out["dark_cloth"] += pr[i]
    tot = out["skin"] + out["hair"] + out["light_cloth"] + out["dark_cloth"]
    if float(tot.mean()) < 1e-4:
        return None, None
    inv = 1.0 / np.maximum(tot, 1e-6)
    res = {k: (out[k] * inv).astype(np.float32) for k in MATERIAL_KEYS}
    conf = np.clip(tot, 0.0, 1.0).astype(np.float32)   # 人像解析对「四类材质」的总置信度
    # 1) 蓝白衬衫/袖口补偿：人像解析在 512 短边下会把偏蓝的白色衬衫、袖口
    # 误判成「皮肤」或「深色衣物」（实测袖口 RGB(140,168,234) 得到 skin 0.5 + dark_cloth 0.5）。
    # 按像素颜色（高亮、低彩度、偏蓝白、a≈0）把这部分错分搬回「白色织物」。
    try:
        L, A, B = rgb_lin_to_oklab(srgb_to_lin(to_float(im)))
        Ch = np.hypot(A, B)
        wb = (_smoothstep(L, 0.48, 0.62)
              * (1.0 - _smoothstep(Ch, 0.15, 0.22))
              * _smoothstep(-B, 0.02, 0.055)
              * (1.0 - _smoothstep(np.abs(A), 0.025, 0.055)))
        wb = wb.astype(np.float32)
        for k in ("skin", "dark_cloth"):
            mv = res[k] * wb
            res[k] = res[k] - mv
            res["light_cloth"] = res["light_cloth"] + mv
        # 2) 手臂/肩部肤色抢救：婚纱薄纱半遮挡或手臂交叉时，人像解析会把皮肤误判进
        # 浅色织物（light_cloth）。典型黄种/白种肤色的 OKLab 特征：A 偏红暖、B 偏黄暖，
        # 且彩度明显高于纯白婚纱；满足这些条件且亮度未到婚纱高光时，把 85% 权重还给皮肤。
        skin_color_prob = (_smoothstep(A, 0.014, 0.032)
                           * _smoothstep(B, 0.012, 0.035)
                           * _smoothstep(Ch, 0.035, 0.065)
                           * (1.0 - _smoothstep(L, 0.78, 0.88))).astype(np.float32)
        rescue = res["light_cloth"] * skin_color_prob * 0.85
        res["light_cloth"] = res["light_cloth"] - rescue
        res["skin"] = res["skin"] + rescue
    except Exception:
        pass
    return res, conf


PERSON_FALLBACK_ALPHA = 0.20     # ViTMatte alpha 超过它就算人物前景，必须有材质归属
PERSON_FALLBACK_CONF = 0.30      # 人像解析对四类材质的总置信度 <0.30 → 视为漏检/未知


def _fill_person_unknown(im, shares, conf, alpha_raw, log=print):
    """人像前景兜底：ViTMatte alpha>0.2 的像素不能没人认领。

    对「人像解析置信度 <0.30」的未知人物像素，先在人物内部做最近邻传播
    （scipy 距离变换），再用 OKLab 颜色规则校正：
      · 高亮 + 低彩度（白纱/白衬衫）→ 白色织物
      · 暖色（a、b 偏正）+ 中高亮度（脸/手臂/皮肤）→ 皮肤
      · 其余按最近的有效材质像素归属（头发 / 深色衣物 / 白纱 / 皮肤）
    最后在人物核心内归一（每像素 4 材质份额和=1），边缘仍乘 ViTMatte 软 alpha。
    """
    keys = list(MATERIAL_KEYS)
    H, W = alpha_raw.shape
    core = alpha_raw > PERSON_FALLBACK_ALPHA
    if not core.any():
        return shares
    tot = np.zeros((H, W), np.float32)
    for k in keys:
        tot += shares[k]
    valid = core & (conf >= PERSON_FALLBACK_CONF) & (tot > 1e-4)
    need = core & ~valid
    n_need = int(need.sum())
    if n_need == 0 and bool((core & (tot > 1e-4)).all()):
        return shares
    # 最近有效人物像素的材质标签
    lab = np.zeros((H, W), np.int8)
    st = np.stack([shares[k] for k in keys], 0)
    lab[:] = st.argmax(0).astype(np.int8)
    near = np.zeros((H, W), np.int8)
    if valid.any():
        try:
            from scipy.ndimage import distance_transform_edt
            _, idx = distance_transform_edt(~valid, return_indices=True)
            near = lab[idx[0], idx[1]]
        except Exception:
            near = lab * valid                                   # 极端退化：无 scipy 时用有效处原标签
    else:
        near[:] = -1
    # OKLab 颜色规则（只用来补大块漏检，例如手臂/手被解析成背景）
    try:
        L, A, B = rgb_lin_to_oklab(srgb_to_lin(to_float(im)))
        C = np.hypot(A, B)
        white = (L > 0.62) & (C < 0.055) & (B > -0.02)            # 白纱/高亮白布
        warm = (A > 0.012) & (B > 0.005) & (L > 0.30) & (L < 0.80)  # 肤色（暖、非极暗）
        lab_rule = near.copy()
        if int((need & (near < 0)).sum()) > 0:
            lab_rule[need & (near < 0)] = keys.index("skin")
        w_idx = keys.index("light_cloth"); s_idx = keys.index("skin")
        lab_rule = np.where(white, w_idx, lab_rule)
        lab_rule = np.where(warm & ~white, s_idx, lab_rule)
    except Exception:
        lab_rule = near
        lab_rule = np.where(lab_rule < 0, 0, lab_rule)
    # 漏检像素按规则归属（one-hot 份额）
    for i, k in enumerate(keys):
        sh = shares[k]
        sh[need] = 0.0
        take = need & (lab_rule == i)
        sh[take] = 1.0
    # 未知块与已知区交界做一点平滑（只在人物核心内，避免硬拼缝）
    r = max(1, int(round(0.003 * min(H, W))))
    sm = {}
    for k in keys:
        sm[k] = np.clip(gaussian_blur(shares[k], max(0.5, r * 0.6)), 0.0, 1.0).astype(np.float32)
    tot2 = np.zeros((H, W), np.float32)
    for k in keys:
        tot2 += sm[k]
    inv = 1.0 / np.maximum(tot2, 1e-6)
    for k in keys:
        v = sm[k] * inv
        shares[k] = np.where(core & (tot2 > 1e-4), v, shares[k]).astype(np.float32)
    if log:
        log("  人物兜底：%d 个未知人物像素（alpha>%.2f 且解析置信度<%.2f）按最近邻/颜色补全" % (
            n_need, PERSON_FALLBACK_ALPHA, PERSON_FALLBACK_CONF))
    return shares


def _refine_shares_guided(im, shares, alpha_raw):
    """材质份额边缘吸附：用原图亮度当引导做引导滤波，把衣物解析的糊边/锯齿贴到真实轮廓上。
    只在人物 alpha 范围内改，范围外保持原值；最后重新归一（五种材质份额和=1）。"""
    H, W = alpha_raw.shape
    L = luminance(srgb_to_lin(to_float(im)))
    r = max(2, int(round(0.0025 * max(H, W))))
    core = alpha_raw > 0.05
    out = {}
    # 引导滤波的 guide 项（mI / vI+eps）5 种材质共用，只算一次（与 guided_filter 数值等价）
    I = L.astype(np.float32)
    mI = box_filter(I, r)
    vI = (box_filter(I * I, r) - mI * mI) + np.float32(1e-3)
    for k in MATERIAL_KEYS:
        p = shares[k].astype(np.float32)
        mp = box_filter(p, r)
        cIp = box_filter(I * p, r) - mI * mp
        a = cIp / vI
        b = mp - a * mI
        g = box_filter(a, r) * I + box_filter(b, r)
        out[k] = np.where(core, np.clip(g, 0.0, 1.0), shares[k]).astype(np.float32)
    tot = np.zeros((H, W), np.float32)
    for k in MATERIAL_KEYS:
        tot += out[k]
    # 引导滤波是线性外推，输出可能整像素被截成 0 → 归一化除以 ~0 会把材质权重清零，
    # 在人物内部留下「洞」（实测白纱裙 alpha=0.99 却全材质为 0）。tot 过小处退回原份额。
    bad = tot < 1e-3
    inv = 1.0 / np.maximum(tot, 1e-3)
    res = {k: (out[k] * inv).astype(np.float32) for k in MATERIAL_KEYS}
    if bool(bad.any()):
        for k in MATERIAL_KEYS:
            res[k] = np.where(bad, shares[k], res[k]).astype(np.float32)
    return res


def _fill_material_holes(mats, alpha):
    """人物内部的「材质平分洞」：alpha 足够高（>0.55）但每种材质权重都 <0.5
    （如膝部皮肤 0.45 / 白纱 0.45 各占一半）时，选区阈值 0.5 会把它判成没人认领的洞，
    叠图上就是婚纱里的空心圈。把主导材质抬到 0.55、其余按比例缩，保住软边又补上洞。"""
    keys = list(MATERIAL_KEYS)
    st = np.stack([mats[k] for k in keys], 0)
    top = st.argmax(0)
    mx = st.max(0)
    tot = st.sum(0)
    need = (alpha > 0.55) & (mx < 0.53) & (tot > 0.56)
    if not bool(need.any()):
        return mats
    new_top = np.minimum(np.float32(0.55), tot - 1e-4)
    denom = np.maximum(tot - mx, 1e-6)
    scale = np.where(need, (tot - new_top) / denom, 1.0).astype(np.float32)
    out = {}
    for i, k in enumerate(keys):
        m = mats[k]
        is_top = top == i
        m = np.where(need & is_top, new_top, m)
        m = np.where(need & ~is_top, m * scale, m)
        out[k] = m.astype(np.float32)
    return out


def _restore_white_veil(im, mats, alpha_raw):
    """半透明白纱/薄纱补选：BiRefNet 对透光薄纱只给 0.1~0.5 的 alpha，经过收边后
    light_cloth 权重往往 <0.5 → 选区漏掉、底层草地/路面透上来。对「亮 + 低彩度」
    且 alpha_raw>0.06 的像素把白色织物抬到 0.62（半透明软权重，仍带入 alpha 边缘），
    其他材质按比例让位；白纱以外的边缘（发丝/深色西装）不受影响。"""
    try:
        L, A, B = rgb_lin_to_oklab(srgb_to_lin(to_float(im)))
        Ch = np.hypot(A, B)
        white = (L > 0.47) & (Ch < 0.085)
        lc = mats["light_cloth"]
        # 只补「人物轮廓附近（≤短边 3%）」的白纱：远处白色池沿/马路白线即使 BiRefNet 漏了点低 alpha 也不碰
        H, W = lc.shape
        R = max(4, int(round(0.03 * min(H, W))))
        core = np.zeros((H, W), np.float32)
        for k in MATERIAL_KEYS:
            core += mats[k]
        core = (core > 0.45).astype(np.float32)
        near = dilate(core, R) > 0.5
        need = white & near & (alpha_raw > 0.06) & (lc < 0.58)
        # 只对「原本主导材质就是白色织物」的像素补选：皮肤高光同样亮且低彩度
        # （实测 74% 的补选命中了皮肤），不看主导材质会把额头/脸颊高光抢成白纱，
        # 把一张脸切成一片片。透视薄纱本身解析归属就是 light_cloth，不受影响。
        keys = list(MATERIAL_KEYS)
        topi = np.argmax(np.stack([mats[k] for k in keys], 0), 0)
        need &= topi == keys.index("light_cloth")
        if not bool(need.any()):
            return mats
        target = np.float32(0.62)
        others = np.zeros_like(lc, dtype=np.float32)
        for k in MATERIAL_KEYS:
            if k != "light_cloth":
                others += mats[k]
        cap = np.maximum(target, np.minimum(alpha_raw, 1.0)).astype(np.float32)
        new_lc = np.where(need, np.maximum(lc, target), lc).astype(np.float32)
        room = np.maximum(cap - new_lc, 0.0)
        fac = np.where(need, np.minimum(1.0, room / np.maximum(others, 1e-6)), 1.0).astype(np.float32)
        out = {}
        for k in MATERIAL_KEYS:
            if k == "light_cloth":
                out[k] = new_lc
            else:
                out[k] = (mats[k] * fac).astype(np.float32)
        return out
    except Exception:
        return mats


MATERIAL_ISLAND_MIN_AREA = 0.00008   # 材质小岛面积下限（占工作图像素）：更小的孤立碎块并入周围主导材质
MATERIAL_ISLAND_MIN_PX = 24


def _merge_small_material_islands(mats):
    """人物内部按主导材质划分后，把面积极小的孤立小岛并入包围它的材质。

    人像解析在 1280 短边下会在发际/耳饰/发丝边缘给出几十像素的碎块（耳钉被判成头发、
    面颊边的发丝尖被判成头发），叠加图上是一圈圈小环，复测里也成了孤立材质。
    规则：只在人物内部（总权重 > 0.5）做；连通块面积 < max(24, 0.008% 画面) 的小岛，
    整块按权重并入外圈环带里占比最大的另一种材质（保持每像素总权重不变）。
    """
    keys = list(MATERIAL_KEYS)
    st = np.stack([mats[k] for k in keys], 0).astype(np.float32)
    tot = st.sum(0)
    core = tot > 0.5
    if not bool(core.any()):
        return mats
    lab = st.argmax(0)
    H, W = tot.shape
    min_area = max(MATERIAL_ISLAND_MIN_PX, int(round(MATERIAL_ISLAND_MIN_AREA * H * W)))
    out = {k: mats[k].copy() for k in keys}
    changed = False
    for i, k in enumerate(keys):
        m = (lab == i) & core
        if int(m.sum()) < min_area:
            continue
        comps, n = _label_components(m)
        if n == 0:
            continue
        sizes = np.bincount(comps.ravel())
        by0, by1, bx0, bx1 = _comp_bboxes(comps, n)
        for ci in range(1, n + 1):
            if sizes[ci] >= min_area:
                continue
            # 只在连通块包围盒外扩 2px 的小窗口里做膨胀/取环（dilate 半径 2，结果与整图逐像素等价），
            # 旧版对每个小岛整图 dilate 一次（3MP×N 个岛 → 十几秒），裁窗口后 <1s
            ay0, ay1, ax0, ax1 = int(by0[ci]), int(by1[ci]), int(bx0[ci]), int(bx1[ci])
            if ay1 < 0:
                continue
            wy0, wy1 = max(0, ay0 - 2), min(H, ay1 + 3)
            wx0, wx1 = max(0, ax0 - 2), min(W, ax1 + 3)
            sub = (comps[wy0:wy1, wx0:wx1] == ci)
            ring = (dilate(sub.astype(np.float32), 2) > 0.5) & ~sub & core[wy0:wy1, wx0:wx1]
            if not bool(ring.any()):
                continue
            w = np.array([float(st[j][wy0:wy1, wx0:wx1][ring].sum()) for j in range(len(keys))], np.float32)
            w[i] = 0.0
            j = int(w.argmax())
            if w[j] <= 0:
                continue
            t = tot[wy0:wy1, wx0:wx1][sub]
            for kk in keys:
                out[kk][wy0:wy1, wx0:wx1][sub] = 0.0
            out[keys[j]][wy0:wy1, wx0:wx1][sub] = t
            changed = True
    return out if changed else mats


def _tighten_alpha(alpha_raw):
    """抠图 alpha 收边：低透明度外溢（0.1 以下）不计入选区，外轮廓过渡带中间段略收紧，
    减少像素边缘被"半挡"提亮后在水面/天空上留下一圈亮边；发丝/薄纱的半透明仍在。

    但收边只作用于外轮廓：被 alpha>0.5 四向包夹的人物内部像素（发丝/耳饰/衣料花纹让抠图
    alpha 局部塌陷到 0.5~0.7）不能跟着收紧成「洞」——内部保留原始 alpha，塌陷处按
    smoothstep(0.25,0.55) 拉回，否则脸颊/裙面会出现一小块没选中的孔。"""
    H, W = alpha_raw.shape
    alpha_c = (alpha_raw * _smoothstep(alpha_raw, 0.08, 0.92)).astype(np.float32)
    solid = fill_holes((alpha_raw > 0.5).astype(np.float32),
                       r=max(3, int(0.006 * min(H, W)))) > 0.5
    inner = np.where(alpha_raw > 0.5, alpha_raw,
                     _smoothstep(alpha_raw, 0.25, 0.55)).astype(np.float32)
    return np.where(solid, np.maximum(alpha_c, inner), alpha_c).astype(np.float32)


def _person_materials(im, p_person, log=print):
    """人物 → 5 种材质的软权重：alpha（抠图） × 材质占比（人像解析）。"""
    H, W = p_person.shape
    zone = zone_of(luminance(srgb_to_lin(to_float(im))))
    alpha = None
    if float((p_person > 0.5).mean()) > 1e-4:
        # 前景软 alpha：优先 BiRefNet 独立前向；失败自动回退 ViTMatte（原 trimap 流程）
        alpha, _src = _foreground_alpha(im, p_person, log)
    matte_ok = alpha is not None
    if alpha is None:
        alpha = np.clip(p_person, 0, 1).astype(np.float32)
    alpha_raw = alpha.copy()
    if matte_ok:
        alpha = _tighten_alpha(alpha_raw)
    shares = None
    conf = None
    try:
        shares, conf = _parse_shares(im, zone, log)
    except Exception as e:
        log("  人像材质解析没跑成（%s：%s），人物按明暗拆成浅/深两档" % (type(e).__name__, e))
    if shares is None:
        gl = _smoothstep(zone, 4.0, 5.0)
        return {"skin": np.zeros((H, W), np.float32), "hair": np.zeros((H, W), np.float32),
                "light_cloth": (alpha * gl).astype(np.float32),
                "dark_cloth": (alpha * (1 - gl)).astype(np.float32)}
    # 人像前景兜底：alpha>0.2 的未知/漏检像素必须归入四类人物材质，不能留空洞漏给景物
    try:
        shares = _fill_person_unknown(im, shares, conf, alpha_raw, log)
    except Exception as e:
        log("  人物材质兜底没跑成（%s：%s），沿用解析结果" % (type(e).__name__, e))
    try:
        shares = _refine_shares_guided(im, shares, alpha_raw)
    except Exception as e:
        log("  材质边缘吸附没跑成（%s：%s），沿用解析结果" % (type(e).__name__, e))
    mats = {k: (alpha * shares[k]).astype(np.float32) for k in MATERIAL_KEYS}
    try:
        mats = _fill_material_holes(mats, alpha)
    except Exception as e:
        log("  人物材质补洞没跑成（%s：%s）" % (type(e).__name__, e))
    try:
        mats = _restore_white_veil(im, mats, alpha_raw)
    except Exception as e:
        log("  白纱薄纱补选没跑成（%s：%s）" % (type(e).__name__, e))
    try:
        mats = _merge_small_material_islands(mats)
    except Exception as e:
        log("  人物材质小岛清理没跑成（%s：%s）" % (type(e).__name__, e))
    return mats


def segment_groups(im, log=print):
    """→ (G,H,W) 软概率：语义类在非人物处成组；人物处 = alpha × 材质占比"""
    sp_raw = _seg_person_prob(im, log)
    p_person = sp_raw[SEM_PERSON]
    sp = sp_raw
    if SEG_REFINE:
        try:
            sp = refine_probs(sp_raw, im)
        except Exception as e:
            log("  边缘吸附没成功（%s），沿用原始选区" % type(e).__name__)
    H, W = sp.shape[1:]
    gp = np.zeros((len(GROUPS), H, W), np.float32)
    for si, key in enumerate(SEM_KEYS):
        if key == "person":
            continue
        gp[GI[key]] = sp[si]
    mats = _person_materials(im, p_person, log)
    for k, v in mats.items():
        gp[GI[k]] = v
    return gp


# ----------------------------------------------------------------------
# 六、分区统计 / 调整计划
# ----------------------------------------------------------------------
def region_stats(Y, masks, min_area=0.002, min_px=150, ab=None):
    """每个分组：画面占比、当前落区、明暗范围、OKLab 色度中位（追色用）。

    选区是"每类完整掩膜"/"材质软权重"，面积用 mask_owner 归属（top>0.5），不重复计。
    落选的分组带原因返回，界面会写出来，不静默丢。
    """
    masks = _as_masks(masks)
    owner = mask_owner(masks)
    stats, skipped = [], []
    for gi in range(len(GROUPS) - 1):
        m = masks.get(gi)
        if m is None:
            continue
        sel = m > 0.5
        n = int(sel.sum())
        area = float(owner[gi].mean()) if gi in owner else 0.0
        if GROUPS[gi][1] in SOFT_KEYS:
            # 人物材质：面积 ≥0.1% 或 绝对像素 ≥800 即纳入统计（远景人像头发/皮肤很小）
            if area < REF_SOFT_MIN_AREA and n < REF_SOFT_MIN_PX:
                if area > 0.00005 or n > 20:
                    skipped.append({"gi": gi, "name": GROUPS[gi][0],
                                    "reason": "占画面 %.2f%% 且仅 %d 像素（<0.1%% 且 <800px）" % (
                                        area * 100, n)})
                continue
        else:
            if n < min_px:
                if area > 0.0005:
                    skipped.append({"gi": gi, "name": GROUPS[gi][0],
                                    "reason": "选区只有 %d 像素（门槛 %d）" % (n, min_px)})
                continue
            if area < min_area:
                skipped.append({"gi": gi, "name": GROUPS[gi][0],
                                "reason": "占画面仅 %.2f%%，太小" % (area * 100)})
                continue
        y = Y[sel]
        med = float(np.median(y))
        q_zone = np.asarray(zone_of(np.percentile(y, ZONE_QUANTILES)), dtype=np.float32).tolist()
        item = {
            "gi": gi, "name": GROUPS[gi][0], "key": GROUPS[gi][1],
            "color": "#%02x%02x%02x" % GROUPS[gi][4],
            "area": area, "px": n, "soft": GROUPS[gi][1] in SOFT_KEYS,
            "Y": med,
            "zone": float(zone_of(np.float32(med))),
            "lo": float(zone_of(np.float32(np.percentile(y, 10)))),
            "hi": float(zone_of(np.float32(np.percentile(y, 90)))),
            "zone_q": q_zone,
        }
        if ab is not None:
            item["a"] = float(np.median(ab[0][sel]))
            item["b"] = float(np.median(ab[1][sel]))
        stats.append(item)
    stats.sort(key=lambda s: -s["area"])
    return stats, skipped


# ----------------------------------------------------------------------
# 三、区域曝光（亚当斯）自动落区（保留 v3 的整景风格，供 adams 模式出判定）
# ----------------------------------------------------------------------
ZONE_BAND = (3.0, 8.0)      # III~VIII：亚当斯常用的可辨细节带

GROUP_ZONE_RANGE = {
    "sky": (5.5, 9.0), "grass": (3.5, 6.5), "tree": (3.0, 6.0), "rock": (3.5, 6.5),
    "water": (4.5, 7.0), "building": (4.0, 7.0), "ground": (3.0, 6.0),
}
VERDICT_TABLE = [(3.0, "N+2 强扩展"), (4.5, "N+1 扩展"), (6.5, "N 标准"), (8.5, "N-1 压缩")]


def scene_span(Y, pct=(0.5, 99.5)):
    """全图线性亮度 → 暗锚 / 亮锚（区）。用 0.5% 与 99.5% 分位，避开个别死黑死白像素。"""
    a = np.asarray(Y, dtype=np.float32).ravel()
    a = a[np.isfinite(a)]
    if a.size == 0:
        return 3.0, 8.0
    lo, hi = np.percentile(a, pct)
    return float(zone_of(np.float32(lo))), float(zone_of(np.float32(hi)))


def verdict_of(span):
    for th, name in VERDICT_TABLE:
        if span < th:
            return name
    return "N-2 强压缩"


def zone_targets(stats, span_z=None, style="safe", band=ZONE_BAND, max_stops=MAX_STOPS):
    """按画面实际反差出"整景判定/建议落区"（保留做分析；make_plan 不用它）"""
    if not stats:
        return {}, {}
    if span_z is None:
        lo = min(s["lo"] for s in stats)
        hi = max(s["hi"] for s in stats)
    else:
        lo, hi = float(span_z[0]), float(span_z[1])
    span = max(hi - lo, 0.4)
    verdict = verdict_of(span)
    tz, notes = {}, {}
    for s in stats:
        gi = s["gi"]
        base = GROUPS[gi][3]
        r = GROUP_ZONE_RANGE.get(GROUPS[gi][1])
        if style == "spread" and r is not None:
            scale = (band[1] - band[0]) / span
            t = band[0] + (s["zone"] - lo) * scale
            tz[gi] = float(min(max(t, r[0]), r[1]))
        else:
            tz[gi] = float(min(max(float(base), 1.0), 9.0)) if base is not None else float(s["zone"])
    meta = {"mode": "zone", "style": style, "lo": round(lo, 2), "hi": round(hi, 2),
            "span": round(span, 2), "verdict": verdict, "band": list(band)}
    return tz, meta


REF_SOFT_MIN_AREA = 0.001    # 人物材质（皮肤/头发/衣物）：占画面 ≥0.1% 或 ≥800px 即采信（远景人像）
REF_SOFT_MIN_PX = 800        # 绝对像素门槛（与占比门槛二选一满足即可）
REF_SCENE_MIN_AREA = 0.01    # 景物类（天空/山体/水面/植被…）：仍要求占画面 ≥1%
REF_SOFT_ZONE_TOL = 2.5      # 样片材质中位偏离该材质默认目标 >2.5 挡：不是同类材质（黑衣服不可能中位 4 区）
REF_SCENE_MAX_SPAN = 3.0     # 景物类样片选区亮暗跨度 >3 区：混杂受光/阴影多种状态，不作目标（如山脚草坡）

# 暗部/阴影侧材质保护：客片这些类本来就落在低区（阴影/前景暗部），如果样片对应类
# 是高亮/受光状态（典型：样片发丝有金色轮廓光、样片草坡是日照金山），按样片中位
# 强行提亮会让客片黑发变银灰、阴影草地变亮橙。差距过大时判样片目标不可信，
# 走语义补全（去色偏/微环境光）或保持原样，不硬拽亮度。
SHADOW_GUARD_KEYS = ("hair", "dark_cloth", "shoes", "grass", "ground", "tree")
SHADOW_GUARD_ZONE = 2.0       # 客片该类中位 ≤2 区 → 视作阴影/暗部
SHADOW_GUARD_MAX_LIFT = 2.0   # 样片目标比客片亮 >2.0 挡 → 目标不可信（正常黑西装 +1.6 挡仍采信）


def shadow_target_guard(g_stat, r_stat, gi):
    """追样片时保护客片阴影侧材质不被样片的受光目标硬提亮；返回原因或 None。"""
    if r_stat is None or g_stat is None:
        return None
    if GROUPS[gi][1] not in SHADOW_GUARD_KEYS:
        return None
    gz = float(g_stat.get("zone", 99.0))
    rz = float(r_stat.get("zone", 0.0))
    if gz <= SHADOW_GUARD_ZONE and rz - gz > SHADOW_GUARD_MAX_LIFT:
        return "客片「%s」在 %.1f 区（阴影侧），样片目标 %.1f 区亮 %.1f 挡；保护暗部不硬提亮" % (
            GROUPS[gi][0], gz, rz, rz - gz)
    return None


def ref_reject_reason(r, gi):
    """追样片时判断样片里该类目标是否可信；可信返回 None，不可信返回原因文字。

    只约束人物 4 材质（soft）：它们有物理亮度范围，而且占比极小时人像解析/抠图
    会把邻近背景混进来（实测样片「深色衣物」只占 0.6%、中位 4.1 区、跨度 6.7 挡，
    混了黑裤和白纱——拿它当目标会把客片黑西装 +2.5 挡推成灰的）。
    但远景婚纱照里头发/皮肤天然只占零点几个百分点：所以人物材质的面积门槛
    拆成「面积 ≥0.1% 或 像素数 ≥800」；景物类沿用 ≥1%（在 build_style 里判）。
    """
    if r is None:
        return None
    if GROUPS[gi][1] not in SOFT_KEYS:
        # 景物类不做材质范围检查，但跨度太大说明样片选区混了不同受光状态（例：草地选区
        # 同时包含阴影草和日照金山坡，跨度 3.7 区）——直接当目标会把客片阴影草地拉亮变橙。
        if GROUPS[gi][1] in ("grass", "tree", "ground", "building", "water") and "lo" in r and "hi" in r:
            span = float(r["hi"]) - float(r["lo"])
            if span > REF_SCENE_MAX_SPAN:
                return "样片「%s」亮暗跨度 %.1f 区（%.1f~%.1f），选区混杂多种受光状态，不作目标" % (
                    GROUPS[gi][0], span, float(r["lo"]), float(r["hi"]))
        return None
    area = float(r.get("area", 0.0)) if "area" in r else 0.0
    px = int(r.get("px", 0) or 0)
    if "area" in r and area < REF_SOFT_MIN_AREA and px < REF_SOFT_MIN_PX:
        return "只占样片 %.2f%% 画面且仅 %d 像素（人物材质门槛 ≥%.1f%% 或 ≥%d px），样本太小" % (
            area * 100, px, REF_SOFT_MIN_AREA * 100, REF_SOFT_MIN_PX)
    default = GROUPS[gi][3]
    z = float(r.get("zone", 0.0))
    if default is not None and abs(z - float(default)) > REF_SOFT_ZONE_TOL:
        return "中位 %.1f 区，超出「%s」合理范围（%.1f 区 ±%.1f）" % (
            z, GROUPS[gi][0], float(default), REF_SOFT_ZONE_TOL)
    if GROUPS[gi][1] == "hair" and "lo" in r and "hi" in r:
        span = float(r["hi"]) - float(r["lo"])
        if span > 3.5:
            return "样片「头发」亮暗跨度 %.1f 区（%.1f~%.1f），选区混入皮肤/头饰/背景亮部，不能当发色目标" % (
                span, float(r["lo"]), float(r["hi"]))
    return None


ADAMS_DARK_KEYS = ("dark_cloth", "hair")     # adams 模式暗部保护对象
ADAMS_DARK_ZONE = (0.0, 1.5)                 # 原图 ≤1.5 区（0~1.5 区及更黑的负值）≈ 已是黑场
ADAMS_DARK_MAX_LIFT = 0.2                    # 最多允许提亮 +0.2 挡，防止黑场被提成灰
WATER_SKY_GAP = 1.5                          # 水面目标至少比天空暗 1.5 区（自然反射规律）
WATER_MAX_LIFT = 0.8                         # 未被手动指定时，水面最多比当前亮 0.8 挡


def _adams_sky_effective(stats, enabled, targets, strength):
    """adams 模式下天空调整后的「实际」落区（含 ±MAX_STOPS 限幅、强度、像素级高光衰减）。"""
    gi = GI["sky"]
    sky_s = next((s for s in stats if s["gi"] == gi), None)
    if sky_s is None:
        return None
    z = float(sky_s["zone"])
    if enabled is not None and not _flag(enabled, gi):
        return z
    t = _target(targets, gi)
    if t is None:
        t = GROUPS[gi][3]
    if t is None:
        return z
    need = stops_between(sky_s["Y"], float(t))
    st = max(-MAX_STOPS, min(MAX_STOPS, need)) * float(strength)
    return float(zone_of(np.float32(_lifted_luminance(float(sky_s["Y"]), st))))


def make_plan(stats, ref_stats=None, strength=1.0, enabled=None, targets=None,
              mode="adams", color=None):
    """生成调整计划：**每种材质/类别只有一个挡数**（按该类中位数算），不再逐像素查分位曲线。

    need  = 中位亮度所需挡数（原始需求）
    stops = 限幅(±MAX_STOPS) 并乘强度后的实际挡数
    da/db = 追样片模式下该材质 OKLab 色度中位差（乘强度；a=红绿, b=黄蓝；+b 更暖）

    adams 模式另有两条整景约束：
      · 暗部保护：深色衣物/头发原图已在 0~1.5 区（含更黑的负值区）→ 提亮封顶 +0.2 挡，
        保住黑场不发灰；
      · 光学约束：用户未手动改水面目标时，水面目标 = min(天空实际区 − 1.5, 当前水面区 + 0.8)，
        让水面永远比天空暗约 1.5 区，不会出现水面死白过亮。
    """
    if mode not in ("adams", "reference"):
        raise ValueError("未知影调模式：%s" % mode)
    if mode == "reference" and ref_stats is None:
        raise ValueError("追样片影调模式需要先分析样片")
    if color is None:
        color = COLOR_MATCH
    plan = {}
    ref_map = {s["gi"]: s for s in (ref_stats or [])}
    sky_eff = _adams_sky_effective(stats, enabled, targets, strength) if mode == "adams" else None
    for s in stats:
        gi = s["gi"]
        if enabled is not None and not _flag(enabled, gi):
            continue
        r = None
        water_auto = False
        if mode == "reference":
            r = ref_map.get(gi)
            if r is None:
                continue
            if ref_reject_reason(r, gi) is not None:
                continue                      # 样片该材质不可信 → 无对应，不调整
            if shadow_target_guard(s, r, gi) is not None:
                continue                      # 阴影侧材质（发/黑衣服/暗部草、地、树）不被样片高亮目标硬提亮
            target = r["zone"]
        else:
            target = _target(targets, gi)
            if (gi == GI["water"] and sky_eff is not None
                    and (target is None or abs(float(target) - float(GROUPS[gi][3])) < 1e-6)):
                # 光学约束：水面跟随天空（用户没手动改过水面目标时才自动接管）
                target = float(min(sky_eff - WATER_SKY_GAP, float(s["zone"]) + WATER_MAX_LIFT))
                target = max(0.0, target)
                water_auto = True
            elif target is None:
                target = GROUPS[gi][3]
        if target is None:
            continue
        need = stops_between(s["Y"], float(target))
        display_limited = float(target) > MAX_DISPLAY_ZONE
        clipped = abs(need) > MAX_STOPS or display_limited
        stops = max(-MAX_STOPS, min(MAX_STOPS, need)) * float(strength)
        dark_guard = False
        # 暗部保护：深色衣物/头发原图已落在 1.5 区以内（含更黑的负值区，如黑西装 -0.4 区）
        # → 提亮封顶 +0.2 挡，保住画面黑场，不让黑位被提成灰。
        if (mode == "adams" and GROUPS[gi][1] in ADAMS_DARK_KEYS
                and float(s["zone"]) <= ADAMS_DARK_ZONE[1]
                and stops > ADAMS_DARK_MAX_LIFT):
            stops = ADAMS_DARK_MAX_LIFT
            dark_guard = True
        item = {"target": float(target), "need": float(need),
                "stops": float(stops), "clipped": bool(clipped),
                "display_limited": bool(display_limited),
                "ymed": float(s["Y"])}     # 区域原图中位亮度：adams S 型反差保真映射的锚点
        if water_auto:
            item["auto_water"] = True
        if dark_guard:
            item["dark_protect"] = True
        if mode == "reference" and color and r is not None and "a" in r and "a" in s:
            da = float(r["a"] - s["a"])
            db = float(r["b"] - s["b"])
            n = math.hypot(da, db)
            if n > COLOR_MAX_CHROMA:
                k = COLOR_MAX_CHROMA / n
                da *= k
                db *= k
            item["da"] = da * float(strength)
            item["db"] = db * float(strength)
        plan[gi] = item
    return plan


def _flag(enabled, gi):
    try:
        return bool(enabled[gi])
    except Exception:
        try:
            return bool(enabled.get(gi, True))
        except Exception:
            return True


def _target(targets, gi):
    if targets is None:
        return None
    try:
        v = targets[gi]
    except Exception:
        try:
            v = targets.get(gi)
        except Exception:
            v = None
    if v is None or v == "":
        return None
    try:
        return float(v)
    except Exception:
        return None


def _blend_field(masks, plan, full_size, attr=None):
    """按各类遮罩把 plan 的标量（stops 或 da/db）合成一张场图。

    规则：Σ权重 ≤ 1 时按覆盖率线性衰减（软 alpha 直接生效）；Σ权重 > 1 时按权重平均。
    返回 (场, coverage)；coverage 只在"大图放大 + 引导滤波"后回夹用。
    """
    masks = _as_masks(masks)
    if not masks:
        return None
    H, W = next(iter(masks.values())).shape[-2:]
    num = np.zeros((H, W), np.float32)
    den = np.zeros((H, W), np.float32)
    for gi, p in plan.items():
        m = masks.get(gi)
        if m is None:
            continue
        v = float(p.get(attr, 0.0)) if attr else float(p["stops"])
        num += m * np.float32(v)
        den += m
    F = np.where(den <= 1.0, num, num / np.maximum(den, 1e-3)).astype(np.float32)
    coverage = np.clip(den, 0.0, 1.0).astype(np.float32)
    if (W, H) != (full_size[0], full_size[1]):
        F = np.asarray(Image.fromarray(F).resize(full_size, Image.BILINEAR), np.float32)
        coverage = np.asarray(Image.fromarray(coverage).resize(full_size, Image.BILINEAR), np.float32)
    return F, coverage


def stops_field(masks, plan, full_size, guide=None, zones=None, log=print):
    """按每类挡数 + 软选区权重合成曝光场 S(x,y)（单位：挡）。

    zones 参数只为兼容旧调用，v4 不再使用（没有逐像素曲线了）。
    """
    r = _blend_field(masks, plan, full_size, attr=None)
    if r is None:
        return np.zeros((full_size[1], full_size[0]), np.float32)
    S, coverage = r
    H, W = next(iter(_as_masks(masks).values())).shape[-2:]
    if (W, H) != (full_size[0], full_size[1]):
        px = full_size[0] * full_size[1]
        if guide is not None and px <= GUIDED_MAX_PIXELS:
            rr = max(6, int(0.012 * max(full_size)))
            S = guided_filter(guide, S, r=rr, eps=2e-3).astype(np.float32)
        elif guide is not None:
            log("  图太大（%.0f 百万像素），跳过边缘引导，光晕可能略明显" % (px / 1e6))
        # 引导滤波会把挡数扩散到选区外；大图才需要回夹（不乘的话选区外会漏光）
        S = S * coverage
    return S.astype(np.float32)


def color_fields(masks, plan, full_size):
    """色度场 (dA, dB)：与 stops_field 同一套权重规则；没有色度项时返回 (None, None)"""
    if not any(("da" in p or "db" in p) for p in plan.values()):
        return None, None
    mk = _as_masks(masks)
    ra = _blend_field(mk, plan, full_size, attr="da")
    rb = _blend_field(mk, plan, full_size, attr="db")
    if ra is None or rb is None:
        return None, None
    H, W = next(iter(mk.values())).shape[-2:]
    dA, cov = ra
    dB, _ = rb
    if (W, H) != (full_size[0], full_size[1]):
        dA = dA * cov
        dB = dB * cov
    return dA.astype(np.float32), dB.astype(np.float32)


def apply_adjust(full_rgb, S, dA=None, dB=None, block=1024, Ymed=None):
    """按挡数场（+ 可选色度场）调整全尺寸图。分块处理。

    Ymed：可选的区域中位亮度场（adams 模式由 apply_plan_to 传入）——
        · 正向提亮时，像素亮度低于 Ymed（褶皱暗部/山体背光面）只应用 70% 挡数，
          高于 Ymed 的保留正常增益 → 暗部留在下面、反差扩张而不是被压平；
        · 正向提亮在接近白点上限（Y_t < 0.88）前不打折，只有超过 0.88 才平滑滚降到 0.94。

    顺序：① OKLab 色度平移（追色，只动 a/b，不动亮度）
          ② S 型反差保真映射 + 亮度域增益 g=2^S（RGB 同乘 → 色相/饱和度比不变）
          ③ 亮度域高光软肩（Y>0.88 起 tanh 滚降；S≤0 不受影响）
          ④ 色域压缩：某通道 >1 时按亮度向中性色收（保色相，不再逐通道 clip 成青白）
    """
    w_img, h_img = full_rgb.size
    src = np.asarray(full_rgb, dtype=np.uint8)
    out = np.empty_like(src)
    K = np.float32(HILITE_KNEE)
    span_k = np.float32(HILITE_CAP - HILITE_KNEE)
    shift = dA is not None and dB is not None
    for y0 in range(0, h_img, block):
        y1 = min(h_img, y0 + block)
        s = S[y0:y1].astype(np.float32)
        ym = Ymed[y0:y1].astype(np.float32) if Ymed is not None else None
        has_shift = False
        if shift:
            da = dA[y0:y1].astype(np.float32)
            db = dB[y0:y1].astype(np.float32)
            has_shift = bool(np.abs(da).max() > 1e-5 or np.abs(db).max() > 1e-5)
        if float(np.abs(s).max()) < 1e-5 and not has_shift:
            out[y0:y1] = src[y0:y1]          # 完全没动：原样拷贝（不重算，避免舍入误差）
            continue
        lin = srgb_to_lin(src[y0:y1].astype(np.float32) / 255.0)
        if has_shift:
            L, A, B = rgb_lin_to_oklab(lin)
            # 追色色度位移按亮度渐入：暗部（L<0.18 ≈ 1 区以下）不推色，L>0.55（≈4.7 区以上）全额。
            # 否则同一个 +0.06 的色度差落在暗像素上等于把中性灰推成饱和色块（西装边的暗带变黄）。
            att = _smoothstep(L, 0.18, 0.55)
            daS, dbS = da * att, db * att
            A2, B2 = A + daS, B + dbS
            lin2 = oklab_to_rgb_lin(L, A2, B2)
            bad = lin2.min(-1) < 0.0               # 暗部色度位移会推出色域：回缩位移而不是把通道压 0
            if bool(bad.any()):
                iy, ix = np.nonzero(bad)
                Ls, As, Bs = L[iy, ix], A[iy, ix], B[iy, ix]
                das, dbs = daS[iy, ix], dbS[iy, ix]
                lo = np.zeros_like(Ls)
                hi = np.ones_like(Ls)
                for _ in range(7):
                    mid = (lo + hi) * 0.5
                    ok = oklab_to_rgb_lin(Ls, As + mid * das, Bs + mid * dbs).min(-1) >= 0.0
                    lo = np.where(ok, mid, lo)
                    hi = np.where(ok, hi, mid)
                lin2[iy, ix] = oklab_to_rgb_lin(Ls, As + lo * das, Bs + lo * dbs)
            lin = lin2
            np.maximum(lin, 0.0, out=lin)
        Y = luminance(lin)
        # adams S 型反差保真映射（仅当传入 Ymed 场时生效）：
        # 正向提亮时，低于该区域中位亮度 Y_med 的像素只给 70% 提亮幅度（暗部/背光面留在下面），
        # 高于中位数的像素保留正常增益（只在接近白点 0.88 之后才滚降）→ 区域反差扩张而不被压平。
        if ym is not None:
            s_use = np.where(s > 0.0,
                             np.where(Y < ym, s * np.float32(CONTRAST_SHADOW_KEEP), s),
                             s).astype(np.float32)
        else:
            s_use = s
        if not has_shift and float(np.abs(s_use).max()) < 1e-5:
            out[y0:y1] = src[y0:y1]
            continue
        Yt = Y * np.exp2(s_use)
        w = np.clip(s_use / np.float32(0.5), 0.0, 1.0)   # 只对提亮生效，S≤0 → w=0
        over = Yt > K
        if bool(over.any()) and float(w.max()) > 0:
            soft = K + span_k * np.tanh((Yt - K) / span_k)
            Yt = Yt * (1 - w) + np.where(over, soft, Yt) * w
        scale = Yt / np.maximum(Y, 1e-6)
        rgb = lin * scale[..., None]
        mx = rgb.max(-1)
        if bool((mx > 1.0).any()):
            t = np.clip((1.0 - Yt) / np.maximum(mx - Yt, 1e-6), 0.0, 1.0)
            rgb = Yt[..., None] + t[..., None] * (rgb - Yt[..., None])
        rgb = _soft_channel_cap(rgb)
        np.clip(rgb, 0.0, 1.0, out=rgb)
        out[y0:y1] = np.clip(lin_to_srgb(rgb) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return Image.fromarray(out)


def apply_stops(full_rgb, S, block=1024):
    """兼容旧接口：只应用挡数场（无追色）"""
    return apply_adjust(full_rgb, S, None, None, block=block)


def measure_after(im_small, masks, plan, zone_before=None, rgb_small=None):
    """调整后复测：每个选区实际落在几区、和目标差多少；顺带报反差跨度与通道溢出。"""
    Y = luminance(srgb_to_lin(to_float(im_small)))
    Z = zone_of(Y)
    masks = _as_masks(masks)
    stats, _ = region_stats(Y, masks)
    amap = {s["gi"]: s for s in stats}
    rows = []
    for gi, p in plan.items():
        a = amap.get(gi)
        if not a:
            continue
        row = {"gi": gi, "name": GROUPS[gi][0], "target": p["target"],
               "after": a["zone"], "err": a["zone"] - p["target"],
               "stops": p.get("stops")}
        if p.get("pred") is not None:
            row["pred"] = float(p["pred"])          # B 引擎工作尺寸预演落区（和全尺寸实得对照）
        if p.get("semantic_fill"):
            row["semantic_fill"] = True             # 样片无此材质，目标是语义补全后的预计落点
        m = masks.get(gi)
        if m is not None:
            sel = m > 0.5
            if int(sel.sum()) > 20:
                if zone_before is not None:
                    zb = zone_before[sel]
                    row["span_before"] = float(np.percentile(zb, 90) - np.percentile(zb, 10))
                    za = Z[sel]
                    row["span_after"] = float(np.percentile(za, 90) - np.percentile(za, 10))
                if rgb_small is not None:
                    row["clip"] = float((rgb_small[sel].max(-1) >= 254.0 / 255.0).mean())
        if "da" in p or "db" in p:
            row["da"] = float(p.get("da", 0.0))
            row["db"] = float(p.get("db", 0.0))
        rows.append(row)
    rows.sort(key=lambda r: -abs(r["err"]))
    return rows


# ----------------------------------------------------------------------
# 七、总装（供 app / CLI 调用）
# ----------------------------------------------------------------------
def analyze_photo(im, log=print):
    """在工作尺寸上识别 + 完整化选区 + 统计"""
    small = work_copy(im)
    Y = luminance(srgb_to_lin(to_float(small)))
    gp = segment_groups(small, log)
    masks = complete_masks(gp)
    ab = image_ab(small)
    stats, skipped = region_stats(Y, masks, ab=ab)
    return {"small": small, "Y": Y, "masks": masks, "stats": stats,
            "skipped": skipped, "size": small.size, "overlay": mask_overlay(small, masks)}


def luma_full(im, block=2048):
    """全尺寸 L* 图（分块算，避免一次性吃满内存）"""
    w, h = im.size
    src = np.asarray(im, dtype=np.uint8)
    Y = np.empty((h, w), np.float32)
    for y0 in range(0, h, block):
        y1 = min(h, y0 + block)
        lin = srgb_to_lin(src[y0:y1].astype(np.float32) / 255.0)
        Y[y0:y1] = luminance(lin)
    np.clip(lstar(Y), 0, 100, out=Y)
    return Y


def _median_field(masks, plan, full_size):
    """区域原图中位亮度场 Y_med(x,y)：各选区按其 ymed 做加权平均，再放大到全尺寸。"""
    mk = _as_masks(masks)
    if not mk:
        return None
    H, W = next(iter(mk.values())).shape[-2:]
    num = np.zeros((H, W), np.float32)
    den = np.zeros((H, W), np.float32)
    ok = False
    for gi, p in plan.items():
        m = mk.get(gi)
        if m is None or p.get("ymed") is None:
            continue
        num += m * np.float32(p["ymed"])
        den += m
        ok = True
    if not ok:
        return None
    Ym = (num / np.maximum(den, 1e-3)).astype(np.float32)
    if (W, H) != (full_size[0], full_size[1]):
        Ym = np.asarray(Image.fromarray(np.ascontiguousarray(Ym, np.float32), mode="F")
                        .resize(full_size, Image.BILINEAR), np.float32)
    return Ym


def micro_weight_field(masks, plan, full_size):
    """adams 微反差的权重场：只覆盖「岩石山体 / 天空 / 白色织物」，权重 = 选区软权重。

    只取 plan 里实际参与调整（已勾选）的这三类；没有这类区域时返回 None。
    """
    mk = _as_masks(masks)
    sub = {gi: {"stops": 1.0} for gi in plan
           if gi < len(GROUPS) and GROUPS[gi][1] in MICRO_KEYS and gi in mk}
    if not sub:
        return None
    r = _blend_field(mk, sub, full_size, attr=None)
    if r is None:
        return None
    F, coverage = r
    return (F * coverage).astype(np.float32)


def _micro_blur(L, sigma):
    """高斯模糊：小 sigma 用精确分离高斯；大 sigma（8K 微反差 ≈32px）用三遍盒式滤波逼近（O(N)）。"""
    if sigma <= 8.0:
        return gaussian_blur(L, sigma)
    r = max(1, int(round(0.5 * (math.sqrt(1.0 + 4.0 * sigma * sigma) - 1.0))))
    out = L.astype(np.float32)
    for _ in range(3):
        out = box_filter(out, r)
    return out


def apply_micro_contrast(im, weight, amount=MICRO_AMOUNT, sigma=None, block=1024):
    """亚当斯微反差 Clarity：OKLab 的 L 通道做非锐化掩模 L' = L + amount·(L − blur(L, σ))。

    σ = max(4, int(0.004·max(H, W)))（中半径提结构细节）；weight 为 0..1 权重场
    （岩石山体/白色织物区域）；L > 0.85 的极高光平滑衰减保护，防止亮边/白纱高光出白边。
    分块计算并向外扩 3σ 光晕，避免块缝；转回 sRGB 时做与 apply_adjust 一致的色域压缩。
    """
    src = np.asarray(im, dtype=np.uint8)
    H, W = src.shape[:2]
    if sigma is None:
        sigma = max(MICRO_SIGMA_MIN, int(MICRO_SIGMA_FRAC * max(H, W)))
    out = np.empty_like(src)
    R = max(2, int(3 * sigma + 0.5))
    for y0 in range(0, H, block):
        y1 = min(H, y0 + block)
        for x0 in range(0, W, block):
            x1 = min(W, x0 + block)
            w = weight[y0:y1, x0:x1].astype(np.float32)
            if float(w.max()) < 1e-3:
                out[y0:y1, x0:x1] = src[y0:y1, x0:x1]
                continue
            py0, py1 = max(0, y0 - R), min(H, y1 + R)
            px0, px1 = max(0, x0 - R), min(W, x1 + R)
            sub = src[py0:py1, px0:px1]
            lin = srgb_to_lin(sub.astype(np.float32) / 255.0)
            L, A, B = rgb_lin_to_oklab(lin)
            blur = _micro_blur(L, sigma)
            oy, ox = y0 - py0, x0 - px0
            hh, ww = y1 - y0, x1 - x0
            Lc = L[oy:oy + hh, ox:ox + ww]
            hp = Lc - blur[oy:oy + hh, ox:ox + ww]
            guard = 1.0 - _smoothstep(Lc, MICRO_HI_GUARD[0], MICRO_HI_GUARD[1])
            L2 = np.clip(Lc + amount * hp * w * guard, 0.0, 1.0).astype(np.float32)
            A2 = A[oy:oy + hh, ox:ox + ww]
            B2 = B[oy:oy + hh, ox:ox + ww]
            rgb = oklab_to_rgb_lin(L2, A2, B2)
            np.maximum(rgb, 0.0, out=rgb)
            Y2 = luminance(rgb)
            mx = rgb.max(-1)
            big = mx > 1.0
            if bool(big.any()):
                t = np.clip((1.0 - Y2) / np.maximum(mx - Y2, 1e-6), 0.0, 1.0)
                rgb = np.where(big[..., None], Y2[..., None] + t[..., None] * (rgb - Y2[..., None]), rgb)
            rgb = _soft_channel_cap(rgb)
            np.clip(rgb, 0.0, 1.0, out=rgb)
            out[y0:y1, x0:x1] = np.clip(lin_to_srgb(rgb) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return Image.fromarray(out)


def apply_plan_to(im, masks, plan, log=print, mode=None):
    """对全尺寸原图应用计划 → (结果图, 复测行)。

    mode="adams" 时：亮度调整使用区域中位亮度场做 S 型反差保真映射，完成后对
    岩石山体/白色织物追加一层微反差；追样片/reference 模式或未传 mode 时保持原样。
    """
    small = work_copy(im)
    zone0 = zone_of(luminance(srgb_to_lin(to_float(small))))
    guide = None
    if im.size[0] * im.size[1] <= GUIDED_MAX_PIXELS:
        guide = luma_full(im)
    S = stops_field(masks, plan, im.size, guide=guide, log=log)
    del guide
    dA, dB = color_fields(masks, plan, im.size)
    Ym = None
    if mode == "adams":
        try:
            Ym = _median_field(masks, plan, im.size)
        except Exception:
            Ym = None
    result = apply_adjust(im, S, dA, dB, Ymed=Ym)
    del S, dA, dB, Ym
    if mode == "adams":
        try:
            wm = micro_weight_field(masks, plan, im.size)
            if wm is not None:
                result = apply_micro_contrast(result, wm)
                del wm
        except Exception as e:
            log("  微反差没跑成（%s：%s），跳过" % (type(e).__name__, e))
    res_small = work_copy(result)
    rows = measure_after(res_small, masks, plan, zone_before=zone0, rgb_small=to_float(res_small))
    return result, rows



# ----------------------------------------------------------------------
# 手动微调（对所有选区生效的额外亮度/颜色层，B/A 两条路线都可叠加）
# ----------------------------------------------------------------------
MANUAL_MAX_STOPS = 2.0
MANUAL_MAX_CHROMA = 0.06


def manual_plan(manual):
    """{gi: {stops, da, db}}（键可为 str/int）→ 与 make_plan 同结构的 plan。"""
    plan = {}
    for k, v in (manual or {}).items():
        try:
            gi = int(k)
            stops = float(v.get("stops", 0.0) or 0.0)
            da = float(v.get("da", 0.0) or 0.0)
            db = float(v.get("db", 0.0) or 0.0)
        except Exception:
            continue
        if not (0 <= gi < len(GROUPS)):
            continue
        stops = max(-MANUAL_MAX_STOPS, min(MANUAL_MAX_STOPS, stops))
        da = max(-MANUAL_MAX_CHROMA, min(MANUAL_MAX_CHROMA, da))
        db = max(-MANUAL_MAX_CHROMA, min(MANUAL_MAX_CHROMA, db))
        if abs(stops) < 1e-4 and abs(da) < 1e-4 and abs(db) < 1e-4:
            continue
        plan[gi] = {"target": 0.0, "need": stops, "stops": stops,
                    "clipped": False, "display_limited": False,
                    "da": da, "db": db, "manual": True}
    return plan


def apply_manual_to(im, masks, manual, log=None):
    """把手动微调（亮度挡数 + OKLab Δa/Δb）叠加到已处理/原图上，返回 PIL Image。"""
    plan = manual_plan(manual)
    if not plan:
        return im
    guide = None
    if im.size[0] * im.size[1] <= GUIDED_MAX_PIXELS:
        try:
            guide = luma_full(im)
        except Exception:
            guide = None
    S = stops_field(masks, plan, im.size, guide=guide, log=lambda *a: None)
    del guide
    dA, dB = color_fields(masks, plan, im.size)
    return apply_adjust(im, S, dA, dB)


def merge_manual_into_plan(plan, manual):
    """A 路线：把手动微调叠加进现有 plan（不改原对象）。"""
    mp = manual_plan(manual)
    if not mp:
        return plan
    out = {k: dict(v) for k, v in plan.items()}
    for gi, m in mp.items():
        if gi in out:
            out[gi]["stops"] = float(out[gi].get("stops", 0.0) or 0.0) + m["stops"]
            out[gi]["da"] = float(out[gi].get("da", 0.0) or 0.0) + m["da"]
            out[gi]["db"] = float(out[gi].get("db", 0.0) or 0.0) + m["db"]
        else:
            out[gi] = m
    return out


# ----------------------------------------------------------------------
# 选区识别体检（界面「检测」按钮）：对常见失误做自动检查 + 显示样片保护提示
# ----------------------------------------------------------------------
def audit_segmentation(masks, stats, extra_notes=None):
    mk = _as_masks(masks)
    items = []
    if not mk:
        return {"ok": False, "items": [{"ok": False, "label": "选区", "detail": "没有识别结果"}]}
    H, W = next(iter(mk.values())).shape[-2:]
    npx = float(H * W)

    # 1) 权重范围/有限性
    bad = 0
    for m in mk.values():
        arr = np.asarray(m, np.float32)
        if not np.isfinite(arr).all() or float(arr.min()) < -1e-4 or float(arr.max()) > 1.001:
            bad += 1
    items.append({"ok": bad == 0, "label": "权重范围", "detail": "全部选区在 0~1 且无异常值" if bad == 0 else "%d 个选区数值越界" % bad})

    # 2) 重叠
    tot = np.zeros((H, W), np.float32)
    for k, m in mk.items():
        if GROUPS[k][1] in SOFT_KEYS:
            continue          # 人物软材质叠在场景上是有意为之（按概率取胜），不算景物重叠
        tot += np.asarray(m, np.float32)
    ov = float((tot > 1.1).mean())
    items.append({"ok": ov < 0.06, "label": "选区重叠",
                  "detail": ("重叠 %.1f%%（边界羽化正常）" % (ov * 100)) if ov < 0.06 else
                            ("重叠 %.1f%% 偏高，可能出现色块叠加" % (ov * 100))})

    # 3) 覆盖与人物软权重
    cover = float(sum(s.get("area", 0.0) for s in (stats or [])))
    items.append({"ok": cover > 0.35, "label": "选区覆盖", "detail": "覆盖画面 %.1f%%" % (cover * 100)})
    softs = [k for k in SOFT_KEYS if k in mk and GI[k] in mk]
    semi = 0
    for k in SOFT_KEYS:
        gi = GI[k]
        if gi in mk:
            m = np.asarray(mk[gi], np.float32)
            semi += int(((m > 0.05) & (m < 0.95)).sum())
    items.append({"ok": True, "label": "人物软边",
                  "detail": ("保留 %d 个半透明过渡像素（发丝/薄纱）" % semi) if semi else "未检测到半透明人物边缘"})

    # 4) 水面主块（人物遮挡会自然分段，不应碎成很多块）
    if GI["water"] in mk:
        b = np.asarray(mk[GI["water"]], np.float32) > 0.5
        lab, n = _label_components(b)
        big = 0
        if n:
            for ci in range(1, n + 1):
                area = int((lab == ci).sum())
                if area > 0.002 * npx:
                    big += 1
        ok = big <= 8 and int(b.sum()) > 0.002 * npx
        items.append({"ok": ok, "label": "水面选区",
                      "detail": ("主水面 %d 块，面积 %.1f%%（人物遮挡、梯田/池塘会自然分段）" % (big, 100 * float(b.mean()))) if ok else
                                ("水面被切成 %d 块，请检查岸边/人物周围是否误判" % big)})

    # 5) 远景山脚地面（画面上半部不应残留大块 ground；前景道路/地面多大都正常）
    if GI["ground"] in mk:
        gm = np.asarray(mk[GI["ground"]], np.float32) > 0.5
        garea = float(gm.mean())
        cut = int(round(0.55 * H))
        far = float(gm[:cut].mean() * cut / float(H))
        items.append({"ok": far < 0.035, "label": "远景地面",
                      "detail": ("画面上半部地面 %.2f%%（山脚碎块已并入岩石山体；弯进远景的真实道路会保留）；前景道路/地面 %.1f%%" % (far * 100, garea * 100)) if far < 0.035 else
                                ("画面上半部仍有 %.2f%% 地面选区，可能与山体重复" % (far * 100))})

    # 6) 样片保护/补全提示（说明哪些材质没有照搬样片）
    notes = []
    for line in (extra_notes or []):
        if any(w in line for w in ("保护", "不采信", "去色偏", "环境光", "无对应")):
            notes.append(line.strip())
    for line in notes[:6]:
        items.append({"ok": True, "label": "样片提示", "detail": line})
    return {"ok": all(i["ok"] for i in items), "items": items}

def ts():
    return time.strftime("%Y%m%d_%H%M%S")
