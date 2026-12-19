# 区域曝光工具（Zone Exposure Tool）

> 本地运行的「按区域」追色工具：AI 先把照片分成 12 类材质/景物区域，再把样片的影调与色彩按区域迁移到客片，输出原尺寸成片。
>
> **照片只在本机处理，不上传云端。**

![对比页效果](docs/screenshots/05_result_auto.png)

## 它能做什么

- **自动识别区域**：人物 5 种材质（皮肤 / 头发 / 白色织物 / 深色衣物 / 鞋子）+ 景物 7 类（天空 / 草地植被 / 树木 / 岩石山体 / 水面 / 建筑 / 地面道路），其余归「其他」不调整。
- **按区域追色**：每种材质按样片「中位数对中位数」匹配亮度，并用 OKLab 色度迁移追色（限幅 0.10，暗部自动减半）；样片里没有的类不动。
- **一条龙**：拖入客片 + 样片后自动「识别 → 学样片风格 → 追色 → 出成片」，并切到「对比」页；左栏「自动追色」可取消勾选，改为只识别、手动点「应用调整」。
- **忙时界面不锁死**：识别/追色过程中可继续缩放看图、切页、看日志、取消当前任务、拖新图抢占重来。
- **可微调**：强度 0~150%；出片后按区域微调亮度 / 冷暖 / 色度，松手自动重出整图。
- **批量**：整个文件夹按同一套样片风格处理。
- **原尺寸输出**：不做缩放；实测 5464 × 8192（44.8MP）照片全自动流程约 85 秒（RTX 5060 Laptop 8GB）。

| 识别中（界面不锁死） | 区域识别页 |
|---|---|
| ![识别中](docs/screenshots/02_busy_photo_only.png) | ![区域识别](docs/screenshots/06_seg_tab.png) |

## 快速开始

**Windows（推荐）**

1. 装好 Python 3.10+（推荐 3.12），安装时勾选 *Add python.exe to PATH*。
2. 双击 `1_安装.bat`（装 pillow / numpy / torch / transformers，约 300~600MB）。
3. 双击 `2_运行.bat`，浏览器会自动打开界面（默认从 `http://127.0.0.1:8765/` 起找可用端口）。

**手动启动（任意系统）**

```bash
pip install -r requirements.txt
python app.py            # 自动打开浏览器；加 --no-open 只启动服务
```

**命令行**

```bash
python zone_tool.py step2 客片.jpg --ref 样片.jpg
python zone_tool.py step3 客片.jpg --ref 样片.jpg --strength 1.0
```

## 首次运行：模型自动下载

仓库**不包含**模型权重。首次识别会自动下载到 `模型/`（已 gitignore），下载后离线可用：

| 模型 | 用途 | 大小 | 许可证 |
|---|---|---|---|
| [OneFormer Swin-L (ADE20K)](https://huggingface.co/shi-labs/oneformer_ade20k_swin_large) | 景物语义分割（首选） | ~840MB | MIT |
| [Mask2Former Swin-B (ADE20K)](https://huggingface.co/facebook/mask2former-swin-base-ade-semantic) | 景物语义分割（回退，仅本地已有才用） | ~820MB | Other（见模型卡） |
| [SegFormer-B2/B0 (ADE20K)](https://huggingface.co/nvidia/segformer-b2-finetuned-ade-512-512) | 景物语义分割（再回退，自动下载） | ~110MB | Other（NVIDIA 许可，见模型卡） |
| [BiRefNet-lite-matting](https://huggingface.co/ZhengPeng7/BiRefNet_lite-matting) | 人物抠图（首选） | ~85MB | MIT |
| [ViTMatte-small-composition-1k](https://huggingface.co/hustvl/vitmatte-small-composition-1k) | 人物抠图（回退） | ~100MB | Apache-2.0 |
| [segformer_b2_clothes](https://huggingface.co/mattmdjaga/segformer_b2_clothes) | 人像材质解析 | ~105MB | Other（见模型卡） |

- 下载默认走 `https://hf-mirror.com`；可设环境变量 `HF_ENDPOINT` 换成其他镜像或官方地址。
- OneFormer 下载失败会自动回退到 Mask2Former / SegFormer，不影响出片。
- 模型权重遵循各自的许可证，其中标注 **Other** 的模型可能限制商用，商用前请自行核对模型卡；本仓库代码以 MIT 许可发布。

## 使用流程

1. **载入客片**：拖进「客片」框 / 点框后 Ctrl+V 粘贴 / 点「选文件」。松手即自动识别；只拖了客片时先识别完（可看识别叠加图与分区表），不出成片。
2. **载入样片**：拖进「样片」框。默认「自动追色」已勾选 → 自动学样片风格 → 追色 → 出成片，自动切到「对比」。
3. **不想自动追色**：取消勾选左栏「自动追色」→ 只识别，点「2 应用调整」才出成片。
4. **微调**：出片后拖动「强度」或按区域微调（亮度 / 冷暖 / 色度），松手自动重出。
5. **结果**：在 `输出/` 文件夹（界面右上角可直接打开）。

**忙的时候可以做什么**

| 操作 | 效果 |
|---|---|
| 缩放 / 拖动 / 切页 / 看日志 | 照常可用 |
| 点「取消当前任务」 | 到下一个检查点停下；已算完的识别结果保留，下次不重跑 |
| 拖入新客片 / 新样片 | 取消当前任务，按新图重来；旧任务结果不会写回 |
| 点「重新识别」/「重新出图」 | 取消当前任务并重跑对应阶段 |
| 连续点「重新出图」 | 只保留最后一次（读最新强度/微调） |

## 12 类区域是怎么分的

- **人物（软选区）**：`抠图 alpha × 材质占比`，边界半透明过渡，发丝/头纱薄边不会被一刀切。
- **景物（互斥分区）**：每个像素只归一个景物类，交界带两侧权重之和恒为 1；B 引擎再把边界收窄到 2~4px，山脊/水岸不出现混色晕带。
- 更细的算法说明见 `使用说明.txt`。

## 目录结构

```
app.py                本地 HTTP 服务 + 任务调度（标准库，无 flask）
engine.py             识别 + 追色核心（分割 / 抠图 / 材质 / 匹配 / 输出）
engine_b.py           B 引擎：语义 LUT 颜色迁移（按材质逐像素查表）
zone_tool.py          命令行入口
ui/index.html         单页前端（每 0.5s 轮询 /api/state）
1_安装.bat / 2_运行.bat  Windows 一键安装 / 启动（中文 GBK 编码）
自检/selftest.py      合成数据自检（不需要模型 / 网络）
自检/test_engine_b.py B 引擎自检
samples/              演示用网图（Pexels，见 samples/CREDITS.md）
docs/screenshots/     界面截图
模型/                 首次识别自动下载（已 gitignore）
输出/                 成片与批次结果（已 gitignore）
```

## 自检

```bash
python 自检/selftest.py
python 自检/test_engine_b.py
```

不依赖 torch、模型权重或网络。

## 性能参考

测试机：RTX 5060 Laptop 8GB，Python 3.14，torch CUDA。

| 场景 | 耗时 |
|---|---|
| 1600 × 1067：识别 + 学风格 + 追色出片 | 约 20~40 秒（首次含模型加载） |
| 5464 × 8192（44.8MP）：全自动流程 | 约 85 秒，输出保持原尺寸 |

耗时随 GPU/CPU、照片尺寸、是否首次加载模型而变化；没有 GPU 也能跑，但明显更慢。

## 隐私说明

- 照片只在本机处理，**不上传任何服务器**；唯一联网行为是首次下载模型权重。
- `模型/` 与 `输出/` 均已 gitignore，不会进入仓库。
- 仓库内 `samples/` 的样例图均来自 Pexels 公共图库（见 `samples/CREDITS.md`），不含任何用户客片。

## 已知限制

- `1_安装.bat` / `2_运行.bat` 为 Windows 中文 GBK 批处理；macOS / Linux 请直接 `python app.py`。
- 首次识别需要联网下载模型（首选组合约 1.1GB）。
- 景物分类基于 ADE20K 通用类别，极端场景（夜景、室内、微距）可能误判，可用按区域微调修正。
- 人物材质解析对遮挡严重、非常规服饰的边界可能不准。

## 致谢

[OneFormer](https://github.com/SHI-Labs/OneFormer) · [Mask2Former](https://github.com/facebookresearch/Mask2Former) · [SegFormer](https://github.com/NVlabs/SegFormer) · [BiRefNet](https://github.com/ZhengPeng7/BiRefNet) · [ViTMatte](https://github.com/hustvl/ViTMatte) · [Pexels](https://www.pexels.com)

## License

代码：[MIT](LICENSE)。模型权重与样例图片遵循各自许可证（见上）。
