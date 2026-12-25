# 通用材质分割离线对照

## 模型和边界

[Apple DMS-46 官方仓库](https://github.com/apple-aiml-research/ml-dms-dataset)提供了[预训练模型压缩包](https://docs-assets.developer.apple.com/ml-research/datasets/dms/dms46_v1.zip)和[权重许可](https://github.com/apple-aiml-research/ml-dms-dataset/blob/main/LICENSE.txt)。本地权重放在 `data/models/material/DMS46_v1.pt`，许可与权重同目录。无需下载数据集。模型文件不提交至 Git，不会在运行摄像头时联网下载。

| 文件 | SHA-256 |
| --- | --- |
| dms46_v1.zip | `3aa3645927148e9ed64571bcbd6997efcc07378eb14690db328b5530de8460c1` |
| DMS46_v1.pt | `4261c0d88922c48116c4f5c4d5a04f6be25077d5b6840b2ff7f0aa068b5d9421` |

实际使用仓库的 Python 3.11 虚拟环境和 CPU PyTorch。仅在显式发起离线材质评估时加载模型，先验证权重摘要再加载 TorchScript。下载失败、缺少权重或校验失败时应停止该实验。现场默认预览、正式异常模型及 GPU 后端不变。

参照[官方推理脚本](https://github.com/apple-aiml-research/ml-dms-dataset/blob/main/inference.py)，输入为等比缩放至长边 512 的 RGB 图像，使用 Lanczos 和 ImageNet 归一化。第一个返回值已是类别图。玻璃在 46 个类别中的零基序号为 18，原始分类表编号为 20。用最近邻恢复输入分辨率，不对标签图做双线性插值。

- 仅输入图像。无柜体定位、颜色区间、预期玻璃数量或预设坐标。
- 每次取 0、0.5、1 秒三帧，按像素多数投票。保留孔洞、独立连通分量与非矩形边界。空掩码仍然代表有明确范围但没有玻璃，不能解释成全图开启玻璃过滤。
- 附加实验将投票结果的内部和外部作为 GrabCut 的前景与背景种子。在长边 512 工作图上，仅重估距边缘约 16 像素内的区域。前景和背景颜色分布来自当前图像。无有效内外种子时保留原掩码。
- 区域映射必须匹配本次图像尺寸。玻璃判断要求框及一像素外沿落在同一个连通区域内。已有的历史亮区判断可复查贴边框，但仍要求框本身位于该区域。运动轨迹和通用持续性检查保留全画面。

## 对比分割

从仓库根目录在 PowerShell 执行。仅用于离线对照，模型不参与学习。运行前将视频和相机标注配对，使用新的结果目录。

```powershell
$python = '.\.venv\Scripts\python.exe'
$model = 'data/models/material/DMS46_v1.pt'
$base = Join-Path '.local-validation' ('material-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
$fast = 'data/regression/clips/positive/pos_projectile_10events_wide_20260613_105301.mp4'
$normal = 'data/regression/clips/negative/neg_scene_001_30min_20260613_095718.mp4'
& $python scripts/compare_glass_material.py $fast configs/examples/cabinet_glass_fast.json "$base/fast" --weights $model --starts 0 480 960 2911 4775 8604 10866 12509 14845 16449 16792
& $python scripts/compare_glass_material.py $normal configs/examples/cabinet_glass_negative.json "$base/normal" --weights $model --starts 0 480 960 8639 10462 10818 14307 14551 20612 26011 36000 51000
```

每组独立提取，不使用监控界面的轮廓暂留。每个 `metrics.json` 保存视频、模型、标注及输出掩码摘要。以原图尺寸的同一份二值人工标注计算交并比、精确率、召回率和误分像素。原画面按时间组等权平均，去色和中心裁切是额外的压力测试，不应混入主结果。分数仅表示与当前固定参考的吻合程度，移机、变焦、遮挡、玻璃端点、镜面与显示屏都可能影响测量。

## 全链回归

```powershell
foreach ($h in 540,720,1080) {
    & $python scripts/replay_fast_pass_regression.py $fast "$base/dms-$h" --height $h --normalize-motion --recover-partial --multilight --short-residue --material-weights $model
    if ($LASTEXITCODE -ne 0) { throw "Regression failed at $h" }
}
& $python scripts/replay_fast_pass_regression.py $fast "$base/edge-1080" --height 1080 --normalize-motion --recover-partial --multilight --short-residue --material-weights $model --refine-material
```

用 `--auto-glass` 替换 `--material-weights $model` 可复跑几何基线。两者与手工指定 `--glass-regions` 互斥。每个分辨率先重采样，再提取启动掩码。保留 `startup-glass.png`、`fast.json` 以及逐帧检测记录。各分段使用同一份启动结果，后续抽查画面不会回填分区或规则。遇到不匹配的尺寸，保留普通检测。

[固定回归标准](glass-regions-and-scale.md)要求 23 个原段号逐一首次按时命中。同帧定位阈值为 IoU ≥ 0.30，新增命中不能抵消丢失或延迟。另须复核正常片的实际告警。通用模型的玻璃像素召回高也不能保证误报减少。当前记录均来自同一机位的开发录像，不能据此外推独立场景准确率、每小时误报或正式模型端到端延迟。

## 34 段快速物品和 30 分钟正常录像

继续使用上方 PowerShell 变量。每次从新目录开始。独立进程会临时将系统时钟函数替换为录像时间，按源帧计算延迟。

```powershell
& $python scripts/replay_fast_pass_regression.py $fast "$base/bursts" --height 1080 --normalize-motion --recover-partial --multilight --short-residue --material-weights $model --refine-material --temporal-recovery --active-warmup --merge-projectiles
if ($LASTEXITCODE -ne 0) { throw "34-pass regression failed" }
& $python scripts/replay_normal_stream.py --video $normal --output "$base/continuous" --material-weights $model
if ($LASTEXITCODE -ne 0) { throw "Incomplete normal replay" }
& $python scripts/group_projectile_alerts.py "$base/continuous" "$base/normal-incidents" --normal
if ($LASTEXITCODE -ne 0) { throw "Invalid normal trace" }
```

- 正片先处理 90 帧预热，再按固定窗口评分。用 `tests/fixtures/all_pass_baseline.json` 冻结 34 个首次命中帧，保留原有 23 段和 24 段检查。根据同帧标注和配准偏移重算 IoU，空白帧不补标。合并前后都必须过关，首报 ID 也必须一致。查看 `bursts/incidents/comparison.json`。
- 只对完成分级的影子快速告警合并。相机、区域和等级相同，且只有一条兼容运动轨迹时才关联。保留首报，后续证据的 ID 和合并原因写入每帧的 `links`。同一事件从首报起最多关联 0.5 秒。多人或多物密集穿行时仍可能误合并。原始日志不动，正式派发策略不变。
- 正常片校准后从第 0 帧连续处理到第 53,999 帧。模型、原片摘要、首次参考帧、帧序和处理结果可从 `continuous` 复核。中途只有进度和逐帧日志，需等 `negfast.json` 完成后再统计。不能用短窗拼接或早期检测头记录代替全程记录。
- 以同一条 `continuous/negfast-new.jsonl` 作为合并前输入。根据正常片标签，将各通道发出的影子告警都计为误报。每小时误报数等于告警条数除以 0.5 小时。分母包含校准、低光和场景拦截时间。查看 `normal-incidents/comparison.json` 的通道明细、帧状态和跳过原因。该值只描述这段开发片上的离线表现。
- 已有合并前正片日志时可直接执行 `& $python scripts/group_projectile_alerts.py "$base/bursts" "$base/rechecked"`。无需录像的单测保留 56 个已分级轨迹样本，执行 `& $python -m pytest tests/unit/test_all_pass_regression.py tests/unit/test_projectile_incidents.py tests/unit/test_replay_normal_stream.py`。

### 排查场景拦截

先检查 `unblocked_fraction`、`outcomes`、`scenes`。如果画面可配准但配置禁止复用，`alignable` 可能导致大段画面没有检测。此时必须同时标明有效检测时长，不能依据零告警判断场景安全。

在新的输出目录，将两个回放命令各增加 `--allow-alignable`，再执行正常片的分组命令。这个对照只在离线实例内允许使用场景保护验证过的单应矩阵做配准，保留未知、失配和校准拦截。记录在 `offline_overrides`。同一配置下分别比较合并前后，禁止将两种场景策略的数字直接当成去重收益。单应矩阵不能保证消除三维视差，现场继续使用原有场景策略。

### 已分级影子告警的外观复核

在同一配置下用新版脚本生成上述两组回放。两者均加 `--allow-alignable` 才能重现连续对齐实验。保留新生成的原始日志、热图支撑区域、配准矩阵和启动玻璃掩码，别用旧版缺少热图的日志代替。然后从仓库根目录执行以下命令。

```powershell
& $python scripts/review_appearance_replay.py $fast "$base/bursts" "$base/checked-fast"
if ($LASTEXITCODE -ne 0) { throw "First-report regression failed" }
& $python scripts/review_appearance_replay.py $normal "$base/continuous" "$base/checked-normal" --normal
if ($LASTEXITCODE -ne 0) { throw "Normal comparison incomplete" }
```

脚本按视频顺序重新解码，读取原始、未合并的影子告警，用相同变换把有告警的画面映射到启动参考图。只有无独立物品证据的 SSIM 信息级局部弱响应和玻璃上的常规持续变化进入过滤。复核会保护显著对比、色差及新边缘。Simplex 等独立通道、快速物品及不确定证据保留。两路都执行原来的快速物品合并。读取 `summary.json` 比较结果，`decisions.jsonl` 保留全部原告警和每条决策。原始热图范围 `map_support.bbox` 是局部异常区域，不能当作实物标注框。

按源帧 30600 到 34199（含首尾）统计第 17 至 19 分钟，同一帧的不同告警分开计。另报其余 28 分钟的数量以检查规则是否只对选中的片段有效。正常片按总时长换算每小时误报，另列场景拦截和全局运动跳过数。正片逐段核对 34 个首报 ID、源帧、位置和时限。这里只验证分级后的影子判断，检测器内部历史、在线通知和现场模型配置均保持原样。

### 追加多时段玻璃背景复核

使用同一批未经合并的原始分级记录。每次选一个新输出目录。指定 `--static-history` 后，基线包含上一节的外观复核，实验路在此基础上追加历史判断。两个输出都继续执行快速物品合并。

```powershell
& $python scripts/review_appearance_replay.py $fast "$base/bursts" "$base/history-fast" --static-history
if ($LASTEXITCODE -ne 0) { throw "First-report regression failed" }
& $python scripts/review_appearance_replay.py $normal "$base/continuous" "$base/history-normal" --normal --static-history
if ($LASTEXITCODE -ne 0) { throw "History comparison incomplete" }
```

如果启动掩码单独保存，通过 `--mask` 指向原 PNG。脚本验证掩码、配置、原片摘要与时间序列，重新解码源帧，复用原有配准和检测结果。使用这一方法的前提是上游逻辑和模型没有变化。更改上游后应从原片重新生成分级记录。每个流使用独立状态。正常片必须完整读到第 53,999 帧，快速片仅在原来的固定区间评分。

- `baseline/` 和 `filtered/` 保存合并前的两路输入，`before/` 和 `after/` 保存合并后的输出。`summary.json` 对比最终影子告警。`decisions.jsonl` 只记录通过旧外观复核的告警，每条有源帧、原始告警、是否保留、理由及可用的证据。
- 近期每秒一张，最多 90 张。较长历史每 5 秒一张，最多 180 张。两段取样不重叠。缩略图最大 480×270。当前帧先复核后入库，场景拦截、断帧、时钟回退和无效输入重置历史。启动参考不被新物品替换。
- 仅对单一常规持续变化、有效框、玻璃覆盖至少 60% 的小范围候选做判断。保留独立安全告警、非静态通道、证据不清的情形。反复外观需要旧样本和中途变化证据。暗影判断检查框内外变化、原有纹理与颜色，动态暗影再检查最近最多 20 个历史采样的同步变化。
- 同位置连续重复只追溯同摄像头、同区域、同等级、60 秒以内且位置高度重合的单个已保留首报。中间各个秒级采样都要保持外观，返回启动外观或出现新的局部差异会中断合并。检查 `continuous_repeat` 的 `first_id` 和 `first_frame`。仅统计位置交叠不会证明事件重复。
- 用静态正片历史上的实发告警复核原始 ID、源帧和同帧实物框。严格窗内命中、提前命中、手工注入框分开记录。固定快速窗口不覆盖静态召回。另在独立机位验证反复放置同款物品、短于一秒的移除和玻璃前新增小物品，再考虑调整在线流程。

本次静态对照的输入和评分脚本位于 `.local-validation/static-history-20261223/controls`，也包含在本地复核包中。用仓库中的 `tests/fixtures/static_history_baseline.json` 固定 6 个原始命中帧和实物框。重跑时保留目录层次及原片位置，使用新目录名。

```powershell
$static = '.local-validation/static-history-20261223/controls'
& $python "$static/score_controls.py" recheck
if ($LASTEXITCODE -ne 0) { throw "Static replay failed" }
& $python scripts/check_static_history_regression.py "$static/recheck"
if ($LASTEXITCODE -ne 0) { throw "Static anchor regression" }
```

检查脚本只统计实发账本，要求对应原始帧唯一匹配、IoU 至少 0.30，且自动掩码与全玻璃压力测试两路输入完全相同。手工框只用于独立压力检查。运行 `& $python -m pytest -q tests/unit/test_static_history.py tests/unit/test_static_history_regression.py tests/unit/test_appearance_review.py tests/unit/test_all_pass_regression.py` 检查历史时序、保护条件和首报约束。

### 统一材质分流对照

在离线影子链使用 `--material-routing`。对同一条未经合并的原始分级记录，基线独立重放外观和多时段背景判断，实验路对每个告警先查两份掩码，再执行对应通道的复核。实验路使用独立的历史实例，每帧核对旧判断是否一致。两个分支最后均执行已有快速物品合并。分流结果不回写主检测器、告警事件状态或通知。

需要和原片、视角、分辨率以及原分级记录一致的精修掩码和 DMS 原始投票掩码。默认文件分别是 `startup-glass.png` 和 `coarse.png`。也可以用 `--mask` 和 `--coarse-mask` 分别指定，脚本校验二值像素的 SHA-256。不能用精修掩码膨胀后代替初始投票。若上游检测器、配准或分割有变化，先重建输入日志。

```powershell
& $python scripts/review_appearance_replay.py $fast "$base/bursts" "$base/routed-fast" --material-routing
if ($LASTEXITCODE -ne 0) { throw "Material routing changed a protected first alert" }
& $python scripts/review_appearance_replay.py $normal "$base/continuous" "$base/routed-normal" --normal --material-routing
if ($LASTEXITCODE -ne 0) { throw "Incomplete paired replay" }
& $python -m pytest -q tests/unit/test_material_review.py tests/unit/test_glass_alert_shadow.py tests/unit/test_material_mask.py tests/unit/test_glint_shadow.py
```

- `decisions.jsonl` 每条对应一个未合并的原始告警。核对 `routes` 中各物体框、告警框和异常热图支撑框的粗、精覆盖率及所属区域。重复几何只记录一次。无有效位置时标记 `unknown`。未识别玻璃的区域标记 `ordinary`，该标记不推断具体材质。水面、烟雾、独立安全通道等不使用快速物品的高光规则。
- 玻璃内部、边界和普通区域都保留轨迹检测。边界复核要求粗掩码覆盖全框、精修覆盖至少一半，并能确定同一连通玻璃区域。观察到玻璃只触发复核，不直接删框。
- 对原生快速物品检查实测速度、亮芯、周边衰减和相对启动图的增亮。局部重复证据只回看最多 10 秒，长拖影的单点估速需要连续两步慢移才能被推翻。粗掩码单独支持的弱框仅能作为紧邻前一帧且被当前框完全包含的辅助证据。极小伴随亮点必须由同一玻璃上另一处已确认的重复高光佐证。独立保护告警、已恢复的轨迹、实测高速运动不受此规则抑制。
- 按 `baseline_keep` 和 `keep` 对比告警。检查 `before`、`after` 合并结果与首报 ID。对正常片的 12:00 至 13:00 使用源帧区间 [21600, 23400)，另报其余 29 分钟。该区间只用于评估。静态片重新评分时输入未经外观复核的 105 条事件，使用独立的自动区域和强制全玻璃测试。

本次三组对照保存在 `.local-validation/material-routing-20261223`。固定评估样本见 `tests/fixtures/glass_boundary_alerts.json`，仅用于核对基线中的 16 个原始框和实验路的新告警。下列命令同时验证正常片的完整时间线、34 段快速首报以及两路静态实物命中。

```powershell
$run = '.local-validation/material-routing-20261223'
& $python scripts/check_material_routing_regression.py "$run/normal" "$run/fast" "$run/controls/final"
```

