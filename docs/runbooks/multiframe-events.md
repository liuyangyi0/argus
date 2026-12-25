# 多帧事件决策与主影对照

本阶段关注同一目标断轨、跨通道重复和分级证据。主链依旧负责投递。新决策在独立旁路生成事件提议，沿用既有检测器、分级阈值和玻璃确认机制。没有启用新模型或更换生产通知策略。

## 运行边界

- 在 [DetectionPipeline](../../src/argus/core/pipeline.py) 上调用 `enable_event_evidence()` 开始新会话。需要比较玻璃影子链时，先接入已有的 `attach_glass_alert_shadow`。每帧结束后调用 `event_evidence(frame_number)`，只保留当前帧，由调用方决定是否落盘。帧号不符或记录失败会报错。默认不向磁盘写入新日志。
- [EventEvidence](../../src/argus/alerts/event_evidence.py) 记录每个参与分级的区域、类型、事件键、输入分、输出分、目标、轨迹来源、告警 ID 或压制原因。未进入分级的原始检测候选和分发后的投递状态仍需从各自环节查证。影子故障不应影响原有投递，录像核对遇到缺帧或故障应停止出具结果。
- [MultiFrameDecisions](../../src/argus/alerts/event_decision.py) 的每个实例只服务一条链和一个流。输入为同一帧的全部分级告警，包含空帧。源会话、画面尺寸、帧号或时间不连续及不可用画面会清除关联。下游材质拒绝记录不能作为新事件的起点。事件键按流、分支和首次告警 ID 解释。
- 快速分支复用 [ProjectileIncidents](../../src/argus/alerts/projectile_incidents.py) 的因果轨迹合并。静态分支要求同摄像头与区域、单目标、有独立证据、框 IoU 至少 0.80，后一次观测的时间跨度覆盖首次报告。分别保存两条通道的轨迹 ID。同通道换 ID、有多种匹配、明显分离、缺乏足够证据时保持独立。保留首报后最多 60 秒的关联历史，不随重报无限延长。
- `open` 为初次报告或需独立保留的报告，`merge` 关联到首次，`upgrade` 表示既有事件有更高级别的已分级告警，`reject` 保存材质复核拒绝原因。升级不会恢复前置分级器已压制的告警。这个范围尚未覆盖目标解除、通知重试等完整生命周期。
- [Simplex](../../src/argus/prefilter/simple_detector.py) 的静止持续时间已改为使用源时间戳。超出 `alerts.temporal.max_gap_seconds`、时间回退或非有限时间会清除累计。已观测到物品消失时重新计时。此处改动对实际管线生效，和旁路开关独立。

## 离线复测

在仓库根目录运行。脚本依赖原录像、DMS 权重、项目虚拟环境及已完成的材质复核归档。使用新的输出目录，以免覆盖上轮结果。

```powershell
$py = '.\.venv\Scripts\python.exe'
$video = 'data/regression/clips/positive/pos_projectile_10events_wide_20260613_105301.mp4'
$u = '.local-validation/material-routing-20261223'
$normalRaw = '.local-validation/clip-review-20261212/alert-shadow/glint/residual/multilight/scale/material/boundary/recovery/merge/review/all'
$m = '.local-validation/multiframe-20261223'
$out = Join-Path '.local-validation' ('event-check-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
& $py -B -m scripts.check_event_decisions "$u/normal" "$m/fast" "$m/static-run/final" $out --fast-raw "$m/fast-input" --normal-raw $normalRaw
```

要对快速片重新做上游检测，再执行以下命令。需要同一份 30 FPS 录像及配置。正常整片工具 `scripts.replay_normal_stream` 同样支持 `--event-evidence`。整片必须保持顺序输入。

```powershell
$new = Join-Path '.local-validation' ('paired-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
& $py -B -m scripts.replay_fast_pass_regression $video "$new/fast-input" --multilight --allow-alignable --active-warmup --temporal-recovery --short-residue --normalize-motion --recover-partial --refine-material --material-weights data/models/material/DMS46_v1.pt --event-evidence
& $py -B -m scripts.review_appearance_replay $video "$new/fast-input" "$new/fast" --material-routing --mask "$new/fast-input/startup-glass.png" --coarse-mask "$new/fast-input/coarse.png"
& $py -B -m scripts.check_event_decisions "$u/normal" "$new/fast" "$m/static-run/final" "$new/result" --fast-raw "$new/fast-input" --normal-raw $normalRaw
```

复核脚本先验证未合并的原始记录和材质台账，再逐帧重放。`main` 为离线主链，`shadow` 为未作额外材质复核的影子链，`reviewed` 为材质复核后，`forced` 为静态全玻璃对照。`checked_runtime_frames` 仅统计同时具有实际接线证据的计分帧，0 表示使用已有分级输出复算。`summary.json` 在全部检查通过后写出。压缩逐帧明细中保留关联键、原始输入及拒绝原因。静态复核步骤见本地 [静态复测说明](../../.local-validation/multiframe-20261223/static-run/README.md)。

## 2026-12-23 实测范围

| 输入 | 比较结果 |
|---|---|
| 快速片 90 帧预热、1,151 帧计分，34 段 | 主链保住原有 3/34，影子保住 34/34。56 条快速报告归为 34 条，与之前离线合并一致，34 段首报未改变 |
| 静态片 35,999 帧，5 Hz 重算持续变化候选 | 双路分级与既有观测逐帧核对，仅新分配 ID 不同。3 件窗内命中与 3 件提前响应全部保留，之前的 4 件漏检未补回 |
| 正常片归档 54,000 帧 | 复用已存的分级记录。材质复核后 87 → 83，4 次合并来自持续变化与 Simplex。没有重跑 30 分钟的上游检测，无法用此结果判断计时改动对整片的影响 |

静态复核沿用原有 1 Hz 机位姿态和启动材质图。首次新快速回放沿用经过哈希核对的同源粗掩膜进行材质复核，后续工具也会直接保存该掩膜。快速片按冻结区间跳读，原目标框与时间条件不变。当前结果仅作开发回归。未评估生产 GPU、独立机位、真实投递和每小时误报。详见本地[对比报告](../../.local-validation/multiframe-20261223/index.html)。
