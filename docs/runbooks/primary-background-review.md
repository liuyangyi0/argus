# 快速告警的多时段背景复核

该功能默认关闭，仅用于离线验证。保持原有分级、轨迹恢复、安全通道和静态物品决策不变。每个相机、参考图与视频流独立管理历史。启用前需要两张已配准的材质图，分别用于粗分割与边界细化。

## 工作方式

1. 使用当前帧之前 120 秒内的已配准画面。同一段有效历史每隔至少 10 秒采样一次，跳过有候选的帧、配准不合格的帧和过曝帧。用半分辨率亮区计数保存信息，阈值为灰度 225。亮区须在至少三个不同时刻出现。
2. 将当前检测框内的亮暗变化与前一帧及历史亮区比较。玻璃内部可以检验高亮恢复和边缘遮挡。粗细掩码无法确认同一玻璃区域时，只对已稳定的历史亮区做复核。普通区域仅考虑连续三帧有重叠证据且当前变化微弱的局部反差。
3. 两点轨迹要能对应连续两帧真实选中的候选。低速两点可以复用原有的玻璃反光判据。亮斑恢复使检测框扩大时，要求前一帧已判定亮斑恢复、同一玻璃区域、旧框完全被包含、没有独立的明显变化。速度按 1080p 参考尺度换算。
4. 恢复轨迹、已有独立轨迹佐证、安全告警、多目标、三点及以上轨迹、速度不可信或高速运动不在此处拦截。全局运动会中断轨迹关联，帧跳变或换流清空历史。替换参考图后旧材质复核失效。
5. 分级和同一物品合并后，在发出告警前执行复核。保留每次拦截的原告警与判据，位于主链事件记录的 `glints_before_delivery`。复核异常时放行原告警。

## 重跑快速物品

在仓库根目录运行，使用新的输出路径。下方预热实验每段单独从前两分钟原始画面取样，跳帧后先完成检测器首帧初始化，再写入历史。它检验的是历史已建立时的复核行为，不能代替同一机位长时间实测。

```powershell
$python = '.\.venv\Scripts\python.exe'
$pos = 'data/regression/clips/positive/pos_projectile_10events_wide_20260613_105301.mp4'
$weights = 'data/models/material/DMS46_v1.pt'
$flags = @('--multilight', '--allow-alignable', '--active-warmup', '--temporal-recovery',
           '--short-residue', '--normalize-motion', '--recover-partial', '--refine-material',
           '--material-weights', $weights, '--event-evidence', '--primary-recovery', '--primary-glints')
& $python -m scripts.replay_fast_pass_regression $pos .local-validation/bg-control @flags
& $python -m scripts.replay_fast_pass_regression $pos .local-validation/bg-cold @flags --primary-background
& $python -m scripts.replay_fast_pass_regression $pos .local-validation/bg-primed @flags --primary-background --prime-primary-background
& $python -m scripts.check_fast_pass_regression .local-validation/bg-primed --primary
```

检查主链 `fast-old.jsonl` 的 34 个独立告警 ID、每段首报时刻和 IoU。对照 `tests/fixtures/all_pass_baseline.json` 的截止帧，IoU 至少 0.30，不补插标注空帧。影子链原有的 23 段验收单独保留。由视频帧差得到的首报延迟不包含设备推理和消息传送用时。

## 连续原片复验

下面的命令走完整离线流水线，适合独立复验。用同一份正常片、同一配置，分别启用和关闭新开关。CPU 回放可能耗时较长。分析报告中的快速通道专项重算另行使用原有配准及场景状态记录，不能代替全部通道的在线验收。

```powershell
$neg = 'data/regression/clips/negative/neg_scene_001_30min_20260613_095718.mp4'
$common = @('--video', $neg, '--material-weights', $weights, '--allow-alignable',
            '--event-evidence', '--primary-recovery', '--primary-glints')
& $python -m scripts.replay_normal_stream @common --output .local-validation/bg-normal-control
& $python -m scripts.replay_normal_stream @common --output .local-validation/bg-normal-checked --primary-background
```

正常片的检查按同一位置、同一帧和数量核对分级前后记录。历史单点版本保留原始 43 条及其中 36 条密集反光的基准。当前分级要求弱单点积累证据，单独冻结了 25 条主链原始告警。两组基准都只用于验收，不在运行时读取。若更换分级器，应先核对新旧逐框差异，避免把基准变化算成改进。

## 上线前

保留开关对照，在独立录像验证暗色物体、掠过反光边缘、短暂遮挡、不同分辨率和机位突变。核查未标注的额外告警和被拦截的目标。对新机位及实际 GPU 主模型分别统计快速、静态和全通道每小时误报数、分场景召回及 P95 延迟。只在保留原始告警的影子环境中试运行，未达到验收要求前不要更改默认运行配置。
