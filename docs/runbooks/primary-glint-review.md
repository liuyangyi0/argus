# 主链玻璃亮斑复核

适用范围为已经安装可信场景参考和同视角双层玻璃掩膜的相机。保持默认关闭。应用层显式调用 `enable_fast_recovery()`，再在同一参考上调用 `enable_primary_glint_review(refined, coarse)`。两个掩膜均为原分辨率的布尔数组。参考画面更换后需要为新视角重新提供掩膜。回放入口传入由同一片源启动时生成的 DMS46 掩膜，不依赖柜体颜色、机位坐标、时间段或影子链的判定结果。

## 触发与保护

旧主链原生快速检测在当前帧出现强亮斑时生成候选。单点速度来自拖影长度乘配置帧率，不能当作跨帧位移。主链快速通道还有 0.96 的即时告警分数下限。目标分钟 36 个框各只有一个轨迹点，候选置信度约 0.60–0.66，最终都成为高分告警。

每帧记录同一玻璃面附近的弱候选和重复亮点。原生检测、轨迹恢复、分级和去重保持原顺序。主链在分级合并后、保存及回调前逐条复核。这样既不会让后续同轨候选递补，也能保留同帧不同物品。

- `repeated_glint` 需要玻璃内部紧凑的亮核、周围亮度衰减和两个不同历史帧的近邻证据。同一窗格才可计票。
- `glass_glint` 复用边界复核。粗分割必须完整覆盖，精分割须有足够重合，亮度变化、亮核形状和时间证据也须吻合。
- `companion_glint` 只对同一玻璃面上已有独立重复亮斑佐证的微小伴随光点生效。
- 保护实测多点轨迹、轨迹恢复、同框三点运动佐证、目标安全告警和多物体告警。静态与异常通道不进入此复核。无有效证据或复核失败时保留原告警。切换流、时间中断和参考变化时不能沿用旧历史。
- 事件日志 `main.glints_before_delivery` 单列被拦截的原分级、检测框、材质路径和光学证据。`merged_before_delivery` 继续只记录重复告警。`tests/fixtures/primary_glint_baseline.json` 中的框与帧号只供回归验收。

## 回放与复核

从仓库根目录使用本地虚拟环境。快速片沿用 [主链恢复流程](primary-fast-recovery.md)，在 `scripts.replay_fast_pass_regression` 的 `--primary-recovery` 后增加 `--primary-glints`。检查时用当次的主链 `fast-old.jsonl`。全通道正常片入口可执行下列命令，需本机有原片与模型。

```powershell
$py = '.\.venv\Scripts\python.exe'
$video = 'data/regression/clips/negative/neg_scene_001_30min_20260613_095718.mp4'
$run = '.local-validation/glints-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
& $py -B -m scripts.replay_normal_stream --video $video --output "$run/normal-input" --material-weights data/models/material/DMS46_v1.pt --allow-alignable --primary-recovery --primary-glints
if ($LASTEXITCODE) { throw 'normal replay failed' }
& $py -B -m scripts.review_appearance_replay $video "$run/normal-input" "$run/normal" --normal --material-routing --mask "$run/normal-input/startup-glass.png" --coarse-mask "$run/normal-input/coarse.png"
```

在 `scripts.check_event_decisions` 中同时指定新正常片复核输出与 `--normal-raw` 对应的原始输入，程序将逐帧核对前后账目。验收固定片源时要求 43 条旧分级全部可追溯，且 [12:00, 13:00) 内没有快速告警。若升级检测器后输入发生变化，应复核新旧框差异。

## 2026-12-23 的验证口径

本轮采用分支对照。正常片按原速时间戳依序解码 54,000 帧，复用场景与配准记录，重新计算原生候选、轨迹恢复和主链快速分级。再用同批候选与配准像素执行主链复核，独立检查投递前的逐框差异。未重新推理正常片其他通道。静态分级复用全片已有的 5 Hz 观测，并针对 6 个已知响应重算 3,708 帧原生快速检测和轨迹恢复。快速正片用 SSIM 本地回放，按 34 段固定标注核对首报帧。该流程不涉及 GPU 部署与外部通知。

结果和复核代码在 `.local-validation/primary-native-20261223/`。其中 `post/summary.json` 和 `normal/audit.json` 对应本轮正常片。`result/summary.json` 仅取本轮快速正片部分，正常和静态部分是旧事件基线。剩余的宽亮区和静态对比变化需独立验证，不宜靠扩大点状反光的尺寸门槛解决。
