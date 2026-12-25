# 主链快速轨迹恢复与离线回归

## 接入范围

单相机启用 `fast_motion.enabled` 后，可在该相机的 `fast_motion` 下配置 `recover_trajectories: true`。默认关闭。本次回放通过 `--primary-recovery` 开启，未改运行配置。关闭开关并重新创建管线即可退回旧路径。不能据此认定已在现场生效。

1. 原生快速检测优先。在相机独立的短时历史中，使用尺度归一化后的弱候选三点轨迹和已配准图像的前景轨迹。两种来源分别标记为 `three_points` 与 `temporal_three_points`。不读取影子链的告警、标注、区域坐标或录像帧号来决定是否发报。
2. 原生选中时不补报。全局运动帧不确认端点，切流重置历史。断点恢复仍要求两段按实际时间计算的速度比不低于 0.60。使用 `recovery_origin` 区分来源，保留三个实测点和独立轨迹 ID。
3. 恢复结果进入主链分区分级。与其他通道同帧出现时保持分开分级。已分级的快速告警在回调和持久化之前按轨迹合并，同一流和区域内保留首报。`merged_before_delivery` 记录原告警和首报的关联，便于逐帧核查。影子链独立运行。
4. `scripts.check_event_decisions` 根据回放元数据开启主链回归检查。新增分支必须保留 34 个主链命中和首报时限。片段以固定标注的可用帧计算，框与标注的 IoU 至少为 0.30，不跨空缺插值。单看回放入口的历史子集计数不足以验收。

## 从仓库根目录复跑

以下命令依赖本机的原片、DMS46 权重、既有正常片诊断日志和上一轮静态基线。请为每轮使用新的工作目录。两个回放程序 `scripts.replay_fast_pass_regression` 和 `scripts.replay_normal_stream` 都支持 `--primary-recovery`。前者的 `fast-old.jsonl` 始终表示当次主链，`fast-new.jsonl` 表示当次影子链。新旧主链对比必须跨两轮读取主链文件。

```powershell
$py = '.\.venv\Scripts\python.exe'
$video = 'data/regression/clips/positive/pos_projectile_10events_wide_20260613_105301.mp4'
$normal = 'data/regression/clips/negative/neg_scene_001_30min_20260613_095718.mp4'
$v = '.local-validation/clip-review-20261212/alert-shadow/glint/residual/multilight/scale/material/boundary/recovery/merge/review'
$u = '.local-validation/material-routing-20261223'
$m = '.local-validation/multiframe-20261223'
$p = '.local-validation/primary-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
& $py -B -u -m scripts.replay_fast_pass_regression $video "$p/final/fast-input" --multilight --allow-alignable --active-warmup --temporal-recovery --short-residue --normalize-motion --recover-partial --refine-material --material-weights data/models/material/DMS46_v1.pt --event-evidence --primary-recovery
if ($LASTEXITCODE) { throw 'fast replay failed' }
& $py -B -u -m scripts.review_appearance_replay $video "$p/final/fast-input" "$p/final/fast" --material-routing --mask "$p/final/fast-input/startup-glass.png" --coarse-mask "$p/final/fast-input/coarse.png"
if ($LASTEXITCODE) { throw 'material review failed' }
& $py -B -m scripts.check_event_decisions "$u/normal" "$p/final/fast" "$m/static-run/final" "$p/result" --fast-raw "$p/final/fast-input" --normal-raw "$v/all"
if ($LASTEXITCODE) { throw 'evidence checks failed' }
& $py -B -m scripts.check_normal_fast_recovery $normal "$v/all" "$p/normal" --workers 8
if ($LASTEXITCODE) { throw 'normal recovery checks failed' }
```

## 2026-12-23 离线结果

| 检查 | 关闭恢复 | 开启恢复 |
| --- | ---: | ---: |
| 主链快速片段命中 | 3/34 | 34/34 |
| 影子链命中 | 34/34 | 34/34 |
| 快速片段主链快速告警 | 6 | 36 |
| 正常片主链快速告警，固定上游输入 | 43 | 43 |
| 已知静态响应，含提前 | 6/6 | 6/6 |
| 静态标注窗内命中 | 3/10 | 3/10 |

快速片对同一份 10 组 34 段标注窗口执行主链回放，含 90 帧预热和 1,151 帧评估。61 条快速分级结果在回调前合并 25 条，保留 36 条。首报中两种恢复来源各 17 段，首报延迟 P95 为 0.50 秒。第 6869、6878 帧另两条未匹配告警在旧主链也存在。异常模型使用 CPU 的 SSIM 回退，离线允许可配准帧。这里的延迟由录像帧差计算，不含推理耗时或通知耗时。

正常片顺序解码 54,000 帧，固定原生候选、姿态和微配准，重算两条恢复路径。31,696 个候选中未生成新增轨迹，归档主链原有 43 条快速告警也未因合并改变。复用了旧日志做其他通道的事件对照。静态片复跑 6 个窗口共 3,708 帧的快速候选，用整片已有的 5 Hz 静态观测重做分级，160 条静态记录不变。S01、S03、S06 在窗内，S04、S09、S10 提前，S02、S05、S07、S08 仍未命中。

本轮数据位于 `.local-validation/primary-recovery-20261223/`。`final/fast-input/` 为主链回放，`normal/reconciliation.json` 为负片按分钟核对，`static/speed/` 为加入速度一致性约束后的静态验证，`static/current/` 为约束前对照。`result/summary.json` 中正常和静态两项来自旧日志，需结合上述单独复测结果解读。

上线前仍需使用独立机位的连续录像，按目标机实际 `torch-cuda` 模型和配置完成端到端 A/B，固定真值和事件去重口径，检查最终投递的每小时误报、召回和延迟。此次数据不能外推到新场景。
