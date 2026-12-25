# 固定机位误报与漏报回放

## 生成第一阶段带框录像

在仓库根目录使用项目的 `.venv`。需要 PATH 中有 FFmpeg、ffprobe，FFmpeg 支持 libass、
drawtext 和 libx264，系统有中文字体。默认读取 `data/regression/manifest.yaml` 中的三段
1920×1080、30 fps 恒定帧率原片。输出为本地无声副本，在原画面下方增加 96 像素状态栏。
画面、网页和 CSV 的 F 0 均对应第一帧。保留原片和结果在本地，避免提交现场视频。

### 复算历史候选

```powershell
$archive = ".local-validation/clip-review-20261212"
.\.venv\Scripts\python.exe -B scripts/render_detection_review.py --archive $archive --output-dir "$archive/stage-one"
```

此模式复用该批原片的检测记录。它会重新计算快速轨迹、静态候选与粗框的空间匹配和分组统计，
不会重新推理主模型或产生线上告警。归档随本机数据保留，单独检出代码不含录像、粗框或观测流。

- 快速分支使用 `fast`、`negfast` 的 `.done.json`、`.jsonl` 和 `fast-reference.json`。
  轨迹的每一点都要落在同一次经过，且与该帧粗框的交并比达到 0.30。未标位置的帧不能补算命中。
- 静态分支使用 `alignment` 下的 `static` 和 `negstatic` 记录、`reflection/*.review`、
  `small-objects/*.v3.jsonl` 和 `small-objects/static.v3.summary.json` 的标注窗口与粗框。
  小物品补框只用于离线分析。先在配准坐标中评分，再把候选逆投影到原片。每次观测显示 6 帧。
  正常片中原始、结构筛选和反光筛选按采样去重。右侧玻璃区只用来统计，不能直接屏蔽。
- 此批录像参与过调试。另取独立正负录像检验泛化效果。正常片中出现候选并不代表发出告警。

### 对同一批录像运行改进版

先生成上面的基线，再运行以下命令。每一步使用相同的原片和原始检测记录，复用同一批粗标，
并把新增证据写到 `improvement` 子目录。无需连接摄像头，也不会更改基线视频。

```powershell
$archive = ".local-validation/clip-review-20261212"
$python = ".\.venv\Scripts\python.exe"
& $python -B scripts/run_reflection_recovery.py --archive $archive
& $python -B scripts/run_static_recovery.py --archive $archive
& $python -B -m argus.validation.fast_recovery --archive $archive --video-root data/regression
& $python -B scripts/render_detection_review.py --archive $archive --improved --output-dir "$archive/stage-two"
& $python -B scripts/compare_replay_reviews.py --before "$archive/stage-one" --after "$archive/stage-two" --fail-on-regression
```

比较工具会按原片摘要、帧数和标注窗口检查两次回放是否可比。查看 `stage-two/comparison.md`，
逐条查看原有命中是否丢失，再核对正常片筛选前后数量。改了像素规则须先重新提取相应证据，
单用 `--assemble` 不会解码原片提取新证据。

- 反光观察器区分闭合边界和开放亮纹，并保护紧密颜色残差、低反差表面和小块实体。
  `review_state=weak_boundary` 表示双空景不能解释变化，但局部新边界证据弱。
  这类框保留橙色供复核，不能用它证明没有物品。统计时同一次采样可同时有强、弱两种框。
  判断反光本身的收益时使用 `after_background`，仅看 `kept` 会把另行分流的弱边界也算进去。
- 快速分支从原观测流选择运动时段，用原片历史差分提取变化区域。遇到全局运动时只接受
  方向与速度一致的三点轨迹。无遮挡的短促运动可以用两个占主要变化面积的点复核。
  新轨迹至少有一个框要离开画面边缘。新增且落在已标经过以外的帧列为待核，未纳入命中率。
- 静态补框要求当前像素有变化证据，只对有连续支持的目标尝试修正边界，不能用历史框空填断点。
  被反光规则或弱边界分流的原框不能通过扩大同一框恢复。新增局部轨迹和静态补框暂限离线验证。
  反光判读已用于现场旁路诊断，正式告警逻辑与默认模型保持原样。

### 复核最终告警

使用[验证机运行手册](gpu-validation-runtime.md)里的完整 Torch/CUDA pipeline 命令，
指定同一机位、模型版本、已审批场景和校准基线，使用 `--sample-every 1`，不截断。
回归结果在本机可用后，将下面的 `$run` 指向这一次的报告目录。该命令与候选模式使用不同目录。

```powershell
$run = "data/regression/reports/current"
.\.venv\Scripts\python.exe -B scripts/render_detection_review.py --video-eval-dir "$run/video_eval" --output-dir "$run/review"
```

逐片核对 `video_eval/<clip_id>.json` 的原片 SHA-256、机位、帧率、帧号、告警归属与完整性。
只有可验证坐标的最终告警画蓝框。缺框、处理失败、场景阻断和未标注的时段分别提示。
事件召回、每小时误报数和 P95 延迟采用原回归报告的正式统计。播放器不会批准上线或切换模型。

### 查看与重跑

打开结果目录的 `index.html`，点击案例可定位，方向键逐帧，空格播放或暂停。
候选模式另有 `highlights.mp4`，含快速慢放、静态薄弱时段和正常片代表性案例。
`report.md`、`events.csv`、`review.json` 用于复查和比较。三片分别有独立 MP4 和校验记录。

只重跑一片时，在原命令后追加 `--clip fast`、`--clip static` 或 `--clip normal`。
三片齐备后用原命令加 `--assemble` 复核片源、叠框内容与成片摘要，重新生成网页和报告。
若框或画面文字改变，需要先重跑对应单片。`--skip-highlights` 跳过剪辑。
支持 Intel Quick Sync 的机器可加 `--qsv` 加速视频编码，这个选项与模型推理设备无关。

先固定同一机位、区域、模型、校准表和阈值。每次只改一个变量。第一轮要查清哪些静止干扰触发了快速告警、低对比度目标在哪一帧消失，以及静态告警是否落在正确位置。新增定位与位移结果只供诊断，不会发告警或增加正式召回。

## 在实际检测流程里查看反光和三点轨迹

`configs/default.yaml` 的示例摄像头已开启两项旁路。已有配置若省略 `detection_shadow`，两项默认关闭。每台摄像头独立设置。修改后在重新加载摄像头配置、重建流水线时生效。旁路沿用原来的场景检查、检测模式和各检测器开关，既不授权场景也不更改告警。可分别设为 `false` 关闭。

```yaml
detection_shadow:
  trajectory: true
  reflection: true
  reflection_reference: null
  reflection_max_pixels: 65536
```

**反光复核需要一张同机位、不同反光状态的空景图。** 先固定机位与曝光，确认已安装的主场景参考可用。在单独的准备时段取无遮挡、无物品的 PNG，预先配准到主参考，相同分辨率。不要自动选取现场首帧或把其他摄像头的样图当作空景。主参考在摄像头详情 `GET /api/cameras/{camera_id}/detail/json` 的 `scene_guard.reference_sha256` 字段中标识，使用的是解码图像指纹。副图使用文件 SHA-256，两种值不可互换。

下例在 PowerShell 中把人工核实后的空景放入默认数据目录。若改过 `storage.baselines_dir`，请在其父目录下创建同级的 `reflection_references`。文件内容和名称必须匹配。

```powershell
$emptyView = 'C:\capture\empty-aligned.png'
$imageHash = (Get-FileHash -LiteralPath $emptyView -Algorithm SHA256).Hash.ToLowerInvariant()
$folder = New-Item -ItemType Directory -Force -Path 'data/reflection_references'
Copy-Item -LiteralPath $emptyView -Destination (Join-Path $folder.FullName "$imageHash.png")
Write-Output $imageHash
```

把该摄像头的 `reflection_reference: null` 替换为以下映射，填入两个 64 位小写十六进制值。只有在可信主参考安装时才读取副图。主参考切换、回滚或拒绝后重新核对绑定。指纹不一致、图像相同或解码失败时停用该次反光复核，不影响主检测。

```yaml
reflection_reference:
  scene_sha256: "<scene_guard.reference_sha256>"
  image_sha256: "<PNG 文件 SHA-256>"
```

通过 `GET /api/cameras/{camera_id}/diagnostics?limit=50` 查看最近帧的 `stages[].metadata`。接口单次最多 200 帧。诊断缓存在内存，需留存逐帧证据时使用完整回放。单个框与背景相容不代表整个画面没有物品。

- `reflection_shadow` 只复核持续变化分支当帧真实观测的框，使用已配准、已应用实际微平移且未遮罩的画面。每个框记录 `track_id`、检测坐标中的左上右下边界、`matches_background`、残差和新轮廓面积。先查 `reference_state`，正常为 `ready`。缺图为 `missing_alternate_reference`，错绑为 `scene_reference_mismatch` 或 `image_hash_mismatch`。总框面积超过 `reflection_max_pixels` 时整批跳过，记录 `budget_exceeded` 和 `required_pixels`。快速告警走提前返回时标记 `fast_path`。这些状态均不提供反光否定证据。
- `trajectory_shadow` 在快速检测返回告警前记录 `proposals`。原检测入选框优先，剩余名额允许置信度低至原门槛与 0.50 的较小值。弱候选不会分配正式轨迹或进入告警。相邻位移为 `adjacent`，中间有一次有效观测未找到对应物品、随后满足三点约束的为 `triple_gap`，用前后帧验证短暂强候选为 `triple_single`。查看 `frame_ids` 与 `boxes` 可逐点复核，输出时间以最后一点为准。一个物品可能有多个位置证据，不能按框数当作事件数。
- 实机使用采集单调时钟。1080p 开发参数按时间差折算每秒 1,440 至不足 7,200 像素，两段速度比 0.5 至 2，方向余弦至少 0.8。单帧强信号还要求前后各一帧有唯一符合的路径，框面积比在 1/3 至 3。真实缺帧、时间跳变、来源切换、曝光恢复、全局运动与长边抑制会打断轨迹。缺测或 `observer_error` 单独统计。其他分辨率和实机时钟抖动需重新验证。

在 `evaluate_pipeline_video` 中，显式的 `reflection_reference_path` 可在回放时提供第二张空景。已有配置绑定时仍校验两个指纹。原离线 `reflection_review` 会另行计算完整复核，实机旁路可能因面积预算跳过。逐帧字段为 `trajectory_shadow` 和 `reflection_shadow`，汇总字段为 `detection_shadow`，回归报告的 **Detection Shadow** 表列出状态、证据数和观察器本机耗时。未知帧率或抽帧回放的轨迹标为 `unverified_timing`。统计排除未计分帧及跨过它们的轨迹。旁路耗时不含原检测器提取候选的开销，须另测整机采集到告警的延迟和丢帧。

## 先做一轮开发用对照

建议录制 1920×1080、恒定 60 FPS 原片。每段开头保留至少 30 秒稳定画面用于预热，保留原始时间戳。正常训练、校准、调试与盲测分开录制。每段记录真实 `source_session_id`，同一会话裁切出的片段不能充当独立来源。

| 片段 | 建议内容 | 要核对的问题 |
| --- | --- | --- |
| 正常干扰 | 15 分钟，含空景、经过、伸手后离开、反光和明暗切换 | 各类干扰发出多少条告警，重复了多久 |
| 静态变化 | 新增、拿走、移位各 3 次，手离开后保持至少 10 秒 | 静态检测有没有被首帧快速告警抢先，最终报在哪一处 |
| 快速通过 | 深浅两色小物体各 3 次，另补一次快速进入后停留 | 哪些有位移但未报警，哪些只有单帧，哪些重复报警 |

事先约定每个区域允许的操作。无效遮挡等时段提前标入 `ignore_ranges`。以上数量用于调试。正式验收仍按[当前发布契约](../acceptance.md#当前-production-发布契约沿用严格门禁不作能力分档)准备独立样本，开发片不参与盲测。

## 怎样标

每个片段独立一份 JSON。源帧从 0 开始，首尾都计入。框为原视频像素 `[左, 上, 右, 下]`，不含右、下边界。以下均为格式示例，请按实际录像标注。

静态片在手离开且变化稳定后开始计时，拿走标原位置，放入标新位置。移位先按一个事件标业务关心的位置，并在复核记录中保留另一端。当前单框匹配无法证明新旧位置属于同一物品，不能用两个重叠事件凑样本量。

```json
{
  "positive_ranges": [
    {"name": "拿走-01", "start_frame": 2400, "end_frame": 3000, "bbox": [600, 400, 640, 440]}
  ],
  "ignore_ranges": []
}
```

快速片从首次可见标到末次可见。`boxes_by_frame` 的键是源帧号，优先于固定框。缺框不插值，单帧只记录位置。

```json
{
  "positive_ranges": [{
    "name": "浅色滑过-01",
    "start_frame": 2400,
    "end_frame": 2402,
    "boxes_by_frame": {
      "2400": [600, 400, 640, 440],
      "2401": [624, 400, 664, 440],
      "2402": [648, 400, 688, 440]
    }
  }],
  "ignore_ranges": []
}
```

清单用 `kind: static_foreign` 搭配 `expected_detection_types: [persistent_change]`，或用 `kind: projectile` 搭配 `expected_detection_types: [fast_motion]`。正常片用 `kind: negative`，无正例也留一份空标注。一个有标注的片段中，未被正例和忽略区间覆盖的帧按正常样本计。

## 怎样跑

在具备对应模型及审批场景的验证机上使用[完整回放命令](gpu-validation-runtime.md#回归验证)。同时指定与原片匹配的清单、配置、模型版本、场景、基线和语料根目录。NVIDIA 主模型用 `torch-cuda` 和 `model.pt`。选择 `--evaluation-mode pipeline --sample-every 1` 并写入新的输出目录。不要用首帧替代审批参考，历史 JSON 也不能补出当时未保存的候选。

在开发机上可以运行以下纯逻辑测试，无需模型及相机。

```powershell
.\.venv\Scripts\python.exe scripts/run_local_functional_tests.py --suite review --filter "test_run_regression_suite or test_motion_review or test_spatial_review"
```

## 怎样读报告

先读 `regression_report.md`，再用 `regression_report.json` 的片段和事件名找到 `video_eval` 下逐帧记录。

1. **False Positive Burden** 将原始误报告警数及每小时条数、按事件合并的 FP/h、误判采样帧占比、最长合并跨度分开看。跨度含告警之间的空档。旧检测器的 `legacy_gap` 仅为按时间合并的估计，无完整告警 ID 时不估计每小时告警条数。新报告的 `fp_grouping_policy` 为 `argus.incident-or-alert.v1`，旧报告不会自动重算。
2. **Final Alert Location Review** 对同一源帧、同一条最终告警核对类型和检测框，IoU ≥ 0.30 记为 `matched`。区分 `wrong_location`、`wrong_type`、`no_alert`、`missing_ground_truth`（缺有效标注框）与 `missing_location`（告警缺框）。时间命中不能单独证明位置正确。
3. **Fast Motion Replay Comparison** 中 `Selected` 是原检测器选中的候选帧数，`Displaced` 是较宽候选范围内有位移的帧数，两者可以重叠。整帧统计会包含无关目标。逐事件表只在标注框附近计数，前后两帧都对上同一目标才计一次位移。分母为 0 表示没有可比较的帧对。
4. 对漏报先查 `failed_frames`、`score_eligible`、`scene_guard` 和 `fast_motion_review.state`。帧完整且目标有候选时再查 `candidate_records`、`suppression_reason`、`alert_ids` 和最终框。静态模型若报告 `calibration saturated` 或 `cannot reach threshold`，先核对分数分布、预处理、模型版本和实际加载的校准表，再用独立正常会话校准。

位移实验沿用原检测器的尺寸、掩码和候选数限制，仅用剩余名额保留置信度低至 `min(0.50, 当前阈值)` 的候选。只比较相邻有效源帧，中心点须互为唯一最近邻，框面积比在 0.5 到 2 之间，位移至少 4 且小于 120 像素，速度至少 240 像素/秒。这些参数只用于本轮诊断。时间由帧号和文件报告的 FPS 推算，不能据此验证变帧率、采集丢帧或实机吞吐。

先检查每个新增命中和原命中丢失的案例，尤其是极短目标和经过后停留的目标。只有同片对照显示正常干扰减少、原有真例保留、短目标的损失可解释，才考虑改变在线告警。发布仍需独立盲测和长稳证据。

## 机位漂移时怎样复核

先按稳定、缓慢漂移和明显偏移分段。每段分别报告计划采样数、场景允许检测的帧数、实际处理帧数和被阻断的时长。默认配置下 `alignable` 表示几何上可以配准，`allow_alignable: false` 仍会阻断检测。停检期间零告警不能证明误报减少。检查候选时同时看有新观测的帧数、新观测框总数和达到每帧上限的次数，同一帧可能有多处干扰。

离线回放只在真正做过透视校正的帧上写入 `scene_guard.homography`，包含沿用前一次矩阵的帧。位置复核先将原始标注框四角投影到参考画面，取轴对齐外接框，再减去实际应用的 `alignment_shift_px`。快速目标的相邻两帧各用自己的变换。旧记录若只写明做过校正，却没有可用矩阵，对应位置无法验证，按 `unverified_geometry` 处理。

用固定参考连续测量同一张有纹理的输入，位移应保持一致。若长期运行后大量微对齐跳过，先核查参考缩图有没有被窗口函数反复改写。运行以下回归可以复查微对齐、背景预筛和回放坐标。

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/unit/test_alignment.py tests/unit/test_prefilter.py tests/unit/test_spatial_review.py tests/unit/test_pipeline_scene_guard_integration.py tests/unit/test_pipeline_video_eval.py
```

## 玻璃或显示屏的局部变化

在同一构图下，另取一张经人工核实的空景图，包含想复核的另一种反光状态。事先将它对齐到主参考图，排除摆放、拿走、遮挡等变化，记录采集时间和来源。不要从待测物品出现后的帧自动学习背景。额外参考应来自单独的准备时段或会话，不参与计分。尺寸和文件哈希检查无法证明图中的确是空景。

开发回放时，在现有 `evaluate_pipeline_video(...)` 的 Python 调用中加上 `reflection_reference_path=额外空景图片路径`。省略该参数时不执行反光复核。额外图片只用于离线分析，不替代场景参考或模型绑定，不会改变告警与判分。

- 顶层 `reflection_review` 中的 `frames_with_candidates` 和 `frames_with_unexplained_candidates` 比较有新观测的帧与仍有待查候选的帧。后一项只考虑双参考检查。若要叠加结构检查，另行按同帧同一候选比对，避免把原本就不通过结构检查的框算成新增收益。
- 每帧的 `reflection_review.candidates` 只包含当帧新观测。复核先还原实际场景校正和微平移，在候选处比较亮度、色差范围和新轮廓。`matches_background` 仅表示与两张空景的像素变化范围相容。透明、低对比度或小物品也可能相容。一个框相容不能排除同帧的其他框。按 `state_counts` 单列阻断、缺观测、未能核对坐标及排除的帧。
- 参数用于 1080p 开发片。按相同时段同时看候选帧、连续出现区间、同位置真实遮挡、同帧其他物品和微小物品保留数。候选减少但间断增多时，应按真实告警 ID 和冷却规则复核重复推送。不要将此诊断直接作为线上屏蔽条件。

## 静态物品没有被完整定位时

离线调用 `evaluate_pipeline_video(..., reflection_reference_path=第二张空景路径, review_static_proposals=True)`。两张空景的要求同上。开关默认关闭。开启后只写入 `static_proposal_review`，不回填原始候选、模型分数、最终告警或正式评分。

- 逐帧先看 `state`。排除帧、场景阻断、无法还原几何变换、显式跳过持续变化检测或大范围变化都会打断小目标的连续计时。复核搜索配准后的完整画面，未套用区域遮罩，也能在原检测器缺少记录的帧上独立提出位置。含屏蔽区的项目需要另查这些框是否在检测区域内。
- `proposals` 的 `bbox` 是检测坐标中的左、上、右、下边界。对原始标注先应用实际配准和微平移。`chroma` 查亮度相近但颜色改变的区域，`compact` 查小面积强反差。后者连接短断口时，只统计真实变化像素。两者都要求至少 5 个连续采样且持续至少 2 秒。`fragment_group` 仅按同帧真实观测、出现时间和上下邻接关系组合定位，保留来源 `track_ids`。不能用组合矩形的面积替代实际变化面积。
- 顶层分别统计 `state_counts`、`frames_with_proposals` 与 `proposal_counts_by_kind`。在正常片检查新增框、已有框和新增框同时出现的帧、场景阻断和全局变化。正片逐窗口对比同帧位置、连续匹配采样长度、中点和窗口外的附加框。对框重叠度按未舍入的数值判定。中点粗框沿用到整个窗口只适用于物品保持静止的探索性复核。

这些像素参数针对 1920 × 1080 的开发录像。物品短边和面积仍按项目验收边界单列。独立会话、实机主模型、最终告警 ID 和延迟验证完成前，不能把辅助定位计入正式召回率或每小时误报数。

## 并行复核最终告警

在独立进程中按源帧率运行。以下开关仅供开发录像诊断，默认关闭。回放器会临时替换进程时钟。现场服务不能在同一进程中执行这段回放。

```python
from argus.validation.pipeline_video_eval import evaluate_pipeline_video

result = evaluate_pipeline_video(
    video_path, config_path="configs/default.yaml", camera_id="c",
    sample_every=1, glass_alert_shadow=True, recover_fast_shadow=True,
)
primary = result["alerts"]
peer = result["glass_alert_shadow"]
assert peer["failures"] == 0
graded = [item for item in peer["alerts"] if item["score_eligible"]]
```

相同片源先只开 `glass_alert_shadow`，检查既有飞物告警是否保留。再加开 `recover_fast_shadow`，检查三点补检产生的变化。补检需要摄像头开启 `detection_shadow.trajectory`，且必须逐帧回放。未设置模型或未绑定经批准的参考时，只能做诊断。GPU 验收必须按目标摄像头显式指定匹配的模型、版本和场景档案，验证实际加载的是 torch-cuda。

### 重复亮斑的对照

保留上述两个开关，用同一份参考和相同的预热区间，再把 `suppress_glints_shadow=True` 传给 `evaluate_pipeline_video`。手动挂载时等效调用为 `primary.attach_glass_alert_shadow(peer, recover_fast=True, suppress_glints=True)`。默认关闭。筛选仅作用于影子分级器，主路强候选和诊断记录保持原样。

- 在快速检测器实际使用的图像中检查小而接近白色的亮心、邻域反差和亮度过渡。按 1080p 标定，半径 48 像素，保留最近 10 秒内最多 600 个有亮点的帧记录。只有附近至少两个不同的历史帧有同样特征，且没有相邻帧快速位移或三点轨迹支持时，才过滤当前强候选。弱观测可作历史证据，不能单独触发过滤。
- 查看 `frames[].glass_alert_shadow.glint_rejections` 的位置、亮度、对比度和核心像素数。亮斑候选数量与最终告警条数分别统计。场景保护拦截的帧应单列。对照组和实验组必须逐一核对原来命中的穿行 ID、同帧位置及第一次命中时刻。无标注区间消失的框保留复核。
- 未指定永久屏蔽区。微小高亮物品经过反复闪烁的位置时仍存在误过滤风险。参数来自开发录像，其他分辨率的等比换算也需要重新验证。

- 主链提供观测，影子使用另一个无回调的管线实例独立运行分区、告警分级及去重。影子不会投递、落库或加入主链统计。逐帧检查 `frames[].glass_alert_shadow` 中的状态和告警，失败帧不可当作正常负例。调用方手动挂载时使用 `primary.attach_glass_alert_shadow(peer, recover_fast=True)`，在每帧返回后立即读取，传入 `None` 可解除挂载。两个实例都由调用方关闭。
- 玻璃复核使用当前流的两个临时观测和约 4 秒历史。第二张取自至少 60 秒后没有新静态框的采样，无法保证无人或无物。长时屏幕样本库没有随此次接入。飞物强候选直接走原有分级。三点分支只补充有连续帧记录的弱观测，跳过曝光保护、全局运动、缺帧与无效输入。跨空帧时排除原位置继续出现的闪动点。
- 对照同一有效时间段的告警类型、同帧标注与位置。多条告警命中同一次穿行只记一次，缺标帧单列。正常片按合格时长计算每小时误报。分段回放不用于估计连续误报率，也不要把各分支隔离回放的误报率相加。

仅研究某条分支时，可用 `python -m argus.validation.alert_shadow_replay TRACE.jsonl OUTPUT_PREFIX --recover-fast` 重放已归档的快速检测观测。配套同名 JSON 必须含原片路径、SHA-256 和总帧数，JSONL 覆盖 30 FPS 连续源帧，每行含 `i` 及适用的 `candidates`、`review`、`skip`。静态归档按 6 帧一步，同时传入 `--geometry` 指定逐帧变换。此工具只执行对应通道的分级，不能代表完整运行时。

### 固定亮区和原位残影的对照

在三点补检和重复亮斑过滤都开启的影子分支上，给 `evaluate_pipeline_video` 追加 `suppress_stationary_shadow=True`。直接挂载时使用 `primary.attach_glass_alert_shadow(peer, recover_fast=True, suppress_glints=True, suppress_stationary=True)`。三个选项默认都关闭。主路的告警、回调、模型和场景保护策略不变。

- 只对当前强候选判断。前四帧中至少三帧在原处有重叠观测，且上一帧也有重叠时，检查局部灰度是否基本稳定。有场景参考时，再检查原有亮区是否稳定、重新亮起，或沿边缘发生局部变化。参考由调用方提供，禁止根据告警坐标写死屏蔽区。
- 有三点运动支持或至少两点实测速度达到 1440 像素/秒时保留快速目标。单帧拉丝长度推算的速度不能证明物体已发生位移。全局运动、过长连通域会断开轨迹，可用的已对齐图像仅作下一帧亮度对照。丢帧、参考变化和无效输入清空历史。
- 仍查 `glint_rejections`。新增原因包括 `stationary_contrast`、`settled_highlight`、`highlight_restored` 和 `highlight_edge`。每条记录对应候选，最终告警要在分级、去重后另算。仅在已有亮区内短暂出现且缺少运动证据的物体仍可能被误滤。

连续快速分支对照需要归档的原始观测与对应原片。两次都读取每一帧，第二次用原片第 0 帧作为离线参考。对比两个输出前缀的 `-new.jsonl`，各自的 `-old.jsonl` 都是未加影子规则的主路。同框、同帧、同类型、同分数核对主路，忽略运行时生成的告警 ID。

```powershell
python -m argus.validation.alert_shadow_replay TRACE.jsonl before --recover-fast --suppress-glints
python -m argus.validation.alert_shadow_replay TRACE.jsonl after --recover-fast --suppress-glints --suppress-stationary
```

### 23 段快速物品固定回归

`tests/fixtures/fast_pass_regression.json` 固定了录像 SHA-256、回放区间、34 段穿行的逐帧粗框、原来命中的 23 个 ID 和首次位置命中帧。普通单测直接回放已记录的轨迹。原片保存在本地时，再用以下命令独立进程回放完整检测链。每次指定新的结果目录，避免覆盖对照。

```powershell
python -m pytest tests/unit/test_fast_pass_regression.py tests/unit/test_stationary_shadow.py tests/unit/test_alert_shadow_replay.py -q
$clip = "data/regression/clips/positive/pos_projectile_10events_wide_20260613_105301.mp4"
python scripts/replay_fast_pass_regression.py $clip .local-validation/fast-before --baseline
python scripts/replay_fast_pass_regression.py $clip .local-validation/fast-after
python scripts/check_fast_pass_regression.py .local-validation/fast-after --output .local-validation/fast-check.json
```

检查器只计影子分级器最终发出的快速告警。逐帧应用对齐偏移，要求同帧与标注框 IoU 至少 0.30。缺标处不插值。任何原命中丢失或首次命中变晚都会失败，新增命中不能抵消。检查器退出码 0 表示通过，1 表示命中退化，2 表示输入不满足检查条件。详见 `regression.json` 中的 `lost`、`late`、`gained` 和 `unmatched`。

该分段回放使用录像首帧作为离线场景参考，无正式主模型。场景保护阻断、缺帧、影子失败要视为不可验收。P95 从每段首个标注帧到首次位置命中帧计算，取排序后第 ⌈0.95 × 命中数⌉ 项。另行复核非标注区间告警变化。独立录像、真实场景参考和 torch-cuda 的验证仍须单独执行。

### 多光照参考和短时残影

保留 `recover_fast`、`suppress_glints` 和 `suppress_stationary`，在挂载影子时追加 `multilight=True`、`short_residue=True`。两个开关可分别关闭做对照。在 `evaluate_pipeline_video` 中对应 `multilight_shadow` 和 `short_residue_shadow`。不改变主检测器、场景参考、场景拦截和告警投递。

- 连续运行时，影子在已对齐、无候选、无全局运动的观测中最多每 10 秒采一次样。半分辨率图像的边缘通过相位相关检查，响应低于 0.5、位移超过 0.75 个工作像素或强亮像素超过整幅图 20% 时弃用。只在内存中累计最近 120 秒的亮区记录，要求同一像素至少亮过 3 次。当前候选仍需符合亮区恢复或亮度稳定的条件。暗物遮挡没有恢复亮度时不会单凭历史亮区过滤。更换参考图、切换场景或时钟倒退会清空旧记录。
- 分段回放时，在预热和模式切换后调用 `prime_video_lighting(cap, main, shadow, start, fps)`。只从同一原片读取计分起点之前 120 秒至之前 10 秒之间的固定间隔样本，校验配准后重新定位到起点。此处有历史原片可回读，与现场无历史画面的冷启动有区别。回放元数据的 `lighting_samples` 记录采纳的源帧号。
- 短时残影只检查由前一帧弱框扩大的小框。原框必须完全被包含，面积增长到 1.5 至 3 倍，扩张后不超过 256 平方像素，质心速度不超过 150 像素/秒。需有连续两次局部变暗且没有明显回亮。实测高速或三点运动证据仍优先。阈值来自 1080p 开发片，未在其他机位标定。
- 查看 `glint_rejections` 下的 `history_highlight_restored`、`history_settled_highlight` 和 `short_fade`。一个事件可以多次过滤候选，最终效果以对照组与实验组各自分级后的告警为准。

在仓库虚拟环境下执行以下对照。旧版使用单参考和原位残影规则，因此不要传更早版本的 `--baseline`。每次使用新的输出目录。

```powershell
$clip = "data/regression/clips/positive/pos_projectile_10events_wide_20260613_105301.mp4"
python scripts/replay_fast_pass_regression.py $clip .local-validation/single-light
python scripts/replay_fast_pass_regression.py $clip .local-validation/multiple-lights --multilight --short-residue
python -m pytest tests/unit/test_multilight_shadow.py tests/unit/test_fast_pass_regression.py -q
```

正常片的分段回归使用 `neg_scene_001_30min_20260613_095718.mp4`。中心帧依次是 8639、10462、10818、14307、14551、20612、26011。每段独立初始化，取中心帧前 210 帧作为场景参考，预热 90 帧。计分从中心前 120 帧至中心后 30 帧，两端都包含。两组使用相同的场景参考，逐帧比较主路输出、对齐、检测器候选和不可计分原因。另行检查持续变化与异常告警。不要将这些挑选出的片段换算成每小时误报率。

