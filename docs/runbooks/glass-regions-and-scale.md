# 固定机位玻璃候选与快速物品回归

## 采集与预览

保持全画面采集、原始录像和统一运动轨迹。允许同一个物品从普通区域进入玻璃，再从另一侧离开。区域边界不会裁剪原图或截断轨迹。

当 Argus 的相机采集源运行时，`SurfaceTracker` 在后台抽取三帧，每次至少间隔 0.5 秒，识别之后等待约 15 秒再开始下一轮。只有浏览器直连视频、Argus 没有采集帧时，预览拿不到候选。每路最多一个任务在执行或排队，多个相机共用一条后台线程。会话、重连代号或分辨率变化都会清理旧结果。

- 检测器在长边 960 的工作图上提取重复出现的带边框四边形，检查框线、内外亮度、纹理与邻近面板。三个样本至少两个吻合才输出。它适合类似文件柜的正面镜头。无框玻璃、水面和一般材质语义识别没有经过验证。柜门、海报或屏幕也可能被误认。
- 概览、详情、视频墙和区域编辑底图使用 `GET /api/cameras/{camera_id}/surfaces`。候选显示虚线，人工确认的轮廓显示实线。预览开关只隐藏或显示轮廓。
- 一轮刷新部分缺失时，若可见面板仍有充分的几何对应，允许暂留上一轮的缺失轮廓一次。界面显示“暂留”数量。该轮廓不参与新一轮投票或告警。镜头大幅变化时重新提取，人工标注在同一画幅下无法自动判断移机，移机、变焦或裁剪后须重新校准。
- 相机字段 `auto_glass_regions` 默认开启，设为 `false` 可停用自动提取。`glass_regions` 默认为空，有人工标注时优先使用人工标注。标注仅提供位置，不能自动开启告警过滤。

## 人工校准

示例在 `configs/examples/cabinet_glass_fast.json` 与 `configs/examples/cabinet_glass_negative.json`。两个视角有差异。请依据对应相机画面确认轮廓，避免照抄其他机位坐标。可将校准页导出的 JSON 对象作为该相机配置的 `glass_regions` 字段，以下仅说明数据结构。

```yaml
camera_id: example
auto_glass_regions: true
glass_regions:
  version: 1
  camera_id: example
  reference_size: [1920, 1080]
  regions:
    - id: pane-1
      polygon: [[0.12, 0.18], [0.29, 0.18], [0.29, 0.68], [0.12, 0.68]]
```

坐标按画面宽高归一化，原点在左上角。要求同一相机、相同比例、唯一 ID 以及简单凸多边形。确认时检查裁切、柜门边缘、把手及玻璃下沿。标注文件与状态接口的格式不同，状态中的 `material`、`carried` 等展示字段不能直接作为标注字段。

## 回放与验收

从项目根目录执行，每次选择新的输出目录。下列命令在同一条录影上测试三种输入分辨率。FFmpeg 解码后先缩放像素，再进入检测器。额外支持 1440 与 2160，但从 1080p 放大的图像不会产生原片没有的细节。

```powershell
$clip = 'data/regression/clips/positive/pos_projectile_10events_wide_20260613_105301.mp4'
$run = Join-Path '.local-validation' ('glass-scale-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
foreach ($height in 540, 720, 1080) {
    $out = Join-Path $run "$height"
    .\.venv\Scripts\python.exe -B scripts/replay_fast_pass_regression.py $clip $out --height $height --normalize-motion --recover-partial --auto-glass --multilight --short-residue
    if ($LASTEXITCODE -ne 0) { throw "Regression failed at $height" }
}
```

- `--auto-glass` 从录像开头第 0、15、30 帧提取标注，评分时固定这份候选，以便复现。找不到稳定候选时，此项专用实验会明确失败。用 `--glass-regions configs/examples/cabinet_glass_fast.json` 可切换为人工划分。两个参数互斥。两者都不用时保留此前全图影子实验。
- `--normalize-motion` 把速度、距离、评分长度和面积换算至 1920×1080 参考尺度，输出框和告警仍使用输入像素。固定视场是前提。这个开关会改变离线实验两侧共享的运动观测，因此同次回放的 old/new 只能比较分级策略，跨尺度比较须用相同标注重新验收。
- `--recover-partial` 是可选的三点补救实验，要求先启用归一化。优先用原判据。在更严格的方向一致性下，允许局部框增长或非等间隔的速度差单项放宽，禁止两项一起放宽。极小残影不能撤掉面积明显更大的起点。参数来自开发录像，转正式策略前需独立验证。
- 跳转到每个分段时清理快速运动、持续变化和物理跟踪状态，避免未观看的帧被算入静止时间。保持首帧参考、场景保护、多光照历史和告警分级。二维配准修复同时适用于默认链，解决奇数 DFT 网格原点偏差。没有替换线上模型。
- 同一个冻结 SHA-256、34 个分段、1,151 个评分帧。每条固定 ID 的首次快速告警必须发生在有标注的同一源帧，位置重叠 IoU 至少 0.30，且不晚于原首次命中。漏报、迟到、缺帧、错误或被保护机制阻断的评分帧都不能判通过。新增命中不能抵消旧 ID 退化。复核已有目录可运行 `scripts/check_fast_pass_regression.py <目录>`。
- 观察 `fast.json` 的尺寸和实际标注、`fast-diagnostics.jsonl` 的逐框区域与判据、`fast-new.jsonl` 的实际影子告警以及 `regression.json` 的逐段结果。用长时间独立正常录像测每小时误报，固定的短难例窗口只用于回归。

## 分区与后续材质

静态持续性、快速运动和轨迹保护作用于整个画面。完整处在单块已划分玻璃内的候选才进入玻璃反光判断。贴边候选需要历史光照回到原状或先前连续多帧来自同一玻璃的证据。通用的静态对比、已稳定亮区和短暂残影仍使用统一规则。分区实验只在独立评分分支进行，不向现场发出影子告警。

水面可能持续运动。后续应先收集带正常波纹、反射、漂浮物和落水物的标注，再单独验证水面判断。现有预览可以区分水面颜色，后端没有自动水面识别。不得将玻璃抑制规则直接套到水面，也不要把整块材质设成忽略区。
