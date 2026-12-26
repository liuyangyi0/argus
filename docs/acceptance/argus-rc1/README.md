# Argus RC1 冻结与验收总览

**决定 · 冻结为离线候选，暂停增加检测功能，暂不部署。** 编号 `ARGUS-RC1-20261225`，封存时间 2026-12-25 08:20:14 UTC。原冻结版、默认配置、活动模型与生产审批均保持原状。下一项投入是核实全帧运行能力和陌生机位的真实表现。

| 需要回答的问题 | 入口 |
|---|---|
| 玻璃前实物有无漏检，提前告警与严格窗内命中有何差别 | [逐件复核和全帧离线验证](quality1.md) · [10 件静态](quality-static.csv) · [两轮 34 段快速](quality-fast.csv) · [原图与实际首报框](../../../.local-validation/quality1/static-review.html) |
| 快速检测与 AI 分进程后，满载时能否稳定实时 | [PERF6 实机复测](perf6.md) · [9 次快速物品](pressure6.csv) · [18 次正常回放](normal6.csv) · [逐段命中与前后丢帧](passes6.csv) |
| 加入可控 CPU 压力后，快速检测与慢通道能否反复保持稳定 | [PERF5 压力和取帧复验](perf5.md) · [12 轮快速物品](pressure5.csv) · [22 次正常回放](office5.csv) · [34 段首报](performance34.csv) |
| 上一轮能否保持零丢帧、按期首报和误报不增加 | [PERF4 连续检测复验](continuity.md) · [6 轮逐段结果](continuity34.csv) |
| 快速通道此前怎样验证 | [GPU 回放、丢帧与误报复核](split-replay.md) · [34 段逐项结果](comparison34.csv) |
| 哪些算法实际工作，服务和实验有什么差别 | [技术架构、模块分工与已知风险](architecture.md) |
| 各阶段改了什么，哪些数字可比较 | [测试证据、原始记录与限制](evidence.md) |
| 达到怎样的水平才值得继续 | [工程验收标准、指标口径和停止条件](standards.md) |
| 怎样选片、锁定数据、评审告警和存档 | [独立场景验证操作手册](protocol.md) · [第一批待填清单](../../../.local-validation/acceptance/RC1-blind-01/plan.json) |
| 怎样核对候选身份 | [版本锁](candidate.lock.json) · [只读候选包](../../../.local-validation/candidates/ARGUS-RC1-20261225/candidate.zip) · [逐文件清单](../../../.local-validation/candidates/ARGUS-RC1-20261225/manifest.json) |

## 当前可以作出的判断

| 项目 | 当前证据 | 结论 |
|---|---|---|
| 封存完整性 | 原源码包 661 项，候选包 850 项，含对实际 GPU 实验目录 369 个文件的来源核对 | 通过完整性校验。保留独立基准 |
| 窗户、反光与阴影 | RTX 3060 两段办公室录像合计约 6 分钟，每秒约 1 帧，B 片从物品级证据阶段 7 条到多时段背景 0 条，拆分相邻物品后仍为 0 条 | 开发回归保留。两片都参加过调试，独立误报率未知 |
| 相邻物品 | 固定合成组定位 8/9 → 9/9，4 件类别错，最慢首次定位 9.98 秒 | 改善了定位。距离真实物品的分类与首报验收还有差距 |
| 快速与静态物品 | 保留旧链的 34 段快速经过和 6 件有首报的静态案例。静态共 10 个真值，S09 提前 10.6 秒，严格窗内为 5/10。原玻璃柜 CUDA 制品缺失 | 不能填为 RC1 的 34/34、6/6，不能声称强反光下实物无漏检 |
| 全帧时效 | 独立 PERF6 实验的 6 次分进程快速物品回放均有丢帧，4 次命中 34 段，2 次只命中 24 段。高负载下正常片慢通道仍有溢出 | 高负载验收未通过。先解决读帧迟到和有序检测超时，再进入独立验收 |
| 独立验收 | 当前批次登记的合格新机位 0/5，真实独立正例与有效小时均未入册，72 小时可信运行未完成 | 待采集。召回、每小时误报、延迟和重复率均无独立结论 |

**执行次序。** 先用开发素材做一次不看新场景的运行身份、全帧与吞吐检查。驱动或速度不满足要求时，记录瓶颈并暂停盲测，保留独立数据。准备就绪后一次性锁定五个机位，提交完整结果，再由独立人员复核。任何针对盲测数据的修改都需要另立版本及新的验证集。

## 封存边界与恢复

原版来源提交为 `7edc6ad90fdfef3a36a005a9bc2912c87e032ec8`，实际含当时的工作树文件，以[原始清单](../../../.local-validation/frozen-gpu-20261225/snapshot/manifest.json)为准。候选来自独立实验目录 `patchcore-adjacent-20261225` 的最终 `suite.py adjacent` 路径。当前仓库 HEAD 不代表候选版。未把实验代码合并进默认服务。

| 对象 | SHA-256 |
|---|---|
| 原版 source.zip | `d46be253ba10553b9dc7f8fd9fc288711c9685e1c5c6544b713ea8f8ae78f567` |
| RC1 candidate.zip，1,142,627,319 字节 | `84b02b702423354a6c5cfe9c4653466dc4a5d52d3b2465c561c31971f49622f0` |
| RC1 manifest.json | `68fc8f1432d625435265d7a2111ed29d957d1db86e69467361a797e5488f0b27` |
| 候选 model.pt | `29fbd7bcd5edcbf98061359bf5cfae9e33ad4d401a69a2d3ea2ca4d7ef9d14ee` |
| 候选运行制品 | `bd99acfd27a3d3b71fb2c1ef64cadf0fd0d57ed0f26d2c1018f3a1ad7c377c12` |

- 与原版相比，实验已有改动涉及 `detector.py`、`persistent_change.py`、`trainer.py`、`pipeline.py`，另有 5 个算法或证据模块和 6 个测试文件。具体列表见清单中的 `changed_vs_original` 与 `added_vs_original`。本次只封存已有内容，未继续改算法。
- 包中 `gpu/` 保存实际实验的源码、驱动、配置与制品，**唯一候选异常模型目录为 `gpu/scale-multi/`**。`guards/` 保存历史依赖和保护校验所需的参考文件，旧制品的审批标志不适用于候选。`before/`、`runs/`、`evidence/` 提供旧版对照、回放记录、环境清单与实验报告。包内含场景参考画面和模型，仅限授权复核。
- 原始录像、完整 Python 环境和实时采集服务不在包内。旧实验驱动依赖原有目录和会话，移动后需在独立副本中核对路径与环境，禁止直接把压缩包当作安装器。包内 `evidence/seal.py` 是历史打包记录，无需重跑。
- 核对时在仓库根目录执行 `.\.venv\Scripts\python.exe -B scripts/rc1_acceptance.py verify`。命令读取两套归档、版本锁和清单，逐项校验源文件与候选内容，不加载模型。校验失败立即停止，保留差异。需要复现时仅解包到全新的隔离目录。恢复旧版使用原冻结包单独复核，不用 RC1 覆盖它。
- 大包、证据和批次位于本机忽略目录 `.local-validation`，不会随普通 Git 克隆分发。归档设有本地只读属性，哈希用于发现变化。需长期保管时，应由保管人将两套原包、版本锁与批次摘要分别留存在受控存储并从副本复验。尚未向外部复制或发布。

## 本次工程核验

封存后重新运行 `verify` 通过。第一批空白清单执行 `seal` 时以缺少真实机位为由阻止封存，只留下 `plan.json`。工具的 26 项测试与现有语料盘点、发布证据、回归套件测试合计 188 项通过。覆盖了历史素材混入、同会话复用、虚报时长、抽掉告警、日志改动、错类、相邻物品共用告警、重复计数和单机位失败。用例中的构造数据不计入现场成绩。这组测试与[历史检测与通知测试](evidence.md)分开记录。

```powershell
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q tests/unit/test_rc1_acceptance.py tests/unit/test_inventory_regression_corpus.py tests/unit/test_release_evidence.py tests/unit/test_run_regression_suite.py
```

[现行项目标准](../../acceptance.md)和[服务端发布门禁](../../../src/argus/storage/release_evidence.py)继续生效。本文档、[离线工具](../../../scripts/rc1_acceptance.py)、[工具测试](../../../tests/unit/test_rc1_acceptance.py)和[评审记录模板](review-template.md)只用于工程评审，不能审批或切换运行模型。
