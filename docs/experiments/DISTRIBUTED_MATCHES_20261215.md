# 多设备离线比赛（2026-12-15）

## 当前状态与边界

已实现离线任务包的导出、分片运行和校验合并。没有连接或启动其他设备，也没有改变正在运行的 MAPPO 训练或论文队列的冻结代码。

首个正式可搬运任务包是 `generated_data/distributed/paper_reference_20261215.zip`。它包含同一论文实验所需的三份原版 MAPPO 参考模型、冻结引擎与智能体代码、独立运行脚本和依赖清单。共12个任务，每个任务400局，合计4,800局；这是原54,600局计划中的一部分，不是额外增加的比赛。论文新模型尚未训练完成，因此当前包没有这些新模型。

当前论文队列仍保留原完整比赛预算。多设备分担减少等待时间；如需减少总局数，还应另行预先登记精简实验，而不是观察测试结果后决定停在哪里。

## 分配办法

每个逻辑任务固定一个模型、一个对手和200个牌局种子，每个种子包含两个交换阵营的对局。完整种子对不会拆到不同统计单元。各设备独立写自己的结果目录，不共写一个统计文件。

所有设备复制同一个ZIP并解压到任意目录，不依赖本机D盘或项目根目录。使用Python 3.10或以上，先在自己的环境安装包内requirements.txt；运行只使用CPU，不要求GPU。依赖清单固定为本机验证过的版本，各设备尽量保持一致。

两台设备分别运行：

    python -B run_matches.py run --part 0 --parts 2 --workers 2
    python -B run_matches.py run --part 1 --parts 2 --workers 2

三台设备则都使用 `--parts 3`，各自的 `--part` 分别为0、1、2。当前12个任务平均为每设备4个任务、1,600局。workers表示这台机器内部同时执行的任务数，每个Torch工作线程设为1；可先用1或2，依据实际CPU负载调整。

编号从0开始，设备之间使用相同parts值。部分设备更快时可以在之后导出更细的任务包；当前实现以完整模型－对手单元为分片，不承诺不同硬件耗时完全均衡。

## 回传与合并

将各设备 `results/part_N/` 目录完整拷回主机。中断后运行同一条指令会校验并跳过已完成单元；尚未完成的400局单元重新运行，不把半份统计当作完整结果。

在主项目根目录执行，例如：

    python -B -m experiments.evaluation.portable_paper_matches merge --bundle generated_data/distributed/paper_reference_20261215 --results returned/part_0 returned/part_1 --study generated_data/paper_expanded_20261215

合并器校验冻结实验身份、源码和模型哈希、对手、牌局种子、交换阵营完整性、胜负合计和胜率。相同重复回传只计一次；同任务不同结果、错误模型或缺失种子对会报错。只对逐局原始记录汇总，不平均各设备的百分比。

验证完成的单元写到论文实验原有evaluation目录，原冻结队列在开始这些单元前会检查并复用，跳过已经回传的完整结果。建议尽早回传；如果本机同一单元已经开算，可能有少量重复计算，但不会重复计入统计。

硬件、软件版本和并发数保存在每份结果的worker_provenance内。跨硬件可能有浮点差异，发现同任务胜负冲突时拒绝静默合并。跨设备的耗时不能直接汇成一个算法速度指标。

## 后续论文模型的任务包

论文12次训练完成，model_manifest.json生成后，可导出全部剩余模型与直接比赛：

    python -B -m experiments.evaluation.portable_paper_matches export --study generated_data/paper_expanded_20261215 --out generated_data/distributed/paper_remaining_YYYYMMDD

已经落入正式结果目录的单元不会再次导出。包内所有模型均核对该实验的冻结模型清单，运行器只加载本包冻结代码。现有论文控制器没有改为等待远端回传：本机仍可继续比赛，远端完整结果回传后，尚未执行的本机单元会自动跳过。

训练也适合按完整实验组或完整随机种子分散；本轮暂不迁移已经开跑的训练，也没有实现同一模型跨机同步梯度。

## 实施验证与文件

- 新增5项测试：分片覆盖和互斥、错误模型/实验拒绝、不完整换边拒绝、重复结果及冲突处理。
- 本机模拟两份独立任务包分片，实际跑24局并完整合并；重复回传6个单元后，总数仍为24局。
- 小型验证仅写入独立pilot合并目录，未混入正式论文测试。
- 正式论文冻结源码逐文件核对保持不变。
- 工具入口：`experiments/evaluation/portable_paper_matches.py`。
- 测试统一在：`tests/evaluation/test_portable_paper_matches.py`。
- 验证记录：`generated_data/distributed/portable_verification_20261215.json`。