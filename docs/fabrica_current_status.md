# Fabrica 当前状态

更新于 2026-12-03（北京时间）。

## 共用物理执行与插入

- 连续物理抓取、支撑阶段编译、夹力保持、滑移检测、释放和双臂回 Home 位于 `roboassemblybench/core/physical/`。各任务分别定义支撑件、支撑臂、抓位和接触区域。Plumbers 的低台阶、接缝换抓和销件撤离保留在任务目录。
- `roboassemblybench/core/rl/` 提供几何引导和柔顺控制、残差 PPO、原生物理资格检查、逐件策略准备和释放后验收。策略绑定到实际零件、孔座和支撑，并检查权重、控制参数和物理设置。
- 七个 Fabrica 任务可导出逐件策略准备清单。每个任务分别验证取料、支撑、插入和释放，再进行整机验收。接入步骤见 [Fabrica 共用物理执行与插入策略](fabrica_shared_physical_execution.md)。

## Car 90° 装配

当前验证入口为 `fabrica_car_ur5e_staged@rl_assembly_yaw90`，两种 seed 均为 `4906`。装配底座旋转 90°，右臂夹持底座 `part_2`，左臂依次装车身 `part_1` 和车轮 `3 → 0 → 5 → 4`。车身使用残差 RL。四个车轮使用实际孔座位姿、整根轮轴对齐和柔顺插入。松爪时先有限张开，沿轴撤离后再完全张开。

| 验证 | 结果 | 本地记录 |
| --- | --- | --- |
| 从正常复位连续运行 | 底座完成摆放，车身和车轮 `3`、`0` 通过各自的松爪稳定检查。车轮 `5` 在第 69,675 步抬升时触发抓取保护。车轮 `4` 和双臂回 Home 尚未执行 | `outputs/car_yaw90_from_reset_full_20261203_113420/run/full_results.json` |
| 从实际物理快照分段续跑 | 六个部件均通过最终检查，双臂回 Home，无夹持状态连续稳定 30 步。四个车轮的轮轴参考点误差为 0.442–0.770 mm | `outputs/car_yaw90_remaining_wheels_20261202_160452/from_part5_seated/verification_results.json` |

连续运行耗时约 75 分钟，三个视角各 4 分 50 秒，位于同一运行目录的 `episode_0000_live_videos/`。停机时车轮 `5` 两指仍测得 5.95 N 和 6.14 N。轮件相对夹爪滑移 1.99 mm、转动 2.92°。最接近合格的承力接触对超出摩擦锥边界约 0.015°，使严格夹持判定失效。当前整车发布状态为**分段验证通过，从复位连续装配待通过**。

从头复现时，需要在本地配置 Isaac Sim，并在 `checkpoints/fabrica/car/1/policy.pt` 安装车身策略。车身权重 SHA-256 为 `88079f512f2e73abb245e943a9cc24f2a0610d9575c536666c8d3fdac2055c16`。运行命令见 [Car 物理装配说明](fabrica_car_physical_rl.md#逐段训练与完整验收)。

## Plumbers 固定布局采集

92 机器运行 `fabrica_plumbers_block_ur5e_staged@rl`，固定布局 seed 为 `4906`（`layout_000`）。8 张 L20 每卡运行 2 路，物理频率 240 Hz，每 24 个物理步采样一帧，后台直接写 LeRobot v3。

| 批次 | 状态 | 记录 |
| --- | --- | --- |
| `data500` | 已完成 500 条成功轨迹，28 次失败，按 528 次尝试计算成功率 94.7% | 磁盘已核对 500 个 v3 分片，每条 2,632 帧，共 1,316,000 帧 |
| `data100` | 12 月 3 日 16:59 启动，目标新增 100 条成功轨迹。17:15 检查时 16 路均在运行，已落盘成功 0 条、失败 0 次 | 沿用上批 recipe 指纹，episode seed 从 `1700000` 起分片，和上批 seed 区间分开 |

两个批次分别位于以下目录。

```text
/mnt/nfs01/baiyongjie/RoboAssemblyBench/data/lerobot/ur5e/plumbers_block/fixed_layout/
  data500/
  data100/
```

运行中的累计结果见各批次的 `parallel_collection_state.json`，完成后以 `collection_manifest.json` 和已落盘的 v3 分片为准。两批采集均在 92 的 `9ce8cd9` 仿真代码和 LeRobot v3 写入器上运行。布局与数据字段见 [Plumbers 布局说明](plumbers_block_layouts.md) 和 [LeRobot v3 采集说明](direct_lerobot_v3_collection.md)。
