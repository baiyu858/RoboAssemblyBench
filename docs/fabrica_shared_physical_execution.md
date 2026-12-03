# Fabrica 共用物理执行与插入策略

这次重构将物理阶段编译、支撑绑定和逐件策略准备分开。Plumbers 的抓取参数、插入路径、换抓顺序和现有权重保持原有含义。其他任务可以显式使用同一物理编译器；这不代表它们已经通过真实抓取仿真或策略训练。

## 代码位置

| 位置 | 职责 |
| --- | --- |
| `roboassemblybench/core/physical/compiler.py` | 将 canonical 抓取、运输、释放阶段转换成连续物理执行；接触门槛、撤离后稳定检查、确认窗口 |
| `core/physical/grasp_geometry.py` | 指腹位置标定和插入入口延长；按任务传入的零件映射工作 |
| `core/physical/hold_force.py`、`close_stability.py` | 弱侧补夹、限力、夹力恢复、闭爪力平滑与滞回 |
| `core/physical/grasp_reference.py`、`rotation_command.py` | 固定抓取参考点滑移测量；有界角速度、角加速度和预瞄 |
| `core/physical/bindings.py`、`support_compiler.py` | 从任务支撑配置生成实际接近、闭爪、保持、松爪和撤离阶段 |
| `core/physical/support.py`、`support_runtime.py` | 支撑角色、接触区域、固定世界锚点和每步夹持有效性检查 |
| `core/physical/terminal.py` | 卸载后的双臂关节 home 阶段 |
| `core/rl/` | 共用插入控制器、PPO、策略协议、物理资格验证、策略准备与验收 |
| `tasks/fabrica/plumbers*.py` | 低台阶几何、紫绿件交界换抓、销的有限张爪与安全撤离 |
| `tasks/fabrica/insertion.py` | 将七项任务的装配元数据转为逐插入件策略准备清单 |
| `scripts/prepare_insertion_policies.py` | 不启动仿真的批量策略清单导出入口 |

原 `core/plumbers_*.py` 及迁出的工具模块保留薄导入层，方便旧调用迁移。实际实现只有一份。新生产代码直接调用新目录。

## 物理阶段编译

在非 Beam 的 canonical UR5e recipe 中显式配置：

```yaml
fabrica_canonical:
  continuous_physics: true
  stabilize_fixture_parts: false
```

编译器取消自由零件的固定关节和持续锁定；闭爪与抓取成立要求目标零件的真实双指接触；运输保留夹力、滑移和转角保护；松爪后执行真实撤离和稳定检查。默认的其他任务 recipe 保持原来的执行模式，便于逐任务做对照。Beam 保留自己的双臂阶段编译器，避免改变已有的支撑顺序。

速度、夹力、滑移阈值、接触区域及机器人驱动参数仍由任务配置决定。共用代码不会将 Plumbers 的低台阶、紫件或销轴几何套到其他任务。

## 通用支撑绑定

新配置为 `fabrica_canonical.physical_support`，`stages` 的 key 是当前被插入零件的 id。每个插入段分别声明支撑哪个已装配物体、哪只手支撑、实际抓取几何和允许漂移：

```yaml
physical_support:
  hold_between_insertions: false
  stages:
    '3':
      support_part: '1'
      robot: franka_right
      inserting_robot: franka_left
      max_position_drift: 0.003
      max_orientation_drift: 0.0872664626
      grasp:
        tcp_in_object_position: [0.0, 0.0, 0.15]
        tcp_in_object_orientation: [1.0, 0.0, 0.0, 0.0]
        contact_box_offset: [0.0, 0.0, 0.0]
        contact_box_scale: [0.02, 0.04, 0.02]
        jaw_width_thickness_m: 0.04
```

以上数值仅解释字段，不能直接用于真实任务。位置单位为米，角度为弧度，四元数顺序为 wxyz；TCP 位姿与接触盒都在支撑物体坐标系中。需要按 CAD、指腹区域、可达性和真实接触复验。

元数据已导出官方抓取中心时，可以用 `grasp: {source: canonical_hold, pad_center_m: 0.143}` 引用当前插入段的官方支撑抓取。此时 `support_part` 必须等于该段的 `optimizer_hold_part`；编译器标定原生指腹并生成局部接触区域。完整示例见 [Car 适配](fabrica_car_physical_rl.md)。

支撑物可以是底座，也可以是已装配件；孔座与支撑物可以不同。例如孔在紫件上，但另一只手夹住绿件。编译器拒绝支撑尚未装配的物体、同臂同时插入与支撑、非法接触区域和非物理模式的支撑配置。

`hold_between_insertions: true` 只适用于所有插入段沿用同一个物体、机器人和抓取几何。换抓需要明确的阶段动作；不会把一个真实抓取直接改名成另一个抓取。

新阶段字段为 `support_binding`，放行条件为 `support_ready`、`supported_settle`。运行时仍能读取旧快照中的 `plumbers_base_support` 和旧条件名。支撑锚点在真实抓取后固定，不随装配阶段重置；缺失支撑不能通过几何距离或物体锁定补齐。

## 逐任务准备策略

在项目已有的 Isaac/Conda Python 环境中运行：

```bash
python roboassemblybench/scripts/prepare_insertion_policies.py \
  --all-fabrica --output-dir outputs/fabrica_policy_plans

python roboassemblybench/scripts/prepare_insertion_policies.py \
  --recipe fabrica_plumbers_block_ur5e_staged@layout_002 \
  --required-layout layout_000 --required-layout layout_001 --required-layout layout_002 \
  --min-episodes 20 --min-success-rate 0.95 \
  --output-dir outputs/plumbers_policy_plan
```

每个任务导出 `policy_plan.json`；每个插入段另有 `plan.json`、`binding.json`。清单含物体/孔座/支撑绑定、控制与物理资格验证配置、现有释放门槛、候选权重路径和部署覆盖字段。七项任务合计 39 个插入段，逐段准备和验收，不共享零件身份不同的权重。

`ready_for_capture` 只表示能准备插入入口，不能理解为已训练或可直接部署。缺少连续物理模式、释放后检查或动态孔座支撑的条目会明确列在 `preparation_issues` 中。元数据的 `optimizer_hold_part` 只作支撑候选提示，不能据此自动认定抓取几何成立。Beam 的现有支撑/检查协议不同，准备清单会提示需要补充通用绑定和释放验收；本次未将它的专用流程自动改写为通用 RL。

执行顺序是：修好任务的真实支撑与接触 → 捕获入口 → 用 `--mode validate` 验证夹持与柔顺 → `--mode train` 训练该件策略 → `--mode resume` 验证插入、释放和稳定 → `--mode full` 回到完整流程。入口与训练复用 `scripts/run_insertion_rl.py`；例如：

```bash
python roboassemblybench/scripts/run_insertion_rl.py --mode capture \
  --recipe YOUR_RECIPE --stage YOUR_STAGE --binding /path/to/binding.json
```

部署时，将该阶段 `deployment_overrides` 中的配置填入 recipe 的 `precision_insertion[stage_id]`，并使用该阶段实际训练出的权重及摘要。已启用阶段仍检查原有控制器配置、频率、任务协议及 checkpoint SHA；不会放宽这些保护来复用不匹配的权重。

## 验收规则

`core/rl/acceptance.py` 提供 `AcceptanceRules` 与 `assess_policy_runs()`。每条记录必须给出 `task_contract`、`seed`、`layout_id` 和实际任务 `metrics`。验收要求该阶段对应的释放后稳定窗口达标，并且确实发生从稳定阶段退出的转换；仅有 `local_seated`、奖励升高或夹持状态下的插入不算通过。

默认要求至少 20 个独立 seed/layout 组合、成功率至少 95%；这是可配置的工程验收目标，不是已测得的结果。重复 trial 被拒绝，错误零件/任务协议被拒绝，指定布局缺失时不通过。位置、姿态、速度及稳定步数使用该任务已经编译出的门槛，不统一套用 Plumbers 放宽后的数值。

该评估结果范围为 `released_insertion_stage`，不会报告整机装配成功。完整流程仍需跑到任务自己的最终成功检测器，确认所有零件与末端退出/home 条件。

可将上述逐回合记录保存为 JSON 列表，通过命令验收；未达标返回非零退出码：

```bash
python roboassemblybench/scripts/evaluate_insertion_policy.py \
  --binding /path/to/binding.json --runs /path/to/released_stage_runs.json \
  --required-layout layout_000 --required-layout layout_001 \
  --output outputs/policy_acceptance.json
```

支撑抓取可选 `source: canonical_hold`（该步骤官方 hold 抓取，严格检查所属支撑对象），或 `source: canonical_pickup`（该支撑件已选定、已校准的取料抓取）。两者均绑定到实际已装配对象并重新夹持，必须通过真实接触与滑移检查。后者适合官方侧向支撑挡住另一臂取料通道时复用已验证的上方抓取；是否避碰仍须原生验证。


Car 使用可选的 `physical_support.park_joint_home: true` 防止多次换抓积累腕部整圈绕转。每次先真实松爪、撤离并完成原有笛卡尔停靠，再执行空载绝对关节 home；不能省略前面的避碰路径。终点可用 `physical_terminal_home.absolute_joint_targets: true` 保留笛卡尔停靠并增加绝对双臂 home。两个选项默认关闭，不改变已有任务阶段图。
