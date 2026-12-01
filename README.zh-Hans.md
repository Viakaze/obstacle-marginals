# obstacle-marginals

[English](README.md) · **简体中文** · [繁體中文](README.zh-Hant.md) · [Français](README.fr.md)

论文 *"When Can a Robot Trust Obstacle Marginals after a New Range Measurement?"* 的配套代码、数值验证与离线道路回放脚本。

## 简介

在感知与规划解耦的自主系统架构中，感知模块往往在内部维护周边障碍物的联合后验分布，而仅向运动规划器下发逐物体的存在边缘概率。由于激光雷达光束返回射线上最近障碍物的距离，即便各物体先验独立，历史遮挡也会在物体状态间引入耦合。当新的测距回波到达规划端时，在交接边缘概率乘积上更新所得的走廊放行/等待决策，在风险阈值 $\tau$ 处可能偏离联合后验的决策结果。

本仓库包含：

- 首回波测距几何下的单束依赖精确检验与最坏情况风险界；
- 面向预声明光束菜单的交接证书（结构暴露判据与双截点凸包证书），以及固定到达序列的精确分数表编译；
- 密集场景（最多 39 个候选物体）下基于物体模态与首回波深度累加器的精确有理数及 binary64 变量消元；
- 离线道路回放、报文大小与本机 TCP 环回测试、双雷达原点检验，以及论文全部图表的绘制脚本。

## 环境要求

Python 3.10 及以上，依赖 NumPy、SciPy 和 Matplotlib。论文结果复现环境为 Python 3.13、NumPy 2.5、SciPy 1.18、Matplotlib 3.11。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

`planning_lidar/origins.py` 中的双雷达原点检验需读取原始 Argoverse 2 `.feather` 扫描帧，另需安装 `pyarrow` 和 `pandas`。

## 无需外部数据的检验与图表

克隆仓库后可直接运行：

```sh
# 论文命题、算例与常数的精确有理数及随机化检验
python incidence_and_theory/final_check.py

# 随机窗口上变量消元、凸包截点与暴力枚举的一致性检验
python dense_replay/tests/test_bruteforce.py
python dense_replay/tests/test_signature.py

# 绘制图 1、2、3、7
python planning_lidar/plot.py results/figures
python incidence_and_theory/plot_forest_gate.py results/figures/fig2_forest_gate.pdf
python incidence_and_theory/plot_score_hull.py results/figures/fig3_score_hull.pdf
python interaction_figure/three_way.py results/figures
```

## 目录结构

| 目录 | 数据包 | 内容 |
| --- | --- | --- |
| [`calibrated_forest/`](calibrated_forest/) | `calibrated_forest_data.zip` | KITTI 测距似然选择、32 段 Argoverse 2 日志跨数据集回放、凸包证书的整数算术验证及图 5。 |
| [`reachable_domain/`](reachable_domain/) | `reachable_domain_data.zip` | 可达分数编译器、固定序列精确决策表与有限反例检验。 |
| [`deployment_scaling/`](deployment_scaling/) | `deployment_scaling_data.zip` | 重复投影与单次投影读取端对照、本机 TCP 通信开销回放、空缺束槽与受限枚举。 |
| [`planning_lidar/`](planning_lidar/) | `planning_lidar_data.zip` | 主动感知策略、双雷达原点重关联、AV2 扫描帧下载脚本，以及图 1 和图 4。 |
| [`interaction_figure/`](interaction_figure/) | 无 | 遮挡 × 测距似然 × 阈值的 48 格汇总计数表（`three_way_counts.csv`）及图 7。 |
| [`prospective/`](prospective/) | `prospective_data.zip` | 64 段前瞻确认日志组上的分歧计数、到达完整性、证书覆盖率与末帧车辆框占用统计。 |
| [`incidence_and_theory/`](incidence_and_theory/) | `prospective_data.zip`（供 `significance.py` 与图 6 使用） | 命题检验、按日志统计的发生率与阈值扫描，以及图 2、3、6。 |
| [`budget_elimination/`](budget_elimination/) | `budget_elimination_data.zip` | 测距似然敏感性、单探针信息预算、深度顺序分析、首回波消元及 38 候选物体窗口实验。 |
| [`dense_replay/`](dense_replay/) | `dense_replay_data.zip` | 288 个全候选窗口上的精确变量消元、凸包证书、可达支撑集计数与 20 米选路影响评估。 |

## 复现道路回放实验

道路回放所需的预处理输入作为 7 个数据包挂载于 Release [`v1.0`](https://github.com/Viakaze/obstacle-marginals/releases/tag/v1.0)。每个压缩包解压后对应 `data/<模块名>/`，内置 `DATA_LICENSE.txt` 说明文件清单与源数据集许可。将压缩包解压至 `data/` 后，为各 `replay.py` 脚本指定新的输出目录：

```sh
python calibrated_forest/replay.py data/calibrated_forest results/calibrated_forest
python reachable_domain/replay.py data/reachable_domain results/reachable_domain
# 可加 --skip-tcp 跳过本机环回计时
python deployment_scaling/replay.py data/deployment_scaling results/deployment_scaling
python planning_lidar/plot.py results/figures --scene data/planning_lidar/scene.json
python prospective/recount.py data/prospective results/prospective.json
python incidence_and_theory/plot_prospective_case.py data/prospective results/figures/fig6_prospective_case.pdf
python budget_elimination/replay.py data/budget_elimination results/budget_elimination
python dense_replay/replay.py data/dense_replay results/dense_replay --workers 4
```

基于同一批数据包的其他分析命令：

```sh
# 32 段回顾日志组上的单步主动探测策略
python planning_lidar/policy.py data/planning_lidar data/planning_lidar/fitted_prefixes.jsonl.gz results/policy

# 64 段确认日志组上的按日志发生率与阈值扫描
python incidence_and_theory/significance.py data/prospective/prefixes data/prospective/geometry results/significance data/prospective/box_labels.json

# 64 段确认日志组上全部 1,358 条支撑线不等式与拟合测距似然动作的整数算术验证
python calibrated_forest/verify_primary.py data/prospective data/prospective/prefixes results/prospective_integer
```

双雷达原点检验从 Argoverse 2 原始扫描帧运行（需 `pyarrow` 和 `pandas`）：

```sh
python planning_lidar/fetch_scans.py data/planning_lidar data/av2_raw
python planning_lidar/origins.py data/planning_lidar data/av2_raw results/two_lidar
```

## 数据集说明

本仓库仅存放源代码、模型参数配置（`calibrated_forest/design.json`）和汇总计数表（`interaction_figure/three_way_counts.csv`）。Release 数据包衍生自下列公开数据集，并遵循源数据集许可条款：

- **Argoverse 2 Sensor Dataset**：© 2018–2022 Argo AI, LLC，[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)（[数据集](https://argoverse.github.io/user-guide/datasets/sensor.html)，[使用条款](https://argoverse.github.io/user-guide/terms_and_conditions.html)）。
- **KITTI Tracking Benchmark**：[CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/)（[基准主页](https://www.cvlibs.net/datasets/kitti/eval_tracking.php)）。

## 开源许可

源代码采用 [MIT License](LICENSE) 发布；Release 数据包仍受各自源数据集许可协议约束。
