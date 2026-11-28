# obstacle-marginals

[English](README.md) · **简体中文** · [繁體中文](README.zh-Hant.md) · [Français](README.fr.md)

论文 *"When Can a Robot Trust Obstacle Marginals after a New Range Measurement?"* 的代码、数值验证与离线道路回放脚本。

## 简介

本文以如下设计设定为前提：感知模块内部维护附近物体的联合信念，但只向运动规划模块传递逐物体的存在边缘概率。我们研究新的激光雷达测距回波到达后会发生什么。激光束返回的是射线上最近被占据物体的距离，因此即使各物体先验独立，历史遮挡也会使物体状态相互耦合。此时直接更新已存边缘概率的乘积，可能在风险阈值 $\tau$ 处得到与更新联合后验不同的走廊放行/等待决策。

本仓库包含：

- 首回波测距几何下的单束依赖精确检验与最坏情况风险界；
- 面向预声明光束菜单的交接证书（结构暴露判定与双参数凸包截点），以及固定到达序列的精确分数表编译；
- 面向密集场景（最多 39 个候选物体）、在物体模态与首回波深度累加器上进行的精确有理数与 binary64 变量消元；
- 离线道路回放、报文大小与本机 TCP 环回测试、双雷达原点检验，以及绘制论文全部图表的脚本。

## 环境要求

Python 3.10 及以上，并安装 NumPy、SciPy 和 Matplotlib。论文结果已在 Python 3.13、NumPy 2.5、SciPy 1.18、Matplotlib 3.11 下复现。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

`planning_lidar/origins.py` 中的双雷达原点检验需要读取原始 Argoverse 2 `.feather` 扫描帧，另需安装 `pyarrow` 和 `pandas`。

## 无需外部数据的检验与图表

以下命令在新克隆的仓库中即可运行：

```sh
# 对论文命题、算例与常数的精确有理数及随机化检验
python incidence_and_theory/final_check.py

# 在随机窗口上将变量消元与凸包截点同暴力枚举对照
python dense_replay/tests/test_bruteforce.py
python dense_replay/tests/test_signature.py

# 图 1、2、3、7
python planning_lidar/plot.py results/figures
python incidence_and_theory/plot_forest_gate.py results/figures/fig2_forest_gate.pdf
python incidence_and_theory/plot_score_hull.py results/figures/fig3_score_hull.pdf
python interaction_figure/three_way.py results/figures
```

## 目录结构

| 目录 | 数据包 | 内容 |
| --- | --- | --- |
| [`calibrated_forest/`](calibrated_forest/) | `calibrated_forest_data.zip` | KITTI 测距律选择、32 段 Argoverse 2 日志迁移回放、凸包证书的整数验证及图 5。 |
| [`reachable_domain/`](reachable_domain/) | `reachable_domain_data.zip` | 可达分数编译器、固定序列精确决策表与有限反例检验。 |
| [`deployment_scaling/`](deployment_scaling/) | `deployment_scaling_data.zip` | 重复投影与一次投影读取器对照、本机 TCP 通信开销回放、跳槽与受限枚举。 |
| [`planning_lidar/`](planning_lidar/) | `planning_lidar_data.zip` | 主动感知策略、双雷达原点重关联、AV2 扫描帧下载脚本，以及图 1 和图 4。 |
| [`interaction_figure/`](interaction_figure/) | — | 遮挡 × 测距律 × 阈值的 48 格计数表（`three_way_counts.csv`）及图 7。 |
| [`prospective/`](prospective/) | `prospective_data.zip` | 64 段确认日志上的分歧计数、到达完整性、证书覆盖率与终端车辆框占用。 |
| [`incidence_and_theory/`](incidence_and_theory/) | `prospective_data.zip`（用于 `significance.py` 与图 6） | 命题检验、日志级分歧与阈值扫描，以及图 2、3、6。 |
| [`budget_elimination/`](budget_elimination/) | `budget_elimination_data.zip` | 测距律敏感性、单探针信息预算、深度顺序分析、首回波消元及 38 候选物体窗口。 |
| [`dense_replay/`](dense_replay/) | `dense_replay_data.zip` | 288 个全候选窗口上的精确变量消元、凸包证书、可达支持集计数与 20 米选路影响。 |

## 复现道路回放

衍生输入以 7 个纯数据压缩包的形式附在 Release [`v1.0`](https://github.com/Viakaze/obstacle-marginals/releases/tag/v1.0) 中。每个压缩包解压后为 `data/<模块名>/`，其中的 `DATA_LICENSE.txt` 列出文件清单与源数据许可。下载所需压缩包并解压到 `data/`，每条命令指定一个新的输出路径：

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

基于同一批数据包的其他分析：

```sh
# 32 段日志队列上的单次主动探测策略
python planning_lidar/policy.py data/planning_lidar data/planning_lidar/fitted_prefixes.jsonl.gz results/policy

# 64 段日志队列上的日志级分歧与阈值扫描
python incidence_and_theory/significance.py data/prospective/prefixes data/prospective/geometry results/significance data/prospective/box_labels.json

# 64 段日志队列上全部 1,358 条支撑线不等式与拟合测距律动作的整数验证
python calibrated_forest/verify_primary.py data/prospective data/prospective/prefixes results/prospective_integer
```

双雷达原点检验从 Argoverse 2 原始扫描帧开始（需 `pyarrow` 和 `pandas`）：

```sh
python planning_lidar/fetch_scans.py data/planning_lidar data/av2_raw
python planning_lidar/origins.py data/planning_lidar data/av2_raw results/two_lidar
```

## 数据集

本仓库包含源代码、模型配置（`calibrated_forest/design.json`）和一张汇总计数表（`interaction_figure/three_way_counts.csv`），不含任何传感器扫描数据。Release 数据包由以下数据集衍生，沿用其非商业、相同方式共享许可：

- **Argoverse 2 Sensor Dataset** — © 2018–2022 Argo AI, LLC，[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)（[数据集](https://argoverse.github.io/user-guide/datasets/sensor.html)，[条款](https://argoverse.github.io/user-guide/terms_and_conditions.html)）。
- **KITTI Tracking Benchmark** — [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/)（[基准](https://www.cvlibs.net/datasets/kitti/eval_tracking.php)）。

## 许可

源代码以 [MIT 许可](LICENSE) 发布。Release 数据包仍受各自源数据集许可的约束。
