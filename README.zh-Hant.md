# obstacle-marginals

[English](README.md) · [简体中文](README.zh-Hans.md) · **繁體中文** · [Français](README.fr.md)

論文 *"When Can a Robot Trust Obstacle Marginals after a New Range Measurement?"* 的程式碼、數值驗證與離線道路回放腳本。

## 簡介

本文以如下設計設定為前提：感知模組內部維護鄰近物體的聯合信念，但只向運動規劃模組傳遞逐物體的存在邊際機率。我們研究新的光達測距回波到達後會發生什麼。雷射光束回傳的是射線上最近被佔據物體的距離，因此即使各物體先驗獨立，歷史遮擋也會使物體狀態相互耦合。此時直接更新已存邊際機率的乘積，可能在風險閾值 $\tau$ 處得到與更新聯合後驗不同的走廊放行/等待決策。

本儲存庫包含：

- 首回波測距幾何下的單束相依性精確檢驗與最壞情況風險界；
- 面向預先宣告光束選單的交接證書（結構暴露判定與雙參數凸包截點），以及固定到達序列的精確分數表編譯；
- 面向密集場景（最多 39 個候選物體）、在物體模態與首回波深度累加器上進行的精確有理數與 binary64 變數消去；
- 離線道路回放、封包大小與本機 TCP 迴路測試、雙光達原點檢驗，以及繪製論文全部圖表的腳本。

## 環境需求

Python 3.10 以上，並安裝 NumPy、SciPy 與 Matplotlib。論文結果已在 Python 3.13、NumPy 2.5、SciPy 1.18、Matplotlib 3.11 下重現。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

`planning_lidar/origins.py` 中的雙光達原點檢驗需要讀取原始 Argoverse 2 `.feather` 掃描幀，另需安裝 `pyarrow` 與 `pandas`。

## 無需外部資料的檢驗與圖表

以下指令在新複製的儲存庫中即可執行：

```sh
# 在論文命題、算例與常數上執行精確有理數及隨機化檢驗
python incidence_and_theory/final_check.py

# 在隨機視窗上對照變數消去、凸包截點與暴力列舉
python dense_replay/tests/test_bruteforce.py
python dense_replay/tests/test_signature.py

# 圖 1、2、3、7
python planning_lidar/plot.py results/figures
python incidence_and_theory/plot_forest_gate.py results/figures/fig2_forest_gate.pdf
python incidence_and_theory/plot_score_hull.py results/figures/fig3_score_hull.pdf
python interaction_figure/three_way.py results/figures
```

## 目錄結構

| 目錄 | 資料包 | 內容 |
| --- | --- | --- |
| [`calibrated_forest/`](calibrated_forest/) | `calibrated_forest_data.zip` | KITTI 測距律選擇、32 段 Argoverse 2 日誌遷移回放、凸包證書的整數驗證及圖 5。 |
| [`reachable_domain/`](reachable_domain/) | `reachable_domain_data.zip` | 可達分數編譯器、固定序列精確決策表與有限反例檢驗。 |
| [`deployment_scaling/`](deployment_scaling/) | `deployment_scaling_data.zip` | 重複投影與一次投影讀取器對照、本機 TCP 通訊開銷回放、跳槽與受限列舉。 |
| [`planning_lidar/`](planning_lidar/) | `planning_lidar_data.zip` | 主動感知策略、雙光達原點重新關聯、AV2 掃描幀下載腳本，以及圖 1 與圖 4。 |
| [`interaction_figure/`](interaction_figure/) | — | 遮擋 × 測距律 × 閾值的 48 格計數表（`three_way_counts.csv`）及圖 7。 |
| [`prospective/`](prospective/) | `prospective_data.zip` | 64 段確認日誌上的分歧計數、到達完整性、證書覆蓋率與終端車輛框佔用。 |
| [`incidence_and_theory/`](incidence_and_theory/) | `prospective_data.zip`（用於 `significance.py` 與圖 6） | 命題檢驗、日誌級分歧與閾值掃描，以及圖 2、3、6。 |
| [`budget_elimination/`](budget_elimination/) | `budget_elimination_data.zip` | 測距律敏感性、單探針資訊預算、深度順序分析、首回波消去及 38 候選物體視窗。 |
| [`dense_replay/`](dense_replay/) | `dense_replay_data.zip` | 288 個全候選視窗上的精確變數消去、凸包證書、可達支撐集計數與 20 公尺選路影響。 |

## 重現道路回放

衍生輸入以 7 個純資料壓縮檔的形式附在 Release [`v1.0`](https://github.com/Viakaze/obstacle-marginals/releases/tag/v1.0) 中。每個壓縮檔解壓縮後為 `data/<模組名>/`，其中的 `DATA_LICENSE.txt` 列出檔案清單與來源資料授權。下載所需壓縮檔並解壓縮至 `data/`，每條指令指定一個新的輸出路徑：

```sh
python calibrated_forest/replay.py data/calibrated_forest results/calibrated_forest
python reachable_domain/replay.py data/reachable_domain results/reachable_domain
# 可加 --skip-tcp 略過本機迴路計時
python deployment_scaling/replay.py data/deployment_scaling results/deployment_scaling
python planning_lidar/plot.py results/figures --scene data/planning_lidar/scene.json
python prospective/recount.py data/prospective results/prospective.json
python incidence_and_theory/plot_prospective_case.py data/prospective results/figures/fig6_prospective_case.pdf
python budget_elimination/replay.py data/budget_elimination results/budget_elimination
python dense_replay/replay.py data/dense_replay results/dense_replay --workers 4
```

基於同一批資料包的其他分析：

```sh
# 32 段日誌群組上的單次主動探測策略
python planning_lidar/policy.py data/planning_lidar data/planning_lidar/fitted_prefixes.jsonl.gz results/policy

# 64 段日誌群組上的日誌級分歧與閾值掃描
python incidence_and_theory/significance.py data/prospective/prefixes data/prospective/geometry results/significance data/prospective/box_labels.json

# 64 段日誌群組上全部 1,358 條支撐線不等式與擬合測距律動作的整數驗證
python calibrated_forest/verify_primary.py data/prospective data/prospective/prefixes results/prospective_integer
```

雙光達原點檢驗從 Argoverse 2 原始掃描幀開始（需 `pyarrow` 與 `pandas`）：

```sh
python planning_lidar/fetch_scans.py data/planning_lidar data/av2_raw
python planning_lidar/origins.py data/planning_lidar data/av2_raw results/two_lidar
```

## 資料集

本儲存庫包含原始碼、模型設定（`calibrated_forest/design.json`）與一張彙總計數表（`interaction_figure/three_way_counts.csv`），不含任何感測器掃描資料。Release 資料包由以下資料集衍生，沿用其非商業、相同方式分享授權：

- **Argoverse 2 Sensor Dataset** — © 2018–2022 Argo AI, LLC，[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)（[資料集](https://argoverse.github.io/user-guide/datasets/sensor.html)，[條款](https://argoverse.github.io/user-guide/terms_and_conditions.html)）。
- **KITTI Tracking Benchmark** — [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/)（[基準](https://www.cvlibs.net/datasets/kitti/eval_tracking.php)）。

## 授權

原始碼以 [MIT 授權](LICENSE) 發布。Release 資料包仍受各自來源資料集授權的約束。
