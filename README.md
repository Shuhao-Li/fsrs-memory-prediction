# FSRS Memory Prediction

基于 FSRS（Free Spaced Repetition Scheduler）核心遗忘曲线的记忆预测复现实验。

本项目为《人工智能》课程大作业，使用 Anki 风格复习日志，将“某次复习是否成功回忆”建模为二分类概率预测问题。项目不尝试完整复刻生产级 FSRS 调度器，而是聚焦于以下三个目标：

1. 复现 FSRS 的核心可回忆率（Retrievability）公式与目标保持率下的复习间隔反推；
2. 使用真实复习日志构造符合时间顺序的记忆预测实验；
3. 对比简单基线、全局稳定度 FSRS 与卡片级稳定度 Mini FSRS 的预测效果，并分析概率校准的作用。

---

## 1. 项目概述

给定某张卡片此前的复习记录，以及距离上次复习的时间间隔，预测学习者本次复习能否成功回忆。

预测目标为：

```text
is_recalled
```

标签映射如下：

| 评分    | 含义      | 标签 |
| ----- | ------- | -: |
| Again | 回忆失败    |  0 |
| Hard  | 回忆成功但困难 |  1 |
| Good  | 正常回忆成功  |  1 |
| Easy  | 轻松回忆成功  |  1 |

FSRS 中常用的核心记忆变量包括：

* **Difficulty（D）**：卡片对学习者而言的难度；
* **Stability（S）**：记忆稳定性，即记忆保持能力；
* **Retrievability（R）**：当前时刻成功回忆该卡片的预测概率。

本项目重点使用 `S` 与 `R` 建模。`D` 的完整状态更新过程不在当前实现范围内。

---

## 2. 核心公式

本项目采用简化版 FSRS 遗忘曲线：

$$
R=\left(1+\mathrm{FACTOR}\cdot\frac{t}{S}\right)^{\mathrm{DECAY}}
$$

其中：

* (R)：可回忆率，即当前成功回忆的预测概率；
* (t)：距离上一次复习经过的天数；
* (S)：记忆稳定性；
* (\mathrm{DECAY}=-0.5)；
* (\mathrm{FACTOR}=0.9^{1/\mathrm{DECAY}}-1)。

该参数设置使得当 (t=S) 时，(R\approx0.9)。因此，稳定性 (S) 可以理解为：一张卡片在距离上一次复习 (S) 天后，仍保持约 90% 回忆概率时所对应的时间尺度。

项目还实现了根据目标保持率反推下一次复习间隔的计算。

---

## 3. 数据与预处理

原始复习日志路径：

```text
data/raw/revlog.csv
```

预处理脚本读取的主要字段如下：

| 字段                | 含义                                   |
| ----------------- | ------------------------------------ |
| `review_time`     | 复习时间戳，毫秒级 Unix 时间戳                   |
| `card_id`         | 卡片编号                                 |
| `review_rating`   | 复习评分，1 至 4 分别对应 Again、Hard、Good、Easy |
| `review_duration` | 本次复习耗时，单位为毫秒                         |
| `review_state`    | 卡片复习状态                               |

预处理后生成：

```text
data/processed/revlog_clean.csv
results/tables/dataset_summary.csv
```

清洗后的数据包含以下信息：

* 当前复习时间；
* 上一次复习时间；
* 距离上一次复习的间隔天数；
* 卡片复习序号；
* 是否为首次复习；
* 二分类回忆标签 `is_recalled`。

建模时仅保留存在上一次复习记录的样本。为避免未来信息泄漏，所有样本按 `review_datetime` 排序，前 80% 作为训练集，后 20% 作为测试集。

---

## 4. 模型设计

本项目构建六种模型进行对比。

| 模型                           | 说明                                         |
| ---------------------------- | ------------------------------------------ |
| Global Average Baseline      | 使用训练集整体回忆成功率作为所有测试样本的固定预测概率                |
| Logistic Regression Baseline | 使用 `log(1 + elapsed_days)` 预测回忆成功概率        |
| Simple FSRS Global Stability | 拟合一个全局稳定度参数，并代入 FSRS 遗忘曲线                  |
| Calibrated Simple FSRS       | 对全局稳定度 FSRS 的输出进行 Logistic Regression 概率校准 |
| Mini FSRS Card Stability     | 使用每张卡片在训练集中成功复习间隔的中位数估计稳定度，并拟合全局缩放参数       |
| Calibrated Mini FSRS         | 对卡片级 Mini FSRS 的输出进行概率校准                   |

### 4.1 Global Average Baseline

该模型不考虑卡片差异、时间间隔和历史行为，而是直接使用训练集整体回忆成功率作为预测概率。

它代表最简单的概率预测基线。

### 4.2 Logistic Regression Baseline

该模型仅使用经过对数变换的复习间隔：

$$
x=\log(1+\mathrm{elapsed_days})
$$

通过 Logistic Regression 预测回忆成功概率。

该模型用于验证：仅依赖“时间间隔”这一特征，是否已经能够获得较强的预测能力。

### 4.3 Simple FSRS Global Stability

该模型假设所有卡片共享同一个全局稳定性参数 (S_{\text{global}})。

通过最小化训练集上的 Log Loss，拟合最优全局稳定性，并代入简化 FSRS 遗忘曲线得到预测概率。

### 4.4 Mini FSRS Card Stability

该模型为不同卡片估计不同的稳定性。

具体方法为：

1. 从训练集中筛选成功回忆且间隔大于零的记录；
2. 按 `card_id` 分组；
3. 计算每张卡片成功复习间隔的中位数；
4. 将该中位数作为该卡片的基础稳定性；
5. 再拟合一个全局缩放参数，修正整体稳定度尺度。

对于训练集中缺少稳定性估计的卡片，使用全局成功间隔中位数作为回退值。

### 4.5 概率校准

对于 Simple FSRS 与 Mini FSRS，项目使用 Logistic Regression 对原始预测概率进行校准。

校准的输入为原始概率经过 logit 变换后的值：

$$
\mathrm{logit}(p)=\log\left(\frac{p}{1-p}\right)
$$

校准不会改变样本排序，因此通常不会改变 AUC；但它能够修正预测概率与真实成功率之间的偏差，从而改善 Log Loss 与 RMSE。

---

## 5. 评价指标

本项目使用以下指标评估模型：

| 指标       | 含义                     | 方向   |
| -------- | ---------------------- | ---- |
| Log Loss | 衡量概率预测质量，对高置信度错误预测惩罚更大 | 越小越好 |
| AUC      | 衡量模型区分回忆成功与失败样本的能力     | 越大越好 |
| RMSE     | 衡量预测概率与真实标签之间的平均误差     | 越小越好 |

三类指标分别反映：

* Log Loss：概率输出是否可靠；
* AUC：模型的排序与区分能力；
* RMSE：预测概率与真实标签之间的平均偏差。

---

## 6. 实验结果

当前时间顺序测试集上的结果如下：

| 模型                           |   Log Loss ↓ |        AUC ↑ |       RMSE ↓ |
| ---------------------------- | -----------: | -----------: | -----------: |
| Global Average Baseline      |     0.419130 |     0.500000 |     0.350036 |
| Logistic Regression Baseline | **0.405612** |     0.577302 |     0.346060 |
| Simple FSRS Global Stability |     0.552582 |     0.577302 |     0.385322 |
| Calibrated Simple FSRS       |     0.409050 |     0.577302 |     0.347259 |
| Mini FSRS Card Stability     |     0.552148 | **0.588250** |     0.389239 |
| Calibrated Mini FSRS         |     0.405818 | **0.588250** | **0.345254** |

主要结论如下：

* Logistic Regression Baseline 在 Log Loss 上取得最优结果，说明复习间隔本身就是记忆预测中的强特征；
* Mini FSRS Card Stability 与 Calibrated Mini FSRS 在 AUC 上表现最佳，说明卡片级稳定性建模可以提升对不同记忆状态的区分能力；
* Calibrated Mini FSRS 在 RMSE 上最优，说明其预测概率与真实标签的平均偏差最小；
* 未校准的 FSRS 模型在 AUC 上具有一定竞争力，但原始概率输出偏差较大；
* 概率校准不会改变 AUC，但能显著改善 FSRS 模型的 Log Loss 与 RMSE。

实际运行结果以以下文件为准：

```text
results/tables/metrics.csv
results/tables/fitted_params.csv
```

---

## 7. 项目结构

```text
fsrs-memory-prediction/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/
│   │   └── revlog.csv
│   └── processed/
│       └── revlog_clean.csv
├── experiments/
│   ├── 03_prepare_dataset.py
│   ├── 04_compare_retrievability_formula.py
│   └── 05_evaluate_baselines.py
├── src/
│   └── mini_fsrs.py
└── results/
    └── tables/
        ├── dataset_summary.csv
        ├── metrics.csv
        └── fitted_params.csv
```

---

## 8. 环境配置

建议使用 Python 3.10 或更高版本。

```bash
pip install -r requirements.txt
```

主要依赖如下：

```text
fsrs
numpy
pandas
scikit-learn
scipy
matplotlib
tqdm
```

在 PyCharm 中运行时，请将 Working Directory 设置为仓库根目录。

---

## 9. 运行顺序

在仓库根目录执行以下命令。

### 第一步：清洗原始复习日志

```bash
python experiments/03_prepare_dataset.py
```

该脚本会：

* 清洗缺失值、非法评分和异常状态；
* 将毫秒级时间戳转换为 UTC 时间；
* 按卡片计算上一次复习时间与复习间隔；
* 生成二分类标签 `is_recalled`；
* 写出清洗后的数据与数据集汇总表。

### 第二步：验证核心公式

```bash
python experiments/04_compare_retrievability_formula.py
```

该脚本使用官方 `py-fsrs` 构造一张进入 Review 状态的卡片，对比多个时间点上官方实现与本项目 `mini_fsrs.py` 的可回忆率，并比较目标保持率为 90% 时的复习间隔计算。

### 第三步：运行基线模型与 Mini FSRS 评估

```bash
python experiments/05_evaluate_baselines.py
```

该脚本会输出：

```text
results/tables/metrics.csv
results/tables/fitted_params.csv
```

其中：

* `metrics.csv`：六种模型的 Log Loss、AUC 与 RMSE；
* `fitted_params.csv`：全局稳定度、卡片稳定度缩放系数、Logistic Regression 参数与校准参数。

---

## 10. 项目边界与局限

本项目复现的是 FSRS 的核心遗忘曲线和基于稳定度的轻量化记忆预测思路，而不是完整生产级调度器。因此：

* 未完整实现 Difficulty 与 Stability 的动态状态更新；
* 未实现完整 FSRS 参数优化器与调度策略；
* 卡片级稳定度采用成功复习间隔中位数的可解释估计，而不是完整 FSRS 参数学习；
* 研究重点是回忆概率预测，不直接生成生产可用的个性化复习计划；
* 当前实验采用单次时间顺序划分，未引入交叉验证、分组评估与置信区间分析。

这些限制也是本项目的实验边界：以较小、可解释、可复现的实现，验证 FSRS 核心思想在真实复习日志上的预测能力。

---

## 11. 参考资料

* Ye J, Su J, Nie L, Cao Y, Chen Y. *Optimizing Spaced Repetition Schedule by Capturing the Dynamics of Memory*. IEEE Transactions on Knowledge and Data Engineering, 2023.
* [FSRS 官方 Python 实现：py-fsrs](https://github.com/open-spaced-repetition/py-fsrs)
* [Open Spaced Repetition](https://github.com/open-spaced-repetition)
* [fsrs4anki](https://github.com/open-spaced-repetition/fsrs4anki)
* Pedregosa F, Varoquaux G, Gramfort A, et al. *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research, 2011.
* Hunter J D. *Matplotlib: A 2D Graphics Environment*. Computing in Science & Engineering, 2007.

---

## 12. 课程说明

本仓库用于《人工智能》课程大作业中的算法复现实验。

大语言模型仅辅助完成资料梳理、概念解释、代码结构讨论、文档表达与结果分析建议。数据处理、模型实现、实验设计、代码运行、结果核对与图表生成均由项目作者完成。
