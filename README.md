# FSRS Memory Prediction

基于 FSRS（Free Spaced Repetition Scheduler）核心遗忘曲线的记忆预测复现实验。

本项目为《人工智能》课程大作业，使用 Anki 风格的复习日志，将每次复习是否成功回忆建模为二分类概率预测问题。项目不试图完整复刻生产级 FSRS 调度器，而是聚焦于三件事：

1. 复现 FSRS 的核心可回忆率（Retrievability）公式与目标保持率下的间隔反推；
2. 使用真实复习日志构造时间序列预测实验；
3. 对比简单基线、全局稳定度 FSRS 与卡片级稳定度 Mini FSRS 的预测效果。

---

## 1. 问题定义

给定某张卡片此前的复习记录，以及距离上次复习的时间间隔，预测学习者本次复习能否成功回忆。

- 预测目标：`is_recalled`
- 标签映射：

| 评分 | 含义 | 标签 |
| --- | --- | ---: |
| Again | 回忆失败 | 0 |
| Hard | 回忆成功但困难 | 1 |
| Good | 正常回忆成功 | 1 |
| Easy | 轻松回忆成功 | 1 |

核心记忆变量包括：

- **Difficulty（D）**：卡片对学习者的难度；
- **Stability（S）**：记忆稳定性；
- **Retrievability（R）**：当前时刻成功回忆的预测概率。

当前实现重点使用 `S` 与 `R` 建模。`D` 的完整状态更新不在本项目实现范围内。

---

## 2. 核心公式

简化 FSRS 遗忘曲线定义为：

```text
R = (1 + FACTOR × t / S) ^ DECAY
```

其中：

- `R`：可回忆率，即成功回忆概率；
- `t`：距离上次复习经过的天数；
- `S`：记忆稳定性；
- `DECAY = -0.5`；
- `FACTOR = 0.9 ^ (1 / DECAY) - 1`。

该参数设置使得当 `t = S` 时，`R` 约为 0.9。项目同时实现了由目标保持率反推下一次复习间隔的计算。

---

## 3. 数据与预处理

原始数据文件路径：

```text
data/raw/revlog.csv
```

预处理脚本读取以下字段：

| 字段 | 含义 |
| --- | --- |
| `review_time` | 复习时间戳，毫秒级 Unix 时间戳 |
| `card_id` | 卡片编号 |
| `review_rating` | 复习评分，1 至 4 分别对应 Again、Hard、Good、Easy |
| `review_duration` | 本次复习耗时，毫秒 |
| `review_state` | 卡片复习状态 |

预处理完成后生成：

```text
data/processed/revlog_clean.csv
results/tables/dataset_summary.csv
```

清洗后的数据包含复习时间、上一次复习时间、间隔天数、复习序号、是否首次复习及二分类回忆标签等字段。

---

## 4. 实验设计

实验仅保留存在上一次复习记录的样本，按 `review_datetime` 进行时间排序：前 80% 为训练集，后 20% 为测试集。这样可以避免随机划分带来的时间穿越，更贴近“利用历史复习行为预测未来回忆表现”的实际情境。

### 对照模型

| 模型 | 说明 |
| --- | --- |
| Global Average Baseline | 使用训练集整体回忆成功率作为所有测试样本的预测概率 |
| Logistic Regression Baseline | 使用 `log(1 + elapsed_days)` 预测回忆成功概率 |
| Simple FSRS Global Stability | 拟合一个全局稳定度参数，代入 FSRS 遗忘曲线 |
| Calibrated Simple FSRS | 在全局稳定度 FSRS 输出上进行 Logistic Regression 概率校准 |
| Mini FSRS Card Stability | 用每张卡片在训练集中成功复习间隔的中位数估计稳定度，并拟合全局缩放系数 |
| Calibrated Mini FSRS | 在卡片级 Mini FSRS 输出上进行概率校准 |

### 评价指标

| 指标 | 含义 | 方向 |
| --- | --- | --- |
| Log Loss | 衡量概率预测质量，对高置信度错误预测惩罚更大 | 越小越好 |
| AUC | 衡量模型区分回忆成功与失败样本的能力 | 越大越好 |
| RMSE | 衡量预测概率与真实标签之间的平均误差 | 越小越好 |

---

## 5. 项目结构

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

## 6. 环境配置

建议使用 Python 3.10 或更高版本。

```bash
pip install -r requirements.txt
```

主要依赖：

```text
fsrs
numpy
pandas
scikit-learn
scipy
matplotlib
tqdm
```

在 PyCharm 中运行时，将 Working directory 设置为仓库根目录即可。

---

## 7. 运行顺序

在仓库根目录执行以下命令。

### 第一步：清洗原始复习日志

```bash
python experiments/03_prepare_dataset.py
```

该脚本会：

- 清洗缺失值与非法评分、状态值；
- 将毫秒级时间戳转换为 UTC 时间；
- 按卡片计算上一次复习时间与复习间隔；
- 生成二分类标签 `is_recalled`；
- 写出清洗后的数据与数据集汇总表。

### 第二步：验证核心公式

```bash
python experiments/04_compare_retrievability_formula.py
```

该脚本使用官方 `py-fsrs` 构造一张进入 Review 状态的卡片，对比多个时间点上官方实现和本项目 `mini_fsrs.py` 的可回忆率，并比较目标保持率为 90% 时的复习间隔计算。

### 第三步：运行基线模型与 Mini FSRS 评估

```bash
python experiments/05_evaluate_baselines.py
```

该脚本会输出：

```text
results/tables/metrics.csv
results/tables/fitted_params.csv
```

其中 `metrics.csv` 包含每个模型的 Log Loss、AUC 与 RMSE；`fitted_params.csv` 记录全局稳定度、卡片稳定度缩放系数、逻辑回归参数及校准参数。

---

## 8. 结果解读建议

课程报告中可以围绕以下问题展开分析：

1. 相比整体成功率基线，仅使用时间间隔的 Logistic Regression 是否能更好地预测回忆表现？
2. FSRS 遗忘曲线的全局稳定度建模是否优于非参数化基线？
3. 引入卡片级稳定度后，模型效果是否改善？
4. 概率校准是否降低了 Log Loss 和 RMSE？
5. 各模型的优势、局限与可能的误差来源是什么？

建议以 `results/tables/metrics.csv` 中实际运行得到的结果为准撰写结论，不混用不同代码版本产生的指标。

---

## 9. 项目边界与局限

本项目复现的是 FSRS 的核心遗忘曲线和基于稳定度的轻量化记忆预测思路，而不是完整的生产级调度器。因此：

- 未完整实现 FSRS 的 Difficulty、Stability 状态更新过程；
- 未实现完整的参数优化器与调度策略；
- 卡片级稳定度采用成功复习间隔中位数的可解释估计，而非完整 FSRS 参数学习；
- 研究重点是回忆概率预测，不是直接生成生产可用的复习计划。

这些限制也是本项目的实验边界：以较小、可解释、可复现的实现验证 FSRS 核心思想在真实复习日志上的预测能力。

---

## 10. 参考资料

- [FSRS 官方 Python 实现（py-fsrs）](https://github.com/open-spaced-repetition/py-fsrs)
- [Open Spaced Repetition](https://github.com/open-spaced-repetition)
- Anki 复习日志与间隔重复相关资料

---

## 11. 课程说明

本仓库用于《人工智能》课程大作业的算法复现实验。大语言模型仅辅助完成资料梳理、概念解释、代码结构讨论与文档表达；数据处理、实验设计、代码运行及结果分析由项目作者完成。
