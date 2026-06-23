from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FormatStrFormatter
from sklearn.calibration import calibration_curve


# ============================================================
# 1. 路径与全局风格
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[1]

METRICS_PATH = ROOT_DIR / "results" / "tables" / "metrics.csv"
PREDICTIONS_PATH = ROOT_DIR / "results" / "tables" / "test_predictions.csv"

FIGURES_DIR = ROOT_DIR / "results" / "figures"
PAPER_FIGURES_DIR = FIGURES_DIR / "paper"


plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.linewidth": 0.8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.dpi": 600,
    }
)


# Okabe-Ito 色盲友好配色
MODEL_COLORS = {
    "Global Average Baseline": "#7A7A7A",
    "Logistic Regression Baseline": "#4C78A8",
    "Simple FSRS Global Stability": "#D55E00",
    "Calibrated Simple FSRS": "#0072B2",
    "Mini FSRS Card Stability": "#CC79A7",
    "Calibrated Mini FSRS": "#009E73",
}

MODEL_ORDER = [
    "Global Average Baseline",
    "Logistic Regression Baseline",
    "Simple FSRS Global Stability",
    "Calibrated Simple FSRS",
    "Mini FSRS Card Stability",
    "Calibrated Mini FSRS",
]

SHORT_NAMES = {
    "Global Average Baseline": "Global Avg.",
    "Logistic Regression Baseline": "Logistic",
    "Simple FSRS Global Stability": "Simple FSRS",
    "Calibrated Simple FSRS": "Calib. Simple",
    "Mini FSRS Card Stability": "Mini FSRS",
    "Calibrated Mini FSRS": "Calib. Mini",
}

RAW_COLOR = "#D55E00"
CALIBRATED_COLOR = "#0072B2"
REFERENCE_COLOR = "#555555"
GRID_COLOR = "#E6E6E6"


# ============================================================
# 2. 通用函数
# ============================================================

def save_figure(fig, filename_stem: str):
    """
    同时导出 PNG、PDF、SVG。
    PNG 用于 Word；
    PDF / SVG 为矢量图，可用于论文排版。
    """

    PAPER_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    for extension in ["png", "pdf", "svg"]:
        output_path = PAPER_FIGURES_DIR / f"{filename_stem}.{extension}"

        save_kwargs = {
            "bbox_inches": "tight",
            "pad_inches": 0.04,
            "facecolor": "white",
        }

        if extension == "png":
            save_kwargs["dpi"] = 600

        fig.savefig(output_path, **save_kwargs)
        print(f"已保存：{output_path}")

    plt.close(fig)


def style_axis(ax, grid_axis="y"):
    """统一坐标轴与网格风格。"""

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.grid(
        axis=grid_axis,
        color=GRID_COLOR,
        linewidth=0.75,
        zorder=0,
    )

    ax.tick_params(
        direction="out",
        length=3,
        width=0.8,
    )


def require_input_files():
    """检查输入文件是否存在。"""

    if not METRICS_PATH.exists():
        raise FileNotFoundError(
            f"找不到指标文件：{METRICS_PATH}\n"
            "请先运行：python experiments/05_evaluate_baselines.py"
        )

    if not PREDICTIONS_PATH.exists():
        raise FileNotFoundError(
            f"找不到测试集预测文件：{PREDICTIONS_PATH}\n"
            "请先运行：python experiments/05_evaluate_baselines.py"
        )


# ============================================================
# 3. 图 1：模型性能对比
# ============================================================

def plot_metric_panel(ax, metrics_df, metric, title):
    """绘制单个指标的横向点线图。"""

    plot_df = (
        metrics_df.set_index("model")
        .reindex(MODEL_ORDER)
        .dropna(subset=[metric])
        .reset_index()
    )

    values = plot_df[metric].to_numpy(dtype=float)
    y_positions = np.arange(len(plot_df))

    data_range = values.max() - values.min()
    margin = max(data_range * 0.18, 0.004)

    x_min = values.min() - margin
    x_max = values.max() + margin * 1.85

    for index, (_, row) in enumerate(plot_df.iterrows()):
        value = float(row[metric])
        color = MODEL_COLORS[row["model"]]

        ax.hlines(
            y=index,
            xmin=x_min,
            xmax=value,
            color="#D5D5D5",
            linewidth=1.25,
            zorder=1,
        )

        ax.scatter(
            value,
            index,
            s=70,
            color=color,
            edgecolor="white",
            linewidth=0.9,
            zorder=3,
        )

        ax.text(
            value + (x_max - x_min) * 0.025,
            index,
            f"{value:.3f}",
            va="center",
            ha="left",
            fontsize=8,
            color="#1A1A1A",
        )

    ax.set_yticks(y_positions)
    ax.set_yticklabels(
        [SHORT_NAMES[model] for model in plot_df["model"]]
    )

    ax.invert_yaxis()

    ax.set_xlim(x_min, x_max)
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.3f"))

    # 不再额外放 “Higher / Lower is better”，避免标题区域重叠
    ax.set_title(
        title,
        loc="left",
        pad=13,
        fontsize=10,
        fontweight="bold",
    )

    ax.tick_params(axis="y", length=0)

    style_axis(ax, grid_axis="x")


def plot_model_performance(metrics_df):
    """绘制三项模型指标的论文风格组合图。"""

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(11.4, 4.2),
        sharey=True,
    )

    plot_metric_panel(
        axes[0],
        metrics_df,
        metric="log_loss",
        title="(a) Log loss",
    )

    plot_metric_panel(
        axes[1],
        metrics_df,
        metric="auc",
        title="(b) AUC",
    )

    plot_metric_panel(
        axes[2],
        metrics_df,
        metric="rmse",
        title="(c) RMSE",
    )

    axes[0].set_ylabel("Model")

    for ax in axes[1:]:
        ax.tick_params(labelleft=False)

    fig.subplots_adjust(
        left=0.18,
        right=0.985,
        top=0.86,
        bottom=0.15,
        wspace=0.32,
    )

    save_figure(fig, "fig1_model_performance")


# ============================================================
# 4. 图 2：FSRS 遗忘曲线
# ============================================================

def plot_forgetting_curves():
    """绘制不同稳定度下的 FSRS 遗忘曲线。"""

    fig, ax = plt.subplots(figsize=(7.4, 4.6))

    decay = -0.5
    factor = 0.9 ** (1 / decay) - 1

    elapsed_days = np.linspace(0, 120, 500)

    curve_settings = [
        (3, "#0072B2"),
        (10, "#D55E00"),
        (30, "#009E73"),
    ]

    for stability, color in curve_settings:
        retrievability = (
            1 + factor * elapsed_days / stability
        ) ** decay

        ax.plot(
            elapsed_days,
            retrievability,
            linewidth=2.5,
            color=color,
            label=f"Stability = {stability} days",
            zorder=3,
        )

        # 标记 t = S 且 R = 0.9 的点
        ax.scatter(
            stability,
            0.9,
            s=48,
            color=color,
            edgecolor="white",
            linewidth=0.8,
            zorder=5,
        )

    ax.axhline(
        y=0.9,
        color=REFERENCE_COLOR,
        linewidth=1.2,
        linestyle=(0, (5, 4)),
        label="Target retention = 0.90",
        zorder=2,
    )

    ax.set_xlim(0, 120)
    ax.set_ylim(0.25, 1.02)

    ax.set_xlabel("Elapsed days since last review")
    ax.set_ylabel("Retrievability")

    ax.set_title(
        "FSRS forgetting curves under different stability values",
        loc="left",
        pad=10,
        fontsize=11,
        fontweight="bold",
    )

    style_axis(ax, grid_axis="y")

    ax.legend(
        loc="lower left",
        ncol=2,
        handlelength=2.6,
        columnspacing=1.5,
    )

    fig.subplots_adjust(
        left=0.12,
        right=0.985,
        top=0.89,
        bottom=0.15,
    )

    save_figure(fig, "fig2_forgetting_curves")


# ============================================================
# 5. 图 3：可靠性图
# ============================================================

def plot_reliability_axis(
    ax,
    y_true,
    raw_prediction,
    calibrated_prediction,
    title,
):
    """绘制单个模型校准前后的可靠性图。"""

    raw_fraction, raw_mean = calibration_curve(
        y_true,
        raw_prediction,
        n_bins=10,
        strategy="quantile",
    )

    calibrated_fraction, calibrated_mean = calibration_curve(
        y_true,
        calibrated_prediction,
        n_bins=10,
        strategy="quantile",
    )

    # 只展示实际高保持率区域，避免空白区域影响可读性
    ax.plot(
        [0.75, 1.0],
        [0.75, 1.0],
        color=REFERENCE_COLOR,
        linewidth=1.2,
        linestyle=(0, (5, 4)),
        label="Perfect calibration",
        zorder=1,
    )

    ax.plot(
        raw_mean,
        raw_fraction,
        color=RAW_COLOR,
        linewidth=2.1,
        marker="o",
        markersize=6.5,
        markeredgecolor="white",
        markeredgewidth=0.8,
        label="Raw FSRS",
        zorder=3,
    )

    ax.plot(
        calibrated_mean,
        calibrated_fraction,
        color=CALIBRATED_COLOR,
        linewidth=2.1,
        marker="o",
        markersize=6.5,
        markeredgecolor="white",
        markeredgewidth=0.8,
        label="Calibrated FSRS",
        zorder=4,
    )

    ax.set_xlim(0.30, 1.00)
    ax.set_ylim(0.75, 1.00)

    ax.set_xlabel("Mean predicted probability")

    ax.set_title(
        title,
        loc="left",
        pad=10,
        fontsize=10,
        fontweight="bold",
    )

    style_axis(ax, grid_axis="both")


def plot_reliability_diagrams(prediction_df):
    """绘制 Simple FSRS 与 Mini FSRS 的校准前后对比图。"""

    y_true = prediction_df["is_recalled"].to_numpy()

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(8.6, 4.1),
        sharey=True,
    )

    plot_reliability_axis(
        axes[0],
        y_true=y_true,
        raw_prediction=prediction_df["simple_fsrs"],
        calibrated_prediction=prediction_df["calibrated_simple_fsrs"],
        title="(a) Simple FSRS",
    )

    plot_reliability_axis(
        axes[1],
        y_true=y_true,
        raw_prediction=prediction_df["mini_fsrs"],
        calibrated_prediction=prediction_df["calibrated_mini_fsrs"],
        title="(b) Mini FSRS",
    )

    axes[0].set_ylabel("Observed recall frequency")

    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, -0.02),
        handlelength=2.5,
        columnspacing=1.8,
    )

    fig.subplots_adjust(
        left=0.11,
        right=0.985,
        top=0.88,
        bottom=0.24,
        wspace=0.13,
    )

    save_figure(fig, "fig3_reliability_diagrams")


# ============================================================
# 6. 主程序
# ============================================================

def main():
    require_input_files()

    metrics_df = pd.read_csv(METRICS_PATH)
    prediction_df = pd.read_csv(PREDICTIONS_PATH)

    plot_model_performance(metrics_df)
    plot_forgetting_curves()
    plot_reliability_diagrams(prediction_df)

    print("\n论文风格图表已全部生成。")


if __name__ == "__main__":
    main()