from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score


ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT_DIR / "data" / "processed" / "revlog_clean.csv"
METRICS_PATH = ROOT_DIR / "results" / "tables" / "metrics.csv"
PARAMS_PATH = ROOT_DIR / "results" / "tables" / "fitted_params.csv"
PREDICTIONS_PATH = ROOT_DIR / "results" / "tables" / "test_predictions.csv"


# 与 src/mini_fsrs.py 中保持一致
DECAY = -0.5
FACTOR = 0.9 ** (1 / DECAY) - 1


def clip_prob(p, eps=1e-6):
    """避免概率为 0 或 1 导致 Log Loss 计算异常。"""
    return np.clip(p, eps, 1 - eps)

def logit(p, eps=1e-6):
    """将概率转换为 logit 值，用于概率校准。"""
    p = clip_prob(p, eps)
    return np.log(p / (1 - p))


def calibrate_probability(train_pred, y_train, test_pred):
    """
    使用 Logistic Regression 对模型输出概率进行校准。
    输入是原模型预测概率，输出是校准后的概率。
    """
    X_train = logit(train_pred).reshape(-1, 1)
    X_test = logit(test_pred).reshape(-1, 1)

    calibrator = LogisticRegression(max_iter=1000)
    calibrator.fit(X_train, y_train)

    calibrated_test_pred = calibrator.predict_proba(X_test)[:, 1]
    return calibrated_test_pred, calibrator

def fsrs_retrievability(elapsed_days, stability):
    """
    简化 FSRS 遗忘曲线。
    elapsed_days: 距离上次复习经过的天数
    stability: 记忆稳定性
    """
    elapsed_days = np.asarray(elapsed_days, dtype=float)
    stability = np.asarray(stability, dtype=float)
    stability = np.maximum(stability, 1e-6)

    p = (1 + FACTOR * elapsed_days / stability) ** DECAY
    return clip_prob(p)


def rmse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def evaluate_model(name, y_true, y_pred):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = clip_prob(np.asarray(y_pred, dtype=float))

    result = {
        "model": name,
        "log_loss": log_loss(y_true, y_pred, labels=[0, 1]),
        "rmse": rmse(y_true, y_pred),
    }

    # 如果测试集刚好只有一个类别，AUC 会无法计算
    if len(np.unique(y_true)) == 2:
        result["auc"] = roc_auc_score(y_true, y_pred)
    else:
        result["auc"] = np.nan

    return result


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"找不到预处理数据文件: {DATA_PATH}\n"
            f"请先运行: python experiments/03_prepare_dataset.py"
        )

    print(f"读取预处理数据: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)

    # 只保留有上一次复习间隔的记录
    df = df[df["is_first_review"] == 0].copy()
    df = df.dropna(subset=["elapsed_days", "is_recalled", "card_id", "review_datetime"])
    df = df[df["elapsed_days"] >= 0].copy()

    # 极端值裁剪，避免个别异常间隔影响结果
    df["elapsed_days"] = df["elapsed_days"].clip(lower=0, upper=3650)

    # 按时间排序，前 80% 训练，后 20% 测试
    df = df.sort_values("review_datetime").reset_index(drop=True)
    split_idx = int(len(df) * 0.8)

    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()

    y_train = train_df["is_recalled"].astype(int).values
    y_test = test_df["is_recalled"].astype(int).values

    print(f"可用于实验的记录数: {len(df)}")
    print(f"训练集记录数: {len(train_df)}")
    print(f"测试集记录数: {len(test_df)}")
    print(f"训练集回忆成功率: {y_train.mean():.6f}")
    print(f"测试集回忆成功率: {y_test.mean():.6f}")

    results = []
    fitted_params = []

    # ------------------------------------------------------------
    # 1. Global Average Baseline
    # ------------------------------------------------------------
    global_recall_rate = y_train.mean()
    pred_global = np.full_like(y_test, fill_value=global_recall_rate, dtype=float)

    results.append(
        evaluate_model(
            "Global Average Baseline",
            y_test,
            pred_global,
        )
    )

    fitted_params.append(
        {
            "model": "Global Average Baseline",
            "param": "global_recall_rate",
            "value": global_recall_rate,
        }
    )

    # ------------------------------------------------------------
    # 2. Logistic Regression Baseline
    #    只使用 elapsed_days 作为输入特征
    # ------------------------------------------------------------
    X_train = np.log1p(train_df[["elapsed_days"]].values)
    X_test = np.log1p(test_df[["elapsed_days"]].values)

    logistic_model = LogisticRegression(max_iter=1000)
    logistic_model.fit(X_train, y_train)
    pred_logistic = logistic_model.predict_proba(X_test)[:, 1]

    results.append(
        evaluate_model(
            "Logistic Regression Baseline",
            y_test,
            pred_logistic,
        )
    )

    fitted_params.append(
        {
            "model": "Logistic Regression Baseline",
            "param": "coef_elapsed_days",
            "value": float(logistic_model.coef_[0][0]),
        }
    )
    fitted_params.append(
        {
            "model": "Logistic Regression Baseline",
            "param": "intercept",
            "value": float(logistic_model.intercept_[0]),
        }
    )

    # ------------------------------------------------------------
    # 3. Simple FSRS Forgetting Curve
    #    使用一个全局 stability 参数
    # ------------------------------------------------------------
    def global_stability_loss(stability):
        pred = fsrs_retrievability(train_df["elapsed_days"].values, stability)
        return log_loss(y_train, pred, labels=[0, 1])

    global_s_result = minimize_scalar(
        global_stability_loss,
        bounds=(0.05, 3650),
        method="bounded",
    )

    best_global_stability = float(global_s_result.x)
    pred_fsrs_global = fsrs_retrievability(
        test_df["elapsed_days"].values,
        best_global_stability,
    )

    results.append(
        evaluate_model(
            "Simple FSRS Global Stability",
            y_test,
            pred_fsrs_global,
        )
    )

    # Simple FSRS + Probability Calibration
    train_pred_fsrs_global = fsrs_retrievability(
        train_df["elapsed_days"].values,
        best_global_stability,
    )

    pred_fsrs_global_calibrated, calibrator_global = calibrate_probability(
        train_pred_fsrs_global,
        y_train,
        pred_fsrs_global,
    )

    results.append(
        evaluate_model(
            "Calibrated Simple FSRS",
            y_test,
            pred_fsrs_global_calibrated,
        )
    )

    fitted_params.append(
        {
            "model": "Calibrated Simple FSRS",
            "param": "calibration_coef",
            "value": float(calibrator_global.coef_[0][0]),
        }
    )

    fitted_params.append(
        {
            "model": "Calibrated Simple FSRS",
            "param": "calibration_intercept",
            "value": float(calibrator_global.intercept_[0]),
        }
    )

    fitted_params.append(
        {
            "model": "Simple FSRS Global Stability",
            "param": "best_global_stability",
            "value": best_global_stability,
        }
    )

    # ------------------------------------------------------------
    # 4. Card-specific Mini FSRS
    #    使用每张卡在训练集中成功复习间隔的中位数估计 stability
    # ------------------------------------------------------------
    success_train = train_df[
        (train_df["is_recalled"] == 1) & (train_df["elapsed_days"] > 0)
    ].copy()

    if len(success_train) == 0:
        raise RuntimeError("训练集中没有成功回忆样本，无法估计卡片稳定性。")

    global_success_median = float(success_train["elapsed_days"].median())

    card_stability = (
        success_train.groupby("card_id")["elapsed_days"]
        .median()
        .clip(lower=0.05, upper=3650)
    )

    train_card_s = (
        train_df["card_id"]
        .map(card_stability)
        .fillna(global_success_median)
        .clip(lower=0.05, upper=3650)
        .values
    )

    test_card_s = (
        test_df["card_id"]
        .map(card_stability)
        .fillna(global_success_median)
        .clip(lower=0.05, upper=3650)
        .values
    )

    # 再拟合一个全局缩放系数，避免中位数估计整体偏大或偏小
    def card_stability_scale_loss(scale):
        pred = fsrs_retrievability(
            train_df["elapsed_days"].values,
            train_card_s * scale,
        )
        return log_loss(y_train, pred, labels=[0, 1])

    scale_result = minimize_scalar(
        card_stability_scale_loss,
        bounds=(0.1, 10.0),
        method="bounded",
    )

    best_scale = float(scale_result.x)

    pred_fsrs_card = fsrs_retrievability(
        test_df["elapsed_days"].values,
        test_card_s * best_scale,
    )

    results.append(
        evaluate_model(
            "Mini FSRS Card Stability",
            y_test,
            pred_fsrs_card,
        )
    )

    # Mini FSRS + Probability Calibration
    train_pred_fsrs_card = fsrs_retrievability(
        train_df["elapsed_days"].values,
        train_card_s * best_scale,
    )

    pred_fsrs_card_calibrated, calibrator_card = calibrate_probability(
        train_pred_fsrs_card,
        y_train,
        pred_fsrs_card,
    )

    results.append(
        evaluate_model(
            "Calibrated Mini FSRS",
            y_test,
            pred_fsrs_card_calibrated,
        )
    )

    fitted_params.append(
        {
            "model": "Calibrated Mini FSRS",
            "param": "calibration_coef",
            "value": float(calibrator_card.coef_[0][0]),
        }
    )

    fitted_params.append(
        {
            "model": "Calibrated Mini FSRS",
            "param": "calibration_intercept",
            "value": float(calibrator_card.intercept_[0]),
        }
    )

    fitted_params.append(
        {
            "model": "Mini FSRS Card Stability",
            "param": "global_success_median",
            "value": global_success_median,
        }
    )
    fitted_params.append(
        {
            "model": "Mini FSRS Card Stability",
            "param": "best_scale",
            "value": best_scale,
        }
    )
    fitted_params.append(
        {
            "model": "Mini FSRS Card Stability",
            "param": "num_cards_with_stability",
            "value": int(card_stability.shape[0]),
        }
    )

    # ------------------------------------------------------------
    # 保存结果
    # ------------------------------------------------------------
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)

    metrics_df = pd.DataFrame(results)
    params_df = pd.DataFrame(fitted_params)

    metrics_df.to_csv(METRICS_PATH, index=False, encoding="utf-8-sig")
    params_df.to_csv(PARAMS_PATH, index=False, encoding="utf-8-sig")

    prediction_df = test_df[
        [
            "card_id",
            "review_datetime",
            "elapsed_days",
            "is_recalled",
        ]
    ].copy()

    prediction_df["global_average"] = pred_global
    prediction_df["logistic_regression"] = pred_logistic
    prediction_df["simple_fsrs"] = pred_fsrs_global
    prediction_df["calibrated_simple_fsrs"] = pred_fsrs_global_calibrated
    prediction_df["mini_fsrs"] = pred_fsrs_card
    prediction_df["calibrated_mini_fsrs"] = pred_fsrs_card_calibrated

    prediction_df.to_csv(
        PREDICTIONS_PATH,
        index=False,
        encoding="utf-8-sig",
    )

    print()
    print("模型评估结果:")
    print(metrics_df.to_string(index=False))

    print()
    print("拟合参数:")
    print(params_df.to_string(index=False))

    print()
    print(f"指标结果已保存至: {METRICS_PATH}")
    print(f"参数结果已保存至: {PARAMS_PATH}")
    print(f"测试集预测结果已保存至: {PREDICTIONS_PATH}")


if __name__ == "__main__":
    main()