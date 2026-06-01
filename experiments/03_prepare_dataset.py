from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]

RAW_PATH = ROOT_DIR / "data" / "raw" / "revlog.csv"
PROCESSED_PATH = ROOT_DIR / "data" / "processed" / "revlog_clean.csv"
SUMMARY_PATH = ROOT_DIR / "results" / "tables" / "dataset_summary.csv"


RATING_MAP = {
    1: "Again",
    2: "Hard",
    3: "Good",
    4: "Easy",
}

STATE_MAP = {
    0: "New",
    1: "Learning",
    2: "Review",
    3: "Relearning",
}


def main():
    print(f"读取原始数据: {RAW_PATH}")

    df = pd.read_csv(RAW_PATH)

    required_columns = [
        "review_time",
        "card_id",
        "review_rating",
        "review_duration",
        "review_state",
    ]

    df = df[required_columns].copy()

    print(f"原始记录数: {len(df)}")

    for col in required_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    before_drop = len(df)
    df = df.dropna(subset=required_columns)
    print(f"删除缺失记录数: {before_drop - len(df)}")

    df["review_time"] = df["review_time"].astype("int64")
    df["card_id"] = df["card_id"].astype("int64")
    df["review_rating"] = df["review_rating"].astype("int64")
    df["review_duration"] = df["review_duration"].astype("int64")
    df["review_state"] = df["review_state"].astype("int64")

    before_filter = len(df)
    df = df[df["review_rating"].between(1, 4)]
    df = df[df["review_state"].between(0, 3)]
    print(f"过滤非法评分/状态记录数: {before_filter - len(df)}")

    df["review_datetime"] = pd.to_datetime(
        df["review_time"],
        unit="ms",
        utc=True,
    )

    df["review_duration_seconds"] = df["review_duration"] / 1000.0

    df["rating_name"] = df["review_rating"].map(RATING_MAP)
    df["state_name"] = df["review_state"].map(STATE_MAP)

    # Again = 0，Hard / Good / Easy = 1
    df["is_recalled"] = (df["review_rating"] > 1).astype("int64")

    df = df.sort_values(["card_id", "review_datetime"]).reset_index(drop=True)

    df["review_index"] = df.groupby("card_id").cumcount() + 1

    df["prev_review_datetime"] = df.groupby("card_id")["review_datetime"].shift(1)

    df["elapsed_days"] = (
        df["review_datetime"] - df["prev_review_datetime"]
    ).dt.total_seconds() / 86400

    df["elapsed_days"] = df["elapsed_days"].round(6)

    df["is_first_review"] = (df["review_index"] == 1).astype("int64")

    output_columns = [
        "card_id",
        "review_datetime",
        "review_time",
        "review_rating",
        "rating_name",
        "review_state",
        "state_name",
        "review_duration",
        "review_duration_seconds",
        "review_index",
        "prev_review_datetime",
        "elapsed_days",
        "is_first_review",
        "is_recalled",
    ]

    clean_df = df[output_columns].copy()

    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)

    clean_df.to_csv(PROCESSED_PATH, index=False, encoding="utf-8-sig")

    summary = {
        "num_reviews": len(clean_df),
        "num_cards": clean_df["card_id"].nunique(),
        "avg_reviews_per_card": round(
            len(clean_df) / clean_df["card_id"].nunique(), 4
        ),
        "start_datetime": clean_df["review_datetime"].min(),
        "end_datetime": clean_df["review_datetime"].max(),
        "recall_success_rate": round(clean_df["is_recalled"].mean(), 6),
        "again_count": int((clean_df["review_rating"] == 1).sum()),
        "hard_count": int((clean_df["review_rating"] == 2).sum()),
        "good_count": int((clean_df["review_rating"] == 3).sum()),
        "easy_count": int((clean_df["review_rating"] == 4).sum()),
    }

    summary_df = pd.DataFrame(
        list(summary.items()),
        columns=["metric", "value"],
    )

    summary_df.to_csv(SUMMARY_PATH, index=False, encoding="utf-8-sig")

    print()
    print("数据清洗完成")
    print(f"清洗后数据: {PROCESSED_PATH}")
    print(f"统计结果: {SUMMARY_PATH}")
    print()
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()