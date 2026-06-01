from datetime import timedelta
from pathlib import Path
import sys

from fsrs import Scheduler, Card, Rating


ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT_DIR))

from src.mini_fsrs import retrievability, next_interval_days


def main():
    scheduler = Scheduler(enable_fuzzing=False)
    card = Card()

    # 先用官方 py-fsrs 构造一张已经进入 Review 状态的卡片
    for _ in range(4):
        card, review_log = scheduler.review_card(
            card=card,
            rating=Rating.Good,
            review_datetime=card.due,
        )

    print("官方 py-fsrs 构造出的卡片状态：")
    print(f"state       : {card.state.name}")
    print(f"stability   : {card.stability}")
    print(f"difficulty  : {card.difficulty}")
    print(f"last_review : {card.last_review}")
    print(f"due         : {card.due}")
    print()

    check_days = [0, 1, 3, 7, 14, 30, 60, 120]

    print("对比官方 py-fsrs 与自己复现的遗忘曲线：")
    print()

    max_error = 0

    for days in check_days:
        current_time = card.last_review + timedelta(days=days)

        official_r = scheduler.get_card_retrievability(
            card=card,
            current_datetime=current_time,
        )

        mini_r = retrievability(
            elapsed_days=days,
            stability=card.stability,
        )

        error = abs(official_r - mini_r)
        max_error = max(max_error, error)

        print(f"经过 {days:>3} 天")
        print(f"官方 R      : {official_r:.8f}")
        print(f"自己复现 R  : {mini_r:.8f}")
        print(f"误差        : {error:.12f}")
        print("-" * 50)

    official_interval = (card.due - card.last_review).total_seconds() / 86400

    mini_interval = next_interval_days(
        stability=card.stability,
        desired_retention=0.9,
    )

    print()
    print("间隔计算对比：")
    print(f"官方 due 间隔       : {official_interval:.6f} 天")
    print(f"自己公式计算间隔    : {mini_interval:.6f} 天")
    print(f"最大 R 误差         : {max_error:.12f}")


if __name__ == "__main__":
    main()