from datetime import timedelta

from fsrs import Scheduler, Card, Rating


scheduler = Scheduler()
card = Card()

# 先把同一张卡连续 Good 复习 4 次，让它进入比较稳定的 Review 状态
for _ in range(4):
    card, review_log = scheduler.review_card(
        card=card,
        rating=Rating.Good,
        review_datetime=card.due,
    )

print("当前卡片状态：")
print(f"state      : {card.state.name}")
print(f"stability  : {card.stability}")
print(f"difficulty : {card.difficulty}")
print(f"last_review: {card.last_review}")
print(f"due        : {card.due}")
print()

check_points = [
    0,
    1,
    3,
    7,
    14,
    30,
    60,
    120,
]

print("不同时间点的可回忆率 R：\n")

for days in check_points:
    current_time = card.last_review + timedelta(days=days)
    r = scheduler.get_card_retrievability(
        card=card,
        current_datetime=current_time,
    )

    print(f"距离上次复习 {days:>3} 天后，R = {r:.4f}，约等于 {r * 100:.2f}%")