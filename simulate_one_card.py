from fsrs import Scheduler, Card, Rating


def show_card(card, review_log, interval):
    print(f"评分          : {review_log.rating.name} ({review_log.rating.value})")
    print(f"状态          : {card.state.name} ({card.state.value})")
    print(f"学习步骤      : {card.step}")
    print(f"稳定性 S      : {card.stability}")
    print(f"难度 D        : {card.difficulty}")
    print(f"复习时间      : {review_log.review_datetime}")
    print(f"下次到期      : {card.due}")
    print(f"间隔          : {interval}")
    print("-" * 70)


scheduler = Scheduler()
card = Card()

# 模拟同一张卡片连续几次都答 Good
ratings = [
    Rating.Good,
    Rating.Good,
    Rating.Good,
    Rating.Good,
    Rating.Good,
]

print("模拟同一张卡片连续复习：\n")

for i, rating in enumerate(ratings, start=1):
    # 关键：模拟“到了 due 时间才复习”
    review_time = card.due

    card, review_log = scheduler.review_card(
        card=card,
        rating=rating,
        review_datetime=review_time,
    )

    interval = card.due - review_log.review_datetime

    print(f"第 {i} 次复习")
    show_card(card, review_log, interval)