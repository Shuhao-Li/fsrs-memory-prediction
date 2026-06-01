from datetime import datetime, timezone

from fsrs import Scheduler, Card, Rating


scheduler = Scheduler()

ratings = [
    Rating.Again,
    Rating.Hard,
    Rating.Good,
    Rating.Easy,
]

print("FSRS 四种评分对新卡片的影响：\n")

for rating in ratings:
    card = Card()
    reviewed_card, review_log = scheduler.review_card(card, rating)

    interval = reviewed_card.due - review_log.review_datetime

    print(f"评分: {rating.name}")
    print(f"评分值: {rating.value}")
    print(f"复习时间: {review_log.review_datetime}")
    print(f"下次到期: {reviewed_card.due}")
    print(f"间隔: {interval}")
    print("-" * 50)