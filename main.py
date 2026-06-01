from datetime import datetime, timezone

from fsrs import Scheduler, Card, Rating


scheduler = Scheduler()
card = Card()

print("新卡片创建成功")
print("当前到期时间:", card.due)

rating = Rating.Good
card, review_log = scheduler.review_card(card, rating)

print("\n完成一次复习")
print("本次评分:", review_log.rating)
print("复习时间:", review_log.review_datetime)
print("下次到期时间:", card.due)

time_delta = card.due - datetime.now(timezone.utc)
print("距离下次复习还有约:", time_delta)