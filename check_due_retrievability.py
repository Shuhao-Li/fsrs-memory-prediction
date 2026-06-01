from fsrs import Scheduler, Card, Rating


scheduler = Scheduler()
card = Card()

for _ in range(4):
    card, review_log = scheduler.review_card(
        card=card,
        rating=Rating.Good,
        review_datetime=card.due,
    )

r_at_due = scheduler.get_card_retrievability(
    card=card,
    current_datetime=card.due,
)

interval = card.due - card.last_review

print("last_review:", card.last_review)
print("due        :", card.due)
print("interval   :", interval)
print("stability  :", card.stability)
print("difficulty :", card.difficulty)
print("R at due   :", r_at_due)
print("R percent  :", f"{r_at_due * 100:.2f}%")