from fsrs import Scheduler, Card, Rating


def format_value(value):
    if hasattr(value, "name"):
        return f"{value.name} ({value.value})"
    return value


def show_card(card):
    fields = [
        "card_id",
        "state",
        "step",
        "stability",
        "difficulty",
        "due",
        "last_review",
    ]

    for field in fields:
        value = getattr(card, field, None)
        print(f"{field:12}: {format_value(value)}")


scheduler = Scheduler()

ratings = [
    Rating.Again,
    Rating.Hard,
    Rating.Good,
    Rating.Easy,
]

for rating in ratings:
    print("=" * 60)
    print(f"评分: {rating.name}")
    print("-" * 60)

    card = Card()

    print("复习前：")
    show_card(card)

    reviewed_card, review_log = scheduler.review_card(card, rating)

    print("\n复习后：")
    show_card(reviewed_card)

    interval = reviewed_card.due - review_log.review_datetime

    print("\n本次复习记录：")
    print(f"rating         : {review_log.rating}")
    print(f"review_datetime: {review_log.review_datetime}")
    print(f"interval       : {interval}")

print("=" * 60)