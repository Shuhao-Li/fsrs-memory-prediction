"""
mini_fsrs.py

这是一个简化版 FSRS 核心公式复现文件。
当前先复现 FSRS 的遗忘曲线和目标保持率下的间隔计算。

D: Difficulty，难度
S: Stability，稳定性
R: Retrievability，可回忆率
"""

DECAY = -0.5

# 这个系数的作用是让 elapsed_days = stability 时，
# retrievability 恰好约等于 0.9。
FACTOR = 0.9 ** (1 / DECAY) - 1


def retrievability(elapsed_days: float, stability: float) -> float:
    """
    根据经过时间 elapsed_days 和稳定性 stability 计算可回忆率 R。

    参数:
        elapsed_days: 距离上次复习经过的天数
        stability: 当前卡片的稳定性

    返回:
        R，可回忆率，范围大约在 0 到 1 之间
    """
    if elapsed_days < 0:
        raise ValueError("elapsed_days 不能小于 0")

    if stability <= 0:
        raise ValueError("stability 必须大于 0")

    return (1 + FACTOR * elapsed_days / stability) ** DECAY


def next_interval_days(
    stability: float,
    desired_retention: float = 0.9,
) -> float:
    """
    根据稳定性 stability 和目标保持率 desired_retention，
    反推出下一次复习间隔。

    默认 desired_retention = 0.9。
    也就是希望在还有约 90% 概率能想起来时安排复习。
    """
    if stability <= 0:
        raise ValueError("stability 必须大于 0")

    if not 0 < desired_retention < 1:
        raise ValueError("desired_retention 必须在 0 到 1 之间")

    return stability / FACTOR * (desired_retention ** (1 / DECAY) - 1)