import math
from decimal import Decimal


def scale_tag(fraction):
    fraction = float(fraction)
    if not math.isfinite(fraction) or not 0 < fraction <= 1:
        raise ValueError("egodex_episode_fraction must be in (0, 1]")
    percent = format((Decimal(str(fraction)) * 100).normalize(), "f")
    integer, dot, decimal = percent.partition(".")
    return "all" if fraction == 1 else "p" + integer.zfill(2) + dot + decimal
