"""The single verdict rule shared by all four hypotheses."""

DELTA = 0.05  # smallest effect that matters: 5 points of success probability

# Direction the myth claims. +1: more of it helps. -1: more of it hurts.
# These are assumptions to confirm with supervisors.
CLAIMED = {"H1": -1, "H2": -1, "H3": -1, "H4": +1}


def myth_verdict(low, high, delta, claimed_sign):
    """low/high: 95% interval of the effect on P(success). Returns one of four labels."""
    if claimed_sign < 0:
        low, high = -high, -low
    if low > delta:
        return "Supported"
    if -delta < low and high < delta:
        return "Busted: no meaningful effect"
    if high < -delta:
        return "Busted: opposite direction"
    return "Inconclusive"
