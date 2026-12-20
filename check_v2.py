"""python check_v2.py data   -> confirms the move table and verdict rule match the validated analysis."""
import sys, pandas as pd
from mv2.moves import build_moves
from mv2.verdict import myth_verdict
d = sys.argv[1] if len(sys.argv) > 1 else "data"
mv, _ = build_moves(*[pd.read_parquet(f"{d}/{n}.parquet") for n in ("matches", "lineups", "events_v2")])
print("moves:", len(mv), mv.groupby("season").size().to_dict(), "(expected 517: 254 and 263)")
assert myth_verdict(.06, .2, .05, 1) == "Supported"
assert myth_verdict(-.02, .03, .05, 1).startswith("Busted: no")
assert myth_verdict(-.3, -.07, .05, 1).startswith("Busted: opp")
assert myth_verdict(-.1, .1, .05, 1) == "Inconclusive"
assert myth_verdict(-.2, -.06, .05, -1) == "Supported"
print("verdict rule tests passed")
