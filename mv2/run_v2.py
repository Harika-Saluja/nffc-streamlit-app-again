"""Build the move table (with the learned-feature columns) and write results_v2.json, moves_v2.parquet and verdict_h1_v2.json ... verdict_h4_v2.json.

    python -m mv2.run_v2 --data <folder with the parquet files> --out <output folder> [--reps 200]
"""
import argparse, json, os
import pandas as pd
from .moves import build_moves
from .model import run_all


def load(data_dir):
    rd = lambda n: pd.read_parquet(os.path.join(data_dir, n))
    return rd("matches.parquet"), rd("lineups.parquet"), rd("events_v2.parquet")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="data")
    ap.add_argument("--reps", type=int, default=200)
    a = ap.parse_args()
    M, L, V = load(a.data)
    mv, ps = build_moves(M, L, V)
    os.makedirs(a.out, exist_ok=True)
    mv.drop(columns=["prevteams"], errors="ignore").to_parquet(os.path.join(a.out, "moves_v2.parquet"), index=False)
    res = run_all(mv, reps=a.reps, progress=lambda i, n: print(f"\rbootstrap {i}/{n}", end="") if i % 20 == 0 else None)
    print()
    json.dump(res, open(os.path.join(a.out, "results_v2.json"), "w"), indent=1)
    for h, rec in res["effects"].items():
        json.dump(rec, open(os.path.join(a.out, f"verdict_{h.lower()}_v2.json"), "w"), indent=1)
        print(h, f"{rec['effect']*100:+.1f} pts [{rec['low']*100:+.1f}, {rec['high']*100:+.1f}] ensemble:", rec["ensemble_verdict"], "| final (all learners):", rec["verdict"])


if __name__ == "__main__":
    main()