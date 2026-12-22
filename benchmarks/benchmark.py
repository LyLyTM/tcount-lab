"""Benchmark tables for tcount-lab (exact counts, standard library only)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tcount.core import (
    best_pair_materialised, best_pair_partitioned, drop_dependencies,
    greedy_merge, min_weight_basis_greedy, multiplier_table, random_table,
    rank_of, rref_op_counts, weight,
)


def table(title, header, rows):
    print(f"\n## {title}\n")
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for row in rows:
        print("| " + " | ".join(str(x) for x in row) + " |")


def main():
    rows = []
    for k in (2, 3, 4, 5, 6, 8):
        cols = multiplier_table(k)
        rows.append([k, len(cols), rank_of(cols, k), len(cols) - k,
                     sum(weight(c) for c in cols),
                     sum(1 for c in cols if weight(c) == 1)])
    table("1. GF(2^k) multiplier parity table",
          ["k", "columns (T-count)", "rank", "droppable (nullity)",
           "total weight", "unit columns"], rows)

    rows = []
    for name, cols, n in [("mult k=4", multiplier_table(4), 4),
                          ("mult k=6", multiplier_table(6), 6),
                          ("random 8x20 s0", random_table(8, 20, 0), 8),
                          ("random 8x20 s3", random_table(8, 20, 3), 8)]:
        w = {s: sum(weight(c) for c in drop_dependencies(cols, n, s))
             for s in ("first", "heaviest", "lightest")}
        opt = sum(weight(c) for c in min_weight_basis_greedy(cols, n))
        rows.append([name, len(cols), rank_of(cols, n), w["first"],
                     w["heaviest"], w["lightest"], opt])
    table("2. Surviving total weight by dependency-drop strategy",
          ["table", "columns", "rank (= final T-count)", "first",
           "heaviest", "lightest", "min-weight basis"], rows)

    rows = []
    for name, cols in [("mult k=4", multiplier_table(4)),
                       ("mult k=6", multiplier_table(6)),
                       ("random 12x40", random_table(12, 40, 7)),
                       ("random 16x64", random_table(16, 64, 7))]:
        best, peak = best_pair_materialised(cols)
        _, st = best_pair_partitioned(cols, 16)
        distinct = len({cols[i] ^ cols[j] for i in range(len(cols))
                        for j in range(i + 1, len(cols))})
        rows.append([name, peak, distinct, best[0], st["max_subset"],
                     st["min_subset"], st["peak_candidates_stored"]])
    table("3. Candidate pairs: materialised vs 16 hash subsets",
          ["table", "pairs", "distinct XORs", "best gain", "max subset",
           "min subset", "peak stored (partitioned)"], rows)

    rows = []
    for n_sub in (1, 4, 16, 64, 256):
        cols = random_table(16, 64, 7)
        _, st = best_pair_partitioned(cols, n_sub)
        rows.append([n_sub, st["max_subset"], st["min_subset"],
                     st["peak_candidates_stored"], st["regenerated"]])
    table("4. Subset count sweep (random 16x64, 2016 pairs)",
          ["subsets", "max subset", "min subset", "peak stored",
           "regenerated"], rows)

    rows = []
    for k in (4, 6, 8):
        cols = multiplier_table(k)
        merged, steps = greedy_merge(cols)
        rows.append([f"mult k={k}", sum(weight(c) for c in cols),
                     sum(weight(c) for c in merged), steps,
                     merged.count(0)])
    for seed in (0, 1, 5):
        cols = random_table(6, 6, seed)
        merged, steps = greedy_merge(cols)
        rows.append([f"random 6x6 s{seed}", sum(weight(c) for c in cols),
                     sum(weight(c) for c in merged), steps,
                     merged.count(0)])
    table("5. Greedy pair-merge weight reduction",
          ["table", "start weight", "end weight", "merges", "zero columns"],
          rows)

    rows = []
    for n, m in ((8, 32), (16, 64), (32, 128), (64, 256)):
        st = rref_op_counts(n, m, 1)
        rows.append([n, m, st["rank"], st["packed_row_xors"],
                     st["per_bit_ops"], st["ratio"]])
    table("6. Nullspace RREF op counts: bit-packed vs per-bit",
          ["rows n", "columns m", "rank", "packed row XORs", "per-bit ops",
           "ratio"], rows)

    m = 458_752
    pairs = m * (m - 1) // 2
    rows = [[f"{m:,}", f"{pairs:,}", f"{pairs * 16 / 1e12:.2f} TB",
             f"{pairs * 8 / 1e12:.2f} TB", f"{pairs // 16:,}"]]
    table("7. Abstract scale extrapolation (458,752 columns)",
          ["columns", "candidate pairs", "materialised @16 B/pair",
           "index only @8 B/pair", "pairs per subset (16 subsets)"], rows)

    rows = []
    for seed in range(6):
        cols = random_table(8, 20, seed)
        w = {s: sum(weight(c) for c in drop_dependencies(cols, 8, s))
             for s in ("first", "heaviest", "lightest")}
        rows.append([seed, w["first"], w["heaviest"], w["lightest"],
                     w["lightest"] - w["heaviest"]])
    table("8. Drop-strategy weight spread census (random 8x20)",
          ["seed", "first", "heaviest (= optimal)", "lightest",
           "lightest - heaviest"], rows)


if __name__ == "__main__":
    main()
