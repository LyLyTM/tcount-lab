import unittest

from tcount.core import (
    best_pair_materialised, best_pair_partitioned, drop_dependencies,
    greedy_merge, min_dependency, min_weight_basis_bruteforce,
    min_weight_basis_greedy, multiplier_table, nullspace_basis,
    optimal_merge_weight_bruteforce, pair_gain, random_table, rank_of,
    rref, rref_op_counts, weight, xor_of_subset,
)


class TestGF2(unittest.TestCase):
    def test_rref_canonical(self):
        rows = [0b1011, 0b0110, 0b1101, 0b1011]
        rr, piv = rref(rows, 4)
        self.assertEqual(len(rr), len(piv))
        for row, p in zip(rr, piv):
            self.assertTrue((row >> p) & 1)
            for other in rr:
                if other is not row:
                    self.assertFalse((other >> p) & 1)

    def test_rref_idempotent_and_order_invariant(self):
        rows = [0b10110, 0b01101, 0b11000, 0b00111, 0b10110]
        a, _ = rref(rows, 5)
        b, _ = rref(list(reversed(rows)), 5)
        self.assertEqual(sorted(a), sorted(b))
        c, _ = rref(a, 5)
        self.assertEqual(sorted(a), sorted(c))

    def test_nullspace_vectors_are_dependencies(self):
        cols = random_table(8, 14, 3)
        basis = nullspace_basis(cols, 8)
        self.assertEqual(len(basis), 14 - rank_of(cols, 8))
        for v in basis:
            self.assertEqual(xor_of_subset(cols, v), 0)

    def test_nullspace_empty_when_independent(self):
        cols = [1, 2, 4, 8]
        self.assertEqual(nullspace_basis(cols, 4), [])
        self.assertEqual(rank_of(cols, 4), 4)


class TestMultiplierTable(unittest.TestCase):
    def test_shape_rank_nullity(self):
        for k in (2, 3, 4, 5, 6, 8):
            cols = multiplier_table(k)
            self.assertEqual(len(cols), k * k)
            self.assertEqual(rank_of(cols, k), k)
            self.assertEqual(len(nullspace_basis(cols, k)), k * k - k)

    def test_unit_columns_exist(self):
        for k in (2, 3, 4, 6, 8):
            cols = multiplier_table(k)
            for bit in range(k):
                self.assertIn(1 << bit, cols)

    def test_min_dependency_is_two(self):
        # duplicate columns exist (a_i b_j and a_j b_i share x^(i+j))
        self.assertEqual(min_dependency(multiplier_table(4), 4), 2)


class TestDropping(unittest.TestCase):
    def test_final_count_is_rank_any_strategy(self):
        for seed in range(10):
            cols = random_table(8, 20, seed)
            for s in ("first", "heaviest", "lightest"):
                surv = drop_dependencies(cols, 8, s)
                self.assertEqual(len(surv), rank_of(cols, 8))
                self.assertEqual(rank_of(surv, 8), rank_of(cols, 8))

    def test_heaviest_drop_is_min_weight_basis(self):
        for seed in range(15):
            cols = random_table(7, 16, seed)
            surv = drop_dependencies(cols, 7, "heaviest")
            opt = min_weight_basis_bruteforce(cols, 7)
            self.assertEqual(sum(weight(c) for c in surv),
                             sum(weight(c) for c in opt))

    def test_greedy_basis_matches_bruteforce_census(self):
        for seed in range(20):
            cols = random_table(6, 12, seed)
            self.assertEqual(
                sum(weight(c) for c in min_weight_basis_greedy(cols, 6)),
                sum(weight(c) for c in min_weight_basis_bruteforce(cols, 6)))

    def test_lightest_drop_is_worst_on_multiplier(self):
        cols = multiplier_table(4)
        w = {s: sum(weight(c) for c in drop_dependencies(cols, 4, s))
             for s in ("first", "heaviest", "lightest")}
        self.assertEqual(w["heaviest"], 4)
        self.assertEqual(w["lightest"], 7)

    def test_zero_and_duplicate_columns_drop_first(self):
        cols = [0b101, 0b101, 0, 0b010]
        surv = drop_dependencies(cols, 3, "heaviest")
        self.assertEqual(sorted(surv), [0b010, 0b101])
        self.assertEqual(min_dependency(cols, 3), 1)


class TestCandidates(unittest.TestCase):
    def test_partitioned_matches_materialised(self):
        tables = [multiplier_table(4), multiplier_table(6),
                  random_table(12, 40, 7), random_table(16, 64, 7)]
        for cols in tables:
            best, peak = best_pair_materialised(cols)
            for n_sub in (1, 4, 16, 64):
                bp, stats = best_pair_partitioned(cols, n_sub)
                self.assertEqual(best, bp)
                self.assertEqual(stats["regenerated"], peak)
                self.assertEqual(stats["index_entries"], peak)
                self.assertLessEqual(stats["peak_candidates_stored"], peak)

    def test_partition_skew_on_structured_table(self):
        # XOR values of a k-row table take <= 2^k values: hash subsets
        # collapse (some empty) while a random wide table stays balanced.
        _, st = best_pair_partitioned(multiplier_table(6), 16)
        self.assertEqual(st["min_subset"], 0)
        _, st = best_pair_partitioned(random_table(16, 64, 7), 16)
        self.assertGreater(st["min_subset"], 0)
        self.assertLess(st["max_subset"], 2 * st["min_subset"])

    def test_pair_gain_symmetric_and_bounded(self):
        for seed in range(10):
            cols = random_table(10, 12, seed)
            for a in cols:
                for b in cols:
                    self.assertEqual(pair_gain(a, b), pair_gain(b, a))
                    self.assertLessEqual(pair_gain(a, b),
                                         max(weight(a), weight(b)))


class TestMerge(unittest.TestCase):
    def test_greedy_merge_multiplier_reaches_rank_weight(self):
        for k in (4, 6):
            cols = multiplier_table(k)
            merged, steps = greedy_merge(cols)
            self.assertEqual(sum(weight(c) for c in merged), k)
            self.assertEqual(merged.count(0), k * k - k)
            # some merges only shave weight without zeroing a column
            self.assertGreaterEqual(steps, k * k - k)

    def test_greedy_merge_preserves_span_and_count(self):
        cols = random_table(8, 14, 5)
        merged, _ = greedy_merge(cols)
        self.assertEqual(len(merged), len(cols))
        self.assertEqual(rank_of(merged, 8), rank_of(cols, 8))

    def test_greedy_merge_can_stall_above_bfs(self):
        cols = random_table(6, 6, 1)
        merged, _ = greedy_merge(cols)
        self.assertEqual(sum(weight(c) for c in merged), 11)
        self.assertLessEqual(optimal_merge_weight_bruteforce(cols, 5), 9)

    def test_weight_lower_bound_is_rank(self):
        for seed in range(8):
            cols = random_table(7, 12, seed)
            merged, _ = greedy_merge(cols)
            self.assertGreaterEqual(sum(weight(c) for c in merged),
                                    rank_of(cols, 7))


class TestOpCounts(unittest.TestCase):
    def test_packed_ratio_equals_width(self):
        for n, m in ((16, 64), (64, 256)):
            stats = rref_op_counts(n, m, 1)
            self.assertEqual(stats["rank"], n)
            self.assertEqual(stats["ratio"], m)

    def test_abstract_scale_pair_count(self):
        m = 458_752
        self.assertEqual(m * (m - 1) // 2, 105_226_469_376)


if __name__ == "__main__":
    unittest.main()
